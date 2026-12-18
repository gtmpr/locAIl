use locail_core::{MeshConfig, StorageZones};
use locail_sandbox::EphemeralSandbox;
use locail_telemetry::PeerRegistry;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use tokio::process::Command;
use tracing::info;
use walkdir::WalkDir;

#[derive(Debug, Clone, Deserialize)]
pub struct AgentRunRequest {
    pub goal: String,
    pub workspace: PathBuf,
    #[serde(default = "default_agent_model")]
    pub model: String,
    #[serde(default = "default_max_steps")]
    pub max_steps: usize,
}

fn default_agent_model() -> String {
    "coder-fast".to_string()
}
fn default_max_steps() -> usize {
    6
}

#[derive(Debug, Clone, Serialize)]
pub struct AgentStepTrace {
    pub step: usize,
    pub tool: String,
    pub args: Value,
    pub output_preview: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProposedEdit {
    pub relative_path: String,
    pub content: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct VisualArtifact {
    pub filename: String,
    pub url: String,
    pub size_bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct AgentRunResult {
    pub run_id: String,
    pub routed_node: String,
    pub summary: String,
    pub steps: Vec<AgentStepTrace>,
    pub proposed_edits: Vec<ProposedEdit>,
    pub artifacts: Vec<VisualArtifact>,
    pub sandbox_cleaned_up: bool,
}

/// Runs a multi-step autonomous tool-calling agent loop inside an isolated Zone 3 sandbox.
/// Never mutates Zone 1 directly: returns verified `proposed_edits` + harvested visual artifacts
/// (Playwright screenshots, matplotlib/seaborn plots) and deletes the sandbox on exit.
pub async fn run_autonomous_agent(
    config: &MeshConfig,
    registry: &PeerRegistry,
    zones: &StorageZones,
    http: &reqwest::Client,
    req: &AgentRunRequest,
) -> Result<AgentRunResult> {
    let target_node = registry
        .best_idle_llm_node(Some(&req.model))
        .await
        .or(registry.best_idle_llm_node(None).await)
        .context("No IDLE local LLM node is reachable. Start a local model in Model Hub first.")?;

    let llm_base = target_node
        .llm_endpoint
        .as_deref()
        .unwrap_or("http://127.0.0.1:8080")
        .trim_end_matches('/');
    let llm_url = format!("{}/v1/chat/completions", llm_base);
    let resolved_model = config.resolve_model_alias(&req.model);

    let mut sandbox = EphemeralSandbox::create(zones, Some(&req.workspace), true)?;
    let run_id = sandbox.run_id.clone();

    // Snapshot existing images so we only harvest NEWLY created plots/screenshots
    let pre_existing_images = collect_image_paths(&sandbox.root);

    let system_prompt = r#"You are locAIl Autonomous Agent running inside an isolated Zone 3 sandbox clone of the user's project.
You must solve the user's goal step-by-step using tools.
Respond with ONLY a single JSON object (no markdown fences) matching one of these tool calls:
1. {"tool":"list_files","args":{}}
2. {"tool":"read_file","args":{"path":"relative/path"}}
3. {"tool":"write_file","args":{"path":"relative/path","content":"full file text"}}
4. {"tool":"run_command","args":{"cmd":"shell command to run tests, python scripts, or playwright"}}
5. {"tool":"finish","args":{"summary":"concise summary of what was done and verified"}}

Always verify edits with run_command when appropriate before calling finish."#;

    let mut messages = vec![
        json!({ "role": "system", "content": system_prompt }),
        json!({ "role": "user", "content": format!("Goal: {}", req.goal) }),
    ];

    let mut steps = Vec::new();
    let mut modified_paths: Vec<String> = Vec::new();
    let mut final_summary = String::new();
    let max_steps = req.max_steps.clamp(1, 12);

    for step_idx in 1..=max_steps {
        let payload = json!({
            "model": resolved_model,
            "messages": messages,
            "temperature": 0.1,
            "stream": false
        });
        let resp = http
            .post(&llm_url)
            .json(&payload)
            .send()
            .await
            .with_context(|| format!("failed calling local LLM at {}", llm_url))?
            .error_for_status()?;
        let body: Value = resp.json().await?;
        let reply = body
            .pointer("/choices/0/message/content")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();

        messages.push(json!({ "role": "assistant", "content": reply }));

        let parsed = parse_tool_json(&reply);
        let Some((tool, args)) = parsed else {
            final_summary = reply;
            break;
        };

        if tool == "finish" {
            final_summary = args
                .get("summary")
                .and_then(|v| v.as_str())
                .unwrap_or("Completed.")
                .to_string();
            steps.push(AgentStepTrace {
                step: step_idx,
                tool,
                args,
                output_preview: final_summary.clone(),
            });
            break;
        }

        let tool_output = execute_sandbox_tool(&sandbox.root, &tool, &args, &mut modified_paths).await;
        let preview: String = tool_output.chars().take(1500).collect();

        steps.push(AgentStepTrace {
            step: step_idx,
            tool: tool.clone(),
            args,
            output_preview: preview.clone(),
        });

        messages.push(json!({
            "role": "user",
            "content": format!("Tool `{}` output:\n{}\n\nDecide next tool call JSON.", tool, preview)
        }));
    }

    if final_summary.is_empty() {
        final_summary = format!("Completed {} autonomous step(s).", steps.len());
    }

    // Collect proposed edits from the sandbox before deleting it
    let mut proposed_edits = Vec::new();
    for rel in modified_paths {
        let p = sandbox.root.join(&rel);
        if let Ok(content) = tokio::fs::read_to_string(&p).await {
            proposed_edits.push(ProposedEdit {
                relative_path: rel,
                content,
            });
        }
    }

    // Harvest any newly generated visual artifacts (Playwright screenshots, matplotlib plots)
    let artifacts = harvest_visual_artifacts(zones, &run_id, &sandbox.root, &pre_existing_images);
    let cleaned_up = sandbox.cleanup_now();

    info!(
        "Autonomous agent {} finished on {} (steps={}, edits={}, artifacts={}, cleaned={})",
        run_id,
        target_node.name,
        steps.len(),
        proposed_edits.len(),
        artifacts.len(),
        cleaned_up
    );

    Ok(AgentRunResult {
        run_id,
        routed_node: target_node.name,
        summary: final_summary,
        steps,
        proposed_edits,
        artifacts,
        sandbox_cleaned_up: cleaned_up,
    })
}

async fn execute_sandbox_tool(
    root: &Path,
    tool: &str,
    args: &Value,
    modified_paths: &mut Vec<String>,
) -> String {
    match tool {
        "list_files" => {
            let mut list = Vec::new();
            for entry in WalkDir::new(root).max_depth(4).into_iter().flatten() {
                if entry.path().is_file() {
                    if let Ok(rel) = entry.path().strip_prefix(root) {
                        let s = rel.to_string_lossy().replace('\\', "/");
                        if !s.starts_with(".ai-mesh-tmp") && !s.starts_with(".locail-tmp") {
                            list.push(s);
                        }
                    }
                }
            }
            list.sort();
            list.truncate(120);
            list.join("\n")
        }
        "read_file" => {
            let rel = args.get("path").and_then(|v| v.as_str()).unwrap_or("");
            if rel.is_empty() || rel.contains("..") {
                return "Error: invalid path".into();
            }
            match tokio::fs::read_to_string(root.join(rel)).await {
                Ok(c) => c.chars().take(12000).collect(),
                Err(e) => format!("Error reading {}: {}", rel, e),
            }
        }
        "write_file" => {
            let rel = args
                .get("path")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim_start_matches('/');
            let content = args.get("content").and_then(|v| v.as_str()).unwrap_or("");
            if rel.is_empty() || rel.contains("..") {
                return "Error: invalid path".into();
            }
            let dest = root.join(rel);
            if let Some(parent) = dest.parent() {
                let _ = tokio::fs::create_dir_all(parent).await;
            }
            match tokio::fs::write(&dest, content).await {
                Ok(_) => {
                    if !modified_paths.iter().any(|p| p == rel) {
                        modified_paths.push(rel.to_string());
                    }
                    format!("Wrote {} bytes to {} inside Zone 3 sandbox.", content.len(), rel)
                }
                Err(e) => format!("Error writing {}: {}", rel, e),
            }
        }
        "run_command" => {
            let cmd_str = args.get("cmd").and_then(|v| v.as_str()).unwrap_or("");
            if cmd_str.trim().is_empty() {
                return "Error: empty cmd".into();
            }
            let mut cmd = if cfg!(target_os = "windows") {
                let mut c = Command::new("cmd");
                c.args(["/C", cmd_str]);
                c
            } else {
                let mut c = Command::new("sh");
                c.args(["-c", cmd_str]);
                c
            };
            cmd.current_dir(root);
            match tokio::time::timeout(std::time::Duration::from_secs(120), cmd.output()).await {
                Ok(Ok(out)) => {
                    let code = out.status.code().unwrap_or(-1);
                    let stdout = String::from_utf8_lossy(&out.stdout);
                    let stderr = String::from_utf8_lossy(&out.stderr);
                    format!("exit_code={}\nSTDOUT:\n{}\nSTDERR:\n{}", code, stdout, stderr)
                }
                Ok(Err(e)) => format!("Command spawn error: {}", e),
                Err(_) => "Command timed out after 120s".into(),
            }
        }
        other => format!("Unknown tool: {}", other),
    }
}

pub fn parse_tool_json(raw: &str) -> Option<(String, Value)> {
    let trimmed = raw.trim();
    let candidate = if let Some(start) = trimmed.find('{') {
        if let Some(end) = trimmed.rfind('}') {
            &trimmed[start..=end]
        } else {
            trimmed
        }
    } else {
        trimmed
    };
    let v: Value = serde_json::from_str(candidate).ok()?;
    let tool = v.get("tool")?.as_str()?.to_string();
    let args = v.get("args").cloned().unwrap_or_else(|| json!({}));
    Some((tool, args))
}

fn is_image_ext(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
            .as_deref(),
        Some("png" | "jpg" | "jpeg" | "svg" | "webp")
    )
}

fn collect_image_paths(root: &Path) -> HashSet<PathBuf> {
    let mut set = HashSet::new();
    for entry in WalkDir::new(root).max_depth(5).into_iter().flatten() {
        let p = entry.path();
        if p.is_file() && is_image_ext(p) {
            set.insert(p.to_path_buf());
        }
    }
    set
}

fn harvest_visual_artifacts(
    zones: &StorageZones,
    run_id: &str,
    sandbox_root: &Path,
    pre_existing: &HashSet<PathBuf>,
) -> Vec<VisualArtifact> {
    let artifacts_dir = zones.cache_root.join("artifacts").join(run_id);
    let mut harvested = Vec::new();

    for entry in WalkDir::new(sandbox_root).max_depth(5).into_iter().flatten() {
        let p = entry.path();
        if !p.is_file() || !is_image_ext(p) || pre_existing.contains(p) {
            continue;
        }
        if harvested.len() >= 6 {
            break;
        }
        let Some(name) = p.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let _ = std::fs::create_dir_all(&artifacts_dir);
        let dest = artifacts_dir.join(name);
        if std::fs::copy(p, &dest).is_ok() {
            let size_bytes = std::fs::metadata(&dest).map(|m| m.len()).unwrap_or(0);
            harvested.push(VisualArtifact {
                filename: name.to_string(),
                url: format!("/api/artifacts/{}/{}", run_id, name),
                size_bytes,
            });
        }
    }
    harvested
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_tool_json_from_raw_or_fenced_reply() {
        let fenced = "Here is my step:\n```json\n{\"tool\":\"read_file\",\"args\":{\"path\":\"Cargo.toml\"}}\n```";
        let (tool, args) = parse_tool_json(fenced).unwrap();
        assert_eq!(tool, "read_file");
        assert_eq!(args.get("path").unwrap().as_str().unwrap(), "Cargo.toml");
    }
}
