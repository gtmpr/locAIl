use crate::learning::{strip_think_blocks, LearningStore};
use crate::mcp_client::{call_mcp_tool, McpRegistry};
use locail_core::{MeshConfig, NodeStatus, StorageZones};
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
    #[serde(default)]
    pub auto_escalate_frontier: bool,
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
    pub diff_preview: String,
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
    pub escalated_to: Option<String>,
}

/// Runs a multi-step autonomous tool-calling agent loop inside an isolated Zone 3 sandbox.
/// Never mutates Zone 1 directly: returns verified `proposed_edits` + harvested visual artifacts
/// (Playwright screenshots, matplotlib/seaborn plots) and deletes the sandbox on exit.
pub async fn run_autonomous_agent(
    config: &MeshConfig,
    registry: &PeerRegistry,
    zones: &StorageZones,
    learning: &LearningStore,
    mcp_registry: &McpRegistry,
    http: &reqwest::Client,
    req: &AgentRunRequest,
) -> Result<AgentRunResult> {
    let local_node = registry.local.read().await.clone();
    let requested_cli = local_node
        .detected_agents
        .iter()
        .find(|a| a.id == req.model && a.runnable_via_chat)
        .cloned();
    let fallback_cli = local_node
        .detected_agents
        .iter()
        .find(|a| a.runnable_via_chat && (a.id == "claude" || a.id == "agy"))
        .or_else(|| {
            local_node
                .detected_agents
                .iter()
                .find(|a| a.runnable_via_chat)
        })
        .cloned();

    if let Some(cli) = requested_cli {
        return run_frontier_cli_agent(zones, &cli.id, &cli.binary_or_path, req, None).await;
    }

    // Check if the user selected a live runtime model (e.g. `unsloth::...`, `lmstudio::...`, `ollama::...`)
    let (explicit_server_id, target_model_id) = match req.model.split_once("::") {
        Some((sid, mid)) => (Some(sid.to_string()), mid.to_string()),
        None => (None, req.model.clone()),
    };
    let mut live_runtime_target: Option<(String, String, String)> = None;
    let ranked_nodes = registry.all_nodes_ranked().await;
    'outer: for node in &ranked_nodes {
        if node.status == NodeStatus::Offline {
            continue;
        }
        for srv in &node.discovered_servers {
            let id_ok = explicit_server_id
                .as_deref()
                .map(|sid| sid == srv.id)
                .unwrap_or(false);
            if id_ok && srv.models.iter().any(|m| m == &target_model_id) {
                live_runtime_target = Some((
                    format!("{} ({})", node.name, srv.label),
                    format!("{}/v1/chat/completions", srv.endpoint.trim_end_matches('/')),
                    target_model_id.clone(),
                ));
                break 'outer;
            }
        }
    }

    let (routed_name, llm_url, resolved_model) = if let Some(rt) = live_runtime_target {
        rt
    } else {
        let target_node = registry
            .best_idle_llm_node(Some(&req.model))
            .await
            .or(registry.best_idle_llm_node(None).await);

        let Some(target_node) = target_node else {
            if req.auto_escalate_frontier {
                if let Some(cli) = fallback_cli {
                    return run_frontier_cli_agent(
                        zones,
                        &cli.id,
                        &cli.binary_or_path,
                        req,
                        Some(cli.id.clone()),
                    )
                    .await;
                }
            }
            anyhow::bail!("No IDLE local LLM node is reachable. Start a local model in Model Hub first.");
        };

        let llm_base = target_node
            .llm_endpoint
            .as_deref()
            .unwrap_or("http://127.0.0.1:8080")
            .trim_end_matches('/');
        (
            target_node.name,
            format!("{}/v1/chat/completions", llm_base),
            config.resolve_model_alias(&req.model),
        )
    };

    let mut sandbox = EphemeralSandbox::create(zones, Some(&req.workspace), true)?;
    let run_id = sandbox.run_id.clone();

    // Snapshot existing images so we only harvest NEWLY created plots/screenshots
    let pre_existing_images = collect_image_paths(&sandbox.root);

    let mut system_prompt = r#"You are locAIl Autonomous Agent running inside an isolated Zone 3 sandbox clone of the user's project.
You must solve the user's goal step-by-step using ONE tool call per turn.
Respond with ONLY ONE JSON object (no markdown fences, no <think> prose, and NEVER multiple JSON objects in one message) matching one of these tool calls:
1. {"tool":"list_files","args":{}}
2. {"tool":"read_file","args":{"path":"relative/path"}}
3. {"tool":"write_file","args":{"path":"relative/path","content":"full file text"}}
4. {"tool":"run_command","args":{"cmd":"shell command to run tests, python scripts, or playwright"}}
5. {"tool":"open_browser","args":{"url":"https://example.com"}}
6. {"tool":"fetch_url","args":{"url":"https://example.com"}}
7. {"tool":"mcp_call","args":{"server":"server_id","tool":"tool_name","arguments":{}}}
8. {"tool":"finish","args":{"summary":"concise summary of what was done and verified"}}

Always verify edits with run_command when appropriate before calling finish."#.to_string();

    let mcp_servers = mcp_registry.list();
    let enabled_mcp: Vec<String> = mcp_servers
        .iter()
        .filter(|s| s.enabled)
        .map(|s| format!("- `{}` ({})", s.id, s.name))
        .collect();
    if !enabled_mcp.is_empty() {
        system_prompt.push_str("\n\nConfigured MCP servers available via `mcp_call`:\n");
        system_prompt.push_str(&enabled_mcp.join("\n"));
    }

    if let Some((distilled, _, _)) = learning.build_distilled_system_prompt(&req.goal) {
        system_prompt.push_str("\n\n");
        system_prompt.push_str(&distilled);
    }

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
            "max_tokens": 2048,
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
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                body.pointer("/choices/0/message/reasoning_content")
                    .and_then(|v| v.as_str())
            })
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

        let tool_output = execute_sandbox_tool(
            &sandbox.root,
            &tool,
            &args,
            &mut modified_paths,
            http,
            mcp_registry,
        )
        .await;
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
            let orig_path = req.workspace.join(&rel);
            let orig = tokio::fs::read_to_string(&orig_path).await.unwrap_or_default();
            let diff_preview = build_compact_diff(&rel, &orig, &content);
            proposed_edits.push(ProposedEdit {
                relative_path: rel,
                content,
                diff_preview,
            });
        }
    }

    // Harvest any newly generated visual artifacts (Playwright screenshots, matplotlib plots)
    let artifacts = harvest_visual_artifacts(zones, &run_id, &sandbox.root, &pre_existing_images);
    let cleaned_up = sandbox.cleanup_now();

    // If local GPU model made zero edits and caller enabled frontier auto-escalation,
    // retry cleanly inside a fresh Zone 3 sandbox using the best local frontier CLI.
    if proposed_edits.is_empty() && artifacts.is_empty() && req.auto_escalate_frontier {
        if let Some(cli) = fallback_cli {
            info!(
                "Local agent {} produced 0 edits on {}; auto-escalating to frontier CLI '{}'",
                run_id, routed_name, cli.id
            );
            return run_frontier_cli_agent(
                zones,
                &cli.id,
                &cli.binary_or_path,
                req,
                Some(cli.id.clone()),
            )
            .await;
        }
    }

    info!(
        "Autonomous agent {} finished on {} (steps={}, edits={}, artifacts={}, cleaned={})",
        run_id,
        routed_name,
        steps.len(),
        proposed_edits.len(),
        artifacts.len(),
        cleaned_up
    );

    Ok(AgentRunResult {
        run_id,
        routed_node: routed_name,
        summary: final_summary,
        steps,
        proposed_edits,
        artifacts,
        sandbox_cleaned_up: cleaned_up,
        escalated_to: None,
    })
}

async fn run_frontier_cli_agent(
    zones: &StorageZones,
    cli_id: &str,
    cli_bin: &str,
    req: &AgentRunRequest,
    escalated_to: Option<String>,
) -> Result<AgentRunResult> {
    let mut sandbox = EphemeralSandbox::create(zones, Some(&req.workspace), true)?;
    let run_id = sandbox.run_id.clone();
    let pre_existing_images = collect_image_paths(&sandbox.root);

    let prompt = format!(
        "You are running inside an isolated Zone 3 sandbox clone of the project at {}. \
         Complete the following goal, edit files directly in this directory, and run tests to verify:\n\nGoal: {}",
        sandbox.root.display(),
        req.goal
    );

    let out = Command::new(cli_bin)
        .args(["-p", &prompt, "--output-format", "json"])
        .current_dir(&sandbox.root)
        .output()
        .await
        .with_context(|| format!("failed spawning frontier CLI '{}'", cli_bin))?;

    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    let parsed: Value = serde_json::from_str(&stdout).unwrap_or_else(|_| json!({ "raw": stdout }));
    let summary = parsed
        .get("result")
        .or_else(|| parsed.get("response"))
        .or_else(|| parsed.get("raw"))
        .and_then(|v| v.as_str())
        .unwrap_or("Completed in Zone 3 sandbox.")
        .to_string();

    let proposed_edits = collect_sandbox_modified_edits(&req.workspace, &sandbox.root);
    let artifacts = harvest_visual_artifacts(zones, &run_id, &sandbox.root, &pre_existing_images);
    let cleaned_up = sandbox.cleanup_now();

    let step = AgentStepTrace {
        step: 1,
        tool: format!("frontier_cli:{}", cli_id),
        args: json!({ "exit_code": out.status.code().unwrap_or(-1) }),
        output_preview: if summary.trim().is_empty() {
            stderr.chars().take(1200).collect()
        } else {
            summary.chars().take(1200).collect()
        },
    };

    Ok(AgentRunResult {
        run_id,
        routed_node: cli_id.to_string(),
        summary,
        steps: vec![step],
        proposed_edits,
        artifacts,
        sandbox_cleaned_up: cleaned_up,
        escalated_to,
    })
}

/// Scans `sandbox_root` vs `workspace` to detect modified or newly created text files.
pub fn collect_sandbox_modified_edits(workspace: &Path, sandbox_root: &Path) -> Vec<ProposedEdit> {
    let mut edits = Vec::new();
    for entry in WalkDir::new(sandbox_root).max_depth(6).into_iter().flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let Ok(rel) = p.strip_prefix(sandbox_root) else {
            continue;
        };
        let rel_str = rel.to_string_lossy().replace('\\', "/");
        if rel_str.starts_with(".locail-tmp")
            || rel_str.starts_with(".git/")
            || rel_str.starts_with("target/")
            || rel_str.starts_with("node_modules/")
            || rel_str.starts_with(".venv/")
            || is_image_ext(p)
        {
            continue;
        }
        let Ok(new_content) = std::fs::read_to_string(p) else {
            continue;
        };
        let orig_path = workspace.join(&rel_str);
        let orig_content = std::fs::read_to_string(&orig_path).ok();
        let changed = match orig_content.as_deref() {
            Some(old) => old != new_content,
            None => true,
        };
        if changed {
            let diff_preview = build_compact_diff(
                &rel_str,
                orig_content.as_deref().unwrap_or(""),
                &new_content,
            );
            edits.push(ProposedEdit {
                relative_path: rel_str,
                content: new_content,
                diff_preview,
            });
        }
    }
    edits.sort_by(|a, b| a.relative_path.cmp(&b.relative_path));
    edits
}

async fn execute_sandbox_tool(
    root: &Path,
    tool: &str,
    args: &Value,
    modified_paths: &mut Vec<String>,
    http: &reqwest::Client,
    mcp_registry: &McpRegistry,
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
        "open_browser" => {
            let url = args.get("url").and_then(|v| v.as_str()).unwrap_or("").trim();
            if !url.starts_with("http://") && !url.starts_with("https://") {
                return "Error: open_browser URL must start with http:// or https://".into();
            }
            #[cfg(target_os = "macos")]
            let res = Command::new("open").arg(url).spawn();
            #[cfg(target_os = "windows")]
            let res = Command::new("cmd").args(["/C", "start", "", url]).spawn();
            #[cfg(target_os = "linux")]
            let res = Command::new("xdg-open").arg(url).spawn();
            match res {
                Ok(_) => format!("Opened {} in the default browser.", url),
                Err(e) => format!("Failed opening browser for {}: {}", url, e),
            }
        }
        "fetch_url" => {
            let url = args.get("url").and_then(|v| v.as_str()).unwrap_or("").trim();
            if !url.starts_with("http://") && !url.starts_with("https://") {
                return "Error: fetch_url URL must start with http:// or https://".into();
            }
            match http
                .get(url)
                .timeout(std::time::Duration::from_secs(15))
                .send()
                .await
            {
                Ok(resp) => {
                    let status = resp.status();
                    let raw = resp.text().await.unwrap_or_default();
                    let text = strip_html_tags(&raw);
                    format!("HTTP {}\n{}", status, text.chars().take(6000).collect::<String>())
                }
                Err(e) => format!("Failed fetching {}: {}", url, e),
            }
        }
        "mcp_call" => {
            let server_id = args.get("server").and_then(|v| v.as_str()).unwrap_or("").trim();
            let tool_name = args.get("tool").and_then(|v| v.as_str()).unwrap_or("").trim();
            let tool_args = args.get("arguments").cloned().unwrap_or_else(|| json!({}));
            let Some(server) = mcp_registry.get(server_id) else {
                return format!(
                    "Error: MCP server '{}' not found or disabled. Configure it under Folders & Connect -> Connected MCP Servers.",
                    server_id
                );
            };
            match call_mcp_tool(&server, tool_name, tool_args).await {
                Ok(out) => out,
                Err(e) => format!("MCP call failed ({}::{}): {}", server_id, tool_name, e),
            }
        }
        other => format!("Unknown tool: {}", other),
    }
}

pub fn parse_tool_json(raw: &str) -> Option<(String, Value)> {
    let cleaned = strip_think_blocks(raw);
    let trimmed = cleaned.trim();
    let start = trimmed.find('{')?;
    let slice = &trimmed[start..];
    let mut stream = serde_json::Deserializer::from_str(slice).into_iter::<Value>();
    while let Some(Ok(v)) = stream.next() {
        if let Some(tool) = v.get("tool").and_then(|t| t.as_str()) {
            let args = v.get("args").cloned().unwrap_or_else(|| json!({}));
            return Some((tool.to_string(), args));
        }
    }
    None
}

fn build_compact_diff(rel: &str, old: &str, new: &str) -> String {
    if old.is_empty() {
        let lines: Vec<String> = new.lines().take(60).map(|l| format!("+ {}", l)).collect();
        return format!("--- /dev/null\n+++ {}\n{}", rel, lines.join("\n"));
    }
    let old_lines: Vec<&str> = old.lines().collect();
    let new_lines: Vec<&str> = new.lines().collect();
    let mut out = vec![format!("--- a/{}", rel), format!("+++ b/{}", rel)];
    let max_len = old_lines.len().max(new_lines.len());
    for i in 0..max_len {
        let o = old_lines.get(i).copied();
        let n = new_lines.get(i).copied();
        if o != n {
            if let Some(ol) = o {
                out.push(format!("-{}", ol));
            }
            if let Some(nl) = n {
                out.push(format!("+{}", nl));
            }
        }
        if out.len() >= 80 {
            out.push("... (truncated)".to_string());
            break;
        }
    }
    out.join("\n")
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

pub fn strip_html_tags(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut in_tag = false;
    for ch in input.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => {
                in_tag = false;
                out.push(' ');
            }
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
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

    #[test]
    fn parses_tool_json_with_think_tags() {
        let raw = "<think>Let me inspect the workspace first {not json}</think>\n{\"tool\":\"list_files\",\"args\":{}}";
        let (tool, _) = parse_tool_json(raw).unwrap();
        assert_eq!(tool, "list_files");
    }

    #[test]
    fn parses_first_tool_json_when_model_emits_multiple() {
        let raw = "{\"tool\":\"list_files\",\"args\":{}}\n{\"tool\":\"read_file\",\"args\":{\"path\":\"a.py\"}}";
        let (tool, _) = parse_tool_json(raw).unwrap();
        assert_eq!(tool, "list_files");
    }

    #[test]
    fn collect_sandbox_modified_edits_detects_changes_and_new_files() {
        let base = std::env::temp_dir().join(format!("locail-diff-{}", uuid::Uuid::new_v4()));
        let ws = base.join("ws");
        let sb = base.join("sb");
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::create_dir_all(&sb).unwrap();
        std::fs::write(ws.join("a.py"), "x = 1\n").unwrap();
        std::fs::write(sb.join("a.py"), "x = 2\n").unwrap();
        std::fs::write(sb.join("b.py"), "y = 3\n").unwrap();

        let edits = collect_sandbox_modified_edits(&ws, &sb);
        assert_eq!(edits.len(), 2);
        assert_eq!(edits[0].relative_path, "a.py");
        assert!(edits[0].diff_preview.contains("-x = 1"));
        assert!(edits[0].diff_preview.contains("+x = 2"));
        assert_eq!(edits[1].relative_path, "b.py");

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn strips_html_tags_for_fetch_url() {
        let html = "<html><body><h1>Hello</h1><p>World &amp; AI</p></body></html>";
        let plain = strip_html_tags(html);
        assert_eq!(plain, "Hello World &amp; AI");
    }
}
