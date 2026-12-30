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
    /// "sandbox" (default) | "auto_apply_verified" | "direct"
    #[serde(default = "default_permission_mode")]
    pub permission_mode: String,
    #[serde(default)]
    pub run_id: Option<String>,
    #[serde(default)]
    pub test_gated_escalate: bool,
    #[serde(default)]
    pub temperature: Option<f32>,
}

fn default_agent_model() -> String {
    "coder-fast".to_string()
}
fn default_max_steps() -> usize {
    6
}
fn default_permission_mode() -> String {
    "sandbox".to_string()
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
    pub permission_mode: String,
    pub applied_to_zone1: bool,
    pub checkpoint_id: Option<String>,
}

/// Checkpoint metadata stored in `<cache_root>/checkpoints/<checkpoint_id>/manifest.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointManifest {
    pub checkpoint_id: String,
    pub workspace: String,
    pub files: Vec<CheckpointFileEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointFileEntry {
    pub relative_path: String,
    pub was_new: bool,
    pub backup_name: Option<String>,
}

/// Rejects empty paths, `..`, rooted paths (`/foo`, `\foo`), and Windows drive prefixes (`C:\...`).
pub fn is_safe_relative_path(rel: &str) -> bool {
    let trimmed = rel.trim();
    if trimmed.is_empty() || trimmed.starts_with('/') || trimmed.starts_with('\\') || trimmed.contains(':') {
        return false;
    }
    let p = Path::new(trimmed);
    if p.is_absolute() {
        return false;
    }
    let mut has_normal = false;
    for comp in p.components() {
        match comp {
            std::path::Component::Normal(_) => has_normal = true,
            std::path::Component::CurDir => {}
            _ => return false,
        }
    }
    has_normal
}

/// Backs up a file before direct/auto mutation so any agent turn can be undone in one click.
pub fn backup_file_for_checkpoint(
    zones: &StorageZones,
    checkpoint_id: &str,
    workspace: &Path,
    rel: &str,
) -> Result<()> {
    if !is_safe_relative_path(rel) {
        anyhow::bail!("unsafe relative path: {}", rel);
    }
    let cp_dir = zones.cache_root.join("checkpoints").join(checkpoint_id);
    std::fs::create_dir_all(&cp_dir)?;
    let manifest_path = cp_dir.join("manifest.json");
    let mut manifest: CheckpointManifest = std::fs::read_to_string(&manifest_path)
        .ok()
        .and_then(|r| serde_json::from_str(&r).ok())
        .unwrap_or(CheckpointManifest {
            checkpoint_id: checkpoint_id.to_string(),
            workspace: workspace.display().to_string(),
            files: Vec::new(),
        });

    if manifest.files.iter().any(|f| f.relative_path == rel) {
        return Ok(());
    }

    let orig = workspace.join(rel);
    if orig.is_file() {
        let backup_name = format!("f-{}.bak", manifest.files.len());
        std::fs::copy(&orig, cp_dir.join(&backup_name))?;
        manifest.files.push(CheckpointFileEntry {
            relative_path: rel.to_string(),
            was_new: false,
            backup_name: Some(backup_name),
        });
    } else {
        manifest.files.push(CheckpointFileEntry {
            relative_path: rel.to_string(),
            was_new: true,
            backup_name: None,
        });
    }
    std::fs::write(manifest_path, serde_json::to_string_pretty(&manifest)?)?;
    Ok(())
}

/// Restores all files touched by `checkpoint_id` (and removes files that were newly created).
pub fn restore_checkpoint(zones: &StorageZones, checkpoint_id: &str) -> Result<Vec<String>> {
    if checkpoint_id.contains("..") || checkpoint_id.contains('/') || checkpoint_id.contains('\\') {
        anyhow::bail!("invalid checkpoint_id");
    }
    let cp_dir = zones.cache_root.join("checkpoints").join(checkpoint_id);
    let manifest_path = cp_dir.join("manifest.json");
    let raw = std::fs::read_to_string(&manifest_path)
        .with_context(|| format!("checkpoint '{}' not found", checkpoint_id))?;
    let manifest: CheckpointManifest = serde_json::from_str(&raw)?;
    let ws = PathBuf::from(&manifest.workspace);
    let mut restored = Vec::new();

    for entry in &manifest.files {
        let target = ws.join(&entry.relative_path);
        if entry.was_new {
            if target.exists() {
                let _ = std::fs::remove_file(&target);
            }
        } else if let Some(ref bak) = entry.backup_name {
            let bak_path = cp_dir.join(bak);
            if bak_path.is_file() {
                if let Some(parent) = target.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                std::fs::copy(&bak_path, &target)?;
            }
        }
        restored.push(entry.relative_path.clone());
    }
    let _ = std::fs::remove_dir_all(&cp_dir);
    Ok(restored)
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
    run_autonomous_agent_with_events(config, registry, zones, learning, mcp_registry, http, req, None, None).await
}

pub async fn run_autonomous_agent_with_events(
    config: &MeshConfig,
    registry: &PeerRegistry,
    zones: &StorageZones,
    learning: &LearningStore,
    mcp_registry: &McpRegistry,
    http: &reqwest::Client,
    req: &AgentRunRequest,
    event_tx: Option<tokio::sync::mpsc::UnboundedSender<Value>>,
    mut cancel_rx: Option<tokio::sync::watch::Receiver<bool>>,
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
                .unwrap_or(true);
            if !id_ok {
                continue;
            }
            if let Some(matched) = srv.models.iter().find(|m| {
                *m == &target_model_id
                    || m.eq_ignore_ascii_case(&target_model_id)
                    || m.rsplit('/').next().map(|s| s.eq_ignore_ascii_case(&target_model_id)).unwrap_or(false)
            }) {
                live_runtime_target = Some((
                    format!("{} ({})", node.name, srv.label),
                    format!("{}/v1/chat/completions", srv.endpoint.trim_end_matches('/')),
                    matched.clone(),
                ));
                break 'outer;
            }
        }
    }

    let (routed_name, llm_url, resolved_model) = if let Some(rt) = live_runtime_target {
        rt
    } else if explicit_server_id.is_some() {
        anyhow::bail!(
            "Selected local runtime model '{}' is not currently reachable on any node. Make sure Unsloth / LM Studio / Ollama is running and loaded.",
            req.model
        );
    } else {
        // Prefer active local/pooled llama-server on :8080 first; otherwise best_idle_llm_node
        let target_node = if local_node.llm_reachable
            && local_node
                .llm_endpoint
                .as_deref()
                .map(|u| u.contains(":8080"))
                .unwrap_or(false)
        {
            Some(local_node.clone())
        } else {
            registry
                .best_idle_llm_node(Some(&req.model))
                .await
                .or(registry.best_idle_llm_node(None).await)
        };

        if let Some(target_node) = target_node {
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
        } else {
            let mut fallback_runtime = None;
            'rt_fallback: for node in &ranked_nodes {
                if node.status == NodeStatus::Offline {
                    continue;
                }
                for srv in &node.discovered_servers {
                    if let Some(loaded) = srv.loaded_models.first() {
                        fallback_runtime = Some((
                            format!("{} ({})", node.name, srv.label),
                            format!("{}/v1/chat/completions", srv.endpoint.trim_end_matches('/')),
                            loaded.clone(),
                        ));
                        break 'rt_fallback;
                    }
                }
            }
            if let Some(rt) = fallback_runtime {
                rt
            } else {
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
            }
        }
    };

    let perm_mode = match req.permission_mode.as_str() {
        "direct" | "auto_apply_verified" => req.permission_mode.clone(),
        _ => "sandbox".to_string(),
    };
    let is_direct = perm_mode == "direct";

    let mut sandbox_opt = if is_direct {
        None
    } else {
        let z_clone = zones.clone();
        let ws_clone = req.workspace.clone();
        Some(
            tokio::task::spawn_blocking(move || {
                EphemeralSandbox::create(&z_clone, Some(&ws_clone), true)
            })
            .await
            .context("sandbox creation task panicked")??,
        )
    };
    let run_id = sandbox_opt
        .as_ref()
        .map(|s| s.run_id.clone())
        .unwrap_or_else(|| format!("run-{}", &uuid::Uuid::new_v4().to_string()[..8]));
    let exec_root: PathBuf = sandbox_opt
        .as_ref()
        .map(|s| s.root.clone())
        .unwrap_or_else(|| req.workspace.clone());
    let checkpoint_id_candidate = format!("cp-{}", run_id);

    if let Some(ref tx) = event_tx {
        let _ = tx.send(json!({
            "event": "start",
            "run_id": run_id,
            "routed_node": routed_name,
            "permission_mode": perm_mode
        }));
    }

    // Snapshot existing images so we only harvest NEWLY created plots/screenshots
    let pre_existing_images = collect_image_paths(&exec_root);

    let workflow_intent = crate::classify_workflow_intent(&req.goal);
    let read_only_intent = workflow_intent.is_read_only();

    let mode_desc = if read_only_intent {
        "READ-ONLY MODE: The user is asking for explanation, review, or planning. NEVER edit or create files (`write_file` and `edit_file` are disabled for this run). Inspect files with `list_files`/`read_file` and report structured findings with `file:line` citations."
    } else if is_direct {
        "You are operating DIRECTLY on the user's granted Zone 1 project (a checkpoint is saved before each edit for one-click undo)."
    } else {
        "You are running inside an isolated Zone 3 sandbox clone of the user's project."
    };

    let mut system_prompt = format!(
        r#"You are locAIl Autonomous Agent. {}
You must solve the user's goal step-by-step using ONE tool call per turn.
Prefer native function/tool calls when available; otherwise respond with ONLY ONE JSON object (no markdown fences, no <think> prose, NEVER multiple JSON objects):
1. {{"tool":"list_files","args":{{}}}}
2. {{"tool":"read_file","args":{{"path":"relative/path","start_line":1,"end_line":200}}}}
3. {{"tool":"grep_search","args":{{"query":"symbol or text","glob":"optional ext e.g. rs"}}}}
4. {{"tool":"scout_repo","args":{{"question":"focused question to isolate context"}}}}
5. {{"tool":"edit_file","args":{{"path":"relative/path","target":"exact old text","replacement":"new text"}}}}
6. {{"tool":"write_file","args":{{"path":"relative/path","content":"full file text"}}}}
7. {{"tool":"run_command","args":{{"cmd":"shell command to run tests, python scripts, or playwright"}}}}
8. {{"tool":"open_browser","args":{{"url":"https://example.com"}}}}
9. {{"tool":"fetch_url","args":{{"url":"https://example.com"}}}}
10. {{"tool":"mcp_call","args":{{"server":"server_id","tool":"tool_name","arguments":{{}}}}}}
11. {{"tool":"finish","args":{{"summary":"concise summary of what was done and verified"}}}}

Prefer `grep_search` + line-ranged `read_file` before editing, and `edit_file` for surgical edits. Always verify edits with `run_command` when appropriate before calling `finish`."#,
        mode_desc
    );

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

    if let Some(ws_rules) = crate::load_workspace_instructions(&req.workspace) {
        system_prompt.push_str("\n\n");
        system_prompt.push_str(&ws_rules);
    }

    if let Some(pb) = learning.playbook_for_intent(workflow_intent.as_str()) {
        system_prompt.push_str("\n\n");
        system_prompt.push_str(&pb);
    }

    if let Some((distilled, _, _)) = learning.build_distilled_system_prompt(&req.goal) {
        system_prompt.push_str("\n\n");
        system_prompt.push_str(&distilled);
    }

    let mut dummy_modified = Vec::new();
    let initial_files = execute_sandbox_tool(&exec_root, "list_files", &json!({}), &mut dummy_modified, http, mcp_registry).await;
    let mut messages = vec![
        json!({ "role": "system", "content": system_prompt }),
        json!({
            "role": "user",
            "content": format!(
                "Goal: {}\n\nWorkspace path: {}\nInitial workspace files:\n{}",
                req.goal,
                req.workspace.display(),
                initial_files
            )
        }),
    ];

    let mut steps = Vec::new();
    let mut modified_paths: Vec<String> = Vec::new();
    let mut final_summary = String::new();
    let mut any_cmd_failed = false;
    let mut last_failed_output = String::new();
    let mut nudged_tool_use = false;
    let mut created_checkpoint = false;
    let max_steps = req.max_steps.clamp(1, 12);
    let tools_schema = build_agent_tools_schema();
    let temp = req.temperature.unwrap_or(0.1);

    for step_idx in 1..=max_steps {
        if let Some(ref rx) = cancel_rx {
            if *rx.borrow() {
                final_summary = format!("Stopped by user after {} step(s).", steps.len());
                break;
            }
        }
        let payload = json!({
            "model": resolved_model,
            "messages": messages,
            "tools": tools_schema,
            "tool_choice": "auto",
            "temperature": temp,
            "max_tokens": 8192,
            "stream": false
        });
        let resp = if let Some(ref mut rx) = cancel_rx {
            tokio::select! {
                _ = rx.changed() => {
                    final_summary = format!("Stopped by user after {} step(s).", steps.len());
                    break;
                }
                r = http.post(&llm_url).json(&payload).send() => {
                    r.with_context(|| format!("failed calling local LLM at {}", llm_url))?.error_for_status()?
                }
            }
        } else {
            http.post(&llm_url)
                .json(&payload)
                .send()
                .await
                .with_context(|| format!("failed calling local LLM at {}", llm_url))?
                .error_for_status()?
        };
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

        // Prefer native OpenAI `tool_calls[0]`, then Qwen XML `<tool_call>`, then raw JSON fallback
        let parsed = parse_native_tool_call(&body)
            .or_else(|| parse_xml_tool_call(&reply))
            .or_else(|| parse_tool_json(&reply));
        let Some((tool, args)) = parsed else {
            if step_idx == 1 && !nudged_tool_use && !reply.is_empty() {
                nudged_tool_use = true;
                messages.push(json!({ "role": "assistant", "content": reply }));
                messages.push(json!({
                    "role": "user",
                    "content": "You DO have full access to the granted workspace via locAIl tools. Do not say you lack filesystem access. Respond with ONE tool call (e.g. {\"tool\":\"read_file\",\"args\":{\"path\":\"...\"}} or {\"tool\":\"finish\",\"args\":{\"summary\":\"...\"}})."
                }));
                continue;
            }
            final_summary = reply;
            break;
        };

        messages.push(json!({
            "role": "assistant",
            "content": if reply.is_empty() { json!({"tool": tool, "args": args}).to_string() } else { reply.clone() }
        }));

        if tool == "finish" {
            final_summary = args
                .get("summary")
                .and_then(|v| v.as_str())
                .unwrap_or("Completed.")
                .to_string();
            let trace = AgentStepTrace {
                step: step_idx,
                tool,
                args,
                output_preview: final_summary.clone(),
            };
            if let Some(ref tx) = event_tx {
                let _ = tx.send(json!({ "event": "step", "step": trace }));
            }
            steps.push(trace);
            break;
        }

        // In direct mode, snapshot any target file BEFORE mutating Zone 1
        if is_direct && (tool == "write_file" || tool == "edit_file") {
            if let Some(rel) = args.get("path").and_then(|v| v.as_str()) {
                let clean = rel.trim().trim_start_matches('/');
                if is_safe_relative_path(clean) {
                    if backup_file_for_checkpoint(zones, &checkpoint_id_candidate, &req.workspace, clean).is_ok() {
                        created_checkpoint = true;
                    }
                }
            }
        }

        let tool_output = if read_only_intent && (tool == "write_file" || tool == "edit_file") {
            "Blocked (READ-ONLY workflow intent): Do not edit files for explain/review/plan requests. Use read_file/list_files and call `finish` with your findings.".to_string()
        } else {
            execute_sandbox_tool(
                &exec_root,
                &tool,
                &args,
                &mut modified_paths,
                http,
                mcp_registry,
            )
            .await
        };
        if tool == "run_command" && tool_output.starts_with("exit_code=") && !tool_output.starts_with("exit_code=0") {
            any_cmd_failed = true;
            last_failed_output = tool_output.chars().take(1800).collect();
        }
        let preview: String = tool_output.chars().take(1500).collect();

        let trace = AgentStepTrace {
            step: step_idx,
            tool: tool.clone(),
            args,
            output_preview: preview.clone(),
        };
        if let Some(ref tx) = event_tx {
            let _ = tx.send(json!({ "event": "step", "step": trace }));
        }
        steps.push(trace);

        messages.push(json!({
            "role": "user",
            "content": format!("Tool `{}` output:\n{}\n\nDecide next tool call.", tool, preview)
        }));
    }

    if final_summary.is_empty() {
        final_summary = format!("Completed {} autonomous step(s).", steps.len());
    }

    // Collect proposed edits
    let mut proposed_edits = Vec::new();
    for rel in &modified_paths {
        let p = exec_root.join(rel);
        if let Ok(content) = tokio::fs::read_to_string(&p).await {
            let orig_path = if is_direct && created_checkpoint {
                zones
                    .cache_root
                    .join("checkpoints")
                    .join(&checkpoint_id_candidate)
                    .join("manifest.json")
            } else {
                req.workspace.join(rel)
            };
            let orig = if is_direct {
                String::new()
            } else {
                tokio::fs::read_to_string(&orig_path).await.unwrap_or_default()
            };
            let diff_preview = if is_direct {
                format!("(Applied directly to Zone 1: {})", rel)
            } else {
                build_compact_diff(rel, &orig, &content)
            };
            proposed_edits.push(ProposedEdit {
                relative_path: rel.clone(),
                content,
                diff_preview,
            });
        }
    }

    let mut applied_to_zone1 = is_direct && !modified_paths.is_empty();
    let mut checkpoint_id = if created_checkpoint {
        Some(checkpoint_id_candidate.clone())
    } else {
        None
    };

    // In `auto_apply_verified`, apply Zone 3 edits to Zone 1 automatically ONLY if no command failed
    if perm_mode == "auto_apply_verified" && !proposed_edits.is_empty() && !any_cmd_failed {
        for edit in &proposed_edits {
            let _ = backup_file_for_checkpoint(
                zones,
                &checkpoint_id_candidate,
                &req.workspace,
                &edit.relative_path,
            );
            let dest = req.workspace.join(&edit.relative_path);
            if let Some(parent) = dest.parent() {
                let _ = tokio::fs::create_dir_all(parent).await;
            }
            let _ = tokio::fs::write(&dest, &edit.content).await;
        }
        applied_to_zone1 = true;
        checkpoint_id = Some(checkpoint_id_candidate.clone());
    }

    // Harvest any newly generated visual artifacts (Playwright screenshots, matplotlib plots)
    let artifacts = harvest_visual_artifacts(zones, &run_id, &exec_root, &pre_existing_images);

    // Test-gated escalation: if local verification failed and caller enabled `test_gated_escalate`,
    // send ONLY the compact diffs + failing test traceback to the frontier CLI inside the sandbox.
    if req.test_gated_escalate && any_cmd_failed && !read_only_intent {
        if let Some(cli) = fallback_cli {
            let diffs: String = proposed_edits
                .iter()
                .map(|e| format!("File: {}\n{}", e.relative_path, e.diff_preview))
                .collect::<Vec<_>>()
                .join("\n\n");
            let esc_goal = format!(
                "Local tests failed after attempting: {}\n\nCompact Diffs:\n{}\n\nFailing Command Output:\n{}\n\nFix the remaining failure and re-run verification.",
                req.goal,
                if diffs.is_empty() { "(no edits yet)".to_string() } else { diffs },
                last_failed_output
            );
            let mut esc_req = req.clone();
            esc_req.goal = esc_goal;
            let _ = sandbox_opt.as_mut().map(|s| s.cleanup_now());
            return run_frontier_cli_agent(
                zones,
                &cli.id,
                &cli.binary_or_path,
                &esc_req,
                Some(format!("{} (test-gated)", cli.id)),
            )
            .await;
        }
    }

    let cleaned_up = sandbox_opt.as_mut().map(|s| s.cleanup_now()).unwrap_or(true);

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
        permission_mode: perm_mode,
        applied_to_zone1,
        checkpoint_id,
    })
}

async fn run_frontier_cli_agent(
    zones: &StorageZones,
    cli_id: &str,
    cli_bin: &str,
    req: &AgentRunRequest,
    escalated_to: Option<String>,
) -> Result<AgentRunResult> {
    let z_clone = zones.clone();
    let ws_clone = req.workspace.clone();
    let mut sandbox = tokio::task::spawn_blocking(move || {
        EphemeralSandbox::create(&z_clone, Some(&ws_clone), true)
    })
    .await
    .context("sandbox creation task panicked")??;
    let run_id = sandbox.run_id.clone();
    let pre_existing_images = collect_image_paths(&sandbox.root);

    let prompt = format!(
        "You are running inside an isolated Zone 3 sandbox clone of the project at {}. \
         Complete the following goal, edit files directly in this directory, and run tests to verify:\n\nGoal: {}",
        sandbox.root.display(),
        req.goal
    );

    let mut cmd = Command::new(cli_bin);
    cmd.args(["-p", &prompt, "--output-format", "json"])
        .current_dir(&sandbox.root)
        .kill_on_drop(true);
    let out = tokio::time::timeout(std::time::Duration::from_secs(600), cmd.output())
        .await
        .with_context(|| format!("frontier CLI '{}' timed out after 600s", cli_bin))?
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

    let ws_for_diff = req.workspace.clone();
    let sb_for_diff = sandbox.root.clone();
    let proposed_edits = tokio::task::spawn_blocking(move || {
        collect_sandbox_modified_edits(&ws_for_diff, &sb_for_diff)
    })
    .await
    .unwrap_or_default();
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
        permission_mode: req.permission_mode.clone(),
        applied_to_zone1: false,
        checkpoint_id: None,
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
        if entry.metadata().map(|m| m.len() > 2 * 1024 * 1024).unwrap_or(false) {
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
            let rel = args
                .get("path")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .trim_start_matches('/');
            if !is_safe_relative_path(rel) {
                return "Error: invalid path".into();
            }
            let start_line = args
                .get("start_line")
                .and_then(|v| v.as_u64())
                .unwrap_or(1)
                .max(1) as usize;
            let end_line = args
                .get("end_line")
                .and_then(|v| v.as_u64())
                .unwrap_or((start_line + 199) as u64)
                .max(start_line as u64) as usize;
            match tokio::fs::read_to_string(root.join(rel)).await {
                Ok(c) => {
                    let lines: Vec<&str> = c.lines().collect();
                    let total = lines.len();
                    if total == 0 {
                        return "(empty file)".into();
                    }
                    let from = (start_line - 1).min(total);
                    let to = end_line.min(total);
                    let mut out: String = lines[from..to]
                        .iter()
                        .enumerate()
                        .map(|(i, l)| format!("L{}: {}", from + i + 1, l))
                        .collect::<Vec<_>>()
                        .join("\n");
                    if out.len() > 12000 {
                        out = out.chars().take(12000).collect();
                    }
                    format!("{}\n(showing lines {}-{} of {})", out, from + 1, to, total)
                }
                Err(e) => format!("Error reading {}: {}", rel, e),
            }
        }
        "grep_search" => {
            let query = args.get("query").and_then(|v| v.as_str()).unwrap_or("").trim();
            let glob_ext = args.get("glob").and_then(|v| v.as_str()).unwrap_or("").trim().trim_start_matches('.').to_ascii_lowercase();
            if query.is_empty() {
                return "Error: grep_search requires a non-empty query".into();
            }
            let q_lower = query.to_ascii_lowercase();
            let skip = [".git", "target", "node_modules", ".venv", "dist", "__pycache__"];
            let mut hits = Vec::new();
            for entry in WalkDir::new(root)
                .max_depth(5)
                .into_iter()
                .filter_entry(|e| {
                    let name = e.file_name().to_string_lossy();
                    !(e.file_type().is_dir() && skip.contains(&name.as_ref()))
                })
                .flatten()
            {
                if hits.len() >= 60 {
                    break;
                }
                let p = entry.path();
                if !p.is_file() {
                    continue;
                }
                if !glob_ext.is_empty() {
                    let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
                    if ext != glob_ext {
                        continue;
                    }
                }
                if entry.metadata().map(|m| m.len() > 2 * 1024 * 1024).unwrap_or(false) {
                    continue;
                }
                let Ok(content) = std::fs::read_to_string(p) else {
                    continue;
                };
                let rel = p.strip_prefix(root).unwrap_or(p).to_string_lossy().replace('\\', "/");
                for (idx, line) in content.lines().enumerate() {
                    if line.to_ascii_lowercase().contains(&q_lower) {
                        let snippet: String = line.trim().chars().take(160).collect();
                        hits.push(format!("{}:{}: {}", rel, idx + 1, snippet));
                        if hits.len() >= 60 {
                            break;
                        }
                    }
                }
            }
            if hits.is_empty() {
                format!("No matches for '{}'", query)
            } else {
                hits.join("\n")
            }
        }
        "scout_repo" => {
            let question = args.get("question").and_then(|v| v.as_str()).unwrap_or("").trim();
            let skip = [".git", "target", "node_modules", ".venv", "dist", "__pycache__"];
            let words: Vec<String> = question
                .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .filter(|w| w.len() >= 3)
                .map(|w| w.to_ascii_lowercase())
                .take(6)
                .collect();
            let mut hits = Vec::new();
            for entry in WalkDir::new(root)
                .max_depth(5)
                .into_iter()
                .filter_entry(|e| {
                    let name = e.file_name().to_string_lossy();
                    !(e.file_type().is_dir() && skip.contains(&name.as_ref()))
                })
                .flatten()
            {
                if hits.len() >= 25 {
                    break;
                }
                let p = entry.path();
                if !p.is_file() {
                    continue;
                }
                if entry.metadata().map(|m| m.len() > 2 * 1024 * 1024).unwrap_or(false) {
                    continue;
                }
                let Ok(content) = std::fs::read_to_string(p) else {
                    continue;
                };
                let rel = p.strip_prefix(root).unwrap_or(p).to_string_lossy().replace('\\', "/");
                for (idx, line) in content.lines().enumerate() {
                    let lower = line.to_ascii_lowercase();
                    if words.iter().any(|w| lower.contains(w)) {
                        let snippet: String = line.trim().chars().take(140).collect();
                        hits.push(format!("{}:{}: {}", rel, idx + 1, snippet));
                        if hits.len() >= 25 {
                            break;
                        }
                    }
                }
            }
            if hits.is_empty() {
                "Scout found no matching lines.".into()
            } else {
                format!("Scout digest for '{}':\n{}", question, hits.join("\n"))
            }
        }
        "edit_file" => {
            let rel = args
                .get("path")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .trim_start_matches('/');
            let target = args.get("target").and_then(|v| v.as_str()).unwrap_or("");
            let replacement = args.get("replacement").and_then(|v| v.as_str()).unwrap_or("");
            if !is_safe_relative_path(rel) || target.is_empty() {
                return "Error: edit_file requires non-empty safe relative path and target".into();
            }
            let dest = root.join(rel);
            let Ok(existing) = tokio::fs::read_to_string(&dest).await else {
                return format!("Error reading {} for edit_file", rel);
            };
            if !existing.contains(target) {
                return format!("Error: target snippet not found in {}", rel);
            }
            let updated = existing.replacen(target, replacement, 1);
            match tokio::fs::write(&dest, &updated).await {
                Ok(_) => {
                    if !modified_paths.iter().any(|p| p == rel) {
                        modified_paths.push(rel.to_string());
                    }
                    format!("Applied surgical edit to {}.", rel)
                }
                Err(e) => format!("Error writing {}: {}", rel, e),
            }
        }
        "write_file" => {
            let rel = args
                .get("path")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .trim_start_matches('/');
            let content = args.get("content").and_then(|v| v.as_str()).unwrap_or("");
            if !is_safe_relative_path(rel) {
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
            cmd.kill_on_drop(true);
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

fn build_agent_tools_schema() -> Value {
    json!([
        { "type": "function", "function": { "name": "list_files", "description": "List files in the project workspace", "parameters": { "type": "object", "properties": {} } } },
        { "type": "function", "function": { "name": "read_file", "description": "Read a line-numbered range from a file", "parameters": { "type": "object", "properties": { "path": { "type": "string" }, "start_line": { "type": "integer" }, "end_line": { "type": "integer" } }, "required": ["path"] } } },
        { "type": "function", "function": { "name": "grep_search", "description": "Search for text across workspace files with file:line hits", "parameters": { "type": "object", "properties": { "query": { "type": "string" }, "glob": { "type": "string" } }, "required": ["query"] } } },
        { "type": "function", "function": { "name": "scout_repo", "description": "Read-only context-isolated repo scout returning compact file:line hits", "parameters": { "type": "object", "properties": { "question": { "type": "string" } }, "required": ["question"] } } },
        { "type": "function", "function": { "name": "edit_file", "description": "Surgical search/replace edit in a file", "parameters": { "type": "object", "properties": { "path": { "type": "string" }, "target": { "type": "string" }, "replacement": { "type": "string" } }, "required": ["path", "target", "replacement"] } } },
        { "type": "function", "function": { "name": "write_file", "description": "Write or overwrite a file", "parameters": { "type": "object", "properties": { "path": { "type": "string" }, "content": { "type": "string" } }, "required": ["path", "content"] } } },
        { "type": "function", "function": { "name": "run_command", "description": "Run a shell command inside the workspace", "parameters": { "type": "object", "properties": { "cmd": { "type": "string" } }, "required": ["cmd"] } } },
        { "type": "function", "function": { "name": "open_browser", "description": "Open a URL in the default OS browser", "parameters": { "type": "object", "properties": { "url": { "type": "string" } }, "required": ["url"] } } },
        { "type": "function", "function": { "name": "fetch_url", "description": "Fetch a web page as plain text", "parameters": { "type": "object", "properties": { "url": { "type": "string" } }, "required": ["url"] } } },
        { "type": "function", "function": { "name": "mcp_call", "description": "Invoke a tool on a configured external MCP server", "parameters": { "type": "object", "properties": { "server": { "type": "string" }, "tool": { "type": "string" }, "arguments": { "type": "object" } }, "required": ["server", "tool"] } } },
        { "type": "function", "function": { "name": "finish", "description": "Finish the task with a concise summary", "parameters": { "type": "object", "properties": { "summary": { "type": "string" } }, "required": ["summary"] } } }
    ])
}

pub fn parse_native_tool_call(body: &Value) -> Option<(String, Value)> {
    let tc = body.pointer("/choices/0/message/tool_calls/0")?;
    let name = tc.pointer("/function/name")?.as_str()?.to_string();
    let args_val = tc.pointer("/function/arguments")?;
    let args = match args_val {
        Value::String(s) => serde_json::from_str::<Value>(s).unwrap_or_else(|_| json!({})),
        other => other.clone(),
    };
    Some((name, args))
}

pub fn parse_xml_tool_call(raw: &str) -> Option<(String, Value)> {
    let cleaned = strip_think_blocks(raw);
    let tc_start = cleaned.find("<tool_call>")?;
    let after_tc = &cleaned[tc_start + "<tool_call>".len()..];
    let body = match after_tc.find("</tool_call>") {
        Some(end) => &after_tc[..end],
        None => after_tc,
    }
    .trim();

    // Format A: <tool_call>{"name":"...", "arguments":{...}}</tool_call>
    if body.starts_with('{') {
        if let Ok(v) = serde_json::from_str::<Value>(body) {
            if let Some(name) = v.get("name").and_then(|n| n.as_str()) {
                let args = v
                    .get("arguments")
                    .or_else(|| v.get("args"))
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                return Some((name.to_string(), args));
            }
            if let Some(name) = v.get("tool").and_then(|n| n.as_str()) {
                let args = v.get("args").cloned().unwrap_or_else(|| json!({}));
                return Some((name.to_string(), args));
            }
        }
    }

    // Format B: <function=name><parameter=key>val</parameter>...</function>
    let fn_start = body.find("<function=")?;
    let rest_fn = &body[fn_start + "<function=".len()..];
    let fn_gt = rest_fn.find('>')?;
    let fn_name = rest_fn[..fn_gt].trim().to_string();
    if fn_name.is_empty() {
        return None;
    }

    let mut params_region = &rest_fn[fn_gt + 1..];
    if let Some(fn_end) = params_region.rfind("</function>") {
        params_region = &params_region[..fn_end];
    }

    let mut map = serde_json::Map::new();
    let mut cursor = params_region;
    while let Some(p_start) = cursor.find("<parameter=") {
        let after_p = &cursor[p_start + "<parameter=".len()..];
        let Some(p_gt) = after_p.find('>') else {
            break;
        };
        let key = after_p[..p_gt].trim().to_string();
        let val_start = &after_p[p_gt + 1..];
        let (raw_val, next_cursor) = match val_start.find("</parameter>") {
            Some(end_idx) => (&val_start[..end_idx], &val_start[end_idx + "</parameter>".len()..]),
            None => break,
        };
        let trimmed_val = raw_val
            .strip_prefix('\n')
            .unwrap_or(raw_val)
            .strip_suffix('\n')
            .unwrap_or(raw_val)
            .to_string();
        let parsed_val = if (trimmed_val.starts_with('{') && trimmed_val.ends_with('}'))
            || (trimmed_val.starts_with('[') && trimmed_val.ends_with(']'))
        {
            serde_json::from_str::<Value>(&trimmed_val).unwrap_or(Value::String(trimmed_val))
        } else {
            Value::String(trimmed_val)
        };
        map.insert(key, parsed_val);
        cursor = next_cursor;
    }

    Some((fn_name, Value::Object(map)))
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

    #[tokio::test]
    async fn grep_search_and_ranged_read_file_work() {
        let base = std::env::temp_dir().join(format!("locail-grep-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&base).unwrap();
        std::fs::write(base.join("sample.py"), "def alpha():\n    return 1\ndef beta():\n    return 42\n").unwrap();
        let http = reqwest::Client::new();
        let mcp = McpRegistry::new(&base);
        let mut modified = Vec::new();

        let hits = execute_sandbox_tool(&base, "grep_search", &json!({"query": "beta", "glob": "py"}), &mut modified, &http, &mcp).await;
        assert!(hits.contains("sample.py:3: def beta():"));

        let slice = execute_sandbox_tool(&base, "read_file", &json!({"path": "sample.py", "start_line": 2, "end_line": 3}), &mut modified, &http, &mcp).await;
        assert!(slice.contains("L2:     return 1"));
        assert!(slice.contains("L3: def beta():"));
        assert!(!slice.contains("L1:"));

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn parses_qwen_xml_tool_call() {
        let raw = "<tool_call>\n<function=write_file>\n<parameter=path>\nserver.py\n</parameter>\n<parameter=content>\nprint(1)\n</parameter>\n</function>\n</tool_call>";
        let (tool, args) = parse_xml_tool_call(raw).unwrap();
        assert_eq!(tool, "write_file");
        assert_eq!(args["path"], "server.py");
        assert_eq!(args["content"], "print(1)");
    }

    #[test]
    fn parses_native_openai_tool_call_and_restores_checkpoint() {
        let body = json!({
            "choices": [{
                "message": {
                    "tool_calls": [{
                        "function": {
                            "name": "edit_file",
                            "arguments": "{\"path\":\"a.py\",\"target\":\"1\",\"replacement\":\"2\"}"
                        }
                    }]
                }
            }]
        });
        let (tool, args) = parse_native_tool_call(&body).unwrap();
        assert_eq!(tool, "edit_file");
        assert_eq!(args["path"], "a.py");

        let tmp = std::env::temp_dir().join(format!("locail-cp-{}", uuid::Uuid::new_v4()));
        let ws = tmp.join("ws");
        let zones = StorageZones {
            cache_root: tmp.join("cache"),
            sandboxes_dir: tmp.join("runs"),
            traces_dir: tmp.join("traces"),
            models_dir: tmp.join("models"),
        };
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::write(ws.join("a.py"), "x = 1\n").unwrap();

        backup_file_for_checkpoint(&zones, "cp-test", &ws, "a.py").unwrap();
        backup_file_for_checkpoint(&zones, "cp-test", &ws, "new.py").unwrap();
        std::fs::write(ws.join("a.py"), "x = 999\n").unwrap();
        std::fs::write(ws.join("new.py"), "temp\n").unwrap();

        let restored = restore_checkpoint(&zones, "cp-test").unwrap();
        assert_eq!(restored.len(), 2);
        assert_eq!(std::fs::read_to_string(ws.join("a.py")).unwrap(), "x = 1\n");
        assert!(!ws.join("new.py").exists());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn safe_relative_path_blocks_traversal_and_drive_prefixes() {
        assert!(is_safe_relative_path("src/main.rs"));
        assert!(is_safe_relative_path("./Cargo.toml"));
        assert!(!is_safe_relative_path(""));
        assert!(!is_safe_relative_path("../etc/passwd"));
        assert!(!is_safe_relative_path("src/../../secret"));
        assert!(!is_safe_relative_path("/etc/passwd"));
        assert!(!is_safe_relative_path("\\Windows\\System32"));
        assert!(!is_safe_relative_path("C:\\Windows\\System32\\cmd.exe"));
    }
}
