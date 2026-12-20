use locail_core::{MeshConfig, StorageZones};
use locail_router::run_cli_adapter;
use locail_sandbox::{
    gc_audit, gc_sweep, run_ephemeral, run_ephemeral_test, EphemeralRunRequest,
    EphemeralTestRequest, TestTarget,
};
use locail_telemetry::sample_local_node;
use anyhow::Result;
use serde_json::{json, Value};
use std::path::PathBuf;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

/// Runs a standards-compliant stdio JSON-RPC 2.0 MCP server so Claude Code,
/// Antigravity, OpenCode, or Goose can call cluster routing, CLI delegation,
/// ephemeral sandboxes, automated test runners, and zero-clutter GC directly as tools.
pub async fn run_stdio_mcp(config: MeshConfig) -> Result<()> {
    let stdin = BufReader::new(tokio::io::stdin());
    let mut stdout = tokio::io::stdout();
    let mut lines = stdin.lines();
    let zones = StorageZones::resolve();
    let daemon_base = format!("http://127.0.0.1:{}", config.listen_port());
    let http = reqwest::Client::new();

    while let Some(line) = lines.next_line().await? {
        if line.trim().is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(_) => continue,
        };
        let id = req.get("id").cloned();
        let method = req.get("method").and_then(|m| m.as_str()).unwrap_or("");

        if id.is_none() {
            continue;
        }

        let response = match method {
            "initialize" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": { "tools": {} },
                    "serverInfo": {
                        "name": "locail-mcp",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                }
            }),
            "tools/list" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "tools": [
                        {
                            "name": "mesh_status",
                            "description": "Inspect live local and discovered LAN compute nodes (Mac, 4090, 3090, Linux), GPU/VRAM availability, and IDLE/BUSY gaming status.",
                            "inputSchema": { "type": "object", "properties": {} }
                        },
                        {
                            "name": "mesh_delegate_claude",
                            "description": "Delegate a prompt to the locally installed subscription-backed Claude Code CLI (claude -p).",
                            "inputSchema": {
                                "type": "object",
                                "properties": {
                                    "prompt": { "type": "string" },
                                    "cwd": { "type": "string" }
                                },
                                "required": ["prompt"]
                            }
                        },
                        {
                            "name": "mesh_delegate_agy",
                            "description": "Delegate a prompt to the locally installed subscription-backed Antigravity CLI (agy -p).",
                            "inputSchema": {
                                "type": "object",
                                "properties": {
                                    "prompt": { "type": "string" },
                                    "cwd": { "type": "string" }
                                },
                                "required": ["prompt"]
                            }
                        },
                        {
                            "name": "mesh_run_ephemeral",
                            "description": "Run a command or Python/uv data-analysis script inside a zero-clutter Zone 3 ephemeral sandbox (auto-deleted after use), optionally preferring an idle remote GPU peer.",
                            "inputSchema": {
                                "type": "object",
                                "properties": {
                                    "command": { "type": "array", "items": { "type": "string" } },
                                    "workspace": { "type": "string" },
                                    "prefer_remote_gpu": { "type": "boolean" }
                                },
                                "required": ["command"]
                            }
                        },
                        {
                            "name": "mesh_run_test",
                            "description": "Run an automated test suite (cli, web-playwright, desktop-gui, mobile-android, mobile-ios) inside an ephemeral Zone 3 sandbox; deletes everything on pass and saves a TTL-pruned failure trace on fail.",
                            "inputSchema": {
                                "type": "object",
                                "properties": {
                                    "target": { "type": "string", "enum": ["cli", "web-playwright", "desktop-gui", "mobile-android", "mobile-ios"] },
                                    "command": { "type": "array", "items": { "type": "string" } },
                                    "workspace": { "type": "string" }
                                },
                                "required": ["target", "command"]
                            }
                        },
                        {
                            "name": "mesh_gc",
                            "description": "Audit or sweep Zone 3 ephemeral sandboxes/traces and Zone 4 model caches (never touches Zone 1 user code/data).",
                            "inputSchema": {
                                "type": "object",
                                "properties": {
                                    "sweep": { "type": "boolean" },
                                    "sweep_models": { "type": "boolean" }
                                }
                            }
                        }
                    ]
                }
            }),
            "tools/call" => {
                let params = req.get("params").cloned().unwrap_or_default();
                let name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let args = params.get("arguments").cloned().unwrap_or_default();

                let result_text = match name {
                    "mesh_status" => {
                        match http.get(format!("{}/api/peers", daemon_base)).send().await {
                            Ok(resp) if resp.status().is_success() => {
                                resp.text().await.unwrap_or_else(|_| "[]".into())
                            }
                            _ => {
                                let local = sample_local_node("local", &config, false);
                                serde_json::to_string_pretty(&vec![local]).unwrap_or_default()
                            }
                        }
                    }
                    "mesh_delegate_claude" => {
                        let prompt = args.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
                        let cwd = args.get("cwd").and_then(|v| v.as_str());
                        match run_cli_adapter("claude", &config.cli_adapters.claude_bin, prompt, cwd)
                            .await
                        {
                            Ok(r) => serde_json::to_string_pretty(&r).unwrap_or_default(),
                            Err(e) => format!("Error invoking claude: {}", e),
                        }
                    }
                    "mesh_delegate_agy" => {
                        let prompt = args.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
                        let cwd = args.get("cwd").and_then(|v| v.as_str());
                        match run_cli_adapter("agy", &config.cli_adapters.agy_bin, prompt, cwd)
                            .await
                        {
                            Ok(r) => serde_json::to_string_pretty(&r).unwrap_or_default(),
                            Err(e) => format!("Error invoking agy: {}", e),
                        }
                    }
                    "mesh_run_ephemeral" => {
                        let command: Vec<String> = args
                            .get("command")
                            .and_then(|v| v.as_array())
                            .map(|arr| {
                                arr.iter()
                                    .filter_map(|x| x.as_str().map(|s| s.to_string()))
                                    .collect()
                            })
                            .unwrap_or_default();
                        let workspace = args
                            .get("workspace")
                            .and_then(|v| v.as_str())
                            .map(PathBuf::from);
                        let prefer_remote_gpu = args
                            .get("prefer_remote_gpu")
                            .and_then(|v| v.as_bool())
                            .unwrap_or(false);

                        if prefer_remote_gpu {
                            let payload = json!({
                                "command": command,
                                "workspace": workspace,
                                "prefer_remote_gpu": true
                            });
                            if let Ok(resp) = http
                                .post(format!("{}/api/dispatch/exec", daemon_base))
                                .json(&payload)
                                .send()
                                .await
                            {
                                if resp.status().is_success() {
                                    if let Ok(text) = resp.text().await {
                                        let mut out_line = serde_json::to_string(&json!({
                                            "jsonrpc": "2.0",
                                            "id": id,
                                            "result": { "content": [{ "type": "text", "text": text }] }
                                        }))?;
                                        out_line.push('\n');
                                        stdout.write_all(out_line.as_bytes()).await?;
                                        stdout.flush().await?;
                                        continue;
                                    }
                                }
                            }
                        }

                        let run_req = EphemeralRunRequest {
                            workspace,
                            command,
                            shell_command: None,
                            delete_after_use: true,
                            timeout_secs: Some(300),
                            sync_from_peer: None,
                            sync_folder_name: None,
                        };
                        match run_ephemeral(&zones, &run_req).await {
                            Ok(r) => serde_json::to_string_pretty(&r).unwrap_or_default(),
                            Err(e) => format!("Error running ephemeral sandbox: {}", e),
                        }
                    }
                    "mesh_run_test" => {
                        let target_str = args
                            .get("target")
                            .and_then(|v| v.as_str())
                            .unwrap_or("cli");
                        let target = match target_str {
                            "web-playwright" => TestTarget::WebPlaywright,
                            "desktop-gui" => TestTarget::DesktopGui,
                            "mobile-android" => TestTarget::MobileAndroid,
                            "mobile-ios" => TestTarget::MobileIos,
                            _ => TestTarget::Cli,
                        };
                        let command: Vec<String> = args
                            .get("command")
                            .and_then(|v| v.as_array())
                            .map(|arr| {
                                arr.iter()
                                    .filter_map(|x| x.as_str().map(|s| s.to_string()))
                                    .collect()
                            })
                            .unwrap_or_default();
                        let workspace = args
                            .get("workspace")
                            .and_then(|v| v.as_str())
                            .map(PathBuf::from);
                        let test_req = EphemeralTestRequest {
                            target,
                            workspace,
                            command,
                            shell_command: None,
                            timeout_secs: Some(600),
                        };
                        match run_ephemeral_test(&zones, &test_req).await {
                            Ok(r) => serde_json::to_string_pretty(&r).unwrap_or_default(),
                            Err(e) => format!("Error running test: {}", e),
                        }
                    }
                    "mesh_gc" => {
                        let sweep = args.get("sweep").and_then(|v| v.as_bool()).unwrap_or(false);
                        let sweep_models = args
                            .get("sweep_models")
                            .and_then(|v| v.as_bool())
                            .unwrap_or(false);
                        if sweep {
                            match gc_sweep(
                                &zones,
                                config.storage.failed_trace_ttl_hours,
                                sweep_models,
                                config.storage.max_model_cache_gb,
                            ) {
                                Ok(r) => serde_json::to_string_pretty(&r).unwrap_or_default(),
                                Err(e) => format!("GC sweep error: {}", e),
                            }
                        } else {
                            match gc_audit(&zones) {
                                Ok(r) => serde_json::to_string_pretty(&r).unwrap_or_default(),
                                Err(e) => format!("GC audit error: {}", e),
                            }
                        }
                    }
                    other => format!("Unknown tool: {}", other),
                };

                json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "content": [{ "type": "text", "text": result_text }]
                    }
                })
            }
            _ => json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32601, "message": format!("Method not found: {}", method) }
            }),
        };

        let mut out_line = serde_json::to_string(&response)?;
        out_line.push('\n');
        stdout.write_all(out_line.as_bytes()).await?;
        stdout.flush().await?;
    }

    Ok(())
}
