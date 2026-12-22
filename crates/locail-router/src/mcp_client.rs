use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpServerConfig {
    pub id: String,
    pub name: String,
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: HashMap<String, String>,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpToolInfo {
    pub name: String,
    pub description: String,
}

#[derive(Clone)]
pub struct McpRegistry {
    config_file: PathBuf,
}

impl McpRegistry {
    pub fn new(cache_root: &Path) -> Self {
        Self {
            config_file: cache_root.join("mcp_servers.json"),
        }
    }

    pub fn list(&self) -> Vec<McpServerConfig> {
        std::fs::read_to_string(&self.config_file)
            .ok()
            .and_then(|raw| serde_json::from_str(&raw).ok())
            .unwrap_or_default()
    }

    pub fn save_all(&self, servers: &[McpServerConfig]) -> Result<()> {
        if let Some(parent) = self.config_file.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let raw = serde_json::to_string_pretty(servers)?;
        std::fs::write(&self.config_file, raw)?;
        Ok(())
    }

    pub fn upsert(&self, mut server: McpServerConfig) -> Result<Vec<McpServerConfig>> {
        let mut servers = self.list();
        server.id = server.id.trim().to_lowercase().replace(' ', "-");
        if server.id.is_empty() {
            server.id = server.name.trim().to_lowercase().replace(' ', "-");
        }
        if server.id.is_empty() || server.command.trim().is_empty() {
            anyhow::bail!("MCP server requires a name/id and command");
        }
        if let Some(existing) = servers.iter_mut().find(|s| s.id == server.id) {
            *existing = server;
        } else {
            servers.push(server);
        }
        self.save_all(&servers)?;
        Ok(servers)
    }

    pub fn remove(&self, id: &str) -> Result<Vec<McpServerConfig>> {
        let mut servers = self.list();
        servers.retain(|s| s.id != id);
        self.save_all(&servers)?;
        Ok(servers)
    }

    pub fn get(&self, id: &str) -> Option<McpServerConfig> {
        self.list()
            .into_iter()
            .find(|s| s.id == id && s.enabled)
    }
}

async fn send_rpc_and_read(
    stdin: &mut tokio::process::ChildStdin,
    lines: &mut tokio::io::Lines<BufReader<tokio::process::ChildStdout>>,
    id: u64,
    method: &str,
    params: Value,
) -> Result<Value> {
    let msg = json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": method,
        "params": params
    });
    let mut line = serde_json::to_string(&msg)?;
    line.push('\n');
    stdin.write_all(line.as_bytes()).await?;
    stdin.flush().await?;

    let timeout = Duration::from_secs(15);
    loop {
        let next = tokio::time::timeout(timeout, lines.next_line())
            .await
            .with_context(|| format!("timed out waiting for MCP response to {}", method))??;
        let Some(raw) = next else {
            anyhow::bail!("MCP server closed stdout while awaiting {}", method);
        };
        let Ok(val) = serde_json::from_str::<Value>(&raw) else {
            continue;
        };
        if val.get("id").and_then(|v| v.as_u64()) == Some(id) {
            if let Some(err) = val.get("error") {
                anyhow::bail!("MCP error from {}: {}", method, err);
            }
            return Ok(val.get("result").cloned().unwrap_or(Value::Null));
        }
    }
}

fn spawn_mcp(server: &McpServerConfig) -> Result<tokio::process::Child> {
    let mut cmd = Command::new(&server.command);
    cmd.args(&server.args);
    for (k, v) in &server.env {
        cmd.env(k, v);
    }
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    cmd.spawn()
        .with_context(|| format!("failed spawning MCP server '{}' ({})", server.id, server.command))
}

/// Connects to a stdio MCP server, runs `initialize` + `tools/list`, and returns discovered tools.
pub async fn list_mcp_tools(server: &McpServerConfig) -> Result<Vec<McpToolInfo>> {
    let mut child = spawn_mcp(server)?;
    let mut stdin = child.stdin.take().context("missing MCP stdin")?;
    let stdout = child.stdout.take().context("missing MCP stdout")?;
    let mut lines = BufReader::new(stdout).lines();

    let _ = send_rpc_and_read(
        &mut stdin,
        &mut lines,
        1,
        "initialize",
        json!({
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": { "name": "locAIl", "version": env!("CARGO_PKG_VERSION") }
        }),
    )
    .await?;

    let _ = stdin
        .write_all(b"{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n")
        .await;
    let _ = stdin.flush().await;

    let res = send_rpc_and_read(&mut stdin, &mut lines, 2, "tools/list", json!({})).await?;
    let _ = child.kill().await;

    let mut tools = Vec::new();
    if let Some(arr) = res.get("tools").and_then(|t| t.as_array()) {
        for t in arr {
            if let Some(name) = t.get("name").and_then(|v| v.as_str()) {
                let desc = t
                    .get("description")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                tools.push(McpToolInfo {
                    name: name.to_string(),
                    description: desc,
                });
            }
        }
    }
    Ok(tools)
}

/// Invokes a single tool on a configured stdio MCP server (`initialize` -> `tools/call`).
pub async fn call_mcp_tool(
    server: &McpServerConfig,
    tool_name: &str,
    arguments: Value,
) -> Result<String> {
    let mut child = spawn_mcp(server)?;
    let mut stdin = child.stdin.take().context("missing MCP stdin")?;
    let stdout = child.stdout.take().context("missing MCP stdout")?;
    let mut lines = BufReader::new(stdout).lines();

    let _ = send_rpc_and_read(
        &mut stdin,
        &mut lines,
        1,
        "initialize",
        json!({
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": { "name": "locAIl", "version": env!("CARGO_PKG_VERSION") }
        }),
    )
    .await?;

    let _ = stdin
        .write_all(b"{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n")
        .await;
    let _ = stdin.flush().await;

    let res = send_rpc_and_read(
        &mut stdin,
        &mut lines,
        2,
        "tools/call",
        json!({ "name": tool_name, "arguments": arguments }),
    )
    .await?;
    let _ = child.kill().await;

    if let Some(content) = res.get("content").and_then(|c| c.as_array()) {
        let joined: Vec<String> = content
            .iter()
            .filter_map(|item| item.get("text").and_then(|t| t.as_str()).map(|s| s.to_string()))
            .collect();
        if !joined.is_empty() {
            return Ok(joined.join("\n"));
        }
    }
    Ok(serde_json::to_string_pretty(&res).unwrap_or_else(|_| res.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcp_registry_persists_upsert_and_remove() {
        let tmp = std::env::temp_dir().join(format!("locail-mcp-reg-{}", uuid::Uuid::new_v4()));
        let reg = McpRegistry::new(&tmp);
        let list = reg
            .upsert(McpServerConfig {
                id: "Playwright".into(),
                name: "Playwright MCP".into(),
                command: "npx".into(),
                args: vec!["-y".into(), "@playwright/mcp".into()],
                env: HashMap::new(),
                enabled: true,
            })
            .unwrap();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].id, "playwright");
        assert!(reg.get("playwright").is_some());

        let after = reg.remove("playwright").unwrap();
        assert!(after.is_empty());
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
