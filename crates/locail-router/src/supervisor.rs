use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use tokio::process::{Child, Command};
use tokio::sync::Mutex;
use tracing::info;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StartLlmRequest {
    pub model_path: String,
    #[serde(default = "default_llm_port")]
    pub port: u16,
    #[serde(default = "default_ctx_size")]
    pub ctx_size: u32,
    #[serde(default = "default_gpu_layers")]
    pub n_gpu_layers: i32,
    /// Optional list of peer `host:port` rpc-server endpoints for ~96GB pooled inference.
    #[serde(default)]
    pub rpc_peers: Vec<String>,
}

fn default_llm_port() -> u16 {
    8080
}
fn default_ctx_size() -> u32 {
    8192
}
fn default_gpu_layers() -> i32 {
    99
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SupervisorStatus {
    pub llm_running: bool,
    pub llm_pid: Option<u32>,
    pub llm_model: Option<String>,
    pub llm_rpc_peers: Vec<String>,
    pub rpc_worker_running: bool,
    pub rpc_worker_pid: Option<u32>,
    pub rpc_worker_port: u16,
}

struct ManagedLlm {
    child: Child,
    model_path: String,
    rpc_peers: Vec<String>,
}

struct ManagedRpc {
    child: Child,
    port: u16,
}

/// Supervises local `llama-server` and optional `rpc-server` (for multi-device ~96GB pooling).
#[derive(Clone, Default)]
pub struct LlmSupervisor {
    llm: Arc<Mutex<Option<ManagedLlm>>>,
    rpc: Arc<Mutex<Option<ManagedRpc>>>,
}

impl LlmSupervisor {
    pub fn new() -> Self {
        Self::default()
    }

    pub async fn status(&self, default_rpc_port: u16) -> SupervisorStatus {
        let mut llm_guard = self.llm.lock().await;
        if let Some(ref mut m) = *llm_guard {
            if let Ok(Some(_)) = m.child.try_wait() {
                *llm_guard = None;
            }
        }
        let mut rpc_guard = self.rpc.lock().await;
        if let Some(ref mut r) = *rpc_guard {
            if let Ok(Some(_)) = r.child.try_wait() {
                *rpc_guard = None;
            }
        }

        SupervisorStatus {
            llm_running: llm_guard.is_some(),
            llm_pid: llm_guard.as_ref().and_then(|m| m.child.id()),
            llm_model: llm_guard.as_ref().map(|m| m.model_path.clone()),
            llm_rpc_peers: llm_guard
                .as_ref()
                .map(|m| m.rpc_peers.clone())
                .unwrap_or_default(),
            rpc_worker_running: rpc_guard.is_some(),
            rpc_worker_pid: rpc_guard.as_ref().and_then(|r| r.child.id()),
            rpc_worker_port: rpc_guard
                .as_ref()
                .map(|r| r.port)
                .unwrap_or(default_rpc_port),
        }
    }

    pub async fn start_llm(&self, bin: &str, req: StartLlmRequest) -> Result<SupervisorStatus> {
        self.stop_llm().await;

        let mut cmd = Command::new(bin);
        cmd.args([
            "-m",
            &req.model_path,
            "--host",
            "0.0.0.0",
            "--port",
            &req.port.to_string(),
            "-c",
            &req.ctx_size.to_string(),
            "-ngl",
            &req.n_gpu_layers.to_string(),
        ]);
        if !req.rpc_peers.is_empty() {
            cmd.args(["--rpc", &req.rpc_peers.join(",")]);
        }
        cmd.kill_on_drop(true);

        let child = cmd
            .spawn()
            .with_context(|| format!("failed spawning {} for model {}", bin, req.model_path))?;
        info!(
            "Supervised llama-server started (pid={:?}, model={}, rpc_peers={:?})",
            child.id(),
            req.model_path,
            req.rpc_peers
        );

        *self.llm.lock().await = Some(ManagedLlm {
            child,
            model_path: req.model_path,
            rpc_peers: req.rpc_peers,
        });
        Ok(self.status(50052).await)
    }

    pub async fn stop_llm(&self) {
        if let Some(mut managed) = self.llm.lock().await.take() {
            let _ = managed.child.kill().await;
            info!("Stopped supervised llama-server");
        }
    }

    pub async fn start_rpc_worker(&self, bin: &str, port: u16) -> Result<SupervisorStatus> {
        self.stop_rpc_worker().await;

        let mut cmd = Command::new(bin);
        cmd.args(["--host", "0.0.0.0", "--port", &port.to_string()]);
        cmd.kill_on_drop(true);

        let child = cmd
            .spawn()
            .with_context(|| format!("failed spawning {} on port {}", bin, port))?;
        info!(
            "Supervised rpc-server worker started (pid={:?}, port={})",
            child.id(),
            port
        );

        *self.rpc.lock().await = Some(ManagedRpc { child, port });
        Ok(self.status(port).await)
    }

    pub async fn stop_rpc_worker(&self) {
        if let Some(mut managed) = self.rpc.lock().await.take() {
            let _ = managed.child.kill().await;
            info!("Stopped supervised rpc-server worker");
        }
    }

    /// Immediately releases all VRAM held by supervised llama-server and rpc-server workers.
    pub async fn evict_all_vram(&self) -> bool {
        let had_llm = self.llm.lock().await.is_some();
        let had_rpc = self.rpc.lock().await.is_some();
        if had_llm {
            self.stop_llm().await;
        }
        if had_rpc {
            self.stop_rpc_worker().await;
        }
        had_llm || had_rpc
    }
}
