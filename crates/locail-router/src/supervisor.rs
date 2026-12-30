use anyhow::{Context, Result};
use locail_telemetry::PeerRegistry;
use serde::{Deserialize, Serialize};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, OnceLock};
use std::time::Duration;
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
    /// Optional list of peer `host:port` rpc-server endpoints for pooled inference.
    #[serde(default)]
    pub rpc_peers: Vec<String>,
    /// Optional LoRA adapter `.gguf` path (`--lora`).
    #[serde(default)]
    pub lora_path: Option<String>,
    /// Bypass the OS memory reserve guard (`telemetry.os_reserve_gb`).
    #[serde(default)]
    pub force: bool,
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
    pub llm_ready: bool,
    pub llm_pid: Option<u32>,
    pub llm_port: u16,
    pub llm_model: Option<String>,
    pub llm_lora: Option<String>,
    pub llm_rpc_peers: Vec<String>,
    pub llm_log_tail: String,
    pub rpc_worker_running: bool,
    pub rpc_worker_pid: Option<u32>,
    pub rpc_worker_port: u16,
    pub rpc_log_tail: String,
}

struct ManagedLlm {
    child: Child,
    pid: Option<u32>,
    port: u16,
    model_path: String,
    lora_path: Option<String>,
    rpc_peers: Vec<String>,
}

struct ManagedRpc {
    child: Child,
    pid: Option<u32>,
    port: u16,
}

/// Supervises local `llama-server` and optional `ggml-rpc-server` (for multi-device pooling).
#[derive(Clone)]
pub struct LlmSupervisor {
    cache_root: PathBuf,
    registry: Option<PeerRegistry>,
    llm: Arc<Mutex<Option<ManagedLlm>>>,
    rpc: Arc<Mutex<Option<ManagedRpc>>>,
}

impl Default for LlmSupervisor {
    fn default() -> Self {
        Self::new(std::env::temp_dir().join("locail"))
    }
}

impl LlmSupervisor {
    pub fn new(cache_root: PathBuf) -> Self {
        Self {
            cache_root,
            registry: None,
            llm: Arc::new(Mutex::new(None)),
            rpc: Arc::new(Mutex::new(None)),
        }
    }

    pub fn with_registry(cache_root: PathBuf, registry: PeerRegistry) -> Self {
        Self {
            cache_root,
            registry: Some(registry),
            llm: Arc::new(Mutex::new(None)),
            rpc: Arc::new(Mutex::new(None)),
        }
    }

    fn llm_log_path(&self) -> PathBuf {
        self.cache_root.join("llama-server.log")
    }

    fn rpc_log_path(&self) -> PathBuf {
        self.cache_root.join("rpc-server.log")
    }

    pub async fn status(&self, default_rpc_port: u16) -> SupervisorStatus {
        let mut exited_llm_pid = None;
        let mut llm_guard = self.llm.lock().await;
        if let Some(ref mut m) = *llm_guard {
            if let Ok(Some(_)) = m.child.try_wait() {
                exited_llm_pid = m.pid;
                *llm_guard = None;
            }
        }

        let mut exited_rpc_pid = None;
        let mut rpc_guard = self.rpc.lock().await;
        if let Some(ref mut r) = *rpc_guard {
            if let Ok(Some(_)) = r.child.try_wait() {
                exited_rpc_pid = r.pid;
                *rpc_guard = None;
            }
        }

        let llm_running = llm_guard.is_some();
        let llm_pid = llm_guard.as_ref().and_then(|m| m.pid);
        let llm_port = llm_guard.as_ref().map(|m| m.port).unwrap_or(8080);
        let llm_model = llm_guard.as_ref().map(|m| m.model_path.clone());
        let llm_lora = llm_guard.as_ref().and_then(|m| m.lora_path.clone());
        let llm_rpc_peers = llm_guard
            .as_ref()
            .map(|m| m.rpc_peers.clone())
            .unwrap_or_default();

        let rpc_worker_running = rpc_guard.is_some();
        let rpc_worker_pid = rpc_guard.as_ref().and_then(|r| r.pid);
        let rpc_worker_port = rpc_guard
            .as_ref()
            .map(|r| r.port)
            .unwrap_or(default_rpc_port);

        drop(llm_guard);
        drop(rpc_guard);

        if let Some(ref reg) = self.registry {
            if let Some(pid) = exited_llm_pid {
                reg.unregister_owned_pid(pid).await;
            }
            if let Some(pid) = exited_rpc_pid {
                reg.unregister_owned_pid(pid).await;
                reg.set_rpc_worker_running(false).await;
            }
        }

        let llm_ready = if llm_running {
            check_local_health(llm_port).await
        } else {
            false
        };

        SupervisorStatus {
            llm_running,
            llm_ready,
            llm_pid,
            llm_port,
            llm_model,
            llm_lora,
            llm_rpc_peers,
            llm_log_tail: read_log_tail(&self.llm_log_path(), 25),
            rpc_worker_running,
            rpc_worker_pid,
            rpc_worker_port,
            rpc_log_tail: read_log_tail(&self.rpc_log_path(), 25),
        }
    }

    pub async fn start_llm(&self, bin: &str, req: StartLlmRequest) -> Result<SupervisorStatus> {
        self.stop_llm().await;

        let _ = std::fs::create_dir_all(&self.cache_root);
        let log_path = self.llm_log_path();
        let stdout_file = std::fs::File::create(&log_path)
            .with_context(|| format!("failed creating {}", log_path.display()))?;
        let stderr_file = stdout_file.try_clone()?;

        let mut cmd = Command::new(bin);
        if let Some(parent) = Path::new(bin).parent() {
            if !parent.as_os_str().is_empty() && parent.is_dir() {
                cmd.current_dir(parent);
            }
        }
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
        if let Some(ref lora) = req.lora_path {
            let trimmed = lora.trim();
            if !trimmed.is_empty() {
                cmd.args(["--lora", trimmed]);
            }
        }
        cmd.stdout(Stdio::from(stdout_file));
        cmd.stderr(Stdio::from(stderr_file));
        cmd.kill_on_drop(true);

        let mut child = cmd
            .spawn()
            .with_context(|| format!("failed spawning {} for model {}", bin, req.model_path))?;
        let pid = child.id();

        // Catch immediate crashes (missing DLL, bad model path, incompatible flags)
        tokio::time::sleep(Duration::from_millis(800)).await;
        if let Ok(Some(exit_status)) = child.try_wait() {
            let tail = read_log_tail(&log_path, 25);
            anyhow::bail!(
                "{} exited immediately (code {:?}):\n{}",
                bin,
                exit_status.code(),
                tail
            );
        }

        if let (Some(reg), Some(p)) = (&self.registry, pid) {
            reg.register_owned_pid(p).await;
        }

        info!(
            "Supervised llama-server started (pid={:?}, port={}, model={}, rpc_peers={:?})",
            pid, req.port, req.model_path, req.rpc_peers
        );

        *self.llm.lock().await = Some(ManagedLlm {
            child,
            pid,
            port: req.port,
            model_path: req.model_path,
            lora_path: req.lora_path,
            rpc_peers: req.rpc_peers,
        });
        Ok(self.status(50052).await)
    }

    pub async fn stop_llm(&self) {
        if let Some(mut managed) = self.llm.lock().await.take() {
            let _ = managed.child.kill().await;
            if let (Some(reg), Some(p)) = (&self.registry, managed.pid) {
                reg.unregister_owned_pid(p).await;
            }
            info!("Stopped supervised llama-server");
        }
    }

    pub async fn start_rpc_worker(&self, bin: &str, port: u16) -> Result<SupervisorStatus> {
        self.stop_rpc_worker().await;

        let _ = std::fs::create_dir_all(&self.cache_root);
        let log_path = self.rpc_log_path();
        let stdout_file = std::fs::File::create(&log_path)
            .with_context(|| format!("failed creating {}", log_path.display()))?;
        let stderr_file = stdout_file.try_clone()?;

        let mut cmd = Command::new(bin);
        if let Some(parent) = Path::new(bin).parent() {
            if !parent.as_os_str().is_empty() && parent.is_dir() {
                cmd.current_dir(parent);
            }
        }
        cmd.args(["-H", "0.0.0.0", "-p", &port.to_string(), "-c"]);
        cmd.stdout(Stdio::from(stdout_file));
        cmd.stderr(Stdio::from(stderr_file));
        cmd.kill_on_drop(true);

        let mut child = cmd
            .spawn()
            .with_context(|| format!("failed spawning {} on port {}", bin, port))?;
        let pid = child.id();

        tokio::time::sleep(Duration::from_millis(800)).await;
        if let Ok(Some(exit_status)) = child.try_wait() {
            let tail = read_log_tail(&log_path, 25);
            anyhow::bail!(
                "{} exited immediately (code {:?}):\n{}",
                bin,
                exit_status.code(),
                tail
            );
        }

        if let Some(ref reg) = self.registry {
            if let Some(p) = pid {
                reg.register_owned_pid(p).await;
            }
            reg.set_rpc_worker_running(true).await;
        }

        info!(
            "Supervised rpc-server worker started (pid={:?}, port={})",
            pid, port
        );

        *self.rpc.lock().await = Some(ManagedRpc { child, pid, port });
        Ok(self.status(port).await)
    }

    pub async fn stop_rpc_worker(&self) {
        if let Some(mut managed) = self.rpc.lock().await.take() {
            let _ = managed.child.kill().await;
            if let Some(ref reg) = self.registry {
                if let Some(p) = managed.pid {
                    reg.unregister_owned_pid(p).await;
                }
                reg.set_rpc_worker_running(false).await;
            }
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

async fn check_local_health(port: u16) -> bool {
    static HEALTH_CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    let client = HEALTH_CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_millis(800))
            .build()
            .unwrap_or_default()
    });
    let url = format!("http://127.0.0.1:{}/health", port);
    match client.get(&url).send().await {
        Ok(r) => r.status().is_success(),
        Err(_) => false,
    }
}

fn read_log_tail(path: &Path, max_lines: usize) -> String {
    const TAIL_WINDOW_BYTES: u64 = 16 * 1024;
    let Ok(mut file) = std::fs::File::open(path) else {
        return String::new();
    };
    let len = file.metadata().map(|m| m.len()).unwrap_or(0);
    if len > TAIL_WINDOW_BYTES {
        let _ = file.seek(SeekFrom::End(-(TAIL_WINDOW_BYTES as i64)));
    }
    let mut buf = Vec::with_capacity((len.min(TAIL_WINDOW_BYTES)) as usize);
    if file.read_to_end(&mut buf).is_err() {
        return String::new();
    }
    let raw = String::from_utf8_lossy(&buf);
    let mut lines: Vec<&str> = raw.lines().collect();
    // Drop potentially truncated partial first line when seeking mid-file
    if len > TAIL_WINDOW_BYTES && lines.len() > 1 {
        lines.remove(0);
    }
    let start = lines.len().saturating_sub(max_lines);
    lines[start..].join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_log_tail_reads_only_trailing_window_of_large_logs() {
        let tmp = std::env::temp_dir().join(format!("locail-tail-{}.log", uuid::Uuid::new_v4()));
        let mut big = String::new();
        for i in 0..2000 {
            big.push_str(&format!("line-{:04}-payload-0123456789abcdef\n", i));
        }
        std::fs::write(&tmp, &big).unwrap();
        let tail = read_log_tail(&tmp, 5);
        let tail_lines: Vec<&str> = tail.lines().collect();
        assert_eq!(tail_lines.len(), 5);
        assert!(tail_lines[4].starts_with("line-1999-"));
        let _ = std::fs::remove_dir_all(&tmp);
        let _ = std::fs::remove_file(&tmp);
    }
}
