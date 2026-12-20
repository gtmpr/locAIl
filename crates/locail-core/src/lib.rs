use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub const MDNS_SERVICE_TYPE: &str = "_locail._tcp.local.";
pub const DEFAULT_LISTEN_ADDR: &str = "0.0.0.0:7777";
pub const DEFAULT_PORT: u16 = 7777;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum NodeStatus {
    Idle,
    Busy,
    Offline,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuDevice {
    pub name: String,
    pub vendor: String, // "nvidia" | "apple" | "amd" | "cpu"
    pub total_vram_gb: f64,
    pub free_vram_gb: f64,
    pub utilization_pct: u32,
    pub external_busy: bool,
    pub busy_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectedAgent {
    pub id: String,
    pub label: String,
    pub kind: String, // "cli" | "local_server" | "desktop_app"
    pub binary_or_path: String,
    pub runnable_via_chat: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeInfo {
    pub node_id: String,
    pub name: String,
    pub os: String,
    pub arch: String,
    pub endpoint: String,
    pub llm_endpoint: Option<String>,
    pub llm_reachable: bool,
    pub status: NodeStatus,
    pub status_reason: Option<String>,
    pub total_ram_gb: f64,
    pub free_ram_gb: f64,
    pub gpus: Vec<GpuDevice>,
    pub capabilities: Vec<String>,
    pub cli_adapters: Vec<String>,
    #[serde(default)]
    pub detected_agents: Vec<DetectedAgent>,
    #[serde(default = "default_priority_weight")]
    pub priority_weight: f64,
    #[serde(default)]
    pub rpc_worker_running: bool,
    #[serde(default = "default_rpc_port")]
    pub rpc_port: u16,
    pub updated_at: DateTime<Utc>,
}

impl NodeInfo {
    /// Dynamic routing score: higher is better.
    /// Ranks IDLE nodes by free VRAM, vendor multiplier, and configurable `priority_weight`
    /// (zero hardcoded GPU model names).
    pub fn routing_score(&self) -> f64 {
        if self.status != NodeStatus::Idle {
            return -1.0;
        }
        let max_vram = self
            .gpus
            .iter()
            .map(|g| {
                let vendor_bonus = match g.vendor.as_str() {
                    "nvidia" => 1.5,
                    "amd" => 1.2,
                    "apple" => 1.0,
                    _ => 0.5,
                };
                g.free_vram_gb * vendor_bonus
            })
            .fold(0.0_f64, f64::max);

        let base = if max_vram > 0.0 {
            max_vram
        } else {
            self.free_ram_gb * 0.5
        };
        base * self.priority_weight.max(0.0)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeshConfig {
    #[serde(default)]
    pub node: NodeSection,
    #[serde(default)]
    pub telemetry: TelemetrySection,
    #[serde(default)]
    pub llm: LlmSection,
    #[serde(default)]
    pub models: ModelsSection,
    #[serde(default)]
    pub cli_adapters: CliAdaptersSection,
    #[serde(default)]
    pub storage: StorageSection,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeSection {
    #[serde(default)]
    pub name: String,
    #[serde(default = "default_listen_addr")]
    pub listen_addr: String,
    #[serde(default = "default_true")]
    pub enable_mdns: bool,
    #[serde(default = "default_mesh_token")]
    pub mesh_token: String,
    #[serde(default)]
    pub static_peers: Vec<String>,
    /// Optional routing multiplier for this node (e.g., 1.5 for a faster desktop GPU, 0.8 for a laptop).
    #[serde(default = "default_priority_weight")]
    pub priority_weight: f64,
}

impl Default for NodeSection {
    fn default() -> Self {
        Self {
            name: String::new(),
            listen_addr: default_listen_addr(),
            enable_mdns: true,
            mesh_token: default_mesh_token(),
            static_peers: Vec::new(),
            priority_weight: default_priority_weight(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelemetrySection {
    #[serde(default = "default_poll_secs")]
    pub poll_interval_secs: u64,
    #[serde(default = "default_busy_util")]
    pub busy_gpu_util_threshold_pct: u32,
    #[serde(default = "default_min_vram")]
    pub min_free_vram_gb: f64,
    /// Automatically stop supervised llama-server / rpc-server when external gaming/work makes this node BUSY.
    #[serde(default = "default_true")]
    pub auto_evict_llm_on_busy: bool,
}

impl Default for TelemetrySection {
    fn default() -> Self {
        Self {
            poll_interval_secs: default_poll_secs(),
            busy_gpu_util_threshold_pct: default_busy_util(),
            min_free_vram_gb: default_min_vram(),
            auto_evict_llm_on_busy: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmSection {
    #[serde(default = "default_llm_endpoint")]
    pub local_endpoint: String,
    #[serde(default = "default_llama_server_bin")]
    pub llama_server_bin: String,
    #[serde(default = "default_rpc_server_bin")]
    pub rpc_server_bin: String,
    #[serde(default = "default_rpc_port")]
    pub rpc_port: u16,
    #[serde(default = "default_capabilities")]
    pub capabilities: Vec<String>,
}

impl Default for LlmSection {
    fn default() -> Self {
        Self {
            local_endpoint: default_llm_endpoint(),
            llama_server_bin: default_llama_server_bin(),
            rpc_server_bin: default_rpc_server_bin(),
            rpc_port: default_rpc_port(),
            capabilities: default_capabilities(),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModelsSection {
    #[serde(default)]
    pub aliases: HashMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CliAdaptersSection {
    #[serde(default = "default_true")]
    pub enable_claude: bool,
    #[serde(default = "default_claude_bin")]
    pub claude_bin: String,
    #[serde(default = "default_true")]
    pub enable_agy: bool,
    #[serde(default = "default_agy_bin")]
    pub agy_bin: String,
}

impl Default for CliAdaptersSection {
    fn default() -> Self {
        Self {
            enable_claude: true,
            claude_bin: default_claude_bin(),
            enable_agy: true,
            agy_bin: default_agy_bin(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StorageSection {
    #[serde(default = "default_true")]
    pub delete_sandboxes_after_use: bool,
    #[serde(default = "default_trace_ttl")]
    pub failed_trace_ttl_hours: u64,
    #[serde(default = "default_model_cache_gb")]
    pub max_model_cache_gb: f64,
    #[serde(default)]
    pub allowed_folders: Vec<PathBuf>,
}

impl Default for StorageSection {
    fn default() -> Self {
        Self {
            delete_sandboxes_after_use: true,
            failed_trace_ttl_hours: default_trace_ttl(),
            max_model_cache_gb: default_model_cache_gb(),
            allowed_folders: Vec::new(),
        }
    }
}

impl Default for MeshConfig {
    fn default() -> Self {
        let mut aliases = HashMap::new();
        aliases.insert(
            "coder-fast".to_string(),
            "qwen2.5-coder-32b-instruct".to_string(),
        );
        aliases.insert(
            "vision-gui".to_string(),
            "qwen2.5-vl-7b-instruct".to_string(),
        );
        aliases.insert("reasoning-large".to_string(), "qwen3-32b".to_string());

        Self {
            node: NodeSection::default(),
            telemetry: TelemetrySection::default(),
            llm: LlmSection::default(),
            models: ModelsSection { aliases },
            cli_adapters: CliAdaptersSection::default(),
            storage: StorageSection::default(),
        }
    }
}

impl MeshConfig {
    pub fn load_or_default(explicit_path: Option<&Path>) -> Result<Self> {
        let candidates: Vec<PathBuf> = match explicit_path {
            Some(p) => vec![p.to_path_buf()],
            None => {
                let mut list = vec![PathBuf::from("locail.local.toml")];
                if let Some(cfg_dir) = dirs::config_dir() {
                    list.push(cfg_dir.join("locail").join("config.toml"));
                }
                list
            }
        };

        for path in candidates {
            if path.exists() {
                let raw = std::fs::read_to_string(&path)
                    .with_context(|| format!("failed reading config at {}", path.display()))?;
                let parsed: MeshConfig = toml::from_str(&raw)
                    .with_context(|| format!("failed parsing TOML config at {}", path.display()))?;
                return Ok(parsed);
            }
        }
        Ok(Self::default())
    }

    pub fn resolved_node_name(&self) -> String {
        if !self.node.name.trim().is_empty() {
            return self.node.name.clone();
        }
        hostname::get()
            .ok()
            .and_then(|h| h.into_string().ok())
            .unwrap_or_else(|| "locail-node".to_string())
    }

    pub fn listen_port(&self) -> u16 {
        self.node
            .listen_addr
            .rsplit(':')
            .next()
            .and_then(|p| p.parse::<u16>().ok())
            .unwrap_or(DEFAULT_PORT)
    }

    pub fn resolve_model_alias(&self, requested: &str) -> String {
        self.models
            .aliases
            .get(requested)
            .cloned()
            .unwrap_or_else(|| requested.to_string())
    }
}

/// Strictly separated Zone 3 & Zone 4 paths (never touches Zone 1 user code/data).
#[derive(Debug, Clone)]
pub struct StorageZones {
    pub cache_root: PathBuf,
    pub sandboxes_dir: PathBuf, // Zone 3: Ephemeral runs & tests (auto-deleted)
    pub traces_dir: PathBuf,    // Zone 3: Failed test traces (TTL pruned)
    pub models_dir: PathBuf,    // Zone 4: Managed GGUF/MLX cache (LRU capped)
}

impl StorageZones {
    pub fn resolve() -> Self {
        let base = dirs::cache_dir()
            .unwrap_or_else(std::env::temp_dir)
            .join("locail");
        Self {
            sandboxes_dir: base.join("runs"),
            traces_dir: base.join("traces"),
            models_dir: base.join("models"),
            cache_root: base,
        }
    }

    pub fn ensure_dirs(&self) -> Result<()> {
        std::fs::create_dir_all(&self.sandboxes_dir)?;
        std::fs::create_dir_all(&self.traces_dir)?;
        std::fs::create_dir_all(&self.models_dir)?;
        Ok(())
    }
}

fn default_listen_addr() -> String {
    DEFAULT_LISTEN_ADDR.to_string()
}
fn default_true() -> bool {
    true
}
fn default_mesh_token() -> String {
    "local-dev-mesh-token".to_string()
}
fn default_poll_secs() -> u64 {
    3
}
fn default_busy_util() -> u32 {
    35
}
fn default_min_vram() -> f64 {
    6.0
}
fn default_llm_endpoint() -> String {
    "http://127.0.0.1:8080".to_string()
}
fn default_llama_server_bin() -> String {
    "llama-server".to_string()
}
fn default_rpc_server_bin() -> String {
    "rpc-server".to_string()
}
fn default_rpc_port() -> u16 {
    50052
}
fn default_capabilities() -> Vec<String> {
    vec!["coder-fast".to_string(), "reasoning-large".to_string()]
}
fn default_claude_bin() -> String {
    "claude".to_string()
}
fn default_agy_bin() -> String {
    "agy".to_string()
}
fn default_trace_ttl() -> u64 {
    24
}
fn default_model_cache_gb() -> f64 {
    40.0
}
fn default_priority_weight() -> f64 {
    1.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routing_score_respects_idle_vram_and_configurable_priority() {
        let now = Utc::now();
        let node_desktop_fast = NodeInfo {
            node_id: "1".into(),
            name: "desktop-gpu-a".into(),
            os: "windows".into(),
            arch: "x86_64".into(),
            endpoint: "http://192.168.50.10:7777".into(),
            llm_endpoint: Some("http://192.168.50.10:8080".into()),
            llm_reachable: true,
            status: NodeStatus::Idle,
            status_reason: None,
            total_ram_gb: 64.0,
            free_ram_gb: 48.0,
            gpus: vec![GpuDevice {
                name: "Discrete CUDA GPU".into(),
                vendor: "nvidia".into(),
                total_vram_gb: 24.0,
                free_vram_gb: 22.5,
                utilization_pct: 2,
                external_busy: false,
                busy_reason: None,
            }],
            capabilities: vec!["coder-fast".into()],
            cli_adapters: vec![],
            detected_agents: vec![],
            priority_weight: 1.5,
            rpc_worker_running: false,
            rpc_port: 50052,
            updated_at: now,
        };
        let node_busy = NodeInfo {
            status: NodeStatus::Busy,
            status_reason: Some("GPU utilization 88% (external workload)".into()),
            ..node_desktop_fast.clone()
        };
        let node_laptop = NodeInfo {
            node_id: "3".into(),
            name: "laptop-apple".into(),
            os: "macos".into(),
            arch: "aarch64".into(),
            endpoint: "http://192.168.50.187:7777".into(),
            llm_endpoint: Some("http://127.0.0.1:8080".into()),
            llm_reachable: true,
            status: NodeStatus::Idle,
            status_reason: None,
            total_ram_gb: 48.0,
            free_ram_gb: 32.0,
            gpus: vec![GpuDevice {
                name: "Apple Silicon (Unified Memory)".into(),
                vendor: "apple".into(),
                total_vram_gb: 36.0,
                free_vram_gb: 26.0,
                utilization_pct: 5,
                external_busy: false,
                busy_reason: None,
            }],
            capabilities: vec!["coder-fast".into()],
            cli_adapters: vec!["claude".into(), "agy".into()],
            detected_agents: vec![],
            priority_weight: 1.0,
            rpc_worker_running: false,
            rpc_port: 50052,
            updated_at: now,
        };

        assert!(node_desktop_fast.routing_score() > node_laptop.routing_score());
        assert!(node_busy.routing_score() < 0.0);
    }
}
