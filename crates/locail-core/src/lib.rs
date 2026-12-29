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
    #[serde(default)]
    pub compute_capability: Option<String>,
    #[serde(default)]
    pub preferred_formats: Vec<String>,
    #[serde(default)]
    pub supports_nvfp4: bool,
    #[serde(default)]
    pub supports_fp8: bool,
    #[serde(default)]
    pub supports_mlx: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiscoveredServer {
    pub id: String,
    pub label: String,
    pub endpoint: String,
    #[serde(default)]
    pub models: Vec<String>,
    #[serde(default)]
    pub loaded_models: Vec<String>,
    #[serde(default)]
    pub auth_required: bool,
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
    #[serde(default)]
    pub discovered_servers: Vec<DiscoveredServer>,
    pub updated_at: DateTime<Utc>,
}

/// Derives optimal quantization/runtime formats from CUDA compute capability (zero hardcoded GPU names).
/// Returns `(preferred_formats, supports_nvfp4, supports_fp8)`.
pub fn classify_nvidia_capabilities(major: i32, minor: i32) -> (Vec<String>, bool, bool) {
    if major >= 10 {
        (
            vec!["nvfp4".into(), "fp8".into(), "gguf".into()],
            true,
            true,
        )
    } else if (major == 8 && minor >= 9) || major == 9 {
        (
            vec!["fp8".into(), "gguf".into(), "awq".into()],
            false,
            true,
        )
    } else if major == 8 {
        (vec!["gguf".into(), "awq".into()], false, false)
    } else {
        (vec!["gguf".into()], false, false)
    }
}

/// Sorts model IDs so formats matching `preferred_formats` (e.g. `mlx`/`splash` on Mac, `nvfp4`/`fp8` on CUDA) appear first.
pub fn sort_models_for_formats(models: &mut [String], preferred_formats: &[String]) {
    models.sort_by_key(|id| {
        let lower = id.to_lowercase();
        preferred_formats
            .iter()
            .position(|fmt| lower.contains(&fmt.to_lowercase()))
            .unwrap_or(preferred_formats.len())
    });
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
    /// Minimum free VRAM (GB) required to treat a GPU as IDLE.
    #[serde(default = "default_min_vram")]
    pub min_free_vram_gb: f64,
    /// System RAM (GB) strictly reserved for the OS across macOS, Windows, and Linux.
    #[serde(default = "default_os_reserve_gb")]
    pub os_reserve_gb: f64,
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
            os_reserve_gb: default_os_reserve_gb(),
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
fn default_os_reserve_gb() -> f64 {
    8.0
}

/// Validates that launching a model leaves at least `os_reserve_gb` of system RAM free
/// across macOS, Windows, and Linux (both discrete GPU and CPU/unified-memory hosts).
pub fn check_os_memory_guard(
    model_size_gb: f64,
    free_ram_gb: f64,
    free_vram_gb: f64,
    has_discrete_gpu: bool,
    os_reserve_gb: f64,
) -> Result<(), String> {
    let reserve = os_reserve_gb.max(0.0);
    if reserve <= 0.0 {
        return Ok(());
    }
    let usable_ram = (free_ram_gb - reserve).max(0.0);
    if has_discrete_gpu {
        if free_ram_gb < reserve {
            return Err(format!(
                "Blocked by OS memory reserve: only {:.1} GB free RAM (< {:.1} GB reserved for OS). Close apps or lower `telemetry.os_reserve_gb`.",
                free_ram_gb, reserve
            ));
        }
        let total_safe = free_vram_gb + usable_ram;
        if model_size_gb > total_safe {
            return Err(format!(
                "Blocked by OS memory reserve: model (~{:.1} GB) exceeds safe budget ({:.1} GB free VRAM + {:.1} GB usable RAM after {:.1} GB OS reserve).",
                model_size_gb, free_vram_gb, usable_ram, reserve
            ));
        }
    } else if model_size_gb > usable_ram {
        return Err(format!(
            "Blocked by OS memory reserve: model (~{:.1} GB) exceeds usable RAM ({:.1} GB free - {:.1} GB OS reserve = {:.1} GB usable).",
            model_size_gb, free_ram_gb, reserve, usable_ram
        ));
    }
    Ok(())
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
                compute_capability: Some("8.9".into()),
                preferred_formats: vec!["fp8".into(), "gguf".into()],
                supports_nvfp4: false,
                supports_fp8: true,
                supports_mlx: false,
            }],
            capabilities: vec!["coder-fast".into()],
            cli_adapters: vec![],
            detected_agents: vec![],
            priority_weight: 1.5,
            rpc_worker_running: false,
            rpc_port: 50052,
            discovered_servers: vec![],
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
                compute_capability: Some("apple-metal".into()),
                preferred_formats: vec!["mlx".into(), "splash".into(), "gguf".into()],
                supports_nvfp4: false,
                supports_fp8: false,
                supports_mlx: true,
            }],
            capabilities: vec!["coder-fast".into()],
            cli_adapters: vec!["claude".into(), "agy".into()],
            detected_agents: vec![],
            priority_weight: 1.0,
            rpc_worker_running: false,
            rpc_port: 50052,
            discovered_servers: vec![],
            updated_at: now,
        };

        assert!(node_desktop_fast.routing_score() > node_laptop.routing_score());
        assert!(node_busy.routing_score() < 0.0);
    }

    #[test]
    fn os_memory_guard_enforces_reserve_on_gpu_and_cpu() {
        // CPU/Unified memory: 20 GB free, 8 GB reserve -> 12 GB usable
        assert!(check_os_memory_guard(10.0, 20.0, 0.0, false, 8.0).is_ok());
        assert!(check_os_memory_guard(14.0, 20.0, 0.0, false, 8.0).is_err());

        // Discrete GPU: 16 GB free RAM (8 GB reserve -> 8 GB usable) + 18 GB free VRAM -> 26 GB safe
        assert!(check_os_memory_guard(20.0, 16.0, 18.0, true, 8.0).is_ok());
        assert!(check_os_memory_guard(30.0, 16.0, 18.0, true, 8.0).is_err());
        // Already below OS RAM reserve
        assert!(check_os_memory_guard(4.0, 6.0, 20.0, true, 8.0).is_err());
    }

    #[test]
    fn classifies_nvidia_compute_capabilities_without_hardcoding() {
        let (fmts_bw, nvfp4_bw, fp8_bw) = classify_nvidia_capabilities(12, 0);
        assert!(nvfp4_bw && fp8_bw);
        assert_eq!(fmts_bw[0], "nvfp4");

        let (fmts_ada, nvfp4_ada, fp8_ada) = classify_nvidia_capabilities(8, 9);
        assert!(!nvfp4_ada && fp8_ada);
        assert_eq!(fmts_ada[0], "fp8");

        let (fmts_amp, nvfp4_amp, fp8_amp) = classify_nvidia_capabilities(8, 6);
        assert!(!nvfp4_amp && !fp8_amp);
        assert_eq!(fmts_amp[0], "gguf");

        let mut models = vec![
            "org/model-gguf".to_string(),
            "org/model-Splash-4bit".to_string(),
            "org/model-mlx-4bit".to_string(),
        ];
        sort_models_for_formats(&mut models, &["mlx".into(), "splash".into(), "gguf".into()]);
        assert_eq!(models[0], "org/model-mlx-4bit");
        assert_eq!(models[1], "org/model-Splash-4bit");
    }
}
