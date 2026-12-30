#[cfg(any(target_os = "windows", target_os = "linux"))]
use locail_core::classify_nvidia_capabilities;
use locail_core::{
    sort_models_for_formats, DetectedAgent, DiscoveredServer, GpuDevice, MeshConfig, NodeInfo,
    NodeStatus, MDNS_SERVICE_TYPE,
};
use anyhow::Result;
use chrono::Utc;
use mdns_sd::{ServiceDaemon, ServiceEvent, ServiceInfo};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex as StdMutex, OnceLock};
use std::time::{Duration, Instant};
use sysinfo::System;
use tokio::sync::RwLock;
use tracing::{debug, info, warn};

static MEM_SYS: OnceLock<StdMutex<System>> = OnceLock::new();
static AGENTS_CACHE: OnceLock<StdMutex<Option<(Instant, Vec<DetectedAgent>)>>> = OnceLock::new();
static TAILSCALE_SELF_CACHE: OnceLock<StdMutex<Option<(Instant, Option<String>)>>> = OnceLock::new();

/// Live cluster registry shared across router, MCP server, and CLI.
#[derive(Clone)]
pub struct PeerRegistry {
    pub local_node_id: String,
    pub local: Arc<RwLock<NodeInfo>>,
    pub peers: Arc<RwLock<HashMap<String, NodeInfo>>>,
    pub discovered_endpoints: Arc<RwLock<HashMap<String, String>>>,
    pub owned_pids: Arc<RwLock<HashSet<u32>>>,
    pub rpc_worker_active: Arc<RwLock<bool>>,
}

impl PeerRegistry {
    pub fn new(config: &MeshConfig) -> Self {
        let node_id = uuid::Uuid::new_v4().to_string();
        let initial = sample_local_node(&node_id, config, false);
        let mut endpoints = HashMap::new();
        for peer_url in &config.node.static_peers {
            let clean = peer_url.trim_end_matches('/').to_string();
            endpoints.insert(clean.clone(), clean);
        }
        Self {
            local_node_id: node_id,
            local: Arc::new(RwLock::new(initial)),
            peers: Arc::new(RwLock::new(HashMap::new())),
            discovered_endpoints: Arc::new(RwLock::new(endpoints)),
            owned_pids: Arc::new(RwLock::new(HashSet::new())),
            rpc_worker_active: Arc::new(RwLock::new(false)),
        }
    }

    pub async fn register_owned_pid(&self, pid: u32) {
        self.owned_pids.write().await.insert(pid);
    }

    pub async fn unregister_owned_pid(&self, pid: u32) {
        self.owned_pids.write().await.remove(&pid);
    }

    pub async fn owned_pids_snapshot(&self) -> HashSet<u32> {
        self.owned_pids.read().await.clone()
    }

    pub async fn set_rpc_worker_running(&self, active: bool) {
        *self.rpc_worker_active.write().await = active;
        self.local.write().await.rpc_worker_running = active;
    }

    pub async fn add_peer_endpoint(&self, endpoint: String) {
        let clean = endpoint.trim().trim_end_matches('/').to_string();
        if !clean.is_empty() {
            self.discovered_endpoints
                .write()
                .await
                .insert(format!("manual:{}", clean), clean);
        }
    }

    pub async fn remove_peer_endpoint(&self, endpoint: String) {
        let clean = endpoint.trim().trim_end_matches('/').to_string();
        self.discovered_endpoints
            .write()
            .await
            .retain(|_, v| v.trim_end_matches('/') != clean);
        self.peers
            .write()
            .await
            .retain(|_, p| p.endpoint.trim_end_matches('/') != clean);
    }

    /// Returns local node + all discovered peers sorted by routing score descending.
    pub async fn all_nodes_ranked(&self) -> Vec<NodeInfo> {
        let mut list = vec![self.local.read().await.clone()];
        let peers = self.peers.read().await;
        for peer in peers.values() {
            if peer.node_id != self.local_node_id {
                list.push(peer.clone());
            }
        }
        list.sort_by(|a, b| {
            b.routing_score()
                .partial_cmp(&a.routing_score())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        list
    }

    /// Ranked list of IDLE LLM-capable nodes for failover (capability-matched first, then others).
    pub async fn best_idle_llm_nodes_ranked(&self, capability: Option<&str>) -> Vec<NodeInfo> {
        let ranked = self.all_nodes_ranked().await;
        let mut matched = Vec::new();
        let mut fallback = Vec::new();
        for n in ranked {
            if n.status != NodeStatus::Idle || !n.llm_reachable || n.llm_endpoint.is_none() {
                continue;
            }
            let cap_ok = match capability {
                Some(cap) => n.capabilities.is_empty() || n.capabilities.iter().any(|c| c == cap),
                None => true,
            };
            if cap_ok {
                matched.push(n);
            } else {
                fallback.push(n);
            }
        }
        matched.extend(fallback);
        matched
    }

    /// Best IDLE node supporting a capability (or any IDLE node with reachable LLM if capability is empty).
    pub async fn best_idle_llm_node(&self, capability: Option<&str>) -> Option<NodeInfo> {
        self.best_idle_llm_nodes_ranked(capability)
            .await
            .into_iter()
            .next()
    }

    /// Best IDLE node for remote GPU/Python data execution.
    pub async fn best_idle_compute_node(&self) -> Option<NodeInfo> {
        let ranked = self.all_nodes_ranked().await;
        ranked.into_iter().find(|n| n.status == NodeStatus::Idle)
    }
}

/// Samples current machine hardware, GPU/VRAM load, busy state, and available CLI adapters.
pub fn sample_local_node(node_id: &str, config: &MeshConfig, llm_reachable: bool) -> NodeInfo {
    sample_local_node_with_pids(node_id, config, llm_reachable, false, &HashSet::new())
}

/// Samples current machine hardware while ignoring GPU load from locAIl-owned child PIDs.
pub fn sample_local_node_with_pids(
    node_id: &str,
    config: &MeshConfig,
    llm_reachable: bool,
    rpc_worker_running: bool,
    owned_pids: &HashSet<u32>,
) -> NodeInfo {
    let (total_ram_gb, free_ram_gb) = {
        let mtx = MEM_SYS.get_or_init(|| StdMutex::new(System::new()));
        let mut sys = mtx.lock().unwrap_or_else(|e| e.into_inner());
        sys.refresh_memory();
        (
            bytes_to_gb(sys.total_memory()),
            bytes_to_gb(sys.available_memory()),
        )
    };

    let gpus = detect_gpus(
        total_ram_gb,
        free_ram_gb,
        config.telemetry.busy_gpu_util_threshold_pct,
        config.telemetry.min_free_vram_gb,
        config.telemetry.os_reserve_gb,
        owned_pids,
    );

    let mut status = NodeStatus::Idle;
    let mut status_reason = None;

    for gpu in &gpus {
        if gpu.external_busy {
            status = NodeStatus::Busy;
            status_reason = gpu.busy_reason.clone();
            break;
        }
    }

    let detected_agents = detect_installed_agents_cached(config);
    let cli_adapters: Vec<String> = detected_agents
        .iter()
        .filter(|a| a.runnable_via_chat)
        .map(|a| a.id.clone())
        .collect();

    let port = config.listen_port();
    let local_ip = detect_lan_ip().unwrap_or_else(|| "127.0.0.1".to_string());

    NodeInfo {
        node_id: node_id.to_string(),
        name: config.resolved_node_name(),
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        endpoint: format!("http://{}:{}", local_ip, port),
        llm_endpoint: if config.llm.local_endpoint.is_empty() {
            None
        } else {
            Some(config.llm.local_endpoint.clone())
        },
        llm_reachable,
        status,
        status_reason,
        total_ram_gb,
        free_ram_gb,
        gpus,
        capabilities: config.llm.capabilities.clone(),
        cli_adapters,
        detected_agents,
        priority_weight: config.node.priority_weight,
        rpc_worker_running,
        rpc_port: config.llm.rpc_port,
        discovered_servers: Vec::new(),
        updated_at: Utc::now(),
    }
}

/// Rewrites a remote peer's loopback `llm_endpoint` (`127.0.0.1` / `localhost` / `0.0.0.0`)
/// to use the peer's reachable LAN or Tailscale host while preserving the LLM port.
pub fn normalize_peer_llm_endpoint(
    peer_api_endpoint: &str,
    llm_endpoint: Option<&str>,
) -> Option<String> {
    let llm_ep = llm_endpoint?.trim();
    if llm_ep.is_empty() {
        return None;
    }
    let peer_host = extract_host(peer_api_endpoint)?;
    let (scheme, rest) = if let Some(r) = llm_ep.strip_prefix("http://") {
        ("http://", r)
    } else if let Some(r) = llm_ep.strip_prefix("https://") {
        ("https://", r)
    } else {
        ("http://", llm_ep)
    };
    let (host_port, suffix) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, ""),
    };
    let (host, port_part) = match host_port.rsplit_once(':') {
        Some((h, p)) => (h, Some(p)),
        None => (host_port, None),
    };
    if matches!(host, "127.0.0.1" | "localhost" | "0.0.0.0" | "::1") {
        let rebuilt = match port_part {
            Some(p) => format!("{}{}:{}{}", scheme, peer_host, p, suffix),
            None => format!("{}{}{}", scheme, peer_host, suffix),
        };
        Some(rebuilt)
    } else {
        Some(llm_ep.to_string())
    }
}

fn extract_host(url: &str) -> Option<String> {
    let stripped = url
        .trim()
        .strip_prefix("http://")
        .or_else(|| url.trim().strip_prefix("https://"))
        .unwrap_or(url.trim());
    let host_port = stripped.split('/').next()?;
    let host = host_port.split(':').next()?.trim();
    if host.is_empty() {
        None
    } else {
        Some(host.to_string())
    }
}

/// Spawns background telemetry polling + mDNS advertisement/discovery + Tailscale discovery + peer health sync.
pub fn spawn_background_loops(registry: PeerRegistry, config: MeshConfig) {
    // 1. Local telemetry + local LLM reachability poller
    let reg_local = registry.clone();
    let cfg_local = config.clone();
    tokio::spawn(async move {
        let client = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(2))
            .build()
            .unwrap_or_default();
        let interval = Duration::from_secs(cfg_local.telemetry.poll_interval_secs.max(1));

        loop {
            let owned = reg_local.owned_pids_snapshot().await;
            let rpc_active = *reg_local.rpc_worker_active.read().await;
            let nid = reg_local.local_node_id.clone();
            let cfg_snap = cfg_local.clone();
            let Ok(mut info) = tokio::task::spawn_blocking(move || {
                sample_local_node_with_pids(&nid, &cfg_snap, false, rpc_active, &owned)
            })
            .await
            else {
                tokio::time::sleep(interval).await;
                continue;
            };
            let preferred_formats: Vec<String> = info
                .gpus
                .first()
                .map(|g| g.preferred_formats.clone())
                .unwrap_or_else(|| vec!["gguf".into()]);
            let servers = probe_local_servers(
                &client,
                &cfg_local.llm.local_endpoint,
                &preferred_formats,
            )
            .await;
            let locail_live = servers.iter().any(|s| s.id == "locail");
            if locail_live {
                info.llm_reachable = true;
            } else if let Some(first) = servers.first() {
                info.llm_reachable = true;
                info.llm_endpoint = Some(first.endpoint.clone());
            } else {
                info.llm_reachable = check_llm_health(&client, &cfg_local.llm.local_endpoint).await;
            }
            let has_loaded_runtime = servers.iter().any(|s| !s.loaded_models.is_empty());
            #[cfg(target_os = "macos")]
            if has_loaded_runtime {
                info.status = NodeStatus::Idle;
                info.status_reason = None;
                for g in &mut info.gpus {
                    g.external_busy = false;
                    g.busy_reason = None;
                }
            }
            #[cfg(not(target_os = "macos"))]
            let _ = has_loaded_runtime;
            info.discovered_servers = servers;
            *reg_local.local.write().await = info;
            tokio::time::sleep(interval).await;
        }
    });

    // 2. mDNS LAN advertisement & peer discovery
    if config.node.enable_mdns {
        let reg_mdns = registry.clone();
        let cfg_mdns = config.clone();
        tokio::spawn(async move {
            if let Err(err) = run_mdns_loop(reg_mdns, cfg_mdns).await {
                warn!("mDNS discovery loop stopped: {}", err);
            }
        });
    }

    // 2b. Automatic Tailscale peer discovery (works across Wi-Fi AP isolation & VPNs)
    let reg_ts = registry.clone();
    let default_port = config.listen_port();
    tokio::spawn(async move {
        loop {
            let ts_peers = tokio::task::spawn_blocking(discover_tailscale_peer_ips)
                .await
                .unwrap_or_default();
            if !ts_peers.is_empty() {
                let mut eps = reg_ts.discovered_endpoints.write().await;
                for (host, ip) in ts_peers {
                    let key = format!("ts:{}", host);
                    let url = format!("http://{}:{}", ip, default_port);
                    eps.entry(key).or_insert(url);
                }
            }
            tokio::time::sleep(Duration::from_secs(15)).await;
        }
    });

    // 3. Peer HTTP telemetry sync loop (deduplicated by node_id)
    let reg_peers = registry.clone();
    let cfg_peers = config.clone();
    tokio::spawn(async move {
        let client = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(3))
            .build()
            .unwrap_or_default();
        let interval = Duration::from_secs(cfg_peers.telemetry.poll_interval_secs.max(2));
        let mut endpoint_to_node_id: HashMap<String, String> = HashMap::new();

        loop {
            let endpoints: Vec<(String, String)> = reg_peers
                .discovered_endpoints
                .read()
                .await
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();

            let local_ep = reg_peers.local.read().await.endpoint.clone();
            let local_node_id = reg_peers.local_node_id.clone();
            let mut reachable_node_ids = HashSet::new();
            let mut failing_node_ids = HashSet::new();

            let poll_futs = endpoints.into_iter().filter_map(|(_key, ep)| {
                if ep == local_ep {
                    return None;
                }
                let c = client.clone();
                Some(async move {
                    let url = format!("{}/api/status", ep.trim_end_matches('/'));
                    let res = match c.get(&url).send().await {
                        Ok(resp) if resp.status().is_success() => resp.json::<NodeInfo>().await.ok(),
                        _ => None,
                    };
                    (ep, res)
                })
            });

            for (ep, maybe_info) in futures_util::future::join_all(poll_futs).await {
                match maybe_info {
                    Some(mut peer_info) => {
                        if peer_info.node_id == local_node_id {
                            continue;
                        }
                        let nid = peer_info.node_id.clone();
                        peer_info.endpoint = ep.clone();
                        peer_info.llm_endpoint = normalize_peer_llm_endpoint(
                            &ep,
                            peer_info.llm_endpoint.as_deref(),
                        );
                        for srv in &mut peer_info.discovered_servers {
                            if let Some(rewritten) =
                                normalize_peer_llm_endpoint(&ep, Some(&srv.endpoint))
                            {
                                srv.endpoint = rewritten;
                            }
                        }
                        endpoint_to_node_id.insert(ep.clone(), nid.clone());
                        reachable_node_ids.insert(nid.clone());
                        reg_peers.peers.write().await.insert(nid, peer_info);
                    }
                    None => {
                        if let Some(nid) = endpoint_to_node_id.get(&ep) {
                            failing_node_ids.insert(nid.clone());
                        }
                    }
                }
            }

            // Only mark a previously-seen node Offline if NONE of its endpoints succeeded this cycle
            for nid in failing_node_ids {
                if !reachable_node_ids.contains(&nid) {
                    if let Some(existing) = reg_peers.peers.write().await.get_mut(&nid) {
                        existing.status = NodeStatus::Offline;
                        existing.status_reason = Some("Unreachable / asleep".to_string());
                    }
                }
            }
            tokio::time::sleep(interval).await;
        }
    });
}

/// Discovers this machine's own Tailscale IPv4 (`100.x.y.z`) if Tailscale is running (cached 60s).
pub fn detect_tailscale_self_ipv4() -> Option<String> {
    let mtx = TAILSCALE_SELF_CACHE.get_or_init(|| StdMutex::new(None));
    if let Ok(guard) = mtx.lock() {
        if let Some((ts, ref cached)) = *guard {
            if ts.elapsed() < Duration::from_secs(60) {
                return cached.clone();
            }
        }
    }
    let candidates = [
        "tailscale",
        "/usr/local/bin/tailscale",
        "/Applications/Tailscale.app/Contents/MacOS/Tailscale",
        r"C:\Program Files\Tailscale\tailscale.exe",
    ];
    let mut found = None;
    for bin in candidates {
        let Ok(out) = std::process::Command::new(bin).args(["ip", "-4"]).output() else {
            continue;
        };
        if !out.status.success() {
            continue;
        }
        if let Some(ip) = String::from_utf8_lossy(&out.stdout)
            .lines()
            .map(str::trim)
            .find(|l| l.starts_with("100.") && l.contains('.'))
        {
            found = Some(ip.to_string());
            break;
        }
    }
    if let Ok(mut guard) = mtx.lock() {
        *guard = Some((Instant::now(), found.clone()));
    }
    found
}

/// Discovers online Tailscale peers (`(hostname, ipv4)`) via `tailscale status --json`.
pub fn discover_tailscale_peer_ips() -> Vec<(String, String)> {
    let candidates = [
        "tailscale",
        "/usr/local/bin/tailscale",
        "/Applications/Tailscale.app/Contents/MacOS/Tailscale",
        r"C:\Program Files\Tailscale\tailscale.exe",
    ];
    for bin in candidates {
        let Ok(out) = std::process::Command::new(bin)
            .args(["status", "--json"])
            .output()
        else {
            continue;
        };
        if !out.status.success() {
            continue;
        }
        let Ok(val) = serde_json::from_slice::<serde_json::Value>(&out.stdout) else {
            continue;
        };
        let Some(peers_obj) = val.get("Peer").and_then(|p| p.as_object()) else {
            return Vec::new();
        };
        let mut results = Vec::new();
        for (_k, peer) in peers_obj {
            if !peer.get("Online").and_then(|v| v.as_bool()).unwrap_or(false) {
                continue;
            }
            let host = peer
                .get("HostName")
                .and_then(|v| v.as_str())
                .unwrap_or("peer")
                .to_string();
            if let Some(ips) = peer.get("TailscaleIPs").and_then(|v| v.as_array()) {
                if let Some(ipv4) = ips
                    .iter()
                    .filter_map(|v| v.as_str())
                    .find(|ip| ip.contains('.'))
                {
                    results.push((host, ipv4.to_string()));
                }
            }
        }
        return results;
    }
    Vec::new()
}

async fn run_mdns_loop(registry: PeerRegistry, config: MeshConfig) -> Result<()> {
    let mdns = ServiceDaemon::new()?;
    // Avoid noisy IPv6 / macOS virtual peer-to-peer interface errors (e.g. nan0 / awdl0 Network is down)
    let _ = mdns.disable_interface(mdns_sd::IfKind::IPv6);
    for iface in ["nan0", "awdl0", "llw0"] {
        let _ = mdns.disable_interface(iface);
    }
    let port = config.listen_port();
    let instance_name = format!(
        "{}-{}",
        config.resolved_node_name(),
        &registry.local_node_id[..6]
    );
    let host_name = format!("{}.local.", config.resolved_node_name());

    let mut properties = HashMap::new();
    properties.insert("node_id".to_string(), registry.local_node_id.clone());
    properties.insert("os".to_string(), std::env::consts::OS.to_string());

    let service_info = ServiceInfo::new(
        MDNS_SERVICE_TYPE,
        &instance_name,
        &host_name,
        "",
        port,
        Some(properties),
    )?
    .enable_addr_auto();

    mdns.register(service_info)?;
    info!(
        "mDNS advertising {} on port {} ({})",
        instance_name, port, MDNS_SERVICE_TYPE
    );

    let receiver = mdns.browse(MDNS_SERVICE_TYPE)?;
    let mut fullname_to_node_id: HashMap<String, String> = HashMap::new();
    loop {
        match receiver.recv_async().await {
            Ok(ServiceEvent::ServiceResolved(info)) => {
                let remote_id = info
                    .get_property_val_str("node_id")
                    .unwrap_or("")
                    .to_string();
                if remote_id == registry.local_node_id {
                    continue;
                }
                if !remote_id.is_empty() {
                    fullname_to_node_id.insert(info.get_fullname().to_string(), remote_id);
                }
                if let Some(addr) = info.get_addresses_v4().into_iter().next() {
                    let ep = format!("http://{}:{}", addr, info.get_port());
                    debug!("mDNS discovered peer {} at {}", info.get_fullname(), ep);
                    registry
                        .discovered_endpoints
                        .write()
                        .await
                        .insert(info.get_fullname().to_string(), ep);
                }
            }
            Ok(ServiceEvent::ServiceRemoved(_, fullname)) => {
                let removed_ep = registry
                    .discovered_endpoints
                    .write()
                    .await
                    .remove(&fullname);
                let maybe_nid = fullname_to_node_id.remove(&fullname);
                let mut peers_guard = registry.peers.write().await;
                if let Some(nid) = maybe_nid {
                    if let Some(peer) = peers_guard.get_mut(&nid) {
                        peer.status = NodeStatus::Offline;
                        peer.status_reason = Some("mDNS peer departed".to_string());
                    }
                } else if let Some(ep) = removed_ep {
                    for peer in peers_guard.values_mut() {
                        if peer.endpoint == ep {
                            peer.status = NodeStatus::Offline;
                            peer.status_reason = Some("mDNS peer departed".to_string());
                        }
                    }
                }
            }
            Ok(_) => {}
            Err(e) => {
                warn!("mDNS browse error: {}", e);
                tokio::time::sleep(Duration::from_secs(2)).await;
            }
        }
    }
}

async fn probe_local_servers(
    client: &reqwest::Client,
    local_llm_endpoint: &str,
    preferred_formats: &[String],
) -> Vec<DiscoveredServer> {
    let candidates: Vec<(&str, &str, String)> = vec![
        ("locail", "locAIl llama-server", local_llm_endpoint.trim_end_matches('/').to_string()),
        ("unsloth", "Unsloth Studio", "http://127.0.0.1:8888".to_string()),
        ("lmstudio", "LM Studio", "http://127.0.0.1:1234".to_string()),
        ("ollama", "Ollama", "http://127.0.0.1:11434".to_string()),
        ("mlx", "MLX / vLLM Server", "http://127.0.0.1:8000".to_string()),
        ("jan", "Jan Local Server", "http://127.0.0.1:1337".to_string()),
    ];

    let futs = candidates.into_iter().map(|(id, label, ep)| {
        let c = client.clone();
        let fmts = preferred_formats.to_vec();
        async move {
            if ep.is_empty() {
                return None;
            }
            let models_url = format!("{}/v1/models", ep);
            let mut req_builder = c.get(&models_url);
            if id == "lmstudio" {
                if let Ok(tok) = std::env::var("LM_API_TOKEN") {
                    if !tok.trim().is_empty() {
                        req_builder = req_builder.bearer_auth(tok.trim());
                    }
                }
            }
            if let Ok(resp) = req_builder.send().await {
                if resp.status().as_u16() == 401 || resp.status().as_u16() == 403 {
                    return Some(DiscoveredServer {
                        id: id.to_string(),
                        label: label.to_string(),
                        endpoint: ep,
                        models: Vec::new(),
                        loaded_models: Vec::new(),
                        auth_required: true,
                    });
                }
                if resp.status().is_success() {
                    if let Ok(val) = resp.json::<serde_json::Value>().await {
                        let mut models = Vec::new();
                        let mut loaded_models = Vec::new();
                        if let Some(arr) = val.get("data").and_then(|d| d.as_array()) {
                            for item in arr {
                                if let Some(mid) = item.get("id").and_then(|v| v.as_str()) {
                                    models.push(mid.to_string());
                                    if item.get("loaded").and_then(|v| v.as_bool()).unwrap_or(false) {
                                        loaded_models.push(mid.to_string());
                                    }
                                }
                            }
                        }
                        sort_models_for_formats(&mut models, &fmts);
                        return Some(DiscoveredServer {
                            id: id.to_string(),
                            label: label.to_string(),
                            endpoint: ep,
                            models,
                            loaded_models,
                            auth_required: false,
                        });
                    }
                }
            }
            if id == "locail" && check_llm_health(&c, &ep).await {
                return Some(DiscoveredServer {
                    id: id.to_string(),
                    label: label.to_string(),
                    endpoint: ep,
                    models: Vec::new(),
                    loaded_models: Vec::new(),
                    auth_required: false,
                });
            }
            None
        }
    });

    futures_util::future::join_all(futs)
        .await
        .into_iter()
        .flatten()
        .collect()
}

async fn check_llm_health(client: &reqwest::Client, endpoint: &str) -> bool {
    if endpoint.trim().is_empty() {
        return false;
    }
    let base = endpoint.trim_end_matches('/');
    // llama-server exposes /health and /v1/models; Ollama exposes /v1/models
    for path in ["/health", "/v1/models"] {
        if let Ok(resp) = client.get(format!("{}{}", base, path)).send().await {
            if resp.status().is_success() {
                return true;
            }
        }
    }
    false
}

fn detect_gpus(
    total_ram_gb: f64,
    free_ram_gb: f64,
    busy_util_threshold: u32,
    min_free_vram_gb: f64,
    os_reserve_gb: f64,
    owned_pids: &HashSet<u32>,
) -> Vec<GpuDevice> {
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    {
        if let Some(nv_gpus) =
            detect_nvidia_nvml(busy_util_threshold, min_free_vram_gb, owned_pids)
        {
            if !nv_gpus.is_empty() {
                return nv_gpus;
            }
        }
    }

    #[cfg(target_os = "linux")]
    {
        if let Some(amd_gpus) = detect_amd_rocm(busy_util_threshold, min_free_vram_gb) {
            if !amd_gpus.is_empty() {
                return amd_gpus;
            }
        }
    }

    #[cfg(target_os = "macos")]
    {
        let chip = detect_apple_chip_name().unwrap_or_else(|| "Apple Silicon".to_string());
        // Reserve at least 25% of unified memory OR `os_reserve_gb`, whichever is larger
        let reserve = os_reserve_gb.max(total_ram_gb * 0.25);
        let gpu_budget_gb = ((total_ram_gb - reserve).max(0.0) * 10.0).round() / 10.0;
        let gpu_free_gb = (((free_ram_gb - os_reserve_gb).max(0.0)).min(gpu_budget_gb) * 10.0).round() / 10.0;
        // On macOS, sysinfo::available_memory() fluctuates under active Metal/MLX/llama.cpp
        // allocations. When locAIl itself owns a running LLM/RPC process, never self-evict.
        let (external_busy, busy_reason) = if !owned_pids.is_empty() {
            (false, None)
        } else if gpu_free_gb < min_free_vram_gb {
            (
                true,
                Some(format!(
                    "Unified memory low ({:.1} GB free < {:.1} GB threshold)",
                    gpu_free_gb, min_free_vram_gb
                )),
            )
        } else {
            (false, None)
        };
        let _ = busy_util_threshold;
        return vec![GpuDevice {
            name: format!("{} (Unified Memory)", chip),
            vendor: "apple".to_string(),
            total_vram_gb: gpu_budget_gb,
            free_vram_gb: gpu_free_gb,
            utilization_pct: 0,
            external_busy,
            busy_reason,
            compute_capability: Some("apple-metal".to_string()),
            preferred_formats: vec!["mlx".into(), "splash".into(), "gguf".into()],
            supports_nvfp4: false,
            supports_fp8: false,
            supports_mlx: cfg!(target_arch = "aarch64"),
        }];
    }

    #[cfg(not(target_os = "macos"))]
    {
        let _ = owned_pids;
        // Enforce the same OS memory reserve on Windows and Linux CPU/system-RAM hosts
        let reserve = os_reserve_gb.max(0.0);
        let safe_total_gb = ((total_ram_gb - reserve).max(0.0) * 10.0).round() / 10.0;
        let safe_free_gb = ((free_ram_gb - reserve).max(0.0) * 10.0).round() / 10.0;
        let is_low = free_ram_gb < reserve.max(min_free_vram_gb);
        vec![GpuDevice {
            name: "CPU / System Memory".to_string(),
            vendor: "cpu".to_string(),
            total_vram_gb: safe_total_gb,
            free_vram_gb: safe_free_gb,
            utilization_pct: 0,
            external_busy: is_low,
            busy_reason: if is_low {
                Some(format!(
                    "Free RAM {:.1} GB below OS reserve/threshold ({:.1} GB)",
                    free_ram_gb,
                    reserve.max(min_free_vram_gb)
                ))
            } else {
                None
            },
            compute_capability: None,
            preferred_formats: vec!["gguf".into()],
            supports_nvfp4: false,
            supports_fp8: false,
            supports_mlx: false,
        }]
    }
}

#[cfg(any(target_os = "windows", target_os = "linux"))]
fn detect_nvidia_nvml(
    busy_util_threshold: u32,
    min_free_vram_gb: f64,
    owned_pids: &HashSet<u32>,
) -> Option<Vec<GpuDevice>> {
    use nvml_wrapper::enums::device::UsedGpuMemory;
    use nvml_wrapper::Nvml;

    static NVML_INSTANCE: OnceLock<Option<Nvml>> = OnceLock::new();
    let nvml = NVML_INSTANCE.get_or_init(|| Nvml::init().ok()).as_ref()?;
    let count = nvml.device_count().ok()?;
    let mut devices = Vec::new();

    for idx in 0..count {
        if let Ok(dev) = nvml.device_by_index(idx) {
            let name = dev.name().unwrap_or_else(|_| format!("NVIDIA GPU {}", idx));
            let mem = dev.memory_info().ok();
            let util = dev.utilization_rates().ok();

            let total_gb = mem.as_ref().map(|m| bytes_to_gb(m.total)).unwrap_or(0.0);
            let free_gb = mem.as_ref().map(|m| bytes_to_gb(m.free)).unwrap_or(0.0);
            let util_pct = util.map(|u| u.gpu).unwrap_or(0);

            let mut foreign_heavy_proc = false;
            if let Ok(procs) = dev.running_graphics_processes() {
                for p in procs {
                    if !owned_pids.contains(&p.pid) {
                        // On Windows WDDM, desktop compositors (dwm.exe) report Unavailable;
                        // only treat processes with measured >512 MiB VRAM as heavy external workloads.
                        let is_heavy = match p.used_gpu_memory {
                            UsedGpuMemory::Used(b) => b > 512 * 1024 * 1024,
                            UsedGpuMemory::Unavailable => false,
                        };
                        if is_heavy {
                            foreign_heavy_proc = true;
                            break;
                        }
                    }
                }
            }
            if !foreign_heavy_proc {
                if let Ok(procs) = dev.running_compute_processes() {
                    for p in procs {
                        if !owned_pids.contains(&p.pid) {
                            let is_heavy = match p.used_gpu_memory {
                                UsedGpuMemory::Used(b) => b > 512 * 1024 * 1024,
                                UsedGpuMemory::Unavailable => false,
                            };
                            if is_heavy {
                                foreign_heavy_proc = true;
                                break;
                            }
                        }
                    }
                }
            }

            // If locAIl owns an active LLM/RPC process on this GPU and no foreign heavy process
            // is running, do not self-evict on high utilization or model VRAM allocation.
            let (external_busy, busy_reason) = if !owned_pids.is_empty() && !foreign_heavy_proc {
                (false, None)
            } else if foreign_heavy_proc && (util_pct >= busy_util_threshold || free_gb < min_free_vram_gb) {
                (
                    true,
                    Some(format!(
                        "External GPU workload detected ({}% util, {:.1} GB free)",
                        util_pct, free_gb
                    )),
                )
            } else if util_pct >= busy_util_threshold {
                (
                    true,
                    Some(format!(
                        "GPU utilization {}% >= {}% (active desktop/gaming workload)",
                        util_pct, busy_util_threshold
                    )),
                )
            } else if free_gb < min_free_vram_gb {
                (
                    true,
                    Some(format!(
                        "Free VRAM {:.1} GB < {:.1} GB threshold",
                        free_gb, min_free_vram_gb
                    )),
                )
            } else {
                (false, None)
            };

            let cc = dev.cuda_compute_capability().ok();
            let (compute_capability, preferred_formats, supports_nvfp4, supports_fp8) =
                match cc {
                    Some(c) => {
                        let (fmts, nvfp4, fp8) = classify_nvidia_capabilities(c.major, c.minor);
                        (
                            Some(format!("{}.{}", c.major, c.minor)),
                            fmts,
                            nvfp4,
                            fp8,
                        )
                    }
                    None => (None, vec!["gguf".into()], false, false),
                };

            devices.push(GpuDevice {
                name,
                vendor: "nvidia".to_string(),
                total_vram_gb: total_gb,
                free_vram_gb: free_gb,
                utilization_pct: util_pct,
                external_busy,
                busy_reason,
                compute_capability,
                preferred_formats,
                supports_nvfp4,
                supports_fp8,
                supports_mlx: false,
            });
        }
    }
    Some(devices)
}

#[cfg(target_os = "linux")]
fn detect_amd_rocm(busy_util_threshold: u32, min_free_vram_gb: f64) -> Option<Vec<GpuDevice>> {
    let out = std::process::Command::new("rocm-smi")
        .args(["--showproductname", "--showmeminfo", "vram", "--showuse", "--json"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let parsed: serde_json::Value = serde_json::from_slice(&out.stdout).ok()?;
    let map = parsed.as_object()?;
    let mut devices = Vec::new();

    for (card_key, card) in map {
        let name = card
            .get("Card Series")
            .or_else(|| card.get("Card model"))
            .and_then(|v| v.as_str())
            .unwrap_or(card_key)
            .to_string();
        let total_bytes = card
            .get("VRAM Total Memory (B)")
            .and_then(|v| v.as_str())
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0);
        let used_bytes = card
            .get("VRAM Total Used Memory (B)")
            .and_then(|v| v.as_str())
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0);
        let util_pct = card
            .get("GPU use (%)")
            .and_then(|v| v.as_str())
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(0);

        let total_gb = bytes_to_gb(total_bytes);
        let free_gb = bytes_to_gb(total_bytes.saturating_sub(used_bytes));
        let (external_busy, busy_reason) = if util_pct >= busy_util_threshold {
            (
                true,
                Some(format!(
                    "AMD GPU utilization {}% >= {}% (active workload)",
                    util_pct, busy_util_threshold
                )),
            )
        } else if free_gb < min_free_vram_gb {
            (
                true,
                Some(format!(
                    "Free VRAM {:.1} GB < {:.1} GB threshold",
                    free_gb, min_free_vram_gb
                )),
            )
        } else {
            (false, None)
        };

        devices.push(GpuDevice {
            name,
            vendor: "amd".to_string(),
            total_vram_gb: total_gb,
            free_vram_gb: free_gb,
            utilization_pct: util_pct,
            external_busy,
            busy_reason,
            compute_capability: Some("rocm".to_string()),
            preferred_formats: vec!["gguf".into(), "fp8".into(), "awq".into()],
            supports_nvfp4: false,
            supports_fp8: false,
            supports_mlx: false,
        });
    }
    Some(devices)
}

#[cfg(target_os = "macos")]
fn detect_apple_chip_name() -> Option<String> {
    static APPLE_CHIP: OnceLock<Option<String>> = OnceLock::new();
    APPLE_CHIP
        .get_or_init(|| {
            let out = std::process::Command::new("sysctl")
                .args(["-n", "machdep.cpu.brand_string"])
                .output()
                .ok()?;
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if s.is_empty() {
                None
            } else {
                Some(s)
            }
        })
        .clone()
}

fn detect_installed_agents_cached(config: &MeshConfig) -> Vec<DetectedAgent> {
    let mtx = AGENTS_CACHE.get_or_init(|| StdMutex::new(None));
    if let Ok(guard) = mtx.lock() {
        if let Some((ts, ref cached)) = *guard {
            if ts.elapsed() < Duration::from_secs(60) {
                return cached.clone();
            }
        }
    }
    let fresh = detect_installed_agents(config);
    if let Ok(mut guard) = mtx.lock() {
        *guard = Some((Instant::now(), fresh.clone()));
    }
    fresh
}

/// Dynamically auto-detects installed AI agent CLIs, local LLM runtimes, and macOS desktop apps.
pub fn detect_installed_agents(config: &MeshConfig) -> Vec<DetectedAgent> {
    let mut found = Vec::new();

    let candidates: Vec<(&str, &str, &str, &str, bool)> = vec![
        ("claude", "Claude Code CLI", "cli", &config.cli_adapters.claude_bin, config.cli_adapters.enable_claude),
        ("agy", "Antigravity CLI", "cli", &config.cli_adapters.agy_bin, config.cli_adapters.enable_agy),
        ("gemini", "Gemini CLI", "cli", "gemini", true),
        ("codex", "Codex CLI", "cli", "codex", true),
        ("opencode", "OpenCode CLI", "cli", "opencode", true),
        ("goose", "Goose Agent CLI", "cli", "goose", true),
        ("aider", "Aider CLI", "cli", "aider", true),
        ("openclaw", "OpenClaw", "cli", "openclaw", false),
        ("ollama", "Ollama", "local_server", "ollama", false),
        ("lms", "LM Studio CLI", "local_server", "lms", false),
        ("unsloth", "Unsloth CLI", "local_server", "unsloth", false),
        ("mlx-lm", "MLX-LM Server", "local_server", "mlx_lm.server", false),
        ("vllm", "vLLM Server", "local_server", "vllm", false),
    ];

    for (id, label, kind, bin, runnable) in candidates {
        if let Some(resolved) = find_binary_path(bin) {
            found.push(DetectedAgent {
                id: id.to_string(),
                label: label.to_string(),
                kind: kind.to_string(),
                binary_or_path: resolved,
                runnable_via_chat: runnable,
            });
        }
    }

    #[cfg(target_os = "macos")]
    {
        let apps = [
            ("claude-desktop", "Claude Desktop App", "/Applications/Claude.app"),
            ("antigravity-app", "Antigravity App", "/Applications/Antigravity.app"),
            ("lmstudio-app", "LM Studio App", "/Applications/LM Studio.app"),
            ("unsloth-app", "Unsloth Studio", "/Applications/Unsloth.app"),
            ("cursor-app", "Cursor App", "/Applications/Cursor.app"),
            ("ollama-app", "Ollama App", "/Applications/Ollama.app"),
            ("jan-app", "Jan App", "/Applications/Jan.app"),
        ];
        for (id, label, path) in apps {
            if std::path::Path::new(path).exists() {
                found.push(DetectedAgent {
                    id: id.to_string(),
                    label: label.to_string(),
                    kind: "desktop_app".to_string(),
                    binary_or_path: path.to_string(),
                    runnable_via_chat: false,
                });
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            let unsloth_dir = std::path::PathBuf::from(&home).join(".unsloth");
            if unsloth_dir.is_dir() && !found.iter().any(|a| a.id == "unsloth-app") {
                found.push(DetectedAgent {
                    id: "unsloth-app".to_string(),
                    label: "Unsloth Studio".to_string(),
                    kind: "desktop_app".to_string(),
                    binary_or_path: unsloth_dir.display().to_string(),
                    runnable_via_chat: false,
                });
            }
        }
    }

    #[cfg(target_os = "windows")]
    {
        let local_app = std::env::var("LOCALAPPDATA").unwrap_or_default();
        let user_prof = std::env::var("USERPROFILE").unwrap_or_default();
        let win_apps = [
            ("lmstudio-app", "LM Studio", format!("{}\\Programs\\LM Studio", local_app)),
            ("lmstudio-home", "LM Studio", format!("{}\\.lmstudio", user_prof)),
            ("unsloth-app", "Unsloth Studio", format!("{}\\Programs\\Unsloth", local_app)),
            ("unsloth-home", "Unsloth Studio", format!("{}\\.unsloth", user_prof)),
            ("ollama-app", "Ollama", format!("{}\\Programs\\Ollama\\ollama.exe", local_app)),
            ("antigravity-app", "Antigravity App", format!("{}\\Programs\\Antigravity", local_app)),
            ("cursor-app", "Cursor App", format!("{}\\Programs\\cursor", local_app)),
            ("claude-desktop", "Claude Desktop", format!("{}\\AnthropicClaude", local_app)),
        ];
        let mut seen_labels = std::collections::HashSet::new();
        for (id, label, path) in win_apps {
            if !path.is_empty() && std::path::Path::new(&path).exists() && seen_labels.insert(label) {
                found.push(DetectedAgent {
                    id: id.to_string(),
                    label: label.to_string(),
                    kind: "desktop_app".to_string(),
                    binary_or_path: path,
                    runnable_via_chat: false,
                });
            }
        }
    }

    #[cfg(target_os = "linux")]
    {
        if let Ok(home) = std::env::var("HOME") {
            let linux_dirs = [
                ("unsloth-app", "Unsloth Studio", format!("{}/.unsloth", home)),
                ("lmstudio-app", "LM Studio", format!("{}/.lmstudio", home)),
                ("ollama-app", "Ollama", format!("{}/.ollama", home)),
            ];
            for (id, label, path) in linux_dirs {
                if std::path::Path::new(&path).exists() && !found.iter().any(|a| a.label == label) {
                    found.push(DetectedAgent {
                        id: id.to_string(),
                        label: label.to_string(),
                        kind: "desktop_app".to_string(),
                        binary_or_path: path,
                        runnable_via_chat: false,
                    });
                }
            }
        }
    }

    found
}

fn find_binary_path(bin: &str) -> Option<String> {
    let probe = if cfg!(target_os = "windows") {
        "where"
    } else {
        "which"
    };
    if let Ok(out) = std::process::Command::new(probe).arg(bin).output() {
        if out.status.success() {
            let line = String::from_utf8_lossy(&out.stdout)
                .lines()
                .next()
                .unwrap_or("")
                .trim()
                .to_string();
            if !line.is_empty() {
                return Some(line);
            }
        }
    }

    // Fallback check in common user/Homebrew directories (for GUI .app launches with minimal PATH)
    #[cfg(not(target_os = "windows"))]
    {
        let home = std::env::var("HOME").unwrap_or_default();
        let extra_dirs = [
            "/opt/homebrew/bin".to_string(),
            "/usr/local/bin".to_string(),
            format!("{}/.local/bin", home),
            format!("{}/.lmstudio/bin", home),
            format!("{}/.openclaw/bin", home),
            format!("{}/Library/Application Support/Antigravity/bin", home),
        ];
        for dir in extra_dirs {
            let candidate = std::path::PathBuf::from(dir).join(bin);
            if candidate.is_file() {
                return Some(candidate.display().to_string());
            }
        }
    }
    None
}

fn detect_lan_ip() -> Option<String> {
    let socket = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
    socket.connect("8.8.8.8:80").ok()?;
    Some(socket.local_addr().ok()?.ip().to_string())
}

fn bytes_to_gb(bytes: u64) -> f64 {
    ((bytes as f64) / 1_073_741_824.0 * 10.0).round() / 10.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewrites_loopback_llm_endpoint_to_peer_host() {
        assert_eq!(
            normalize_peer_llm_endpoint("http://100.68.17.88:7777", Some("http://127.0.0.1:8080"))
                .as_deref(),
            Some("http://100.68.17.88:8080")
        );
        assert_eq!(
            normalize_peer_llm_endpoint("http://192.168.50.226:7777", Some("http://localhost:11434/v1"))
                .as_deref(),
            Some("http://192.168.50.226:11434/v1")
        );
        assert_eq!(
            normalize_peer_llm_endpoint("http://100.68.17.88:7777", Some("http://10.0.0.5:8080"))
                .as_deref(),
            Some("http://10.0.0.5:8080")
        );
    }
}
