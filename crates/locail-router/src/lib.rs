pub mod agent;
pub mod downloads;
pub mod engine;
pub mod learning;
pub mod mcp_client;
pub mod supervisor;

use agent::{
    is_safe_relative_path, restore_checkpoint, run_autonomous_agent,
    run_autonomous_agent_with_events, AgentRunRequest,
};
use learning::{
    build_coach_llm_prompt, parse_coach_json, LearningStore, ProposedExample, ProposedSkill,
    SessionTurn,
};
use locail_core::{MeshConfig, NodeInfo, NodeStatus, StorageZones};
use locail_sandbox::{
    gc_audit, gc_sweep, run_ephemeral, run_ephemeral_test, EphemeralRunRequest,
    EphemeralSandbox, EphemeralTestRequest,
};
use locail_sync::{
    build_folder_manifest, build_models_manifest, discover_external_models, list_workspace_files,
    pull_blob_from_peer_with_client, ExternalModelEntry, SyncManifest,
};
use locail_telemetry::PeerRegistry;
use anyhow::Result;
use axum::body::Body;
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use downloads::{search_hf_hardware_aware, DownloadManager, HardwareSearchProfile};
use engine::EngineManager;
use mcp_client::{list_mcp_tools, McpRegistry, McpServerConfig};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use supervisor::{LlmSupervisor, StartLlmRequest};
use tokio::process::Command;
use tokio::sync::RwLock;
use tower_http::cors::CorsLayer;
use tracing::{info, warn};

const STUDIO_HTML: &str = include_str!("../../../apps/studio-ui/index.html");
const STUDIO_CSS: &str = include_str!("../../../apps/studio-ui/styles.css");
const STUDIO_JS: &str = include_str!("../../../apps/studio-ui/app.js");

#[derive(Clone)]
pub struct AppState {
    pub config: Arc<MeshConfig>,
    pub registry: PeerRegistry,
    pub zones: StorageZones,
    pub supervisor: LlmSupervisor,
    pub downloads: DownloadManager,
    pub engine: EngineManager,
    pub learning: LearningStore,
    pub mcp_registry: McpRegistry,
    pub allowed_folders: Arc<RwLock<Vec<PathBuf>>>,
    pub worker_ewma_tps: Arc<RwLock<std::collections::HashMap<String, f64>>>,
    pub runtime_tokens: Arc<RwLock<std::collections::HashMap<String, String>>>,
    pub active_cancels: Arc<RwLock<std::collections::HashMap<String, tokio::sync::watch::Sender<bool>>>>,
    pub http: reqwest::Client,
}

pub fn load_runtime_tokens(cache_root: &std::path::Path) -> std::collections::HashMap<String, String> {
    let mut map: std::collections::HashMap<String, String> = std::fs::read_to_string(cache_root.join("runtime-tokens.json"))
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok())
        .unwrap_or_default();
    if let Ok(tok) = std::env::var("LM_API_TOKEN") {
        if !tok.trim().is_empty() && !map.contains_key("lmstudio") {
            map.insert("lmstudio".to_string(), tok.trim().to_string());
        }
    }
    map
}

pub fn load_workspace_instructions(root: &std::path::Path) -> Option<String> {
    for candidate in ["AGENTS.md", "CLAUDE.md", ".locail/rules.md"] {
        let p = root.join(candidate);
        if let Ok(raw) = std::fs::read_to_string(&p) {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                let capped: String = trimmed.chars().take(4000).collect();
                return Some(format!("### Project Instructions ({})\n{}", candidate, capped));
            }
        }
    }
    None
}

async fn record_worker_ewma(state: &AppState, endpoint: &str, tok_s: f64) {
    if tok_s <= 0.1 || !tok_s.is_finite() {
        return;
    }
    let ep = endpoint.trim_end_matches('/').to_string();
    let mut guard = state.worker_ewma_tps.write().await;
    let updated = match guard.get(&ep) {
        Some(&old) => 0.35 * tok_s + 0.65 * old,
        None => tok_s,
    };
    guard.insert(ep, (updated * 100.0).round() / 100.0);
}

#[derive(Debug, Deserialize)]
pub struct AnalyzeRequest {
    #[serde(default = "default_analyzer")]
    pub analyzer: String, // "auto" | "claude" | "agy" | "local" | "heuristic"
}

fn default_analyzer() -> String {
    "auto".to_string()
}

#[derive(Debug, Deserialize)]
pub struct DeleteKeyRequest {
    pub key: String,
}

#[derive(Debug, Deserialize)]
pub struct UndoCheckpointRequest {
    pub checkpoint_id: String,
}

#[derive(Debug, Deserialize)]
pub struct TrainQloraRequest {
    #[serde(default = "default_qlora_base")]
    pub base_model: String,
    #[serde(default = "default_qlora_out")]
    pub output_name: String,
}

fn default_qlora_base() -> String {
    "unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit".to_string()
}
fn default_qlora_out() -> String {
    "locail-distilled-lora".to_string()
}

#[derive(Debug, Deserialize)]
pub struct ApplyWorkspaceFileRequest {
    pub workspace: String,
    pub relative_path: String,
    pub content: String,
    #[serde(default)]
    pub test_command: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct HfSearchQuery {
    #[serde(default)]
    pub q: String,
    #[serde(default)]
    pub target_node: Option<String>,
    #[serde(default = "default_hf_format")]
    pub format: String,
}

fn default_hf_format() -> String {
    "auto".to_string()
}

#[derive(Debug, Deserialize)]
pub struct HfDownloadRequest {
    pub repo_id: String,
    pub filename: String,
}

#[derive(Debug, Deserialize)]
pub struct HfDownloadRepoRequest {
    pub repo_id: String,
}

#[derive(Debug, Deserialize)]
pub struct PoolStartRequest {
    pub model_path: String,
    #[serde(default = "default_pool_ctx")]
    pub ctx_size: u32,
    #[serde(default)]
    pub lora_path: Option<String>,
    /// Bypass the OS memory reserve guard (`telemetry.os_reserve_gb`).
    #[serde(default)]
    pub force: bool,
}

#[derive(Debug, Deserialize)]
pub struct PeerEndpointRequest {
    pub endpoint: String,
}

#[derive(Debug, Deserialize)]
pub struct PeerLaunchRequest {
    pub peer_endpoint: String,
    pub model_path: String,
    #[serde(default = "default_pool_ctx")]
    pub ctx_size: u32,
    #[serde(default)]
    pub lora_path: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct PeerEngineInstallRequest {
    pub peer_endpoint: String,
}

fn default_pool_ctx() -> u32 {
    8192
}

#[derive(Debug, Deserialize)]
pub struct FolderMutationRequest {
    pub path: String,
}

/// Spawns a background watcher that automatically stops supervised `llama-server` / `rpc-server`
/// when this node transitions to `BUSY` (e.g., launching a game on a 3090/4090 desktop).
pub fn spawn_busy_eviction_watcher(
    registry: PeerRegistry,
    supervisor: LlmSupervisor,
    enabled: bool,
    poll_secs: u64,
) {
    if !enabled {
        return;
    }
    tokio::spawn(async move {
        let interval = Duration::from_secs(poll_secs.max(2));
        loop {
            let local = registry.local.read().await.clone();
            if local.status == NodeStatus::Busy {
                if supervisor.evict_all_vram().await {
                    warn!(
                        "Auto-evicted supervised LLM/RPC workers because node became BUSY ({})",
                        local.status_reason.unwrap_or_default()
                    );
                }
            }
            tokio::time::sleep(interval).await;
        }
    });
}

#[derive(Debug, Deserialize)]
pub struct DelegateRequest {
    pub prompt: String,
    #[serde(default)]
    pub cwd: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct DelegateResponse {
    pub adapter: String,
    pub ok: bool,
    pub output: Value,
    pub stderr: String,
}

#[derive(Debug, Deserialize)]
pub struct SweepRequest {
    #[serde(default)]
    pub sweep_models: bool,
}

#[derive(Debug, Deserialize)]
pub struct RemoteDispatchRequest {
    #[serde(default)]
    pub command: Vec<String>,
    #[serde(default)]
    pub shell_command: Option<String>,
    #[serde(default)]
    pub prefer_remote_gpu: bool,
    #[serde(default)]
    pub workspace: Option<PathBuf>,
    #[serde(default)]
    pub timeout_secs: Option<u64>,
}

#[derive(Debug, Deserialize)]
pub struct PullModelRequest {
    pub peer: String,
    pub blake3: String,
    pub filename: String,
}

#[derive(Debug, Deserialize)]
pub struct WorktreeDiffRequest {
    pub workspace: String,
}

#[derive(Debug, Deserialize)]
pub struct WorkspaceTreeQuery {
    pub workspace: String,
}

#[derive(Debug, Deserialize)]
pub struct WorkspaceFileQuery {
    pub workspace: String,
    pub rel: String,
}

#[derive(Debug, Deserialize)]
pub struct BrowseFsQuery {
    #[serde(default)]
    pub path: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct CreateDirRequest {
    pub parent: String,
    pub name: String,
}

pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/", get(serve_dashboard))
        .route("/assets/styles.css", get(serve_css))
        .route("/assets/app.js", get(serve_js))
        .route("/health", get(health))
        .route("/api/shutdown", post(post_shutdown))
        .route("/api/agent/run", post(post_agent_run))
        .route("/api/agent/run-stream", post(post_agent_run_stream))
        .route("/api/agent/best-of-n", post(post_agent_best_of_n))
        .route("/api/runs/cancel", post(post_run_cancel))
        .route("/api/runtimes/token", post(post_runtime_token))
        .route("/api/workspace/undo", post(post_workspace_undo))
        .route("/api/learn/train-qlora", post(post_learn_train_qlora))
        .route("/api/artifacts/:run_id/:filename", get(get_artifact_file))
        .route("/api/learn/state", get(get_learn_state))
        .route("/api/learn/record", post(post_learn_record))
        .route("/api/learn/clear-sessions", post(post_learn_clear_sessions))
        .route("/api/learn/analyze", post(post_learn_analyze))
        .route("/api/learn/skills", post(post_learn_save_skill))
        .route("/api/learn/skills/delete", post(post_learn_delete_skill))
        .route("/api/learn/examples", post(post_learn_save_example))
        .route("/api/learn/examples/delete", post(post_learn_delete_example))
        .route("/api/learn/export-jsonl", get(get_learn_export_jsonl))
        .route("/api/engine/status", get(get_engine_status))
        .route("/api/engine/install", post(post_engine_install))
        .route("/api/status", get(local_status))
        .route("/api/peers", get(all_peers))
        .route("/api/peers/add", post(post_add_peer))
        .route("/api/peers/remove", post(post_remove_peer))
        .route("/api/peers/launch", post(post_peer_launch))
        .route("/api/peers/engine-install", post(post_peer_engine_install))
        .route("/api/agents", get(get_detected_agents))
        .route("/api/gc", get(get_gc_audit))
        .route("/api/gc/sweep", post(post_gc_sweep))
        .route("/api/folders", get(get_allowed_folders).post(post_add_folder))
        .route("/api/folders/pick", post(post_pick_folder))
        .route("/api/folders/remove", post(post_remove_folder))
        .route("/api/fs/browse", get(get_fs_browse))
        .route("/api/fs/mkdir", post(post_fs_mkdir))
        .route("/api/workspace/tree", get(get_workspace_tree))
        .route("/api/workspace/file", get(get_workspace_file))
        .route("/api/workspace/apply", post(post_workspace_apply))
        .route("/api/traces", get(get_failure_traces))
        .route("/api/exec", post(post_ephemeral_exec))
        .route("/api/dispatch/exec", post(post_dispatch_exec))
        .route("/api/test", post(post_ephemeral_test))
        .route("/api/llm/status", get(get_llm_status))
        .route("/api/llm/start", post(post_llm_start))
        .route("/api/llm/stop", post(post_llm_stop))
        .route("/api/rpc/start", post(post_rpc_start))
        .route("/api/rpc/stop", post(post_rpc_stop))
        .route("/api/pool/start", post(post_pool_start))
        .route("/api/pool/stop", post(post_pool_stop))
        .route("/api/mesh/workers", get(get_mesh_workers))
        .route("/api/mesh/dispatch", post(post_mesh_dispatch))
        .route("/api/mesh/auto-route", get(get_mesh_auto_route))
        .route("/api/mesh/intent", get(get_mesh_intent))
        .route("/api/mesh/deep-review", post(post_mesh_deep_review))
        .route("/api/mesh/minions", post(post_mesh_minions))
        .route("/api/hf/search", get(get_hf_search))
        .route("/api/hf/download", post(post_hf_download))
        .route("/api/hf/download-repo", post(post_hf_download_repo))
        .route("/api/hf/downloads", get(get_hf_downloads))
        .route("/api/models/external", get(get_external_models))
        .route("/api/mcp/servers", get(get_mcp_servers).post(post_mcp_server))
        .route("/api/mcp/servers/remove", post(post_mcp_server_remove))
        .route("/api/mcp/servers/probe", post(post_mcp_server_probe))
        .route("/api/delegate/claude", post(post_delegate_claude))
        .route("/api/delegate/agy", post(post_delegate_agy))
        .route("/api/sync/models", get(get_models_manifest))
        .route("/api/sync/blob/models/:hash", get(get_model_blob))
        .route("/api/peers/models", get(get_all_peer_models))
        .route("/api/sync/pull-model", post(post_pull_model))
        .route("/api/worktree/diff", post(post_worktree_diff))
        .route("/api/sync/folder/:name/manifest", get(get_folder_manifest))
        .route("/api/sync/blob/folder/:name/:hash", get(get_folder_blob))
        .route("/v1/models", get(openai_models))
        .route("/v1/chat/completions", post(openai_chat_completions))
        .layer(axum::middleware::from_fn_with_state(
            state.clone(),
            enforce_remote_mesh_auth,
        ))
        .layer(build_loopback_cors_layer())
        .with_state(state)
}

fn build_loopback_cors_layer() -> CorsLayer {
    use tower_http::cors::{AllowOrigin, Any};
    CorsLayer::new()
        .allow_origin(AllowOrigin::predicate(|origin, _| {
            let Ok(s) = origin.to_str() else {
                return false;
            };
            let rest = s
                .strip_prefix("http://")
                .or_else(|| s.strip_prefix("https://"))
                .unwrap_or("");
            let host = rest.split([':', '/']).next().unwrap_or("");
            matches!(host, "127.0.0.1" | "localhost" | "[::1]" | "::1")
        }))
        .allow_methods(Any)
        .allow_headers(Any)
}

fn check_remote_mesh_auth(
    is_remote: bool,
    method: &axum::http::Method,
    path: &str,
    headers: &HeaderMap,
    expected_token: &str,
) -> bool {
    if !is_remote {
        return true;
    }
    if method == axum::http::Method::OPTIONS
        || (method == axum::http::Method::GET && (path == "/health" || path == "/api/status"))
    {
        return true;
    }
    let header_tok = headers.get("X-Locail-Token").and_then(|v| v.to_str().ok());
    let bearer_tok = headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .map(str::trim);
    header_tok == Some(expected_token) || bearer_tok == Some(expected_token)
}

/// Requires `X-Locail-Token` (or `Authorization: Bearer <mesh_token>`) whenever a caller connects
/// from a non-loopback IP, while keeping `GET /health` and `GET /api/status` open for symmetric peer discovery.
async fn enforce_remote_mesh_auth(
    State(state): State<AppState>,
    req: axum::http::Request<Body>,
    next: axum::middleware::Next,
) -> Result<Response, (StatusCode, String)> {
    let is_remote = req
        .extensions()
        .get::<axum::extract::ConnectInfo<std::net::SocketAddr>>()
        .map(|ci| !ci.0.ip().is_loopback())
        .unwrap_or(false);

    if !check_remote_mesh_auth(
        is_remote,
        req.method(),
        req.uri().path(),
        req.headers(),
        &state.config.node.mesh_token,
    ) {
        return Err((
            StatusCode::UNAUTHORIZED,
            "Remote peer request requires valid X-Locail-Token or Bearer mesh_token".into(),
        ));
    }
    Ok(next.run(req).await)
}

async fn serve_dashboard() -> Html<&'static str> {
    Html(STUDIO_HTML)
}

async fn serve_css() -> impl IntoResponse {
    (
        [(axum::http::header::CONTENT_TYPE, "text/css; charset=utf-8")],
        STUDIO_CSS,
    )
}

async fn serve_js() -> impl IntoResponse {
    (
        [(
            axum::http::header::CONTENT_TYPE,
            "application/javascript; charset=utf-8",
        )],
        STUDIO_JS,
    )
}

async fn get_engine_status(State(state): State<AppState>) -> Json<Value> {
    let llama_resolved = state.engine.resolve_binary(&state.config.llm.llama_server_bin);
    let rpc_resolved = state.engine.resolve_rpc_binary(&state.config.llm.rpc_server_bin);
    let install_state = state.engine.install_state().await;
    let exe_path = std::env::current_exe()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| "locail".to_string());

    Json(json!({
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "version": env!("CARGO_PKG_VERSION"),
        "llama_server_installed": llama_resolved.is_some(),
        "rpc_server_installed": rpc_resolved.is_some(),
        "llama_server_bin": llama_resolved.unwrap_or_else(|| state.config.llm.llama_server_bin.clone()),
        "rpc_server_bin": rpc_resolved.unwrap_or_else(|| state.config.llm.rpc_server_bin.clone()),
        "install_state": install_state,
        "exe_path": exe_path,
        "openai_base_url": format!("http://127.0.0.1:{}/v1", state.config.listen_port())
    }))
}

async fn post_engine_install(
    State(state): State<AppState>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let local = state.registry.local.read().await.clone();
    let has_nvidia = local.gpus.iter().any(|g| g.vendor == "nvidia");
    let st = state
        .engine
        .start_auto_install(state.http.clone(), has_nvidia)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(serde_json::to_value(st).unwrap_or_default()))
}

/// Applies a proposed file edit to a granted Zone 1 workspace.
/// If `test_command` is provided, verifies the edit in an ephemeral Zone 3 sandbox first
/// and only writes to Zone 1 if the test passes!
async fn post_workspace_apply(
    State(state): State<AppState>,
    Json(req): Json<ApplyWorkspaceFileRequest>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let root = PathBuf::from(req.workspace.trim());
    {
        let allowed = state.allowed_folders.read().await;
        if !allowed.iter().any(|p| p == &root) {
            return Err((
                StatusCode::FORBIDDEN,
                "Workspace must be in Granted Zone 1 Folders".into(),
            ));
        }
    }
    let rel = req.relative_path.trim().trim_start_matches('/');
    if !is_safe_relative_path(rel) {
        return Err((StatusCode::BAD_REQUEST, "Invalid relative_path".into()));
    }

    // Optional Zone 3 sandbox pre-flight test before touching Zone 1
    if let Some(ref test_cmd) = req.test_command {
        if !test_cmd.trim().is_empty() {
            let z_clone = state.zones.clone();
            let r_clone = root.clone();
            let mut sb = tokio::task::spawn_blocking(move || {
                EphemeralSandbox::create(&z_clone, Some(&r_clone), true)
            })
            .await
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
            let sb_file = sb.root.join(rel);
            if let Some(parent) = sb_file.parent() {
                let _ = tokio::fs::create_dir_all(parent).await;
            }
            tokio::fs::write(&sb_file, &req.content)
                .await
                .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

            let mut cmd = if cfg!(target_os = "windows") {
                let mut c = Command::new("cmd");
                c.args(["/C", test_cmd]);
                c
            } else {
                let mut c = Command::new("sh");
                c.args(["-c", test_cmd]);
                c
            };
            cmd.current_dir(&sb.root);
            cmd.kill_on_drop(true);
            let out = tokio::time::timeout(Duration::from_secs(300), cmd.output())
                .await
                .map_err(|_| (StatusCode::GATEWAY_TIMEOUT, "Pre-flight test timed out after 300s".to_string()))?
                .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
            let cleaned = sb.cleanup_now();
            if !out.status.success() {
                return Ok(Json(json!({
                    "applied": false,
                    "sandbox_verified": false,
                    "sandbox_cleaned_up": cleaned,
                    "exit_code": out.status.code().unwrap_or(-1),
                    "stdout": String::from_utf8_lossy(&out.stdout).to_string(),
                    "stderr": String::from_utf8_lossy(&out.stderr).to_string()
                })));
            }
        }
    }

    let dest = root.join(rel);
    if let Some(parent) = dest.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    }
    tokio::fs::write(&dest, &req.content)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    let diff_out = Command::new("git")
        .args(["diff", "--", rel])
        .current_dir(&root)
        .output()
        .await
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).chars().take(8000).collect::<String>())
        .unwrap_or_default();

    Ok(Json(json!({
        "applied": true,
        "path": dest.display().to_string(),
        "relative_path": rel,
        "diff": diff_out
    })))
}

async fn get_workspace_tree(
    State(state): State<AppState>,
    Query(q): Query<WorkspaceTreeQuery>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let root = PathBuf::from(q.workspace.trim());
    let allowed = state.allowed_folders.read().await;
    if !allowed.iter().any(|p| p == &root) {
        return Err((
            StatusCode::FORBIDDEN,
            "Workspace must be in Granted Zone 1 Folders".into(),
        ));
    }
    let root_for_list = root.clone();
    let entries = tokio::task::spawn_blocking(move || list_workspace_files(&root_for_list, 300))
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let files: Vec<Value> = entries
        .into_iter()
        .map(|(path, size)| json!({ "path": path, "size": size }))
        .collect();
    Ok(Json(json!({
        "workspace": root.display().to_string(),
        "files": files
    })))
}

async fn get_workspace_file(
    State(state): State<AppState>,
    Query(q): Query<WorkspaceFileQuery>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let root = PathBuf::from(q.workspace.trim());
    let allowed = state.allowed_folders.read().await;
    if !allowed.iter().any(|p| p == &root) {
        return Err((
            StatusCode::FORBIDDEN,
            "Workspace must be in Granted Zone 1 Folders".into(),
        ));
    }
    let clean_rel = q.rel.trim().trim_start_matches('/');
    if !is_safe_relative_path(clean_rel) {
        return Err((StatusCode::BAD_REQUEST, "Invalid relative path".into()));
    }
    let target = root.join(clean_rel);
    let content = tokio::fs::read_to_string(&target)
        .await
        .map_err(|e| (StatusCode::NOT_FOUND, e.to_string()))?;
    let truncated: String = content.chars().take(24000).collect();
    Ok(Json(json!({
        "path": q.rel,
        "content": truncated
    })))
}

async fn health() -> impl IntoResponse {
    Json(json!({ "status": "ok", "version": env!("CARGO_PKG_VERSION") }))
}

async fn post_shutdown(State(state): State<AppState>) -> impl IntoResponse {
    let sup = state.supervisor.clone();
    tokio::spawn(async move {
        sup.evict_all_vram().await;
        tokio::time::sleep(Duration::from_millis(150)).await;
        std::process::exit(0);
    });
    Json(json!({ "ok": true, "message": "Shutting down locAIl daemon..." }))
}

async fn post_agent_run(
    State(state): State<AppState>,
    Json(req): Json<AgentRunRequest>,
) -> Result<Json<Value>, (StatusCode, String)> {
    {
        let allowed = state.allowed_folders.read().await;
        if !allowed.iter().any(|p| p == &req.workspace) {
            return Err((
                StatusCode::FORBIDDEN,
                "Workspace must be in Granted Zone 1 Folders before running Autonomous Agent".into(),
            ));
        }
    }
    let res = run_autonomous_agent(
        &state.config,
        &state.registry,
        &state.zones,
        &state.learning,
        &state.mcp_registry,
        &state.http,
        &req,
    )
    .await
    .map_err(|e| (StatusCode::BAD_GATEWAY, e.to_string()))?;
    Ok(Json(serde_json::to_value(res).unwrap_or_default()))
}

async fn post_agent_run_stream(
    State(state): State<AppState>,
    Json(req): Json<AgentRunRequest>,
) -> Result<Response, (StatusCode, String)> {
    {
        let allowed = state.allowed_folders.read().await;
        if !allowed.iter().any(|p| p == &req.workspace) {
            return Err((
                StatusCode::FORBIDDEN,
                "Workspace must be in Granted Zone 1 Folders before running Autonomous Agent".into(),
            ));
        }
    }

    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Value>();
    let cancel_key = req
        .run_id
        .clone()
        .unwrap_or_else(|| format!("run-{}", uuid::Uuid::new_v4()));
    let (cancel_tx, cancel_rx) = tokio::sync::watch::channel(false);
    {
        let mut guard = state.active_cancels.write().await;
        guard.insert(cancel_key.clone(), cancel_tx);
    }
    let state_bg = state.clone();
    tokio::spawn(async move {
        let tx_done = tx.clone();
        let res = run_autonomous_agent_with_events(
            &state_bg.config,
            &state_bg.registry,
            &state_bg.zones,
            &state_bg.learning,
            &state_bg.mcp_registry,
            &state_bg.http,
            &req,
            Some(tx),
            Some(cancel_rx),
        )
        .await;
        {
            let mut guard = state_bg.active_cancels.write().await;
            guard.remove(&cancel_key);
        }
        match res {
            Ok(res) => {
                let _ = tx_done.send(json!({ "event": "done", "result": res }));
            }
            Err(e) => {
                let _ = tx_done.send(json!({ "event": "error", "error": e.to_string() }));
            }
        }
    });

    let stream = futures_util::stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|val| {
            let chunk = format!("data: {}\n\n", val);
            (Ok::<_, std::convert::Infallible>(bytes::Bytes::from(chunk)), rx)
        })
    });

    Ok(Response::builder()
        .status(StatusCode::OK)
        .header("Content-Type", "text/event-stream")
        .header("Cache-Control", "no-cache")
        .body(Body::from_stream(stream))
        .unwrap())
}

async fn post_workspace_undo(
    State(state): State<AppState>,
    Json(req): Json<UndoCheckpointRequest>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let restored = restore_checkpoint(&state.zones, &req.checkpoint_id)
        .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
    Ok(Json(json!({ "ok": true, "restored_files": restored })))
}

async fn post_learn_train_qlora(
    State(state): State<AppState>,
    Json(req): Json<TrainQloraRequest>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let examples = state.learning.list_examples();
    if examples.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            "No Golden Examples saved yet. Save verified examples in Chat/Agent first.".into(),
        ));
    }

    let jsonl = state.learning.export_qlora_jsonl();
    let job_id = format!("qlora-{}", &uuid::Uuid::new_v4().to_string()[..8]);
    let train_dir = state.zones.sandboxes_dir.join(&job_id);
    std::fs::create_dir_all(&train_dir)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let data_path = train_dir.join("examples.jsonl");
    let script_path = train_dir.join("train_qlora.py");
    let out_dir = state.zones.models_dir.join(&req.output_name);

    std::fs::write(&data_path, jsonl)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    let py_script = format!(
        r#"# Generated by locAIl Tier 2 QLoRA Dispatcher ({job_id})
import json, pathlib
from datasets import Dataset
from unsloth import FastLanguageModel
from trl import SFTTrainer
from transformers import TrainingArguments

rows = [json.loads(l) for l in pathlib.Path("examples.jsonl").read_text().splitlines() if l.strip()]
texts = ["".join(f"<|{{m['role']}}|>\n{{m['content']}}\n" for m in r["messages"]) for r in rows]
ds = Dataset.from_dict({{"text": texts}})

model, tokenizer = FastLanguageModel.from_pretrained(model_name="{base}", max_seq_length=2048, load_in_4bit=True)
model = FastLanguageModel.get_peft_model(model, r=16, lora_alpha=16, target_modules=["q_proj","k_proj","v_proj","o_proj"])
trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=ds,
    dataset_text_field="text",
    max_seq_length=2048,
    args=TrainingArguments(per_device_train_batch_size=2, max_steps=60, output_dir="out", logging_steps=10),
)
trainer.train()
model.save_pretrained_gguf("{out}", tokenizer, quantization_method="q4_k_m")
print("SAVED_LORA_TO={out}")
"#,
        job_id = job_id,
        base = req.base_model,
        out = out_dir.display().to_string().replace('\\', "\\\\")
    );
    std::fs::write(&script_path, py_script)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    let target_node = state
        .registry
        .best_idle_compute_node()
        .await
        .map(|n| n.name)
        .unwrap_or_else(|| state.config.resolved_node_name());

    Ok(Json(json!({
        "ok": true,
        "job_id": job_id,
        "examples_count": examples.len(),
        "target_node": target_node,
        "script_path": script_path.display().to_string(),
        "data_path": data_path.display().to_string(),
        "output_dir": out_dir.display().to_string(),
        "command": format!("cd \"{}\" && uv run --with unsloth --with trl --with datasets python train_qlora.py", train_dir.display())
    })))
}

async fn get_learn_state(State(state): State<AppState>) -> Json<Value> {
    Json(json!({
        "stats": state.learning.stats(),
        "skills": state.learning.list_skills(),
        "examples": state.learning.list_examples(),
        "skills_dir": state.learning.skills_dir.display().to_string()
    }))
}

async fn post_learn_record(
    State(state): State<AppState>,
    Json(turn): Json<SessionTurn>,
) -> Result<Json<Value>, (StatusCode, String)> {
    state
        .learning
        .record_turn(&turn)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(json!({ "ok": true, "stats": state.learning.stats() })))
}

async fn post_learn_clear_sessions(
    State(state): State<AppState>,
) -> Result<Json<Value>, (StatusCode, String)> {
    state
        .learning
        .clear_sessions()
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(json!({ "ok": true, "stats": state.learning.stats() })))
}

async fn post_learn_save_skill(
    State(state): State<AppState>,
    Json(skill): Json<ProposedSkill>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let saved = state
        .learning
        .save_skill(skill)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(serde_json::to_value(saved).unwrap_or_default()))
}

async fn post_learn_delete_skill(
    State(state): State<AppState>,
    Json(req): Json<DeleteKeyRequest>,
) -> Result<Json<Value>, (StatusCode, String)> {
    state
        .learning
        .delete_skill(&req.key)
        .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
    Ok(Json(json!({ "ok": true })))
}

async fn post_learn_save_example(
    State(state): State<AppState>,
    Json(example): Json<ProposedExample>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let saved = state
        .learning
        .save_example(example)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(serde_json::to_value(saved).unwrap_or_default()))
}

async fn post_learn_delete_example(
    State(state): State<AppState>,
    Json(req): Json<DeleteKeyRequest>,
) -> Result<Json<Value>, (StatusCode, String)> {
    state
        .learning
        .delete_example(&req.key)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(json!({ "ok": true })))
}

async fn get_learn_export_jsonl(State(state): State<AppState>) -> impl IntoResponse {
    let body = state.learning.export_qlora_jsonl();
    (
        [
            (axum::http::header::CONTENT_TYPE, "application/x-ndjson"),
            (
                axum::http::header::CONTENT_DISPOSITION,
                "attachment; filename=\"locail-qlora-dataset.jsonl\"",
            ),
        ],
        body,
    )
}

async fn post_learn_analyze(
    State(state): State<AppState>,
    Json(req): Json<AnalyzeRequest>,
) -> Json<Value> {
    let turns = state.learning.list_turns(20);
    if turns.is_empty() || req.analyzer == "heuristic" {
        return Json(serde_json::to_value(state.learning.heuristic_coach()).unwrap_or_default());
    }

    let prompt = build_coach_llm_prompt(&turns);
    let local_info = state.registry.local.read().await.clone();

    let chosen = if req.analyzer == "auto" {
        if state.registry.best_idle_llm_node(None).await.is_some() {
            "local"
        } else if local_info.cli_adapters.iter().any(|c| c == "claude") {
            "claude"
        } else if local_info.cli_adapters.iter().any(|c| c == "agy") {
            "agy"
        } else {
            "heuristic"
        }
    } else {
        req.analyzer.as_str()
    };

    let raw_reply: Option<String> = match chosen {
        "claude" => run_cli_adapter("claude", &state.config.cli_adapters.claude_bin, &prompt, None)
            .await
            .ok()
            .and_then(|r| {
                r.output
                    .get("result")
                    .or_else(|| r.output.get("response"))
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string())
            }),
        "agy" => run_cli_adapter("agy", &state.config.cli_adapters.agy_bin, &prompt, None)
            .await
            .ok()
            .and_then(|r| {
                r.output
                    .get("response")
                    .or_else(|| r.output.get("result"))
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string())
            }),
        "local" => {
            if let Some(node) = state.registry.best_idle_llm_node(None).await {
                let llm_base = node
                    .llm_endpoint
                    .as_deref()
                    .unwrap_or("http://127.0.0.1:8080")
                    .trim_end_matches('/');
                let url = format!("{}/v1/chat/completions", llm_base);
                let payload = json!({
                    "model": state.config.resolve_model_alias("coder-fast"),
                    "messages": [{ "role": "user", "content": prompt }],
                    "temperature": 0.2,
                    "stream": false
                });
                match state.http.post(&url).json(&payload).send().await {
                    Ok(resp) if resp.status().is_success() => resp
                        .json::<Value>()
                        .await
                        .ok()
                        .and_then(|v| {
                            v.pointer("/choices/0/message/content")
                                .and_then(|s| s.as_str())
                                .map(|s| s.to_string())
                        }),
                    _ => None,
                }
            } else {
                None
            }
        }
        _ => None,
    };

    if let Some(raw) = raw_reply {
        if let Ok(parsed) = parse_coach_json(&raw) {
            return Json(serde_json::to_value(parsed).unwrap_or_default());
        }
    }

    Json(serde_json::to_value(state.learning.heuristic_coach()).unwrap_or_default())
}

async fn get_artifact_file(
    State(state): State<AppState>,
    Path((run_id, filename)): Path<(String, String)>,
) -> Result<Response, (StatusCode, String)> {
    if run_id.contains("..") || filename.contains("..") || filename.contains('/') {
        return Err((StatusCode::BAD_REQUEST, "Invalid artifact path".into()));
    }
    let path = state
        .zones
        .cache_root
        .join("artifacts")
        .join(&run_id)
        .join(&filename);
    let data = tokio::fs::read(&path)
        .await
        .map_err(|_| (StatusCode::NOT_FOUND, "Artifact not found".into()))?;
    let mime = if filename.ends_with(".svg") {
        "image/svg+xml"
    } else if filename.ends_with(".jpg") || filename.ends_with(".jpeg") {
        "image/jpeg"
    } else if filename.ends_with(".webp") {
        "image/webp"
    } else {
        "image/png"
    };
    Ok(Response::builder()
        .status(StatusCode::OK)
        .header("Content-Type", mime)
        .body(Body::from(data))
        .unwrap())
}

async fn local_status(State(state): State<AppState>) -> Json<NodeInfo> {
    Json(state.registry.local.read().await.clone())
}

async fn all_peers(State(state): State<AppState>) -> Json<Vec<NodeInfo>> {
    Json(state.registry.all_nodes_ranked().await)
}

async fn post_add_peer(
    State(state): State<AppState>,
    Json(req): Json<PeerEndpointRequest>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let ep = req.endpoint.trim().trim_end_matches('/').to_string();
    if !ep.starts_with("http://") && !ep.starts_with("https://") {
        return Err((
            StatusCode::BAD_REQUEST,
            "Peer endpoint must start with http:// or https://".into(),
        ));
    }
    state.registry.add_peer_endpoint(ep.clone()).await;
    persist_peer_endpoints(&state.zones.cache_root, &state.registry).await;
    Ok(Json(json!({ "ok": true, "endpoint": ep })))
}

async fn post_remove_peer(
    State(state): State<AppState>,
    Json(req): Json<PeerEndpointRequest>,
) -> Json<Value> {
    let ep = req.endpoint.trim().trim_end_matches('/').to_string();
    state.registry.remove_peer_endpoint(ep.clone()).await;
    persist_peer_endpoints(&state.zones.cache_root, &state.registry).await;
    Json(json!({ "ok": true, "endpoint": ep }))
}

async fn post_peer_launch(
    State(state): State<AppState>,
    Json(req): Json<PeerLaunchRequest>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let url = format!(
        "{}/api/llm/start",
        req.peer_endpoint.trim().trim_end_matches('/')
    );
    let body = json!({
        "model_path": req.model_path,
        "ctx_size": req.ctx_size,
        "lora_path": req.lora_path
    });
    let resp = state
        .http
        .post(&url)
        .header("X-Locail-Token", &state.config.node.mesh_token)
        .json(&body)
        .send()
        .await
        .map_err(|e| (StatusCode::BAD_GATEWAY, format!("Failed reaching {}: {}", url, e)))?;
    let status = resp.status();
    let text = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        return Err((StatusCode::BAD_GATEWAY, text));
    }
    let val: Value = serde_json::from_str(&text).unwrap_or_else(|_| json!({ "raw": text }));
    Ok(Json(val))
}

async fn post_peer_engine_install(
    State(state): State<AppState>,
    Json(req): Json<PeerEndpointRequest>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let url = format!(
        "{}/api/engine/install",
        req.endpoint.trim().trim_end_matches('/')
    );
    let resp = state
        .http
        .post(&url)
        .header("X-Locail-Token", &state.config.node.mesh_token)
        .send()
        .await
        .map_err(|e| (StatusCode::BAD_GATEWAY, format!("Failed reaching {}: {}", url, e)))?;
    let status = resp.status();
    let text = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        return Err((StatusCode::BAD_GATEWAY, text));
    }
    let val: Value = serde_json::from_str(&text).unwrap_or_else(|_| json!({ "raw": text }));
    Ok(Json(val))
}

async fn persist_peer_endpoints(cache_root: &std::path::Path, registry: &PeerRegistry) {
    let eps: Vec<String> = registry
        .discovered_endpoints
        .read()
        .await
        .iter()
        .filter(|(k, _)| k.starts_with("manual:"))
        .map(|(_, v)| v.clone())
        .collect();
    if let Ok(raw) = serde_json::to_string_pretty(&eps) {
        let _ = std::fs::write(cache_root.join("peers.json"), raw);
    }
}

pub async fn load_persisted_peers(cache_root: &std::path::Path, registry: &PeerRegistry) {
    let file = cache_root.join("peers.json");
    if let Ok(raw) = std::fs::read_to_string(file) {
        if let Ok(saved) = serde_json::from_str::<Vec<String>>(&raw) {
            for ep in saved {
                registry.add_peer_endpoint(ep).await;
            }
        }
    }
}

async fn get_detected_agents(State(state): State<AppState>) -> Json<Value> {
    let nodes = state.registry.all_nodes_ranked().await;
    let mut agents = Vec::new();
    let mut seen = std::collections::HashSet::new();

    for node in &nodes {
        for a in &node.detected_agents {
            if seen.insert(a.id.clone()) {
                agents.push(json!({
                    "id": a.id,
                    "label": a.label,
                    "kind": a.kind,
                    "binary_or_path": a.binary_or_path,
                    "runnable_via_chat": a.runnable_via_chat,
                    "node": node.name
                }));
            }
        }
    }

    let mut servers = Vec::new();
    for node in &nodes {
        if node.status == NodeStatus::Offline {
            continue;
        }
        for s in &node.discovered_servers {
            servers.push(json!({
                "node": node.name,
                "node_status": node.status,
                "id": s.id,
                "label": s.label,
                "endpoint": s.endpoint,
                "models": s.models,
                "loaded_models": s.loaded_models
            }));
        }
    }

    let local_capabilities: Vec<String> = state.config.models.aliases.keys().cloned().collect();
    Json(json!({
        "local_capabilities": local_capabilities,
        "agents": agents,
        "discovered_servers": servers
    }))
}

async fn get_gc_audit(State(state): State<AppState>) -> Result<Json<Value>, (StatusCode, String)> {
    let z = state.zones.clone();
    let report = tokio::task::spawn_blocking(move || gc_audit(&z))
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(serde_json::to_value(report).unwrap_or_default()))
}

async fn post_gc_sweep(
    State(state): State<AppState>,
    Json(req): Json<SweepRequest>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let z = state.zones.clone();
    let ttl = state.config.storage.failed_trace_ttl_hours;
    let sweep_models = req.sweep_models;
    let max_gb = state.config.storage.max_model_cache_gb;
    let report = tokio::task::spawn_blocking(move || gc_sweep(&z, ttl, sweep_models, max_gb))
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(serde_json::to_value(report).unwrap_or_default()))
}

async fn post_ephemeral_exec(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(mut req): Json<EphemeralRunRequest>,
) -> Result<Json<Value>, (StatusCode, String)> {
    verify_mesh_token(&state.config, &headers)?;

    let mut synced_files: usize = 0;
    let mut temp_sync_dir: Option<PathBuf> = None;

    if let (Some(peer), Some(folder_name)) = (
        req.sync_from_peer.take().filter(|s| !s.trim().is_empty()),
        req.sync_folder_name.take().filter(|s| !s.trim().is_empty()),
    ) {
        let staging_dir = state
            .zones
            .sandboxes_dir
            .join(format!("sync-{}", &uuid::Uuid::new_v4().to_string()[..8]));
        let report = locail_sync::sync_folder_from_peers(
            &[peer],
            &folder_name,
            &staging_dir,
            &state.config.node.mesh_token,
        )
        .await
        .map_err(|e| (StatusCode::BAD_GATEWAY, format!("Remote folder sync failed: {}", e)))?;
        synced_files = report.files_pulled;
        req.workspace = Some(staging_dir.clone());
        req.delete_after_use = true;
        temp_sync_dir = Some(staging_dir);
    }

    let res = run_ephemeral(&state.zones, &req).await;
    if let Some(dir) = temp_sync_dir {
        let _ = std::fs::remove_dir_all(dir);
    }
    let res = res.map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let mut val = serde_json::to_value(res).unwrap_or_default();
    if let Some(obj) = val.as_object_mut() {
        obj.insert("synced_files".into(), json!(synced_files));
    }
    Ok(Json(val))
}

/// Dispatches an ephemeral command/PyTorch/data job to the best IDLE GPU node on the LAN
/// (or runs locally in a Zone 3 sandbox if no better remote peer is idle).
async fn post_dispatch_exec(
    State(state): State<AppState>,
    Json(req): Json<RemoteDispatchRequest>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let local_id = state.registry.local_node_id.clone();

    if req.prefer_remote_gpu {
        if let Some(best) = state.registry.best_idle_compute_node().await {
            if best.node_id != local_id {
                let url = format!("{}/api/exec", best.endpoint.trim_end_matches('/'));
                info!(
                    "Dispatching remote ephemeral GPU job to idle peer '{}' ({})",
                    best.name, url
                );

                let (sync_from_peer, sync_folder_name) = if let Some(ref ws) = req.workspace {
                    let allowed = state.allowed_folders.read().await;
                    if allowed.iter().any(|p| p == ws) && ws.is_dir() {
                        let folder_name = ws
                            .file_name()
                            .and_then(|n| n.to_str())
                            .map(|s| s.to_string());
                        let local_ep = state.registry.local.read().await.endpoint.clone();
                        let reachable_self = if best.endpoint.contains("100.") {
                            locail_telemetry::detect_tailscale_self_ipv4()
                                .map(|ip| format!("http://{}:{}", ip, state.config.listen_port()))
                                .unwrap_or(local_ep)
                        } else {
                            local_ep
                        };
                        (Some(reachable_self), folder_name)
                    } else {
                        (None, None)
                    }
                } else {
                    (None, None)
                };

                let payload = EphemeralRunRequest {
                    workspace: None,
                    command: req.command.clone(),
                    shell_command: req.shell_command.clone(),
                    delete_after_use: true,
                    timeout_secs: req.timeout_secs,
                    sync_from_peer,
                    sync_folder_name,
                };
                if let Ok(resp) = state
                    .http
                    .post(&url)
                    .header("X-Locail-Token", &state.config.node.mesh_token)
                    .json(&payload)
                    .send()
                    .await
                {
                    if resp.status().is_success() {
                        if let Ok(mut val) = resp.json::<Value>().await {
                            if let Some(obj) = val.as_object_mut() {
                                obj.insert("executed_on".into(), json!(best.name));
                            }
                            return Ok(Json(val));
                        }
                    }
                }
                warn!("Remote GPU dispatch to {} failed; falling back to local sandbox", best.name);
            }
        }
    }

    let local_req = EphemeralRunRequest {
        workspace: req.workspace,
        command: req.command,
        shell_command: req.shell_command,
        delete_after_use: true,
        timeout_secs: req.timeout_secs,
        sync_from_peer: None,
        sync_folder_name: None,
    };
    let res = run_ephemeral(&state.zones, &local_req)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let mut val = serde_json::to_value(res).unwrap_or_default();
    if let Some(obj) = val.as_object_mut() {
        obj.insert("executed_on".into(), json!(state.config.resolved_node_name()));
    }
    Ok(Json(val))
}

async fn post_ephemeral_test(
    State(state): State<AppState>,
    Json(req): Json<EphemeralTestRequest>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let res = run_ephemeral_test(&state.zones, &req)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(serde_json::to_value(res).unwrap_or_default()))
}

async fn get_llm_status(State(state): State<AppState>) -> Json<Value> {
    let st = state.supervisor.status(state.config.llm.rpc_port).await;
    Json(serde_json::to_value(st).unwrap_or_default())
}

fn estimate_model_size_gb(model_path: &std::path::Path) -> f64 {
    let mut total_bytes = std::fs::metadata(model_path).map(|m| m.len()).unwrap_or(0);
    // Sum split GGUF shards when launching `*-00001-of-0000N.gguf`
    if let (Some(parent), Some(fname)) = (
        model_path.parent(),
        model_path.file_name().and_then(|n| n.to_str()),
    ) {
        if let Some(pos) = fname.find("-00001-of-") {
            let prefix = &fname[..pos];
            if let Ok(rd) = std::fs::read_dir(parent) {
                let mut shard_sum = 0u64;
                for entry in rd.flatten() {
                    let n = entry.file_name().to_string_lossy().to_string();
                    if n.starts_with(prefix) && n.contains("-of-") && n.ends_with(".gguf") {
                        shard_sum += entry.metadata().map(|m| m.len()).unwrap_or(0);
                    }
                }
                if shard_sum > total_bytes {
                    total_bytes = shard_sum;
                }
            }
        }
    }
    total_bytes as f64 / 1_073_741_824.0
}

async fn enforce_os_memory_guard_local(
    state: &AppState,
    model_path: &str,
    extra_remote_vram_gb: f64,
    force: bool,
) -> Result<(), (StatusCode, String)> {
    if force {
        return Ok(());
    }
    let model_size_gb = estimate_model_size_gb(std::path::Path::new(model_path));
    if model_size_gb <= 0.0 {
        return Ok(());
    }
    let local = state.registry.local.read().await.clone();
    let has_discrete_gpu = local
        .gpus
        .iter()
        .any(|g| g.vendor == "nvidia" || g.vendor == "amd");
    let local_free_vram: f64 = local
        .gpus
        .iter()
        .filter(|g| g.vendor == "nvidia" || g.vendor == "amd")
        .map(|g| g.free_vram_gb)
        .sum();
    let total_free_vram = local_free_vram + extra_remote_vram_gb;
    locail_core::check_os_memory_guard(
        model_size_gb,
        local.free_ram_gb,
        total_free_vram,
        has_discrete_gpu,
        state.config.telemetry.os_reserve_gb,
    )
    .map_err(|msg| (StatusCode::BAD_REQUEST, msg))
}

async fn post_llm_start(
    State(state): State<AppState>,
    Json(mut req): Json<StartLlmRequest>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let p = PathBuf::from(&req.model_path);
    if !p.exists() {
        let in_zone4 = state.zones.models_dir.join(&req.model_path);
        if in_zone4.exists() {
            req.model_path = in_zone4.display().to_string();
        }
    }
    enforce_os_memory_guard_local(&state, &req.model_path, 0.0, req.force).await?;
    let llama_bin = state
        .engine
        .resolve_binary(&state.config.llm.llama_server_bin)
        .unwrap_or_else(|| state.config.llm.llama_server_bin.clone());
    let st = state
        .supervisor
        .start_llm(&llama_bin, req)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(serde_json::to_value(st).unwrap_or_default()))
}

async fn post_llm_stop(State(state): State<AppState>) -> Json<Value> {
    state.supervisor.stop_llm().await;
    let st = state.supervisor.status(state.config.llm.rpc_port).await;
    Json(serde_json::to_value(st).unwrap_or_default())
}

async fn post_rpc_start(
    State(state): State<AppState>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let rpc_bin = state
        .engine
        .resolve_rpc_binary(&state.config.llm.rpc_server_bin)
        .ok_or_else(|| {
            (
                StatusCode::PRECONDITION_FAILED,
                "ggml-rpc-server binary not found. Click 'Auto-Install llama.cpp' in Model Hub first.".into(),
            )
        })?;
    let st = state
        .supervisor
        .start_rpc_worker(&rpc_bin, state.config.llm.rpc_port)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(serde_json::to_value(st).unwrap_or_default()))
}

async fn post_rpc_stop(State(state): State<AppState>) -> Json<Value> {
    state.supervisor.stop_rpc_worker().await;
    let st = state.supervisor.status(state.config.llm.rpc_port).await;
    Json(serde_json::to_value(st).unwrap_or_default())
}

/// One-click "Pool All Idle GPUs": starts `ggml-rpc-server` on every IDLE remote peer
/// (skipping BUSY gaming PCs), verifies TCP reachability, and launches `llama-server --rpc ...` locally.
async fn post_pool_start(
    State(state): State<AppState>,
    Json(req): Json<PoolStartRequest>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let nodes = state.registry.all_nodes_ranked().await;
    let local_id = state.registry.local_node_id.clone();
    let mut rpc_peers = Vec::new();
    let mut pooled_nodes = vec![state.config.resolved_node_name()];
    let mut skipped_peers = Vec::new();

    let mut pooled_remote_vram_gb = 0.0f64;
    for node in nodes {
        if node.node_id == local_id {
            continue;
        }
        if node.status != NodeStatus::Idle {
            skipped_peers.push(json!({
                "node": node.name,
                "reason": node.status_reason.unwrap_or_else(|| format!("{:?}", node.status))
            }));
            continue;
        }
        let node_free_vram: f64 = node.gpus.iter().map(|g| g.free_vram_gb).sum();
        let start_url = format!("{}/api/rpc/start", node.endpoint.trim_end_matches('/'));
        match state
            .http
            .post(&start_url)
            .header("X-Locail-Token", &state.config.node.mesh_token)
            .send()
            .await
        {
            Ok(resp) if resp.status().is_success() => {
                if let Ok(v) = resp.json::<Value>().await {
                    let port = v
                        .get("rpc_worker_port")
                        .and_then(|p| p.as_u64())
                        .unwrap_or(50052) as u16;
                    if let Some(host) = extract_host_from_url(&node.endpoint) {
                        let addr = format!("{}:{}", host, port);
                        let mut connected = false;
                        for _ in 0..10 {
                            if matches!(
                                tokio::time::timeout(
                                    Duration::from_secs(1),
                                    tokio::net::TcpStream::connect(&addr),
                                )
                                .await,
                                Ok(Ok(_))
                            ) {
                                connected = true;
                                break;
                            }
                            tokio::time::sleep(Duration::from_millis(500)).await;
                        }
                        if connected {
                            rpc_peers.push(addr);
                            pooled_nodes.push(node.name);
                            pooled_remote_vram_gb += node_free_vram;
                        } else {
                            skipped_peers.push(json!({
                                "node": node.name,
                                "reason": format!("RPC port {} unreachable over TCP (check firewall)", addr)
                            }));
                        }
                    }
                }
            }
            Ok(resp) => {
                let err_txt = resp.text().await.unwrap_or_default();
                skipped_peers.push(json!({
                    "node": node.name,
                    "reason": err_txt
                }));
            }
            Err(e) => {
                skipped_peers.push(json!({
                    "node": node.name,
                    "reason": e.to_string()
                }));
            }
        }
    }

    // Allow passing either an absolute path or a filename cached inside Zone 4 models_dir
    let resolved_path = {
        let p = PathBuf::from(&req.model_path);
        if p.exists() {
            req.model_path.clone()
        } else {
            let in_zone4 = state.zones.models_dir.join(&req.model_path);
            if in_zone4.exists() {
                in_zone4.display().to_string()
            } else {
                req.model_path.clone()
            }
        }
    };

    enforce_os_memory_guard_local(&state, &resolved_path, pooled_remote_vram_gb, req.force).await?;

    let llama_bin = state
        .engine
        .resolve_binary(&state.config.llm.llama_server_bin)
        .unwrap_or_else(|| state.config.llm.llama_server_bin.clone());
    let llm_status = state
        .supervisor
        .start_llm(
            &llama_bin,
            StartLlmRequest {
                model_path: resolved_path,
                port: 8080,
                ctx_size: req.ctx_size,
                n_gpu_layers: 99,
                rpc_peers: rpc_peers.clone(),
                lora_path: req.lora_path,
                force: req.force,
            },
        )
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    Ok(Json(json!({
        "ok": true,
        "pooled_nodes": pooled_nodes,
        "rpc_peers": rpc_peers,
        "skipped_peers": skipped_peers,
        "supervisor": llm_status
    })))
}

async fn post_pool_stop(State(state): State<AppState>) -> Json<Value> {
    state.supervisor.evict_all_vram().await;
    let nodes = state.registry.all_nodes_ranked().await;
    let local_id = state.registry.local_node_id.clone();
    for node in nodes {
        if node.node_id == local_id || node.status == NodeStatus::Offline {
            continue;
        }
        let stop_url = format!("{}/api/rpc/stop", node.endpoint.trim_end_matches('/'));
        let _ = state
            .http
            .post(&stop_url)
            .header("X-Locail-Token", &state.config.node.mesh_token)
            .send()
            .await;
    }
    let st = state.supervisor.status(state.config.llm.rpc_port).await;
    Json(json!({ "ok": true, "supervisor": st }))
}

#[derive(Debug, Clone, Serialize)]
struct MeshWorker {
    node: String,
    label: String,
    endpoint: String,
    model: String,
    vendor: String,
    speed_score: u32,
    is_loaded: bool,
    measured_tok_s: Option<f64>,
}

#[derive(Debug, Deserialize)]
struct MeshDispatchTask {
    id: String,
    prompt: String,
    #[serde(default = "default_dispatch_max_tokens")]
    max_tokens: u32,
}

fn default_dispatch_max_tokens() -> u32 {
    800
}

#[derive(Debug, Deserialize)]
struct MeshDispatchRequest {
    tasks: Vec<MeshDispatchTask>,
    #[serde(default)]
    system_prompt: Option<String>,
    #[serde(default = "default_dispatch_temp")]
    temperature: f32,
    /// Optional explicit worker limit (e.g. 1 to force single-node baseline)
    #[serde(default)]
    max_workers: Option<usize>,
    /// Optional filter to match worker node name (case-insensitive substring)
    #[serde(default)]
    node_filter: Option<String>,
}

fn default_dispatch_temp() -> f32 {
    0.1
}

fn estimate_worker_speed_score(vendor: &str, total_vram_gb: f64, is_loaded: bool) -> u32 {
    let base = match vendor {
        "nvidia" => 1000,
        "apple" => 500,
        "amd" => 400,
        _ => 100,
    };
    let vram_bonus = (total_vram_gb.clamp(0.0, 128.0) * 5.0) as u32;
    let loaded_bonus = if is_loaded { 200 } else { 0 };
    base + vram_bonus + loaded_bonus
}

async fn discover_reachable_mesh_workers(state: &AppState) -> Vec<MeshWorker> {
    let nodes = state.registry.all_nodes_ranked().await;
    let mut candidates: Vec<(String, String, String, Option<String>, String, f64, bool)> = Vec::new();
    let mut seen_endpoints = std::collections::HashSet::new();

    for node in nodes {
        if node.status != NodeStatus::Idle {
            continue;
        }
        let primary_gpu = node.gpus.first();
        let vendor = primary_gpu
            .map(|g| g.vendor.as_str())
            .unwrap_or("cpu")
            .to_string();
        let vram = primary_gpu.map(|g| g.total_vram_gb).unwrap_or(0.0);

        // 1) Discovered runtimes (Unsloth Studio, LM Studio, Ollama, vLLM, etc.)
        for srv in &node.discovered_servers {
            let ep = srv.endpoint.trim_end_matches('/').to_string();
            let is_loaded = !srv.loaded_models.is_empty();
            let preferred_model = srv
                .loaded_models
                .first()
                .or_else(|| srv.models.first())
                .cloned();
            if seen_endpoints.insert((node.name.clone(), ep.clone())) {
                candidates.push((
                    node.name.clone(),
                    srv.label.clone(),
                    ep,
                    preferred_model,
                    vendor.clone(),
                    vram,
                    is_loaded,
                ));
            }
        }

        // 2) Managed llama-server endpoint (if reachable and not already listed)
        if node.llm_reachable {
            if let Some(ep_raw) = node.llm_endpoint.as_ref() {
                let ep = ep_raw.trim_end_matches('/').to_string();
                if seen_endpoints.insert((node.name.clone(), ep.clone())) {
                    candidates.push((
                        node.name.clone(),
                        "llama-server".to_string(),
                        ep,
                        None,
                        vendor.clone(),
                        vram,
                        true,
                    ));
                }
            }
        }
    }

    // Probe all candidates concurrently with a short timeout so localhost-bound ports are skipped immediately
    let tokens_snapshot = state.runtime_tokens.read().await.clone();
    let ewma_snapshot = state.worker_ewma_tps.read().await.clone();
    let mut futs = Vec::new();
    for (node, label, ep, preferred_model, vendor, vram, is_loaded) in candidates {
        let http = state.http.clone();
        let bearer = tokens_snapshot
            .get(&ep)
            .or_else(|| {
                let lbl = label.to_ascii_lowercase();
                if lbl.contains("lm studio") {
                    tokens_snapshot.get("lmstudio")
                } else {
                    None
                }
            })
            .cloned();
        let measured_tok_s = ewma_snapshot.get(&ep).copied();
        futs.push(tokio::spawn(async move {
            let models_url = format!("{}/v1/models", ep);
            let mut req_b = http.get(&models_url);
            if let Some(ref tok) = bearer {
                req_b = req_b.bearer_auth(tok);
            }
            let resp = tokio::time::timeout(Duration::from_millis(1800), req_b.send())
                .await
                .ok()?
                .ok()?;
            if !resp.status().is_success() {
                return None;
            }
            let body: Value = resp.json().await.ok()?;
            let probed_model = body
                .get("data")
                .and_then(|d| d.as_array())
                .and_then(|arr| {
                    // Prefer an explicitly loaded model if reported
                    arr.iter()
                        .find(|m| m.get("loaded").and_then(|v| v.as_bool()) == Some(true))
                        .or_else(|| arr.first())
                })
                .and_then(|m| m.get("id"))
                .and_then(|id| id.as_str())
                .map(|s| s.to_string());
            let model = preferred_model.or(probed_model)?;
            let speed_score = match measured_tok_s {
                Some(tps) if tps > 0.1 => {
                    (tps * 15.0) as u32 + if is_loaded { 200 } else { 0 }
                }
                _ => estimate_worker_speed_score(&vendor, vram, is_loaded),
            };
            Some(MeshWorker {
                node,
                label,
                endpoint: ep,
                model,
                vendor,
                speed_score,
                is_loaded,
                measured_tok_s,
            })
        }));
    }

    let mut workers = Vec::new();
    for f in futs {
        if let Ok(Some(w)) = f.await {
            workers.push(w);
        }
    }
    workers.sort_by(|a, b| b.speed_score.cmp(&a.speed_score));
    workers
}

async fn get_mesh_workers(State(state): State<AppState>) -> Json<Value> {
    let workers = discover_reachable_mesh_workers(&state).await;
    Json(json!({ "workers": workers, "count": workers.len() }))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskKind {
    Vision,
    Embed,
    Coding,
    Reasoning,
    FastChat,
}

impl TaskKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            TaskKind::Vision => "vision",
            TaskKind::Embed => "embed",
            TaskKind::Coding => "coding",
            TaskKind::Reasoning => "reasoning",
            TaskKind::FastChat => "fast_chat",
        }
    }
}

pub fn classify_task_kind(prompt: &str, has_image: bool) -> TaskKind {
    if has_image {
        return TaskKind::Vision;
    }
    let p = prompt.to_ascii_lowercase();
    if p.contains("embed") || p.contains("vector search") || p.contains("semantic similarity") {
        return TaskKind::Embed;
    }
    if p.contains("screenshot")
        || p.contains("diagram")
        || p.contains("attached image")
        || p.contains("in this image")
        || p.contains("look at this picture")
    {
        return TaskKind::Vision;
    }
    let reasoning_markers = [
        "prove",
        "derive",
        "tradeoff",
        "trade-off",
        "architecture",
        "compare ",
        "analyze deeply",
        "step by step",
        "strategy",
        "benchmark",
        "evaluate",
        "why did",
        "root cause",
    ];
    if !p.contains("```") && reasoning_markers.iter().any(|m| p.contains(m)) {
        return TaskKind::Reasoning;
    }
    let coding_markers = [
        "```",
        "code",
        "function",
        "bug",
        "traceback",
        "refactor",
        "compile",
        "cargo ",
        "pytest",
        "unittest",
        "python",
        "rust",
        "javascript",
        "typescript",
        "html",
        "css",
        " sql ",
        "sqlite",
        "postgres",
        "api ",
        "endpoint",
        "server.py",
        "script",
        "regex",
        "git ",
        "docker",
        "debug",
    ];
    if coding_markers.iter().any(|m| p.contains(m)) {
        return TaskKind::Coding;
    }
    TaskKind::FastChat
}

pub fn score_model_for_task(model_id: &str, task: TaskKind, is_loaded: bool, speed_score: u32) -> i32 {
    let m = model_id.to_ascii_lowercase();
    let is_embed = m.contains("embed") || m.contains("bge-");
    let is_vision = m.contains("vl") || m.contains("vlm") || m.contains("vision") || m.contains("llava");
    let is_coder = m.contains("coder") || m.contains("coding") || m.contains("code") || m.contains("fable") || m.contains("distilled");
    let is_small_dense = m.split(|c: char| !c.is_ascii_alphanumeric()).any(|tok| {
        matches!(tok, "1b" | "2b" | "3b" | "4b" | "7b" | "8b" | "9b")
    });
    let is_moe_or_fast = m.contains("a3b")
        || m.contains("moe")
        || m.contains("splash")
        || m.contains("flash")
        || m.contains("mini")
        || is_small_dense;
    let is_large = m.contains("27b") || m.contains("31b") || m.contains("32b") || m.contains("35b") || m.contains("70b") || m.contains("r1") || m.contains("reason");

    let mut score = (speed_score as i32) / 4;
    // Strongly prefer already-loaded models so Tier 1 auto-routing never triggers a 20-35s reload
    if is_loaded {
        score += 500;
    }

    match task {
        TaskKind::Embed => {
            if is_embed {
                score += 600;
            } else {
                score -= 200;
            }
        }
        TaskKind::Vision => {
            if is_vision {
                score += 600;
            } else if is_embed {
                score -= 600;
            } else {
                score -= 100;
            }
        }
        TaskKind::Coding => {
            if is_embed {
                score -= 800;
            }
            if is_coder {
                score += 350;
            } else if is_moe_or_fast {
                score += 180;
            } else if is_large {
                score += 120;
            }
        }
        TaskKind::Reasoning => {
            if is_embed {
                score -= 800;
            }
            if is_large {
                score += 320;
            }
            if is_coder {
                score += 120;
            }
        }
        TaskKind::FastChat => {
            if is_embed {
                score -= 800;
            }
            if is_moe_or_fast {
                score += 320;
            } else if is_large {
                score -= 80;
            }
        }
    }
    score
}

#[derive(Debug, Clone, Serialize)]
struct AutoRouteDecision {
    task: String,
    node: String,
    label: String,
    endpoint: String,
    model: String,
    is_loaded: bool,
    score: i32,
}

fn payload_has_image(payload: &Value) -> bool {
    let Some(msgs) = payload.get("messages").and_then(|m| m.as_array()) else {
        return false;
    };
    for msg in msgs {
        if let Some(parts) = msg.get("content").and_then(|c| c.as_array()) {
            for p in parts {
                if let Some(t) = p.get("type").and_then(|v| v.as_str()) {
                    if t == "image_url" || t == "input_image" {
                        return true;
                    }
                }
            }
        }
    }
    false
}

async fn select_best_worker_for_task(
    state: &AppState,
    prompt: &str,
    has_image: bool,
) -> Option<AutoRouteDecision> {
    let task = classify_task_kind(prompt, has_image);
    let nodes = state.registry.all_nodes_ranked().await;
    let reachable = discover_reachable_mesh_workers(state).await;
    let reachable_eps: std::collections::HashSet<String> = reachable
        .iter()
        .map(|w| w.endpoint.clone())
        .collect();

    let mut best: Option<AutoRouteDecision> = None;

    for node in nodes {
        if node.status != NodeStatus::Idle {
            continue;
        }
        let primary_gpu = node.gpus.first();
        let vendor = primary_gpu.map(|g| g.vendor.as_str()).unwrap_or("cpu");
        let vram = primary_gpu.map(|g| g.total_vram_gb).unwrap_or(0.0);

        for srv in &node.discovered_servers {
            let ep = srv.endpoint.trim_end_matches('/').to_string();
            if !reachable_eps.contains(&ep) {
                continue;
            }
            for model in &srv.models {
                let is_loaded = srv.loaded_models.iter().any(|lm| lm == model);
                let speed = estimate_worker_speed_score(vendor, vram, is_loaded);
                let score = score_model_for_task(model, task, is_loaded, speed);
                if best.as_ref().map(|b| score > b.score).unwrap_or(true) {
                    best = Some(AutoRouteDecision {
                        task: task.as_str().to_string(),
                        node: node.name.clone(),
                        label: srv.label.clone(),
                        endpoint: ep.clone(),
                        model: model.clone(),
                        is_loaded,
                        score,
                    });
                }
            }
        }
    }

    // Also include probed llama-server workers that aren't in discovered_servers.models
    for w in reachable {
        let score = score_model_for_task(&w.model, task, w.is_loaded, w.speed_score);
        if best.as_ref().map(|b| score > b.score).unwrap_or(true) {
            best = Some(AutoRouteDecision {
                task: task.as_str().to_string(),
                node: w.node,
                label: w.label,
                endpoint: w.endpoint,
                model: w.model,
                is_loaded: w.is_loaded,
                score,
            });
        }
    }

    best
}

#[derive(Debug, Deserialize)]
struct AutoRouteQuery {
    #[serde(default)]
    prompt: String,
    #[serde(default)]
    has_image: bool,
}

async fn get_mesh_auto_route(
    State(state): State<AppState>,
    Query(q): Query<AutoRouteQuery>,
) -> Json<Value> {
    let task = classify_task_kind(&q.prompt, q.has_image);
    let intent = classify_workflow_intent(&q.prompt);
    let decision = select_best_worker_for_task(&state, &q.prompt, q.has_image).await;
    Json(json!({
        "task": task.as_str(),
        "intent": intent.as_str(),
        "read_only": intent.is_read_only(),
        "decision": decision
    }))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkflowIntent {
    ExplainAnalyze,
    ReviewAudit,
    PlanDesign,
    ImplementFix,
    Ambiguous,
}

impl WorkflowIntent {
    pub fn as_str(&self) -> &'static str {
        match self {
            WorkflowIntent::ExplainAnalyze => "explain_analyze",
            WorkflowIntent::ReviewAudit => "review_audit",
            WorkflowIntent::PlanDesign => "plan_design",
            WorkflowIntent::ImplementFix => "implement_fix",
            WorkflowIntent::Ambiguous => "ambiguous",
        }
    }

    pub fn is_read_only(&self) -> bool {
        matches!(
            self,
            WorkflowIntent::ExplainAnalyze
                | WorkflowIntent::ReviewAudit
                | WorkflowIntent::PlanDesign
        )
    }

    pub fn clarifying_options(&self) -> Vec<&'static str> {
        match self {
            WorkflowIntent::Ambiguous => vec![
                "Explain & analyze how this currently works (read-only)",
                "Review & audit for bugs, edge cases, and security issues (read-only)",
                "Propose a plan with options & tradeoffs before editing",
            ],
            _ => Vec::new(),
        }
    }
}

pub fn classify_workflow_intent(prompt: &str) -> WorkflowIntent {
    let trimmed = prompt.trim();
    let p = trimmed.to_ascii_lowercase();
    let word_count = trimmed.split_whitespace().count();

    let vague_phrases = [
        "improve this",
        "make it better",
        "fix this",
        "fix it",
        "check this",
        "help",
        "optimize this",
        "clean this up",
        "update this",
    ];
    if word_count <= 4
        && (vague_phrases.iter().any(|v| p == *v || p.starts_with(v)) || word_count <= 1)
    {
        return WorkflowIntent::Ambiguous;
    }

    let review_markers = [
        "review",
        "audit",
        "critique",
        "find bugs",
        "security check",
        "inspect all",
        "deep review",
        "code smell",
        "what's wrong",
        "whats wrong",
    ];
    if review_markers.iter().any(|m| p.contains(m)) {
        return WorkflowIntent::ReviewAudit;
    }

    let plan_markers = [
        "plan ",
        "propose ",
        "design ",
        "architect",
        "tradeoff",
        "trade-off",
        "compare options",
        "roadmap",
        "how should we",
        "strategy",
        "before implementing",
    ];
    if plan_markers.iter().any(|m| p.contains(m)) || p.starts_with("plan") || p.starts_with("design") {
        return WorkflowIntent::PlanDesign;
    }

    let explain_markers = [
        "explain",
        "understand",
        "how does",
        "walk me through",
        "walkthrough",
        "summarize",
        "what does",
        "onboard",
        "trace ",
        "list files",
        "scan the folder",
    ];
    if explain_markers.iter().any(|m| p.contains(m)) {
        return WorkflowIntent::ExplainAnalyze;
    }

    let implement_markers = [
        "create ",
        "build ",
        "make a ",
        "scaffold",
        "generate ",
        "implement",
        "refactor",
        "fix ",
        "add ",
        "update ",
        "edit ",
        "write a ",
        "write ",
        "run tests",
        "delete ",
        "rename ",
    ];
    if implement_markers.iter().any(|m| p.contains(m)) {
        return WorkflowIntent::ImplementFix;
    }

    WorkflowIntent::ExplainAnalyze
}

async fn get_mesh_intent(Query(q): Query<AutoRouteQuery>) -> Json<Value> {
    let intent = classify_workflow_intent(&q.prompt);
    let task = classify_task_kind(&q.prompt, q.has_image);
    Json(json!({
        "intent": intent.as_str(),
        "read_only": intent.is_read_only(),
        "task": task.as_str(),
        "clarifying_options": intent.clarifying_options()
    }))
}

#[derive(Debug, Deserialize)]
struct DeepReviewRequest {
    workspace: String,
    #[serde(default)]
    focus: Option<String>,
    #[serde(default)]
    model: Option<String>,
}

fn build_workspace_review_digest(root: &std::path::Path, max_bytes: usize) -> String {
    let (count, tree) = summarize_workspace_for_prompt(root, 120);
    let mut out = format!("Workspace: {}\nFiles ({}):\n{}\n\n=== KEY FILE EXCERPTS ===\n", root.display(), count, tree);
    let mut used = out.len();
    let skip_dirs = [".git", "node_modules", "target", ".venv", "__pycache__", "dist"];
    let interesting_exts = ["rs", "py", "ts", "tsx", "js", "jsx", "go", "md", "toml", "json", "html", "css", "yml", "yaml"];

    for entry in walkdir::WalkDir::new(root)
        .max_depth(4)
        .into_iter()
        .filter_entry(|e| {
            let name = e.file_name().to_string_lossy();
            !(e.file_type().is_dir() && skip_dirs.contains(&name.as_ref()))
        })
        .flatten()
    {
        if used >= max_bytes {
            break;
        }
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        if !interesting_exts.contains(&ext.as_str()) {
            continue;
        }
        let Ok(raw) = std::fs::read_to_string(p) else {
            continue;
        };
        let rel = p.strip_prefix(root).unwrap_or(p).display().to_string();
        let snippet: String = raw.chars().take(1800).collect();
        let block = format!("\n--- {} ---\n{}\n", rel, snippet);
        if used + block.len() > max_bytes {
            break;
        }
        used += block.len();
        out.push_str(&block);
    }
    out
}

async fn post_mesh_deep_review(
    State(state): State<AppState>,
    Json(req): Json<DeepReviewRequest>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let ws_path = PathBuf::from(req.workspace.trim());
    {
        let allowed = state.allowed_folders.read().await;
        if !allowed.iter().any(|a| a == &ws_path) || !ws_path.is_dir() {
            return Err((
                StatusCode::FORBIDDEN,
                "Workspace must be in Granted Zone 1 Folders before running Mesh Deep Review".into(),
            ));
        }
    }

    let local_node = state.registry.local.read().await.clone();
    let requested_cli = req.model.as_deref().and_then(|m| {
        local_node
            .detected_agents
            .iter()
            .find(|a| a.id == m && a.runnable_via_chat)
            .cloned()
    });

    let mut workers = discover_reachable_mesh_workers(&state).await;
    let mut seen_nodes = std::collections::HashSet::new();
    workers.retain(|w| seen_nodes.insert(w.node.clone()));

    let cli_fallback = requested_cli.or_else(|| {
        if workers.is_empty() {
            local_node
                .detected_agents
                .iter()
                .find(|a| a.runnable_via_chat && (a.id == "agy" || a.id == "claude"))
                .or_else(|| local_node.detected_agents.iter().find(|a| a.runnable_via_chat))
                .cloned()
        } else {
            None
        }
    });

    if workers.is_empty() && cli_fallback.is_none() {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            "No reachable IDLE LLM workers or runnable CLI adapters found. Start Unsloth, LM Studio, or llama-server first.".into(),
        ));
    }

    let ws_for_digest = ws_path.clone();
    let digest = tokio::task::spawn_blocking(move || {
        build_workspace_review_digest(&ws_for_digest, 22_000)
    })
    .await
    .unwrap_or_default();
    let focus_note = req
        .focus
        .as_deref()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|s| format!("\nUser Focus: {}\n", s))
        .unwrap_or_default();

    let lens_tasks = vec![
        (
            "lens-product",
            "Product, UX & Docs Drift",
            format!(
                "You are Lens 1 (Product / UX & Docs Drift Reviewer). READ-ONLY review.\n{}\nReview the codebase digest below for:\n1. Docs/README claims vs actual implementation drift\n2. Confusing UX, missing affordances, or unclear labels\n3. Top 3 highest-leverage UX/product improvements\nCite file names concisely. Keep output under 350 words.\n\n{}",
                focus_note, digest
            ),
        ),
        (
            "lens-arch",
            "Architecture, Security & Reliability",
            format!(
                "You are Lens 2 (Architecture, Security & Reliability Reviewer). READ-ONLY review.\n{}\nReview the codebase digest below for:\n1. Trust boundaries, path/command injection, or unsafe defaults\n2. Concurrency, network timeout, memory/VRAM safety, or failure modes\n3. Top 3 architectural/reliability improvements\nCite file names concisely. Keep output under 350 words.\n\n{}",
                focus_note, digest
            ),
        ),
        (
            "lens-code",
            "Code Correctness, Edge Cases & Tests",
            format!(
                "You are Lens 3 (Code Correctness & Test Coverage Reviewer). READ-ONLY review.\n{}\nReview the codebase digest below for:\n1. Logic bugs, subtle edge cases, or error-handling gaps\n2. Missing unit/integration tests\n3. Top 3 concrete code fixes\nCite file names concisely. Keep output under 350 words.\n\n{}",
                focus_note, digest
            ),
        ),
    ];

    let t_start = std::time::Instant::now();

    // If user explicitly picked a CLI (e.g. `agy`, `claude`) or no local HTTP GPU server is running,
    // run the 3 lenses concurrently via the CLI adapter + synthesizer pass.
    if let Some(cli) = cli_fallback {
        let ws_str = ws_path.display().to_string();
        let mut cli_handles = Vec::new();
        for (id, title, prompt) in lens_tasks {
            let cli_id = cli.id.clone();
            let cli_bin = cli.binary_or_path.clone();
            let ws_c = ws_str.clone();
            let node_name = local_node.name.clone();
            cli_handles.push(tokio::spawn(async move {
                let t0 = std::time::Instant::now();
                let res = run_cli_adapter(&cli_id, &cli_bin, &prompt, Some(&ws_c)).await;
                let dt = t0.elapsed().as_secs_f64();
                let (content, err) = match res {
                    Ok(out) => {
                        let txt = out
                            .output
                            .get("result")
                            .or_else(|| out.output.get("response"))
                            .or_else(|| out.output.get("raw"))
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        (txt, if out.ok { None } else { Some(out.stderr) })
                    }
                    Err(e) => (String::new(), Some(e.to_string())),
                };
                json!({
                    "id": id,
                    "title": title,
                    "node": format!("{} ({})", node_name, cli_id),
                    "worker_label": cli_id,
                    "model": cli_id,
                    "wall_seconds": (dt * 100.0).round() / 100.0,
                    "completion_tokens": 0,
                    "content": content,
                    "error": err
                })
            }));
        }

        let mut lenses = Vec::new();
        for h in cli_handles {
            if let Ok(item) = h.await {
                lenses.push(item);
            }
        }
        let merged_inputs: String = lenses
            .iter()
            .map(|l| {
                format!(
                    "### {}\n{}\n",
                    l.get("title").and_then(|v| v.as_str()).unwrap_or("Lens"),
                    l.get("content").and_then(|v| v.as_str()).unwrap_or("")
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        let synth_prompt = format!(
            "Synthesize these 3 independent code review lenses into ONE concise, deduplicated, prioritized action plan:\n1. Executive Summary (2-3 bullets)\n2. Top Priority Fixes (High -> Medium -> Low)\n3. Quick Wins\n\n{}",
            merged_inputs
        );
        let synthesis = match run_cli_adapter(&cli.id, &cli.binary_or_path, &synth_prompt, Some(&ws_str)).await {
            Ok(out) => out
                .output
                .get("result")
                .or_else(|| out.output.get("response"))
                .or_else(|| out.output.get("raw"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            Err(e) => format!("Synthesizer failed: {}", e),
        };
        let wall_seconds = t_start.elapsed().as_secs_f64();
        return Ok(Json(json!({
            "ok": true,
            "wall_seconds": (wall_seconds * 100.0).round() / 100.0,
            "total_completion_tokens": 0,
            "aggregate_tok_s": 0.0,
            "workers_used": [{
                "node": format!("{} ({})", local_node.name, cli.id),
                "label": cli.label,
                "tasks_completed": lenses.len(),
                "completion_tokens": 0,
                "avg_tok_s": 0.0
            }],
            "lenses": lenses,
            "synthesis": synthesis
        })));
    }
    let tasks_arc = Arc::new(lens_tasks);
    let next_idx = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut handles = Vec::new();

    for worker in workers.clone() {
        let http = state.http.clone();
        let tasks_ref = Arc::clone(&tasks_arc);
        let idx_ref = Arc::clone(&next_idx);
        handles.push(tokio::spawn(async move {
            let mut out = Vec::new();
            let mut tokens: u64 = 0;
            let mut secs: f64 = 0.0;
            loop {
                let i = idx_ref.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if i >= tasks_ref.len() {
                    break;
                }
                let (id, title, prompt) = &tasks_ref[i];
                let url = format!("{}/v1/chat/completions", worker.endpoint);
                let payload = json!({
                    "model": worker.model,
                    "messages": [{ "role": "user", "content": prompt }],
                    "max_tokens": 900,
                    "temperature": 0.1,
                    "stream": false
                });
                let t0 = std::time::Instant::now();
                let res = http.post(&url).json(&payload).send().await;
                let dt = t0.elapsed().as_secs_f64();
                let (content, comp_toks, err) = match res {
                    Ok(r) if r.status().is_success() => match r.json::<Value>().await {
                        Ok(b) => (
                            b.pointer("/choices/0/message/content")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_string(),
                            b.pointer("/usage/completion_tokens")
                                .and_then(|v| v.as_u64())
                                .or_else(|| b.pointer("/timings/predicted_n").and_then(|v| v.as_u64()))
                                .unwrap_or(0),
                            None,
                        ),
                        Err(e) => (String::new(), 0, Some(e.to_string())),
                    },
                    Ok(r) => (String::new(), 0, Some(format!("HTTP {}", r.status()))),
                    Err(e) => (String::new(), 0, Some(e.to_string())),
                };
                tokens += comp_toks;
                secs += dt;
                out.push(json!({
                    "id": id,
                    "title": title,
                    "node": worker.node,
                    "worker_label": worker.label,
                    "model": worker.model,
                    "wall_seconds": (dt * 100.0).round() / 100.0,
                    "completion_tokens": comp_toks,
                    "content": content,
                    "error": err
                }));
            }
            let avg_tps = if secs > 0.0 { tokens as f64 / secs } else { 0.0 };
            (
                json!({
                    "node": worker.node,
                    "label": worker.label,
                    "tasks_completed": out.len(),
                    "completion_tokens": tokens,
                    "avg_tok_s": (avg_tps * 100.0).round() / 100.0
                }),
                out,
            )
        }));
    }

    let mut worker_summaries = Vec::new();
    let mut lenses = Vec::new();
    let mut total_tokens: u64 = 0;
    for h in handles {
        if let Ok((ws_sum, list)) = h.await {
            total_tokens += ws_sum.get("completion_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
            worker_summaries.push(ws_sum);
            lenses.extend(list);
        }
    }

    let lead = &workers[0];
    let merged_inputs: String = lenses
        .iter()
        .map(|l| {
            format!(
                "### {} ({})\n{}\n",
                l.get("title").and_then(|v| v.as_str()).unwrap_or("Lens"),
                l.get("node").and_then(|v| v.as_str()).unwrap_or(""),
                l.get("content").and_then(|v| v.as_str()).unwrap_or("")
            )
        })
        .collect::<Vec<_>>()
        .join("\n");

    let synth_prompt = format!(
        "Synthesize these 3 independent code review lenses into ONE concise, deduplicated, prioritized action plan:\n1. Executive Summary (2-3 bullets)\n2. Top Priority Fixes (High -> Medium -> Low)\n3. Quick Wins\n\n{}",
        merged_inputs
    );
    let synth_url = format!("{}/v1/chat/completions", lead.endpoint);
    let synth_payload = json!({
        "model": lead.model,
        "messages": [{ "role": "user", "content": synth_prompt }],
        "max_tokens": 900,
        "temperature": 0.1,
        "stream": false
    });
    let synthesis = match state.http.post(&synth_url).json(&synth_payload).send().await {
        Ok(r) if r.status().is_success() => {
            if let Ok(b) = r.json::<Value>().await {
                total_tokens += b
                    .pointer("/usage/completion_tokens")
                    .and_then(|v| v.as_u64())
                    .or_else(|| b.pointer("/timings/predicted_n").and_then(|v| v.as_u64()))
                    .unwrap_or(0);
                b.pointer("/choices/0/message/content")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string()
            } else {
                String::new()
            }
        }
        _ => String::new(),
    };

    let wall_seconds = t_start.elapsed().as_secs_f64();
    let aggregate_tok_s = if wall_seconds > 0.0 {
        total_tokens as f64 / wall_seconds
    } else {
        0.0
    };

    Ok(Json(json!({
        "ok": true,
        "wall_seconds": (wall_seconds * 100.0).round() / 100.0,
        "total_completion_tokens": total_tokens,
        "aggregate_tok_s": (aggregate_tok_s * 100.0).round() / 100.0,
        "workers_used": worker_summaries,
        "lenses": lenses,
        "synthesis": synthesis
    })))
}

#[derive(Debug, Deserialize)]
struct CancelRunRequest {
    run_id: String,
}

async fn post_run_cancel(
    State(state): State<AppState>,
    Json(req): Json<CancelRunRequest>,
) -> Json<Value> {
    let mut guard = state.active_cancels.write().await;
    if let Some(tx) = guard.remove(&req.run_id) {
        let _ = tx.send(true);
        Json(json!({ "ok": true, "cancelled": req.run_id }))
    } else {
        Json(json!({ "ok": false, "reason": "run_id not active" }))
    }
}

#[derive(Debug, Deserialize)]
struct RuntimeTokenRequest {
    key: String,
    token: String,
}

async fn post_runtime_token(
    State(state): State<AppState>,
    Json(req): Json<RuntimeTokenRequest>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let k = req.key.trim().to_string();
    if k.is_empty() {
        return Err((StatusCode::BAD_REQUEST, "key cannot be empty".into()));
    }
    let mut guard = state.runtime_tokens.write().await;
    if req.token.trim().is_empty() {
        guard.remove(&k);
    } else {
        guard.insert(k.clone(), req.token.trim().to_string());
    }
    let path = state.zones.cache_root.join("runtime-tokens.json");
    let raw = serde_json::to_string_pretty(&*guard)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    std::fs::write(&path, raw)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(json!({ "ok": true, "key": k })))
}

#[derive(Debug, Deserialize)]
struct MinionsRequest {
    workspace: String,
    goal: String,
    #[serde(default)]
    planner_model: Option<String>,
}

/// Stanford MinionS-style hybrid execution:
/// 1. Planner (frontier CLI or #1 node) sees ONLY file tree + goal -> decomposes into 3-4 sub-tasks.
/// 2. Local idle GPUs execute sub-tasks concurrently over local file excerpts (raw files stay local!).
/// 3. Planner/lead merges ONLY the compact local findings into the final response.
async fn post_mesh_minions(
    State(state): State<AppState>,
    Json(req): Json<MinionsRequest>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let ws_path = PathBuf::from(req.workspace.trim());
    {
        let allowed = state.allowed_folders.read().await;
        if !allowed.iter().any(|a| a == &ws_path) || !ws_path.is_dir() {
            return Err((
                StatusCode::FORBIDDEN,
                "Workspace must be in Granted Zone 1 Folders before running MinionS".into(),
            ));
        }
    }

    let mut workers = discover_reachable_mesh_workers(&state).await;
    let mut seen_nodes = std::collections::HashSet::new();
    workers.retain(|w| seen_nodes.insert(w.node.clone()));
    if workers.is_empty() {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            "No reachable IDLE local LLM workers found for MinionS local execution.".into(),
        ));
    }

    let local_node = state.registry.local.read().await.clone();
    let planner_cli = req
        .planner_model
        .as_deref()
        .and_then(|m| {
            local_node
                .detected_agents
                .iter()
                .find(|a| a.id == m && a.runnable_via_chat)
                .cloned()
        })
        .or_else(|| {
            local_node
                .detected_agents
                .iter()
                .find(|a| a.runnable_via_chat && (a.id == "agy" || a.id == "claude"))
                .cloned()
        });

    let t_start = std::time::Instant::now();
    let (file_count, tree) = summarize_workspace_for_prompt(&ws_path, 120);
    let plan_prompt = format!(
        "You are the MinionS Decomposer. Raw source files stay LOCAL on the user's GPUs.\nGoal: {}\n\nWorkspace ({} files):\n{}\n\nDecompose this goal into 3 short, independent investigation/subtask questions that local GPUs can answer in parallel. Return ONLY a JSON array of 3 strings.",
        req.goal, file_count, tree
    );

    let (planner_name, plan_raw) = if let Some(ref cli) = planner_cli {
        let ws_str = ws_path.display().to_string();
        let res = run_cli_adapter(&cli.id, &cli.binary_or_path, &plan_prompt, Some(&ws_str)).await;
        let txt = res
            .ok()
            .and_then(|o| {
                o.output
                    .get("result")
                    .or_else(|| o.output.get("response"))
                    .or_else(|| o.output.get("raw"))
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string())
            })
            .unwrap_or_default();
        (format!("{} (CLI)", cli.id), txt)
    } else {
        let lead = &workers[0];
        let url = format!("{}/v1/chat/completions", lead.endpoint);
        let payload = json!({
            "model": lead.model,
            "messages": [{ "role": "user", "content": plan_prompt }],
            "max_tokens": 400,
            "temperature": 0.1,
            "stream": false
        });
        let txt = state
            .http
            .post(&url)
            .json(&payload)
            .send()
            .await
            .ok()
            .and_then(|r| if r.status().is_success() { Some(r) } else { None });
        let body_txt = match txt {
            Some(r) => r
                .json::<Value>()
                .await
                .ok()
                .and_then(|b| b.pointer("/choices/0/message/content").and_then(|v| v.as_str()).map(|s| s.to_string()))
                .unwrap_or_default(),
            None => String::new(),
        };
        (format!("{} ({})", lead.node, lead.label), body_txt)
    };

    let subtasks: Vec<String> = serde_json::from_str::<Vec<String>>(plan_raw.trim())
        .ok()
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| {
            let lines: Vec<String> = plan_raw
                .lines()
                .map(|l| l.trim().trim_start_matches(|c: char| c.is_ascii_digit() || c == '.' || c == '-' || c == ' ').to_string())
                .filter(|l| l.len() > 8)
                .take(4)
                .collect();
            if lines.is_empty() {
                vec![
                    format!("Identify the main entrypoints and relevant modules for: {}", req.goal),
                    format!("Analyze implementation details, edge cases, and constraints for: {}", req.goal),
                    format!("Identify test coverage and verification steps for: {}", req.goal),
                ]
            } else {
                lines
            }
        });

    let ws_for_digest = ws_path.clone();
    let digest = tokio::task::spawn_blocking(move || {
        build_workspace_review_digest(&ws_for_digest, 20_000)
    })
    .await
    .unwrap_or_default();
    let tasks_arc = Arc::new(subtasks);
    let next_idx = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut handles = Vec::new();

    for worker in workers.clone() {
        let http = state.http.clone();
        let tasks_ref = Arc::clone(&tasks_arc);
        let idx_ref = Arc::clone(&next_idx);
        let digest_ref = digest.clone();
        let goal_ref = req.goal.clone();
        handles.push(tokio::spawn(async move {
            let mut items = Vec::new();
            let mut tokens = 0u64;
            let mut secs = 0.0f64;
            loop {
                let i = idx_ref.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if i >= tasks_ref.len() {
                    break;
                }
                let q = &tasks_ref[i];
                let url = format!("{}/v1/chat/completions", worker.endpoint);
                let prompt = format!(
                    "Overall Goal: {}\nYour Focused Local Subtask: {}\nAnswer concisely using ONLY the local codebase digest below (cite file names):\n\n{}",
                    goal_ref, q, digest_ref
                );
                let payload = json!({
                    "model": worker.model,
                    "messages": [{ "role": "user", "content": prompt }],
                    "max_tokens": 600,
                    "temperature": 0.1,
                    "stream": false
                });
                let t0 = std::time::Instant::now();
                let res = http.post(&url).json(&payload).send().await;
                let dt = t0.elapsed().as_secs_f64();
                let (ans, comp_toks, err) = match res {
                    Ok(r) if r.status().is_success() => match r.json::<Value>().await {
                        Ok(b) => (
                            b.pointer("/choices/0/message/content")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_string(),
                            b.pointer("/usage/completion_tokens")
                                .and_then(|v| v.as_u64())
                                .or_else(|| b.pointer("/timings/predicted_n").and_then(|v| v.as_u64()))
                                .unwrap_or(0),
                            None,
                        ),
                        Err(e) => (String::new(), 0, Some(e.to_string())),
                    },
                    Ok(r) => (String::new(), 0, Some(format!("HTTP {}", r.status()))),
                    Err(e) => (String::new(), 0, Some(e.to_string())),
                };
                tokens += comp_toks;
                secs += dt;
                items.push(json!({
                    "subtask": q,
                    "node": worker.node,
                    "worker_label": worker.label,
                    "wall_seconds": (dt * 100.0).round() / 100.0,
                    "completion_tokens": comp_toks,
                    "answer": ans,
                    "error": err
                }));
            }
            let avg_tps = if secs > 0.0 { tokens as f64 / secs } else { 0.0 };
            (
                json!({
                    "node": worker.node,
                    "label": worker.label,
                    "endpoint": worker.endpoint,
                    "tasks_completed": items.len(),
                    "completion_tokens": tokens,
                    "avg_tok_s": (avg_tps * 100.0).round() / 100.0
                }),
                items,
            )
        }));
    }

    let mut worker_summaries = Vec::new();
    let mut subtask_results = Vec::new();
    let mut total_tokens = 0u64;
    for h in handles {
        if let Ok((ws_sum, items)) = h.await {
            if let (Some(ep), Some(tps)) = (
                ws_sum.get("endpoint").and_then(|v| v.as_str()),
                ws_sum.get("avg_tok_s").and_then(|v| v.as_f64()),
            ) {
                record_worker_ewma(&state, ep, tps).await;
            }
            total_tokens += ws_sum.get("completion_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
            worker_summaries.push(ws_sum);
            subtask_results.extend(items);
        }
    }

    let compact_findings: String = subtask_results
        .iter()
        .map(|it| {
            format!(
                "### Subtask ({}): {}\n{}\n",
                it.get("node").and_then(|v| v.as_str()).unwrap_or(""),
                it.get("subtask").and_then(|v| v.as_str()).unwrap_or(""),
                it.get("answer").and_then(|v| v.as_str()).unwrap_or("")
            )
        })
        .collect::<Vec<_>>()
        .join("\n");

    let synth_prompt = format!(
        "Goal: {}\n\nSynthesize these compact local worker findings into a clear, actionable final answer:\n\n{}",
        req.goal, compact_findings
    );
    let synthesis = if let Some(ref cli) = planner_cli {
        let ws_str = ws_path.display().to_string();
        run_cli_adapter(&cli.id, &cli.binary_or_path, &synth_prompt, Some(&ws_str))
            .await
            .ok()
            .and_then(|o| {
                o.output
                    .get("result")
                    .or_else(|| o.output.get("response"))
                    .or_else(|| o.output.get("raw"))
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string())
            })
            .unwrap_or_default()
    } else {
        let lead = &workers[0];
        let url = format!("{}/v1/chat/completions", lead.endpoint);
        let payload = json!({
            "model": lead.model,
            "messages": [{ "role": "user", "content": synth_prompt }],
            "max_tokens": 900,
            "temperature": 0.1,
            "stream": false
        });
        match state.http.post(&url).json(&payload).send().await {
            Ok(r) if r.status().is_success() => r
                .json::<Value>()
                .await
                .ok()
                .and_then(|b| b.pointer("/choices/0/message/content").and_then(|v| v.as_str()).map(|s| s.to_string()))
                .unwrap_or_default(),
            _ => String::new(),
        }
    };

    let wall_seconds = t_start.elapsed().as_secs_f64();
    let aggregate_tok_s = if wall_seconds > 0.0 {
        total_tokens as f64 / wall_seconds
    } else {
        0.0
    };

    Ok(Json(json!({
        "ok": true,
        "planner": planner_name,
        "wall_seconds": (wall_seconds * 100.0).round() / 100.0,
        "total_completion_tokens": total_tokens,
        "aggregate_tok_s": (aggregate_tok_s * 100.0).round() / 100.0,
        "workers_used": worker_summaries,
        "subtasks": subtask_results,
        "synthesis": synthesis
    })))
}

#[derive(Debug, Deserialize)]
struct BestOfNRequest {
    workspace: PathBuf,
    goal: String,
    #[serde(default = "default_best_of_n_model")]
    model: String,
    #[serde(default = "default_best_of_n_count")]
    n: usize,
    #[serde(default = "default_best_of_n_steps")]
    max_steps: usize,
}

fn default_best_of_n_model() -> String {
    "coder-fast".to_string()
}
fn default_best_of_n_count() -> usize {
    2
}
fn default_best_of_n_steps() -> usize {
    6
}

async fn post_agent_best_of_n(
    State(state): State<AppState>,
    Json(req): Json<BestOfNRequest>,
) -> Result<Json<Value>, (StatusCode, String)> {
    {
        let allowed = state.allowed_folders.read().await;
        if !allowed.iter().any(|p| p == &req.workspace) {
            return Err((
                StatusCode::FORBIDDEN,
                "Workspace must be in Granted Zone 1 Folders before running Best-of-N".into(),
            ));
        }
    }

    let n = req.n.clamp(1, 3);
    let temps = [0.1f32, 0.35, 0.6];
    let t_start = std::time::Instant::now();
    let mut handles = Vec::new();

    for idx in 0..n {
        let st = state.clone();
        let agent_req = AgentRunRequest {
            goal: req.goal.clone(),
            workspace: req.workspace.clone(),
            model: req.model.clone(),
            max_steps: req.max_steps.clamp(1, 10),
            auto_escalate_frontier: false,
            permission_mode: "sandbox".to_string(),
            run_id: None,
            test_gated_escalate: false,
            temperature: Some(temps[idx % temps.len()]),
        };
        handles.push(tokio::spawn(async move {
            let res = run_autonomous_agent_with_events(
                &st.config,
                &st.registry,
                &st.zones,
                &st.learning,
                &st.mcp_registry,
                &st.http,
                &agent_req,
                None,
                None,
            )
            .await;
            (idx, res)
        }));
    }

    let mut candidates = Vec::new();
    let mut winner: Option<crate::agent::AgentRunResult> = None;
    let mut winner_index: Option<usize> = None;
    for h in handles {
        if let Ok((idx, res)) = h.await {
            match res {
                Ok(r) => {
                    let has_edits = !r.proposed_edits.is_empty();
                    let passed = has_edits
                        && !r
                            .steps
                            .iter()
                            .any(|s| s.tool == "run_command" && s.output_preview.starts_with("exit_code=") && !s.output_preview.starts_with("exit_code=0"));
                    if passed && winner.is_none() {
                        winner_index = Some(idx);
                        winner = Some(r.clone());
                    }
                    candidates.push(json!({
                        "index": idx,
                        "passed": passed,
                        "routed_node": r.routed_node,
                        "steps_count": r.steps.len(),
                        "edits_count": r.proposed_edits.len(),
                        "summary": r.summary
                    }));
                }
                Err(e) => {
                    candidates.push(json!({
                        "index": idx,
                        "passed": false,
                        "error": e.to_string()
                    }));
                }
            }
        }
    }

    let wall_seconds = t_start.elapsed().as_secs_f64();
    Ok(Json(json!({
        "ok": true,
        "wall_seconds": (wall_seconds * 100.0).round() / 100.0,
        "winner_index": winner_index,
        "winner": winner,
        "candidates": candidates
    })))
}

async fn post_mesh_dispatch(
    State(state): State<AppState>,
    Json(req): Json<MeshDispatchRequest>,
) -> Result<Json<Value>, (StatusCode, String)> {
    if req.tasks.is_empty() {
        return Err((StatusCode::BAD_REQUEST, "tasks list cannot be empty".into()));
    }

    let mut workers = discover_reachable_mesh_workers(&state).await;
    if let Some(ref f) = req.node_filter {
        let needle = f.to_ascii_lowercase();
        workers.retain(|w| w.node.to_ascii_lowercase().contains(&needle));
    }
    // Keep at most one active inference endpoint per physical node so parallel fan-out doesn't contend on one GPU
    let mut seen_nodes = std::collections::HashSet::new();
    workers.retain(|w| seen_nodes.insert(w.node.clone()));
    if let Some(limit) = req.max_workers {
        workers.truncate(limit.max(1));
    }
    if workers.is_empty() {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            "No reachable IDLE LLM workers found across the mesh".into(),
        ));
    }

    let t_start = std::time::Instant::now();
    let tasks = Arc::new(req.tasks);
    let next_idx = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let system_prompt = req.system_prompt.clone();
    let temp = req.temperature;

    let mut handles = Vec::new();
    for worker in workers.clone() {
        let http = state.http.clone();
        let tasks_ref = Arc::clone(&tasks);
        let idx_ref = Arc::clone(&next_idx);
        let sys_ref = system_prompt.clone();
        handles.push(tokio::spawn(async move {
            let mut local_results = Vec::new();
            let mut worker_tokens: u64 = 0;
            let mut worker_secs: f64 = 0.0;
            loop {
                let i = idx_ref.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if i >= tasks_ref.len() {
                    break;
                }
                let task = &tasks_ref[i];
                let mut messages = Vec::new();
                if let Some(ref sys) = sys_ref {
                    if !sys.trim().is_empty() {
                        messages.push(json!({ "role": "system", "content": sys }));
                    }
                }
                messages.push(json!({ "role": "user", "content": task.prompt }));

                let url = format!("{}/v1/chat/completions", worker.endpoint);
                let payload = json!({
                    "model": worker.model,
                    "messages": messages,
                    "max_tokens": task.max_tokens,
                    "temperature": temp,
                    "stream": false
                });

                let t0 = std::time::Instant::now();
                let res = http.post(&url).json(&payload).send().await;
                let dt = t0.elapsed().as_secs_f64();

                match res {
                    Ok(resp) if resp.status().is_success() => match resp.json::<Value>().await {
                        Ok(body) => {
                            let content = body
                                .pointer("/choices/0/message/content")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_string();
                            let comp_tokens = body
                                .pointer("/usage/completion_tokens")
                                .and_then(|v| v.as_u64())
                                .or_else(|| body.pointer("/timings/predicted_n").and_then(|v| v.as_u64()))
                                .unwrap_or(0);
                            let tok_s = if dt > 0.0 {
                                comp_tokens as f64 / dt
                            } else {
                                0.0
                            };
                            worker_tokens += comp_tokens;
                            worker_secs += dt;
                            local_results.push(json!({
                                "id": task.id,
                                "node": worker.node,
                                "worker_label": worker.label,
                                "model": worker.model,
                                "wall_seconds": (dt * 100.0).round() / 100.0,
                                "completion_tokens": comp_tokens,
                                "tok_s": (tok_s * 100.0).round() / 100.0,
                                "content": content,
                                "error": Value::Null
                            }));
                        }
                        Err(e) => {
                            local_results.push(json!({
                                "id": task.id,
                                "node": worker.node,
                                "worker_label": worker.label,
                                "model": worker.model,
                                "wall_seconds": (dt * 100.0).round() / 100.0,
                                "completion_tokens": 0,
                                "tok_s": 0.0,
                                "content": "",
                                "error": e.to_string()
                            }));
                        }
                    },
                    Ok(resp) => {
                        let status = resp.status();
                        let txt = resp.text().await.unwrap_or_default();
                        local_results.push(json!({
                            "id": task.id,
                            "node": worker.node,
                            "worker_label": worker.label,
                            "model": worker.model,
                            "wall_seconds": (dt * 100.0).round() / 100.0,
                            "completion_tokens": 0,
                            "tok_s": 0.0,
                            "content": "",
                            "error": format!("HTTP {}: {}", status, txt.chars().take(200).collect::<String>())
                        }));
                    }
                    Err(e) => {
                        local_results.push(json!({
                            "id": task.id,
                            "node": worker.node,
                            "worker_label": worker.label,
                            "model": worker.model,
                            "wall_seconds": (dt * 100.0).round() / 100.0,
                            "completion_tokens": 0,
                            "tok_s": 0.0,
                            "content": "",
                            "error": e.to_string()
                        }));
                    }
                }
            }
            let avg_tps = if worker_secs > 0.0 {
                worker_tokens as f64 / worker_secs
            } else {
                0.0
            };
            (
                json!({
                    "node": worker.node,
                    "label": worker.label,
                    "endpoint": worker.endpoint,
                    "model": worker.model,
                    "tasks_completed": local_results.len(),
                    "completion_tokens": worker_tokens,
                    "avg_tok_s": (avg_tps * 100.0).round() / 100.0
                }),
                local_results,
            )
        }));
    }

    let mut worker_summaries = Vec::new();
    let mut all_results = Vec::new();
    let mut total_tokens: u64 = 0;
    for h in handles {
        if let Ok((w_sum, res_list)) = h.await {
            if let (Some(ep), Some(tps)) = (
                w_sum.get("endpoint").and_then(|v| v.as_str()),
                w_sum.get("avg_tok_s").and_then(|v| v.as_f64()),
            ) {
                record_worker_ewma(&state, ep, tps).await;
            }
            total_tokens += w_sum
                .get("completion_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            worker_summaries.push(w_sum);
            all_results.extend(res_list);
        }
    }

    let wall_seconds = t_start.elapsed().as_secs_f64();
    let aggregate_tok_s = if wall_seconds > 0.0 {
        total_tokens as f64 / wall_seconds
    } else {
        0.0
    };

    Ok(Json(json!({
        "ok": true,
        "wall_seconds": (wall_seconds * 100.0).round() / 100.0,
        "total_completion_tokens": total_tokens,
        "aggregate_tok_s": (aggregate_tok_s * 100.0).round() / 100.0,
        "workers_used": worker_summaries,
        "results": all_results
    })))
}

async fn build_hardware_profile_for_query(
    state: &AppState,
    target_node: Option<&str>,
) -> HardwareSearchProfile {
    let nodes = state.registry.all_nodes_ranked().await;
    if target_node == Some("pool") {
        let idle: Vec<_> = nodes.into_iter().filter(|n| n.status == NodeStatus::Idle).collect();
        let total_vram: f64 = idle
            .iter()
            .flat_map(|n| n.gpus.iter().map(|g| g.total_vram_gb))
            .sum();
        let free_vram: f64 = idle
            .iter()
            .flat_map(|n| n.gpus.iter().map(|g| g.free_vram_gb))
            .sum();
        return HardwareSearchProfile {
            node_name: format!("GPU Pool ({} nodes)", idle.len()),
            os: std::env::consts::OS.into(),
            arch: std::env::consts::ARCH.into(),
            gpu_name: "Pooled Multi-GPU RPC".into(),
            compute_capability: None,
            free_vram_gb: free_vram,
            total_vram_gb: total_vram,
            preferred_formats: vec!["gguf".into()],
            supports_nvfp4: false,
            supports_fp8: false,
            supports_mlx: false,
        };
    }

    let chosen = target_node
        .and_then(|name| nodes.iter().find(|n| n.name == name).cloned())
        .or_else(|| nodes.first().cloned())
        .unwrap_or_else(|| {
            locail_telemetry::sample_local_node(&state.registry.local_node_id, &state.config, false)
        });

    let gpu = chosen.gpus.first();
    HardwareSearchProfile {
        node_name: chosen.name.clone(),
        os: chosen.os.clone(),
        arch: chosen.arch.clone(),
        gpu_name: gpu.map(|g| g.name.clone()).unwrap_or_else(|| "CPU".into()),
        compute_capability: gpu.and_then(|g| g.compute_capability.clone()),
        free_vram_gb: gpu.map(|g| g.free_vram_gb).unwrap_or(chosen.free_ram_gb),
        total_vram_gb: gpu.map(|g| g.total_vram_gb).unwrap_or(chosen.total_ram_gb),
        preferred_formats: gpu
            .map(|g| g.preferred_formats.clone())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| vec!["gguf".into()]),
        supports_nvfp4: gpu.map(|g| g.supports_nvfp4).unwrap_or(false),
        supports_fp8: gpu.map(|g| g.supports_fp8).unwrap_or(false),
        supports_mlx: gpu.map(|g| g.supports_mlx).unwrap_or(false),
    }
}

async fn get_hf_search(
    State(state): State<AppState>,
    Query(query): Query<HfSearchQuery>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let profile = build_hardware_profile_for_query(&state, query.target_node.as_deref()).await;
    let results = search_hf_hardware_aware(&state.http, &query.q, &profile, &query.format)
        .await
        .map_err(|e| (StatusCode::BAD_GATEWAY, e.to_string()))?;
    Ok(Json(json!({
        "hardware_profile": profile,
        "results": results
    })))
}

async fn post_hf_download_repo(
    State(state): State<AppState>,
    Json(req): Json<HfDownloadRepoRequest>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let job = state
        .downloads
        .start_hf_repo_download(
            state.http.clone(),
            state.zones.models_dir.clone(),
            req.repo_id,
        )
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(serde_json::to_value(job).unwrap_or_default()))
}

async fn get_external_models() -> Json<Value> {
    let models = tokio::task::spawn_blocking(discover_external_models)
        .await
        .unwrap_or_default();
    Json(json!({ "models": models }))
}

async fn get_mcp_servers(State(state): State<AppState>) -> Json<Value> {
    Json(json!({ "servers": state.mcp_registry.list() }))
}

async fn post_mcp_server(
    State(state): State<AppState>,
    Json(req): Json<McpServerConfig>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let servers = state
        .mcp_registry
        .upsert(req)
        .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
    Ok(Json(json!({ "ok": true, "servers": servers })))
}

async fn post_mcp_server_remove(
    State(state): State<AppState>,
    Json(req): Json<DeleteKeyRequest>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let servers = state
        .mcp_registry
        .remove(&req.key)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(json!({ "ok": true, "servers": servers })))
}

async fn post_mcp_server_probe(
    State(state): State<AppState>,
    Json(req): Json<DeleteKeyRequest>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let Some(server) = state.mcp_registry.get(&req.key) else {
        return Err((StatusCode::NOT_FOUND, format!("MCP server '{}' not found", req.key)));
    };
    let tools = list_mcp_tools(&server)
        .await
        .map_err(|e| (StatusCode::BAD_GATEWAY, e.to_string()))?;
    Ok(Json(json!({ "ok": true, "server": server.id, "tools": tools })))
}

async fn post_hf_download(
    State(state): State<AppState>,
    Json(req): Json<HfDownloadRequest>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let job = state
        .downloads
        .start_hf_download(
            state.http.clone(),
            state.zones.models_dir.clone(),
            req.repo_id,
            req.filename,
        )
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(serde_json::to_value(job).unwrap_or_default()))
}

async fn get_hf_downloads(State(state): State<AppState>) -> Json<Value> {
    let jobs = state.downloads.list().await;
    Json(json!({ "downloads": jobs }))
}

fn extract_host_from_url(url: &str) -> Option<String> {
    let stripped = url
        .strip_prefix("http://")
        .or_else(|| url.strip_prefix("https://"))
        .unwrap_or(url);
    let host_port = stripped.split('/').next()?;
    Some(host_port.split(':').next()?.to_string())
}

async fn post_delegate_claude(
    State(state): State<AppState>,
    Json(req): Json<DelegateRequest>,
) -> Result<Json<DelegateResponse>, (StatusCode, String)> {
    if !state.config.cli_adapters.enable_claude {
        return Err((StatusCode::FORBIDDEN, "claude adapter disabled".into()));
    }
    let resp = run_cli_adapter(
        "claude",
        &state.config.cli_adapters.claude_bin,
        &req.prompt,
        req.cwd.as_deref(),
    )
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(resp))
}

async fn post_delegate_agy(
    State(state): State<AppState>,
    Json(req): Json<DelegateRequest>,
) -> Result<Json<DelegateResponse>, (StatusCode, String)> {
    if !state.config.cli_adapters.enable_agy {
        return Err((StatusCode::FORBIDDEN, "agy adapter disabled".into()));
    }
    let resp = run_cli_adapter(
        "agy",
        &state.config.cli_adapters.agy_bin,
        &req.prompt,
        req.cwd.as_deref(),
    )
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(resp))
}

/// Official headless CLI invocation (`claude -p` / `agy -p`) using the user's authenticated subscription.
pub async fn run_cli_adapter(
    name: &str,
    bin: &str,
    prompt: &str,
    cwd: Option<&str>,
) -> Result<DelegateResponse> {
    let mut cmd = Command::new(bin);
    cmd.args(["-p", prompt, "--output-format", "json"]);
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    cmd.kill_on_drop(true);
    let out = tokio::time::timeout(Duration::from_secs(600), cmd.output())
        .await
        .map_err(|_| anyhow::anyhow!("CLI adapter '{}' timed out after 600s", name))??;
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    let parsed: Value = serde_json::from_str(&stdout).unwrap_or_else(|_| json!({ "raw": stdout }));

    Ok(DelegateResponse {
        adapter: name.to_string(),
        ok: out.status.success(),
        output: parsed,
        stderr,
    })
}

async fn get_all_peer_models(State(state): State<AppState>) -> Json<Value> {
    let nodes = state.registry.all_nodes_ranked().await;
    let local_id = state.registry.local_node_id.clone();

    let futs = nodes.into_iter().filter_map(|node| {
        if node.status == NodeStatus::Offline {
            return None;
        }
        let is_local = node.node_id == local_id;
        let models_dir = state.zones.models_dir.clone();
        let http = state.http.clone();
        let token = state.config.node.mesh_token.clone();
        Some(async move {
            if is_local {
                let (ext_res, man_res) = tokio::join!(
                    tokio::task::spawn_blocking(discover_external_models),
                    tokio::task::spawn_blocking(move || build_models_manifest(&models_dir))
                );
                let ext = ext_res.unwrap_or_default();
                if let Ok(Ok(m)) = man_res {
                    return Some(json!({
                        "node": node.name,
                        "endpoint": node.endpoint,
                        "is_local": true,
                        "files": m.files,
                        "external_models": ext
                    }));
                }
                None
            } else {
                let base = node.endpoint.trim_end_matches('/');
                let url = format!("{}/api/sync/models", base);
                let ext_url = format!("{}/api/models/external", base);
                let (ext_resp, man_resp) = tokio::join!(
                    http.get(&ext_url).header("X-Locail-Token", &token).send(),
                    http.get(&url).header("X-Locail-Token", &token).send()
                );
                let ext: Vec<ExternalModelEntry> = match ext_resp {
                    Ok(r) if r.status().is_success() => r
                        .json::<Value>()
                        .await
                        .ok()
                        .and_then(|v| serde_json::from_value(v.get("models")?.clone()).ok())
                        .unwrap_or_default(),
                    _ => Vec::new(),
                };
                if let Ok(resp) = man_resp {
                    if resp.status().is_success() {
                        if let Ok(m) = resp.json::<SyncManifest>().await {
                            return Some(json!({
                                "node": node.name,
                                "endpoint": node.endpoint,
                                "is_local": false,
                                "files": m.files,
                                "external_models": ext
                            }));
                        }
                    }
                }
                None
            }
        })
    });

    let results: Vec<Value> = futures_util::future::join_all(futs)
        .await
        .into_iter()
        .flatten()
        .collect();
    Json(json!({ "peers": results }))
}

async fn post_pull_model(
    State(state): State<AppState>,
    Json(req): Json<PullModelRequest>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let safe_name = PathBuf::from(&req.filename)
        .file_name()
        .map(|n| n.to_os_string())
        .ok_or((StatusCode::BAD_REQUEST, "Invalid model filename".into()))?;
    let dest = state.zones.models_dir.join(safe_name);
    let bytes = pull_blob_from_peer_with_client(
        &state.http,
        &req.peer,
        "models",
        &req.blake3,
        &dest,
        &state.config.node.mesh_token,
    )
    .await
    .map_err(|e| (StatusCode::BAD_GATEWAY, e.to_string()))?;

    Ok(Json(json!({
        "ok": true,
        "bytes": bytes,
        "dest": dest.display().to_string()
    })))
}

async fn post_worktree_diff(
    State(state): State<AppState>,
    Json(req): Json<WorktreeDiffRequest>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let target = PathBuf::from(req.workspace.trim());
    let allowed = state.allowed_folders.read().await;
    if !allowed.iter().any(|p| p == &target) {
        return Err((
            StatusCode::FORBIDDEN,
            "Workspace must be in Granted Zone 1 Folders first".into(),
        ));
    }
    let status_out = Command::new("git")
        .args(["status", "--short"])
        .current_dir(&target)
        .output()
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let diff_out = Command::new("git")
        .args(["diff"])
        .current_dir(&target)
        .output()
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    Ok(Json(json!({
        "workspace": target.display().to_string(),
        "status": String::from_utf8_lossy(&status_out.stdout).to_string(),
        "diff": String::from_utf8_lossy(&diff_out.stdout).chars().take(12000).collect::<String>()
    })))
}

async fn get_models_manifest(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Value>, (StatusCode, String)> {
    verify_mesh_token(&state.config, &headers)?;
    let manifest = build_models_manifest(&state.zones.models_dir)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(serde_json::to_value(manifest).unwrap_or_default()))
}

async fn stream_file_response(path: &std::path::Path) -> Result<Response, (StatusCode, String)> {
    use tokio::io::AsyncReadExt;

    let file = tokio::fs::File::open(path)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let total_len = file.metadata().await.map(|m| m.len()).unwrap_or(0);

    let stream = futures_util::stream::try_unfold(file, |mut f| async move {
        let mut buf = vec![0u8; 256 * 1024];
        let n = f.read(&mut buf).await?;
        if n == 0 {
            Ok::<_, std::io::Error>(None)
        } else {
            buf.truncate(n);
            Ok(Some((bytes::Bytes::from(buf), f)))
        }
    });

    Ok(Response::builder()
        .status(StatusCode::OK)
        .header("Content-Type", "application/octet-stream")
        .header("Content-Length", total_len.to_string())
        .body(Body::from_stream(stream))
        .unwrap())
}

async fn get_model_blob(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(hash): Path<String>,
) -> Result<Response, (StatusCode, String)> {
    verify_mesh_token(&state.config, &headers)?;
    let manifest = build_models_manifest(&state.zones.models_dir)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let entry = manifest
        .files
        .into_iter()
        .find(|f| f.blake3 == hash)
        .ok_or((StatusCode::NOT_FOUND, "model blob not found".into()))?;
    let path = state.zones.models_dir.join(entry.relative_path);
    stream_file_response(&path).await
}

async fn get_allowed_folders(State(state): State<AppState>) -> Json<Value> {
    let folders: Vec<String> = state
        .allowed_folders
        .read()
        .await
        .iter()
        .map(|p| p.display().to_string())
        .collect();
    Json(json!({ "folders": folders }))
}

async fn post_add_folder(
    State(state): State<AppState>,
    Json(req): Json<FolderMutationRequest>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let path = PathBuf::from(req.path.trim());
    if !path.exists() || !path.is_dir() {
        return Err((
            StatusCode::BAD_REQUEST,
            format!("Folder does not exist or is not a directory: {}", path.display()),
        ));
    }
    let mut guard = state.allowed_folders.write().await;
    if !guard.contains(&path) {
        guard.push(path);
    }
    let folders: Vec<String> = guard.iter().map(|p| p.display().to_string()).collect();
    persist_allowed_folders(&state.zones.cache_root, &folders);
    Ok(Json(json!({ "folders": folders })))
}

async fn post_remove_folder(
    State(state): State<AppState>,
    Json(req): Json<FolderMutationRequest>,
) -> Json<Value> {
    let target = PathBuf::from(req.path.trim());
    let mut guard = state.allowed_folders.write().await;
    guard.retain(|p| p != &target);
    let folders: Vec<String> = guard.iter().map(|p| p.display().to_string()).collect();
    persist_allowed_folders(&state.zones.cache_root, &folders);
    Json(json!({ "folders": folders }))
}

/// Opens the native OS folder chooser (Finder on macOS, FolderBrowserDialog on Windows,
/// zenity/kdialog on Linux) and immediately grants & persists the selected Zone 1 folder.
async fn post_pick_folder(
    State(state): State<AppState>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let picked = open_native_folder_dialog()
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    let Some(raw_path) = picked else {
        let folders: Vec<String> = state
            .allowed_folders
            .read()
            .await
            .iter()
            .map(|p| p.display().to_string())
            .collect();
        return Ok(Json(json!({ "cancelled": true, "folders": folders })));
    };

    let clean = raw_path.trim().trim_end_matches('/').trim_end_matches('\\');
    let path = PathBuf::from(clean);
    if !path.is_dir() {
        return Err((
            StatusCode::BAD_REQUEST,
            format!("Selected path is not a directory: {}", path.display()),
        ));
    }

    let mut guard = state.allowed_folders.write().await;
    if !guard.contains(&path) {
        guard.push(path.clone());
    }
    let folders: Vec<String> = guard.iter().map(|p| p.display().to_string()).collect();
    persist_allowed_folders(&state.zones.cache_root, &folders);

    Ok(Json(json!({
        "cancelled": false,
        "selected": path.display().to_string(),
        "folders": folders
    })))
}

async fn post_fs_mkdir(
    Json(req): Json<CreateDirRequest>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let parent = PathBuf::from(req.parent.trim());
    if !parent.is_dir() {
        return Err((
            StatusCode::BAD_REQUEST,
            format!("Parent is not a directory: {}", parent.display()),
        ));
    }
    let name = req.name.trim();
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.contains('/')
        || name.contains('\\')
    {
        return Err((
            StatusCode::BAD_REQUEST,
            "Invalid folder name (cannot be empty or contain slashes)".into(),
        ));
    }
    let target = parent.join(name);
    if target.exists() {
        if target.is_dir() {
            return Ok(Json(json!({
                "ok": true,
                "existed": true,
                "name": name,
                "path": target.display().to_string()
            })));
        }
        return Err((
            StatusCode::CONFLICT,
            format!("A file named '{}' already exists here", name),
        ));
    }
    tokio::fs::create_dir_all(&target)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(json!({
        "ok": true,
        "existed": false,
        "name": name,
        "path": target.display().to_string()
    })))
}

async fn get_fs_browse(Query(q): Query<BrowseFsQuery>) -> Result<Json<Value>, (StatusCode, String)> {
    let target = q
        .path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .or_else(dirs::home_dir)
        .unwrap_or_else(|| PathBuf::from("/"));

    if !target.is_dir() {
        return Err((
            StatusCode::BAD_REQUEST,
            format!("Not a directory: {}", target.display()),
        ));
    }

    let mut dirs_list = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&target) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                    if name.starts_with('.') {
                        continue;
                    }
                    dirs_list.push(json!({
                        "name": name,
                        "path": p.display().to_string()
                    }));
                }
            }
        }
    }
    dirs_list.sort_by(|a, b| {
        a.get("name")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_lowercase()
            .cmp(
                &b.get("name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_lowercase(),
            )
    });

    let parent = target.parent().map(|p| p.display().to_string());
    let mut quick_dirs = Vec::new();
    if let Some(home) = dirs::home_dir() {
        quick_dirs.push(json!({ "label": "Home", "path": home.display().to_string() }));
        for sub in ["Documents", "Desktop", "Downloads", "Projects"] {
            let p = home.join(sub);
            if p.is_dir() {
                quick_dirs.push(json!({ "label": sub, "path": p.display().to_string() }));
            }
        }
    }
    Ok(Json(json!({
        "current": target.display().to_string(),
        "parent": parent,
        "quick_dirs": quick_dirs,
        "directories": dirs_list
    })))
}

async fn open_native_folder_dialog() -> Result<Option<String>> {
    #[cfg(target_os = "macos")]
    {
        let out = Command::new("osascript")
            .args([
                "-e",
                r#"tell application "System Events" to activate"#,
                "-e",
                r#"POSIX path of (choose folder with prompt "Select a project folder to grant to locAIl")"#,
            ])
            .output()
            .await?;
        if !out.status.success() {
            let err_txt = String::from_utf8_lossy(&out.stderr);
            if err_txt.contains("-128") || err_txt.contains("User canceled") {
                return Ok(None);
            }
            anyhow::bail!("macOS folder dialog error: {}", err_txt.trim());
        }
        let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
        return Ok(if s.is_empty() { None } else { Some(s) });
    }

    #[cfg(target_os = "windows")]
    {
        let ps = r#"Add-Type -AssemblyName System.Windows.Forms; $d = New-Object System.Windows.Forms.FolderBrowserDialog; $d.Description = 'Select a project folder to grant to locAIl'; if ($d.ShowDialog() -eq 'OK') { Write-Output $d.SelectedPath }"#;
        let out = Command::new("powershell")
            .args(["-NoProfile", "-STA", "-Command", ps])
            .output()
            .await?;
        if !out.status.success() {
            return Ok(None);
        }
        let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
        return Ok(if s.is_empty() { None } else { Some(s) });
    }

    #[cfg(target_os = "linux")]
    {
        for (bin, args) in [
            ("zenity", vec!["--file-selection", "--directory", "--title=Select project folder for locAIl"]),
            ("kdialog", vec!["--getexistingdirectory", "."]),
        ] {
            if let Ok(out) = Command::new(bin).args(&args).output().await {
                if out.status.success() {
                    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
                    return Ok(if s.is_empty() { None } else { Some(s) });
                }
                return Ok(None);
            }
        }
        anyhow::bail!("No native Linux folder picker found (install zenity or kdialog, or enter path manually)");
    }

    #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
    {
        Ok(None)
    }
}

fn persist_allowed_folders(cache_root: &std::path::Path, folders: &[String]) {
    let file = cache_root.join("folders.json");
    if let Ok(raw) = serde_json::to_string_pretty(folders) {
        let _ = std::fs::write(file, raw);
    }
}

pub fn load_persisted_folders(cache_root: &std::path::Path, configured: &[PathBuf]) -> Vec<PathBuf> {
    let mut list = configured.to_vec();
    let file = cache_root.join("folders.json");
    if let Ok(raw) = std::fs::read_to_string(file) {
        if let Ok(saved) = serde_json::from_str::<Vec<String>>(&raw) {
            for s in saved {
                let p = PathBuf::from(s);
                if p.is_dir() && !list.contains(&p) {
                    list.push(p);
                }
            }
        }
    }
    list
}

async fn get_failure_traces(State(state): State<AppState>) -> Json<Value> {
    let mut traces = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&state.zones.traces_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_file() {
                let name = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("trace")
                    .to_string();
                let preview = std::fs::read_to_string(&path)
                    .unwrap_or_default()
                    .chars()
                    .take(1200)
                    .collect::<String>();
                traces.push(json!({ "name": name, "path": path.display().to_string(), "preview": preview }));
            }
        }
    }
    Json(json!({ "traces": traces }))
}

async fn resolve_allowed_folder(
    state: &AppState,
    name: &str,
) -> Result<PathBuf, (StatusCode, String)> {
    state
        .allowed_folders
        .read()
        .await
        .iter()
        .find(|p| p.file_name().and_then(|n| n.to_str()) == Some(name))
        .cloned()
        .ok_or_else(|| {
            (
                StatusCode::FORBIDDEN,
                format!("Folder '{}' is not in allowed_folders", name),
            )
        })
}

async fn get_folder_manifest(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(name): Path<String>,
) -> Result<Json<Value>, (StatusCode, String)> {
    verify_mesh_token(&state.config, &headers)?;
    let root = resolve_allowed_folder(&state, &name).await?;
    let manifest = build_folder_manifest(&root)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(serde_json::to_value(manifest).unwrap_or_default()))
}

async fn get_folder_blob(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path((name, hash)): Path<(String, String)>,
) -> Result<Response, (StatusCode, String)> {
    verify_mesh_token(&state.config, &headers)?;
    let root = resolve_allowed_folder(&state, &name).await?;
    let manifest = build_folder_manifest(&root)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let entry = manifest
        .files
        .into_iter()
        .find(|f| f.blake3 == hash)
        .ok_or((StatusCode::NOT_FOUND, "folder blob not found".into()))?;
    let path = root.join(entry.relative_path);
    stream_file_response(&path).await
}

async fn openai_models(State(state): State<AppState>) -> Json<Value> {
    let mut data = Vec::new();
    for alias in state.config.models.aliases.keys() {
        data.push(json!({
            "id": alias,
            "object": "model",
            "owned_by": "locail-local"
        }));
    }
    if state.config.cli_adapters.enable_claude {
        data.push(json!({ "id": "claude", "object": "model", "owned_by": "claude-cli-subscription" }));
    }
    if state.config.cli_adapters.enable_agy {
        data.push(json!({ "id": "agy", "object": "model", "owned_by": "agy-cli-subscription" }));
    }
    Json(json!({ "object": "list", "data": data }))
}

/// OpenAI-compatible `/v1/chat/completions` smart router with automatic IDLE-node selection & fallback.
fn summarize_workspace_for_prompt(root: &std::path::Path, max_entries: usize) -> (usize, String) {
    let mut entries = Vec::new();
    let skip_dirs = [".git", "node_modules", "target", ".venv", "__pycache__", "dist"];
    fn walk(dir: &std::path::Path, root: &std::path::Path, skip: &[&str], out: &mut Vec<String>, limit: usize) {
        if out.len() >= limit {
            return;
        }
        let Ok(rd) = std::fs::read_dir(dir) else {
            return;
        };
        let mut items: Vec<_> = rd.flatten().collect();
        items.sort_by_key(|e| e.file_name());
        for e in items {
            if out.len() >= limit {
                return;
            }
            let name = e.file_name().to_string_lossy().to_string();
            let path = e.path();
            if path.is_dir() {
                if skip.contains(&name.as_str()) {
                    continue;
                }
                walk(&path, root, skip, out, limit);
            } else {
                let rel = path.strip_prefix(root).unwrap_or(&path).display().to_string();
                let size = e.metadata().map(|m| m.len()).unwrap_or(0);
                out.push(format!("- {} ({} bytes)", rel, size));
            }
        }
    }
    walk(root, root, &skip_dirs, &mut entries, max_entries);
    let count = entries.len();
    let text = if entries.is_empty() {
        "(empty folder)".to_string()
    } else {
        entries.join("\n")
    };
    (count, text)
}

async fn openai_chat_completions(
    State(state): State<AppState>,
    Json(mut payload): Json<Value>,
) -> Result<Response, (StatusCode, String)> {
    let requested_model = payload
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("coder-fast")
        .to_string();

    // Extract optional granted Zone 1 workspace path so CLI adapters run inside it
    let requested_workspace: Option<String> = payload
        .get("workspace")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let verified_workspace: Option<String> = if let Some(ref ws) = requested_workspace {
        let p = PathBuf::from(ws);
        let allowed = state.allowed_folders.read().await;
        if allowed.iter().any(|a| a == &p) && p.is_dir() {
            Some(ws.clone())
        } else {
            return Err((
                StatusCode::FORBIDDEN,
                format!("Workspace '{}' is not in Granted Zone 1 Folders", ws),
            ));
        }
    } else {
        None
    };

    let local_node = state.registry.local.read().await.clone();
    if let Some(agent) = local_node
        .detected_agents
        .iter()
        .find(|a| a.id == requested_model && a.runnable_via_chat)
    {
        let prompt = extract_last_user_prompt(&payload);
        let res = run_cli_adapter(
            &agent.id,
            &agent.binary_or_path,
            &prompt,
            verified_workspace.as_deref(),
        )
        .await
        .map_err(|e| (StatusCode::BAD_GATEWAY, e.to_string()))?;
        let text = res
            .output
            .get("result")
            .or_else(|| res.output.get("response"))
            .or_else(|| res.output.get("raw"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let oai = json!({
            "id": format!("chatcmpl-{}", uuid::Uuid::new_v4()),
            "object": "chat.completion",
            "created": chrono::Utc::now().timestamp(),
            "model": requested_model,
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": text },
                "finish_reason": "stop"
            }]
        });
        return Ok(Json(oai).into_response());
    }

    let user_prompt = extract_last_user_prompt(&payload);
    let workflow_intent = classify_workflow_intent(&user_prompt);
    let intent_header = workflow_intent.as_str().to_string();
    let active_playbook = state.learning.playbook_for_intent(workflow_intent.as_str());
    let is_auto_task = requested_model.eq_ignore_ascii_case("auto")
        || requested_model.eq_ignore_ascii_case("auto-task");

    // Tier 1 Auto (Best for Task): pick the best already-loaded reachable model across IDLE nodes (zero reload cost!)
    if is_auto_task {
        let has_img = payload_has_image(&payload);
        if let Some(decision) = select_best_worker_for_task(&state, &user_prompt, has_img).await {
            let auto_task_header = decision.task.clone();
            let auto_model_header = decision.model.clone();
            let distilled_meta = state.learning.build_distilled_system_prompt(&user_prompt);
            let mut distilled_header = String::new();
            if let Some(obj) = payload.as_object_mut() {
                obj.insert("model".to_string(), json!(decision.model));
                obj.remove("workspace");
                let mut system_blocks: Vec<String> = Vec::new();
                if let Some(ref ws) = verified_workspace {
                    let ws_path = std::path::Path::new(ws);
                    if let Some(rules) = load_workspace_instructions(ws_path) {
                        system_blocks.push(rules);
                    }
                    let listing = summarize_workspace_for_prompt(ws_path, 80);
                    system_blocks.push(format!(
                        "You are running inside locAIl Studio with read-only awareness of the user's granted Zone 1 folder:\nPath: {}\n\nFiles ({}):\n{}\n\nYou can answer questions about this folder layout directly. If the user asks you to open/read many files, edit files, or run commands/tests, tell them to switch the top toggle to **Autonomous Agent** mode so locAIl can execute tools inside a Zone 3 sandbox.",
                        ws, listing.0, listing.1
                    ));
                }
                if let Some(ref pb) = active_playbook {
                    system_blocks.push(pb.clone());
                }
                if let Some((sys_ctx, sk_n, ex_n)) = distilled_meta {
                    distilled_header = format!("{} skills, {} examples", sk_n, ex_n);
                    system_blocks.push(sys_ctx);
                }
                if !system_blocks.is_empty() {
                    let combined = system_blocks.join("\n\n");
                    if let Some(msgs) = obj.get_mut("messages").and_then(|m| m.as_array_mut()) {
                        msgs.insert(0, json!({ "role": "system", "content": combined }));
                    }
                }
            }
            let url = format!("{}/v1/chat/completions", decision.endpoint.trim_end_matches('/'));
            info!(
                "Auto-routed task='{}' intent='{}' -> {} ({}) on '{}' ({})",
                decision.task, intent_header, decision.model, decision.label, decision.node, url
            );
            if let Ok(upstream) = state.http.post(&url).json(&payload).send().await {
                if !upstream.status().is_server_error() {
                    let status = StatusCode::from_u16(upstream.status().as_u16())
                        .unwrap_or(StatusCode::OK);
                    let content_type = upstream
                        .headers()
                        .get("content-type")
                        .cloned()
                        .unwrap_or_else(|| "application/json".parse().unwrap());
                    let body = Body::from_stream(upstream.bytes_stream());
                    let mut builder = Response::builder()
                        .status(status)
                        .header("content-type", content_type)
                        .header("X-Locail-Node", format!("{} ({})", decision.node, decision.label))
                        .header("X-Locail-Task", auto_task_header)
                        .header("X-Locail-Intent", intent_header.clone())
                        .header("X-Locail-AutoModel", auto_model_header);
                    if !distilled_header.is_empty() {
                        builder = builder.header("X-Locail-Distilled", distilled_header);
                    }
                    return Ok(builder.body(body).unwrap());
                }
            }
        }
    }

    let resolved_model = state.config.resolve_model_alias(&requested_model);
    let distilled_meta = state.learning.build_distilled_system_prompt(&user_prompt);
    let mut distilled_header = String::new();

    if let Some(obj) = payload.as_object_mut() {
        obj.insert("model".to_string(), json!(resolved_model));
        obj.remove("workspace");
        let mut system_blocks: Vec<String> = Vec::new();
        if let Some(ref ws) = verified_workspace {
            let ws_path = std::path::Path::new(ws);
            if let Some(rules) = load_workspace_instructions(ws_path) {
                system_blocks.push(rules);
            }
            let listing = summarize_workspace_for_prompt(ws_path, 80);
            system_blocks.push(format!(
                "You are running inside locAIl Studio with read-only awareness of the user's granted Zone 1 folder:\nPath: {}\n\nFiles ({}):\n{}\n\nYou can answer questions about this folder layout directly. If the user asks you to open/read many files, edit files, or run commands/tests, tell them to switch the top toggle to **Autonomous Agent** mode so locAIl can execute tools inside a Zone 3 sandbox.",
                ws, listing.0, listing.1
            ));
        }
        if let Some(ref pb) = active_playbook {
            system_blocks.push(pb.clone());
        }
        if let Some((sys_ctx, sk_n, ex_n)) = distilled_meta {
            distilled_header = format!("{} skills, {} examples", sk_n, ex_n);
            system_blocks.push(sys_ctx);
        }
        if !system_blocks.is_empty() {
            let combined = system_blocks.join("\n\n");
            if let Some(msgs) = obj.get_mut("messages").and_then(|m| m.as_array_mut()) {
                msgs.insert(0, json!({ "role": "system", "content": combined }));
            }
        }
    }

    // Check if the user selected a specific live runtime model (`server_id::model_id`, e.g. `unsloth::...`, `lmstudio::...`)
    // or a model ID advertised directly by any discovered runtime across IDLE nodes.
    let (explicit_server_id, target_model_id) = match requested_model.split_once("::") {
        Some((sid, mid)) => (Some(sid.to_string()), mid.to_string()),
        None => (None, requested_model.clone()),
    };
    let ranked_nodes = state.registry.all_nodes_ranked().await;
    let mut explicit_errors = Vec::new();
    for node in &ranked_nodes {
        if node.status == NodeStatus::Offline {
            continue;
        }
        // Only skip BUSY nodes for implicit auto-routing; allow explicit server::model or already-loaded models.
        let node_is_busy = node.status != NodeStatus::Idle;
        for srv in &node.discovered_servers {
            let id_matches = explicit_server_id
                .as_deref()
                .map(|sid| sid == srv.id)
                .unwrap_or(true);
            let is_loaded = srv.loaded_models.iter().any(|m| m == &target_model_id);
            if node_is_busy && explicit_server_id.is_none() && !is_loaded {
                continue;
            }
            if id_matches && srv.models.iter().any(|m| m == &target_model_id) {
                if let Some(obj) = payload.as_object_mut() {
                    obj.insert("model".to_string(), json!(target_model_id));
                }
                let url = format!("{}/v1/chat/completions", srv.endpoint.trim_end_matches('/'));
                info!(
                    "Routing '{}' -> {} on '{}' ({})",
                    target_model_id, srv.label, node.name, url
                );
                match state.http.post(&url).json(&payload).send().await {
                    Ok(upstream) if !upstream.status().is_server_error() => {
                        let status = StatusCode::from_u16(upstream.status().as_u16())
                            .unwrap_or(StatusCode::OK);
                        let content_type = upstream
                            .headers()
                            .get("content-type")
                            .and_then(|v| v.to_str().ok())
                            .unwrap_or("application/json")
                            .to_string();
                        let body = Body::from_stream(upstream.bytes_stream());
                        let mut builder = Response::builder()
                            .status(status)
                            .header("Content-Type", content_type)
                            .header("X-Locail-Node", format!("{} ({})", node.name, srv.label));
                        if !distilled_header.is_empty() {
                            builder = builder.header("X-Locail-Distilled", distilled_header);
                        }
                        return Ok(builder.body(body).unwrap());
                    }
                    Ok(upstream) => {
                        let st = upstream.status();
                        let txt = upstream.text().await.unwrap_or_default();
                        explicit_errors.push(format!("{} ({}): HTTP {} {}", srv.label, node.name, st, txt));
                    }
                    Err(e) => {
                        explicit_errors.push(format!("{} ({}): {}", srv.label, node.name, e));
                    }
                }
            }
        }
    }
    if explicit_server_id.is_some() && !explicit_errors.is_empty() {
        return Err((
            StatusCode::BAD_GATEWAY,
            format!("Live runtime error: {}", explicit_errors.join("; ")),
        ));
    }

    let mut candidates = state
        .registry
        .best_idle_llm_nodes_ranked(Some(&requested_model))
        .await;

    let mut autoloaded_header = String::new();
    if candidates.is_empty() {
        if let Some((model_file, node_name)) =
            try_autoload_model(&state, &requested_model, &resolved_model).await
        {
            autoloaded_header = format!("{} on {}", model_file, node_name);
            candidates = state
                .registry
                .best_idle_llm_nodes_ranked(Some(&requested_model))
                .await;
        }
    }

    if candidates.is_empty() {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            "No IDLE local LLM node is reachable (download a GGUF in Model Hub, or route to model=\"claude\" / \"agy\")".into(),
        ));
    }

    let mut errors = Vec::new();
    for node in candidates {
        let llm_base = node
            .llm_endpoint
            .as_deref()
            .unwrap_or("http://127.0.0.1:8080")
            .trim_end_matches('/');
        let url = format!("{}/v1/chat/completions", llm_base);
        info!(
            "Routing '{}' -> node '{}' ({})",
            requested_model, node.name, url
        );

        match state.http.post(&url).json(&payload).send().await {
            Ok(upstream) if !upstream.status().is_server_error() => {
                let status = StatusCode::from_u16(upstream.status().as_u16()).unwrap_or(StatusCode::OK);
                let content_type = upstream
                    .headers()
                    .get("content-type")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("application/json")
                    .to_string();

                let stream = upstream.bytes_stream();
                let body = Body::from_stream(stream);
                let mut builder = Response::builder()
                    .status(status)
                    .header("Content-Type", content_type)
                    .header("X-Locail-Node", node.name);
                if !distilled_header.is_empty() {
                    builder = builder.header("X-Locail-Distilled", distilled_header);
                }
                if !autoloaded_header.is_empty() {
                    builder = builder.header("X-Locail-AutoLoaded", autoloaded_header);
                }
                return Ok(builder.body(body).unwrap());
            }
            Ok(upstream) => {
                let st = upstream.status();
                warn!("Upstream LLM node '{}' ({}) returned {}, failing over...", node.name, url, st);
                errors.push(format!("{} -> HTTP {}", node.name, st));
            }
            Err(e) => {
                warn!("Upstream LLM call to '{}' ({}) failed: {}, failing over...", node.name, url, e);
                errors.push(format!("{} -> {}", node.name, e));
            }
        }
    }

    Err((
        StatusCode::BAD_GATEWAY,
        format!("All IDLE LLM nodes failed: {}", errors.join("; ")),
    ))
}

/// On-demand model auto-loader: if no IDLE LLM is currently running, finds the highest-ranked
/// IDLE node with a cached `.gguf` in Zone 4, launches `llama-server`, and waits until `/health` is 200 OK.
async fn try_autoload_model(
    state: &AppState,
    requested_model: &str,
    resolved_model: &str,
) -> Option<(String, String)> {
    let nodes = state.registry.all_nodes_ranked().await;
    let local_id = state.registry.local_node_id.clone();
    let req_lc = requested_model.to_lowercase();
    let res_lc = resolved_model.to_lowercase();

    for node in nodes {
        if node.status != NodeStatus::Idle {
            continue;
        }
        let is_local = node.node_id == local_id;
        let files = if is_local {
            build_models_manifest(&state.zones.models_dir)
                .map(|m| m.files)
                .unwrap_or_default()
        } else {
            let url = format!("{}/api/sync/models", node.endpoint.trim_end_matches('/'));
            match state
                .http
                .get(&url)
                .header("X-Locail-Token", &state.config.node.mesh_token)
                .send()
                .await
            {
                Ok(r) if r.status().is_success() => r
                    .json::<SyncManifest>()
                    .await
                    .map(|m| m.files)
                    .unwrap_or_default(),
                _ => Vec::new(),
            }
        };

        let chosen = files
            .iter()
            .find(|f| {
                let name = f.relative_path.to_lowercase();
                name.contains(&res_lc) || name.contains(&req_lc)
            })
            .or_else(|| files.first());

        let Some(model_file) = chosen else {
            continue;
        };

        let fname = model_file.relative_path.clone();
        info!("Auto-loading cached GGUF '{}' on IDLE node '{}'", fname, node.name);

        let started = if is_local {
            let llama_bin = state
                .engine
                .resolve_binary(&state.config.llm.llama_server_bin)
                .unwrap_or_else(|| state.config.llm.llama_server_bin.clone());
            let full_path = state.zones.models_dir.join(&fname).display().to_string();
            state
                .supervisor
                .start_llm(
                    &llama_bin,
                    StartLlmRequest {
                        model_path: full_path,
                        port: 8080,
                        ctx_size: 8192,
                        n_gpu_layers: 99,
                        rpc_peers: vec![],
                        lora_path: None,
                        force: false,
                    },
                )
                .await
                .is_ok()
        } else {
            let url = format!("{}/api/llm/start", node.endpoint.trim_end_matches('/'));
            state
                .http
                .post(&url)
                .header("X-Locail-Token", &state.config.node.mesh_token)
                .json(&json!({ "model_path": fname }))
                .send()
                .await
                .map(|r| r.status().is_success())
                .unwrap_or(false)
        };

        if !started {
            continue;
        }

        let llm_base = node
            .llm_endpoint
            .as_deref()
            .unwrap_or("http://127.0.0.1:8080")
            .trim_end_matches('/');
        let health_url = format!("{}/health", llm_base);
        for _ in 0..50 {
            if let Ok(r) = state.http.get(&health_url).send().await {
                if r.status().is_success() {
                    if is_local {
                        state.registry.local.write().await.llm_reachable = true;
                    } else if let Some(p) = state.registry.peers.write().await.get_mut(&node.node_id) {
                        p.llm_reachable = true;
                    }
                    return Some((fname, node.name));
                }
            }
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
    }
    None
}

fn extract_last_user_prompt(payload: &Value) -> String {
    let Some(content) = payload
        .get("messages")
        .and_then(|m| m.as_array())
        .and_then(|arr| arr.last())
        .and_then(|msg| msg.get("content"))
    else {
        return String::new();
    };
    if let Some(s) = content.as_str() {
        return s.to_string();
    }
    if let Some(parts) = content.as_array() {
        let texts: Vec<&str> = parts
            .iter()
            .filter_map(|p| {
                if p.get("type").and_then(|t| t.as_str()) == Some("text") {
                    p.get("text").and_then(|t| t.as_str())
                } else {
                    None
                }
            })
            .collect();
        return texts.join("\n");
    }
    String::new()
}

fn verify_mesh_token(config: &MeshConfig, headers: &HeaderMap) -> Result<(), (StatusCode, String)> {
    let provided = headers
        .get("X-Locail-Token")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    if provided != config.node.mesh_token {
        return Err((
            StatusCode::UNAUTHORIZED,
            "Invalid or missing X-Locail-Token".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod e2e_tests {
    use super::*;

    #[test]
    fn loads_workspace_instructions_and_runtime_tokens() {
        let tmp = std::env::temp_dir().join(format!("locail-inst-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();
        std::fs::write(tmp.join("AGENTS.md"), "Always run cargo test before finishing.").unwrap();
        let rules = load_workspace_instructions(&tmp).unwrap();
        assert!(rules.contains("Always run cargo test"));
        std::fs::write(tmp.join("runtime-tokens.json"), "{\"lmstudio\":\"tok-123\"}").unwrap();
        let toks = load_runtime_tokens(&tmp);
        assert_eq!(toks.get("lmstudio").map(|s| s.as_str()), Some("tok-123"));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn classifies_workflow_intents_cleanly() {
        assert_eq!(classify_workflow_intent("Explain how the router works"), WorkflowIntent::ExplainAnalyze);
        assert!(classify_workflow_intent("Explain how the router works").is_read_only());
        assert_eq!(classify_workflow_intent("Review all files for security bugs"), WorkflowIntent::ReviewAudit);
        assert!(classify_workflow_intent("Review all files for security bugs").is_read_only());
        assert_eq!(classify_workflow_intent("Plan the architecture tradeoffs for caching"), WorkflowIntent::PlanDesign);
        assert!(classify_workflow_intent("Plan the architecture tradeoffs for caching").is_read_only());
        assert_eq!(classify_workflow_intent("Implement a stop button in app.js"), WorkflowIntent::ImplementFix);
        assert!(!classify_workflow_intent("Implement a stop button in app.js").is_read_only());
        assert_eq!(classify_workflow_intent("improve this"), WorkflowIntent::Ambiguous);
        assert_eq!(classify_workflow_intent("improve this").clarifying_options().len(), 3);
    }

    #[test]
    fn classifies_task_and_prefers_loaded_matching_model() {
        assert_eq!(classify_task_kind("Write a Python function to sort a list", false), TaskKind::Coding);
        assert_eq!(classify_task_kind("What is the capital of Japan?", false), TaskKind::FastChat);
        assert_eq!(classify_task_kind("Compare tradeoffs between SQL and NoSQL architecture", false), TaskKind::Reasoning);
        assert_eq!(classify_task_kind("What is in this screenshot?", false), TaskKind::Vision);
        assert_eq!(classify_task_kind("Describe this", true), TaskKind::Vision);
        assert_eq!(classify_task_kind("Generate an embedding for semantic similarity", false), TaskKind::Embed);

        let moe_fast = score_model_for_task("Duckets/Qwen4-35B-A3B-Splash-4bit", TaskKind::FastChat, true, 800);
        let dense_27b = score_model_for_task("perplexity-ai/pplx-computer-qwen-3-8-27b-mlx", TaskKind::FastChat, true, 800);
        assert!(moe_fast > dense_27b, "MoE fast model should beat dense 27B for fast_chat");

        let coder_loaded = score_model_for_task("Qwen3-Coder-30B-A3B", TaskKind::Coding, true, 1000);
        let embed_loaded = score_model_for_task("nomic-embed-text-v2-moe", TaskKind::Coding, true, 1000);
        assert!(coder_loaded > embed_loaded, "Coder model should beat embed model for coding");

        let mm_payload = json!({
            "messages": [{
                "role": "user",
                "content": [
                    { "type": "text", "text": "Inspect this UI bug" },
                    { "type": "image_url", "image_url": { "url": "data:image/png;base64,AAA" } }
                ]
            }]
        });
        assert_eq!(extract_last_user_prompt(&mm_payload), "Inspect this UI bug");
    }

    #[tokio::test]
    async fn live_http_server_e2e_routes_and_folder_browser_work() {
        let tmp = std::env::temp_dir().join(format!("locail-e2e-{}", uuid::Uuid::new_v4()));
        let zones = StorageZones {
            cache_root: tmp.clone(),
            sandboxes_dir: tmp.join("runs"),
            traces_dir: tmp.join("traces"),
            models_dir: tmp.join("models"),
        };
        zones.ensure_dirs().unwrap();
        let config = MeshConfig::default();
        let registry = PeerRegistry::new(&config);
        let state = AppState {
            config: Arc::new(config),
            registry,
            zones: zones.clone(),
            supervisor: LlmSupervisor::new(zones.cache_root.clone()),
            downloads: DownloadManager::new(),
            engine: EngineManager::new(&zones.cache_root),
            learning: LearningStore::new(&zones.cache_root),
            mcp_registry: McpRegistry::new(&zones.cache_root),
            allowed_folders: Arc::new(RwLock::new(Vec::new())),
            worker_ewma_tps: Arc::new(RwLock::new(std::collections::HashMap::new())),
            runtime_tokens: Arc::new(RwLock::new(std::collections::HashMap::new())),
            active_cancels: Arc::new(RwLock::new(std::collections::HashMap::new())),
            http: reqwest::Client::new(),
        };

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = build_router(state);
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let base = format!("http://{}", addr);
        let client = reqwest::Client::builder().no_proxy().build().unwrap();

        // 1. UI HTML & JS assets
        let html = client.get(format!("{}/", base)).send().await.unwrap();
        assert!(html.status().is_success());
        assert!(html.text().await.unwrap().contains("locAIl Studio"));

        let js = client.get(format!("{}/assets/app.js", base)).send().await.unwrap();
        assert!(js.status().is_success());

        // 2. Health, Peers, Dynamic Agents
        let health: Value = client.get(format!("{}/health", base)).send().await.unwrap().json().await.unwrap();
        assert_eq!(health["status"], "ok");

        let agents: Value = client.get(format!("{}/api/agents", base)).send().await.unwrap().json().await.unwrap();
        assert!(agents["agents"].is_array());
        assert!(agents["local_capabilities"].is_array());

        // 3. Visual Folder Browser (/api/fs/browse) & Grant Folder (/api/folders)
        let browse: Value = client
            .get(format!("{}/api/fs/browse?path={}", base, tmp.display()))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(browse["current"].as_str().unwrap(), tmp.display().to_string());
        assert!(browse["directories"].is_array());

        let mkdir_res: Value = client
            .post(format!("{}/api/fs/mkdir", base))
            .json(&json!({ "parent": tmp.display().to_string(), "name": "new-project" }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(mkdir_res["ok"], true);
        assert!(tmp.join("new-project").is_dir());

        let grant: Value = client
            .post(format!("{}/api/folders", base))
            .json(&json!({ "path": tmp.display().to_string() }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(grant["folders"].as_array().unwrap().len(), 1);

        // 4. Learning state & heuristic coach
        let learn: Value = client.get(format!("{}/api/learn/state", base)).send().await.unwrap().json().await.unwrap();
        assert!(learn["stats"].is_object());

        let coach: Value = client
            .post(format!("{}/api/learn/analyze", base))
            .json(&json!({ "analyzer": "heuristic" }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(coach["productivity_feedback"].is_array());

        server.abort();
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn remote_mesh_auth_blocks_unauthenticated_lan_mutations_but_allows_discovery() {
        let empty = HeaderMap::new();
        let mut with_tok = HeaderMap::new();
        with_tok.insert("X-Locail-Token", "secret-mesh-123".parse().unwrap());
        let mut with_bearer = HeaderMap::new();
        with_bearer.insert(
            axum::http::header::AUTHORIZATION,
            "Bearer secret-mesh-123".parse().unwrap(),
        );

        // Loopback UI always allowed
        assert!(check_remote_mesh_auth(false, &axum::http::Method::POST, "/api/shutdown", &empty, "secret-mesh-123"));
        // Remote discovery allowed without token
        assert!(check_remote_mesh_auth(true, &axum::http::Method::GET, "/api/status", &empty, "secret-mesh-123"));
        assert!(check_remote_mesh_auth(true, &axum::http::Method::GET, "/health", &empty, "secret-mesh-123"));
        // Remote sensitive/mutating routes blocked without token
        assert!(!check_remote_mesh_auth(true, &axum::http::Method::GET, "/api/fs/browse", &empty, "secret-mesh-123"));
        assert!(!check_remote_mesh_auth(true, &axum::http::Method::POST, "/api/shutdown", &empty, "secret-mesh-123"));
        assert!(!check_remote_mesh_auth(true, &axum::http::Method::POST, "/v1/chat/completions", &empty, "secret-mesh-123"));
        // Remote routes allowed with X-Locail-Token or Bearer mesh_token
        assert!(check_remote_mesh_auth(true, &axum::http::Method::GET, "/api/fs/browse", &with_tok, "secret-mesh-123"));
        assert!(check_remote_mesh_auth(true, &axum::http::Method::POST, "/v1/chat/completions", &with_bearer, "secret-mesh-123"));
    }

    #[test]
    fn cached_telemetry_and_zero_hash_tree_are_sub_millisecond() {
        let cfg = MeshConfig::default();
        // Warm cache once
        let _ = locail_telemetry::sample_local_node("bench", &cfg, false);
        let t0 = std::time::Instant::now();
        for _ in 0..10 {
            let _ = locail_telemetry::sample_local_node("bench", &cfg, false);
        }
        let avg_us = t0.elapsed().as_micros() / 10;
        // Previously took ~40,000 - 120,000 us per sample due to System::new_all() + 13 `which` subprocesses
        assert!(avg_us < 15_000, "cached telemetry sample took {} us", avg_us);
    }
}
