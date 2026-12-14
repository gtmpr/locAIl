use locail_core::{MeshConfig, NodeInfo, StorageZones};
use locail_sandbox::{gc_audit, gc_sweep, run_ephemeral, EphemeralRunRequest};
use locail_sync::build_models_manifest;
use locail_telemetry::PeerRegistry;
use anyhow::Result;
use axum::body::Body;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::sync::Arc;
use tokio::process::Command;
use tower_http::cors::CorsLayer;
use tracing::{info, warn};

const DASHBOARD_HTML: &str = include_str!("dashboard.html");

#[derive(Clone)]
pub struct AppState {
    pub config: Arc<MeshConfig>,
    pub registry: PeerRegistry,
    pub zones: StorageZones,
    pub http: reqwest::Client,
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

pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/", get(serve_dashboard))
        .route("/health", get(health))
        .route("/api/status", get(local_status))
        .route("/api/peers", get(all_peers))
        .route("/api/gc", get(get_gc_audit))
        .route("/api/gc/sweep", post(post_gc_sweep))
        .route("/api/exec", post(post_ephemeral_exec))
        .route("/api/delegate/claude", post(post_delegate_claude))
        .route("/api/delegate/agy", post(post_delegate_agy))
        .route("/api/sync/models", get(get_models_manifest))
        .route("/api/sync/blob/models/:hash", get(get_model_blob))
        .route("/v1/models", get(openai_models))
        .route("/v1/chat/completions", post(openai_chat_completions))
        .layer(CorsLayer::permissive())
        .with_state(state)
}

async fn serve_dashboard() -> Html<&'static str> {
    Html(DASHBOARD_HTML)
}

async fn health() -> impl IntoResponse {
    Json(json!({ "status": "ok" }))
}

async fn local_status(State(state): State<AppState>) -> Json<NodeInfo> {
    Json(state.registry.local.read().await.clone())
}

async fn all_peers(State(state): State<AppState>) -> Json<Vec<NodeInfo>> {
    Json(state.registry.all_nodes_ranked().await)
}

async fn get_gc_audit(State(state): State<AppState>) -> Result<Json<Value>, (StatusCode, String)> {
    let report = gc_audit(&state.zones).map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(serde_json::to_value(report).unwrap_or_default()))
}

async fn post_gc_sweep(
    State(state): State<AppState>,
    Json(req): Json<SweepRequest>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let report = gc_sweep(
        &state.zones,
        state.config.storage.failed_trace_ttl_hours,
        req.sweep_models,
        state.config.storage.max_model_cache_gb,
    )
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(serde_json::to_value(report).unwrap_or_default()))
}

async fn post_ephemeral_exec(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<EphemeralRunRequest>,
) -> Result<Json<Value>, (StatusCode, String)> {
    verify_mesh_token(&state.config, &headers)?;
    let res = run_ephemeral(&state.zones, &req)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(serde_json::to_value(res).unwrap_or_default()))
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
    let out = cmd.output().await?;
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

async fn get_models_manifest(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Value>, (StatusCode, String)> {
    verify_mesh_token(&state.config, &headers)?;
    let manifest = build_models_manifest(&state.zones.models_dir)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(serde_json::to_value(manifest).unwrap_or_default()))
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
    let data = tokio::fs::read(&path)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Response::builder()
        .status(StatusCode::OK)
        .header("Content-Type", "application/octet-stream")
        .body(Body::from(data))
        .unwrap())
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
async fn openai_chat_completions(
    State(state): State<AppState>,
    Json(mut payload): Json<Value>,
) -> Result<Response, (StatusCode, String)> {
    let requested_model = payload
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("coder-fast")
        .to_string();

    // Direct CLI adapter routing if explicitly requested as model = "claude" or "agy"
    if requested_model == "claude" || requested_model == "agy" {
        let prompt = extract_last_user_prompt(&payload);
        let bin = if requested_model == "claude" {
            &state.config.cli_adapters.claude_bin
        } else {
            &state.config.cli_adapters.agy_bin
        };
        let res = run_cli_adapter(&requested_model, bin, &prompt, None)
            .await
            .map_err(|e| (StatusCode::BAD_GATEWAY, e.to_string()))?;
        let text = res
            .output
            .get("result")
            .or_else(|| res.output.get("response"))
            .and_then(|v| v.as_str())
            .unwrap_or_else(|| "")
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

    // Find best IDLE node (4090 -> 3090 -> M4 Pro -> any idle peer)
    let resolved_model = state.config.resolve_model_alias(&requested_model);
    if let Some(obj) = payload.as_object_mut() {
        obj.insert("model".to_string(), json!(resolved_model));
    }

    let target = state
        .registry
        .best_idle_llm_node(Some(&requested_model))
        .await
        .or(state.registry.best_idle_llm_node(None).await);

    let Some(node) = target else {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            "No IDLE local LLM node is reachable (start llama-server on an idle node, or route to model=\"claude\" / \"agy\")".into(),
        ));
    };

    let llm_base = node
        .llm_endpoint
        .as_deref()
        .unwrap_or("http://127.0.0.1:8080")
        .trim_end_matches('/');
    let url = format!("{}/v1/chat/completions", llm_base);
    info!("Routing '{}' -> node '{}' ({})", requested_model, node.name, url);

    let upstream = state
        .http
        .post(&url)
        .json(&payload)
        .send()
        .await
        .map_err(|e| {
            warn!("Upstream LLM call to {} failed: {}", url, e);
            (StatusCode::BAD_GATEWAY, e.to_string())
        })?;

    let status = StatusCode::from_u16(upstream.status().as_u16()).unwrap_or(StatusCode::OK);
    let content_type = upstream
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/json")
        .to_string();

    let stream = upstream.bytes_stream();
    let body = Body::from_stream(stream);
    Ok(Response::builder()
        .status(status)
        .header("Content-Type", content_type)
        .header("X-Locail-Node", node.name)
        .body(body)
        .unwrap())
}

fn extract_last_user_prompt(payload: &Value) -> String {
    payload
        .get("messages")
        .and_then(|m| m.as_array())
        .and_then(|arr| arr.last())
        .and_then(|msg| msg.get("content"))
        .and_then(|c| c.as_str())
        .unwrap_or("")
        .to_string()
}

fn verify_mesh_token(config: &MeshConfig, headers: &HeaderMap) -> Result<(), (StatusCode, String)> {
    let provided = headers
        .get("X-Locail-Token")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    if provided != config.node.mesh_token {
        return Err((StatusCode::UNAUTHORIZED, "Invalid or missing X-Locail-Token".into()));
    }
    Ok(())
}
