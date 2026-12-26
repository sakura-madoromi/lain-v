//! Axum loopback HTTP + WebSocket server for Lain-V Observatory.

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::PathBuf;

use axum::body::Body;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Query, State};
use axum::http::{header, HeaderValue, Method, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::{SinkExt, StreamExt};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tokio::task::JoinHandle;
use tower_http::cors::{Any, CorsLayer};

use crate::breakpoints::BreakpointKind;
use crate::history::HistoryFilter;
use crate::probe_bridge::parse_window_response_flexible;
use crate::session::{BackendKind, LoadRequest, ObservatoryHandle};

pub fn build_router(handle: ObservatoryHandle) -> Router {
    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods([
            Method::GET,
            Method::POST,
            Method::PUT,
            Method::DELETE,
            Method::OPTIONS,
        ])
        .allow_headers(Any);

    Router::new()
        .route("/api/health", get(api_health))
        .route("/api/state", get(api_state))
        .route("/api/load", post(api_load))
        .route("/api/control", post(api_control))
        .route("/api/uart", post(api_uart))
        .route("/api/breakpoints", post(api_breakpoints))
        .route("/api/history", get(api_history))
        .route("/api/checkpoints/save", post(api_checkpoint_save))
        .route("/api/checkpoints/restore", post(api_checkpoint_restore))
        .route("/api/probe", post(api_probe))
        .route("/api/probe/dla", post(api_probe_dla))
        .route("/api/probe/attn_slice", post(api_probe_attn_slice))
        .route("/api/apply_intervention", post(api_apply_intervention))
        .route("/ws/events", get(ws_events))
        .layer(cors)
        .with_state(handle)
}

/// Binds an Axum loopback HTTP/WS server on `127.0.0.1:<port>` (pass `port = 0` for ephemeral).
pub async fn start_server(
    repo_root: PathBuf,
    port: u16,
) -> anyhow::Result<(SocketAddr, JoinHandle<()>)> {
    let handle = ObservatoryHandle::new(repo_root);
    let router = build_router(handle);
    let addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port);
    let listener = TcpListener::bind(addr).await?;
    let bound_addr = listener.local_addr()?;

    let task = tokio::spawn(async move {
        if let Err(e) = axum::serve(listener, router).await {
            eprintln!("[lainv-observatory] HTTP server error: {e}");
        }
    });

    Ok((bound_addr, task))
}

fn json_error(status: StatusCode, msg: impl Into<String>) -> Response {
    (status, Json(json!({ "ok": false, "error": msg.into() }))).into_response()
}

fn binary_octet_response(bytes: Vec<u8>) -> Response {
    Response::builder()
        .status(StatusCode::OK)
        .header(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/octet-stream"),
        )
        .body(Body::from(bytes))
        .unwrap_or_else(|e| json_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))
}

// =============================================================================
// GET /api/health
// =============================================================================

async fn api_health(State(handle): State<ObservatoryHandle>) -> impl IntoResponse {
    let probe = handle.probe.status().await;
    let state = handle.state().await;
    Json(json!({
        "ok": true,
        "service": "lainv-observatory",
        "version": env!("CARGO_PKG_VERSION"),
        "loaded": state.loaded,
        "running": state.running,
        "halted": state.halted,
        "backend": state.backend,
        "probe_ready": probe.ready,
        "probe_running": probe.running,
        "probe_error": probe.error,
        "probe_info": probe.info,
        "device": probe.info.as_ref().and_then(|v| v.get("device")).cloned().unwrap_or(Value::Null),
        "precision": probe.info.as_ref().and_then(|v| v.get("precision")).cloned().unwrap_or(Value::Null),
        "ckpt": probe.ckpt_path,
        "presets": state.presets,
        "probe_python": probe.python_path,
        "probe_script": probe.script_path,
        "probe_ckpt": probe.ckpt_path,
        "repo_root": handle.repo_root.display().to_string(),
    }))
}

// =============================================================================
// GET /api/state
// =============================================================================

async fn api_state(State(handle): State<ObservatoryHandle>) -> impl IntoResponse {
    Json(handle.state().await)
}

// =============================================================================
// POST /api/load
// =============================================================================

async fn api_load(
    State(handle): State<ObservatoryHandle>,
    Json(req): Json<LoadRequest>,
) -> Response {
    match handle.load(req).await {
        Ok(state) => (StatusCode::OK, Json(state)).into_response(),
        Err(e) => json_error(StatusCode::BAD_REQUEST, e),
    }
}

// =============================================================================
// POST /api/control
// =============================================================================

#[derive(Debug, Deserialize)]
struct ControlRequest {
    action: String,
    #[serde(default)]
    max_windows: Option<usize>,
    #[serde(default)]
    max_steps: Option<usize>,
    #[serde(default)]
    backend: Option<String>,
}

async fn api_control(
    State(handle): State<ObservatoryHandle>,
    Json(req): Json<ControlRequest>,
) -> Response {
    let action = req.action.to_ascii_lowercase();
    match action.as_str() {
        "step" | "step_window" => match handle.step_once().await {
            Ok(state) => (StatusCode::OK, Json(state)).into_response(),
            Err(e) => json_error(StatusCode::BAD_REQUEST, e),
        },
        "run" | "play" | "resume" | "continue" => {
            let max_w = req.max_windows.unwrap_or(0);
            match handle.start_run(max_w).await {
                Ok(state) => (StatusCode::OK, Json(state)).into_response(),
                Err(e) => json_error(StatusCode::BAD_REQUEST, e),
            }
        }
        "pause" | "stop" => {
            let state = handle.pause().await;
            (StatusCode::OK, Json(state)).into_response()
        }
        "reset" => {
            let prev = {
                let s = handle.session.lock().await;
                s.snapshot()
            };
            let load_req = LoadRequest {
                preset_id: prev.preset_id,
                elf_path: prev.elf_path,
                disk_path: prev.disk_path,
                ram_mb: Some((prev.ram_bytes / (1024 * 1024)).max(1)),
                backend: Some(prev.backend),
                net_http_bind: None,
                auto_step_one: Some(false),
            };
            match handle.load(load_req).await {
                Ok(state) => (StatusCode::OK, Json(state)).into_response(),
                Err(e) => json_error(StatusCode::BAD_REQUEST, e),
            }
        }
        "fast_forward_raw" | "ff_raw" | "fast_raw" => {
            let limit = req.max_steps.or(req.max_windows).unwrap_or(10_000);
            match handle.fast_forward_raw(limit).await {
                Ok((_found, state)) => (StatusCode::OK, Json(state)).into_response(),
                Err(e) => json_error(StatusCode::BAD_REQUEST, e),
            }
        }
        "fast_forward_branch" | "ff_branch" | "fast_branch" => {
            let limit = req.max_steps.or(req.max_windows).unwrap_or(10_000);
            match handle.fast_forward_branch(limit).await {
                Ok((_found, state)) => (StatusCode::OK, Json(state)).into_response(),
                Err(e) => json_error(StatusCode::BAD_REQUEST, e),
            }
        }
        "set_backend" => {
            let Some(b_str) = req.backend.as_deref() else {
                return json_error(StatusCode::BAD_REQUEST, "missing 'backend' field");
            };
            let b = BackendKind::parse(b_str);
            let state = {
                let mut s = handle.session.lock().await;
                s.set_backend(b);
                s.snapshot()
            };
            (StatusCode::OK, Json(state)).into_response()
        }
        "ping_probe" => match handle.probe.ping().await {
            Ok(info) => (StatusCode::OK, Json(json!({ "ok": true, "info": info }))).into_response(),
            Err(e) => json_error(StatusCode::SERVICE_UNAVAILABLE, e),
        },
        other => json_error(
            StatusCode::BAD_REQUEST,
            format!("unknown control action '{other}'"),
        ),
    }
}

// =============================================================================
// POST /api/uart
// =============================================================================

#[derive(Debug, Deserialize)]
struct UartRequest {
    text: String,
    #[serde(default)]
    append_newline: bool,
}

async fn api_uart(
    State(handle): State<ObservatoryHandle>,
    Json(req): Json<UartRequest>,
) -> Response {
    let mut payload = req.text;
    if req.append_newline && !payload.ends_with('\n') {
        payload.push('\n');
    }
    let len = payload.len();
    {
        let s = handle.session.lock().await;
        s.push_uart_rx(&payload);
    }
    (
        StatusCode::OK,
        Json(json!({ "ok": true, "queued_bytes": len })),
    )
        .into_response()
}

// =============================================================================
// POST /api/breakpoints
// =============================================================================

#[derive(Debug, Deserialize)]
struct BreakpointOpRequest {
    action: String,
    #[serde(default)]
    id: Option<u32>,
    #[serde(default)]
    enabled: Option<bool>,
    #[serde(default)]
    kind: Option<BreakpointKind>,
}

async fn api_breakpoints(
    State(handle): State<ObservatoryHandle>,
    Json(req): Json<BreakpointOpRequest>,
) -> Response {
    let mut s = handle.session.lock().await;
    let action = req.action.to_ascii_lowercase();
    match action.as_str() {
        "list" => {
            let bps = s.breakpoints();
            (StatusCode::OK, Json(json!({ "ok": true, "breakpoints": bps }))).into_response()
        }
        "add" => {
            let Some(kind) = req.kind else {
                return json_error(StatusCode::BAD_REQUEST, "missing 'kind' field");
            };
            let bp = s
                .breakpoints_mut()
                .add(kind, req.enabled.unwrap_or(true));
            let bps = s.breakpoints();
            (
                StatusCode::OK,
                Json(json!({ "ok": true, "breakpoint": bp, "breakpoints": bps })),
            )
                .into_response()
        }
        "remove" | "delete" => {
            let Some(id) = req.id else {
                return json_error(StatusCode::BAD_REQUEST, "missing 'id' field");
            };
            let removed = s.breakpoints_mut().remove(id);
            let bps = s.breakpoints();
            (
                StatusCode::OK,
                Json(json!({ "ok": true, "removed": removed, "breakpoints": bps })),
            )
                .into_response()
        }
        "toggle" => {
            let Some(id) = req.id else {
                return json_error(StatusCode::BAD_REQUEST, "missing 'id' field");
            };
            let bp = match req.enabled {
                Some(en) => s.breakpoints_mut().set_enabled(id, en),
                None => s.breakpoints_mut().toggle(id),
            };
            let bps = s.breakpoints();
            (
                StatusCode::OK,
                Json(json!({ "ok": true, "breakpoint": bp, "breakpoints": bps })),
            )
                .into_response()
        }
        "clear" => {
            s.breakpoints_mut().clear();
            (StatusCode::OK, Json(json!({ "ok": true, "breakpoints": [] }))).into_response()
        }
        other => json_error(
            StatusCode::BAD_REQUEST,
            format!("unknown breakpoint action '{other}'"),
        ),
    }
}

// =============================================================================
// GET /api/history
// =============================================================================

#[derive(Debug, Deserialize)]
struct HistoryQuery {
    #[serde(default)]
    filter: Option<String>,
    #[serde(default)]
    offset: Option<usize>,
    #[serde(default)]
    limit: Option<usize>,
    #[serde(default)]
    order: Option<String>,
}

async fn api_history(
    State(handle): State<ObservatoryHandle>,
    Query(q): Query<HistoryQuery>,
) -> impl IntoResponse {
    let filter = q
        .filter
        .as_deref()
        .map(HistoryFilter::parse)
        .unwrap_or(HistoryFilter::All);
    let offset = q.offset.unwrap_or(0);
    let limit = q.limit.unwrap_or(100);
    let newest_first = !matches!(q.order.as_deref(), Some("asc" | "oldest"));
    let page = handle
        .session
        .lock()
        .await
        .query_history(filter, offset, limit, newest_first);
    Json(page)
}

// =============================================================================
// POST /api/checkpoints/save & /api/checkpoints/restore
// =============================================================================

#[derive(Debug, Default, Deserialize)]
struct CheckpointSaveRequest {
    #[serde(default)]
    label: Option<String>,
    #[serde(default)]
    pinned: Option<bool>,
}

async fn api_checkpoint_save(
    State(handle): State<ObservatoryHandle>,
    body: Option<Json<CheckpointSaveRequest>>,
) -> impl IntoResponse {
    let req = body.map(|b| b.0).unwrap_or_default();
    let mut s = handle.session.lock().await;
    let _meta = s.save_checkpoint(req.label, req.pinned.unwrap_or(true));
    Json(s.snapshot())
}

#[derive(Debug, Deserialize)]
struct CheckpointRestoreRequest {
    id: Value,
}

async fn api_checkpoint_restore(
    State(handle): State<ObservatoryHandle>,
    Json(req): Json<CheckpointRestoreRequest>,
) -> Response {
    let id = if let Some(n) = req.id.as_u64() {
        n as u32
    } else if let Some(s) = req.id.as_str() {
        match s.parse::<u32>() {
            Ok(n) => n,
            Err(_) => return json_error(StatusCode::BAD_REQUEST, format!("invalid checkpoint id '{s}'")),
        }
    } else {
        return json_error(StatusCode::BAD_REQUEST, "missing valid checkpoint 'id'");
    };
    match handle.restore_checkpoint(id).await {
        Ok(state) => (StatusCode::OK, Json(state)).into_response(),
        Err(e) => json_error(StatusCode::NOT_FOUND, e),
    }
}

// =============================================================================
// Probe RPC Passthroughs: /api/probe, /api/probe/dla, /api/probe/attn_slice
// =============================================================================

/// Resolves request/window_idx/fast_response into a clean JSON object for the Python probe worker.
async fn enrich_probe_params(
    handle: &ObservatoryHandle,
    mut params: Value,
) -> Result<Value, String> {
    if !params.is_object() {
        params = json!({});
    }
    let obj = params.as_object_mut().expect("object");

    let has_request = obj.get("request").is_some_and(|v| !v.is_null());
    let req_window_idx = obj
        .get("window_idx")
        .and_then(|v| v.as_u64())
        .map(|n| n as usize);

    if !has_request {
        let s = handle.session.lock().await;
        if let Some(w_idx) = req_window_idx {
            if let Some(entry) = s.get_history_entry(w_idx) {
                obj.insert("window_idx".to_string(), json!(entry.window_idx));
                obj.insert("request".to_string(), serde_json::to_value(entry.request).unwrap());
                obj.entry("fast_response".to_string())
                    .or_insert_with(|| serde_json::to_value(entry.response).unwrap());
            } else if w_idx == s.snapshot().window_idx {
                let req = s.fetch_next_request()?;
                obj.insert("window_idx".to_string(), json!(w_idx));
                obj.insert("request".to_string(), serde_json::to_value(req).unwrap());
            } else {
                return Err(format!("window #{w_idx} not found in history ring"));
            }
        } else {
            // Default to last executed window if available, else next pending window at PC.
            let snap = s.snapshot();
            if let Some(last) = snap.last_window {
                obj.insert("window_idx".to_string(), json!(last.window_idx));
                obj.insert("request".to_string(), serde_json::to_value(last.request).unwrap());
                obj.entry("fast_response".to_string())
                    .or_insert_with(|| serde_json::to_value(last.response).unwrap());
            } else if let Some(next_req) = snap.current_request {
                obj.insert("window_idx".to_string(), json!(snap.window_idx));
                obj.insert("request".to_string(), serde_json::to_value(next_req).unwrap());
            } else {
                return Err("no window available to probe (load an ELF first)".to_string());
            }
        }
    }

    // Optional donor window lookup for cross-run activation patching (`donor_window_idx`).
    if let Some(interv) = obj.get_mut("intervention").and_then(|v| v.as_object_mut()) {
        if let Some(slots) = interv.get_mut("slot_interventions").and_then(|v| v.as_array_mut()) {
            let s = handle.session.lock().await;
            for item in slots {
                if let Some(item_obj) = item.as_object_mut() {
                    if item_obj.get("donor_request").is_none() {
                        if let Some(donor_idx) =
                            item_obj.get("donor_window_idx").and_then(|v| v.as_u64())
                        {
                            if let Some(entry) = s.get_history_entry(donor_idx as usize) {
                                item_obj.insert(
                                    "donor_request".to_string(),
                                    serde_json::to_value(entry.request).unwrap(),
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(params)
}

async fn api_probe(
    State(handle): State<ObservatoryHandle>,
    body: Option<Json<Value>>,
) -> Response {
    let raw = body.map(|b| b.0).unwrap_or_else(|| json!({}));
    let params = match enrich_probe_params(&handle, raw).await {
        Ok(p) => p,
        Err(e) => return json_error(StatusCode::BAD_REQUEST, e),
    };
    match handle.probe.probe_window(params).await {
        Ok(bytes) => binary_octet_response(bytes),
        Err(e) => json_error(StatusCode::BAD_GATEWAY, e),
    }
}

async fn api_probe_dla(
    State(handle): State<ObservatoryHandle>,
    Json(raw): Json<Value>,
) -> Response {
    let params = match enrich_probe_params(&handle, raw).await {
        Ok(p) => p,
        Err(e) => return json_error(StatusCode::BAD_REQUEST, e),
    };
    match handle.probe.probe_dla(params).await {
        Ok(val) => (StatusCode::OK, Json(val)).into_response(),
        Err(e) => json_error(StatusCode::BAD_GATEWAY, e),
    }
}

async fn api_probe_attn_slice(
    State(handle): State<ObservatoryHandle>,
    Json(raw): Json<Value>,
) -> Response {
    let params = match enrich_probe_params(&handle, raw).await {
        Ok(p) => p,
        Err(e) => return json_error(StatusCode::BAD_REQUEST, e),
    };
    match handle.probe.probe_attn_slice(params).await {
        Ok(bytes) => binary_octet_response(bytes),
        Err(e) => json_error(StatusCode::BAD_GATEWAY, e),
    }
}

// =============================================================================
// POST /api/apply_intervention
// =============================================================================

#[derive(Debug, Deserialize)]
struct ApplyInterventionRequest {
    response: Value,
}

async fn api_apply_intervention(
    State(handle): State<ObservatoryHandle>,
    Json(req): Json<ApplyInterventionRequest>,
) -> Response {
    let parsed = match parse_window_response_flexible(&req.response) {
        Ok(r) => r,
        Err(e) => return json_error(StatusCode::BAD_REQUEST, e),
    };
    match handle.apply_intervention(parsed).await {
        Ok((_checkpoint, state)) => (StatusCode::OK, Json(state)).into_response(),
        Err(e) => json_error(StatusCode::BAD_REQUEST, e),
    }
}

// =============================================================================
// GET /ws/events
// =============================================================================

async fn ws_events(
    ws: WebSocketUpgrade,
    State(handle): State<ObservatoryHandle>,
) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_ws(socket, handle))
}

async fn handle_ws(socket: WebSocket, handle: ObservatoryHandle) {
    let (mut sender, mut receiver) = socket.split();
    let mut rx = handle.events.subscribe();

    // Send initial state immediately on connect.
    let init_state = handle.state().await;
    let init_event = crate::session::WsEvent::Tick {
        state: Box::new(init_state),
    };
    if let Ok(text) = serde_json::to_string(&init_event) {
        if sender.send(Message::Text(text.into())).await.is_err() {
            return;
        }
    }

    loop {
        tokio::select! {
            ev_res = rx.recv() => {
                match ev_res {
                    Ok(ev) => {
                        if let Ok(text) = serde_json::to_string(&ev) {
                            if sender.send(Message::Text(text.into())).await.is_err() {
                                break;
                            }
                        }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                }
            }
            msg_opt = receiver.next() => {
                match msg_opt {
                    Some(Ok(Message::Close(_))) | None => break,
                    Some(Ok(Message::Ping(p))) => {
                        let _ = sender.send(Message::Pong(p)).await;
                    }
                    Some(Err(_)) => break,
                    _ => {}
                }
            }
        }
    }
}
