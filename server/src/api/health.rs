//! `GET /health` (liveness), `GET /readyz` and `GET /healthz` (readiness).
//!
//! `/health` is the process: it answers 200 whatever the engine is doing.
//! `/readyz` and `/healthz` are the engine: 200 once it can take work, 503
//! while it is loading and after it failed, with the engine's own reason in the
//! body. The two readiness paths are the same probe because OpenAI-compatible
//! clients and container health checks ask for different names of it.

use std::sync::Arc;

use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};

use crate::server::AppState;

/// `GET /health`: the process is alive, whatever the engine is doing.
pub async fn health() -> Response {
    (StatusCode::OK, Json(serde_json::json!({"status": "ok"}))).into_response()
}

/// `GET /readyz` and `GET /healthz`: 200 only when the engine can take work.
pub async fn ready(State(state): State<Arc<AppState>>) -> Response {
    if state.engine.ready() {
        (
            StatusCode::OK,
            Json(serde_json::json!({
                "status": "ready",
                "engine": state.engine.version(),
                "model": state.config.model_id,
            })),
        )
            .into_response()
    } else {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({
                "status": "not_ready",
                "reason": state
                    .engine
                    .not_ready_reason()
                    .unwrap_or_else(|| "the engine is not initialised".to_owned()),
            })),
        )
            .into_response()
    }
}
