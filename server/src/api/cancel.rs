//! `POST /v1/requests/{id}/cancel`: the explicit cancel.
//!
//! A client that walks away is already cancelled by dropping its stream (the
//! permit is released and the engine is told through [`crate::engine::Engine::cancel`]).
//! This route is for a client that stays: an agent loop, a UI with a stop
//! button, a request whose answer is no longer wanted.
//!
//! **Where the id comes from.** Every generation response carries it in the
//! `x-inferno-request-id` header, which the streaming paths send with the
//! response head — before the first token — so a stream's id is in hand for the
//! whole stream. The completion's own `id` (`chatcmpl-N`, `cmpl-N`) is the same
//! number.
//!
//! **What the client sees.** `200 {"request_id": N, "status": "cancelled"}` when
//! the request was in flight; `404` when it was not (never submitted, already
//! finished, or it lost the race with its own end). The cancelled request's own
//! stream ends with an in-band error document whose code is `cancelled` — not
//! an engine failure, and not a `finish_reason` the model did not produce.

use std::sync::Arc;

use axum::Json;
use axum::extract::{Path, State};

use crate::api::errors::ApiError;
use crate::engine::EngineError;
use crate::server::AppState;

/// `POST /v1/requests/{id}/cancel`.
pub async fn cancel(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let request_id: u64 = id
        .parse()
        .map_err(|_| ApiError::invalid_request(format!("request id {id:?} is not a number")))?;
    match state.cancel_request(request_id) {
        Ok(()) => Ok(Json(serde_json::json!({
            "request_id": request_id,
            "status": "cancelled",
        }))),
        // The id is not in flight: the route names that as a 404 rather than a
        // 500, because a client cancelling a request that has just finished is
        // a race it cannot avoid, not a server fault.
        Err(EngineError::UnknownRequest(_)) => Err(ApiError::not_found(format!(
            "request {request_id} is not in flight"
        ))),
        Err(error) => Err(ApiError::from_engine(error)),
    }
}
