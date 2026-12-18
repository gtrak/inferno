//! `GET /v1/stats`: the server's own counters as one JSON document.
//!
//! `/metrics` is the Prometheus text of the same registry, for a scraper. This
//! is for a person (or the agent loop) asking "how is it doing right now":
//! request outcomes by status, tokens, the TTFT and inter-token histograms as
//! `count`/`sum`/`mean` — TTFT is `ttft_seconds.mean` and TPOT, the mean gap
//! between tokens, is `tpot_seconds.mean` — the admission gauges, and the
//! engine's own `metrics_json` document verbatim under `engine_metrics`.

use std::sync::Arc;

use axum::Json;
use axum::extract::State;

use crate::server::AppState;

/// `GET /v1/stats`.
pub async fn stats(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let snapshot = state.metrics.snapshot();
    let requests = serde_json::Value::Object(
        snapshot
            .requests
            .iter()
            .map(|(status, count)| (status.clone(), serde_json::json!(count)))
            .collect(),
    );
    let ttft = serde_json::json!({
        "count": snapshot.ttft_count,
        "sum": snapshot.ttft_sum,
        "mean": mean(snapshot.ttft_sum, snapshot.ttft_count),
    });
    let tpot = serde_json::json!({
        "count": snapshot.inter_token_count,
        "sum": snapshot.inter_token_sum,
        "mean": mean(snapshot.inter_token_sum, snapshot.inter_token_count),
    });
    let engine_metrics: serde_json::Value = serde_json::from_str(&state.engine.metrics_json())
        .unwrap_or_else(|_| serde_json::json!({}));
    let document = serde_json::json!({
        "model": state.config.model_id,
        "engine": {
            "kind": state.config.engine.to_string(),
            "version": state.engine.version(),
            "ready": state.engine.ready(),
            "reason": state.engine.not_ready_reason(),
        },
        "requests": requests,
        "tokens_generated": snapshot.tokens_generated,
        "ttft_seconds": ttft,
        "tpot_seconds": tpot,
        "queue_depth": snapshot.queue_depth,
        "in_flight": snapshot.in_flight,
        "engine_errors": snapshot.engine_errors,
        "engine_metrics": engine_metrics,
    });
    Json(document)
}

/// The mean of a histogram, or `null` before anything was observed.
fn mean(sum: f64, count: u64) -> serde_json::Value {
    if count == 0 {
        serde_json::Value::Null
    } else {
        serde_json::json!(sum / count as f64)
    }
}
