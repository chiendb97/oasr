// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//! axum Router assembly.

use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use axum::{
    body::{Body, Bytes, HttpBody},
    extract::{DefaultBodyLimit, Extension, Request, State},
    http::{HeaderValue, Method, StatusCode},
    middleware::Next,
    response::{IntoResponse, Json, Response},
    routing::{get, post},
    Router,
};
use http_body::{Frame, SizeHint};
use serde_json::json;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tokio::time::Instant;
use tower_http::cors::{Any, CorsLayer};
use tower_http::trace::TraceLayer;

use oasr_asr::AudioBudget;
use oasr_wire::auth::ApiKey;
use oasr_wire::request_id::RequestIdLayer;

use crate::realtime::{SessionLimits, SessionTracker};
use crate::ServerState;

pub type AppState = Arc<ServerState>;

/// Service mode the engine was launched with.  Mirrors the gRPC
/// [`oasr_server_grpc::ServiceMode`] enum but kept here so this crate
/// doesn't depend on `oasr-server-grpc`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServiceMode {
    /// Engine only accepts streaming requests.
    Streaming,
    /// Engine only accepts full-audio (unary) requests.
    Offline,
}

impl std::str::FromStr for ServiceMode {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "streaming" => Ok(Self::Streaming),
            "offline" => Ok(Self::Offline),
            other => Err(format!(
                "unknown service mode {other:?}: expected 'streaming' or 'offline'"
            )),
        }
    }
}

/// Bounds applied to the recognition routes and the realtime sessions.  All
/// optional so a test (or a deployment that terminates policy at a proxy) can
/// turn them off.
#[derive(Clone, Debug, Default)]
pub struct RouterLimits {
    /// Deadline for one request, end to end.  A streamed response (`stream=true`)
    /// has sent its headers before the work is done, so it ends itself at the
    /// deadline: see [`RequestDeadline`].
    pub request_timeout: Option<Duration>,
    /// The in-flight budget: one permit per request being processed; the rest
    /// queue.  A request holds its permit until its response has been sent,
    /// so a streamed one holds it until its last event.  A realtime session
    /// holds one for its whole life, and is refused with `503` rather than
    /// queued when none is free.
    ///
    /// A semaphore rather than a count so the server can hand the gRPC
    /// listener the same one: the budget is the process's, and two listeners
    /// with one each admitted twice it.
    pub inflight_permits: Option<Arc<Semaphore>>,
    /// The realtime sessions in flight, which the server drains at shutdown.
    pub sessions: SessionTracker,
    /// End a realtime session that goes this long without a client message
    /// (before commit) or an engine event (after).  The other bounds stop at
    /// the WebSocket upgrade; this is the one that covers the socket.
    pub stream_idle_timeout: Option<Duration>,
    /// Origins allowed to call the browser-reachable routes.  Empty installs no
    /// CORS layer at all (the default, and the right one behind a proxy that
    /// owns the policy); `["*"]` allows any.
    pub cors_allow_origins: Vec<String>,
    /// The key every route but the two probes asks for (`--api-key`).  `None`
    /// leaves the server open to whoever can reach its address.
    pub api_key: Option<ApiKey>,
}

/// Build the axum Router.
///
/// Build raw-body recognition, multipart audio, and realtime routes over the
/// shared engine pool.
pub fn build_router(state: AppState, limits: RouterLimits) -> Router {
    // The bounds go on the recognition routes only.  `/healthz`, `/readyz` and
    // `/metrics` are exactly what an operator needs answered *while* the
    // service is saturated, so putting them behind the same concurrency limit
    // would make a busy server look like a dead one to its own probes.
    let body_limit = state.max_body_bytes;
    let mut recognize: Router<AppState> = Router::new()
        .route(
            "/v1/speech:recognize",
            post(crate::recognize::handle_recognize),
        )
        .route(
            "/v1/audio/transcriptions",
            post(crate::openai::handle_transcriptions),
        )
        .route(
            "/v1/audio/translations",
            post(crate::openai::handle_translations),
        )
        // The multipart routes buffer their parts, so the body cap has to be
        // stated here too: axum's own default is 2 MiB, an order of magnitude
        // below `--max-audio-mib`, and it would reject uploads the raw-body
        // route on the same server accepts.
        .layer(DefaultBodyLimit::max(body_limit));
    if state.decode_pool.budget().limit().is_some() {
        // Inside the in-flight permit added below, so a request reserves its
        // body when it is about to be read, not while it queues for a permit.
        recognize = recognize.layer(axum::middleware::from_fn_with_state(
            BodyBudget {
                budget: state.decode_pool.budget().clone(),
                max_body_bytes: body_limit as u64,
            },
            reserve_body,
        ));
    }
    let permits = limits.inflight_permits.clone();
    recognize = bounded(recognize, permits.clone(), limits.request_timeout);

    let mut protected = Router::new()
        .merge(recognize)
        // Streaming transcription for clients that cannot speak gRPC — every
        // browser, and most scripting clients.  Outside the layers above on
        // purpose: they would see only the upgrade, which returns at once, so
        // the session takes its permit and its idle bound with it instead.
        .route(
            "/v1/realtime",
            get(crate::realtime::handle_realtime).layer(Extension(SessionLimits {
                permits,
                idle: limits.stream_idle_timeout,
                sessions: limits.sessions.clone(),
            })),
        )
        // Models.
        .route("/v1/models", get(handle_models))
        .route("/openapi.json", get(handle_openapi))
        .route("/metrics", get(handle_metrics));
    if let Some(key) = limits.api_key.clone() {
        // Outside the in-flight budget and the body limit, so a caller without
        // the key takes no permit and has none of its upload read.
        protected = protected.layer(axum::middleware::from_fn_with_state(key, require_api_key));
    }
    let mut router = protected
        // The probes, which whatever restarts the server must be able to ask
        // without a key.
        .route("/healthz", get(handle_health))
        .route("/readyz", get(handle_ready))
        .with_state(state);
    if let Some(cors) = cors_layer(&limits.cors_allow_origins) {
        router = router.layer(cors);
    }
    // Transport metrics wrap everything, including `/healthz` and the
    // 404 path: a probe that never reaches a handler is exactly the traffic
    // an operator needs counted.
    router
        .layer(axum::middleware::from_fn(crate::http_metrics::track_http))
        .layer(TraceLayer::new_for_http())
        // Outermost: a request refused by anything above (no key, no permit,
        // no such route) still answers with its `x-request-id`, and every line
        // logged for it is inside the span that names it.
        .layer(RequestIdLayer)
}

/// When a recognition request must be over, for a handler whose response
/// outlives its future.
///
/// The deadline middleware can stop a handler only until it returns its
/// response head.  A streamed transcription returns its head at once and does
/// its work in the body, so it reads this and ends the body itself.  Absent
/// when `--request-timeout-secs` is 0.
#[derive(Clone, Copy, Debug)]
pub struct RequestDeadline {
    /// The instant the request's time runs out.
    pub at: Instant,
    /// The whole budget, for the message that names it.
    pub budget: Duration,
}

/// Bound `routes` by the in-flight budget and the request deadline.
///
/// `tower`'s concurrency-limit and timeout layers bound the handler's
/// *future*, which ends at the response head.  A `stream=true` transcription
/// returns its head before the engine has done any work, so both bounds ended
/// there: it gave its permit back and left its deadline behind, and streamed
/// uploads were bounded by neither.  Here the permit moves into the response
/// body and is released once the body has been sent, or dropped with the
/// connection, and the deadline is handed to the handler as a
/// [`RequestDeadline`].
fn bounded<S>(
    routes: Router<S>,
    permits: Option<Arc<Semaphore>>,
    timeout: Option<Duration>,
) -> Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    if permits.is_none() && timeout.is_none() {
        return routes;
    }
    routes.layer(axum::middleware::from_fn_with_state(
        RequestBounds { permits, timeout },
        bound_request,
    ))
}

#[derive(Clone)]
struct RequestBounds {
    /// Shared by every connection's clone of the service, and with the gRPC
    /// listener: a budget per connection would not be a budget.
    permits: Option<Arc<Semaphore>>,
    timeout: Option<Duration>,
}

async fn bound_request(
    State(bounds): State<RequestBounds>,
    mut req: Request,
    next: Next,
) -> Response {
    let deadline = bounds.timeout.map(|budget| RequestDeadline {
        at: Instant::now() + budget,
        budget,
    });
    if let Some(deadline) = deadline {
        req.extensions_mut().insert(deadline);
    }
    // The permit is taken before the body is read, so it also bounds how many
    // multi-MiB uploads are resident at once; and inside the deadline, which
    // covers time spent *queued* for a permit, not just time being served.
    let served = async {
        let permit = match bounds.permits {
            Some(permits) => match permits.acquire_owned().await {
                Ok(permit) => Some(permit),
                // Never closed by the server; refusing is the honest answer
                // if it ever is.
                Err(_) => return Err(StatusCode::SERVICE_UNAVAILABLE.into_response()),
            },
            None => None,
        };
        Ok((next.run(req).await, permit))
    };
    let served = match deadline {
        Some(deadline) => match tokio::time::timeout_at(deadline.at, served).await {
            Ok(served) => served,
            Err(_) => return StatusCode::REQUEST_TIMEOUT.into_response(),
        },
        None => served.await,
    };
    match served {
        Ok((response, Some(permit))) => response.map(|body| {
            Body::new(HeldBody {
                body,
                _permit: permit,
            })
        }),
        Ok((response, None)) => response,
        Err(refused) => refused,
    }
}

/// A response body that holds its request's in-flight permit until it has been
/// sent, or dropped with the connection.
struct HeldBody {
    body: Body,
    _permit: OwnedSemaphorePermit,
}

impl HttpBody for HeldBody {
    type Data = Bytes;
    type Error = axum::Error;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        Pin::new(&mut self.get_mut().body).poll_frame(cx)
    }

    fn is_end_stream(&self) -> bool {
        self.body.is_end_stream()
    }

    // Forwarded so a buffered response keeps its `content-length`.
    fn size_hint(&self) -> SizeHint {
        self.body.size_hint()
    }
}

/// Build the CORS layer, or `None` when no origins were configured.
///
/// A browser cannot call this API cross-origin without one, which is why
/// `examples/web` needed a same-origin bridge process. It stays **off by
/// default**: a public inference endpoint that any page may call is a decision
/// an operator makes, not one a default makes for them.
fn cors_layer(origins: &[String]) -> Option<CorsLayer> {
    if origins.is_empty() {
        return None;
    }
    let base = CorsLayer::new()
        .allow_methods([Method::GET, Method::POST, Method::OPTIONS])
        .allow_headers(Any)
        // A browser shows a script only the response headers it is told it
        // may: without this the id is on the wire and out of reach.
        .expose_headers([oasr_wire::request_id::HEADER]);
    Some(if origins.iter().any(|o| o == "*") {
        base.allow_origin(Any)
    } else {
        let parsed: Vec<HeaderValue> = origins
            .iter()
            .filter_map(|o| match HeaderValue::from_str(o) {
                Ok(v) => Some(v),
                Err(_) => {
                    tracing::warn!(origin = %o, "ignoring un-parseable CORS origin");
                    None
                }
            })
            .collect();
        base.allow_origin(parsed)
    })
}

/// What a request refused for the audio budget is told to wait, in seconds.
pub(crate) const AUDIO_BUSY_RETRY_AFTER_SECS: &str = "1";

#[derive(Clone)]
struct BodyBudget {
    budget: AudioBudget,
    /// What a body with no declared length is counted as: the most the route
    /// will read.
    max_body_bytes: u64,
}

/// Reserve an upload's declared length before any of it is read, and refuse it
/// with `503` and `Retry-After` when the server already holds as much audio as
/// it may (`--max-buffered-audio-mib`).
///
/// A busy server used to answer `503` only once the whole body had been
/// received and decoded -- having held, for each request it then refused, up to
/// `--max-audio-mib` of upload and its waveform.  The reservation lasts until
/// the handler has answered.
async fn reserve_body(
    State(limit): State<BodyBudget>,
    mut request: Request,
    next: Next,
) -> Response {
    let declared = request
        .headers()
        .get(axum::http::header::CONTENT_LENGTH)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<u64>().ok());
    let wanted = declared.unwrap_or(limit.max_body_bytes);
    let Some(held) = limit.budget.try_reserve(wanted) else {
        return crate::openai::busy_with_audio(&format!(
            "the server is holding too much audio to read {wanted} more bytes now; retry shortly"
        ));
    };
    // The handler takes the reservation into its decode, where it goes on to
    // count the waveform.  A handler that never decodes leaves it here, and it
    // is released when the request has been answered.
    let hold = BodyHold::new(held);
    request.extensions_mut().insert(hold.clone());
    let response = next.run(request).await;
    drop(hold);
    response
}

/// A request's audio reservation, on its way from [`reserve_body`], which made
/// it before the body was read, to the handler that decodes the body.
#[derive(Clone, Default)]
pub struct BodyHold(Arc<std::sync::Mutex<Option<oasr_asr::AudioReservation>>>);

impl BodyHold {
    fn new(held: oasr_asr::AudioReservation) -> Self {
        Self(Arc::new(std::sync::Mutex::new(Some(held))))
    }

    /// The reservation, once: for the decode that will carry it from here.
    pub fn take(&self) -> Option<oasr_asr::AudioReservation> {
        self.0.lock().ok().and_then(|mut slot| slot.take())
    }
}

/// Let a request through only if it presents the server's API key.
///
/// As `Authorization: Bearer <key>`, which is what OpenAI's clients send; or,
/// on the WebSocket route, as the `openai-insecure-api-key.<key>` subprotocol a
/// browser uses because it cannot set a header there.  Anything else is a
/// `401` in OpenAI's error shape, before the body is read.
async fn require_api_key(State(key): State<ApiKey>, request: Request, next: Next) -> Response {
    let permitted = {
        let header = |name| {
            request
                .headers()
                .get(name)
                .and_then(|value: &HeaderValue| value.to_str().ok())
        };
        key.permits_authorization(header(axum::http::header::AUTHORIZATION))
            || key.permits_ws_protocols(header(axum::http::header::SEC_WEBSOCKET_PROTOCOL))
    };
    if permitted {
        return next.run(request).await;
    }
    (
        StatusCode::UNAUTHORIZED,
        [(axum::http::header::WWW_AUTHENTICATE, "Bearer")],
        Json(json!({
            "error": {
                "message": "Missing or incorrect API key. Send it as \"Authorization: Bearer <key>\".",
                "type": "invalid_request_error",
                "param": serde_json::Value::Null,
                "code": "invalid_api_key",
            }
        })),
    )
        .into_response()
}

/// Liveness: 200 unless this process can never serve again.
///
/// It was a constant 200.  A server whose CUDA context was gone answered it
/// for ever, so a liveness probe -- the one thing that restarts a container --
/// never fired.  The server now exits by itself in that state; this is what a
/// probe sees in the seconds before it does, and what it sees for good when
/// the exit is turned off.
async fn handle_health(State(s): State<AppState>) -> impl IntoResponse {
    match s.pool.fatal() {
        None => (StatusCode::OK, "ok".to_owned()),
        Some(reason) => (StatusCode::SERVICE_UNAVAILABLE, format!("{reason}\n")),
    }
}

/// Readiness: 200 while some engine can be sent a request.  The gRPC health
/// watcher polls the same signal, so `/readyz` and `grpc.health.v1.Health/Check`
/// cannot disagree about this process.
async fn handle_ready(State(s): State<AppState>) -> impl IntoResponse {
    match s.pool.not_ready_reason() {
        None => (StatusCode::OK, "ready".to_owned()),
        Some(reason) => (
            StatusCode::SERVICE_UNAVAILABLE,
            format!("not ready: {reason}\n"),
        ),
    }
}

async fn handle_metrics(State(s): State<AppState>) -> impl IntoResponse {
    if let Some(h) = &s.prometheus {
        // The decode queue is read when it is asked about rather than kept in
        // step: its counters live in `oasr-asr`, which records no metric.
        metrics::gauge!(oasr_metrics::DECODES_RUNNING).set(s.decode_pool.running() as f64);
        metrics::gauge!(oasr_metrics::DECODES_WAITING).set(s.decode_pool.waiting() as f64);
        (StatusCode::OK, h.render())
    } else {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            String::from("# metrics exporter not initialised\n"),
        )
    }
}

/// `GET /v1/models` — OpenAI's list shape, with OASR's engine detail attached.
///
/// `object: "list"` and the `object`/`owned_by` fields on each row are what an
/// OpenAI client expects; `info` is the OASR extension carrying what the engine
/// actually loaded. One process serves one model, so `data` names it plus any
/// aliases `--served-model-name` added.
/// The HTTP routes, described in OpenAPI 3.1 (`openapi.json`, beside this file).
///
/// Written by hand rather than derived from the handlers, which read their
/// forms field by field; `tests/routes.rs` holds it to the router (every route,
/// and no other) and to the fields the upload routes say they take.
const OPENAPI: &str = include_str!("openapi.json");

/// [`OPENAPI`] with this build's version in it.
pub fn openapi_document() -> &'static str {
    static DOCUMENT: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    DOCUMENT.get_or_init(|| {
        OPENAPI.replacen(
            "\"version\": \"0.0.0\"",
            concat!("\"version\": \"", env!("CARGO_PKG_VERSION"), "\""),
            1,
        )
    })
}

/// `GET /openapi.json`: what a client generator, or a person, reads to learn
/// the API without reading the documentation.
async fn handle_openapi() -> impl IntoResponse {
    (
        [(axum::http::header::CONTENT_TYPE, "application/json")],
        openapi_document(),
    )
}

async fn handle_models(State(s): State<AppState>) -> impl IntoResponse {
    // The engine's own view names the checkpoint by its path on this host;
    // every client can read this route, so it gets the public id instead.
    let mut mi = serde_json::to_value(s.pool.model_info()).unwrap_or(serde_json::Value::Null);
    if let Some(info) = mi.as_object_mut() {
        info.remove("ckpt_dir");
    }
    let mut ids: Vec<String> = vec![s.model_id.clone()];
    for alias in &s.served_model_names {
        if !ids.contains(alias) {
            ids.push(alias.clone());
        }
    }
    let data: Vec<_> = ids
        .into_iter()
        .map(|id| {
            json!({
                "id": id,
                "object": "model",
                "owned_by": "oasr",
                "info": mi,
            })
        })
        .collect();
    Json(json!({"object": "list", "data": data}))
}

#[cfg(test)]
mod tests {
    use std::convert::Infallible;

    use axum::http::Request;
    use tokio::sync::mpsc;
    use tokio_stream::wrappers::ReceiverStream;
    use tower::ServiceExt; // `oneshot`

    use super::*;

    type Chunks = mpsc::Sender<Result<Bytes, Infallible>>;

    /// A bounded route whose response streams until the test ends its body:
    /// each request hands the test the sender of its body.
    fn streaming(
        permits: Option<Arc<Semaphore>>,
        timeout: Option<Duration>,
    ) -> (Router, mpsc::UnboundedReceiver<Chunks>) {
        let (bodies_tx, bodies) = mpsc::unbounded_channel();
        let handler = move || {
            let bodies_tx = bodies_tx.clone();
            async move {
                let (chunks, rx) = mpsc::channel(4);
                bodies_tx.send(chunks).unwrap();
                Body::from_stream(ReceiverStream::new(rx))
            }
        };
        let routes = Router::new().route("/stream", post(handler));
        (bounded(routes, permits, timeout), bodies)
    }

    fn post_to(path: &str) -> Request<Body> {
        Request::post(path).body(Body::empty()).unwrap()
    }

    #[tokio::test]
    async fn a_streamed_response_holds_its_permit_until_its_body_ends() {
        let permits = Arc::new(Semaphore::new(1));
        let (router, mut bodies) =
            streaming(Some(Arc::clone(&permits)), Some(Duration::from_millis(300)));

        let first = router.clone().oneshot(post_to("/stream")).await.unwrap();
        assert_eq!(first.status(), StatusCode::OK);
        let chunks = bodies.recv().await.unwrap();
        assert_eq!(
            permits.available_permits(),
            0,
            "the permit went back with the response head, while the body is still streaming"
        );

        // Queued behind the stream, so it is out of time before it is served.
        let second = router.clone().oneshot(post_to("/stream")).await.unwrap();
        assert_eq!(second.status(), StatusCode::REQUEST_TIMEOUT);
        assert!(bodies.try_recv().is_err(), "the queued request was served");

        chunks.send(Ok(Bytes::from_static(b"done"))).await.unwrap();
        drop(chunks);
        let body = axum::body::to_bytes(first.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(&body[..], b"done");
        assert_eq!(
            permits.available_permits(),
            1,
            "the sent body kept its permit"
        );

        let third = router.oneshot(post_to("/stream")).await.unwrap();
        assert_eq!(third.status(), StatusCode::OK);
    }

    /// A client that goes away mid-stream gives the permit back with it.
    #[tokio::test]
    async fn a_response_dropped_unsent_gives_its_permit_back() {
        let permits = Arc::new(Semaphore::new(1));
        let (router, mut bodies) = streaming(Some(Arc::clone(&permits)), None);
        let response = router.oneshot(post_to("/stream")).await.unwrap();
        let _chunks = bodies.recv().await.unwrap();
        assert_eq!(permits.available_permits(), 0);
        drop(response);
        assert_eq!(permits.available_permits(), 1);
    }

    /// A buffered response keeps its length: the permit's wrapper must not turn
    /// it into a chunked one.
    #[tokio::test]
    async fn a_buffered_response_keeps_its_size() {
        let permits = Arc::new(Semaphore::new(1));
        let routes = Router::new().route("/text", post(|| async { "twelve bytes" }));
        let router = bounded(routes, Some(Arc::clone(&permits)), None);
        let response = router.oneshot(post_to("/text")).await.unwrap();
        assert_eq!(response.body().size_hint().exact(), Some(12));
        assert_eq!(permits.available_permits(), 0);
        drop(response);
        assert_eq!(permits.available_permits(), 1);
    }

    /// The handler is told when its request runs out of time, so a response
    /// that outlives the handler can end itself.
    #[tokio::test]
    async fn the_deadline_reaches_the_handler() {
        async fn budget(deadline: Option<Extension<RequestDeadline>>) -> String {
            match deadline {
                Some(Extension(d)) => {
                    assert!(d.at > Instant::now(), "the deadline has already passed");
                    format!("{}", d.budget.as_millis())
                }
                None => "none".into(),
            }
        }
        let routes = Router::new().route("/budget", post(budget));
        for (timeout, expected) in [(Some(Duration::from_secs(7)), "7000"), (None, "none")] {
            let router = bounded(routes.clone(), None, timeout);
            let response = router.oneshot(post_to("/budget")).await.unwrap();
            let body = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            assert_eq!(&body[..], expected.as_bytes(), "{timeout:?}");
        }
    }
}
