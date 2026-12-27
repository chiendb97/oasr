// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//! The id of one request on the wire: `x-request-id`.
//!
//! A caller who sends the header gets it back; one who does not is given an
//! id.  Either way the response carries it, on a success, an error and a
//! refusal alike, and every log line written for the request has it as
//! `request_id`.  That is what lets a caller's "this request failed" be found
//! in a server's log: the id is the only thing both sides hold.
//!
//! It names the request as the transport saw it.  The engine keeps its own id
//! per decode (`rid` in the logs), because one connection can hold many of
//! them: every turn of a realtime session, every window of a long file.  A log
//! line written while a request is being served carries both.
//!
//! Shared here because the HTTP and the gRPC front-end both wear the layer,
//! and the launcher's router carries the id from its port to a replica's.

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};

use http::header::{HeaderMap, HeaderName, HeaderValue};
use tower::{Layer, Service};
use tracing::Instrument;

/// The header, in a request and in its response.
pub const HEADER: HeaderName = HeaderName::from_static("x-request-id");

/// The longest id a caller may choose.  A longer one is replaced, not cut: a
/// prefix of somebody's id is nobody's id.
pub const MAX_LEN: usize = 128;

/// Whether a caller's id is one this server will repeat: visible ASCII, no
/// spaces, at most [`MAX_LEN`] bytes.  It is written to the log and sent back
/// in a header, so it may hold nothing that ends a line or a field.
pub fn is_acceptable(id: &str) -> bool {
    !id.is_empty() && id.len() <= MAX_LEN && id.bytes().all(|b| b.is_ascii_graphic())
}

/// A new id: 32 hexadecimal digits, the shape of the engine's own.
pub fn generate() -> HeaderValue {
    let id = uuid::Uuid::new_v4().simple().to_string();
    // Hexadecimal digits are always a valid header value.
    HeaderValue::from_str(&id).unwrap_or_else(|_| HeaderValue::from_static("0"))
}

/// The id of the request these headers belong to.
///
/// The caller's own when it sent an acceptable one, else a new one, which is
/// also written into `headers`: whatever reads them next (a handler, or the
/// replica a launcher forwards to) then sees the same id.
pub fn ensure(headers: &mut HeaderMap) -> HeaderValue {
    let sent = headers
        .get(&HEADER)
        .filter(|value| value.to_str().is_ok_and(is_acceptable))
        .cloned();
    let id = sent.unwrap_or_else(generate);
    // One value, whatever was sent: several headers, or one that is refused.
    headers.insert(HEADER, id.clone());
    id
}

/// Gives every request an id, a span that carries it, and a response that
/// returns it.  Outermost, so a request refused by a layer inside it (a
/// missing key, a full server) still answers with its id.
#[derive(Clone, Copy, Debug, Default)]
pub struct RequestIdLayer;

impl<S> Layer<S> for RequestIdLayer {
    type Service = RequestIdService<S>;

    fn layer(&self, inner: S) -> Self::Service {
        RequestIdService { inner }
    }
}

/// See [`RequestIdLayer`].
#[derive(Clone, Debug)]
pub struct RequestIdService<S> {
    inner: S,
}

impl<S, ReqBody, ResBody> Service<http::Request<ReqBody>> for RequestIdService<S>
where
    S: Service<http::Request<ReqBody>, Response = http::Response<ResBody>>,
    S::Future: Send + 'static,
{
    type Response = S::Response;
    type Error = S::Error;
    type Future = Pin<Box<dyn Future<Output = Result<S::Response, S::Error>> + Send>>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, mut request: http::Request<ReqBody>) -> Self::Future {
        let id = ensure(request.headers_mut());
        let span = tracing::info_span!("request", request_id = id.to_str().unwrap_or_default());
        // Entered for the call as well as the future: a service that does its
        // work, or opens its own span, before returning one is inside it too.
        let response = span.in_scope(|| self.inner.call(request));
        Box::pin(
            async move {
                let mut response = response.await?;
                response.headers_mut().insert(HEADER, id);
                Ok(response)
            }
            .instrument(span),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tower::ServiceExt;

    fn headers(id: Option<&str>) -> HeaderMap {
        let mut h = HeaderMap::new();
        if let Some(id) = id {
            h.insert(HEADER, HeaderValue::from_str(id).unwrap());
        }
        h
    }

    #[test]
    fn a_callers_id_is_kept_and_a_missing_one_is_made() {
        let mut h = headers(Some("order-7f3a.retry_2"));
        assert_eq!(ensure(&mut h), "order-7f3a.retry_2");
        assert_eq!(h.get(&HEADER).unwrap(), "order-7f3a.retry_2");

        let mut h = headers(None);
        let made = ensure(&mut h);
        let text = made.to_str().unwrap();
        assert_eq!(text.len(), 32);
        assert!(text.bytes().all(|b| b.is_ascii_hexdigit()));
        // Written back, for whatever reads the headers next.
        assert_eq!(h.get(&HEADER).unwrap(), &made);
        // And not the same one twice.
        assert_ne!(ensure(&mut headers(None)), made);
    }

    /// An id is repeated in a log line and in a header, so one that could end
    /// either is replaced rather than repeated.
    #[test]
    fn an_id_that_could_forge_a_log_line_is_replaced() {
        let long = "x".repeat(MAX_LEN + 1);
        for bad in ["", "two words", "tab\there", "caf\u{e9}", long.as_str()] {
            let mut h = HeaderMap::new();
            // Some of these are not valid header text at all; those that are
            // must still be refused.
            if let Ok(value) = HeaderValue::from_bytes(bad.as_bytes()) {
                h.insert(HEADER, value);
            }
            let id = ensure(&mut h);
            assert_ne!(id.as_bytes(), bad.as_bytes(), "{bad:?} was kept");
            assert_eq!(id.len(), 32);
        }
        assert!(is_acceptable(&"x".repeat(MAX_LEN)));
        assert!(!is_acceptable(&long));

        // Several headers: one answer.
        let mut h = HeaderMap::new();
        h.append(HEADER, HeaderValue::from_static("first"));
        h.append(HEADER, HeaderValue::from_static("second"));
        assert_eq!(ensure(&mut h), "first");
        assert_eq!(h.get_all(&HEADER).iter().count(), 1);
    }

    /// The layer end to end, over a service that answers what it was sent.
    #[tokio::test]
    async fn the_layer_returns_the_id_and_shows_it_to_the_service() {
        let service =
            RequestIdLayer.layer(tower::service_fn(|request: http::Request<()>| async move {
                let seen = request.headers().get(&HEADER).cloned();
                Ok::<_, std::convert::Infallible>(http::Response::new(seen))
            }));

        let request = http::Request::builder()
            .header(&HEADER, "abc-123")
            .body(())
            .unwrap();
        let response = service.clone().oneshot(request).await.unwrap();
        assert_eq!(response.headers().get(&HEADER).unwrap(), "abc-123");
        assert_eq!(response.body().as_ref().unwrap(), "abc-123");

        let response = service.oneshot(http::Request::new(())).await.unwrap();
        let made = response.headers().get(&HEADER).unwrap().clone();
        assert_eq!(made.len(), 32);
        assert_eq!(response.body().as_ref(), Some(&made));
    }
}
