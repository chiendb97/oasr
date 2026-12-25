// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//! The server's API key (`--api-key`), and the one way it is compared.
//!
//! One key for the process.  It is what stands between a network address and
//! the GPU when no proxy does: every route that reads audio, returns a
//! transcript or describes the deployment asks for it; the two probes do not,
//! because whatever restarts the server has to be able to ask whether it is up.
//!
//! Shared here because the HTTP and the gRPC front-end both check it, and the
//! launcher's router does on the routes it answers itself.

use std::fmt;
use std::sync::Arc;

/// The scheme a key is presented under: `Authorization: Bearer <key>`.
const BEARER: &str = "bearer ";

/// The WebSocket subprotocol a browser presents a key in, since it cannot set
/// a header on a WebSocket: OpenAI's realtime convention.
const WS_KEY_PROTOCOL: &str = "openai-insecure-api-key.";

/// A configured API key.  Cheap to clone; never printed.
#[derive(Clone)]
pub struct ApiKey(Arc<str>);

impl ApiKey {
    /// `None` for an empty key: `--api-key ""` (or an empty `OASR_API_KEY`) is
    /// "no key", not a key anyone can guess.
    pub fn new(key: &str) -> Option<Self> {
        let key = key.trim();
        (!key.is_empty()).then(|| Self(Arc::from(key)))
    }

    /// Whether `presented` is the key.  The comparison takes the same time
    /// whatever the first differing byte is.
    pub fn matches(&self, presented: &str) -> bool {
        let (a, b) = (self.0.as_bytes(), presented.as_bytes());
        if a.len() != b.len() {
            return false;
        }
        a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
    }

    /// Whether an `Authorization` header value carries the key.
    pub fn permits_authorization(&self, header: Option<&str>) -> bool {
        let Some(value) = header else { return false };
        let value = value.trim();
        match value.get(..BEARER.len()) {
            Some(scheme) if scheme.eq_ignore_ascii_case(BEARER) => {
                self.matches(value[BEARER.len()..].trim())
            }
            _ => false,
        }
    }

    /// Whether a `Sec-WebSocket-Protocol` header value carries the key, as
    /// `openai-insecure-api-key.<key>` among the protocols offered.
    pub fn permits_ws_protocols(&self, header: Option<&str>) -> bool {
        header.is_some_and(|value| {
            value
                .split(',')
                .filter_map(|p| p.trim().strip_prefix(WS_KEY_PROTOCOL))
                .any(|key| self.matches(key))
        })
    }

    /// The header value that presents this key.
    pub fn authorization(&self) -> String {
        format!("Bearer {}", self.0)
    }
}

impl fmt::Debug for ApiKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ApiKey(..)")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_empty_key_is_no_key() {
        assert!(ApiKey::new("").is_none());
        assert!(ApiKey::new("   ").is_none());
        assert!(ApiKey::new("k").is_some());
    }

    #[test]
    fn only_the_key_under_the_bearer_scheme_is_let_in() {
        let key = ApiKey::new("s3cret-key").unwrap();
        assert!(key.permits_authorization(Some("Bearer s3cret-key")));
        assert!(
            key.permits_authorization(Some("bearer s3cret-key")),
            "the scheme is case-insensitive"
        );
        assert!(key.permits_authorization(Some("  Bearer   s3cret-key  ")));

        for refused in [
            None,
            Some(""),
            Some("s3cret-key"),
            Some("Basic s3cret-key"),
            Some("Bearer"),
            Some("Bearer "),
            Some("Bearer s3cret-ke"),
            Some("Bearer s3cret-key2"),
            Some("Bearer S3CRET-KEY"),
            Some("Bearerx s3cret-key"),
        ] {
            assert!(
                !key.permits_authorization(refused),
                "{refused:?} was let in"
            );
        }
    }

    #[test]
    fn a_browser_presents_it_as_a_websocket_subprotocol() {
        let key = ApiKey::new("s3cret-key").unwrap();
        let offered = "realtime, openai-insecure-api-key.s3cret-key, openai-beta.realtime-v1";
        assert!(key.permits_ws_protocols(Some(offered)));
        assert!(!key.permits_ws_protocols(Some("realtime, openai-insecure-api-key.other")));
        assert!(!key.permits_ws_protocols(Some("realtime")));
        assert!(!key.permits_ws_protocols(None));
    }

    #[test]
    fn it_is_never_printed() {
        let key = ApiKey::new("s3cret-key").unwrap();
        assert_eq!(format!("{key:?}"), "ApiKey(..)");
        assert_eq!(key.authorization(), "Bearer s3cret-key");
    }
}
