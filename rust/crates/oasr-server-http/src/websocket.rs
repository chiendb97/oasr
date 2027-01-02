// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//! The WebSocket a realtime session runs on: how it opens, how much one message
//! may hold, and how the connection ends after one that holds more.
//!
//! axum has a WebSocket, which keeps the connection under it to itself.  A
//! message is refused for its size by the length it declares, while the client
//! is still sending it.  Closing the connection there leaves the rest unread,
//! for which the kernel resets it: the client's write fails, and the reason it
//! was sent is lost with the connection.  Reading the rest first
//! ([`Socket::discard`]) takes the connection, so this opens its own.

use std::future::Future;
use std::time::Duration;

use axum::async_trait;
use axum::body::Body;
use axum::extract::FromRequestParts;
use axum::http::request::Parts;
use axum::http::{header, HeaderValue, Request, StatusCode};
use axum::response::Response;
use futures::SinkExt;
use hyper::upgrade::{OnUpgrade, Upgraded};
use hyper_util::rt::TokioIo;
use tokio::io::AsyncReadExt;
use tokio::time::timeout;
use tokio_stream::StreamExt;
use tokio_tungstenite::tungstenite::error::ProtocolError;
use tokio_tungstenite::tungstenite::handshake::server::create_response_with_body;
use tokio_tungstenite::tungstenite::protocol::{Role, WebSocketConfig};
use tokio_tungstenite::WebSocketStream;
use tracing::debug;

pub use tokio_tungstenite::tungstenite::error::{CapacityError, Error};
pub use tokio_tungstenite::tungstenite::protocol::frame::coding::CloseCode;
pub use tokio_tungstenite::tungstenite::protocol::{CloseFrame, Message};

/// The most one frame may hold.  A client sends a message as one frame unless
/// it splits the message itself.
const MAX_FRAME_BYTES: usize = 16 << 20;

/// The most a message may hold over all of its frames.
const MAX_MESSAGE_BYTES: usize = 64 << 20;

/// The longest [`Socket::discard`] goes on.  On a slow link the rest of a
/// message can take minutes.
const DISCARD_LIMIT: Duration = Duration::from_secs(300);

/// A request to open a WebSocket, checked, with the answer to it.
pub struct Upgrade {
    answer: Response,
    offered: Option<HeaderValue>,
    connection: OnUpgrade,
}

#[async_trait]
impl<S: Send + Sync> FromRequestParts<S> for Upgrade {
    type Rejection = (StatusCode, String);

    async fn from_request_parts(parts: &mut Parts, _: &S) -> Result<Self, Self::Rejection> {
        let request = Request::from_parts(parts.clone(), ());
        let answer = create_response_with_body(&request, Body::empty).map_err(|e| {
            let status = match e {
                Error::Protocol(ProtocolError::WrongHttpMethod) => StatusCode::METHOD_NOT_ALLOWED,
                _ => StatusCode::BAD_REQUEST,
            };
            (status, e.to_string())
        })?;
        let connection = parts.extensions.remove::<OnUpgrade>().ok_or_else(|| {
            let message = "this connection cannot be upgraded to a WebSocket";
            (StatusCode::UPGRADE_REQUIRED, message.to_owned())
        })?;
        Ok(Self {
            answer,
            offered: parts.headers.get(header::SEC_WEBSOCKET_PROTOCOL).cloned(),
            connection,
        })
    }
}

impl Upgrade {
    /// Pick `protocol`, if the client offers it.
    pub fn protocol(mut self, protocol: &'static str) -> Self {
        let offered = self.offered.as_ref().and_then(|list| list.to_str().ok());
        if offered.is_some_and(|list| list.split(',').any(|p| p.trim() == protocol)) {
            self.answer.headers_mut().insert(
                header::SEC_WEBSOCKET_PROTOCOL,
                HeaderValue::from_static(protocol),
            );
        }
        self
    }

    /// Answer the request, and run `session` once the connection is a WebSocket.
    pub fn on_upgrade<F>(self, session: impl FnOnce(Socket) -> F + Send + 'static) -> Response
    where
        F: Future<Output = ()> + Send + 'static,
    {
        tokio::spawn(async move {
            match self.connection.await {
                Ok(connection) => session(Socket::new(connection).await).await,
                Err(e) => debug!(%e, "the connection did not become a WebSocket"),
            }
        });
        self.answer
    }
}

/// The server's end of one WebSocket.
pub struct Socket {
    stream: WebSocketStream<TokioIo<Upgraded>>,
    /// The last message was over a limit, and no other can be read: the rest of
    /// it is still on the connection.
    overrun: bool,
}

impl Socket {
    async fn new(connection: Upgraded) -> Self {
        let config = WebSocketConfig {
            max_frame_size: Some(MAX_FRAME_BYTES),
            max_message_size: Some(MAX_MESSAGE_BYTES),
            ..Default::default()
        };
        let connection = TokioIo::new(connection);
        Self {
            stream: WebSocketStream::from_raw_socket(connection, Role::Server, Some(config)).await,
            overrun: false,
        }
    }

    pub async fn recv(&mut self) -> Option<Result<Message, Error>> {
        let received = self.stream.next().await;
        if let Some(Err(Error::Capacity(_))) = &received {
            self.overrun = true;
        }
        received
    }

    pub async fn send(&mut self, message: Message) -> Result<(), Error> {
        self.stream.send(message).await
    }

    /// Whether the client sent a message over a limit.
    pub fn overrun(&self) -> bool {
        self.overrun
    }

    /// Read and drop what the client is still sending, until it closes the
    /// connection or nothing has come for `idle`.
    ///
    /// The server's side stays open meanwhile.  Python's asyncio, told that the
    /// stream has ended while it is still writing, raises an `AttributeError`
    /// of its own when the client closes, in place of what it was told.
    pub async fn discard(&mut self, idle: Duration) {
        let connection = self.stream.get_mut();
        let mut dropped = vec![0; 64 * 1024];
        let rest =
            async { while let Ok(Ok(1..)) = timeout(idle, connection.read(&mut dropped)).await {} };
        let _ = timeout(DISCARD_LIMIT, rest).await;
    }
}
