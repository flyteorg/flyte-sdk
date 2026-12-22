use std::{
    sync::Arc,
    task::{Context, Poll},
};

use tonic::{body::BoxBody, transport::Channel};
use tower::{Layer, Service, ServiceExt};
use tracing::{error, warn};

use super::authenticator::Authenticator;

/// Tower layer that adds authentication to gRPC requests
#[derive(Clone)]
pub struct AuthLayer {
    authenticator: Arc<Authenticator>,
    channel: Channel,
}

impl AuthLayer {
    pub fn new(authenticator: Arc<Authenticator>, channel: Channel) -> Self {
        Self {
            authenticator,
            channel,
        }
    }
}

impl<S> Layer<S> for AuthLayer {
    type Service = AuthService<S>;

    fn layer(&self, inner: S) -> Self::Service {
        AuthService {
            inner,
            authenticator: self.authenticator.clone(),
            channel: self.channel.clone(),
        }
    }
}

/// Tower service that intercepts requests to add authentication
#[derive(Clone)]
pub struct AuthService<S> {
    inner: S,
    authenticator: Arc<Authenticator>,
    channel: Channel,
}

impl<S: std::fmt::Debug> std::fmt::Debug for AuthService<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AuthService")
            .field("inner", &self.inner)
            .field("authenticator", &self.authenticator)
            .field("channel", &"<Channel>")
            .finish()
    }
}

impl<S> Service<http::Request<BoxBody>> for AuthService<S>
where
    S: Service<http::Request<BoxBody>, Response = http::Response<BoxBody>> + Clone + Send + 'static,
    S::Future: Send + 'static,
    S::Error: Into<Box<dyn std::error::Error + Send + Sync>> + Send,
{
    type Response = S::Response;
    type Error = S::Error;
    type Future = std::pin::Pin<
        Box<dyn std::future::Future<Output = Result<Self::Response, Self::Error>> + Send>,
    >;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, mut request: http::Request<BoxBody>) -> Self::Future {
        let authenticator = self.authenticator.clone();
        let channel = self.channel.clone();
        let mut inner = self.inner.clone();

        Box::pin(async move {
            // Get credentials and add auth header
            match authenticator.get_credentials(channel.clone()).await {
                Ok(creds) => {
                    let header_key = authenticator.get_header_key().await;
                    let token_value = format!(
                        "Bearer {}",
                        authenticator.bearer_token(&creds, request.headers())
                    );

                    warn!("Adding auth header: {}", header_key);

                    // Insert the authorization header
                    if let Ok(header_value) = token_value.parse::<http::HeaderValue>() {
                        request
                            .headers_mut()
                            .insert(http::header::AUTHORIZATION, header_value);
                    } else {
                        warn!("Failed to parse auth token as header value");
                    }
                }
                Err(e) if authenticator.fails_closed() => {
                    // Answer in the server's place, with the reason. The caller sees a refusal it
                    // can tell from one the control plane made (`credentials_unavailable`).
                    warn!("Failed to get credentials, not sending the request: {}", e);
                    let refusal =
                        tonic::Status::unauthenticated(format!("{CREDENTIALS_UNAVAILABLE}: {e}"));
                    return Ok(refusal.into_http());
                }
                Err(e) => {
                    warn!("Failed to get credentials: {}", e);
                    // Continue without auth - let the server reject it
                }
            }

            if let Err(e) = inner.ready().await {
                error!("Inner service failed to become ready!!!");
                // Return the error from the inner service's ready check
                return Err(e);
            }

            // Make the request
            let result = inner.call(request).await;

            // Check for 401/Unauthenticated and refresh credentials for next time
            if let Ok(ref response) = result {
                if is_unauthenticated(response.status(), response.headers()) {
                    warn!("Request was refused as unauthenticated, refreshing credentials for next request");

                    // Refresh credentials in background so next request will have fresh creds
                    if let Err(e) = authenticator.refresh_credentials(channel.clone()).await {
                        warn!("Failed to refresh credentials: {}", e);
                    }
                }
            }

            result
        })
    }
}

/// Starts the message of the refusal this layer answers with when it could get no credentials to
/// send, so the request never left the pod.
pub const CREDENTIALS_UNAVAILABLE: &str = "No credentials to send";

/// The reason this layer could get no credentials, when `status` is its own refusal and not one
/// the control plane made.
pub fn credentials_unavailable(status: &tonic::Status) -> Option<&str> {
    if status.code() != tonic::Code::Unauthenticated {
        return None;
    }
    status
        .message()
        .strip_prefix(CREDENTIALS_UNAVAILABLE)
        .map(|rest| rest.trim_start_matches(": "))
}

/// gRPC status code 16, UNAUTHENTICATED.
const GRPC_UNAUTHENTICATED: &str = "16";

/// Whether the control plane refused the request's credentials: an HTTP 401, or a gRPC response
/// with no body whose status is in its headers. A proxy in front of the control plane answers a
/// gRPC request the second way, with HTTP 200.
fn is_unauthenticated(status: http::StatusCode, headers: &http::HeaderMap) -> bool {
    status == http::StatusCode::UNAUTHORIZED
        || headers
            .get("grpc-status")
            .is_some_and(|code| code.as_bytes() == GRPC_UNAUTHENTICATED.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn headers(grpc_status: Option<&str>) -> http::HeaderMap {
        let mut headers = http::HeaderMap::new();
        if let Some(code) = grpc_status {
            headers.insert("grpc-status", code.parse().unwrap());
        }
        headers
    }

    #[test]
    fn an_http_401_is_unauthenticated() {
        assert!(is_unauthenticated(
            http::StatusCode::UNAUTHORIZED,
            &headers(None)
        ));
    }

    #[test]
    fn a_grpc_unauthenticated_status_in_the_headers_is_unauthenticated() {
        assert!(is_unauthenticated(
            http::StatusCode::OK,
            &headers(Some("16"))
        ));
    }

    #[test]
    fn other_responses_are_not() {
        assert!(!is_unauthenticated(http::StatusCode::OK, &headers(None)));
        assert!(!is_unauthenticated(
            http::StatusCode::OK,
            &headers(Some("0"))
        ));
        assert!(!is_unauthenticated(
            http::StatusCode::OK,
            &headers(Some("7"))
        ));
        assert!(!is_unauthenticated(
            http::StatusCode::FORBIDDEN,
            &headers(None)
        ));
    }

    /// A token command that fails: the request is not sent, and the caller is told why.
    #[tokio::test]
    async fn a_failed_token_command_refuses_the_request_without_sending_it() {
        use std::sync::atomic::{AtomicBool, Ordering};

        use crate::auth::ExternalCommandAuthenticator;

        let command = vec![
            "sh".to_string(),
            "-c".to_string(),
            "echo 'no identity available' >&2; exit 3".to_string(),
        ];
        let authenticator: Authenticator =
            ExternalCommandAuthenticator::new(command).unwrap().into();
        let channel = tonic::transport::Endpoint::from_static("http://localhost:1").connect_lazy();
        let sent = Arc::new(AtomicBool::new(false));
        let inner_sent = sent.clone();
        let inner = tower::service_fn(move |_request: http::Request<BoxBody>| {
            let inner_sent = inner_sent.clone();
            async move {
                inner_sent.store(true, Ordering::SeqCst);
                Ok::<_, std::convert::Infallible>(http::Response::new(tonic::body::empty_body()))
            }
        });
        let mut service = AuthLayer::new(Arc::new(authenticator), channel).layer(inner);

        let response = service
            .call(http::Request::new(tonic::body::empty_body()))
            .await
            .unwrap();

        assert!(!sent.load(Ordering::SeqCst), "the request must not be sent");
        let status = tonic::Status::from_header_map(response.headers()).expect("a gRPC status");
        let reason = credentials_unavailable(&status).expect("this layer's own refusal");
        assert!(reason.contains("`sh`"), "{reason}");
        assert!(reason.contains("no identity available"), "{reason}");
    }

    #[test]
    fn a_refusal_from_the_control_plane_is_not_taken_for_this_layers() {
        assert!(
            credentials_unavailable(&tonic::Status::unauthenticated("token is expired")).is_none()
        );
        assert!(credentials_unavailable(&tonic::Status::permission_denied(
            CREDENTIALS_UNAVAILABLE
        ))
        .is_none());
    }
}
