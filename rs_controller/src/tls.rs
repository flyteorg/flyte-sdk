//! Which certificate authorities the controller trusts when it connects to the control plane.
//!
//! By default it trusts the system roots. A deployment whose control plane presents a certificate
//! they cannot verify (a private CA, or a self-signed certificate the pod is told to accept) passes
//! the certificates to trust instead, as the Python client does. The gRPC channel, which only ever
//! talks to the control plane, then trusts exactly those.
//!
//! The token exchange sends the client secret, and its endpoint is whatever the control plane's
//! OAuth2 metadata names. When that is the control plane itself, it trusts the given certificates
//! too. When it is anywhere else (a separate identity provider), it trusts the built-in roots
//! only, as it does with no certificates given: the control plane's certificates say nothing about
//! another host, and must not be able to vouch for one.

use std::sync::RwLock;

use tonic::transport::{Certificate, ClientTlsConfig};

static TRUSTED_CA_PEM: RwLock<Option<Vec<u8>>> = RwLock::new(None);
/// The control plane the gRPC channel connects to, as a URL.
static CONTROL_PLANE: RwLock<Option<String>> = RwLock::new(None);

/// Trust exactly the certificates in `pem` (one or more PEM blocks), or the system roots for `None`.
pub fn set_trusted_ca_pem(pem: Option<Vec<u8>>) -> Result<(), String> {
    if let Some(pem) = &pem {
        let certs = reqwest::Certificate::from_pem_bundle(pem)
            .map_err(|e| format!("ca_cert_pem is not PEM certificates: {e}"))?;
        if certs.is_empty() {
            return Err("ca_cert_pem holds no certificate".to_string());
        }
    }
    *TRUSTED_CA_PEM.write().unwrap_or_else(|e| e.into_inner()) = pem;
    Ok(())
}

fn trusted_ca_pem() -> Option<Vec<u8>> {
    TRUSTED_CA_PEM
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

/// TLS settings for the gRPC channel.
pub fn client_tls_config() -> ClientTlsConfig {
    match trusted_ca_pem() {
        Some(pem) => ClientTlsConfig::new().ca_certificate(Certificate::from_pem(pem)),
        None => ClientTlsConfig::new().with_native_roots(),
    }
}

/// Records the control plane the gRPC channel connects to.
pub fn set_control_plane(url: &str) {
    *CONTROL_PLANE.write().unwrap_or_else(|e| e.into_inner()) = Some(url.to_string());
}

/// Scheme, host and port of a URL, with the scheme's default port filled in.
fn origin(url: &str) -> Option<(String, String, u16)> {
    let url = url::Url::parse(url).ok()?;
    Some((
        url.scheme().to_string(),
        url.host_str()?.to_ascii_lowercase(),
        url.port_or_known_default()?,
    ))
}

/// Whether `token_endpoint` is served by the control plane itself.
fn is_control_plane(token_endpoint: &str, control_plane: Option<&str>) -> bool {
    match (origin(token_endpoint), control_plane.and_then(origin)) {
        (Some(token), Some(control_plane)) => token == control_plane,
        _ => false,
    }
}

/// An HTTP client for the token exchange at `token_endpoint`. It trusts the given certificates,
/// in addition to the built-in roots, only when the endpoint is the control plane itself.
pub fn http_client(token_endpoint: &str) -> Result<reqwest::Client, reqwest::Error> {
    let control_plane = CONTROL_PLANE
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let pem = match trusted_ca_pem() {
        Some(pem) if is_control_plane(token_endpoint, control_plane.as_deref()) => pem,
        _ => return Ok(reqwest::Client::new()),
    };
    let mut builder = reqwest::Client::builder();
    for cert in reqwest::Certificate::from_pem_bundle(&pem)? {
        builder = builder.add_root_certificate(cert);
    }
    builder.build()
}

#[cfg(test)]
mod tests {
    use super::*;

    // One test, because the setting is process-wide.
    #[test]
    fn trusted_ca_pem_is_validated_and_replaces_the_system_roots() {
        assert!(set_trusted_ca_pem(Some(b"not a certificate".to_vec())).is_err());
        assert!(set_trusted_ca_pem(Some(Vec::new())).is_err());
        assert!(trusted_ca_pem().is_none(), "a rejected value is not kept");

        let pem = include_bytes!("../testdata/ca.pem").to_vec();
        set_trusted_ca_pem(Some(pem.clone())).unwrap();
        assert_eq!(trusted_ca_pem(), Some(pem));
        set_control_plane("https://cp.internal");
        http_client("https://cp.internal/oauth2/token")
            .expect("a client that trusts the given certificate");
        http_client("https://idp.example.com/oauth/v2/token")
            .expect("a client on the built-in roots");

        set_trusted_ca_pem(None).unwrap();
        assert!(trusted_ca_pem().is_none());
    }

    #[test]
    fn the_given_certificates_reach_the_token_exchange_only_at_the_control_plane() {
        let cp = Some("https://cp.internal");
        assert!(is_control_plane("https://cp.internal/oauth2/token", cp));
        assert!(is_control_plane("https://CP.internal:443/oauth2/token", cp));
        assert!(is_control_plane(
            "https://cp.internal:8443/token",
            Some("https://cp.internal:8443")
        ));

        // A separate identity provider, another port, a subdomain or plaintext is not it.
        assert!(!is_control_plane(
            "https://idp.example.com/oauth/v2/token",
            cp
        ));
        assert!(!is_control_plane(
            "https://cp.internal:8443/oauth2/token",
            cp
        ));
        assert!(!is_control_plane(
            "https://auth.cp.internal/oauth2/token",
            cp
        ));
        assert!(!is_control_plane("http://cp.internal:443/oauth2/token", cp));
        // Unknown or unparsable: not it.
        assert!(!is_control_plane("https://cp.internal/oauth2/token", None));
        assert!(!is_control_plane("not a url", cp));
        assert!(!is_control_plane(
            "https://cp.internal/token",
            Some("cp.internal")
        ));
    }
}
