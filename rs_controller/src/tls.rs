//! Which certificate authorities the controller trusts when it connects to the control plane.
//!
//! By default it trusts the system roots. A deployment whose control plane presents a certificate
//! they cannot verify (a private CA, or a self-signed certificate the pod is told to accept) passes
//! the certificates to trust instead, as the Python client does. The gRPC channel, which only ever
//! talks to the control plane, then trusts exactly those. The token exchange trusts them as well
//! as the built-in roots, because its endpoint may be a separate identity provider.

use std::sync::RwLock;

use tonic::transport::{Certificate, ClientTlsConfig};

static TRUSTED_CA_PEM: RwLock<Option<Vec<u8>>> = RwLock::new(None);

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

/// An HTTP client for the token exchange. It trusts the given certificates in addition to the
/// built-in roots, not in place of them: the token endpoint is whatever the control plane's
/// OAuth2 metadata names, and is often an identity provider on a public certificate rather than
/// the control plane itself.
pub fn http_client() -> Result<reqwest::Client, reqwest::Error> {
    let Some(pem) = trusted_ca_pem() else {
        return Ok(reqwest::Client::new());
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
        http_client().expect("a client that trusts the given certificate");

        set_trusted_ca_pem(None).unwrap();
        assert!(trusted_ca_pem().is_none());
    }
}
