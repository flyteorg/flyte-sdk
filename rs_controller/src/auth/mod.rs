mod authenticator;
mod client_credentials;
mod config;
mod errors;
mod external_command;
mod middleware;
mod token_client;
mod workload_token;

pub use authenticator::Authenticator;
pub use client_credentials::{ClientCredentialsAuthenticator, Credentials};
pub use config::AuthConfig;
pub use errors::{AuthConfigError, TokenError};
pub use external_command::ExternalCommandAuthenticator;
pub use middleware::{credentials_unavailable, AuthLayer, AuthService, CREDENTIALS_UNAVAILABLE};
pub use token_client::{get_token, GrantType};
pub use workload_token::{
    encode_workload_credential, WorkloadTokenAuthenticator, TOKEN_FILE_ENV_VAR, WORKLOAD_ENV_VAR,
};
