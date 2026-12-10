use std::{
    process::Stdio,
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, Instant, SystemTime},
};

use tokio::{
    process::Command,
    sync::{Mutex, RwLock},
};
use tracing::debug;

use super::{
    client_credentials::Credentials,
    errors::{AuthConfigError, TokenError},
};

/// A token from a command carries no expiry the controller can read. It is used until the control
/// plane refuses it, and then minted again; this is only what `Credentials::expires_at` is set to.
const ASSUMED_LIFETIME: Duration = Duration::from_secs(365 * 24 * 60 * 60);

/// A refusal within this long of the last mint is taken to be of the token before it: requests
/// already in flight when the token was replaced are refused with the old one, and each of them
/// asks for a refresh.
const REMINT_AFTER: Duration = Duration::from_secs(5);

#[derive(Debug, Clone)]
struct Minted {
    credentials: Credentials,
    at: Instant,
}

/// Authenticates with an access token printed by a command the deployment provides
/// (`FLYTE_AUTH_TYPE=ExternalCommand`, `FLYTE_AUTH_COMMAND`), for task pods that are issued no api
/// key. The command's stdout, trimmed, is the token.
///
/// The command runs once however many requests are waiting for a token: a subprocess is costly on
/// a small pod, and concurrent ones slow each other down.
#[derive(Debug)]
pub struct ExternalCommandAuthenticator {
    command: Vec<String>,
    current: RwLock<Option<Minted>>,
    /// Counts mints, so a caller that waited behind one can tell and use its token.
    generation: AtomicU64,
    /// Held while the command runs.
    minting: Mutex<()>,
}

impl ExternalCommandAuthenticator {
    /// `command` is the program and its arguments, as the Python SDK parses `FLYTE_AUTH_COMMAND`.
    pub fn new(command: Vec<String>) -> Result<Self, AuthConfigError> {
        if command.first().is_none_or(|program| program.is_empty()) {
            return Err(AuthConfigError::EmptyTokenCommand);
        }
        Ok(Self {
            command,
            current: RwLock::new(None),
            generation: AtomicU64::new(0),
            minting: Mutex::new(()),
        })
    }

    async fn run(&self) -> Result<String, TokenError> {
        let program = &self.command[0];
        let output = Command::new(program)
            .args(&self.command[1..])
            .stdin(Stdio::null())
            .kill_on_drop(true)
            .output()
            .await
            .map_err(|e| {
                TokenError::AuthError(format!("Cannot run the token command `{program}`: {e}"))
            })?;
        if !output.status.success() {
            return Err(TokenError::AuthError(format!(
                "The token command `{program}` failed ({}): {}",
                output.status,
                String::from_utf8_lossy(&output.stderr).trim()
            )));
        }
        let token = String::from_utf8_lossy(&output.stdout).trim().to_string();
        if token.is_empty() {
            return Err(TokenError::AuthError(format!(
                "The token command `{program}` printed no token"
            )));
        }
        Ok(token)
    }

    /// Run the command and keep its token, unless a mint finished since `seen` was read: the
    /// caller waited behind that one, and uses its token.
    async fn mint(&self, seen: u64) -> Result<Credentials, TokenError> {
        let _minting = self.minting.lock().await;
        if self.generation.load(Ordering::SeqCst) != seen {
            if let Some(minted) = self.current.read().await.as_ref() {
                return Ok(minted.credentials.clone());
            }
        }
        let credentials = Credentials {
            access_token: self.run().await?,
            refresh_token: None,
            expires_at: SystemTime::now() + ASSUMED_LIFETIME,
        };
        debug!("Minted a token with `{}`", self.command[0]);
        *self.current.write().await = Some(Minted {
            credentials: credentials.clone(),
            at: Instant::now(),
        });
        self.generation.fetch_add(1, Ordering::SeqCst);
        Ok(credentials)
    }

    /// The current token, minted on first use.
    pub async fn get_credentials(&self) -> Result<Credentials, TokenError> {
        let seen = self.generation.load(Ordering::SeqCst);
        if let Some(minted) = self.current.read().await.as_ref() {
            return Ok(minted.credentials.clone());
        }
        self.mint(seen).await
    }

    /// Mint a new token (after the control plane refused a request).
    pub async fn refresh_credentials(&self) -> Result<(), TokenError> {
        let seen = self.generation.load(Ordering::SeqCst);
        if let Some(minted) = self.current.read().await.as_ref() {
            if minted.at.elapsed() < REMINT_AFTER {
                return Ok(());
            }
        }
        self.mint(seen).await.map(|_| ())
    }
}

#[cfg(test)]
mod tests {
    use std::{path::PathBuf, sync::Arc};

    use super::*;

    /// Minimal self-cleaning temp dir, to avoid a dev-dependency.
    struct Dir(PathBuf);

    impl Dir {
        fn new() -> Self {
            use std::sync::atomic::AtomicUsize;
            static N: AtomicUsize = AtomicUsize::new(0);
            let path = std::env::temp_dir().join(format!(
                "external-command-test-{}-{}",
                std::process::id(),
                N.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&path).unwrap();
            Dir(path)
        }

        /// How many times the counting command has run.
        fn runs(&self) -> usize {
            std::fs::read_to_string(self.0.join("runs"))
                .map(|runs| runs.lines().count())
                .unwrap_or(0)
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn sh(script: &str) -> ExternalCommandAuthenticator {
        ExternalCommandAuthenticator::new(vec!["sh".into(), "-c".into(), script.into()]).unwrap()
    }

    /// A command that records each run in `dir`, takes a moment (as a real one does), and prints
    /// `token-<run number>` with whitespace around it.
    fn counting(dir: &Dir) -> ExternalCommandAuthenticator {
        let runs = dir.0.join("runs");
        sh(&format!(
            "echo run >> {runs}; sleep 0.2; echo \"  token-$(wc -l < {runs} | tr -d ' ')  \"",
            runs = runs.display()
        ))
    }

    #[test]
    fn an_empty_command_is_refused() {
        assert!(matches!(
            ExternalCommandAuthenticator::new(vec![]),
            Err(AuthConfigError::EmptyTokenCommand)
        ));
        assert!(matches!(
            ExternalCommandAuthenticator::new(vec![String::new()]),
            Err(AuthConfigError::EmptyTokenCommand)
        ));
    }

    #[tokio::test]
    async fn the_token_is_the_commands_trimmed_stdout() {
        let dir = Dir::new();
        let auth = counting(&dir);
        assert_eq!(
            auth.get_credentials().await.unwrap().access_token,
            "token-1"
        );
    }

    #[tokio::test]
    async fn the_command_runs_once_while_its_token_is_accepted() {
        let dir = Dir::new();
        let auth = counting(&dir);
        for _ in 0..3 {
            assert_eq!(
                auth.get_credentials().await.unwrap().access_token,
                "token-1"
            );
        }
        assert_eq!(dir.runs(), 1);
    }

    #[tokio::test]
    async fn requests_waiting_for_the_first_token_share_one_run() {
        let dir = Dir::new();
        let auth = Arc::new(counting(&dir));
        let waiting: Vec<_> = (0..8)
            .map(|_| {
                let auth = auth.clone();
                tokio::spawn(async move { auth.get_credentials().await.unwrap().access_token })
            })
            .collect();
        for token in waiting {
            assert_eq!(token.await.unwrap(), "token-1");
        }
        assert_eq!(dir.runs(), 1);
    }

    #[tokio::test]
    async fn a_refusal_mints_a_new_token() {
        let dir = Dir::new();
        let auth = counting(&dir);
        auth.get_credentials().await.unwrap();
        // Age the token past the window in which a refusal is taken to be of the one before it.
        auth.current.write().await.as_mut().unwrap().at = Instant::now() - REMINT_AFTER;

        auth.refresh_credentials().await.unwrap();

        assert_eq!(
            auth.get_credentials().await.unwrap().access_token,
            "token-2"
        );
        assert_eq!(dir.runs(), 2);
    }

    #[tokio::test]
    async fn refusals_of_the_replaced_token_do_not_mint_again() {
        let dir = Dir::new();
        let auth = counting(&dir);
        auth.get_credentials().await.unwrap();

        // Requests in flight when the token was minted are refused with the one before it.
        for _ in 0..5 {
            auth.refresh_credentials().await.unwrap();
        }

        assert_eq!(dir.runs(), 1);
    }

    #[tokio::test]
    async fn concurrent_refusals_share_one_run() {
        let dir = Dir::new();
        let auth = Arc::new(counting(&dir));
        auth.get_credentials().await.unwrap();
        auth.current.write().await.as_mut().unwrap().at = Instant::now() - REMINT_AFTER;

        let refusals: Vec<_> = (0..8)
            .map(|_| {
                let auth = auth.clone();
                tokio::spawn(async move { auth.refresh_credentials().await.unwrap() })
            })
            .collect();
        for refusal in refusals {
            refusal.await.unwrap();
        }

        assert_eq!(dir.runs(), 2);
    }

    #[tokio::test]
    async fn a_failing_command_says_why() {
        let err = sh("echo 'no identity available' >&2; exit 3")
            .get_credentials()
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("failed"), "{err}");
        assert!(err.contains("no identity available"), "{err}");
    }

    #[tokio::test]
    async fn a_command_that_prints_nothing_is_an_error() {
        let err = sh("true").get_credentials().await.unwrap_err().to_string();
        assert!(err.contains("printed no token"), "{err}");
    }

    #[tokio::test]
    async fn a_missing_program_is_an_error() {
        let auth = ExternalCommandAuthenticator::new(vec!["no-such-token-command".into()]).unwrap();
        let err = auth.get_credentials().await.unwrap_err().to_string();
        assert!(err.contains("Cannot run the token command"), "{err}");
    }

    #[tokio::test]
    async fn a_failed_mint_is_tried_again() {
        let dir = Dir::new();
        let flag = dir.0.join("ready");
        let auth = sh(&format!(
            "test -f {flag} || exit 1; echo token",
            flag = flag.display()
        ));
        assert!(auth.get_credentials().await.is_err());
        std::fs::write(&flag, "").unwrap();
        assert_eq!(auth.get_credentials().await.unwrap().access_token, "token");
    }
}
