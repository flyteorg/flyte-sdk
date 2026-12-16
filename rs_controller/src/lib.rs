#![allow(clippy::too_many_arguments)]

// Core modules - public for use by binaries and other crates
pub mod action;
pub mod auth;
pub mod core;
pub mod error;
mod informer;
pub mod tls;

// Python bindings - thin wrappers around core types
use std::sync::Arc;

use flyteidl2::flyteidl::common::{ActionIdentifier, RunIdentifier};
use prost::Message;
use pyo3::{exceptions, prelude::*, types::PyAny};
use pyo3_async_runtimes::tokio::future_into_py;
use tracing::{error, info, warn};
use tracing_subscriber::FmtSubscriber;

use crate::{
    action::{Action, ActionType},
    core::CoreBaseController,
    error::ControllerError,
};

// Python error conversions
impl From<ControllerError> for PyErr {
    fn from(err: ControllerError) -> Self {
        exceptions::PyRuntimeError::new_err(err.to_string())
    }
}

impl From<crate::auth::AuthConfigError> for PyErr {
    fn from(err: crate::auth::AuthConfigError) -> Self {
        exceptions::PyRuntimeError::new_err(err.to_string())
    }
}

/// Base class for RemoteController to eventually inherit from
#[pyclass(subclass)]
struct BaseController(Arc<CoreBaseController>);

#[pymethods]
impl BaseController {
    #[new]
    #[pyo3(signature = (*, endpoint=None, workers=None, workload_token=false, auth_command=None, ca_cert_pem=None))]
    fn new(
        endpoint: Option<String>,
        workers: Option<usize>,
        workload_token: bool,
        auth_command: Option<Vec<String>>,
        ca_cert_pem: Option<Vec<u8>>,
    ) -> PyResult<Self> {
        let workers = workers.unwrap_or(20);
        // Trust these certificates for the control plane in place of the system roots (a private
        // CA, or the control plane's own chain when the pod is told not to verify it).
        tls::set_trusted_ca_pem(ca_cert_pem).map_err(exceptions::PyValueError::new_err)?;
        if workload_token && auth_command.is_some() {
            return Err(exceptions::PyValueError::new_err(
                "workload_token and auth_command are two ways to authenticate; pass one",
            ));
        }
        let core_base = match endpoint {
            Some(ep) if auth_command.is_some() => {
                info!(
                    "Creating controller wrapper with endpoint {:?}, a token command and {} workers",
                    ep, workers
                );
                CoreBaseController::new_with_external_command(
                    ep,
                    auth_command.unwrap_or_default(),
                    workers,
                )?
            }
            None if auth_command.is_some() => {
                return Err(exceptions::PyValueError::new_err(
                    "auth_command auth needs an endpoint",
                ));
            }
            Some(ep) if workload_token => {
                info!(
                    "Creating controller wrapper with endpoint {:?}, a workload token and {} workers",
                    ep, workers
                );
                CoreBaseController::new_with_workload_token(ep, workers)?
            }
            Some(ep) => {
                info!(
                    "Creating controller wrapper with endpoint {:?} and {} workers",
                    ep, workers
                );
                CoreBaseController::new_without_auth(ep, workers)?
            }
            None if workload_token => {
                return Err(exceptions::PyValueError::new_err(
                    "workload_token auth needs an endpoint",
                ));
            }
            None => {
                info!(
                    "Creating controller wrapper from _UNION_EAGER_API_KEY env var with {} workers",
                    workers
                );
                CoreBaseController::new_with_auth(workers)?
            }
        };
        Ok(BaseController(core_base))
    }

    /// `async def submit(self, action: Action) -> Action`
    ///
    /// Enqueue `action`.
    fn submit_action<'py>(&self, py: Python<'py>, action: Action) -> PyResult<Bound<'py, PyAny>> {
        let real_base = self.0.clone();
        let py_fut = future_into_py(py, async move {
            let action_id = action.action_id.clone();
            real_base.submit_action(action).await.map_err(|e| {
                error!("Error submitting action {:?}: {:?}", action_id, e);
                exceptions::PyRuntimeError::new_err(format!("Failed to submit action: {}", e))
            })
        });
        py_fut
    }

    /// `async def start_action(self, action: Action) -> None`
    ///
    /// Enqueue `action` without waiting for it.
    fn start_action<'py>(&self, py: Python<'py>, action: Action) -> PyResult<Bound<'py, PyAny>> {
        let real_base = self.0.clone();
        future_into_py(py, async move {
            let action_id = action.action_id.clone();
            real_base.start_action(action).await.map_err(|e| {
                error!("Error starting action {:?}: {:?}", action_id, e);
                exceptions::PyRuntimeError::new_err(format!("Failed to start action: {}", e))
            })
        })
    }

    /// `async def wait_for_action_ready(self, action: Action) -> Action`
    ///
    /// Wait for a started action to have an address, or to go terminal first.
    fn wait_for_action_ready<'py>(
        &self,
        py: Python<'py>,
        action: Action,
    ) -> PyResult<Bound<'py, PyAny>> {
        let real_base = self.0.clone();
        future_into_py(py, async move {
            let run_id = action.get_run_identifier();
            let name = action.action_id.name.clone();
            real_base
                .wait_for_action_ready(&run_id, &action.parent_action_name, &name)
                .await
                .map_err(|e| {
                    error!("Error waiting for action {} to be ready: {:?}", name, e);
                    exceptions::PyRuntimeError::new_err(format!(
                        "Failed waiting for action to be ready: {}",
                        e
                    ))
                })
        })
    }

    fn cancel_action<'py>(&self, py: Python<'py>, action: Action) -> PyResult<Bound<'py, PyAny>> {
        let real_base = self.0.clone();
        let mut a = action.clone();
        let py_fut = future_into_py(py, async move {
            real_base.cancel_action(&mut a).await.map_err(|e| {
                error!("Error cancelling action {:?}: {:?}", action.action_id, e);
                exceptions::PyRuntimeError::new_err(format!("Failed to cancel action: {}", e))
            })
        });
        py_fut
    }

    // todo: what happens if we change this to async?
    fn get_action<'py>(
        &self,
        py: Python<'py>,
        // action_id: ActionIdentifier,
        action_id_bytes: &[u8],
        parent_action_name: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let real_base = self.0.clone();
        let action_id = ActionIdentifier::decode(action_id_bytes).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "Failed to decode ActionIdentifier: {}",
                e
            ))
        })?;
        let py_fut = future_into_py(py, async move {
            real_base
                .get_action(action_id.clone(), parent_action_name.as_str())
                .await
                .map_err(|e| {
                    error!("Error getting action {:?}: {:?}", action_id, e);
                    exceptions::PyRuntimeError::new_err(format!("Failed to cancel action: {}", e))
                })
        });
        py_fut
    }

    fn finalize_parent_action<'py>(
        &self,
        py: Python<'py>,
        // run_id: RunIdentifier,
        run_id_bytes: &[u8],
        parent_action_name: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let base = self.0.clone();
        let parent_action_string = parent_action_name.to_string();
        let run_id = RunIdentifier::decode(run_id_bytes).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "Failed to decode RunIdentifier: {}",
                e
            ))
        })?;
        let py_fut = future_into_py(py, async move {
            base.finalize_parent_action(&run_id, &parent_action_string)
                .await;
            warn!("Parent action finalize: {}", parent_action_string);
            Ok(())
        });
        py_fut
    }

    fn watch_for_errors<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let base = self.0.clone();
        let py_fut = future_into_py(py, async move {
            base.watch_for_errors().await.map_err(|e| {
                error!("Controller watch_for_errors detected failure: {:?}", e);
                exceptions::PyRuntimeError::new_err(format!(
                    "Controller watch ended with failure: {}",
                    e
                ))
            })
        });
        py_fut
    }
}

#[pymodule]
fn flyte_controller_base(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        // Check if running remotely by checking if FLYTE_INTERNAL_EXECUTION_PROJECT is set
        let is_remote = std::env::var("FLYTE_INTERNAL_EXECUTION_PROJECT").is_ok();
        let is_rich_logging_disabled = std::env::var("DISABLE_RICH_LOGGING").is_ok();
        let disable_ansi = is_remote || is_rich_logging_disabled;

        let subscriber = FmtSubscriber::builder()
            .with_max_level(tracing::Level::DEBUG)
            .with_ansi(!disable_ansi)
            .finish();
        tracing::subscriber::set_global_default(subscriber)
            .expect("Failed to set global tracing subscriber");
    });

    m.add_class::<BaseController>()?;
    m.add_class::<Action>()?;
    m.add_class::<ActionType>()?;
    Ok(())
}
