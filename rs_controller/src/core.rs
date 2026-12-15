//! Core controller implementation - Pure Rust, no PyO3 dependencies
//! This module can be used by both Python bindings and standalone Rust binaries

// The delegating client wrappers below mirror tonic's generated client API, whose error
// type is tonic::Status (~176 bytes). Boxing it would diverge from the tonic interface at
// every call site for no gain. Clippy 1.98 extended result_large_err to async fns, which
// is what started flagging these signatures.
#![allow(clippy::result_large_err)]

use std::{sync::Arc, time::Duration};

use flyteidl2::{
    flyteidl::{
        actions::{
            self as actions_pb, action as actions_action,
            actions_service_client::ActionsServiceClient, AbortRequest, AbortResponse,
            EnqueueRequest, EnqueueResponse, WatchForUpdatesRequest, WatchForUpdatesResponse,
        },
        common::{ActionIdentifier, RunIdentifier},
        task::TaskIdentifier,
        workflow::{
            enqueue_action_request, queue_service_client::QueueServiceClient,
            state_service_client::StateServiceClient, EnqueueActionRequest, EnqueueActionResponse,
            TaskAction, WatchRequest, WatchResponse,
        },
    },
    google,
};
use google::protobuf::StringValue;
use pyo3_async_runtimes::tokio::get_runtime;
use tokio::{
    sync::mpsc,
    time::{sleep, timeout},
};
use tonic::transport::{Channel, Endpoint};
use tower::ServiceBuilder;
use tracing::{debug, error, info, warn};

use crate::{
    action::{Action, ActionType},
    auth::{
        AuthConfig, AuthLayer, Authenticator, ClientCredentialsAuthenticator,
        ExternalCommandAuthenticator, WorkloadTokenAuthenticator,
    },
    error::{org_limit_message, ControllerError, InformerError},
    informer::{Informer, InformerCache},
};

/// HTTP/2 PING interval for every controller channel. 30s, as the Python
/// client pings.
const KEEPALIVE_INTERVAL: Duration = Duration::from_secs(30);
/// How long a PING may go unanswered before the connection is closed.
const KEEPALIVE_TIMEOUT: Duration = Duration::from_secs(20);

/// Ping the server so a connection the network drops silently is detected.
///
/// `keep_alive_while_idle` alone does nothing: tonic sends no PINGs until an
/// interval is set. Without them a watch on a dropped connection waits
/// forever, and no informer error or reconnect ever happens.
fn with_keepalive(endpoint: Endpoint) -> Endpoint {
    keepalive(endpoint, KEEPALIVE_INTERVAL, KEEPALIVE_TIMEOUT)
}

fn keepalive(endpoint: Endpoint, interval: Duration, timeout: Duration) -> Endpoint {
    endpoint
        .keep_alive_while_idle(true)
        .http2_keep_alive_interval(interval)
        .keep_alive_timeout(timeout)
}

// Helper to create TLS-configured channel
// Trusts the system roots, or the certificates given to `tls::set_trusted_ca_pem`.
pub async fn create_tls_channel(url: &'static str) -> Result<Channel, ControllerError> {
    crate::tls::set_control_plane(url);
    let endpoint = with_keepalive(
        Endpoint::from_static(url)
            .tls_config(crate::tls::client_tls_config())
            .map_err(|e| ControllerError::SystemError(format!("TLS config error: {}", e)))?,
    );

    let channel = endpoint.connect().await.map_err(ControllerError::from)?;

    Ok(channel)
}

enum ChannelType {
    Plain(tonic::transport::Channel),
    Authenticated(crate::auth::AuthService<tonic::transport::Channel>),
}

#[derive(Clone, Debug)]
pub enum StateClient {
    Plain(StateServiceClient<tonic::transport::Channel>),
    Authenticated(StateServiceClient<crate::auth::AuthService<tonic::transport::Channel>>),
}

// The three client enums here exist only to erase the Plain/Authenticated
// distinction, so each method is a drop-in replacement for the tonic client method
// it forwards to -- error type included. `clippy::result_large_err` fires because
// `tonic::Status` is 176 bytes, but boxing it in these signatures would break that
// drop-in property and make every caller unbox a `Status` it is about to hand back
// to tonic-shaped code. `ControllerError` already boxes it where it is *stored*
// (see error.rs), which is where the size actually costs something.
#[allow(clippy::result_large_err)]
impl StateClient {
    pub async fn watch(
        &mut self,
        request: impl tonic::IntoRequest<WatchRequest>,
    ) -> Result<tonic::Response<tonic::codec::Streaming<WatchResponse>>, tonic::Status> {
        match self {
            StateClient::Plain(client) => client.watch(request).await,
            StateClient::Authenticated(client) => client.watch(request).await,
        }
    }
}

#[derive(Clone, Debug)]
pub enum QueueClient {
    Plain(QueueServiceClient<tonic::transport::Channel>),
    Authenticated(QueueServiceClient<crate::auth::AuthService<tonic::transport::Channel>>),
}

#[allow(clippy::result_large_err)]
impl QueueClient {
    pub async fn enqueue_action(
        &mut self,
        request: impl tonic::IntoRequest<EnqueueActionRequest>,
    ) -> Result<tonic::Response<EnqueueActionResponse>, tonic::Status> {
        match self {
            QueueClient::Plain(client) => client.enqueue_action(request).await,
            QueueClient::Authenticated(client) => client.enqueue_action(request).await,
        }
    }
}

#[derive(Clone, Debug)]
pub enum ActionsClient {
    Plain(ActionsServiceClient<tonic::transport::Channel>),
    Authenticated(ActionsServiceClient<crate::auth::AuthService<tonic::transport::Channel>>),
}

#[allow(clippy::result_large_err)]
impl ActionsClient {
    pub async fn enqueue(
        &mut self,
        request: impl tonic::IntoRequest<EnqueueRequest>,
    ) -> Result<tonic::Response<EnqueueResponse>, tonic::Status> {
        match self {
            ActionsClient::Plain(client) => client.enqueue(request).await,
            ActionsClient::Authenticated(client) => client.enqueue(request).await,
        }
    }

    pub async fn abort(
        &mut self,
        request: impl tonic::IntoRequest<AbortRequest>,
    ) -> Result<tonic::Response<AbortResponse>, tonic::Status> {
        match self {
            ActionsClient::Plain(client) => client.abort(request).await,
            ActionsClient::Authenticated(client) => client.abort(request).await,
        }
    }

    pub async fn watch_for_updates(
        &mut self,
        request: impl tonic::IntoRequest<WatchForUpdatesRequest>,
    ) -> Result<tonic::Response<tonic::codec::Streaming<WatchForUpdatesResponse>>, tonic::Status>
    {
        match self {
            ActionsClient::Plain(client) => client.watch_for_updates(request).await,
            ActionsClient::Authenticated(client) => client.watch_for_updates(request).await,
        }
    }
}

/// Check if the unified ActionsService should be used instead of QueueService + StateService.
/// Mirrors `flyte._internal.controllers.remote._service_protocol.use_actions_service`: a reusable
/// worker pod that authenticates as itself (a `pod/` workload in `_U_WORKLOAD`) always uses it,
/// since its workload credential names each request's action from the ActionsService metadata.
pub fn use_actions_service() -> bool {
    std::env::var("_U_USE_ACTIONS")
        .map(|v| v == "1")
        .unwrap_or(false)
        || std::env::var("_U_WORKLOAD")
            .map(|w| w.starts_with("pod/"))
            .unwrap_or(false)
}

/// Build the metadata headers for ActionsService RPC calls.
pub fn actions_metadata(
    run: Option<&RunIdentifier>,
    parent_action_name: &str,
) -> tonic::metadata::MetadataMap {
    let mut metadata = tonic::metadata::MetadataMap::new();
    if let Some(run) = run {
        if let Ok(v) = run.project.parse() {
            metadata.insert("x-actions-project", v);
        }
        if let Ok(v) = run.domain.parse() {
            metadata.insert("x-actions-domain", v);
        }
        if let Ok(v) = run.name.parse() {
            metadata.insert("x-actions-run", v);
        }
    }
    if let Ok(v) = parent_action_name.parse() {
        metadata.insert("x-actions-parent-action", v);
    }
    metadata
}

/// Header an enqueue declares the controller's capabilities in. `org-limit-exceeded`: this controller fails a
/// refusal carrying OrgLimitExceeded as a user error, without retrying (`map_enqueue_error`), so the backend may
/// refuse a child of a run over an org limit before storing it. It describes this controller, not the SDK that built
/// the task.
pub const CAPABILITIES_HEADER: &str = "x-actions-capabilities";
pub const CAPABILITY_ORG_LIMIT_EXCEEDED: &str = "org-limit-exceeded";

/// `actions_metadata` plus the capabilities this controller declares, for an ActionsService enqueue.
pub fn enqueue_metadata(
    run: Option<&RunIdentifier>,
    parent_action_name: &str,
) -> tonic::metadata::MetadataMap {
    let mut metadata = actions_metadata(run, parent_action_name);
    metadata.insert(
        CAPABILITIES_HEADER,
        tonic::metadata::MetadataValue::from_static(CAPABILITY_ORG_LIMIT_EXCEEDED),
    );
    metadata
}

pub struct CoreBaseController {
    informer_cache: InformerCache,
    queue_client: QueueClient,
    /// Unified ActionsService client. `Some` when `_U_USE_ACTIONS=1`; otherwise `None` and the
    /// controller uses `queue_client` (with informer's StateService) for the legacy split path.
    actions_client: Option<ActionsClient>,
    shared_queue: mpsc::Sender<Action>,
    shared_queue_rx: Arc<tokio::sync::Mutex<mpsc::Receiver<Action>>>,
    failure_rx: Arc<std::sync::Mutex<Option<mpsc::Receiver<InformerError>>>>,
    bg_worker_handle: Arc<std::sync::Mutex<Option<tokio::task::JoinHandle<()>>>>,
    workers: usize,
}

impl CoreBaseController {
    pub fn new_with_auth(workers: usize) -> Result<Arc<Self>, ControllerError> {
        info!("Creating CoreBaseController from _UNION_EAGER_API_KEY env var (with auth) with {} workers", workers);
        // Read from env var and use auth
        let api_key = std::env::var("_UNION_EAGER_API_KEY").map_err(|_| {
            ControllerError::SystemError(
                "_UNION_EAGER_API_KEY env var must be provided".to_string(),
            )
        })?;
        let auth_config = AuthConfig::new_from_api_key(&api_key)?;
        let endpoint_url = auth_config.endpoint.clone();
        let authenticator = ClientCredentialsAuthenticator::new(auth_config).into();
        Self::new_authenticated(endpoint_url, authenticator, workers)
    }

    /// Authenticate as the run's creator with the pod's own projected service-account token
    /// (`_U_WORKLOAD_TOKEN_FILE`), naming the attempt it runs (`_U_WORKLOAD`).
    pub fn new_with_workload_token(
        endpoint: String,
        workers: usize,
    ) -> Result<Arc<Self>, ControllerError> {
        info!(
            "Creating CoreBaseController for {} with a workload token and {} workers",
            endpoint, workers
        );
        let authenticator = WorkloadTokenAuthenticator::from_env()?.into();
        Self::new_authenticated(endpoint, authenticator, workers)
    }

    /// Authenticate with an access token printed by `command` (the program and its arguments),
    /// for task pods that are issued no api key (`FLYTE_AUTH_TYPE=ExternalCommand`).
    pub fn new_with_external_command(
        endpoint: String,
        command: Vec<String>,
        workers: usize,
    ) -> Result<Arc<Self>, ControllerError> {
        info!(
            "Creating CoreBaseController for {} with a token command and {} workers",
            endpoint, workers
        );
        let authenticator = ExternalCommandAuthenticator::new(command)?.into();
        Self::new_authenticated(endpoint, authenticator, workers)
    }

    pub fn new_authenticated(
        endpoint: String,
        authenticator: Authenticator,
        workers: usize,
    ) -> Result<Arc<Self>, ControllerError> {
        let endpoint_static: &'static str = Box::leak(Box::new(endpoint.clone().into_boxed_str()));
        // shared queue
        let (shared_tx, shared_queue_rx) = mpsc::channel::<Action>(64);

        let rt = get_runtime();
        let channel = rt.block_on(async {
            let channel = if endpoint.starts_with("http://") {
                with_keepalive(Endpoint::from_static(endpoint_static))
                    .connect()
                    .await
                    .map_err(ControllerError::from)?
            } else {
                // Create TLS-configured channel
                create_tls_channel(endpoint_static).await?
            };
            let auth_channel = ServiceBuilder::new()
                .layer(AuthLayer::new(Arc::new(authenticator), channel.clone()))
                .service(channel);

            Ok::<_, ControllerError>(ChannelType::Authenticated(auth_channel))
        })?;

        let (failure_tx, failure_rx) = mpsc::channel::<InformerError>(10);

        let state_client = match &channel {
            ChannelType::Plain(ch) => StateClient::Plain(StateServiceClient::new(ch.clone())),
            ChannelType::Authenticated(ch) => {
                StateClient::Authenticated(StateServiceClient::new(ch.clone()))
            }
        };

        let queue_client = match &channel {
            ChannelType::Plain(ch) => QueueClient::Plain(QueueServiceClient::new(ch.clone())),
            ChannelType::Authenticated(ch) => {
                QueueClient::Authenticated(QueueServiceClient::new(ch.clone()))
            }
        };

        let actions_client = if use_actions_service() {
            info!("_U_USE_ACTIONS=1 set, initializing ActionsService client");
            Some(match &channel {
                ChannelType::Plain(ch) => {
                    ActionsClient::Plain(ActionsServiceClient::new(ch.clone()))
                }
                ChannelType::Authenticated(ch) => {
                    ActionsClient::Authenticated(ActionsServiceClient::new(ch.clone()))
                }
            })
        } else {
            None
        };

        let informer_cache = InformerCache::new(
            state_client.clone(),
            actions_client.clone(),
            shared_tx.clone(),
            failure_tx,
        );

        let real_base_controller = CoreBaseController {
            informer_cache,
            queue_client,
            actions_client,
            shared_queue: shared_tx,
            shared_queue_rx: Arc::new(tokio::sync::Mutex::new(shared_queue_rx)),
            failure_rx: Arc::new(std::sync::Mutex::new(Some(failure_rx))),
            bg_worker_handle: Arc::new(std::sync::Mutex::new(None)),
            workers,
        };

        let real_base_controller = Arc::new(real_base_controller);
        // Start the background worker pool
        let controller_clone = real_base_controller.clone();
        let handle = rt.spawn(async move {
            controller_clone.bg_worker_pool().await;
        });

        // Store the handle
        *real_base_controller.bg_worker_handle.lock().unwrap() = Some(handle);

        Ok(real_base_controller)
    }

    pub fn new_without_auth(
        endpoint: String,
        workers: usize,
    ) -> Result<Arc<Self>, ControllerError> {
        let endpoint_static: &'static str = Box::leak(Box::new(endpoint.clone().into_boxed_str()));
        // shared queue
        let (shared_tx, shared_queue_rx) = mpsc::channel::<Action>(64);

        let rt = get_runtime();
        let channel = rt.block_on(async {
            let chan = if endpoint.starts_with("http://") {
                let endpoint = with_keepalive(Endpoint::from_static(endpoint_static));
                endpoint.connect().await.map_err(ControllerError::from)?
            } else if endpoint.starts_with("https://") {
                // Create TLS-configured channel
                let channel = create_tls_channel(endpoint_static).await?;
                channel
            } else {
                return Err(ControllerError::SystemError(format!(
                    "Malformed endpoint {}",
                    endpoint
                )));
            };
            Ok::<_, ControllerError>(ChannelType::Plain(chan))
        })?;

        let (failure_tx, failure_rx) = mpsc::channel::<InformerError>(10);

        let state_client = match &channel {
            ChannelType::Plain(ch) => StateClient::Plain(StateServiceClient::new(ch.clone())),
            ChannelType::Authenticated(ch) => {
                StateClient::Authenticated(StateServiceClient::new(ch.clone()))
            }
        };

        let queue_client = match &channel {
            ChannelType::Plain(ch) => QueueClient::Plain(QueueServiceClient::new(ch.clone())),
            ChannelType::Authenticated(ch) => {
                QueueClient::Authenticated(QueueServiceClient::new(ch.clone()))
            }
        };

        let actions_client = if use_actions_service() {
            info!("_U_USE_ACTIONS=1 set, initializing ActionsService client");
            Some(match &channel {
                ChannelType::Plain(ch) => {
                    ActionsClient::Plain(ActionsServiceClient::new(ch.clone()))
                }
                ChannelType::Authenticated(ch) => {
                    ActionsClient::Authenticated(ActionsServiceClient::new(ch.clone()))
                }
            })
        } else {
            None
        };

        let informer_cache = InformerCache::new(
            state_client.clone(),
            actions_client.clone(),
            shared_tx.clone(),
            failure_tx,
        );

        let real_base_controller = CoreBaseController {
            informer_cache,
            queue_client,
            actions_client,
            shared_queue: shared_tx,
            shared_queue_rx: Arc::new(tokio::sync::Mutex::new(shared_queue_rx)),
            failure_rx: Arc::new(std::sync::Mutex::new(Some(failure_rx))),
            bg_worker_handle: Arc::new(std::sync::Mutex::new(None)),
            workers,
        };

        let real_base_controller = Arc::new(real_base_controller);
        // Start the background worker pool
        let controller_clone = real_base_controller.clone();
        let handle = rt.spawn(async move {
            controller_clone.bg_worker_pool().await;
        });

        // Store the handle
        *real_base_controller.bg_worker_handle.lock().unwrap() = Some(handle);

        Ok(real_base_controller)
    }

    async fn bg_worker_pool(self: Arc<Self>) {
        debug!(
            "Starting controller worker pool with {} workers on thread {:?}",
            self.workers,
            std::thread::current().name()
        );

        let mut handles = Vec::new();
        for i in 0..self.workers {
            let controller = Arc::clone(&self);
            let worker_id = format!("worker-{}", i);
            let handle = tokio::spawn(async move {
                controller.bg_worker(worker_id).await;
            });
            handles.push(handle);
        }

        // Wait for all workers to complete
        for handle in handles {
            if let Err(e) = handle.await {
                error!("Worker task failed: {:?}", e);
            }
        }
    }

    async fn bg_worker(&self, worker_id: String) {
        info!(
            "Worker {} started on thread {:?}",
            worker_id,
            std::thread::current().name()
        );
        loop {
            // Receive actions from shared queue
            let mut rx = self.shared_queue_rx.lock().await;
            match rx.recv().await {
                Some(mut action) => {
                    let run_name = action
                        .action_id
                        .run
                        .as_ref()
                        .map_or(String::from("<missing>"), |i| i.name.clone());
                    debug!(
                        "[{}] Controller worker processing action {}::{}",
                        worker_id, run_name, action.action_id.name
                    );

                    // Drop the mutex guard before processing
                    drop(rx);

                    match self
                        .process_action_with_retry(&mut action, &worker_id)
                        .await
                    {
                        Ok(_) => {}
                        Err(e) => {
                            // Unified error handling for all failures and exceed max retries
                            error!(
                                "[{}] Error in controller loop for {}::{}: {:?}",
                                worker_id, run_name, action.action_id.name, e
                            );
                            action.client_err = Some(e.to_string());

                            let opt_informer = self
                                .informer_cache
                                .get(&action.get_run_identifier(), &action.parent_action_name)
                                .await;
                            if let Some(informer) = opt_informer {
                                if let Err(set_err) = informer.set_action_client_err(&action).await
                                {
                                    error!(
                                        "Error setting error for failed action {}: {}",
                                        action.get_full_name(),
                                        set_err
                                    );
                                }
                                if let Err(fire_err) =
                                    informer.fire_completion_event(&action.action_id.name).await
                                {
                                    error!(
                                        "Error firing completion event for failed action {}: {}",
                                        action.get_full_name(),
                                        fire_err
                                    );
                                }
                            } else {
                                error!("Informer missing for action: {:?}", action.action_id);
                            }
                        }
                    }
                }
                None => {
                    warn!("Shared queue channel closed, stopping bg_worker");
                    break;
                }
            }
        }
    }

    async fn process_action_with_retry(
        &self,
        action: &mut Action,
        worker_id: &str,
    ) -> Result<(), ControllerError> {
        const MIN_BACKOFF_ON_ERR: Duration = Duration::from_millis(500);
        const MAX_BACKOFF_ON_ERR: Duration = Duration::from_secs(10);
        const MAX_RETRIES: u32 = 5;

        let run_name = action
            .action_id
            .run
            .as_ref()
            .map_or(String::from("<missing>"), |i| i.name.clone());

        match self.handle_action(action).await {
            Ok(_) => Ok(()),
            // Process action with retry logic for SlowDownError
            Err(ControllerError::SlowDownError(msg)) => {
                action.retries += 1;

                if action.retries > MAX_RETRIES {
                    // Max retries exceeded, return error to be handled by caller
                    Err(ControllerError::RuntimeError(format!(
                        "[{}] Controller failed {}::{}, system retries {} crossed threshold {}: SlowDownError: {}",
                        worker_id, run_name, action.action_id.name, action.retries, MAX_RETRIES, msg
                    )))
                } else {
                    // Calculate exponential backoff: min(MIN * 2^(retries-1), MAX)
                    let backoff_millis =
                        MIN_BACKOFF_ON_ERR.as_millis() as u64 * 2u64.pow(action.retries - 1);
                    let backoff = Duration::from_millis(backoff_millis).min(MAX_BACKOFF_ON_ERR);

                    warn!(
                        "[{}] Backing off for {:?} [retry {}/{}] on action {}::{} due to error: {}",
                        worker_id,
                        backoff,
                        action.retries,
                        MAX_RETRIES,
                        run_name,
                        action.action_id.name,
                        msg
                    );
                    sleep(backoff).await;

                    warn!(
                        "[{}] Retrying action {}::{} after backoff",
                        worker_id, run_name, action.action_id.name
                    );

                    // Re-queue the action for retry
                    self.shared_queue.send(action.clone()).await.map_err(|e| {
                        ControllerError::RuntimeError(format!(
                            "[{}] Failed to re-queue action for retry: {}",
                            worker_id, e
                        ))
                    })?;

                    Ok(())
                }
            }
            Err(e) => {
                // All other errors are propagated up immediately
                Err(e)
            }
        }
    }

    async fn handle_action(&self, action: &mut Action) -> Result<(), ControllerError> {
        if !action.started {
            // Action not started, launch it
            warn!("Action is not started, launching action {:?}", action);
            self.bg_launch(action).await?;
        } else if action.is_action_terminal() {
            // Action is terminal, fire completion event
            if let Some(arc_informer) = self
                .informer_cache
                .get(&action.get_run_identifier(), &action.parent_action_name)
                .await
            {
                debug!(
                    "handle action firing completion event for {:?}",
                    &action.action_id.name
                );
                arc_informer
                    .fire_completion_event(&action.action_id.name)
                    .await?;
            } else {
                error!(
                    "Unable to find informer to fire completion event for action: {}",
                    action.get_full_name(),
                );
                return Err(ControllerError::BadContext(format!(
                    "Informer missing for action: {} while handling.",
                    action.get_full_name()
                )));
            }
        } else if action.address.is_some() {
            // Running and addressable: wake whoever waits for it to be ready.
            if let Some(arc_informer) = self
                .informer_cache
                .get(&action.get_run_identifier(), &action.parent_action_name)
                .await
            {
                arc_informer.fire_ready_event(&action.action_id.name).await;
            }
        } else {
            // Action still in progress
            debug!("Resource {} still in progress...", action.action_id.name);
        }
        Ok(())
    }

    async fn bg_launch(&self, action: &Action) -> Result<(), ControllerError> {
        match self.launch_task(action).await {
            Ok(_) => {
                debug!("Successfully launched action: {}", action.action_id.name);
                Ok(())
            }
            Err(e) => {
                error!(
                    "Failed to launch action: {}, error: {}",
                    action.action_id.name, e
                );
                // Propagate the error as-is
                Err(e)
            }
        }
    }

    pub async fn cancel_action(&self, action: &mut Action) -> Result<(), ControllerError> {
        if action.is_action_terminal() {
            info!(
                "Action {} is already terminal, no need to cancel.",
                action.action_id.name
            );
            return Ok(());
        }

        // debug
        warn!("Cancelling action!!!: {}", action.action_id.name);
        let started = action.started;
        action.mark_cancelled();

        // Abort it server-side too, as the Python controller does, or it keeps
        // running until its parent ends. Only reachable through ActionsService.
        if started {
            if let Some(actions_client) = self.actions_client.as_ref() {
                let mut req = tonic::Request::new(AbortRequest {
                    action_id: Some(action.action_id.clone()),
                    reason: Some("cancelled by the parent task".to_string()),
                    ..Default::default()
                });
                *req.metadata_mut() =
                    actions_metadata(action.action_id.run.as_ref(), &action.parent_action_name);
                match actions_client.clone().abort(req).await {
                    Ok(_) => info!("Aborted action: {}", action.action_id.name),
                    Err(e)
                        if matches!(
                            e.code(),
                            tonic::Code::NotFound | tonic::Code::FailedPrecondition
                        ) =>
                    {
                        info!(
                            "Action {} not found, assumed completed or cancelled.",
                            action.action_id.name
                        );
                    }
                    Err(e) => {
                        return Err(ControllerError::RuntimeError(format!(
                            "Failed to abort action {}: {}",
                            action.action_id.name, e
                        )));
                    }
                }
            }
        }

        if let Some(informer) = self
            .informer_cache
            .get(&action.get_run_identifier(), &action.parent_action_name)
            .await
        {
            informer
                .fire_completion_event(&action.action_id.name)
                .await?;
        } else {
            debug!(
                "Informer missing when trying to cancel action: {}",
                action.action_id.name
            );
        }
        Ok(())
    }

    pub async fn get_action(
        &self,
        action_id: ActionIdentifier,
        parent_action_name: &str,
    ) -> Result<Option<Action>, ControllerError> {
        let run = action_id
            .run
            .as_ref()
            .ok_or(ControllerError::RuntimeError(format!(
                "Action {:?} doesn't have a run, can't get action",
                action_id
            )))?;
        let informer = self
            .informer_cache
            .get_or_create_informer(run, parent_action_name)
            .await;
        let action_name = action_id.name.clone();
        match informer.get_action(&action_name).await {
            Some(action) => Ok(Some(action)),
            None => {
                debug!("Action not found getting from action_id: {:?}", action_id);
                Ok(None)
            }
        }
    }

    /// Extract the scalar fieldu (input_uri, run_output_base, group) shared by both
    /// QueueService and ActionsService enqueue requests, regardless of action type.
    fn build_action_scalars(
        &self,
        action: &Action,
    ) -> Result<(String, String, String), ControllerError> {
        let input_uri = action
            .inputs_uri
            .clone()
            .ok_or(ControllerError::RuntimeError(format!(
                "Inputs URI missing from Action {:?}",
                action
            )))?;
        let run_output_base =
            action
                .run_output_base
                .clone()
                .ok_or(ControllerError::RuntimeError(format!(
                    "Run output base missing from Action {:?}",
                    action
                )))?;
        let group = action.group.clone().unwrap_or_default();
        Ok((input_uri, run_output_base, group))
    }

    /// Build the TaskAction for a task-type Action.
    fn build_task_action(&self, action: &Action) -> Result<TaskAction, ControllerError> {
        let task_identifier = action
            .task
            .as_ref()
            .and_then(|task| task.task_template.as_ref())
            .and_then(|task_template| task_template.id.as_ref())
            .map(|core_task_id| TaskIdentifier {
                version: core_task_id.version.clone(),
                org: core_task_id.org.clone(),
                project: core_task_id.project.clone(),
                domain: core_task_id.domain.clone(),
                name: core_task_id.name.clone(),
            })
            .ok_or(ControllerError::RuntimeError(format!(
                "TaskIdentifier missing from Action {:?}",
                action
            )))?;

        Ok(TaskAction {
            id: Some(task_identifier),
            spec: action.task.clone(),
            cache_key: action
                .cache_key
                .as_ref()
                .map(|ck| StringValue { value: ck.clone() }),
            queue: action.queue.clone().unwrap_or("".to_string()),
        })
    }

    /// Build the QueueService spec oneof based on the action's type.
    fn build_queue_spec(
        &self,
        action: &Action,
    ) -> Result<enqueue_action_request::Spec, ControllerError> {
        match action.action_type {
            ActionType::Task => Ok(enqueue_action_request::Spec::Task(
                self.build_task_action(action)?,
            )),
            ActionType::Trace => {
                let trace = action
                    .trace
                    .clone()
                    .ok_or(ControllerError::RuntimeError(format!(
                        "TraceAction missing from trace Action {:?}",
                        action
                    )))?;
                Ok(enqueue_action_request::Spec::Trace(trace))
            }
            // The legacy QueueService has no condition support server-side, so
            // fail loudly here rather than enqueue something that would be
            // silently dropped.
            ActionType::Condition => Err(ControllerError::RuntimeError(format!(
                "Condition actions require the unified ActionsService (set _U_USE_ACTIONS=1); \
                 cannot enqueue {:?} over the legacy QueueService",
                action.action_id.name
            ))),
        }
    }

    /// Build the ActionsService spec oneof based on the action's type.
    fn build_actions_spec(&self, action: &Action) -> Result<actions_action::Spec, ControllerError> {
        match action.action_type {
            ActionType::Task => Ok(actions_action::Spec::Task(self.build_task_action(action)?)),
            ActionType::Trace => {
                let trace = action
                    .trace
                    .clone()
                    .ok_or(ControllerError::RuntimeError(format!(
                        "TraceAction missing from trace Action {:?}",
                        action
                    )))?;
                Ok(actions_action::Spec::Trace(trace))
            }
            ActionType::Condition => {
                let condition = action
                    .condition
                    .clone()
                    .ok_or(ControllerError::RuntimeError(format!(
                        "ConditionAction missing from condition Action {:?}",
                        action
                    )))?;
                Ok(actions_action::Spec::Condition(condition))
            }
        }
    }

    fn create_enqueue_action_request(
        &self,
        action: &Action,
    ) -> Result<EnqueueActionRequest, ControllerError> {
        let (input_uri, run_output_base, group) = self.build_action_scalars(action)?;
        let spec = self.build_queue_spec(action)?;
        Ok(EnqueueActionRequest {
            action_id: Some(action.action_id.clone()),
            parent_action_name: Some(action.parent_action_name.clone()),
            spec: Some(spec),
            run_spec: None,
            input_uri,
            run_output_base,
            group,
            subject: String::default(), // Subject is not used in the current implementation
        })
    }

    /// Build an ActionsService EnqueueRequest.
    fn create_actions_enqueue_request(
        &self,
        action: &Action,
    ) -> Result<EnqueueRequest, ControllerError> {
        let (input_uri, run_output_base, group) = self.build_action_scalars(action)?;
        let spec = self.build_actions_spec(action)?;
        let pb_action = actions_pb::Action {
            action_id: Some(action.action_id.clone()),
            parent_action_name: Some(action.parent_action_name.clone()),
            input_uri,
            run_output_base,
            group,
            subject: String::default(),
            // Set server-side when an action is recovered from a prior run; never set by
            // clients on enqueue.
            recovered_from: None,
            // This controller does not apply overrides to an action's inputs or code.
            override_applied: false,
            // Set server-side on the root action only; never set by clients on enqueue.
            created_by: None,
            trigger: None,
            spec: Some(spec),
        };
        Ok(EnqueueRequest {
            action: Some(pb_action),
            run_spec: None,
        })
    }

    /// Map a tonic Status from an enqueue RPC into a ControllerError, applying the same
    /// retry/non-retry policy regardless of which underlying service was called.
    fn map_enqueue_error(action_name: &str, e: tonic::Status) -> Result<(), ControllerError> {
        if let Some(msg) = org_limit_message(&e) {
            // The org is at a limit (e.g. max_actions_per_run): no retry can clear it.
            Err(ControllerError::OrgLimitExceeded(msg))
        } else if let Some(reason) = crate::auth::credentials_unavailable(&e) {
            // The pod could get no credentials to send (its token command failed). Launching
            // again runs the same command; the task fails with the reason instead.
            Err(ControllerError::RuntimeError(format!(
                "AuthenticationError: {reason}"
            )))
        } else if e.code() == tonic::Code::AlreadyExists {
            info!(
                "Action {} already exists, continuing to monitor.",
                action_name
            );
            Ok(())
        } else if e.code() == tonic::Code::FailedPrecondition
            || e.code() == tonic::Code::InvalidArgument
            || e.code() == tonic::Code::NotFound
        {
            Err(ControllerError::RuntimeError(format!(
                "Precondition failed: {}",
                e
            )))
        } else {
            error!(
                "Failed to launch action: {}, backing off... details: {}",
                action_name, e
            );
            Err(ControllerError::SlowDownError(format!(
                "Failed to launch action: {}",
                e
            )))
        }
    }

    async fn launch_task(&self, action: &Action) -> Result<(), ControllerError> {
        let has_spec = match action.action_type {
            ActionType::Task => action.task.is_some(),
            ActionType::Trace => action.trace.is_some(),
            ActionType::Condition => action.condition.is_some(),
        };
        if !action.started && has_spec {
            if let Some(actions_client) = self.actions_client.as_ref() {
                // ActionsService path
                let enqueue_request = self.create_actions_enqueue_request(action)?;
                let mut req = tonic::Request::new(enqueue_request);
                *req.metadata_mut() =
                    enqueue_metadata(action.action_id.run.as_ref(), &action.parent_action_name);
                let mut client = actions_client.clone();
                match client.enqueue(req).await {
                    Ok(_) => {
                        debug!(
                            "Successfully enqueued action via ActionsService: {:?}",
                            action.action_id
                        );
                        Ok(())
                    }
                    Err(e) => Self::map_enqueue_error(&action.action_id.name, e),
                }
            } else {
                // Legacy QueueService path
                let enqueue_request = self.create_enqueue_action_request(action)?;
                let mut client = self.queue_client.clone();
                // todo: tonic doesn't seem to have wait_for_ready, or maybe the .ready is already doing this.
                match client.enqueue_action(enqueue_request).await {
                    Ok(_) => {
                        debug!(
                            "Successfully enqueued action via QueueService: {:?}",
                            action.action_id
                        );
                        Ok(())
                    }
                    Err(e) => Self::map_enqueue_error(&action.action_id.name, e),
                }
            }
        } else {
            debug!(
                "Action {} is already started or has no spec, skipping launch.",
                action.action_id.name
            );
            Ok(())
        }
    }

    /// Enqueue an action without waiting for it to finish.
    ///
    /// Pairs with [`Self::wait_for_action`]: the completion channel is registered
    /// here and parked in the informer, so the wait can be claimed later -- by
    /// this caller or another. That is what lets a condition action be created
    /// now (so it is visible, and its webhook fires) and awaited at some later
    /// point in the task.
    pub async fn start_action(&self, action: Action) -> Result<(), ControllerError> {
        let action_name = action.action_id.name.clone();
        // The first action that gets submitted determines the run_id that will be used.
        // This is obviously not going to work,

        let run_id = action
            .action_id
            .run
            .clone()
            .ok_or(ControllerError::RuntimeError(format!(
                "Run ID missing from submit action {}",
                action_name.clone()
            )))?;
        info!("Creating informer set to run_id {:?}", run_id);
        let informer: Arc<Informer> = self
            .informer_cache
            .get_or_create_informer(&action.get_run_identifier(), &action.parent_action_name)
            .await;
        informer.submit_action(action).await
    }

    /// Wait for an action started by [`Self::start_action`] to reach a terminal
    /// phase, and return its final state.
    ///
    /// The wait is bounded only for traces, which the server may never echo an
    /// update for because they are already terminal when enqueued. Tasks and
    /// conditions wait indefinitely: a condition may legitimately sit PAUSED for
    /// hours until someone signals it, and it is bounded server-side by
    /// `ConditionAction.timeout`, which arrives as a TIMED_OUT update.
    pub async fn wait_for_action(
        &self,
        run_id: &RunIdentifier,
        parent_action_name: &str,
        action_name: &str,
        action_type: ActionType,
    ) -> Result<Action, ControllerError> {
        let informer = self
            .informer_cache
            .get(run_id, parent_action_name)
            .await
            .ok_or(ControllerError::BadContext(format!(
                "Informer missing while waiting for action {}",
                action_name
            )))?;

        // A oneshot send buffers, so a completion that already fired before this
        // receiver was claimed resolves immediately rather than being lost.
        let done_rx = informer.take_completion_waiter(action_name).await.ok_or(
            ControllerError::BadContext(format!(
                "Action {} was never started, or its wait was already claimed",
                action_name
            )),
        )?;

        let bounded_wait = match action_type {
            // Recorded after the fact, so the server may never echo an update.
            ActionType::Trace => true,
            // Both run on the server's clock, and a condition may wait for a
            // human. Bounding these client-side would be wrong.
            ActionType::Task | ActionType::Condition => false,
        };

        if bounded_wait {
            // Server may not echo an ActionUpdate for trace actions, so bound the wait
            // and fire a local completion on timeout to avoid hanging the caller.
            const DEFAULT_SECS: f64 = 60.0;
            let timeout_secs = match std::env::var("_F_TRACE_COMPLETION_TIMEOUT") {
                Err(_) => DEFAULT_SECS,
                Ok(raw) => {
                    let parsed = raw.parse::<f64>().map_err(|e| {
                        ControllerError::BadContext(format!(
                            "Invalid _F_TRACE_COMPLETION_TIMEOUT={:?}: {}",
                            raw, e
                        ))
                    })?;
                    if parsed.is_finite() && parsed >= 0.0 {
                        parsed
                    } else {
                        debug!(
                            "_F_TRACE_COMPLETION_TIMEOUT={:?} not a valid duration, defaulting to {}s",
                            raw, DEFAULT_SECS
                        );
                        DEFAULT_SECS
                    }
                }
            };
            match timeout(Duration::from_secs_f64(timeout_secs), done_rx).await {
                Ok(Ok(())) => {}
                Ok(Err(_)) => {
                    return Err(ControllerError::BadContext(String::from(
                        "Failed to receive done signal from informer",
                    )));
                }
                Err(_) => {
                    warn!(
                        "Trace completion wait timed out after {}s for {}, firing local completion",
                        timeout_secs, action_name
                    );
                    informer.fire_completion_event(action_name).await?;
                }
            }
        } else {
            done_rx.await.map_err(|_| {
                ControllerError::BadContext(String::from(
                    "Failed to receive done signal from informer",
                ))
            })?;
        }
        debug!(
            "Action {} complete, looking up final value and returning",
            action_name
        );

        // get the action and return it
        let final_action = informer.get_action(action_name).await;
        let final_action = final_action.ok_or(ControllerError::BadContext(String::from(
            "Action not found after done",
        )));
        // Also remove. May be can do with prior step in the future.
        informer.remove_action(action_name).await;
        final_action
    }

    /// Wait for an action started by [`Self::start_action`] to have an address,
    /// or to go terminal first, and return its current state.
    ///
    /// Unlike [`Self::wait_for_action`], the action stays in the informer
    /// cache: it is still running, and its terminal update must still merge.
    pub async fn wait_for_action_ready(
        &self,
        run_id: &RunIdentifier,
        parent_action_name: &str,
        action_name: &str,
    ) -> Result<Action, ControllerError> {
        let informer = self
            .informer_cache
            .get(run_id, parent_action_name)
            .await
            .ok_or(ControllerError::BadContext(format!(
                "Informer missing while waiting for action {} to be ready",
                action_name
            )))?;
        let ready_rx =
            informer
                .take_ready_waiter(action_name)
                .await
                .ok_or(ControllerError::BadContext(format!(
                    "Action {} was never started, or its ready wait was already claimed",
                    action_name
                )))?;
        // A closed channel means the action was dropped from the cache; the
        // caller sees that as not addressable.
        let _ = ready_rx.await;
        informer
            .get_action(action_name)
            .await
            .ok_or(ControllerError::BadContext(format!(
                "Action {} not found after ready",
                action_name
            )))
    }

    /// Enqueue an action and wait for it to finish.
    ///
    /// Equivalent to [`Self::start_action`] followed by [`Self::wait_for_action`];
    /// behavior for tasks and traces is unchanged.
    pub async fn submit_action(&self, action: Action) -> Result<Action, ControllerError> {
        let action_name = action.action_id.name.clone();
        let parent_action_name = action.parent_action_name.clone();
        let action_type = action.action_type;
        // Read the run id the same way `start_action` does rather than via
        // `get_run_identifier`, which panics when it is absent -- a missing run id
        // must stay a returned error.
        let run_id = action
            .action_id
            .run
            .clone()
            .ok_or(ControllerError::RuntimeError(format!(
                "Run ID missing from submit action {}",
                action_name
            )))?;

        self.start_action(action).await?;
        self.wait_for_action(&run_id, &parent_action_name, &action_name, action_type)
            .await
    }

    pub async fn finalize_parent_action(&self, run_id: &RunIdentifier, parent_action_name: &str) {
        let opt_informer = self.informer_cache.remove(run_id, parent_action_name).await;
        match opt_informer {
            Some(informer) => {
                informer.stop().await;
            }
            None => {
                warn!(
                    "No informer found when finalizing parent action {}",
                    parent_action_name
                );
            }
        }
    }

    pub async fn watch_for_errors(&self) -> Result<(), ControllerError> {
        // Take ownership of both (can only be called once)
        let handle = self.bg_worker_handle.lock().unwrap().take();
        let failure_rx = self.failure_rx.lock().unwrap().take();

        match (handle, failure_rx) {
            (Some(handle), Some(mut rx)) => {
                // Race bg_worker completion vs informer errors
                tokio::select! {
                    // bg_worker completed or panicked
                    result = handle => {
                        match result {
                            Ok(_) => {
                                error!("Background worker exited unexpectedly");
                                Err(ControllerError::RuntimeError(
                                    "Background worker exited unexpectedly".to_string(),
                                ))
                            }
                            Err(e) if e.is_panic() => {
                                error!("Background worker panicked: {:?}", e);
                                Err(ControllerError::RuntimeError(format!(
                                    "Background worker panicked: {:?}",
                                    e
                                )))
                            }
                            Err(e) => {
                                error!("Background worker was cancelled: {:?}", e);
                                Err(ControllerError::RuntimeError(format!(
                                    "Background worker cancelled: {:?}",
                                    e
                                )))
                            }
                        }
                    }

                    // Informer error received
                    informer_err = rx.recv() => {
                        match informer_err {
                            Some(err) => {
                                error!("Informer error received: {:?}", err);
                                Err(ControllerError::Informer(err))
                            }
                            None => {
                                error!("Informer error channel closed unexpectedly");
                                Err(ControllerError::RuntimeError(
                                    "Informer error channel closed unexpectedly".to_string(),
                                ))
                            }
                        }
                    }
                }
            }
            _ => Err(ControllerError::RuntimeError(
                "watch_for_errors already called or resources not available".to_string(),
            )),
        }
    }
}

#[cfg(test)]
mod map_enqueue_error_tests {
    use prost::Message;

    use super::*;
    use crate::error::RpcStatus;

    #[test]
    fn a_failed_token_command_fails_the_launch_with_its_reason_and_is_not_retried() {
        let refusal = tonic::Status::unauthenticated(format!(
            "{}: The token command `mint-token` failed (exit status: 3): no identity available",
            crate::auth::CREDENTIALS_UNAVAILABLE
        ));
        match CoreBaseController::map_enqueue_error("a1", refusal) {
            Err(ControllerError::RuntimeError(msg)) => {
                assert!(msg.starts_with("AuthenticationError: "), "{msg}");
                assert!(msg.contains("`mint-token`"), "{msg}");
                assert!(msg.contains("no identity available"), "{msg}");
            }
            other => panic!("expected a non-retryable error, got {other:?}"),
        }
    }

    #[test]
    fn a_refusal_from_the_control_plane_is_still_retried() {
        // A token the control plane refused: the next attempt mints another.
        let refused = tonic::Status::unauthenticated("token is expired");
        assert!(matches!(
            CoreBaseController::map_enqueue_error("a1", refused),
            Err(ControllerError::SlowDownError(_))
        ));
    }

    #[test]
    fn enqueue_declares_it_handles_org_limit_refusals() {
        let run = RunIdentifier {
            name: "r1".to_string(),
            ..Default::default()
        };
        let metadata = enqueue_metadata(Some(&run), "parent");
        assert_eq!(
            metadata.get(CAPABILITIES_HEADER).unwrap().to_str().unwrap(),
            CAPABILITY_ORG_LIMIT_EXCEEDED
        );
        assert_eq!(
            metadata.get("x-actions-run").unwrap().to_str().unwrap(),
            "r1",
            "the routing headers are still sent"
        );
    }

    #[test]
    fn org_limit_refusal_is_not_retried_as_a_precondition_failure() {
        let details = RpcStatus {
            code: tonic::Code::FailedPrecondition as i32,
            message: "over".to_string(),
            details: vec![prost_types::Any {
                type_url: "type.googleapis.com/cloudidl.common.OrgLimitExceeded".to_string(),
                value: vec![],
            }],
        }
        .encode_to_vec();
        let status = tonic::Status::with_details(
            tonic::Code::FailedPrecondition,
            "over the cap",
            details.into(),
        );

        let err = CoreBaseController::map_enqueue_error("a1", status).unwrap_err();

        assert!(matches!(err, ControllerError::OrgLimitExceeded(ref m) if m == "over the cap"));
    }

    #[test]
    fn plain_precondition_failure_is_unchanged() {
        let err = CoreBaseController::map_enqueue_error(
            "a1",
            tonic::Status::failed_precondition("wrong shard"),
        )
        .unwrap_err();
        assert!(matches!(err, ControllerError::RuntimeError(_)));
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    };

    use flyteidl2::flyteidl::workflow::{
        state_service_server::{StateService, StateServiceServer},
        watch_response, ControlMessage, GetRequest, GetResponse, PutRequest, PutResponse,
        WatchRequest, WatchResponse,
    };
    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::{TcpListener, TcpStream},
    };
    use tonic::codegen::tokio_stream::{self, Stream, StreamExt};

    use super::*;

    /// Sends one message, then holds the stream open, as a live server does
    /// while no child changes state.
    struct QuietWatch;

    #[tonic::async_trait]
    impl StateService for QuietWatch {
        async fn put(
            &self,
            _: tonic::Request<PutRequest>,
        ) -> Result<tonic::Response<PutResponse>, tonic::Status> {
            Err(tonic::Status::unimplemented("put"))
        }
        async fn get(
            &self,
            _: tonic::Request<GetRequest>,
        ) -> Result<tonic::Response<GetResponse>, tonic::Status> {
            Err(tonic::Status::unimplemented("get"))
        }
        type WatchStream =
            std::pin::Pin<Box<dyn Stream<Item = Result<WatchResponse, tonic::Status>> + Send>>;
        async fn watch(
            &self,
            _: tonic::Request<WatchRequest>,
        ) -> Result<tonic::Response<Self::WatchStream>, tonic::Status> {
            let sentinel = WatchResponse {
                message: Some(watch_response::Message::ControlMessage(
                    ControlMessage::default(),
                )),
            };
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::once(Ok(sentinel)).chain(tokio_stream::pending()),
            )))
        }
    }

    /// Copy one direction until `dropped` is set, then swallow everything: the
    /// connection stays open but nothing gets through, as when a NAT or load
    /// balancer forgets it without sending a FIN or RST.
    async fn pipe(
        mut from: tokio::net::tcp::OwnedReadHalf,
        mut to: tokio::net::tcp::OwnedWriteHalf,
        dropped: Arc<AtomicBool>,
    ) {
        let mut buf = [0u8; 16 * 1024];
        while let Ok(n) = from.read(&mut buf).await {
            if n == 0 {
                return;
            }
            if !dropped.load(Ordering::SeqCst) && to.write_all(&buf[..n]).await.is_err() {
                return;
            }
        }
    }

    /// A proxy to `upstream` that can be made to drop traffic silently.
    async fn droppable_proxy(
        upstream: std::net::SocketAddr,
    ) -> (std::net::SocketAddr, Arc<AtomicBool>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let dropped = Arc::new(AtomicBool::new(false));
        let flag = dropped.clone();
        tokio::spawn(async move {
            while let Ok((client, _)) = listener.accept().await {
                let server = TcpStream::connect(upstream).await.unwrap();
                let (cr, cw) = client.into_split();
                let (sr, sw) = server.into_split();
                tokio::spawn(pipe(cr, sw, flag.clone()));
                tokio::spawn(pipe(sr, cw, flag.clone()));
            }
        });
        (addr, dropped)
    }

    /// Open a watch through a proxy, receive its first message, then drop the
    /// connection silently. Returns whether the next `message()` failed within
    /// `wait` (true) or was still pending (false).
    async fn watch_notices_a_silent_drop(
        endpoint: impl Fn(String) -> Endpoint,
        wait: Duration,
    ) -> bool {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let server_addr = listener.local_addr().unwrap();
        tokio::spawn(
            tonic::transport::Server::builder()
                .add_service(StateServiceServer::new(QuietWatch))
                .serve_with_incoming(tokio_stream::wrappers::TcpListenerStream::new(listener)),
        );
        let (proxy, dropped) = droppable_proxy(server_addr).await;

        let channel = endpoint(format!("http://{proxy}")).connect().await.unwrap();
        let mut client =
            flyteidl2::flyteidl::workflow::state_service_client::StateServiceClient::new(channel);
        let mut stream = client
            .watch(WatchRequest::default())
            .await
            .unwrap()
            .into_inner();
        assert!(stream.message().await.unwrap().is_some());

        dropped.store(true, Ordering::SeqCst);
        match tokio::time::timeout(wait, stream.message()).await {
            Ok(r) => {
                assert!(
                    r.is_err(),
                    "a dropped connection must surface as an error: {r:?}"
                );
                true
            }
            Err(_) => false,
        }
    }

    #[tokio::test]
    async fn keepalive_detects_a_connection_dropped_silently() {
        let short = |url: String| {
            keepalive(
                Endpoint::from_shared(url).unwrap(),
                Duration::from_millis(200),
                Duration::from_millis(500),
            )
        };
        assert!(
            watch_notices_a_silent_drop(short, Duration::from_secs(5)).await,
            "with keepalive, the watch must fail once PINGs go unanswered"
        );
    }

    /// The control: what every channel did before. Without an interval,
    /// `keep_alive_while_idle` sends nothing, and the watch waits forever.
    #[tokio::test]
    async fn without_an_interval_a_dropped_connection_hangs_the_watch() {
        let idle_only = |url: String| {
            Endpoint::from_shared(url)
                .unwrap()
                .keep_alive_while_idle(true)
        };
        assert!(!watch_notices_a_silent_drop(idle_only, Duration::from_secs(3)).await);
    }
}
