from __future__ import annotations

import datetime
import json
import os
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import click
from rich.console import Console, Group
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from flyte import _sentry

_CONTAINER_NAME = "flyte-devbox"
_VOLUME_NAME = "flyte-devbox"
# This path is used to store the k3s kubeconfig file, we later merge it with the default kubeconfig.
# Use the platform temp directory rather than a hardcoded "/tmp": on Windows there is no /tmp, and
# Path("/tmp/.kube") becomes the drive-relative "\tmp\.kube", which mkdir rejects outright.
_KUBE_DIR = Path(tempfile.gettempdir()) / ".kube"
_KUBECONFIG_PATH = _KUBE_DIR / "kubeconfig"
_FLYTE_DEVBOX_CONFIG_DIR = Path.home() / ".flyte" / "devbox"
_CONSOLE_PORT = 30080
_REGISTRY_PORT = 30000
_K8S_API_PORT = 6443
_PORTS = (_K8S_API_PORT, _REGISTRY_PORT, 30001, 30002, 30003, _CONSOLE_PORT, 30081)
# Ports that only work on the same host port, because the devbox's own configuration names it.
_FIXED_PORTS = {
    _REGISTRY_PORT: "images are named localhost:30000/... both on this machine and inside the devbox",
    30002: "the devbox signs upload and download URLs for localhost:30002",
    30081: "the devbox serves apps at http://<app>.localhost:30081",
}
_KUBE_CONTEXT = "flyte-devbox"


def _health_url(port: int | str = _CONSOLE_PORT) -> str:
    """
    Health endpoint of the devbox API server.

    Not `/readyz`: both are served by flyte-binary, but the object store's catch-all `/`
    ingress shadows `/readyz`, which then answers 403 on a perfectly healthy cluster.
    """
    return f"http://localhost:{port}/healthz"


def resolve_ports(specs: Sequence[str]) -> dict[int, int]:
    """
    Map each devbox port to the host port it is published on, applying `HOST_PORT:DEVBOX_PORT` overrides.
    """
    ports = {port: port for port in _PORTS}
    movable = ", ".join(str(port) for port in _PORTS if port not in _FIXED_PORTS)
    for spec in specs:
        host, _, devbox = spec.partition(":")
        if not (host.isdecimal() and devbox.isdecimal() and 1 <= int(host) <= 65535):
            raise click.BadParameter(f"'{spec}' is not HOST_PORT:DEVBOX_PORT, e.g. 31080:30080.", param_hint="--port")
        host_port, devbox_port = int(host), int(devbox)
        if devbox_port not in ports:
            raise click.BadParameter(
                f"the devbox has no port {devbox_port}. Ports that can be moved: {movable}.", param_hint="--port"
            )
        if devbox_port in _FIXED_PORTS and host_port != devbox_port:
            raise click.BadParameter(
                f"port {devbox_port} can't be moved: {_FIXED_PORTS[devbox_port]}. Ports that can be moved: {movable}.",
                param_hint="--port",
            )
        ports[devbox_port] = host_port
    for host_port in ports.values():
        users = [str(port) for port, used in ports.items() if used == host_port]
        if len(users) > 1:
            raise click.BadParameter(
                f"host port {host_port} is used for devbox ports {' and '.join(users)}.", param_hint="--port"
            )
    return ports


def _publish_specs(ports: Mapping[int, int]) -> list[str]:
    return [f"{host_port}:{devbox_port}" for devbox_port, host_port in ports.items()]


def _docker_unavailable_reason() -> str | None:
    """Return why docker cannot be used, or None if it is usable."""
    if shutil.which("docker") is None:
        return "Docker is not installed or not on PATH. Install Docker Desktop (or the Docker Engine) and try again."
    result = subprocess.run(["docker", "info"], capture_output=True, text=True, check=False)
    if result.returncode != 0:
        return f"Docker daemon is not running or not reachable. Start Docker and try again.\n{result.stderr.strip()}"
    return None


def _ensure_docker_available() -> None:
    reason = _docker_unavailable_reason()
    if reason:
        raise click.ClickException(reason)


def _emulated_platform_reason() -> str | None:
    """
    Why the devbox will not start on this host, or None if nothing is known to stop it.

    On Apple Silicon, a non-arm64 `DOCKER_DEFAULT_PLATFORM` (typically `linux/amd64`) makes Docker pull the amd64 devbox
    image and run it under Rosetta. There, containerd sees no seccomp support, so the k3s inside the devbox cannot
    create a single pod and `flyte start devbox` waits until it times out.
    """
    from flyte._internal.apple_silicon import _host

    requested = os.environ.get("DOCKER_DEFAULT_PLATFORM", "")
    if not requested or "arm64" in requested or "aarch64" in requested or not _host.is_apple_silicon():
        return None
    return (
        f"DOCKER_DEFAULT_PLATFORM is set to '{requested}' on this Apple Silicon Mac, so Docker runs the devbox image "
        "under emulation, where its k3s cannot start any pod and the devbox never becomes ready. "
        "Unset it for this command: DOCKER_DEFAULT_PLATFORM= flyte start devbox"
    )


def _is_kubectl_installed() -> bool:
    """Return True if kubectl is installed and on PATH, False otherwise."""
    return shutil.which("kubectl") is not None


def _run_docker(cmd: list[str], failure_message: str) -> subprocess.CompletedProcess:
    """Run a docker command and translate failure into a user-facing ClickException."""
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        details = (result.stderr or result.stdout or "").strip()
        raise click.ClickException(f"{failure_message}\n{details}" if details else failure_message)
    return result


def _ensure_volume(volume_name: str) -> None:
    result = _run_docker(
        ["docker", "volume", "ls", "--filter", f"name=^{volume_name}$", "--format", "{{.Name}}"],
        f"Failed to list docker volumes while checking for '{volume_name}'.",
    )
    if volume_name not in result.stdout:
        _run_docker(
            ["docker", "volume", "create", volume_name],
            f"Failed to create docker volume '{volume_name}'.",
        )


def _container_is_running(container_name: str) -> bool:
    result = _run_docker(
        ["docker", "ps", "--filter", f"name=^{container_name}$", "--format", "{{.Names}}"],
        f"Failed to query docker for container '{container_name}'.",
    )
    return container_name in result.stdout


def _container_is_paused(container_name: str) -> bool:
    result = _run_docker(
        [
            "docker",
            "ps",
            "--filter",
            f"name=^{container_name}$",
            "--filter",
            "status=paused",
            "--format",
            "{{.Names}}",
        ],
        f"Failed to query docker for paused container '{container_name}'.",
    )
    return container_name in result.stdout


def _is_local_image(image: str) -> bool:
    """Check if the image is local (no registry prefix)."""
    name = image.split(":", maxsplit=1)[0]
    return "/" not in name


def _pull_image(image: str) -> None:
    if _is_local_image(image):
        return
    result = subprocess.run(["docker", "pull", image], capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise click.ClickException(f"Failed to pull image '{image}':\n{result.stderr.strip()}")


def _run_container(
    image: str,
    is_dev_mode: bool,
    container_name: str,
    kube_dir: Path,
    flyte_devbox_config_dir: Path,
    volume_name: str,
    ports: list[str],
    gpu: bool = False,
    extra_env: dict[str, str] | None = None,
) -> None:
    cmd = [
        "docker",
        "run",
        "--detach",
        "--rm",
        "--privileged",
        "--name",
        container_name,
        "--add-host",
        "host.docker.internal:host-gateway",
        "--env",
        f"FLYTE_DEV={'True' if is_dev_mode else 'False'}",
        "--env",
        "K3S_KUBECONFIG_OUTPUT=/.kube/kubeconfig",
        "--volume",
        f"{kube_dir.resolve()}:/.kube",
        "--volume",
        f"{flyte_devbox_config_dir}:/var/lib/flyte/config",
        "--volume",
        f"{volume_name}:/var/lib/flyte/storage",
    ]
    if gpu:
        cmd.extend(["--gpus", "all"])
    for key, value in (extra_env or {}).items():
        cmd.extend(["--env", f"{key}={value}"])
    for port in ports:
        cmd.extend(["--publish", port])
    cmd.append(image)
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise click.ClickException(f"Failed to start container:\n{result.stderr.strip()}")


def _console_is_ready(url: str, timeout: float = 5.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.status == 200
    except (urllib.error.URLError, OSError):
        return False


def _wait_for_console_ready(url: str, timeout: int = 1800, poll_interval: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while True:
        if _console_is_ready(url):
            return
        if time.monotonic() > deadline:
            raise click.ClickException(f"Timed out after {timeout}s waiting for Flyte cluster ({url}).")
        time.sleep(poll_interval)


def _wait_for_kubeconfig(kubeconfig_path: Path, timeout: int = 60) -> None:
    deadline = time.monotonic() + timeout  # Set a timeout for waiting for k3s kubeconfig
    while True:
        if kubeconfig_path.exists() and kubeconfig_path.stat().st_size > 0:
            return
        if time.monotonic() > deadline:
            raise click.ClickException(f"Timed out after {timeout}s waiting for kubeconfig.")
        time.sleep(1)


def _switch_k8s_context(context: str = "flyte-devbox", namespace: str = "flyte") -> None:
    if not _is_kubectl_installed():
        console.print(
            f"[red]Warning: kubectl is not installed or not on PATH. Skipping switch to k8s context '{context}'.[/red]"
        )
        return
    try:
        subprocess.run(["kubectl", "config", "use-context", context], check=True, capture_output=True, text=True)
        subprocess.run(
            ["kubectl", "config", "set-context", "--current", f"--namespace={namespace}"],
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as e:
        msg = e.stderr.strip() if e.stderr else "Is kubectl installed?"
        click.echo(f"Warning: failed to switch k8s context to '{context}': {msg}", err=True)


def _flatten_kubeconfig(default_kubeconfig: Path, kubeconfig_path: Path) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    if default_kubeconfig.exists():
        # kubectl splits KUBECONFIG on the platform path separator -- ";" on Windows, where a
        # hardcoded ":" would instead split "C:\..." on its drive letter and fail to load either file.
        env["KUBECONFIG"] = os.pathsep.join([str(kubeconfig_path), str(default_kubeconfig)])
    else:
        env["KUBECONFIG"] = str(kubeconfig_path)
    return subprocess.run(
        ["kubectl", "config", "view", "--flatten"],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )


def _kubeconfig_merge_error(exc: BaseException) -> click.ClickException:
    """Translate a failure to read/flatten the kubeconfig into a user-facing message."""
    if isinstance(exc, subprocess.CalledProcessError):
        details = (exc.stderr or exc.stdout or "").strip()
    else:
        details = str(exc).strip()
    message = (
        "Failed to merge the devbox kubeconfig into your default kubeconfig "
        "(`kubectl config view --flatten`). The devbox cluster is running; "
        "re-run `flyte start devbox` once kubectl can read both files."
    )
    return click.ClickException(f"{message}\n{details}" if details else message)


def _set_k8s_api_port(kubeconfig: str, port: int) -> str:
    """Point the devbox's cluster in a kubeconfig at the host port its API server is published on."""
    import yaml

    config = yaml.safe_load(kubeconfig)
    # The cluster is looked up through the context: the devbox image picks its name.
    cluster = next((c["context"]["cluster"] for c in config["contexts"] if c["name"] == _KUBE_CONTEXT), None)
    for entry in config["clusters"]:
        if entry["name"] == cluster:
            entry["cluster"]["server"] = f"https://127.0.0.1:{port}"
    return yaml.safe_dump(config, sort_keys=False)


def _merge_kubeconfig(kubeconfig_path: Path, container_name: str, k8s_api_port: int = _K8S_API_PORT) -> None:
    if not _is_kubectl_installed():
        console.print(
            "[red]Warning: kubectl is not installed or not on PATH. Skipping kubeconfig merge. "
            "Install kubectl (https://kubernetes.io/docs/tasks/tools/) to interact with the devbox cluster.[/red]"
        )
        return

    default_kubeconfig = Path.home() / ".kube" / "config"
    default_kubeconfig.parent.mkdir(parents=True, exist_ok=True)

    try:
        result = _flatten_kubeconfig(default_kubeconfig, kubeconfig_path)
    except (PermissionError, subprocess.CalledProcessError) as e:
        # On Linux bind mounts, the in-container kubeconfig lands root-owned on
        # the host; kubectl then exits non-zero (CalledProcessError) rather than
        # Python raising PermissionError on open. Re-owning it to the calling user
        # only means something where POSIX uids exist -- os.getuid is absent on
        # Windows, so surface the original kubectl failure instead of crashing on it.
        if not hasattr(os, "getuid"):
            raise _kubeconfig_merge_error(e) from e
        uid, gid = os.getuid(), os.getgid()
        try:
            subprocess.run(
                ["docker", "exec", container_name, "chown", f"{uid}:{gid}", "/.kube/kubeconfig"],
                check=True,
                capture_output=True,
                text=True,
            )
            result = _flatten_kubeconfig(default_kubeconfig, kubeconfig_path)
        except (PermissionError, subprocess.CalledProcessError) as retry_err:
            raise _kubeconfig_merge_error(retry_err) from retry_err

    merged = result.stdout
    if k8s_api_port != _K8S_API_PORT:
        merged = _set_k8s_api_port(merged, k8s_api_port)

    with tempfile.NamedTemporaryFile("w", delete=False, suffix=".yaml") as tmp:
        tmp.write(merged)
        tmp_path = tmp.name

    shutil.move(tmp_path, default_kubeconfig)
    default_kubeconfig.chmod(0o600)


_STEPS = [
    ("Pulling image", "pull"),
    ("Starting container", "start"),
    ("Waiting for k3d cluster", "kubeconfig"),
    ("Merging kubeconfig", "merge"),
    ("Configuring kubectl context", "context"),
    ("Waiting for flyte cluster to be ready", "ready"),
]

_STEPS_DEV = _STEPS[:-1]  # Dev mode skips the readiness check

console = Console()


def _wait_for_devbox_ready(is_dev_mode: bool, console_port: int = _CONSOLE_PORT) -> None:
    if not is_dev_mode:
        _wait_for_console_ready(_health_url(console_port))


def stop_devbox() -> None:
    if _container_is_paused(_CONTAINER_NAME):
        console.print("[yellow]Devbox cluster is already paused.[/yellow]")
        return
    if not _container_is_running(_CONTAINER_NAME):
        console.print("[yellow]Devbox cluster is not running.[/yellow]")
        return
    subprocess.run(["docker", "pause", _CONTAINER_NAME], check=True, capture_output=True)
    if stop_apple_silicon_bridge():
        console.print("[green]Apple Silicon bridge stopped[/green] and its MLX daemons torn down.")
    console.print("[green]Devbox cluster stopped.[/green] Run [bold]flyte start devbox[/bold] to resume.")


def stop_apple_silicon_bridge() -> bool:
    """Stop the host Apple Silicon bridge, if one is running. Returns whether one was."""
    from flyte._internal.apple_silicon import _host

    return _host.stop_bridge()


def _resolve_apple_silicon(apple_silicon: bool, is_dev_mode: bool) -> int | None:
    """
    Return the Apple Silicon bridge port if this devbox gets the Apple Silicon accelerator, or None.

    It is opt-in (`--apple-silicon`), because its workloads run their code natively on this Mac. Asking for it where
    it cannot work is an error naming why, rather than a devbox without it.
    """
    from flyte._internal.apple_silicon import _host

    if not apple_silicon:
        return None
    reason = _host.apple_silicon_unavailable_reason()
    if reason is None and shutil.which("uv") is None:
        reason = _host.UV_MISSING
    if reason is None and is_dev_mode:
        reason = "the Apple Silicon bridge is not wired into dev mode (FLYTE_DEV), where flyte-binary runs on the host"
    if reason is not None:
        raise click.ClickException(f"Cannot enable the Apple Silicon accelerator: {reason}")
    return _host.DEFAULT_BRIDGE_PORT


def _start_apple_silicon_bridge(port: int) -> None:
    from flyte._internal.apple_silicon import _host

    try:
        _host.start_bridge(port)
    except RuntimeError as e:
        raise click.ClickException(f"Failed to start the Apple Silicon bridge: {e}")


def _local_ports(ports: list[str]) -> list[str]:
    """Publish every port on the loopback interface only."""
    return [f"127.0.0.1:{p}" for p in ports]


def _require_ports(container_name: str, ports: Mapping[int, int]) -> None:
    """Fail if the existing devbox isn't published on these ports: docker can't change them afterwards."""
    inspect = _inspect_container(container_name) or {}
    # The configured bindings: a paused container reports no live NetworkSettings.Ports.
    bindings = (inspect.get("HostConfig", {}) or {}).get("PortBindings") or {}
    if any(bindings.get(f"{port}/tcp", [{}])[0].get("HostPort") != str(host) for port, host in ports.items()):
        raise click.ClickException(
            "The existing devbox was created with other ports, and they can't be changed. Recreate it:\n"
            "  flyte delete devbox && flyte start devbox --port ..."
        )


def _published_on_loopback_only(container_name: str) -> bool:
    inspect = _inspect_container(container_name) or {}
    # The configured bindings: a paused container reports no live NetworkSettings.Ports.
    bindings = (inspect.get("HostConfig", {}) or {}).get("PortBindings") or {}
    host_ips = {b.get("HostIp", "") for bs in bindings.values() if bs for b in bs}
    return bool(host_ips) and host_ips <= {"127.0.0.1", "::1"}


def _require_local_only(container_name: str) -> None:
    if not _published_on_loopback_only(container_name):
        raise click.ClickException(
            "Apple Silicon workloads run their code on this Mac, so they need a devbox whose ports are reachable "
            "from this machine only, but the existing devbox publishes them on every interface. Recreate it:\n"
            "  flyte delete devbox && flyte start devbox --apple-silicon"
        )


def _restart_apple_silicon_bridge(apple_silicon_port: int | None) -> None:
    """
    (Re)start the bridge for the existing devbox: the one `--apple-silicon` asks for, or the one the devbox was created
    with, so resuming an Apple Silicon devbox does not need the flag again.
    """
    from flyte._internal.apple_silicon import _host

    env = _container_env(_inspect_container(_CONTAINER_NAME) or {})
    port = apple_silicon_port
    if port is None:
        configured = env.get("FLYTE_DEVBOX_APPLE_SILICON_PORT")
        port = int(configured) if configured else None
    if port is None:
        return
    _require_local_only(_CONTAINER_NAME)
    baked = env.get("FLYTE_DEVBOX_APPLE_SILICON_TOKEN_SECRET")
    if baked and baked != _host.read_secret():
        # The devbox's backend mints tokens from the secret it was created with; a bridge with another would refuse
        # every workload.
        raise click.ClickException(
            f"The Apple Silicon bridge secret in {_host.STATE_DIR} no longer matches the one this devbox was created "
            "with. Recreate the devbox:\n  flyte delete devbox && flyte start devbox --apple-silicon"
        )
    console.print("[cyan]Starting the Apple Silicon bridge...[/cyan]")
    _start_apple_silicon_bridge(port)


@_sentry.capture_errors
def launch_devbox(
    image_name: str,
    is_dev_mode: bool,
    gpu: bool = False,
    log_format: str = "console",
    apple_silicon: bool = False,
    ports: Mapping[int, int] | None = None,
) -> None:
    """
    Start the devbox, or resume it if it is paused.

    `ports` maps each devbox port to its host port (see `resolve_ports`). None means the defaults for a new devbox, and
    whatever it was created with for an existing one.
    """
    if apple_silicon and gpu:
        raise click.ClickException("--apple-silicon and --gpu can't be combined: the Mac has no NVIDIA GPU.")
    if apple_silicon and ports and ports[_CONSOLE_PORT] != _CONSOLE_PORT:
        raise click.ClickException(
            f"--apple-silicon can't be combined with another host port for {_CONSOLE_PORT}: workloads on this Mac "
            f"reach the devbox at localhost:{_CONSOLE_PORT}."
        )
    _ensure_docker_available()
    _ensure_volume(_VOLUME_NAME)
    apple_silicon_port = _resolve_apple_silicon(apple_silicon, is_dev_mode)
    if _container_is_paused(_CONTAINER_NAME):
        if ports is not None:
            _require_ports(_CONTAINER_NAME, ports)
        _restart_apple_silicon_bridge(apple_silicon_port)
        console.print("[cyan]Resuming paused devbox cluster...[/cyan]")
        subprocess.run(["docker", "unpause", _CONTAINER_NAME], check=True, capture_output=True)
        return

    if _container_is_running(_CONTAINER_NAME):
        console.print("[yellow]Flyte devbox cluster is already running.[/yellow]")
        if not click.confirm("Do you want to delete the existing devbox cluster and start a new one?"):
            _restart_apple_silicon_bridge(apple_silicon_port)
            return
    emulated_reason = _emulated_platform_reason()
    if emulated_reason:
        console.print(f"[yellow]{emulated_reason}[/yellow]")
        if not click.confirm("Start the devbox anyway?", default=False):
            return
    subprocess.run(["docker", "rm", "-f", _CONTAINER_NAME], check=False, capture_output=True)
    if apple_silicon_port is None:
        # A bridge left over from an earlier Apple Silicon devbox would otherwise keep running with nothing to serve.
        stop_apple_silicon_bridge()

    _KUBE_DIR.mkdir(parents=True, exist_ok=True)
    # This step makes sure that we always used the latest k3s kubeconfig file
    try:
        _KUBECONFIG_PATH.unlink(missing_ok=True)
    except PermissionError as e:
        raise click.ClickException(
            f"Permission denied removing stale kubeconfig at {_KUBECONFIG_PATH}. "
            f"Delete it manually (e.g. `sudo rm {_KUBECONFIG_PATH}`) and retry.\n{e}"
        )

    steps = _STEPS_DEV if is_dev_mode else _STEPS
    if apple_silicon_port is not None:
        # The bridge comes first: the container bakes its port and secret into the backend config at startup.
        start = steps.index(("Starting container", "start"))
        steps = [*steps[:start], ("Starting Apple Silicon bridge", "apple-silicon"), *steps[start:]]

    launch = _launch_devbox_plain if log_format == "json" else _launch_devbox_rich
    try:
        launch(
            image_name,
            is_dev_mode,
            steps,
            gpu=gpu,
            apple_silicon_port=apple_silicon_port,
            ports=ports if ports is not None else resolve_ports(()),
        )
    except BaseException:
        if apple_silicon_port is not None:
            # A bridge with no devbox would hold its port and serve nothing.
            stop_apple_silicon_bridge()
        raise


def _run_step(
    step_id: str,
    image_name: str,
    is_dev_mode: bool,
    ports: Mapping[int, int],
    gpu: bool = False,
    apple_silicon_port: int | None = None,
) -> None:
    from flyte._internal.apple_silicon import _host

    if step_id == "pull":
        _pull_image(image_name)
    elif step_id == "apple-silicon":
        assert apple_silicon_port is not None
        _start_apple_silicon_bridge(apple_silicon_port)
    elif step_id == "start":
        _run_container(
            image_name,
            is_dev_mode,
            _CONTAINER_NAME,
            _KUBE_DIR,
            _FLYTE_DEVBOX_CONFIG_DIR,
            _VOLUME_NAME,
            # Apple Silicon workloads run their code on this machine: keep the devbox unreachable from the network.
            _local_ports(_publish_specs(ports)) if apple_silicon_port is not None else _publish_specs(ports),
            gpu=gpu,
            extra_env=_host.devbox_container_env(apple_silicon_port),
        )
    elif step_id == "kubeconfig":
        _wait_for_kubeconfig(_KUBECONFIG_PATH)
    elif step_id == "merge":
        _merge_kubeconfig(_KUBECONFIG_PATH, _CONTAINER_NAME, ports[_K8S_API_PORT])
    elif step_id == "context":
        _switch_k8s_context()
    elif step_id == "ready":
        _wait_for_devbox_ready(is_dev_mode, ports[_CONSOLE_PORT])


def _create_config_command(ports: Mapping[int, int]) -> str | None:
    """The command to configure the CLI for this devbox, if `flyte create config --devbox` would miss its port."""
    from flyte.cli._create import _DEVBOX_DOMAIN, _DEVBOX_PROJECT

    if ports[_CONSOLE_PORT] == _CONSOLE_PORT:
        return None
    return (
        f"flyte create config --endpoint localhost:{ports[_CONSOLE_PORT]} --insecure "
        f"--project {_DEVBOX_PROJECT} --domain {_DEVBOX_DOMAIN} --builder local"
    )


def _apple_silicon_ready_line(apple_silicon_port: int | None) -> str | None:
    if apple_silicon_port is None:
        return None
    return (
        f'Apple Silicon bridge on 127.0.0.1:{apple_silicon_port}: request it with flyte.Resources(gpu="AppleSilicon"); '
        "these workloads run natively on this Mac, devbox ports bound to 127.0.0.1"
    )


def _launch_devbox_plain(
    image_name: str,
    is_dev_mode: bool,
    steps: list[tuple[str, str]],
    ports: Mapping[int, int],
    gpu: bool = False,
    apple_silicon_port: int | None = None,
) -> None:
    for i, (description, step_id) in enumerate(steps, 1):
        click.echo(f"[{i}/{len(steps)}] {description}...")
        _run_step(step_id, image_name, is_dev_mode, ports, gpu=gpu, apple_silicon_port=apple_silicon_port)
        click.echo(f"[{i}/{len(steps)}] {description}... done")

    click.echo("")
    if is_dev_mode:
        click.echo("Flyte dev cluster is running.")
    else:
        click.echo("Flyte devbox cluster is ready!")
        click.echo(f"  UI:             http://localhost:{ports[_CONSOLE_PORT]}/v2")
        click.echo(f"  Image Registry: localhost:{_REGISTRY_PORT}")
        if config_command := _create_config_command(ports):
            click.echo(f"  CLI config:     {config_command}")
        if apple_silicon_line := _apple_silicon_ready_line(apple_silicon_port):
            click.echo(f"  {apple_silicon_line}")


def _launch_devbox_rich(
    image_name: str,
    is_dev_mode: bool,
    steps: list[tuple[str, str]],
    ports: Mapping[int, int],
    gpu: bool = False,
    apple_silicon_port: int | None = None,
) -> None:
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        overall = progress.add_task("[bold cyan]Starting Flyte devbox cluster", total=len(steps))

        for description, step_id in steps:
            progress.update(overall, description=f"[bold cyan]{description}")
            _run_step(step_id, image_name, is_dev_mode, ports, gpu=gpu, apple_silicon_port=apple_silicon_port)
            progress.advance(overall)

    if is_dev_mode:
        console.print("[green bold]Flyte dev cluster is running.[/green bold]")
    else:
        apple_silicon_line = _apple_silicon_ready_line(apple_silicon_port)
        config_command = _create_config_command(ports)
        ui_url = f"http://localhost:{ports[_CONSOLE_PORT]}/v2"
        console.print(
            Panel(
                "[green bold]Flyte devbox cluster is ready![/green bold]\n\n"
                f"  🚀 UI:             [link={ui_url}]{ui_url}[/link]\n"
                f"  🐳 Image Registry: localhost:{_REGISTRY_PORT}"
                + (f"\n  🔧 CLI config:     {config_command}" if config_command else "")
                + (f"\n  🍎 {apple_silicon_line}" if apple_silicon_line else ""),
                title="[bold]Flyte Devbox[/bold]",
                border_style="green",
            )
        )


# Status reporting, used by `flyte get devbox`. Docker's own container states ("running",
# "paused", "exited", ...) are passed through verbatim; these two cover the rest.
_STATE_NOT_FOUND = "not-found"
_STATE_DOCKER_UNAVAILABLE = "docker-unavailable"


@dataclass
class DevboxStatus:
    """A point-in-time snapshot of the local devbox cluster."""

    state: str
    error: str | None = None
    container_id: str | None = None
    container_name: str = _CONTAINER_NAME
    created_at: str | None = None
    started_at: str | None = None
    uptime_seconds: float | None = None
    image: str | None = None
    image_id: str | None = None
    image_digest: str | None = None
    image_created: str | None = None
    image_size_bytes: int | None = None
    image_labels: dict[str, str] = field(default_factory=dict)
    dev_mode: bool = False
    gpu: bool = False
    ports: dict[str, str] = field(default_factory=dict)
    console_url: str | None = None
    endpoint: str | None = None
    registry: str | None = None
    k8s_api_url: str | None = None
    ready: bool | None = None
    cpu_percent: str | None = None
    memory_usage: str | None = None
    volume_name: str = _VOLUME_NAME
    volume_exists: bool = False
    volume_mountpoint: str | None = None
    config_dir: str = str(_FLYTE_DEVBOX_CONFIG_DIR)
    kubeconfig_path: str = str(_KUBECONFIG_PATH)
    kube_context: str | None = None
    kube_context_is_current: bool | None = None
    sdk_version: str | None = None
    # Apple Silicon accelerator: whether the container was started with the bridge wired in, and the
    # bridge's own report (running, workloads and their daemon states). None when Apple Silicon does not apply here.
    apple_silicon_enabled: bool = False
    apple_silicon: dict[str, Any] | None = None

    @property
    def is_running(self) -> bool:
        return self.state == "running"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _docker_json(cmd: list[str]) -> Any | None:
    """Run a docker command that emits JSON and return the parsed payload, or None on any failure."""
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0 or not result.stdout.strip():
        return None
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError:
        return None


def _inspect_container(container_name: str) -> dict | None:
    payload = _docker_json(["docker", "inspect", "--type", "container", container_name])
    if isinstance(payload, list) and payload:
        return payload[0]
    return None


def _inspect_image(image_ref: str) -> dict | None:
    payload = _docker_json(["docker", "image", "inspect", image_ref])
    if isinstance(payload, list) and payload:
        return payload[0]
    return None


def _inspect_volume(volume_name: str) -> dict | None:
    payload = _docker_json(["docker", "volume", "inspect", volume_name])
    if isinstance(payload, list) and payload:
        return payload[0]
    return None


def _container_stats(container_name: str) -> dict | None:
    """Return a single-shot resource usage sample for the container, or None if unavailable."""
    payload = _docker_json(["docker", "stats", "--no-stream", "--format", "{{json .}}", container_name])
    return payload if isinstance(payload, dict) else None


def _parse_docker_time(value: str | None) -> datetime.datetime | None:
    """Parse a docker RFC3339 timestamp, truncating its nanoseconds to what datetime can hold."""
    if not value or value.startswith("0001-01-01"):
        return None
    text = value.replace("Z", "+00:00")
    if "." in text:
        head, _, tail = text.partition(".")
        fraction, sign, offset = (
            tail.partition("+") if "+" in tail else (tail.partition("-") if "-" in tail else (tail, "", ""))
        )
        text = f"{head}.{fraction[:6]}{sign}{offset}"
    try:
        return datetime.datetime.fromisoformat(text)
    except ValueError:
        return None


def _humanize_duration(seconds: float) -> str:
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m {seconds}s"
    hours, minutes = divmod(minutes, 60)
    if hours < 24:
        return f"{hours}h {minutes}m"
    days, hours = divmod(hours, 24)
    return f"{days}d {hours}h"


def _humanize_size(num_bytes: int | None) -> str | None:
    if num_bytes is None:
        return None
    size = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024 or unit == "TiB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return None


def _format_timestamp(value: str | None) -> str | None:
    parsed = _parse_docker_time(value)
    if parsed is None:
        return None
    return parsed.astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")


def _port_bindings(inspect: dict) -> dict[str, str]:
    """Map container port (e.g. `30080/tcp`) to the host port it is published on."""
    bindings: dict[str, str] = {}
    for container_port, host_bindings in (inspect.get("NetworkSettings", {}).get("Ports") or {}).items():
        if not host_bindings:
            continue
        host_port = host_bindings[0].get("HostPort")
        if host_port:
            bindings[container_port] = host_port
    return bindings


def _port_number(container_port: str) -> int:
    """Sort key for a docker port spec like `30080/tcp`."""
    try:
        return int(container_port.split("/", maxsplit=1)[0])
    except ValueError:
        return 0


def _container_env(inspect: dict) -> dict[str, str]:
    env: dict[str, str] = {}
    for entry in inspect.get("Config", {}).get("Env") or []:
        key, _, value = entry.partition("=")
        env[key] = value
    return env


def _kube_context_state(context: str = _KUBE_CONTEXT) -> tuple[str | None, bool | None]:
    """Return (context name if it exists in the kubeconfig, whether it is the current context)."""
    if not _is_kubectl_installed():
        return None, None
    contexts = subprocess.run(
        ["kubectl", "config", "get-contexts", "-o", "name"], capture_output=True, text=True, check=False
    )
    if contexts.returncode != 0 or context not in contexts.stdout.split():
        return None, None
    current = subprocess.run(["kubectl", "config", "current-context"], capture_output=True, text=True, check=False)
    return context, current.stdout.strip() == context


def get_devbox_status(check_ready: bool = True, check_stats: bool = True) -> DevboxStatus:
    """
    Collect a snapshot of the local devbox cluster: container state, image, endpoints and storage.

    Every probe degrades to a None/False field rather than raising, so a partially available
    environment (no kubectl, no devbox volume, a paused container) still produces a report.
    """
    from flyte._version import __version__

    docker_error = _docker_unavailable_reason()
    if docker_error:
        return DevboxStatus(state=_STATE_DOCKER_UNAVAILABLE, error=docker_error)

    volume = _inspect_volume(_VOLUME_NAME)
    kube_context, kube_context_is_current = _kube_context_state()
    status = DevboxStatus(
        state=_STATE_NOT_FOUND,
        sdk_version=__version__,
        volume_exists=volume is not None,
        volume_mountpoint=(volume or {}).get("Mountpoint"),
        kube_context=kube_context,
        kube_context_is_current=kube_context_is_current,
    )

    inspect = _inspect_container(_CONTAINER_NAME)
    if inspect is None:
        return status

    state = inspect.get("State", {})
    status.state = state.get("Status") or "unknown"
    status.container_id = (inspect.get("Id") or "")[:12] or None
    status.created_at = inspect.get("Created")
    status.started_at = state.get("StartedAt")

    started = _parse_docker_time(status.started_at)
    if started is not None and status.state in ("running", "paused"):
        status.uptime_seconds = (datetime.datetime.now(datetime.timezone.utc) - started).total_seconds()

    env = _container_env(inspect)
    status.apple_silicon_enabled = bool(env.get("FLYTE_DEVBOX_APPLE_SILICON_PORT"))
    if status.apple_silicon_enabled and check_ready:
        from flyte._internal.apple_silicon import _host

        status.apple_silicon = _host.bridge_status()
    status.dev_mode = env.get("FLYTE_DEV", "False").lower() == "true"
    status.gpu = bool(inspect.get("HostConfig", {}).get("DeviceRequests"))

    status.image = inspect.get("Config", {}).get("Image")
    image = _inspect_image(status.image) if status.image else None
    if image:
        status.image_id = (image.get("Id") or "").removeprefix("sha256:")[:12] or None
        digests = image.get("RepoDigests") or []
        status.image_digest = digests[0] if digests else None
        status.image_created = image.get("Created")
        status.image_size_bytes = image.get("Size")
        status.image_labels = (image.get("Config", {}) or {}).get("Labels") or {}

    status.ports = _port_bindings(inspect)
    if status.state not in ("running", "paused"):
        # A stopped container publishes nothing, so there is no endpoint to report.
        return status

    console_port = status.ports.get(f"{_CONSOLE_PORT}/tcp", str(_CONSOLE_PORT))
    registry_port = status.ports.get(f"{_REGISTRY_PORT}/tcp", str(_REGISTRY_PORT))
    k8s_port = status.ports.get(f"{_K8S_API_PORT}/tcp", str(_K8S_API_PORT))
    status.endpoint = f"localhost:{console_port}"
    status.console_url = f"http://localhost:{console_port}/v2"
    status.registry = f"localhost:{registry_port}"
    status.k8s_api_url = f"https://localhost:{k8s_port}"

    if status.state == "running":
        if check_ready:
            status.ready = _console_is_ready(_health_url(console_port))
        if check_stats:
            stats = _container_stats(_CONTAINER_NAME)
            if stats:
                status.cpu_percent = stats.get("CPUPerc")
                status.memory_usage = stats.get("MemUsage")

    return status


_STATE_DISPLAY = {
    "running": ("green", "●", "Running"),
    "paused": ("yellow", "⏸", "Paused"),
    "exited": ("red", "○", "Stopped"),
    "created": ("yellow", "○", "Created (not started)"),
    "restarting": ("yellow", "◌", "Restarting"),
    _STATE_NOT_FOUND: ("red", "○", "Not running"),
    _STATE_DOCKER_UNAVAILABLE: ("red", "✗", "Docker unavailable"),
}


def _headline(status: DevboxStatus) -> str:
    color, glyph, label = _STATE_DISPLAY.get(status.state, ("yellow", "●", status.state.capitalize()))
    parts = [f"[{color} bold]{glyph} {label}[/{color} bold]"]
    if status.ready is True:
        parts.append("[green]ready[/green]")
    elif status.ready is False:
        parts.append("[yellow]not ready yet[/yellow]")
    if status.uptime_seconds is not None:
        elapsed = _humanize_duration(status.uptime_seconds)
        # A paused container keeps its original StartedAt, so that elapsed time isn't "up".
        parts.append(f"up {elapsed}" if status.is_running else f"started {elapsed} ago")
    if status.dev_mode:
        parts.append("[cyan]dev mode[/cyan]")
    if status.gpu:
        parts.append("[magenta]GPU[/magenta]")
    return "  ·  ".join(parts)


def _section(title: str, rows: list[tuple[str, str]]) -> list[Any]:
    """Render a titled key/value block, or nothing at all when there is no row to show."""
    from flyte.cli._common import PREFERRED_ACCENT_COLOR

    if not rows:
        return []
    table = Table.grid(padding=(0, 2))
    table.add_column(style="bold", no_wrap=True)
    table.add_column(overflow="fold")
    for key, value in rows:
        table.add_row(key, value)
    return ["", f"[{PREFERRED_ACCENT_COLOR}]{title}[/{PREFERRED_ACCENT_COLOR}]", table]


def _image_label_summary(labels: dict[str, str]) -> str | None:
    """
    Summarize the OCI labels the image declares, e.g. 'k3s v1.34.6-k3s1 (rev 234e61326ca4)'.

    They describe whatever base image the devbox was built on, so they are reported as label
    metadata — the digest is what pins the running version.
    """
    title = labels.get("org.opencontainers.image.title")
    version = labels.get("org.opencontainers.image.version")
    revision = labels.get("org.opencontainers.image.revision")
    if not (version or revision):
        return None
    summary = " ".join(part for part in (title, version) if part)
    if revision:
        summary = f"{summary} (rev {revision[:12]})" if summary else f"rev {revision[:12]}"
    return summary


def render_devbox_status(status: DevboxStatus) -> Panel:
    """Render a `DevboxStatus` as a rich panel."""
    if status.state == _STATE_DOCKER_UNAVAILABLE:
        unavailable = [_headline(status), "", f"[red]{status.error}[/red]"]
        return Panel(Group(*unavailable), title="[bold]Flyte Devbox[/bold]", border_style="red", expand=False)

    body: list[Any] = [_headline(status)]

    if status.is_running:
        body += _section(
            "Endpoints",
            [
                ("UI", f"[link={status.console_url}]{status.console_url}[/link]"),
                ("API endpoint", status.endpoint or "-"),
                ("Image registry", status.registry or "-"),
                ("Kubernetes API", status.k8s_api_url or "-"),
            ],
        )

    image_rows: list[tuple[str, str]] = []
    if status.image:
        image_rows.append(("Image", status.image))
    if status.image_id:
        image_rows.append(("Image ID", status.image_id))
    if status.image_digest:
        image_rows.append(("Digest", status.image_digest))
    image_built = _format_timestamp(status.image_created)
    if image_built:
        image_rows.append(("Image built", image_built))
    size = _humanize_size(status.image_size_bytes)
    if size:
        image_rows.append(("Image size", size))
    labelled = _image_label_summary(status.image_labels)
    if labelled:
        image_rows.append(("Image labels", labelled))
    if status.sdk_version:
        image_rows.append(("Flyte SDK (local)", status.sdk_version))
    body += _section("Version", image_rows)

    container_rows: list[tuple[str, str]] = []
    if status.container_id:
        container_rows.append(("Container", f"{status.container_name} ({status.container_id})"))
    started = _format_timestamp(status.started_at)
    if started:
        container_rows.append(("Started", started))
    if status.cpu_percent:
        container_rows.append(("CPU", status.cpu_percent))
    if status.memory_usage:
        container_rows.append(("Memory", status.memory_usage))  # docker reports "<used> / <limit>"
    if status.ports:
        published = ", ".join(
            f"{host}→{container.split('/')[0]}"
            for container, host in sorted(status.ports.items(), key=lambda kv: _port_number(kv[0]))
        )
        container_rows.append(("Published ports", published))
    body += _section("Container", container_rows)

    storage_rows = [
        (
            "Docker volume",
            f"{status.volume_name} ({status.volume_mountpoint})" if status.volume_exists else "[dim]none[/dim]",
        ),
        ("Config dir", status.config_dir),
    ]
    if status.kube_context:
        current = " [green](current)[/green]" if status.kube_context_is_current else ""
        storage_rows.append(("Kube context", f"{status.kube_context}{current}"))
    body += _section("Storage & Kubernetes", storage_rows)
    if status.apple_silicon_enabled:
        body += _section("Apple Silicon", _apple_silicon_rows(status.apple_silicon))

    body += ["", _next_step_hint(status)]

    border = "green" if status.is_running and status.ready is not False else "yellow"
    return Panel(Group(*body), title="[bold]Flyte Devbox[/bold]", border_style=border, expand=False)


_APPLE_SILICON_STATE_COLOR = {
    "preparing": "yellow",
    "running": "green",
    "exited": "dim",
    "starting": "yellow",
    "serving": "green",
    "start_failed": "red",
    "oom_killed": "red",
    "terminated": "red",
    "torn_down": "dim",
}


def _apple_silicon_rows(bridge: dict[str, Any] | None) -> list[tuple[str, str]]:
    from rich.markup import escape

    if bridge is None:
        return [("Bridge", "[dim]not probed[/dim]")]
    if not bridge.get("running"):
        return [
            (
                "Bridge",
                "[red]not running[/red]: run [bold]flyte start devbox[/bold] and answer [bold]N[/bold] to keep this "
                "devbox; its bridge restarts",
            )
        ]
    rows = [
        (
            "Bridge",
            f"[green]running[/green] at {escape(str(bridge.get('url')))} (pid {escape(str(bridge.get('pid')))}); "
            "workloads run their code on this machine (ports bound to 127.0.0.1)",
        )
    ]
    workloads = bridge.get("workloads")
    for w in workloads if isinstance(workloads, list) else []:
        if not isinstance(w, dict):
            continue
        # Everything below comes from the bridge (and so from workloads): never let it be read as markup.
        state = str(w.get("state", "unknown"))
        color = _APPLE_SILICON_STATE_COLOR.get(state, "yellow")
        if w.get("execution") == "host":
            exit_code = f" · exit {escape(str(w['exit_code']))}" if w.get("exit_code") is not None else ""
            entrypoint = escape(str(w.get("entrypoint")))
            detail = f"[{color}]{escape(state)}[/{color}] · runs on this host ({entrypoint}){exit_code}"
        else:
            detail = f"[{color}]{escape(state)}[/{color}] · model {escape(str(w.get('model') or 'per request'))}"
        if w.get("pid") and state in ("starting", "serving", "running"):
            detail += f" · pid {escape(str(w['pid']))}"
        if w.get("error_code"):
            detail += f"\n[red]{escape(str(w['error_code']))}[/red]: {escape(str(w.get('message')))}"
        detail += f"\n[dim]logs: {escape(str(w.get('log')))}[/dim]"
        # Workload ids are long (an app's carries its revision), so they head the value rather than widen the keys.
        label = "Workloads" if len(rows) == 1 else ""
        rows.append((label, f"[bold]{escape(str(w.get('workload', '?')))}[/bold]\n{detail}"))
    if len(rows) == 1:
        rows.append(("Workloads", "[dim]none yet[/dim]"))
    return rows


def _next_step_hint(status: DevboxStatus) -> str:
    if status.state == _STATE_NOT_FOUND:
        return "Run [bold]flyte start devbox[/bold] to start a local cluster."
    if status.state == "paused":
        return "Run [bold]flyte start devbox[/bold] to resume."
    if status.state in ("exited", "created"):
        return "Run [bold]flyte start devbox[/bold] to start it again."
    if status.ready is False:
        return (
            "[yellow]The cluster is still starting up.[/yellow] Re-run [bold]flyte get devbox[/bold] "
            "in a moment, or check [bold]docker logs flyte-devbox[/bold]."
        )
    return "Point the CLI at it with [bold]flyte create config --devbox[/bold]."
