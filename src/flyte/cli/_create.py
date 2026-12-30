import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict

import rich_click as click

import flyte
import flyte.cli._common as common
from flyte.cli._option import DependentOption, MutuallyExclusiveOption

if TYPE_CHECKING:
    from flyte.remote import SecretTypes

# Choices for click options, kept here so that loading this command does not import
# flyte.artifacts or flyte.remote. tests/cli/test_create.py pins them to the Literal types
# they mirror: flyte.artifacts.CardFormat, flyte.artifacts.CardType and flyte.remote.SecretTypes.
CARD_FORMATS = ("html", "md", "json", "yaml", "csv", "tsv", "png", "jpg", "jpeg")
CARD_TYPES = ("model", "data", "generic")
SECRET_TYPES = ("regular", "image_pull")


def _is_interactive() -> bool:
    """True when stdin is an interactive terminal, so it's safe to prompt the user.

    Prevents `flyte create config` from blocking on a confirmation prompt in non-interactive
    contexts (CI, piped input, etc.).
    """
    try:
        return sys.stdin.isatty()
    except (AttributeError, ValueError):
        return False


def _infer_card_format(path: Path) -> str:
    """Map a card file's extension onto a CardFormat, defaulting to html when it has none."""
    suffix = path.suffix.lstrip(".").lower()
    if not suffix:
        return "html"
    aliases = {"markdown": "md", "htm": "html", "yml": "yaml"}
    fmt = aliases.get(suffix, suffix)
    if fmt not in CARD_FORMATS:
        raise click.BadParameter(
            f"cannot infer a card format from '{path.name}'; pass --card-format with one of: {', '.join(CARD_FORMATS)}",
            param_hint="--card",
        )
    return fmt


@click.group(name="create")
def create():
    """
    Create resources in a Flyte deployment.
    """


@create.command("project", cls=click.RichCommand)
@click.option("--id", type=str, required=True, help="Unique identifier for the project (immutable).")
@click.option("--name", type=str, required=True, help="Display name for the project.")
@click.option("--description", type=str, default="", help="Description for the project.")
@click.option(
    "--label",
    "-l",
    multiple=True,
    callback=common.key_value_callback,
    help="Labels as key=value pairs. Can be specified multiple times.",
)
@click.pass_obj
def project(cfg: common.CLIConfig, id: str, name: str, description: str, label: dict[str, str] | None):
    """
    Create a new project.

    \b
    Example usage:

    ```bash
    flyte create project --id my_project_id --name "My Project"
    flyte create project --id my_project_id --name "My Project" --description "My project" -l team=ml -l env=prod
    ```
    """
    from flyte.remote import Project

    cfg.init()
    console = common.get_console()
    with console.status(f"Creating project {id}..."):
        Project.create(id=id, name=name, description=description, labels=label)
    console.print(f"[bold green]Project {id} created successfully![/bold green]")


def _publish_partition_callback(_: Any, param: Any, values: tuple[str, ...]) -> Dict[str, Any] | None:
    """
    Parse repeated `--partition key=value` options for publishing. Values are read the same way
    `flyte get artifact --partition` reads them, but a published version has exactly one value
    per key, so ranges and lists are rejected.
    """
    from flyte.cli._get import _partition_value

    if not values:
        return None
    result: Dict[str, Any] = {}
    for v in values:
        if "=" not in v:
            raise click.BadParameter(f"Expected key=value; got {v!r}", param=param)
        key, raw = (part.strip() for part in v.split("=", 1))
        if not key:
            raise click.BadParameter(f"Missing partition key in {v!r}", param=param)
        if not raw:
            raise click.BadParameter(f"Missing value for partition {key!r}", param=param)
        if ".." in raw or "," in raw:
            raise click.BadParameter(
                f"{key}: a published version has one value per partition key, not a range or a list; "
                "publish once per value",
                param=param,
            )
        if key in result:
            raise click.BadParameter(f"Partition {key!r} is given more than once", param=param)
        result[key] = _partition_value(raw)
    return result


@create.command(cls=common.CommandBase)
@click.argument("name", type=str, required=True)
@click.option(
    "--from-file",
    type=click.Path(exists=True),
    required=True,
    help="Publish a local file as a File artifact (contents upload to blob storage).",
)
@click.option("--version", type=str, default=None, help="Version to publish. Defaults to a random version.")
@click.option("--description", type=str, default=None, help="Human readable description.")
@click.option(
    "--attr",
    multiple=True,
    callback=common.key_value_callback,
    help="Free-form user metadata as key=value pairs. Can be specified multiple times.",
)
@click.option(
    "--kind",
    type=click.Choice(["model", "data", "generic"]),
    default=None,
    help=(
        "What the artifact is. Recorded under the reserved `flyte.io/kind` attr. "
        "Distinct from `--card-type`, which controls how an attached card renders."
    ),
)
@click.option(
    "--external-ref",
    type=str,
    default=None,
    help="Opaque reference into an external system (a URI, model id, ...) recorded as the artifact's source.",
)
@click.option(
    "--partition",
    "partitions",
    multiple=True,
    callback=_publish_partition_callback,
    help=(
        "Partition value as key=value. Repeatable. An ISO date (2026-08-01) is a daily time partition, "
        "an ISO hour or timestamp (2026-08-01T09) an hourly one, and anything else a string partition. "
        "Weekly and monthly partitions need the Python API (flyte.artifacts.TimePartition)."
    ),
)
@click.option(
    "--card",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="Local card file (HTML by default) to upload and attach to the artifact for display in the UI.",
)
@click.option(
    "--card-format",
    type=click.Choice(CARD_FORMATS),
    default=None,
    help="Format of the card. Defaults to the card file's extension, or `html` when it has none.",
)
@click.option(
    "--card-type",
    type=click.Choice(CARD_TYPES),
    default="generic",
    show_default=True,
    help="Kind of card being attached.",
)
@click.pass_obj
def artifact(
    cfg: common.CLIConfig,
    name: str,
    from_file: str,
    version: str | None = None,
    description: str | None = None,
    attr: dict[str, str] | None = None,
    kind: str | None = None,
    external_ref: str | None = None,
    partitions: Dict[str, Any] | None = None,
    card: str | None = None,
    card_format: str | None = None,
    card_type: str = "generic",
    project: str | None = None,
    domain: str | None = None,
):
    """
    Publish an artifact from the local machine.

    The file is uploaded to blob storage and stored in the artifact service as a
    File artifact. Primitive values (strings, numbers) are not allowed as
    artifacts: an artifact is an addressable asset, not a scalar.

    \b
    Example usage:

    ```bash
    flyte create artifact my_model --from-file model.pt --kind model --attr framework=torch
    flyte create artifact llama3 --from-file weights.bin --external-ref hf://meta-llama/Meta-Llama-3-8B
    flyte create artifact my_model --from-file model.pt --card model_card.html --card-type model
    flyte create artifact raw_events --from-file events.parquet --partition date=2026-08-01 --partition region=us
    ```
    """
    from flyte.artifacts import Card
    from flyte.cli._progress import upload_display
    from flyte.io import File
    from flyte.remote import Artifact

    cfg.init(project=project, domain=domain)
    console = common.get_console()

    publish_value: Any = File.from_local_sync(from_file)
    python_type: type = File

    # The file itself isn't uploaded by from_local_sync above: outside a task context it
    # defers to a lazy uploader that Artifact.create drives, so both uploads happen inside
    # this block and report into the same display.
    target_project = project or cfg.config.task.project
    target_domain = domain or cfg.config.task.domain
    with upload_display(
        f"Publishing artifact [bold]{name}[/bold]",
        subtitle=f"{target_project}/{target_domain}" if target_project and target_domain else None,
        no_progress=bool(cfg.no_progress),
        console=console,
    ) as display:
        uploaded_card = None
        if card:
            card_path = Path(card)
            fmt = card_format or _infer_card_format(card_path)
            display.note(f"uploading {fmt} card")
            uploaded_card = Card.create_from(
                local_path=card_path,
                format=fmt,  # type: ignore[arg-type]
                card_type=card_type,  # type: ignore[arg-type]
            )

        display.note(f"publishing {Path(from_file).name}")
        result = Artifact.create(
            publish_value,
            name=name,
            version=version,
            description=description,
            attrs=attr or None,
            kind=kind,  # type: ignore[arg-type]
            card=uploaded_card,
            python_type=python_type,
            project=project,
            domain=domain,
            external_ref=external_ref,
            partitions=partitions,
        )
    console.print(f"[bold green]Published artifact {result.name}@{result.version}[/bold green]")
    console.print(f"➡️  [blue bold][link={result.url}]{result.url}[/link][/blue bold]")


@create.command(cls=common.CommandBase)
@click.argument("name", type=str, required=True)
@click.option(
    "--value",
    help="Secret value",
    prompt="Enter secret value",
    hide_input=True,
    cls=MutuallyExclusiveOption,
    mutually_exclusive=["from_file", "from_docker_config", "registry"],
)
@click.option(
    "--from-file",
    type=click.Path(exists=True),
    help="Path to the file with the binary secret.",
    cls=MutuallyExclusiveOption,
    mutually_exclusive=["value", "from_docker_config", "registry"],
)
@click.option(
    "--type", type=click.Choice(SECRET_TYPES), default="regular", help="Type of the secret.", show_default=True
)
@click.option(
    "--from-docker-config",
    is_flag=True,
    help="Create image pull secret from Docker config file (only for `--type` image_pull).",
    cls=MutuallyExclusiveOption,
    mutually_exclusive=["value", "from_file", "registry", "username", "password"],
)
@click.option(
    "--docker-config-path",
    type=click.Path(exists=True),
    cls=DependentOption,
    help="Path to Docker config file (defaults to ~/.docker/config.json or $DOCKER_CONFIG).",
    requires=["from_docker_config"],
)
@click.option(
    "--registries",
    help="Comma-separated list of registries to include (only with `--from-docker-config`).",
)
@click.option(
    "--registry",
    help="Registry hostname (e.g., ghcr.io, docker.io) for explicit credentials (only for `--type` image_pull).",
    cls=MutuallyExclusiveOption,
    mutually_exclusive=["value", "from_file", "from_docker_config"],
)
@click.option(
    "--username",
    help="Username for the registry (only with `--registry`).",
)
@click.option(
    "--password",
    help="Password for the registry (only with `--registry`). If not provided, will prompt.",
    hide_input=True,
)
@click.option(
    "--cluster-pool",
    type=str,
    default=None,
    help="Scope the secret to a cluster pool. Mutually exclusive with `--project` and `--domain`.",
    cls=MutuallyExclusiveOption,
    mutually_exclusive=["project", "domain"],
)
@click.pass_obj
def secret(
    cfg: common.CLIConfig,
    name: str,
    value: str | bytes | None = None,
    from_file: str | None = None,
    type: "SecretTypes" = "regular",
    from_docker_config: bool = False,
    docker_config_path: str | None = None,
    registries: str | None = None,
    registry: str | None = None,
    username: str | None = None,
    password: str | None = None,
    cluster_pool: str | None = None,
    project: str | None = None,
    domain: str | None = None,
):
    """
    Create a new secret. The name of the secret is required. For example:

    ```bash
    $ flyte create secret my_secret --value my_value
    ```

    If you don't provide a `--value` flag, you will be prompted to enter the
    secret value in the terminal.

    ```bash
    $ flyte create secret my_secret
    Enter secret value:
    ```

    If `--from-file` is specified, the value will be read from the file instead of being provided directly:

    ```bash
    $ flyte create secret my_secret --from-file /path/to/secret_file
    ```

    The `--type` option can be used to create specific types of secrets.
    Either `regular` or `image_pull` can be specified.
    Secrets intended to access container images should be specified as `image_pull`.
    Other secrets should be specified as `regular`.
    If no type is specified, `regular` is assumed.

    For image pull secrets, you have several options:

    1. Interactive mode (prompts for registry, username, password):
    ```bash
    $ flyte create secret my_secret --type image_pull
    ```

    2. With explicit credentials:
    ```bash
    $ flyte create secret my_secret --type image_pull --registry ghcr.io --username myuser
    ```

    3. Lastly, you can create a secret from your existing Docker installation (i.e., you've run `docker login` in
    the past) and you just want to pull from those credentials. Since you may have logged in to multiple registries,
    you can specify which registries to include. If no registries are specified, all registries are added.
    ```bash
    $ flyte create secret my_secret --type image_pull --from-docker-config --registries ghcr.io,docker.io
    ```

    4. You can also store a Docker config JSON file as-is. This is how you configure a credential helper, such as
    `ecr-login` for an ECR registry in another AWS account, so the image builder fetches a fresh token on every
    build instead of storing a static one:
    ```bash
    $ flyte create secret my_secret --type image_pull --from-file config.json
    ```
    """
    from flyte.remote import Secret

    # todo: remove this hack when secrets creation more easily distinguishes between org and project/domain level
    #   (and domain level) secrets
    project = "" if project is None else project
    domain = "" if domain is None else domain

    if cluster_pool and (project != "" or domain != ""):
        raise click.ClickException("Project and domain must not be set when --cluster-pool is specified.")

    cfg.init(project, domain)

    # Handle image pull secret creation
    if type == "image_pull":
        if project != "" or domain != "":
            raise click.ClickException("Project and domain must not be set when creating an image pull secret.")

        if from_file:
            # Mode 4: A ready-made dockerconfigjson file, stored as-is
            import json

            with open(from_file, "rb") as f:
                value = f.read()
            try:
                json.loads(value)
            except ValueError as e:
                raise click.ClickException(f"{from_file} is not a valid Docker config JSON file: {e}") from e

        elif from_docker_config:
            # Mode 3: From Docker config
            from flyte._utils.docker_credentials import create_dockerconfigjson_from_config

            registry_list = [r.strip() for r in registries.split(",")] if registries else None
            try:
                value = create_dockerconfigjson_from_config(
                    registries=registry_list,
                    docker_config_path=docker_config_path,
                )
            except Exception as e:
                raise click.ClickException(f"Failed to create dockerconfigjson from Docker config: {e}") from e

        elif registry:
            # Mode 2: Explicit credentials
            from flyte._utils.docker_credentials import create_dockerconfigjson_from_credentials

            if not username:
                username = click.prompt("Username")
            if not password:
                password = click.prompt("Password", hide_input=True)

            value = create_dockerconfigjson_from_credentials(registry, username, password)

        else:
            # Mode 1: Interactive prompts
            from flyte._utils.docker_credentials import create_dockerconfigjson_from_credentials

            registry = click.prompt("Registry (e.g., ghcr.io, docker.io)")
            username = click.prompt("Username")
            password = click.prompt("Password", hide_input=True)

            value = create_dockerconfigjson_from_credentials(registry, username, password)

    elif from_file:
        with open(from_file, "rb") as f:
            value = f.read()

    # Encode string values to bytes
    if isinstance(value, str):
        value = value.encode("utf-8")

    Secret.create(name=name, value=value, type=type, cluster_pool=cluster_pool)


_DEVBOX_ENDPOINT = "localhost:30080"
_DEVBOX_PROJECT = "flytesnacks"
_DEVBOX_DOMAIN = "development"


@create.command(cls=common.CommandBase)
@click.option(
    "--devbox",
    is_flag=True,
    default=False,
    help=(
        "Configure for a local devbox cluster (see 'flyte start devbox'). Shortcut for "
        f"'--endpoint {_DEVBOX_ENDPOINT} --insecure --project {_DEVBOX_PROJECT} "
        f"--domain {_DEVBOX_DOMAIN} --builder local'. Mutually exclusive with --endpoint; "
        "--project/--domain may still be overridden."
    ),
    show_default=True,
)
@click.option("--endpoint", type=str, help="Endpoint of the Flyte backend.")
@click.option("--insecure", is_flag=True, help="Use an insecure connection to the Flyte backend.")
@click.option(
    "--org",
    type=str,
    required=False,
    help="Organization to use. This will override the organization in the configuration file.",
)
@click.option(
    "-o",
    "--output",
    type=click.Path(exists=False, writable=True),
    default=Path.cwd() / ".flyte" / "config.yaml",
    help="Path to the output directory where the configuration will be saved. Defaults to current directory.",
    show_default=True,
)
@click.option(
    "--force",
    is_flag=True,
    default=False,
    help="Force overwrite of the configuration file if it already exists.",
    show_default=True,
)
@click.option(
    "--image-builder",
    "--builder",
    type=click.Choice(["local", "local-podman", "remote"]),
    default="local",
    help="Image builder to use for building images. Defaults to `local`.",
    show_default=True,
)
@click.option(
    "--registry",
    type=str,
    default=None,
    required=False,
    help=(
        "Container registry to use as the base registry when building images (e.g. `ghcr.io/my-org`). "
        "When set, this overrides the built-in default base registry. Equivalent to the `image.registry` "
        "config entry or the FLYTE_IMAGE_REGISTRY environment variable."
    ),
)
@click.option(
    "--auth-type",
    type=click.Choice(common.ALL_AUTH_OPTIONS, case_sensitive=False),
    default=None,
    help="Authentication type to use for the Flyte backend. Defaults to `pkce`.",
    show_default=True,
    required=False,
)
@click.option(
    "--local-persistence",
    is_flag=True,
    default=False,
    help="Enable SQLite persistence for local run metadata, allowing past runs to be browsed via `flyte start tui`.",
    show_default=True,
)
@click.option(
    "--local-tracked",
    is_flag=True,
    default=False,
    help="Report local run state to the Flyte control plane so local runs show up in the console.",
    show_default=True,
)
def config(
    output: str,
    devbox: bool = False,
    endpoint: str | None = None,
    insecure: bool = False,
    org: str | None = None,
    project: str | None = None,
    domain: str | None = None,
    force: bool = False,
    image_builder: str | None = None,
    registry: str | None = None,
    auth_type: str | None = None,
    local_persistence: bool = False,
    local_tracked: bool = False,
):
    """
    Creates a configuration file for Flyte CLI.
    If the `--output` option is not specified, it will create a file named `config.yaml` in the current directory.
    If the file already exists, it will raise an error unless the `--force` option is used.

    To point the CLI at a local devbox cluster started with `flyte start devbox`, use the `--devbox` shortcut:

    ```bash
    $ flyte create config --devbox
    ```
    """
    import yaml

    from flyte._utils import org_from_endpoint, sanitize_endpoint

    if devbox:
        if endpoint:
            raise click.UsageError(f"--devbox already implies --endpoint {_DEVBOX_ENDPOINT}; pass one or the other.")
        endpoint = _DEVBOX_ENDPOINT
        insecure = True
        project = project or _DEVBOX_PROJECT
        domain = domain or _DEVBOX_DOMAIN

    output_path = Path(output)

    if not output_path.parent.exists():
        output_path.parent.mkdir(parents=True)

    if output_path.exists() and not force:
        force = click.confirm(f"Overwrite [{output_path}]?", default=False)
        if not force:
            click.echo(f"Will not overwrite the existing config file at {output_path}")
            return

    admin: Dict[str, Any] = {}
    if endpoint:
        endpoint = sanitize_endpoint(endpoint)
        admin["endpoint"] = endpoint
    if insecure:
        admin["insecure"] = insecure
    if auth_type:
        admin["authType"] = common.sanitize_auth_type(auth_type)

    if not org and endpoint:
        org = org_from_endpoint(endpoint)

    task: Dict[str, str] = {}
    if org:
        task["org"] = org
    if project:
        task["project"] = project
    if domain:
        task["domain"] = domain

    image: Dict[str, str] = {}
    if image_builder:
        image["builder"] = image_builder
    if not registry and not devbox and image_builder != "remote" and _is_interactive():
        # The devbox resolves its own push registry (the in-cluster localhost registry), so we
        # never propose a Docker-login registry for it.
        # No explicit --registry: try to infer a push registry from the user's Docker login and
        # offer it interactively. We only ever propose here (never at `flyte run` time), only in
        # an interactive terminal, and only write it on confirmation. The remote builder resolves
        # the registry server-side, so we never prompt for one there.
        from flyte._utils.docker_credentials import infer_registry_from_docker_config

        inferred = infer_registry_from_docker_config()
        if inferred and click.confirm(
            f"Found a Docker login for '{inferred}'. Use it as your image registry?", default=True
        ):
            registry = inferred
    if registry:
        image["registry"] = registry

    local: Dict[str, Any] = {}
    if local_persistence:
        local["persistence"] = True
    if local_tracked:
        local["tracked"] = True

    if not admin and not task and not local:
        raise click.BadParameter("At least one of --endpoint, --org, or --local-persistence must be provided.")

    with open(output_path, "w") as f:
        d: Dict[str, Any] = {}
        if admin:
            d["admin"] = admin
        if task:
            d["task"] = task
        if image:
            d["image"] = image
        if local:
            d["local"] = local
        yaml.dump(d, f)

    click.echo(f"Config file written to {output_path}")


@create.command(cls=common.CommandBase)
@click.argument("task_name", type=str, required=True)
@click.argument("name", type=str, required=True)
@click.option(
    "--schedule",
    type=str,
    default=None,
    help="Cron schedule for the trigger. If omitted, the trigger has no automation and is only fired on demand.",
)
@click.option(
    "--description",
    type=str,
    default="",
    help="Description of the trigger.",
    show_default=True,
)
@click.option(
    "--auto-activate/--no-auto-activate",
    default=True,
    help="Whether the trigger is activated as soon as it is created. Use `--no-auto-activate` to create it inactive.",
    show_default=True,
)
@click.option(
    "--trigger-time-var",
    type=str,
    default="trigger_time",
    help="Variable name for the trigger time in the task inputs. Defaults to `trigger_time`.",
    show_default=True,
)
@click.pass_obj
def trigger(
    cfg: common.CLIConfig,
    task_name: str,
    name: str,
    schedule: str | None = None,
    trigger_time_var: str = "trigger_time",
    auto_activate: bool = True,
    description: str = "",
    project: str | None = None,
    domain: str | None = None,
):
    """
    Create a new trigger for a task. The task name and trigger name are required.

    Example:

    ```bash
    $ flyte create trigger my_task my_trigger --schedule "0 0 * * *"
    ```

    This will create a trigger that runs every day at midnight. Omit `--schedule` to create a
    trigger with no automation, which is only fired on demand:

    ```bash
    $ flyte create trigger my_task my_trigger
    ```
    """
    from flyte.remote import Trigger

    cfg.init(project, domain)
    console = common.get_console()

    trigger = flyte.Trigger(
        name=name,
        automation=flyte.Cron(schedule) if schedule else None,
        description=description,
        auto_activate=auto_activate,
        # TriggerTime only exists on scheduled triggers; a no-automation trigger has no fire time.
        inputs={trigger_time_var: flyte.TriggerTime} if schedule else None,
        env_vars=None,
        interruptible=None,
    )
    with console.status("Creating trigger..."):
        v = Trigger.create(trigger, task_name=task_name)
    console.print(f"[bold green]Trigger {v.name} created successfully![/bold green]")
