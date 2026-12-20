import rich_click as click

import flyte.remote as remote

from . import _common as common
from ._create import SECRET_TYPES
from ._option import MutuallyExclusiveOption


@click.group(name="update")
def update():
    """
    Update various flyte entities.
    """


@update.command("project", cls=click.RichCommand)
@click.argument("id", type=str)
@click.option("--name", type=str, default=None, help="Update the project display name.")
@click.option("--description", type=str, default=None, help="Update the project description.")
@click.option(
    "--label",
    "-l",
    multiple=True,
    callback=common.key_value_callback,
    help="Set labels as key=value pairs. Can be specified multiple times. Replaces all existing labels.",
)
@click.option("--archive/--unarchive", default=None, help="Archive or unarchive the project.")
@click.pass_obj
def project(
    cfg: common.CLIConfig,
    id: str,
    name: str | None,
    description: str | None,
    label: dict[str, str] | None,
    archive: bool | None,
):
    """
    Update a project's name, description, labels, or archive state.

    \b
    Example usage:

    ```bash
    flyte update project my_project --archive
    flyte update project my_project --unarchive
    flyte update project my_project --description "New description"
    flyte update project my_project --name "New Display Name"
    flyte update project my_project --label team=ml --label env=prod
    ```
    """
    if name is None and description is None and label is None and archive is None:
        raise click.UsageError(
            "At least one of --name, --description, --label, or --archive/--unarchive must be provided."
        )

    cfg.init()
    console = common.get_console()

    state = None
    if archive is not None:
        state = "archived" if archive else "active"

    with console.status(f"Updating project {id}..."):
        remote.Project.update(id=id, name=name, description=description, labels=label, state=state)

    parts = []
    if name is not None:
        parts.append(f"name set to '{name}'")
    if description is not None:
        parts.append("description updated")
    if label is not None:
        parts.append("labels updated")
    if archive is True:
        parts.append("[red]archived[/red]")
    elif archive is False:
        parts.append("[green]unarchived[/green]")
    console.print(f"Project [bold]{id}[/bold]: {', '.join(parts)}.")


@update.command("trigger", cls=common.CommandBase)
@click.argument("name", type=str)
@click.argument("task_name", type=str)
@click.option("--activate/--deactivate", required=True, help="Activate or deactivate the trigger.")
@click.pass_obj
def trigger(cfg: common.CLIConfig, name: str, task_name: str, activate: bool, project: str | None, domain: str | None):
    """
    Update a trigger.

    \b
    Example usage:

    ```bash
    flyte update trigger <trigger_name> <task_name> --activate | --deactivate
    [--project <project_name> --domain <domain_name>]
    ```
    """
    cfg.init(project, domain)
    console = common.get_console()
    action = "Activating" if activate else "Deactivating"
    to_state = "active" if activate else "inactive"
    with console.status(f"{action} trigger {name} for task {task_name}..."):
        remote.Trigger.update(name, task_name, activate)
    console.print(f"Trigger {name} for task {task_name} is now [fuchsia]{to_state}[/fuchsia].")


@update.command("app", cls=common.CommandBase)
@click.argument("name", type=str)
@click.option("--activate/--deactivate", "is_activate", default=None, help="Activate or deactivate app.")
@click.option("--wait", is_flag=True, default=False, help="Wait for the app to reach the desired state.")
@click.pass_obj
def app(
    cfg: common.CLIConfig, name: str, is_activate: bool | None, wait: bool, project: str | None, domain: str | None
):
    """
    Update an app by starting or stopping it.

    \b
    Example usage:

    ```bash
    flyte update app <app_name> --activate | --deactivate [--wait] [--project <project_name>] [--domain <domain_name>]
    ```
    """

    if is_activate is None:
        raise click.UsageError("Missing option '--activate' / '--deactivate'.")

    cfg.init(project, domain)
    console = common.get_console()

    app_obj = remote.App.get(name=name)
    if is_activate:
        if app_obj.is_active():
            console.print(f"App [yellow]{name}[/yellow] is already active.")
            return
        state = "activate"
        color = "green"
        with console.status(f"Activating app {name}..."):
            app_obj.activate(wait=wait)
    else:
        state = "deactivate"
        color = "red"
        if app_obj.is_deactivated():
            console.print(f"App [red]{name}[/red] is already deactivated.")
            return
        with console.status(f"Deactivating app {name}..."):
            app_obj.deactivate(wait=wait)

    if wait:
        console.print(f"App [{color}]{name}[/{color}] {state}d successfully")
    else:
        console.print(f"App [{color}]{name}[/{color}] {state} initiated")


@update.command("secret", cls=common.CommandBase)
@click.argument("name", type=str)
@click.option(
    "--value",
    help="New secret value. Prompted for if neither this nor `--from-file` is given.",
    cls=MutuallyExclusiveOption,
    mutually_exclusive=["from_file"],
)
@click.option(
    "--from-file",
    type=click.Path(exists=True, dir_okay=False),
    help="Path to the file with the new binary secret.",
    cls=MutuallyExclusiveOption,
    mutually_exclusive=["value"],
)
@click.option(
    "--type",
    type=click.Choice(SECRET_TYPES),
    default=None,
    help="Type of the existing secret. Defaults to the type the backend reports.",
)
@click.pass_obj
def secret(
    cfg: common.CLIConfig,
    name: str,
    value: str | None,
    from_file: str | None,
    type: "remote.SecretTypes | None",
    project: str | None,
    domain: str | None,
):
    """
    Replace the value of an existing secret. Fails with "Secret not found" if it doesn't exist.

    \b
    Example usage:

    ```bash
    flyte update secret my_secret
    flyte update secret my_secret --value my_new_value
    flyte update secret my_secret --from-file /path/to/secret_file
    flyte update secret my_secret --project my_project --domain development
    flyte update secret my_secret --type image_pull --from-file config.json
    ```
    """
    import json

    from connectrpc.code import Code
    from connectrpc.errors import ConnectError

    cfg.init(project or "", domain or "")
    console = common.get_console()

    try:
        existing_type = remote.Secret.get(name).type
    except ConnectError as e:
        if e.code != Code.NOT_FOUND:
            raise
        raise click.UsageError(
            f"Secret not found: '{name}'. Check --project/--domain, or create it with `flyte create secret`."
        ) from e

    secret_type = type or existing_type
    if secret_type == "image_pull" and (project or domain):
        raise click.UsageError("Project and domain must not be set when updating an image pull secret.")

    new_value: bytes
    if from_file is not None:
        with open(from_file, "rb") as f:
            new_value = f.read()
    else:
        if value is None:
            value = click.prompt("Enter secret value", hide_input=True)
        new_value = value.encode("utf-8")

    if secret_type == "image_pull":
        try:
            json.loads(new_value)
        except ValueError as e:
            raise click.UsageError("The value of an image pull secret must be a Docker config JSON.") from e

    with console.status(f"Updating secret {name}..."):
        remote.Secret.update(name=name, value=new_value, type=secret_type)
    console.print(f"Successfully updated secret {name}.")
