> [!IMPORTANT]
> ## Flyte 2 is now generally available!
>
> Read more in the announcement [here](https://www.union.ai/blog-post/flyte-2-is-generally-available-the-durable-open-source-ai-runtime).
>
> **Want to try Flyte 2 locally?** Run the **[Devbox locally](https://www.union.ai/docs/v2/flyte/user-guide/get-started/run-modes/running-devbox/)**,
> or you can try it on Github Codespaces.
>
> [![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/flyteorg/flyte-devbox-codespace?quickstart=1)

---

# Flyte 2 SDK

**Reliably orchestrate ML pipelines, models, and agents at scale — in pure Python.**

[![Version](https://img.shields.io/pypi/v/flyte?label=version&color=blue)](https://pypi.org/project/flyte/)
[![Python](https://img.shields.io/pypi/pyversions/flyte?color=brightgreen)](https://pypi.org/project/flyte/)
[![License](https://img.shields.io/badge/license-Apache%202.0-orange)](LICENSE)
[![Docs](https://img.shields.io/badge/Docs-flyte-blue)](https://www.union.ai/docs/v2/flyte/user-guide/running-locally/)
[![SDK Reference](https://img.shields.io/badge/SDK%20Reference-API-brightgreen)](https://www.union.ai/docs/v2/union/api-reference/flyte-sdk/)
[![CLI Reference](https://img.shields.io/badge/CLI%20Reference-API-brightgreen)](https://www.union.ai/docs/v2/union/api-reference/flyte-cli/)

## 10 minutes to Flyte 2

The quickest way to get a feel for Flyte 2 is in this notebook:

[![Try In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/unionai/unionai-examples/blob/main/v2/user-guide/getting-started/ten_minutes_to_flyte.ipynb)

## Install

```bash
pip install flyte
```

## Example

Create a file called `flyte_intro.py` with the following content:

```python
import asyncio
import flyte

env = flyte.TaskEnvironment(
    name="hello_world",
    image=flyte.Image.from_debian_base(python_version=(3, 12)),
)

@env.task(retries=3, cache="auto")  # 👈 add retries and caching
async def predict(x: int) -> int:
    return 2 * x + 5

@env.task
async def main(data: list[int]) -> float:
    xs = await asyncio.gather(*(predict(x) for x in data))
    return sum(xs) / len(xs)
```

<table>
<tr><td><b>Python</b></td><td><b>Flyte CLI</b></td></tr>
<tr>
<td>

```bash
python flyte_intro.py
```

</td>
<td>

```bash
flyte run flyte_intro.py main --data '[1,2,3]'
```

</td>
</tr>
</table>

<details>

<summary>ℹ️ Synchronous Python</summary>

<br>

Flyte 2 also supports synchronous python, although async is recommended for
more control over concurrency and parallelism.

```python
@env.task
def predict(x: int) -> int:
    return 2 * x + 5

@env.task
def main(data: list[int]) -> float:
    xs = list(flyte.map(predict, data))
    return sum(xs) / len(xs)
```

</details>

## Serve a Model

```python
# serving.py
from fastapi import FastAPI
import flyte
from flyte.app.extras import FastAPIAppEnvironment

app = FastAPI()
env = FastAPIAppEnvironment(
    name="my-model",
    app=app,
    image=flyte.Image.from_debian_base(python_version=(3, 12)).with_pip_packages(
        "fastapi", "uvicorn"
    ),
)

@app.get("/predict")
async def predict(x: float) -> dict:
    return {"result": x * 2 + 5}

if __name__ == "__main__":
    flyte.init_from_config()
    flyte.serve(env)
```

<table>
<tr><td><b>Python</b></td><td><b>Flyte CLI</b></td></tr>
<tr>
<td>

```bash
python serving.py
```

</td>
<td>

```bash
flyte serve serving.py env
```

</td>
</tr>
</table>

### Local Development Experience

Install the TUI for a rich local development experience:

```bash
pip install flyte[tui]
```

Run `flyte_intro.py` on the TUI:

```bash
flyte run --tui --local flyte_intro.py main --data '[1,2,3]'
```

<img src="static/flyte-tui.gif" alt="Flyte TUI">

### Flyte Devbox

Flyte Devbox is a docker- and k3s-based local development environment for Flyte.
It allows you to run Flyte workflows and services locally.

```bash
flyte start devbox
```

If port 30080 (UI and Flyte API) or 6443 (Kubernetes API) is taken on your machine, use another one.
The command prints the matching `flyte create config` when it is done:

```bash
flyte start devbox --port 31080:30080 --port 7443:6443
```

Create the configuration file for the devbox:

```bash
flyte create config \
    --endpoint localhost:30080 \
    --project flytesnacks \
    --domain development \
    --builder local \
    --insecure
```

Run on the devbox:

```bash
flyte run flyte_intro.py main --data '[1,2,3]'
```

Check on the devbox — run state, UI and image registry endpoints, and the container image in use:

```bash
flyte get devbox
```

<img src="static/flyte-start-devbox.png" alt="Flyte Start Devbox">

<img src="static/flyte-hello-world.gif" alt="Flyte Hello World">

## Rust Controller (experimental)

<details>

<summary>Developer Guide</summary>

<br>

The Rust controller is an alternative implementation of the remote controller written in Rust and exposed
to Python via maturin / pyo3. Distributed as a separate `flyte_controller_base` wheel so the main SDK does
not need to switch its build toolchain to rust/maturin. Keep important dependencies (notably `flyteidl2`)
in lockstep between `pyproject.toml`, `rs_controller/pyproject.toml`, and `rs_controller/Cargo.toml`.

### Installing the Rust controller


`flyte_controller_base` is an **optional** dependency — `pip install flyte` does not pull it in
automatically. The default Flyte task image (as of #1083) bundles the Rust controller, so tasks
running on the default image work out of the box. You only need the extra when:

- running locally (e.g. `flyte run --local examples/basics/hello_v2.py`), or
- bringing your own task image.

```bash
pip install flyte[rust-controller]
```


### Running with the Rust controller

The Rust controller is gated behind an env var. Set it to `1` (also accepts `true` / `yes`):

```bash
_F_USE_RUST_CONTROLLER=1 python examples/basics/hello_v2.py
```

The driver propagates this env var to all sub-task pods, so both the driver and child actions use the
Rust controller for that run.

> The Rust controller is currently under rapid development and contains gaps: abort RPC on cancel,
> `Code.ABORTED` fast-fail, tunable retries / QPS, graceful `stop()`. See PR #675.

> Dev iteration requires the local image builder. The `flyte_controller_base` wheel is not
> on PyPI until release, and the remote image builder installs all wheels in a layer at once,
> so it cannot resolve `flyte_controller_base` from a sibling layer. Use the local image
> builder while developing the Rust controller:
>
> ```yaml
> # .flyte/config.yaml
> image:
>   builder: local
> ```

### Developing the Rust controller

#### One-time setup

Build the manylinux builder images. They are cached, so you only need to rebuild them when the
build tooling itself changes:

```bash
cd rs_controller
make build-builders
cd ..
```

#### Iteration loop

After every Rust change, run the all-in-one dev target from the repo root:

```bash
REGISTRY=<your-registry> make dev-rs-dist
```

`dev-rs-dist` does four things:

1. `cd rs_controller && make build-wheels` — build manylinux x86_64 + aarch64 wheels (use
   `make build-wheel-local` if you only need a macOS wheel for the driver).
2. `make dist` — build the main `flyte` SDK wheel.
3. `uv run python maint_tools/build_default_image.py --registry $(REGISTRY)` — build the default
   image with both wheels baked in and push it to your registry.
4. `uv pip install --find-links ./rs_controller/dist --no-index --force-reinstall --no-deps flyte_controller_base` —
   refresh the wheel in your local venv so the driver picks up the new build.

After this, any `flyte.TaskEnvironment` that does not pass an explicit `image=` will resolve to the default
debian image and automatically have the Rust wheel layered in. If you do pass an explicit `image=`, the
auto-bake is skipped; in that case, chain `.with_local_rs_controller()` onto the image to bake the Rust wheel
manually.

If you only changed Python (not Rust), you can skip the wheel rebuild and just run `make dist` plus
the rebuild image step. The Rust wheel is reused.

### Build configuration summary

The Rust crate ships with two cargo features so the same project can produce a Rust rlib and a
Python extension wheel:

```toml
[features]
default = ["pyo3/auto-initialize"]            # Rust crate users; links libpython
extension-module = ["pyo3/extension-module"]  # Python wheels; no libpython linking

[lib]
crate-type = ["rlib", "cdylib"]               # Both Rust and Python usage
```

- `pyo3/auto-initialize` embeds Python into Rust (works locally on macOS, fails inside the manylinux
  builder because libpython is unavailable there).
- `pyo3/extension-module` extends Python with Rust (must not link libpython for portable wheels).

So local `cargo run --bin <name>` uses `default` features, and the manylinux builder explicitly
disables defaults and turns on `extension-module`:

```toml
# rs_controller/pyproject.toml
[tool.maturin]
no-default-features = true
features = ["extension-module"]
```

</details>

## Telemetry

The SDK sends crash reports and usage counts (for example, how many runs and deploys
succeed or fail) to help us find bugs. Errors that are clearly user errors are not reported.
To turn this off, set the cross-tool [`DO_NOT_TRACK`](https://donottrack.sh) variable:

```bash
export DO_NOT_TRACK=1
```

To opt out of Flyte alone, set `FLYTE_DISABLE_TELEMETRY=true` instead (the older
`FLYTE_DISABLE_SENTRY=true` still works). The same variables turn off telemetry in the Flyte
backend and console; on Helm deployments set `telemetry.enabled: false`.

## Learn More

- **[Try DevBox Docs](https://www.union.ai/docs/v2/flyte/user-guide/get-started/run-modes/running-devbox/)** - Get started
- **[Try Devbox in Github Codespaces](https://codespaces.new/flyteorg/flyte-devbox-codespace?quickstart=1)** - Get started in the browser
- **[SDK Reference](https://www.union.ai/docs/v2/union/api-reference/flyte-sdk/)** — API reference docs
- **[CLI Reference](https://www.union.ai/docs/v2/union/api-reference/flyte-cli/)** — CLI docs
- **[Features](FEATURES.md)** — Async parallelism, app serving, tracing, and more
- **[Examples](examples/)** — Ready-to-run examples for every feature
- **[Contributing](CONTRIBUTING.md)** — Set up a dev environment and contribute
- **[Slack](https://slack.flyte.org/)** | **[GitHub Discussions](https://github.com/flyteorg/flyte/discussions)** | **[Issues](https://github.com/flyteorg/flyte/issues)**

## License

Flyte 2 is licensed under the [Apache 2.0 License](LICENSE).
