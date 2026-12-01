# HCU CI workflows

These workflows validate the public AReaL-das source on self-hosted Kubernetes runners.
Each job runs inside the HCU runtime image selected by the `HCU_IMAGE` repository
variable. Model weights remain local to eligible HCU runners and are never downloaded or
exposed by a workflow.

HCU patch tests live under `tests/unit/`; hardware training checks use the model smoke
workflow. CI entrypoint scripts live under `.github/scripts/`. Upstream tests belong to
the AReaL submodule.

The HCU workflows trigger on the `labeled` activity type of `pull_request_target`. A job
runs only when the `run-ci` label is added to a non-draft pull request; maintainers can
also start a workflow manually with `workflow_dispatch`. Because `pull_request_target`
uses the workflow definition from the default branch, changes to these workflow files
are exercised by dispatching the workflow on the branch or after merging.

The repository ruleset file lists the source, CPU unit and model smoke checks as
required. Apply the ruleset in GitHub to enforce it on the default branch. Add a line
such as `CI_MODELS: qwen3-4b-megatron` to select cases; comma-separated cases run
sequentially without adding the default. If the line is absent or empty,
`qwen3-4b-megatron` runs. Unknown or malformed names fail the check. The model smoke
workflow reads the PR body when the `run-ci` label is added and does not rerun when the
description is edited afterwards.

`.github/model-cases.yaml` is the case registry (JSON syntax, valid YAML). Each entry
names an example configuration, a model path relative to the shared model root, and its
GPU count. The shared Python runner supports single-node, eight-HCU GSM8K examples. Each
new case references the example YAML and a model directory under the shared root. It
must not label a reduced checkpoint as a full model. The registry currently contains
only `qwen3-4b-megatron`; other models are not implied to be supported until their cases
are added and verified.

## `hcu-source-checks.yml`

Runs public source-level checks on the CPU-only `hygon-build` Kubernetes runner inside
the HCU image: `pre-commit run --all-files`, Python compilation and shell syntax checks,
and a `requirements.txt` policy check for internal HCU build pins. It is intended to
catch syntax errors early and does not require HCU devices.

## `hcu-image-test.yml`

Runs an HCU runtime smoke check inside the existing HCU image on the one-card
`hygon-bw1100-1card` Kubernetes runner. The image comes from the `base_image`
`workflow_dispatch` input when provided and otherwise from the `HCU_IMAGE` repository
variable; this workflow does not build an image. It checks that:

- the image imports AReaL-das and SGLang;
- the image uses HCU PyTorch and exposes at least one HCU device;
- the installed SGLang distribution is version 0.5.12 or later;
- the checked-out Python source compiles, the HCU test scripts pass shell syntax checks,
  and the HCU Megatron adapter imports.

The image must already provide a compatible Python environment, `/opt/dtk/env.sh`, and
the HCU runtime. The runner must expose `/dev/kfd`, `/dev/dri`, and `/dev/mkfd`.

### Required repository configuration

Create the following GitHub Actions repository variables before enabling the workflows:

| Variable                  | Required value                                                                        |
| ------------------------- | ------------------------------------------------------------------------------------- |
| `HCU_IMAGE`               | HCU runtime image used for every HCU job container.                                   |
| `HCU_CI_PYTHON`           | Optional Python executable for source checks and CPU tests; defaults to `python3`.    |
| `AREAL_CI_MODELS_ROOT_V2` | Shared root containing model directories, with `qwen3/Qwen3-4B` for the default case. |

Hardware jobs require the HCU device files `/dev/kfd`, `/dev/dri`, and `/dev/mkfd`. The
image must already provide the HCU-specific binary stack, including HCU PyTorch, SGLang,
and its kernels. The model smoke runner must also mount the shared model root configured
by `AREAL_CI_MODELS_ROOT_V2`. Keep registry credentials and access tokens out of
repository variables and workflow files.

### `hcu-pr-model-smoke.yml`

Runs the selected model smoke cases on an eligible eight-HCU `hygon-bw1100-8card`
Kubernetes runner inside the HCU image. The default case runs two-step Qwen3-4B GRPO
(Megatron actor + SGLang rollout). It uses `pull_request_target` so fork pull requests
can use the target repository's CI variables, and checks out the merge commit SHA from
the event that triggered the job. When that SHA is unavailable (for example on a
conflicted pull request), it uses the head commit SHA from the same event. Checking out
fork code in this context requires `allow-unsafe-pr-checkout: true` in
`actions/checkout@v6`.

Configure the image and model directory as repository variables. Each case records a
relative `model_path`; the CI resolves it under `AREAL_CI_MODELS_ROOT_V2`, which the
Kubernetes runner mounts. The root and model directories must be readable on every
eligible runner.

| Repository variable       | Purpose                                                                              |
| ------------------------- | ------------------------------------------------------------------------------------ |
| `HCU_IMAGE`               | HCU runtime image used by the job container                                          |
| `AREAL_CI_MODELS_ROOT_V2` | Shared root containing model directories, with `qwen3/Qwen3-4B` for the default case |

The workflow resolves the Python interpreter with `.github/scripts/resolve_python.sh`.
It loads `/opt/dtk/env.sh` and activates `/opt/areal-venv` when present for the training
step. SGLang is expected in the image or that virtualenv.

The checked-out source is available in the job workspace and the runner provides the
shared model directory; the smoke run only reads the model. It uses `/dev/kfd`,
`/dev/dri`, `/dev/mkfd`, and the host HCU management library, then launches
`python3 -m hcu_areal.launch` with a generated config for two GRPO steps, 256 maximum
new tokens and two samples per prompt. The job succeeds only when the training log
contains exactly two completed steps, confirms step 2, and records rollout acceptance,
successful versioned weight updates, plus weight-update timing and gradient norm for
each step. A zero gradient still passes this smoke check and does not demonstrate a
parameter update. The generated test configuration defaults to two CPUs for each actor
worker without an explicit CPU request and sets the CPU thread count to two, allowing
the training, rollout and evaluation roles to be scheduled on a 32-CPU runner. Because
Qwen3-4B is a dense model, the workflow disables SGLang's optional AITER MoE backend. It
generates a small deterministic math dataset in the job workspace, so the smoke test
does not depend on Hugging Face network access or a node-local dataset cache. Logs and
runtime files are retained for 14 days when GitHub's artifact service is reachable; an
artifact service outage does not replace the training result. Log upload is skipped when
a run is cancelled so the runner can proceed to container teardown. The workflow checks
HCU processes before training and after each case. It fails when the process query is
unusable or an HCU remains occupied after the shutdown grace period. Use a dedicated or
externally scheduled runner to avoid competing allocations.

### Container teardown

The workflow runs training in the Kubernetes job container. Its Bash step forwards INT
and TERM to the training process group and force-stops surviving processes in that group
after five seconds. Removal of the job Pod is handled by the runner's `cleanup_job`
container hook, outside the job Pod. The hook must be enabled on the ephemeral
Kubernetes runner and allowed to list and delete its job Pods. See the
[GitHub Kubernetes runner setup](https://docs.github.com/en/actions/how-tos/manage-runners/use-actions-runner-controller/deploy-runner-scale-sets#using-docker-in-docker-or-kubernetes-mode-for-containers).

Set `spec.activeDeadlineSeconds` on the job Pod template as a fallback if the runner
disappears before invoking its hook. Allow time for image startup in addition to the
120-minute workflow timeout. The deadline stops the containers. Runner-side or cluster
garbage collection still has to remove the Pod object.

To verify this on a new runner, dispatch one smoke run to completion and cancel a second
after training starts. Find the runner Pod name in the GitHub job log and confirm that
`kubectl -n <namespace> get pods -l runner-pod=<runner-pod-name>` returns no Pods after
each run. On the assigned idle node, check `hy-smi --showpids` and
`hy-smi --showmeminfo vram` against the pre-run readings. A successful training log
alone does not establish that the job Pod was removed.

### Scope of the current smoke checks

The model smoke workflow uses the `hygon-bw1100-8card` Kubernetes runner. Every matching
runner must provide eight HCUs, the HCU image, and the shared model root. Because
`pull_request_target` checks out and executes the pull request merge ref (or the head
commit when the merge commit is unavailable), repository administrators must treat this
workflow as trusted-runner execution of contributor code. The workflow opts in with
`allow-unsafe-pr-checkout: true` as required by `actions/checkout@v6`. Note that GitHub
associates `pull_request_target` check runs with the base-branch commit; if the ruleset
requires the model smoke context on the pull request head, confirm the reported checks
or add a companion workflow that reports against `github.event.pull_request.head.sha`.
These workflows are not public online-service tests and do not publish a container
image.

## Organization quality gate

Pull requests targeting `v2.1.0` also trigger `quality-gate.yml` on opening,
synchronization, reopening and marking ready for review. Its `Checks` job calls the
shared HYGON-AI PR quality workflow (`pr-quality-gate.yml@stable`) independently of the
HCU jobs.
