#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${repo_root}"

# Build PYTHONPATH from the checkout itself instead of relying on the
# workflow's job-level env, which some self-hosted runners do not forward to
# the container step. Without this, `areal` is silently skipped.
if [[ ! -f "${repo_root}/3rdparty/AReaL/areal/__init__.py" ]]; then
    echo "3rdparty/AReaL is not checked out; run: git submodule update --init --recursive" >&2
    exit 2
fi
export PYTHONPATH="${repo_root}:${repo_root}/3rdparty/AReaL:${repo_root}/3rdparty/Megatron-LM-das:${repo_root}/3rdparty/Megatron-LM-das/3rdparty/Megatron-LM:${repo_root}/3rdparty/Megatron-bridge-das:${repo_root}/3rdparty/Megatron-bridge-das/hcu_megatron_bridge/src:${repo_root}/3rdparty/Megatron-bridge-das/3rdparty/Megatron-Bridge/src:/opt/sglang/python${PYTHONPATH:+:${PYTHONPATH}}"

exec "${HCU_CI_PYTHON:-python3}" -m pytest \
    -q -rs --maxfail=1 --durations=20 \
    -o cache_dir=/tmp/pytest-cache \
    --junitxml="${HCU_CI_JUNIT_XML:-pytest-cpu.xml}" \
    tests/unit
