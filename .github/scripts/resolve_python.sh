#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# The absolute path is exported through GITHUB_ENV because the actions runner
# rewrites PATH and may drop non-standard interpreter directories from the image.
set -euo pipefail

# Load the DTK environment first, then activate the shared virtualenv so its
# interpreter wins over anything the DTK script prepends to PATH.
if [[ -f /opt/dtk/env.sh ]]; then
  set +u
  # shellcheck disable=SC1091
  source /opt/dtk/env.sh
  set -u
fi
if [[ -f /opt/areal-venv/bin/activate ]]; then
  set +u
  # shellcheck disable=SC1091
  source /opt/areal-venv/bin/activate
  set -u
fi

candidates=()
candidates+=(/opt/areal-venv/bin/python)
if [[ -n "${CI_PYTHON:-}" ]]; then
  candidates+=("${CI_PYTHON}")
fi
if [[ -n "${HCU_CI_PYTHON:-}" ]]; then
  candidates+=("${HCU_CI_PYTHON}")
fi
candidates+=(
  python3
  python
  /usr/local/bin/python3
  /usr/bin/python3
  /opt/dtk/bin/python3
  /opt/dtk/bin/python
  /opt/conda/bin/python3
)

resolved=""
for candidate in "${candidates[@]}"; do
  if command -v "${candidate}" >/dev/null 2>&1; then
    resolved="$(command -v "${candidate}")"
    break
  fi
done

if [[ -z "${resolved}" ]]; then
  echo "::error::No Python interpreter found in the job container"
  exit 1
fi

{
  echo "CI_PYTHON=${resolved}"
  echo "HCU_CI_PYTHON=${resolved}"
} >> "${GITHUB_ENV}"

echo "Resolved Python: ${resolved}"
"${resolved}" -c 'import sys; print(sys.version)'
