#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

smi="$1"
attempts="$2"
for ((attempt = 1; attempt <= attempts; attempt++)); do
  if ! processes="$(timeout 5 "${smi}" --showpids)"; then
    echo '::error::Failed to query HCU device processes.'
    exit 1
  fi
  if ! grep -Eq 'HCU Index:[[:space:]]*\[[^]]+\]' <<< "${processes}"; then
    printf '%s\n' "${processes}"
    exit 0
  fi
  if ((attempt < attempts)); then
    sleep 1
  fi
done
printf '%s\n' "${processes}"
echo '::error::HCU devices still have active processes.'
timeout 5 "${smi}" --showmeminfo vram || :
exit 1
