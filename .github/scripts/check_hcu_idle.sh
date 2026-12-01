#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

smi="$1"
attempts="$2"
active_hcu='HCU Index:[[:space:]]*\[[^]]+\]'
for ((attempt = 1; attempt <= attempts; attempt++)); do
  if ! processes="$(timeout --kill-after=1s 5s "${smi}" --showpids)" ||
     [[ "${processes}" != *[![:space:]]* ]]; then
    echo '::error::Failed to query HCU device processes.'
    exit 1
  fi
  if [[ ! "${processes}" =~ ${active_hcu} ]]; then
    printf '%s\n' "${processes}"
    exit 0
  fi
  if ((attempt < attempts)); then
    sleep 1
  fi
done
printf '%s\n' "${processes}"
echo '::error::HCU devices still have active processes.'
timeout --kill-after=1s 5s "${smi}" --showmeminfo vram || :
exit 1
