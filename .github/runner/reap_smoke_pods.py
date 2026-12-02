# SPDX-License-Identifier: Apache-2.0
"""Remove leftover HCU job Pods independently of the Actions runner process."""

import json
import ssl
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

LABEL = "areal-ci.hygon-ai.github.io/job"
LABEL_VALUE = "smoke"
RUNNER_PREFIX = "hygon-bw1100-8card-"
JOB_SUFFIX = "-workflow"
MINIMUM_AGE = timedelta(minutes=2)
SERVICE_ACCOUNT = Path("/var/run/secrets/kubernetes.io/serviceaccount")


def reap(request, pods_path, now):
    selector = urlencode({"labelSelector": f"{LABEL}={LABEL_VALUE},runner-pod"})
    for pod in request("GET", f"{pods_path}?{selector}")["items"]:
        meta = pod["metadata"]
        labels = meta.get("labels", {})
        runner = labels.get("runner-pod", "")
        name = meta["name"]
        if (
            labels.get(LABEL) != LABEL_VALUE
            or not runner.startswith(RUNNER_PREFIX)
            or name != runner[: 63 - len(JOB_SUFFIX)] + JOB_SUFFIX
            or meta.get("deletionTimestamp")
        ):
            continue
        created = datetime.fromisoformat(meta["creationTimestamp"])
        if now - created < MINIMUM_AGE:
            continue

        status = pod.get("status", {})
        expired = (
            status.get("phase") == "Failed"
            and status.get("reason") == "DeadlineExceeded"
        )
        owner = request("GET", f"{pods_path}/{quote(runner, safe='')}")
        if owner is not None and not expired:
            if owner.get("status", {}).get("phase") not in ("Succeeded", "Failed"):
                continue

        result = request(
            "DELETE",
            f"{pods_path}/{quote(name, safe='')}",
            {
                "apiVersion": "v1",
                "kind": "DeleteOptions",
                "preconditions": {
                    "uid": meta["uid"],
                    "resourceVersion": meta["resourceVersion"],
                },
            },
        )
        if result is not None:
            if expired:
                reason = "job deadline exceeded"
            elif owner is None:
                reason = "runner Pod is gone"
            else:
                reason = "runner Pod has terminated"
            print(f"Requested deletion of {name}: {reason}")


def main():
    namespace = (SERVICE_ACCOUNT / "namespace").read_text().strip()
    token = (SERVICE_ACCOUNT / "token").read_text().strip()
    context = ssl.create_default_context(cafile=str(SERVICE_ACCOUNT / "ca.crt"))

    def request(method, path, body=None):
        req = Request(
            f"https://kubernetes.default.svc{path}",
            method=method,
            data=None if body is None else json.dumps(body).encode(),
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urlopen(req, context=context, timeout=5) as response:
                return json.load(response)
        except HTTPError as exc:
            if exc.code == 404 or (method == "DELETE" and exc.code == 409):
                return None  # The resource is gone or changed. Retry on the next tick.
            raise

    path = f"/api/v1/namespaces/{quote(namespace, safe='')}/pods"
    reap(request, path, datetime.now(timezone.utc))


if __name__ == "__main__":
    main()
