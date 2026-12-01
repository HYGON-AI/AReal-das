# SPDX-License-Identifier: Apache-2.0
import unittest
from datetime import datetime, timezone

from reap_smoke_pods import LABEL, LABEL_VALUE, reap

NOW = datetime(2026, 12, 1, 0, 10, tzinfo=timezone.utc)
PATH = "/api/v1/namespaces/ci-runners/pods"


def job(suffix, *, runner_prefix="hygon-bw1100-8card-", age_minutes=5, expired=False):
    runner = runner_prefix + suffix
    return {
        "metadata": {
            "name": runner + "-workflow",
            "labels": {LABEL: LABEL_VALUE, "runner-pod": runner},
            "uid": "uid-" + suffix,
            "resourceVersion": "42",
            "creationTimestamp": f"2026-12-01T00:{10 - age_minutes:02}:00Z",
        },
        "status": {"phase": "Failed", "reason": "DeadlineExceeded"} if expired else {},
    }


class ReaperTest(unittest.TestCase):
    def test_only_removes_eligible_jobs(self):
        unrelated = job("unrelated")
        unrelated["metadata"]["labels"].pop(LABEL)
        helper = job("helper")
        helper["metadata"]["name"] += "-step"
        deleting = job("deleting")
        deleting["metadata"]["deletionTimestamp"] = NOW.isoformat()
        pods = [
            job("active"),
            job("gone"),
            job("finished"),
            job("expired", expired=True),
            job("young", age_minutes=1),
            job("foreign", runner_prefix="another-runner-"),
            unrelated,
            helper,
            deleting,
        ]
        deletes = []

        def request(method, path, body=None):
            if method == "DELETE":
                deletes.append((path, body["preconditions"]))
                return {}
            if path.startswith(f"{PATH}?"):
                self.assertIn("labelSelector=", path)
                return {"items": pods}
            suffix = path.removeprefix(f"{PATH}/hygon-bw1100-8card-")
            if suffix == "gone":
                return None
            if suffix == "finished":
                return {"status": {"phase": "Succeeded"}}
            if suffix in ("active", "expired"):
                return {"status": {"phase": "Running"}}
            self.fail(f"Unexpected request: {method} {path}")

        reap(request, PATH, NOW)
        self.assertEqual(
            deletes,
            [
                (
                    f"{PATH}/hygon-bw1100-8card-{suffix}-workflow",
                    {"uid": f"uid-{suffix}", "resourceVersion": "42"},
                )
                for suffix in ("gone", "finished", "expired")
            ],
        )

    def test_runner_lookup_error_prevents_deletion(self):
        def request(method, path, body=None):
            self.assertEqual(method, "GET")
            if path.startswith(f"{PATH}?"):
                return {"items": [job("unknown")]}
            raise PermissionError("runner lookup forbidden")

        with self.assertRaises(PermissionError):
            reap(request, PATH, NOW)


if __name__ == "__main__":
    unittest.main()
