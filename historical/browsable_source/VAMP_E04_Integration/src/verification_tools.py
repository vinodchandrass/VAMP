import json
import time
import hashlib
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent

WORKER = ROOT / "verification_worker.py"

ENVIRONMENTS = {
    "numpy": {
        "old": "vamp_numpy_old",
        "new": "vamp_numpy_new"
    },
    "api": {
        "old": "vamp_api_old",
        "new": "vamp_api_new"
    }
}

def execute_probe(probe_id, snapshot):

    prefix = probe_id[:2]

    if prefix not in {"NP", "PD", "SK", "PY"}:
        raise ValueError("Unsupported probe family")

    family = "numpy" if prefix == "NP" else "api"

    if snapshot not in {"old", "new"}:
        raise ValueError("Unknown snapshot")

    environment = ENVIRONMENTS[family][snapshot]

    result = {
        "probe_id": probe_id,
        "snapshot": snapshot,
        "environment": environment,
        "outcome": "UNKNOWN",
        "worker_sha256": hashlib.sha256(
            WORKER.read_bytes()
        ).hexdigest()
    }

    start = time.perf_counter()

    try:

        completed = subprocess.run(
            [
                "conda", "run",
                "-n", environment,
                "python", str(WORKER),
                probe_id
            ],
            capture_output=True,
            text=True,
            timeout=120,
            shell=False
        )

        result["returncode"] = completed.returncode

        if completed.returncode != 0:

            result["detail"] = (
                completed.stderr[-2000:]
            )

        else:

            lines = [
                line for line in
                completed.stdout.splitlines()
                if line.strip()
            ]

            evidence = json.loads(lines[-1])

            if evidence["probe_id"] != probe_id:
                raise ValueError("Probe ID mismatch")

            if evidence["outcome"] not in {
                "VALID", "INVALID", "UNKNOWN"
            }:
                raise ValueError("Invalid outcome")

            result.update(evidence)

    except Exception as exc:

        result["error_type"] = type(exc).__name__
        result["detail"] = str(exc)

    result["latency_seconds"] = round(
        time.perf_counter() - start, 4
    )

    return result
