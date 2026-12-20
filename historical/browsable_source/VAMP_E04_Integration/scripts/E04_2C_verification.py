import sys
import json
from pathlib import Path
from collections import Counter

sys.path.insert(
    0, str(Path("V5/src").resolve())
)

from verification_tools import execute_probe
from verification_worker import PROBES

OUT = Path("V5/results/E04/E04_2C")
OUT.mkdir(parents=True, exist_ok=True)

EXPECTED_INVALID = {
    "NP01", "NP02", "NP03", "NP04",
    "PD01", "PD02", "PD03", "PD04",
    "SK01", "SK02", "SK03",
    "PY01", "PY02"
}

records = []

print("=" * 75)
print("VAMP V5 - E04.2C EXECUTABLE VERIFICATION")
print("=" * 75)

for probe_id in PROBES:

    for snapshot in ("old", "new"):

        expected = (
            "INVALID"
            if snapshot == "new"
            and probe_id in EXPECTED_INVALID
            else "VALID"
        )

        result = execute_probe(
            probe_id, snapshot
        )

        result["expected"] = expected

        result["correct"] = (
            result["outcome"] == expected
        )

        records.append(result)

        print(
            f"{probe_id} | "
            f"{snapshot:3} | "
            f"Expected={expected:7} | "
            f"Actual={result['outcome']:7} | "
            f"{'PASS' if result['correct'] else 'FAIL'} | "
            f"{result['latency_seconds']:.2f}s",
            flush=True
        )

        (OUT / "verification_results.json").write_text(
            json.dumps(records, indent=2),
            encoding="utf-8"
        )

correct = sum(r["correct"] for r in records)

counts = Counter(
    r["outcome"] for r in records
)

summary = {
    "experiment": "E04.2C",
    "total_probes": len(PROBES),
    "total_executions": len(records),
    "correct": correct,
    "incorrect": len(records) - correct,
    "outcomes": dict(counts),
    "mean_latency_seconds": (
        sum(r["latency_seconds"] for r in records)
        / len(records)
    )
}

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 75)
print("FINAL VERIFICATION SUMMARY")
print("=" * 75)

for key, value in summary.items():
    print(f"{key}: {value}")

print(
    "VERIFICATION GATE:",
    "PASS" if correct == len(records)
    else "REVIEW REQUIRED"
)

print("Results:", OUT.resolve())
