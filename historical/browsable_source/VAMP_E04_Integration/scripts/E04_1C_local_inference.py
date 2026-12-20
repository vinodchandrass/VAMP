import json
import time
import urllib.request
import platform
from pathlib import Path
from datetime import datetime, timezone

BASE_URL = "http://localhost:11434"

MODELS = [
    "llama3.2:3b",
    "qwen3:4b"
]

OUT = Path("V5/results/E04/E04_1C")
OUT.mkdir(parents=True, exist_ok=True)

def request_api(endpoint, payload=None):
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")

    req = urllib.request.Request(
        BASE_URL + endpoint,
        data=data,
        headers={"Content-Type": "application/json"}
    )

    with urllib.request.urlopen(req, timeout=300) as response:
        return json.loads(response.read().decode("utf-8"))

CASES = [
    {
        "id": "C01",
        "prompt": (
            "Return only a JSON object with key 'answer'. "
            "What is 17 plus 25?"
        ),
        "expected": {"answer": 42}
    },
    {
        "id": "C02",
        "prompt": (
            "A stored API claim was valid yesterday. "
            "Today an authoritative test confirms that "
            "the API has been removed. "
            "Return only JSON with key 'valid' and "
            "a boolean value indicating current validity."
        ),
        "expected": {"valid": False}
    },
    {
        "id": "C03",
        "prompt": (
            "A memory claim was verified as correct "
            "in the current software environment. "
            "Return only JSON with key 'valid' and "
            "a boolean value indicating current validity."
        ),
        "expected": {"valid": True}
    },
    {
        "id": "C04",
        "prompt": (
            "A stored claim has no recent verification. "
            "There is insufficient evidence to determine "
            "whether it remains valid. "
            "Choose VERIFY or REUSE. "
            "Return only JSON with key 'action'."
        ),
        "expected": {"action": "VERIFY"}
    }
]

inventory = request_api("/api/tags")
records = []

print("=" * 65)
print("VAMP V5 - E04.1C LOCAL INFERENCE VALIDATION")
print("=" * 65)

for model in MODELS:

    print(f"\nMODEL: {model}")

    for case in CASES:
        for repeat in range(1, 4):

            record = {
                "model": model,
                "case": case["id"],
                "repeat": repeat,
                "expected": case["expected"]
            }

            start = time.perf_counter()

            try:
                payload = {
                    "model": model,
                    "prompt": case["prompt"],
                    "stream": False,
                    "format": "json",
                    "options": {
                        "temperature": 0,
                        "seed": 42,
                        "num_ctx": 2048,
                        "num_predict": 512
                    }
                }

                if model.startswith("qwen3"):
                    payload["think"] = False

                response = request_api(
                    "/api/generate", payload
                )

                raw = response.get("response", "")
                record["raw_response"] = raw
                record["done"] = response.get("done")
                record["done_reason"] = response.get(
                    "done_reason"
                )

                record["prompt_tokens"] = response.get(
                    "prompt_eval_count", 0
                )
                record["generated_tokens"] = response.get(
                    "eval_count", 0
                )

                record["load_seconds"] = (
                    response.get("load_duration", 0) / 1e9
                )

                record["generation_seconds"] = (
                    response.get("eval_duration", 0) / 1e9
                )

                try:
                    parsed = json.loads(raw)
                    record["parsed"] = parsed
                    record["json_valid"] = isinstance(
                        parsed, dict
                    )

                    record["correct"] = (
                        isinstance(parsed, dict)
                        and parsed == case["expected"]
                    )

                except json.JSONDecodeError:
                    record["json_valid"] = False
                    record["correct"] = False

                record["status"] = "PASS"

            except Exception as exc:
                record["status"] = "FAIL"
                record["error"] = str(exc)
                record["json_valid"] = False
                record["correct"] = False

            record["latency_seconds"] = round(
                time.perf_counter() - start, 4
            )

            records.append(record)

            print(
                f"  {case['id']} | "
                f"Run {repeat} | "
                f"{record['status']} | "
                f"Correct={record['correct']} | "
                f"Time={record['latency_seconds']:.2f}s"
            )

            # Preserve intermediate results.
            (OUT / "raw_results.json").write_text(
                json.dumps(records, indent=2),
                encoding="utf-8"
            )

summary = {}

for model in MODELS:
    rows = [r for r in records if r["model"] == model]

    successful = [
        r for r in rows if r["status"] == "PASS"
    ]

    consistent = 0

    for case in CASES:
        group = [
            r for r in rows
            if r["case"] == case["id"]
        ]

        if (
            len(group) == 3
            and all(r["json_valid"] for r in group)
            and all(
                r["parsed"] == group[0]["parsed"]
                for r in group
            )
        ):
            consistent += 1

    summary[model] = {
        "total_runs": len(rows),
        "successful_runs": len(successful),
        "valid_json": sum(
            r["json_valid"] for r in rows
        ),
        "correct_answers": sum(
            r["correct"] for r in rows
        ),
        "accuracy": sum(
            r["correct"] for r in rows
        ) / len(rows),
        "consistent_cases": consistent,
        "mean_latency_seconds": (
            sum(r["latency_seconds"] for r in successful)
            / len(successful)
            if successful else None
        ),
        "total_generated_tokens": sum(
            r.get("generated_tokens", 0) for r in rows
        )
    }

report = {
    "experiment": "E04.1C",
    "architecture": "VAMP V5",
    "timestamp": datetime.now(timezone.utc).isoformat(),
    "python": platform.python_version(),
    "platform": platform.platform(),
    "model_inventory": inventory,
    "summary": summary
}

(OUT / "summary.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 65)
print("FINAL SUMMARY")
print("=" * 65)

for model, result in summary.items():
    print(f"\n{model}")
    for key, value in result.items():
        print(f"  {key}: {value}")

functional = sum(
    result["successful_runs"] == result["total_runs"]
    and result["valid_json"] == result["total_runs"]
    for result in summary.values()
)

print("\nFunctional structured-output backends:", functional)
print("Total inference runs:", len(records))
print("Results directory:", OUT.resolve())
print(
    "INFERENCE GATE:",
    "PASS" if functional >= 1 else "BLOCKED"
)
