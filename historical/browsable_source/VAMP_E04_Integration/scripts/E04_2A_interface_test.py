import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path("V5/src").resolve()))

from llm_backend import LocalLLM, SUPPORTED_MODELS

OUT = Path("V5/results/E04/E04_2A")
OUT.mkdir(parents=True, exist_ok=True)

schema = {
    "type": "object",
    "properties": {
        "validity": {
            "type": "string",
            "enum": [
                "VALID",
                "INVALID",
                "UNKNOWN"
            ]
        }
    },
    "required": ["validity"],
    "additionalProperties": False
}

cases = [
    (
        "C01",
        "An authoritative executable test confirms "
        "that the stored claim is correct.",
        "VALID"
    ),
    (
        "C02",
        "An authoritative executable test confirms "
        "that the stored claim is incorrect.",
        "INVALID"
    ),
    (
        "C03",
        "No evidence establishes whether the stored "
        "claim is currently correct or incorrect.",
        "UNKNOWN"
    )
]

records = []

print("=" * 65)
print("VAMP V5 - STRUCTURED INTERFACE VALIDATION")
print("=" * 65)

for model in SUPPORTED_MODELS:

    backend = LocalLLM(model)

    for case_id, evidence, expected in cases:

        prompt = (
            "Classify the current validity of a "
            "stored memory using only the evidence "
            "provided below. If the evidence is "
            "insufficient, return UNKNOWN.\n\n"
            f"Evidence: {evidence}\n"
            "Return the required JSON object."
        )

        result = backend.generate(
            prompt,
            schema=schema
        )

        parsed = result.get("parsed") or {}

        result["case"] = case_id
        result["expected"] = expected

        result["correct"] = (
            result["status"] == "PASS"
            and parsed.get("validity") == expected
        )

        records.append(result)

        print(
            f"{model} | {case_id} | "
            f"{result['status']} | "
            f"Expected={expected} | "
            f"Actual={parsed.get('validity')} | "
            f"Correct={result['correct']} | "
            f"{result['latency_seconds']:.2f}s"
        )

(OUT / "interface_validation.json").write_text(
    json.dumps(records, indent=2),
    encoding="utf-8"
)

passed = sum(
    r["status"] == "PASS" for r in records
)

correct = sum(
    r["correct"] for r in records
)

print("\nTotal inference calls:", len(records))
print("Schema-valid complete responses:", passed)
print("Correct classifications:", correct)

print(
    "INTERFACE GATE:",
    "PASS" if passed == len(records)
    else "REVIEW REQUIRED"
)

print("Results:", OUT.resolve())
