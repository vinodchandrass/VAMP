import json
from pathlib import Path
from collections import Counter

SOURCE = Path(
    "V5/results/E04/E04_1C/raw_results.json"
)

OUT = Path("V5/results/E04/E04_2A")
OUT.mkdir(parents=True, exist_ok=True)

records = json.loads(
    SOURCE.read_text(encoding="utf-8-sig")
)

audit = []

def classify(record):

    if record.get("status") != "PASS":
        return "INFERENCE_FAILURE"

    if not record.get("json_valid"):
        return "INVALID_JSON"

    expected = record["expected"]
    actual = record.get("parsed")

    if not isinstance(actual, dict):
        return "INVALID_OBJECT"

    for key, value in expected.items():

        if key not in actual:
            return "MISSING_FIELD"

        if type(actual[key]) is not type(value):
            return "TYPE_MISMATCH"

        if actual[key] != value:
            return "INCORRECT_VALUE"

    if set(actual) != set(expected):
        return "EXTRA_FIELDS"

    return "CORRECT"

print("=" * 65)
print("VAMP V5 - E04.2A RESPONSE AUDIT")
print("=" * 65)

for record in records:

    category = classify(record)

    row = {
        "model": record["model"],
        "case": record["case"],
        "repeat": record["repeat"],
        "expected": record["expected"],
        "actual": record.get("parsed"),
        "category": category
    }

    audit.append(row)

    if category != "CORRECT":
        print("\nModel:", row["model"])
        print("Case:", row["case"])
        print("Repeat:", row["repeat"])
        print("Expected:", row["expected"])
        print("Actual:", row["actual"])
        print("Category:", category)

summary = {}

for model in sorted({r["model"] for r in audit}):

    rows = [r for r in audit if r["model"] == model]

    counts = Counter(
        r["category"] for r in rows
    )

    summary[model] = dict(counts)

    print("\nMODEL:", model)

    for category, count in counts.items():
        print(f"  {category}: {count}")

report = {
    "experiment": "E04.2A",
    "total_records": len(audit),
    "summary": summary,
    "audit": audit
}

(OUT / "response_audit.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nRecords audited:", len(audit))
print("Output:", OUT.resolve())
print("RESPONSE AUDIT: COMPLETE")
