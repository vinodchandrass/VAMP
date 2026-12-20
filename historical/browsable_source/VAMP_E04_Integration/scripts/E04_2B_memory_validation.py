import sys
import json
import tempfile
from pathlib import Path

sys.path.insert(
    0, str(Path("V5/src").resolve())
)

from memory_store import MemoryStore

OUT = Path("V5/results/E04/E04_2B")
OUT.mkdir(parents=True, exist_ok=True)

results = []

def check(name, condition):

    passed = bool(condition)

    results.append({
        "test": name,
        "passed": passed
    })

    print(
        f"{name:<52} "
        f"{'PASS' if passed else 'FAIL'}"
    )

def rejects(fn):

    try:
        fn()
    except (ValueError, KeyError):
        return True

    return False

print("=" * 70)
print("VAMP V5 - E04.2B PERSISTENT MEMORY VALIDATION")
print("=" * 70)

with tempfile.TemporaryDirectory() as temp:

    db_path = Path(temp) / "memory_test.sqlite"

    store = MemoryStore(db_path)

    m = store.create(
        "M01",
        "NumPy provides np.float_",
        "SOFTWARE",
        prior=0.8
    )

    check(
        "T01 New memory is unverified",
        m.lifecycle == "UNVERIFIED"
    )

    check(
        "T02 Write does not establish confirmation",
        m.confirmed_at is None
    )

    check(
        "T03 Prior probability preserved",
        m.validity_probability == 0.8
    )

    check(
        "T04 Duplicate memory rejected",
        rejects(lambda: store.create(
            "M01", "Duplicate", "SOFTWARE"
        ))
    )

    m = store.record_evidence(
        "M01", "VALID", "LLM_GENERATION"
    )

    check(
        "T05 LLM evidence cannot confirm validity",
        m.confirmed_at is None
        and m.lifecycle == "UNVERIFIED"
    )

    check(
        "T06 Non-gold evidence preserves belief",
        m.validity_probability == 0.8
    )

    m = store.record_evidence(
        "M01", "VALID",
        "CONTROLLED_GOLD_TEST",
        gold_confirmed=True
    )

    check(
        "T07 Gold evidence activates memory",
        m.lifecycle == "ACTIVE"
    )

    check(
        "T08 Confirmation timestamp recorded",
        m.confirmed_at is not None
    )

    confirmed = m.confirmed_at

    m = store.update_belief("M01", 0.65)

    check(
        "T09 Posterior update recorded",
        m.validity_probability == 0.65
    )

    check(
        "T10 Posterior does not reset confirmation",
        m.confirmed_at == confirmed
    )

    store.create(
        "M02",
        "NumPy provides np.float64",
        "SOFTWARE"
    )

    m = store.add_dependency(
        "M01", "M02",
        "SHARED_SOURCE", 0.9
    )

    check(
        "T11 Typed dependency stored",
        len(m.dependencies) == 1
        and m.dependencies[0]["relation"]
        == "SHARED_SOURCE"
    )

    check(
        "T12 Invalid dependency rejected",
        rejects(lambda: store.add_dependency(
            "M01", "M02", "UNKNOWN_TYPE"
        ))
    )

    check(
        "T13 Self dependency rejected",
        rejects(lambda: store.add_dependency(
            "M01", "M01", "REQUIRES"
        ))
    )

    check(
        "T14 Unvalidated replacement rejected",
        rejects(lambda: store.supersede(
            "M01", "M02"
        ))
    )

    m = store.record_evidence(
        "M01", "INVALID",
        "CONTROLLED_GOLD_TEST",
        gold_confirmed=True
    )

    check(
        "T15 Invalidated memory marked correctly",
        m.lifecycle == "INVALIDATED"
        and m.validity_probability == 0
    )

    check(
        "T16 Invalidated memory excluded from reuse",
        "M01" not in {
            x.key for x in store.candidates()
        }
    )

    store.record_evidence(
        "M02", "VALID",
        "CONTROLLED_GOLD_TEST",
        gold_confirmed=True
    )

    old = store.supersede("M01", "M02")

    check(
        "T17 Validated supersession recorded",
        old.lifecycle == "SUPERSEDED"
        and old.superseded_by == "M02"
    )

    check(
        "T18 Historical knowledge preserved",
        len(store.history("M01")) >= 6
    )

    store.close()

    store = MemoryStore(db_path)

    check(
        "T19 Persistence across database reopening",
        store.get("M01").lifecycle
        == "SUPERSEDED"
        and store.get("M02").lifecycle
        == "ACTIVE"
    )

    check(
        "T20 Invalid posterior rejected",
        rejects(lambda: store.update_belief(
            "M02", 1.5
        ))
    )

    store.archive("M02")

    check(
        "T21 Archived memory excluded",
        len(store.candidates()) == 0
    )

    check(
        "T22 Archived knowledge remains recoverable",
        store.get("M02").lifecycle
        == "ARCHIVED"
    )

    store.close()

passed = sum(r["passed"] for r in results)

report = {
    "experiment": "E04.2B",
    "architecture": "VAMP V5",
    "total_tests": len(results),
    "passed": passed,
    "failed": len(results) - passed,
    "results": results
}

(OUT / "memory_validation.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 70)
print("Total validation checks:", len(results))
print("Passed:", passed)
print("Failed:", len(results) - passed)

print(
    "MEMORY GATE:",
    "PASS" if passed == len(results)
    else "FAIL"
)

print("Results:", OUT.resolve())

if passed != len(results):
    sys.exit(1)
