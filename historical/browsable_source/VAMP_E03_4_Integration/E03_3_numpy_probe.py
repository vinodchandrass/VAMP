import numpy as np
import json

tests = {
    "msort": lambda: np.msort(np.array([3, 1, 2])),
    "float_alias": lambda: np.float_(1.5),
    "complex_alias": lambda: np.complex_(1+2j),
    "string_alias": lambda: np.string_("VAMP"),
    "sort_control": lambda: np.sort([3, 1, 2]),
    "mean_control": lambda: np.mean([1, 2, 3]),
    "sum_control": lambda: np.sum([1, 2, 3]),
    "reshape_control": lambda: np.arange(6).reshape(2, 3)
}

results = []

for name, test in tests.items():
    try:
        value = test()
        results.append({
            "claim": name,
            "status": "VALID",
            "result": str(value)
        })
    except AttributeError as exc:
        results.append({
            "claim": name,
            "status": "INVALID",
            "error": str(exc)
        })
    except Exception as exc:
        results.append({
            "claim": name,
            "status": "INDETERMINATE",
            "error": str(exc)
        })

print(json.dumps({
    "numpy_version": np.__version__,
    "results": results
}, indent=2))
