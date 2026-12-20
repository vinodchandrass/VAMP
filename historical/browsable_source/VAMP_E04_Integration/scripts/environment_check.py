import sys
import platform
import importlib
import json
from pathlib import Path

packages = [
    "numpy",
    "pandas",
    "scipy",
    "networkx",
    "sklearn",
    "matplotlib",
    "pytest",
    "statsmodels"
]

report = {
    "python": sys.version,
    "platform": platform.platform(),
    "packages": {}
}

print("=" * 60)
print("VAMP V1 - ENVIRONMENT VALIDATION")
print("=" * 60)

failed = []

for name in packages:
    try:
        module = importlib.import_module(name)
        version = getattr(module, "__version__", "unknown")
        report["packages"][name] = version
        print(f"{name:15s} {version:15s} PASS")
    except Exception as exc:
        report["packages"][name] = str(exc)
        failed.append(name)
        print(f"{name:15s} FAIL: {exc}")

report["status"] = "PASS" if not failed else "FAIL"

output = Path("V1/manifests/environment.json")
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(report, indent=2), encoding="utf-8")

print("-" * 60)
print("Environment status:", report["status"])
print("Manifest:", output.resolve())

sys.exit(1 if failed else 0)
