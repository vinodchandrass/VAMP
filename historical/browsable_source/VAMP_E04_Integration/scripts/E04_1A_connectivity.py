import os
import json
import importlib.metadata as md
from pathlib import Path
from datetime import datetime, timezone

report = {
    "experiment": "E04.1A",
    "architecture": "VAMP V5",
    "timestamp": datetime.now(timezone.utc).isoformat(),
    "providers": {}
}

def safe_error(exc):
    return {
        "status": "FAIL",
        "error_type": type(exc).__name__,
        "status_code": getattr(exc, "status_code", None)
    }

def check_provider(name, env_key, package, discover):
    result = {
        "credential_present": bool(os.getenv(env_key, "").strip())
    }

    try:
        result["sdk_version"] = md.version(package)
    except md.PackageNotFoundError:
        result["status"] = "SDK_MISSING"
        report["providers"][name] = result
        return

    if not result["credential_present"]:
        result["status"] = "KEY_MISSING"
    else:
        try:
            models = discover()
            result["status"] = "PASS"
            result["model_count"] = len(models)
            result["models"] = sorted(models)
        except Exception as exc:
            result.update(safe_error(exc))

    report["providers"][name] = result

def openai_models():
    from openai import OpenAI
    client = OpenAI(timeout=30, max_retries=0)
    return [m.id for m in client.models.list()]

def anthropic_models():
    from anthropic import Anthropic
    client = Anthropic(timeout=30, max_retries=0)
    return [m.id for m in client.models.list()]

def gemini_models():
    from google import genai
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    return [m.name for m in client.models.list() if m.name]

check_provider(
    "OpenAI", "OPENAI_API_KEY",
    "openai", openai_models
)

check_provider(
    "Anthropic", "ANTHROPIC_API_KEY",
    "anthropic", anthropic_models
)

check_provider(
    "Gemini", "GEMINI_API_KEY",
    "google-genai", gemini_models
)

out = Path("V5/results/E04/E04_1A_connectivity.json")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(report, indent=2), encoding="utf-8")

print("\nVAMP V5 - E04.1A CONNECTIVITY")
print("=" * 50)

for name, result in report["providers"].items():
    print(f"\n{name}: {result['status']}")
    print("Credential present:", result["credential_present"])
    print("SDK version:", result.get("sdk_version", "N/A"))
    print("Available models:", result.get("model_count", 0))

    if "error_type" in result:
        print("Error type:", result["error_type"])
        print("Status code:", result["status_code"])

passed = sum(
    p["status"] == "PASS"
    for p in report["providers"].values()
)

print("\nFunctional discovery backends:", passed)
print("Report:", out.resolve())

if passed:
    print("DISCOVERY GATE: PASS")
else:
    print("DISCOVERY GATE: BLOCKED")
