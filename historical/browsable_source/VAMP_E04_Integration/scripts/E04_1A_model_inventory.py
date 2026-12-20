import os
import json
from pathlib import Path
from openai import OpenAI
from anthropic import Anthropic
from google import genai

results = {}

try:
    client = OpenAI(timeout=30, max_retries=0)
    models = sorted(m.id for m in client.models.list())
    results["OpenAI"] = {
        "status": "PASS",
        "models": models
    }
except Exception as e:
    results["OpenAI"] = {
        "status": "FAIL",
        "error_type": type(e).__name__
    }

try:
    client = Anthropic(timeout=30, max_retries=0)
    models = sorted(m.id for m in client.models.list())
    results["Anthropic"] = {
        "status": "PASS",
        "models": models
    }
except Exception as e:
    results["Anthropic"] = {
        "status": "FAIL",
        "error_type": type(e).__name__
    }

try:
    client = genai.Client(
        api_key=os.environ["GEMINI_API_KEY"]
    )
    models = sorted(
        m.name for m in client.models.list()
        if m.name
    )
    results["Gemini"] = {
        "status": "PASS",
        "models": models
    }
except Exception as e:
    results["Gemini"] = {
        "status": "FAIL",
        "error_type": type(e).__name__
    }

out = Path("V1/results/E04")
out.mkdir(parents=True, exist_ok=True)

(out / "model_inventory.json").write_text(
    json.dumps(results, indent=2),
    encoding="utf-8"
)

print(json.dumps(results, indent=2))
