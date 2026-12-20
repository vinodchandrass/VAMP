import json
import time
import urllib.request

BASE_URL = "http://localhost:11434"

SUPPORTED_MODELS = (
    "llama3.2:3b",
    "qwen3:4b"
)

class LocalLLM:

    def __init__(
        self,
        model,
        seed=42,
        temperature=0,
        num_ctx=4096
    ):

        if model not in SUPPORTED_MODELS:
            raise ValueError("Unsupported model")

        self.model = model
        self.seed = seed
        self.temperature = temperature
        self.num_ctx = num_ctx

    def generate(
        self,
        prompt,
        schema=None,
        num_predict=512
    ):

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "format": schema if schema else "json",
            "options": {
                "temperature": self.temperature,
                "seed": self.seed,
                "num_ctx": self.num_ctx,
                "num_predict": num_predict
            }
        }

        if self.model.startswith("qwen3"):
            payload["think"] = False

        request = urllib.request.Request(
            BASE_URL + "/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json"
            }
        )

        start = time.perf_counter()

        result = {
            "model": self.model,
            "status": "FAIL",
            "parsed": None,
            "raw": None,
            "json_valid": False,
            "complete": False
        }

        try:

            with urllib.request.urlopen(
                request, timeout=300
            ) as response:

                data = json.loads(
                    response.read().decode("utf-8")
                )

            result["raw"] = data.get("response", "")

            result["prompt_tokens"] = data.get(
                "prompt_eval_count", 0
            )

            result["generated_tokens"] = data.get(
                "eval_count", 0
            )

            result["done_reason"] = data.get(
                "done_reason"
            )

            result["complete"] = (
                data.get("done") is True
                and data.get("done_reason") != "length"
            )

            parsed = json.loads(result["raw"])

            if not isinstance(parsed, dict):
                raise ValueError(
                    "Response is not a JSON object"
                )

            result["parsed"] = parsed
            result["json_valid"] = True

            if schema is not None:
                import jsonschema
                jsonschema.validate(parsed, schema)

            if not result["complete"]:
                raise ValueError(
                    "Incomplete generation"
                )

            result["status"] = "PASS"

        except Exception as exc:

            result["error_type"] = type(exc).__name__
            result["error"] = str(exc)

        result["latency_seconds"] = (
            time.perf_counter() - start
        )

        return result
