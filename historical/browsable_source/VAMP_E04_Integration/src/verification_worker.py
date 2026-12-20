import sys
import json
import warnings
import importlib
import importlib.metadata as md

warnings.filterwarnings("ignore")

PROBES = {
    "NP01": ("numpy", "float_"),
    "NP02": ("numpy", "complex_"),
    "NP03": ("numpy", "msort"),
    "NP04": ("numpy", "string_"),
    "NP05": ("numpy", "mean"),
    "NP06": ("numpy", "sort"),

    "PD01": ("pandas", "DataFrame.append"),
    "PD02": ("pandas", "DataFrame.iteritems"),
    "PD03": ("pandas", "Series.iteritems"),
    "PD04": ("pandas", "DataFrame.lookup"),
    "PD05": ("pandas", "concat"),
    "PD06": ("pandas", "DataFrame.items"),

    "SK01": ("sklearn.preprocessing",
             "OneHotEncoder:sparse"),
    "SK02": ("sklearn.linear_model",
             "LinearRegression:normalize"),
    "SK03": ("sklearn.ensemble",
             "AdaBoostClassifier:base_estimator"),
    "SK04": ("sklearn.preprocessing",
             "StandardScaler"),

    "PY01": ("pydantic", "Field:const"),
    "PY02": ("pydantic", "Field:regex"),
    "PY03": ("pydantic", "BaseModel"),
    "PY04": ("pydantic", "Field")
}

def verify(probe_id):

    if probe_id not in PROBES:
        raise ValueError("Probe not allowlisted")

    module_name, expression = PROBES[probe_id]

    package = module_name.split(".")[0]
    distribution = (
        "scikit-learn"
        if package == "sklearn"
        else package
    )

    result = {
        "probe_id": probe_id,
        "module": module_name,
        "expression": expression,
        "outcome": "UNKNOWN",
        "python": sys.version.split()[0]
    }

    try:
        result["package_version"] = md.version(
            distribution
        )

        module = importlib.import_module(
            module_name
        )

    except Exception as exc:
        result["error_type"] = type(exc).__name__
        result["detail"] = str(exc)
        return result

    try:

        if ":" in expression:

            import inspect

            name, parameter = expression.split(":")
            obj = getattr(module, name)

            if package == "pydantic":

                kwargs = (
                    {"const": True}
                    if parameter == "const"
                    else {"regex": "^a"}
                )

                try:
                    obj("a", **kwargs)
                    result["outcome"] = "VALID"

                except Exception as exc:

                    code = getattr(exc, "code", None)

                    if code in {
                        "removed-kwargs",
                        "removed-kwargs-error"
                    }:
                        result["outcome"] = "INVALID"
                    else:
                        result["outcome"] = "UNKNOWN"

                    result["detail"] = str(exc)

            else:

                signature = inspect.signature(obj)

                result["outcome"] = (
                    "VALID"
                    if parameter in signature.parameters
                    else "INVALID"
                )

                result["signature"] = str(signature)

        else:

            obj = module

            for part in expression.split("."):
                obj = getattr(obj, part)

            result["outcome"] = "VALID"

    except AttributeError as exc:

        result["outcome"] = "INVALID"
        result["detail"] = str(exc)

    except Exception as exc:

        result["outcome"] = "UNKNOWN"
        result["error_type"] = type(exc).__name__
        result["detail"] = str(exc)

    return result

if __name__ == "__main__":

    probe_id = sys.argv[1]

    print(json.dumps(
        verify(probe_id),
        ensure_ascii=True
    ))
