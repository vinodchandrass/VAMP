from pathlib import Path
import pandas as pd

out = Path("V1/results/E01_6")

files = {
    "trial_results.csv": 63000,
    "paired_results.csv": 9000,
    "estimation_results.csv": 3000,
    "adaptive_selection_audit.csv": 3000
}

for name, expected in files.items():
    path = out / name

    if not path.exists():
        print(f"{name}: MISSING")
        continue

    df = pd.read_csv(path)

    status = (
        "PASS" if len(df) == expected
        else "FAIL"
    )

    print(
        f"{name:35s} "
        f"{len(df):6d}/{expected} {status}"
    )

for name in [
    "estimation_summary.csv",
    "condition_comparison.csv",
    "harmful_verification.csv",
    "fallback_summary.csv"
]:
    path = out / name

    if path.exists():
        print("\n" + "="*70)
        print(name.upper())
        print("="*70)
        print(
            pd.read_csv(path)
            .round(6)
            .to_string(index=False)
        )
