from pathlib import Path
import pandas as pd

out = Path("V1/results/E02_4")

expected = {
    "trial_results.csv": 5600,
    "paired_results.csv": 700,
    "temporal_results.csv.gz": 700000,
    "paired_bootstrap.csv": 98,
    "recovery_results.csv": 500,
    "environment_validation.csv": 3500
}

for name, count in expected.items():
    path = out / name

    if not path.exists():
        print(f"{name:35s} MISSING")
        continue

    df = pd.read_csv(path)

    status = "PASS" if len(df) == count else "FAIL"

    print(
        f"{name:35s} "
        f"{len(df):8d}/{count:<8d} "
        f"{status}"
    )
