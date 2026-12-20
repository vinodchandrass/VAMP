import subprocess
import pandas as pd
import json
from pathlib import Path

ROOT = Path("V1/benchmarks/repositories")
DATA = Path("V1/data/repository_drift")
OUT = DATA / "commit_evidence"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA / "E03_3_priority_candidates.csv")
records = []

def git(repo, *args):
    return subprocess.check_output(
        ["git", "-C", str(repo), *args],
        encoding="utf-8",
        errors="replace"
    )

for i, row in enumerate(df.itertuples(index=False), 1):
    repo = ROOT / row.repository
    commit = row.commit
    prefix = f"{row.repository}_{commit[:12]}"

    try:
        parent = git(
            repo, "rev-parse", commit + "^"
        ).strip()

        patch = git(
            repo, "show", "--format=fuller",
            "--no-ext-diff", "--no-renames", commit
        )

        files = git(
            repo, "diff", "--name-status",
            parent, commit
        )

        (OUT / f"{prefix}.patch").write_text(
            patch, encoding="utf-8"
        )

        records.append({
            "repository": row.repository,
            "commit": commit,
            "parent": parent,
            "date": row.date,
            "subject": row.subject,
            "changed_files": files.splitlines(),
            "patch_file": f"{prefix}.patch",
            "status": "PASS"
        })

    except Exception as exc:
        records.append({
            "repository": row.repository,
            "commit": commit,
            "status": "FAIL",
            "error": str(exc)
        })

    if i % 10 == 0 or i == len(df):
        print(f"Processed {i}/{len(df)}", flush=True)

(OUT / "evidence_manifest.json").write_text(
    json.dumps(records, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

passed = sum(r["status"] == "PASS" for r in records)

print("=" * 60)
print("E03.3 SOURCE EVIDENCE EXTRACTION")
print(f"Candidates: {len(df)}")
print(f"Successful: {passed}")
print(f"Failed: {len(df) - passed}")
print(f"Output: {OUT.resolve()}")
