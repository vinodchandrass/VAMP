import subprocess
import csv
import re
from pathlib import Path

ROOT = Path("V1/benchmarks/repositories")
OUT = Path("V1/data/repository_drift")
OUT.mkdir(parents=True, exist_ok=True)

REPOS = ["numpy", "pandas", "scikit-learn",
         "fastapi", "pydantic"]

PATTERN = re.compile(
    r"\b(deprecat\w*|remov\w*|breaking|"
    r"incompatib\w*|renam\w*|"
    r"behaviou?r|migration|signature)\b",
    re.IGNORECASE
)

def git(repo, *args):
    return subprocess.check_output(
        ["git", "-C", str(repo), *args],
        encoding="utf-8",
        errors="replace"
    )

releases = []
changes = []

for name in REPOS:
    repo = ROOT / name

    tags = git(
        repo, "for-each-ref",
        "--sort=creatordate",
        "--format=%(refname:short)%09%(creatordate:iso8601)%09%(*objectname)%09%(objectname)",
        "refs/tags"
    )

    for line in tags.splitlines():
        parts = line.split("\t")
        if len(parts) == 4:
            tag, date, peeled, obj = parts
            releases.append([
                name, tag, date, peeled or obj
            ])

    history = git(
        repo, "log", "HEAD",
        "--since=2018-01-01",
        "--until=2025-12-31T23:59:59Z",
        "--no-merges",
        "--format=%H%x09%cs%x09%s"
    )

    count = 0

    for line in history.splitlines():
        parts = line.split("\t", 2)
        if len(parts) != 3:
            continue

        commit, date, subject = parts
        matches = PATTERN.findall(subject)

        if matches:
            changes.append([
                name, commit, date, subject,
                ";".join(sorted(set(
                    x.lower() for x in matches
                )))
            ])
            count += 1

    print(f"{name}: {count:,} candidate changes")

with open(OUT / "release_inventory.csv", "w",
          newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["repository", "tag", "date", "object"])
    w.writerows(releases)

with open(OUT / "candidate_changes.csv", "w",
          newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["repository", "commit", "date",
                "subject", "matched_terms"])
    w.writerows(changes)

print("\n" + "=" * 60)
print("E03.2 INITIAL EXTRACTION")
print("=" * 60)
print(f"Repositories: {len(REPOS)}")
print(f"Release tags: {len(releases):,}")
print(f"Candidate changes: {len(changes):,}")
print(f"Output directory: {OUT.resolve()}")
