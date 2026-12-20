"""Read-only VAMP release-candidate verification (stdlib; no inference)."""
import argparse
import csv
import hashlib
import json
import math
import sqlite3
import zipfile
from pathlib import Path, PurePosixPath
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT / "historical/VAMP_E11"
EXPECTED_EVIDENCE = "aff388d67be535ecd1103849ce6a456480bdde59d261289b54967ac781abd614"

def require(ok, message):
    if not ok:
        raise RuntimeError("FAIL: " + message)

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def check_hashes(directory, manifest):
    n = 0
    for line in manifest.read_text(encoding="utf-8-sig").splitlines():
        expected, relative = line.split("  ", 1)
        rel = PurePosixPath(relative)
        require(not rel.is_absolute() and ".." not in rel.parts, "unsafe manifest member")
        p = directory.joinpath(*rel.parts)
        require(p.is_file() and sha(p) == expected, f"checksum {p.relative_to(ROOT)}")
        n += 1
    return n

def check_zip_copy(archive, directory):
    with zipfile.ZipFile(archive) as z:
        require(z.testzip() is None, f"ZIP CRC {archive.name}")
        count = 0
        for m in z.infolist():
            rel = PurePosixPath(m.filename.replace(chr(92), "/"))
            require(not rel.is_absolute() and ".." not in rel.parts, "unsafe ZIP member")
            if m.is_dir():
                continue
            p = directory.joinpath(*rel.parts)
            require(p.is_file() and p.read_bytes() == z.read(m),
                    f"archive/copy mismatch {archive.name}/{rel}")
            count += 1
    return count

def verify():
    n = check_hashes(ROOT, ROOT / "MANIFEST.sha256")
    print(f"PASS consolidated SHA-256 manifest: {n} files")
    n = check_hashes(LEGACY, LEGACY / "manifest.sha256")
    print(f"PASS unchanged E11 manifest: {n} files")
    for archive in (LEGACY / "source_archives").glob("*.zip"):
        with zipfile.ZipFile(archive) as z:
            require(z.testzip() is None, archive.name)
            for m in z.infolist():
                rel = PurePosixPath(m.filename.replace(chr(92), "/"))
                if rel.suffix == ".py":
                    p = ROOT / "historical/browsable_source" / archive.stem / rel
                    require(p.is_file() and p.read_bytes() == z.read(m),
                            f"browsable source {archive.name}/{rel}")
    print("PASS historical ZIP CRC and browsable source identity")
    for name in ("VAMP_E06_1F_core", "VAMP_E06_1F_4", "VAMP_E06_1G", "VAMP_E07"):
        p = ROOT / "experiments" / name
        print(f"PASS {name} manifest: {check_hashes(p, p/'SHA256SUMS.txt')} files")
    result = ROOT / "results"
    a6, a7 = result / "E06_1G", result / "E07_semantic"
    d6, d7 = a6 / "independent_results", a7 / "semantic_results"
    for filename, path in (("E06_1G_Final_Results.zip", a6), ("E07_Final_Results.zip", a7)):
        print(f"PASS original results ZIP {filename}: {check_zip_copy(result/filename, path)} files")
    p6, p7 = a6 / "frozen/frozen_protocol.json", a7 / "frozen/frozen.json"
    f6, f7 = read_json(p6), read_json(p7)
    r6p, r7p = d6 / "E06_1G_report.json", d7 / "E07_report.json"
    r6, r7 = read_json(r6p), read_json(r7p)
    require(sha(p6) == r6["frozen_sha256"] == (a6/"frozen/frozen_protocol.sha256").read_text().strip(), "E06 freeze")
    require(sha(p7) == r7["frozen_sha256"] == (a7/"frozen/frozen.sha256").read_text().strip(), "E07 freeze")
    require(f7["registry_frozen_sha256"] == sha(p6) and f7["registry_report_sha256"] == sha(r6p) 
            and f7["fit"] == f6["fit"], "E06-E07 linkage")
    for frozen, name in ((f6, "VAMP_E06_1G"), (f7, "VAMP_E07")):
        for path, digest in frozen["source_hashes"].items():
            require(sha(ROOT/"experiments"/name/path) == digest, f"frozen source {name}/{path}")
    plan = read_json(d7 / "plan.json")
    planhash = hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    require(planhash == r7["plan_sha256"] == (d7/"plan_sha256.txt").read_text().strip(), "canonical E07 plan")
    print("PASS frozen code, plan, E06/E07 parent registry and report linkage")
    t6, t7 = rows(d6/"trajectory_metrics.csv"), rows(d7/"trajectory_metrics.csv")
    c6, q7, turns7 = rows(d6/"calibration_common_history.csv"), rows(d7/"task_outcomes.csv"), rows(d7/"turn_metrics.csv")
    require(len(t6) == r6["trajectory_runs"] == 3600 and len(c6) == r6["common_history_rows"] == 17280, "E06 counts")
    require(len({(r["rep"], r["policy"], r["mode"]) for r in t6}) == 3600, "E06 trajectory keys")
    require(all(sum(int(r[k]) for k in ("wrong", "correct", "abstain")) == 48 for r in t6), "E06 outcomes")
    require(all(0 <= int(r["checks"]) <= (48 if r["policy"] == "AlwaysVerify" else 12) for r in t6), "E06 budgets")
    require(len(t7)==r7["trajectories"]==96 and len(q7)==r7["task_outcomes"]==4608 and len(turns7)==2304 and len(plan)==1152, "E07 counts")
    require(len({(r["rep"],r["policy"],r["mode"],r["model"]) for r in t7})==96 and all(0<=int(r["checks"])<=12 for r in t7), "E07 keys/budgets")
    dbpath = (d7 / "responses.sqlite").resolve()
    with sqlite3.connect(dbpath.as_uri()+"?mode=ro", uri=True) as conn:
        require(conn.execute("PRAGMA integrity_check").fetchone()[0]=="ok", "E07 response database")
        count = conn.execute("SELECT COUNT(*) FROM cache").fetchone()[0]
        require(count==r7["unique_completed_calls"]==996, "unique cached calls")
    require(sum(int(r["logical_call"]) for r in turns7)==r7["logical_calls"]==2006, "logical call count")
    for t, r, models, nrep, expected in ((t6, r6, False, 180, r6["primary"]["delta"]),
                                          (t7, r7, True, 12, r7["paired_semantic_loss"]["delta"])):
        delta = []
        for rep in range(nrep):
            cell = [x for x in t if int(x["rep"])==rep]
            a = [float(x["loss"]) for x in cell if x["policy"]=="VAMP_Immediate"]
            b = [float(x["loss"]) for x in cell if x["policy"]=="TTL"]
            require(len(a)==len(b)==(4 if models else 2), "paired scenario cells")
            delta.append(sum(a)/len(a)-sum(b)/len(b))
        require(math.isclose(sum(delta)/len(delta), expected, abs_tol=1e-10), "reported scenario mean difference")
    print("PASS E06 and E07 recorded counts, budgets, cached responses and paired mean differences")
    print("PASS_LOCAL_CANDIDATE — no experiments/LLM calls executed")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-external", action="store_true", help="Require separately retained historical E07 evidence ZIP")
    args = ap.parse_args()
    verify()
    external = ROOT / "external_evidence/VAMP_E07_Evidence.zip"
    if external.is_file():
        require(sha(external)==EXPECTED_EVIDENCE, "historical external evidence SHA-256")
        with zipfile.ZipFile(external) as z:
            require(z.testzip() is None, "historical external evidence CRC")
        print("PASS external historical evidence — run original E11 verifier for additional provenance")
    else:
        require(not args.require_external, "historical evidence archive missing")
        print("HOLD_EXTERNAL_ARCHIVE — historical evidence not checked here; public release not ready")

if __name__=="__main__":
    main()
