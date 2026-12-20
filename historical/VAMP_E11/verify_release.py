"""Read-only release integrity verification. No simulation, probes, or LLM calls."""
import hashlib, json, sys, zipfile
from pathlib import Path
root = Path(__file__).resolve().parent
if len(sys.argv) != 2:
    raise SystemExit("Usage: python VAMP_E11/verify_release.py VAMP_E07_Evidence.zip")
evidence = Path(sys.argv[1])
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):
            h.update(b)
    return h.hexdigest()
def check(label,ok):
    print(f"{label}: {'PASS' if ok else 'FAIL'}")
    if not ok: raise SystemExit(1)
v=0
for line in (root/'manifest.sha256').read_text().splitlines():
    expected, rel = line.split('  ',1)
    p=root/rel
    if not (p.is_file() and sha(p)==expected):
        raise SystemExit(f"FAIL: {rel}")
    v+=1
check(f"Bundle SHA-256 ({v} member files)",True)
check("Companion archive SHA-256",evidence.is_file() and sha(evidence)=="aff388d67be535ecd1103849ce6a456480bdde59d261289b54967ac781abd614")
with zipfile.ZipFile(evidence) as z:
    check(f"Companion ZIP CRC ({len(z.infolist())} entries)",z.testzip() is None)
    p=json.loads(z.read('V5/results/E05/E05_1B/protocol.json'))
    a=root/'source_archives/VAMP_Change_Evidence.zip'
    check("E05.1B frozen build source",sha(root/'scripts/E05_1B_build.py')==p['source_sha256'])
    check("E05.1B frozen changes archive",sha(a)==p['archive_sha256'])
    with zipfile.ZipFile(a) as cz:
        tasks=[t for t in p['tasks'] if t['commit']]
        check(f"E05.1B linked candidate patch hashes ({len(tasks)} entries)",len(tasks)==11 and all(hashlib.sha256(cz.read(f"{t['package']}_{t['commit']['commit'][:12]}.patch")).hexdigest()==t['patch_sha256'] for t in tasks))
    archived=json.loads(z.read('V5/results/E04/E04_1C/summary.json'))['model_inventory']
    saved=json.loads((root/'metadata/local_model_inventory.json').read_text())
    check("E04.1C initial model inventory (2 full digests)",saved==archived and len(saved['models'])==2 and all(len(m['digest'])==64 for m in saved['models']))
for a in sorted((root/'source_archives').glob('*.zip')):
    with zipfile.ZipFile(a) as z: check(f"Source ZIP CRC ({a.name})",z.testzip() is None)
print("E11 RELEASE INTEGRITY PASS. This verifies archived bytes and provenance, not independent experimental replication.")
