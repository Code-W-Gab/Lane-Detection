"""Offline checks. Uses only the Python standard library and never arms the robot."""
import csv
import hashlib
import json
import re
from pathlib import Path

root = Path(__file__).resolve().parent
def check(ok, message):
    if not ok:
        raise SystemExit(message)

config = json.loads((root / "models/scene_threshold.json").read_text())
digest = hashlib.sha256((root / "models/best.pt").read_bytes()).hexdigest()
check(digest == config["best_sha256"], "Checkpoint digest mismatch")
for md in root.rglob("README.md"):
    if ".venv" in md.parts:
        continue
    for link in re.findall(r"\]\(([^)]+)\)", md.read_text(encoding="utf-8")):
        if not link.startswith(("http:", "https:", "#")):
            check((md.parent / link.split("#")[0]).exists(), f"Missing link in {md.name}: {link}")
rows = []
for log in sorted((root / "results/test_2").glob("*/*.csv")):
    check(log.with_suffix(".mp4").is_file(), f"Missing video for {log}")
    with log.open(encoding="utf-8-sig", newline="") as stream:
        rows.extend(csv.DictReader(stream))
pulses = [r for r in rows if r["event"] == "pulse_sent_and_stopped"]
counts = (len(rows), len(pulses), sum(r["decision"] == "CROSS STRAIGHT" for r in pulses),
          sum(r["event"] == "model_stop" for r in rows))
print("Observations, pulses, crossing pulses, model stops", counts)
check(counts == (2550, 123, 14, 17), "Archived trial totals changed. Update the evidence index.")
print("PASS - model digest, README links and archived Test 2 totals")
