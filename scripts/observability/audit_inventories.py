"""Recheck complete retained process snapshots, including truncated comm names."""

from pathlib import Path
import gzip
import json

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "build/observability"
heavy = {
    "cargo",
    "rustc",
    "rustdoc",
    "clippy-driver",
    "cc1",
    "cc1plus",
    "ninja",
    "transient_benchmark",
    "openvaf-r",
    "bosdi_lane_scaling",
}
failed = []
checked = 0
for p in (OUT / "runs").glob("*.txt.gz"):
    if not p.name.startswith(("qualified-", "active-")):
        continue
    checked += 1
    with gzip.open(p, "rt") as f:
        for line in f:
            parts = line.split()
            if len(parts) > 3 and (parts[1] in heavy or Path(parts[3]).name in heavy):
                failed.append(dict(snapshot=p.name, line=line))
result = dict(snapshots=checked, collisions=failed)
(OUT / "inventory-audit.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result))
assert not failed
