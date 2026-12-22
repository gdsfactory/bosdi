"""Prepare isolated current-source controls and reserved PR447 solve fixtures.

The executable must be the frozen PR447 study executable. Source/artifact hashes
are recorded and the model identities are checked against the PR evidence.
This helper never builds or runs a benchmark. Pass a new output directory.
"""

from pathlib import Path
import argparse
import hashlib
import io
import json
import shutil
import subprocess
import tarfile


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--downstream-evidence",
        type=Path,
        required=True,
        help="PR447 specs/evidence/bosdi-auto-20261222.json",
    )
    p.add_argument("--executable", type=Path, required=True)
    p.add_argument("--resistor", type=Path, required=True)
    p.add_argument("--capacitor", type=Path, required=True)
    p.add_argument("--psp103", type=Path, required=True)
    p.add_argument(
        "--baseline-revision", default="cced7367a7a012d098e8904e244acf4e55c5b44c"
    )
    a = p.parse_args()
    root = Path(__file__).resolve().parents[2]
    out = root / "build/observability"
    out.mkdir(parents=True, exist_ok=False)
    e = json.loads(a.downstream_evidence.read_text())
    inputs = a.downstream_evidence.with_suffix("")
    expected = {Path(k).name: v for k, v in e["identity"]["artifacts"].items()}
    models = out / "models"
    models.mkdir()
    for n in ["resistor", "capacitor", "psp103"]:
        src = getattr(a, n)
        assert digest(src) == expected[n + ".osdi"]
        shutil.copy2(src, models / (n + ".osdi"))
    assert digest(a.executable) in {r["binary_sha256"] for r in e["runs"]}
    shutil.copy2(a.executable, out / "transient_benchmark")
    rev = subprocess.check_output(
        ["git", "rev-parse", a.baseline_revision], cwd=root, text=True
    ).strip()
    for name in ["baseline", "chunks"]:
        tree = out / name
        tree.mkdir()
        data = subprocess.check_output(
            ["git", "archive", rev, "Cargo.toml", "Cargo.lock", "src", "LICENSE"],
            cwd=root,
        )
        with tarfile.open(fileobj=io.BytesIO(data)) as archive:
            archive.extractall(tree, filter="data")
        if name == "chunks":
            subprocess.run(
                ["patch", "-p1", "--batch", "-i", str(inputs / "bosdi-adaptive.patch")],
                cwd=tree,
                check=True,
            )
    manifest = dict(
        bosdi=rev,
        pr="5085084bddd6f4da27a6c1cc3598edc1778aa0c2",
        artifacts={
            p.name: digest(p)
            for p in [out / "transient_benchmark", *models.glob("*.osdi")]
        },
        inputs={},
    )
    for case in ["rc-dev", "psp-dev"]:
        c = json.loads((inputs / f"{case}.json").read_text())
        for binding, m in c["netlist"]["osdi"].items():
            m["path"] = str(
                models
                / (
                    "psp103.osdi"
                    if case.startswith("psp")
                    else "resistor.osdi"
                    if binding == "r"
                    else "capacitor.osdi"
                )
            )
        for label, hold in [(case, False), (case.replace("dev", "fresh"), True)]:
            h = json.loads(json.dumps(c))
            if hold:
                h["netlist"]["name"] += "-fresh-holdout"
                for d in h["netlist"]["instances"]:
                    v = d.get("parameters", {})
                    if "resistance_ohm" in v:
                        v["resistance_ohm"] = 4700.0
                    if "capacitance_F" in v:
                        v["capacitance_F"] = 1.5e-6
                    if "W" in v:
                        v["W"] *= 1.17
                        v["L"] *= 0.93
                    if case.startswith("psp") and "waveform" in d:
                        d["waveform"]["low"] = 0.7
            path = out / f"{label}.json"
            path.write_text(json.dumps(h, indent=2))
            manifest["inputs"][label] = digest(path)
    (out / "reservation.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
