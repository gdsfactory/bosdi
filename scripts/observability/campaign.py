"""Serialized actual solves. Exclusive receipts; no retries of completed rows."""

from pathlib import Path
import gzip
import hashlib
import json
import os
import re
import resource
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "build/observability"
RUNS = OUT / "runs"
RUNS.mkdir(exist_ok=True)
reservation = json.loads((OUT / "reservation.json").read_text())
for artifact, digest in reservation["artifacts"].items():
    p = (
        OUT / "transient_benchmark"
        if artifact == "transient_benchmark"
        else OUT / "models" / artifact
    )
    assert hashlib.sha256(p.read_bytes()).hexdigest() == digest, p


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def save(p, x):
    with p.open("x") as f:
        json.dump(x, f, indent=2)


def inventory():
    p = subprocess.check_output(["ps", "-eo", "pid,comm,pcpu,args"], text=True)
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
    busy = [
        s
        for s in p.splitlines()
        if len(s.split()) > 3
        and (s.split()[1] in heavy or Path(s.split()[3]).name in heavy)
    ]
    return dict(
        busy=busy, load=os.getloadavg(), affinity=sorted(os.sched_getaffinity(0))
    ), p


def norm(x):
    ignored = {
        "timings",
        "bosdi_observed_workers",
        "bosdi_observed_parallel_calls",
        "bosdi_probe_workers",
        "bosdi_probe_parallel_calls",
        "osdi_prepare_phases",
        "osdi_setup_seconds",
        "bosdi_pool_threads",
    }
    if isinstance(x, dict):
        return {
            k: norm(v)
            for k, v in x.items()
            if k not in ignored and not k.endswith("_seconds")
        }
    if isinstance(x, list):
        return [norm(v) for v in x]
    if isinstance(x, str):
        return re.sub(r"pool capacity [0-9]+;", "pool capacity <configured>;", x)
    return x


def run(case, w, t, arm, phase="qualified"):
    name = f"{phase}-{case}-{w}-{t}-{arm}"
    receipt = RUNS / f"{name}.receipt.json"
    if receipt.exists():
        return
    c = json.loads((OUT / f"{case}.json").read_text())
    trace = t == 0
    if trace:
        c["controller"]["trace_accepted_states"] = True
        c["output_times"] = [0.0, 3e-6 if case.startswith("rc") else 1e-10]
    lib = OUT / f"adapter-{'work' if arm in ('serial', 'auto') else arm}.so"
    for b in c["netlist"]["osdi"].values():
        b["bosdi_library"] = str(lib)
        b["bosdi_threads"] = w
    ip = RUNS / f"{name}.input.json"
    rp = RUNS / f"{name}.result.json"
    assert not rp.exists()
    ip.write_text(json.dumps(c))
    before, ps = inventory()
    with gzip.open(RUNS / f"{name}.before.txt.gz", "wt") as f:
        f.write(ps)
    if before["busy"]:
        raise RuntimeError(
            "timing deferred; active builds/benchmarks: " + str(before["busy"])
        )
    env = dict(os.environ)
    for k in list(env):
        if (
            k.endswith("_EVAL_PROFILE")
            or k.startswith(("CX_", "BOSDI_"))
            or k
            in [
                "DOWNSTREAM_EVAL_PROFILE",
                "RAYON_NUM_THREADS",
            ]
        ):
            env.pop(k)
    env.update(
        CX_PREPARED="1",
        CX_AUTO_MODE="serial"
        if arm == "serial"
        else "auto_transfer"
        if arm == "auto"
        else "observe"
        if arm in ("work", "chunks")
        else "fixed",
    )
    args = [str(OUT / "transient_benchmark"), str(ip), str(rp)]
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    start = time.monotonic_ns()
    try:
        p = subprocess.run(args, env=env, capture_output=True, timeout=90)
        code = p.returncode
        stderr = p.stderr
        error = None
    except subprocess.TimeoutExpired as e:
        code = -999
        stderr = e.stderr or b""
        error = "timeout"
    wall = time.monotonic_ns() - start
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    machine, ps = inventory()
    with gzip.open(RUNS / f"{name}.after.txt.gz", "wt") as f:
        f.write(ps)
    with gzip.open(RUNS / f"{name}.stderr.gz", "wb") as f:
        f.write(stderr)
    raw = rp.read_bytes() if rp.exists() else b"null"
    y = json.loads(raw)
    normalized = norm(y)
    with gzip.open(RUNS / f"{name}.result.json.gz", "wb") as f:
        f.write(raw)
    rows = []
    policies = []
    dispatch = []
    for line in stderr.decode(errors="replace").splitlines():
        for tag, group in [
            ("WORK_RECEIPT ", rows),
            ("POLICY_INIT ", policies),
            ("AUTO_DISPATCH ", dispatch),
        ]:
            if line.startswith(tag):
                group.append(json.loads(line[len(tag) :]))
    rec = dict(
        name=name,
        case=case,
        workers=w,
        trial=t,
        arm=arm,
        trace=trace,
        status=code,
        error=error or (y.get("error") if y else stderr.decode(errors="replace")),
        wall_ns=wall,
        cpu_seconds=after.ru_utime + after.ru_stime - usage.ru_utime - usage.ru_stime,
        rss_kib=after.ru_maxrss,
        before=before,
        after=machine,
        rows=rows,
        policies=policies,
        dispatch=dispatch,
        input_sha256=sha_bytes(ip.read_bytes()),
        result_sha256=sha_bytes(raw),
        normalized_sha256=sha_bytes(json.dumps(normalized, sort_keys=True).encode()),
        binary_sha256=sha_bytes((OUT / "transient_benchmark").read_bytes()),
        adapter_sha256=sha_bytes(lib.read_bytes()),
        physical_states=len(y.get("transient", {}).get("accepted_history", []))
        if y
        else 0,
        timings=y.get("timings") if y else None,
    )
    save(receipt, rec)
    # Identical authored input is reconstructible from reserved input + row above.
    with gzip.open(RUNS / f"{name}.input.json.gz", "wb") as f:
        f.write(ip.read_bytes())
    ip.unlink()
    if rp.exists():
        rp.unlink()
    print(
        name, code, round(wall / 1e9, 4), len(rows), rec["physical_states"], flush=True
    )
    if machine["busy"]:
        raise RuntimeError(
            "timing collision retained; defer following process: "
            + str(machine["busy"])
        )


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "smoke":
        for case in ["rc-dev", "psp-dev"]:
            run(case, 4, 0, "work", "smoke-tag-adapter")
    else:
        for case in ["rc-dev", "psp-dev", "rc-fresh", "psp-fresh"]:
            for w in [1, 4, 12]:
                for t in range(3):
                    arms = [
                        "baseline",
                        "disabled",
                        "chunks",
                        "counts",
                        "work",
                        "serial",
                    ]
                    arms = arms[t:] + arms[:t]
                    for arm in arms:
                        run(case, w, t, arm)
