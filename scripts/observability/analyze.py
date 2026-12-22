"""Offline analysis of bounded observations and separate serial controls."""

from pathlib import Path
import collections
import csv
import gzip
import hashlib
import json
import re
import statistics
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "build/observability"
DEST = ROOT / "docs/evidence/evaluator-observability-20261222"
DEST.mkdir(exist_ok=True)
header = (ROOT / "include/bosdi_runtime.h").read_text()


def fields(name):
    return re.findall(
        r"uint64_t (\w+);",
        re.search(r"typedef struct " + name + r" \{(.*?)\}", header, re.S)[1],
    )


RF = fields("BosdiObservationV1")
WF = fields("BosdiObservedWorkV1")
NAMES = RF + ["work_" + n for n in WF]
allruns = [
    json.loads(p.read_text()) for p in sorted((OUT / "runs").glob("*.receipt.json"))
]
runs = [r for r in allruns if r["name"].startswith(("qualified-", "active-"))]
index = {(r["case"], r["workers"], r["trial"], r["arm"]): r for r in runs}


def stats(x):
    return (
        dict(n=len(x), median=statistics.median(x), min=min(x), max=max(x))
        if x
        else None
    )


def decode(row):
    assert len(row["receipt"]) == len(NAMES)
    return dict(zip(NAMES, row["receipt"]))


def cold(r):
    seen = set()
    rows = []
    for row in r["rows"]:
        if row["binding"] in seen:
            continue
        seen.add(row["binding"])
        d = decode(row)
        s = next(
            (
                s
                for g in r["dispatch"]
                for s in g["samples"]
                if [s["chunk"][k] for k in ["sum_ns", "max_ns", "chunks", "lanes"]]
                == row["chunk"]
            ),
            None,
        )
        group = (
            next(
                (g for g in r["dispatch"] if any(s is s0 for s0 in g["samples"])), None
            )
            if s
            else None
        )
        rows.append(
            dict(
                row,
                decoded=d,
                host_wall_ns=s["wall_ns"] if s else row["wall_ns"],
                handle=d["handle"] or (group["handle"] if group else row["binding"]),
                model=group["model"] if group else "no-host-observer",
                workers=s["workers"] if s else d["participating_workers"],
            )
        )
    return rows


def propose(row, reserve=2000, use_dispatch=False):
    su, ma, ch, la = row["chunk"]
    d = row["decoded"]
    wall = d["dispatch_ns"] if use_dispatch else row["host_wall_ns"]
    workers = d["participating_workers"] or row["workers"]
    if la != 128 or ch != 4 or workers < 2 or not (0 < ma <= su) or ma * 4 > su * 3:
        return "abstain", 0, 0
    if su <= 60000 and ma <= 20000:
        lo, hi = su / 4, su * 0.8 + 1000
        return ("serial" if (hi + reserve) * 10 < wall * 9 else "abstain"), lo, hi
    if su >= 100000 and su >= 2 * wall:
        return "parallel", su * 0.3, su * 1.1
    return "abstain", 0, 0


equality = []
for case, trace in sorted({(r["case"], r["trace"]) for r in runs}):
    rs = [r for r in runs if r["case"] == case and r["trace"] == trace]
    assert all(r["status"] == 0 and r["error"] is None for r in rs)
    assert len({r["normalized_sha256"] for r in rs}) == 1
    assert not any(r["before"]["busy"] or r["after"]["busy"] for r in rs)
    if trace:
        assert all(r["physical_states"] > 0 for r in rs)
    equality.append(
        dict(
            case=case,
            trace=trace,
            processes=len(rs),
            normalized_sha256=rs[0]["normalized_sha256"],
            accepted_states=sorted({r["physical_states"] for r in rs}),
        )
    )
# Complete exact receipts; every natural observed call, including the serial controls.
counts = []
for r in runs:
    for i, row in enumerate(r["rows"]):
        d = decode(row)
        if d["version"]:
            assert (
                d["work_attempted_lanes"] == 128
                and d["work_completed_lanes"] == 128
                and not d["work_overflow"]
            )
            assert d["work_attempted_chunks"] == (4 if d["parallel"] else 1)
            assert 1 <= d["participating_workers"] <= min(4, d["pool_workers"])
            counts.append(
                dict(
                    name=r["name"],
                    case=r["case"],
                    workers=r["workers"],
                    arm=r["arm"],
                    ordinal=i,
                    wall_ns=row["wall_ns"],
                    **d,
                )
            )
# Paired process overhead. t=0 is the short traced consumer; t=1,2 are long.
overhead = []
for r in runs:
    if r["arm"] in ["baseline", "auto"]:
        continue
    base = index[(r["case"], r["workers"], r["trial"], "baseline")]
    disabled = index[(r["case"], r["workers"], r["trial"], "disabled")]
    overhead.append(
        dict(
            case=r["case"],
            workers=r["workers"],
            trial=r["trial"],
            trace=r["trace"],
            arm=r["arm"],
            wall_ns=r["wall_ns"],
            versus_baseline_pct=100 * (r["wall_ns"] / base["wall_ns"] - 1),
            versus_disabled_pct=100 * (r["wall_ns"] / disabled["wall_ns"] - 1),
        )
    )
summary = []
for case, w, arm in sorted({(r["case"], r["workers"], r["arm"]) for r in overhead}):
    a = [r for r in overhead if (r["case"], r["workers"], r["arm"]) == (case, w, arm)]
    summary.append(
        dict(
            case=case,
            workers=w,
            arm=arm,
            long_vs_baseline_pct=stats(
                [r["versus_baseline_pct"] for r in a if not r["trace"]]
            ),
            long_vs_disabled_pct=stats(
                [r["versus_disabled_pct"] for r in a if not r["trace"]]
            ),
            short_vs_disabled_pct=stats(
                [r["versus_disabled_pct"] for r in a if r["trace"]]
            ),
        )
    )
cold_costs = []
for run in runs:
    if run["arm"] != "work" or run["workers"] == 1:
        continue
    old = index[(run["case"], run["workers"], run["trial"], "chunks")]
    old_groups = {row["handle"]: row for row in cold(old)}
    for row in cold(run):
        previous = old_groups[row["handle"]]
        cold_costs.append(
            dict(
                case=run["case"],
                workers=run["workers"],
                trial=run["trial"],
                handle=row["handle"],
                chunk_observer_wall_ns=previous["wall_ns"],
                work_observer_wall_ns=row["wall_ns"],
                delta_ns=row["wall_ns"] - previous["wall_ns"],
            )
        )

# Prefix-one proposals and control losses. Abstention executes parallel.
choices = []
for r in runs:
    if r["arm"] not in ["work", "chunks"] or r["workers"] == 1:
        continue
    serial = {
        s["handle"]: s
        for s in cold(index[(r["case"], r["workers"], r["trial"], "serial")])
    }
    init = {x["handle"]: x["ns"] for x in r["policies"]}
    for row in cold(r):
        control = serial[row["handle"]]
        actual = control["host_wall_ns"]
        parallel = row["host_wall_ns"]
        reserve = max(2000, 4 * init.get(row["handle"], 0))
        for method, admission, inner in [
            ("legacy", 2000, False),
            ("initialization", reserve, False),
            ("dispatch_and_counts", reserve, True),
        ]:
            if method == "dispatch_and_counts" and r["arm"] == "chunks":
                continue
            decision, lo, hi = propose(row, admission, inner)
            if method == "dispatch_and_counts":
                d = row["decoded"]
                if (
                    d["work_completed_lanes"] != d["requested_lanes"]
                    or d["work_completed_chunks"] != d["requested_chunks"]
                    or d["work_overflow"]
                ):
                    decision = "abstain"
            winner = "serial" if actual + admission < parallel else "parallel"
            selected = actual + admission if decision == "serial" else parallel
            best = min(actual + admission, parallel)
            choices.append(
                dict(
                    case=r["case"],
                    workers=r["workers"],
                    trial=r["trial"],
                    arm=r["arm"],
                    handle=row["handle"],
                    method=method,
                    decision=decision,
                    serial_control_ns=actual,
                    parallel_observed_ns=parallel,
                    switch_reserve_ns=admission,
                    winner=winner,
                    wrong_active=decision != "abstain" and decision != winner,
                    loss_ns=max(0, selected - best),
                    loss_pct=100 * (selected / best - 1),
                    low_ns=lo,
                    high_ns=hi,
                    interval_hit=(lo <= actual <= hi) if hi else None,
                    chunk_sum_ns=row["chunk"][0],
                    dispatch_ns=row["decoded"]["dispatch_ns"],
                )
            )
choice_summary = []
for hold, arm, method in sorted(
    {("fresh" in c["case"], c["arm"], c["method"]) for c in choices}
):
    a = [
        c
        for c in choices
        if ("fresh" in c["case"], c["arm"], c["method"]) == (hold, arm, method)
    ]
    choice_summary.append(
        dict(
            holdout=hold,
            arm=arm,
            method=method,
            choices=dict(collections.Counter(c["decision"] for c in a)),
            wrong_active=sum(c["wrong_active"] for c in a),
            interval_misses=sum(c["interval_hit"] is False for c in a),
            interval_count=sum(c["interval_hit"] is not None for c in a),
            loss_ns=stats([c["loss_ns"] for c in a]),
            loss_pct=stats([c["loss_pct"] for c in a]),
        )
    )
prefixes = []
for run in runs:
    if run["arm"] not in ("work", "chunks") or run["workers"] == 1:
        continue
    serial_run = index[(run["case"], run["workers"], run["trial"], "serial")]
    serial_groups = {g["handle"]: g for g in serial_run["dispatch"]}
    for group in run["dispatch"]:
        for prefix in (1, 2, 4, 8):
            available = prefix <= len(group["samples"])
            row = dict(
                case=run["case"],
                workers=run["workers"],
                trial=run["trial"],
                arm=run["arm"],
                handle=group["handle"],
                prefix=prefix,
                available=available,
            )
            if available:
                sample = group["samples"][prefix - 1]
                good = [
                    s
                    for s in group["samples"][:prefix]
                    if s["status"] == 0
                    and s["chunk"]["chunks"] == 4
                    and s["chunk"]["lanes"] == 128
                    and s["workers"] >= 2
                    and s["wall_ns"] > 0
                    and 0 < s["chunk"]["max_ns"] <= s["chunk"]["sum_ns"]
                ]
                representative = (
                    sorted(good, key=lambda s: s["chunk"]["sum_ns"])[len(good) // 2]
                    if good
                    else None
                )
                row.update(
                    decision=sample["proposal"],
                    low_ns=sample["serial_low_ns"],
                    high_ns=sample["serial_high_ns"],
                )
                if representative:
                    control = serial_groups[group["handle"]]["samples"][
                        representative["attempt"] - 1
                    ]
                    row.update(
                        representative_attempt=representative["attempt"],
                        parallel_ns=representative["wall_ns"],
                        serial_control_ns=control["wall_ns"],
                        interval_hit=(
                            sample["serial_low_ns"]
                            <= control["wall_ns"]
                            <= sample["serial_high_ns"]
                        )
                        if sample["serial_high_ns"]
                        else None,
                    )
            prefixes.append(row)
with (DEST / "prefixes.csv").open("w") as stream:
    writer = csv.DictWriter(
        stream, list(dict.fromkeys(k for row in prefixes for k in row))
    )
    writer.writeheader()
    writer.writerows(prefixes)
# Statistical comparison, fitted ONLY on development offline controls. This is
# not an identifiable cost decomposition or a runtime-admissible estimator.
pairs = []
for r in runs:
    if r["arm"] != "work" or r["workers"] == 1:
        continue
    serial = {
        s["handle"]: s
        for s in cold(index[(r["case"], r["workers"], r["trial"], "serial")])
    }
    for row in cold(r):
        d = row["decoded"]
        control = serial[row["handle"]]
        feats = [
            d["work_restored_bytes"],
            d["work_cleared_entries"],
            d["work_eval_calls"],
            d["work_resist_residual_calls"],
            d["work_react_residual_calls"],
            d["work_resist_jacobian_calls"],
            d["work_react_jacobian_calls"],
            d["states_per_lane"],
            d["nodes_per_lane"],
        ]
        pairs.append(
            dict(
                case=r["case"],
                workers=r["workers"],
                trial=r["trial"],
                handle=row["handle"],
                features=feats,
                chunk_sum_ns=row["chunk"][0],
                serial_ns=control["host_wall_ns"],
                parallel_ns=row["host_wall_ns"],
            )
        )
train = [p for p in pairs if p["case"].endswith("dev")]
test = [p for p in pairs if p["case"].endswith("fresh")]
x = np.array([p["features"] for p in train], float)
scale = np.maximum(x.max(axis=0), 1)
xx = np.c_[np.ones(len(x)), x / scale]
target = np.array([p["serial_ns"] for p in train])
coef = np.linalg.lstsq(xx, target, rcond=None)[0]
sumscale = sum(p["serial_ns"] * p["chunk_sum_ns"] for p in train) / sum(
    p["chunk_sum_ns"] ** 2 for p in train
)
regression = []
for p in test:
    pred = float(np.r_[1, np.array(p["features"]) / scale] @ coef)
    timing = sumscale * p["chunk_sum_ns"]
    regression.append(
        dict(
            p,
            structural_prediction_ns=pred,
            timing_prediction_ns=timing,
            structural_abs_error_pct=100 * abs(pred - p["serial_ns"]) / p["serial_ns"],
            timing_abs_error_pct=100 * abs(timing - p["serial_ns"]) / p["serial_ns"],
        )
    )
reg_summary = dict(
    training_rows=len(train),
    heldout_rows=len(test),
    feature_columns=xx.shape[1],
    rank=int(np.linalg.matrix_rank(xx)),
    unique_structures=len(set(map(tuple, x))),
    structural_mape_pct=statistics.mean(
        p["structural_abs_error_pct"] for p in regression
    ),
    timing_mape_pct=statistics.mean(p["timing_abs_error_pct"] for p in regression),
    coefficients=coef.tolist(),
    scale=scale.tolist(),
    sum_scale=sumscale,
)
# Actual original-policy runs using new observations, compared with frozen arms.
active = []
for r in runs:
    if r["arm"] != "auto":
        continue
    base = index[(r["case"], r["workers"], r["trial"], "disabled")]
    serial = index[(r["case"], r["workers"], r["trial"], "serial")]
    for g in r["dispatch"]:
        setter = [x["ns"] for x in r["policies"] if x["handle"] == g["handle"]]
        reserve = max(2000, 4 * setter[0])
        active.append(
            dict(
                case=r["case"],
                workers=r["workers"],
                trial=r["trial"],
                handle=g["handle"],
                decision=g["decision"],
                attempts=g["attempts"],
                switches_ns=g["switches_ns"],
                initial_setter_ns=setter[0],
                proposed_reserve_ns=reserve,
                reserve_contains_switches=all(s <= reserve for s in g["switches_ns"]),
                whole_vs_disabled_pct=100 * (r["wall_ns"] / base["wall_ns"] - 1),
                whole_vs_best_control_pct=100
                * (r["wall_ns"] / min(base["wall_ns"], serial["wall_ns"]) - 1),
            )
        )
result = dict(
    reservation=json.loads((OUT / "reservation.json").read_text()),
    equality=equality,
    process_count=len(runs),
    failed_setup_campaign=[
        dict(name=r["name"], status=r["status"], error=r["error"])
        for r in allruns
        if r not in runs
    ],
    choice_summary=choice_summary,
    regression_summary=reg_summary,
    overhead_summary=summary,
    active=active,
    counts_schema=NAMES,
    known_original_failures=[
        "Residual unused-J zero-plane expectations",
        "PSP103 auxiliary scalar-stamp discrepancy",
    ],
    rows=runs,
)
with gzip.open(DEST / "setup-receipts.jsonl.gz", "wt") as stream:
    for row in allruns:
        if row not in runs:
            stream.write(json.dumps(row) + "\n")
for artifact in [
    "baseline.so",
    "chunks.so",
    "observed.so",
    "final.so",
    "observed.text",
    "final.text",
]:
    result.setdefault("bridge_artifacts", {})[artifact] = hashlib.sha256(
        (OUT / artifact).read_bytes()
    ).hexdigest()
result["measured_bridge_sha256"] = (
    "897e49161dee4cdb57a183a1ff9e6845a327ae617dd01b02ec3383fd7166d1a1"
)
result["formatted_build_sha256_before_elf_extraction"] = (
    "bb1cee0088b53c395d94165e330a99fc0421aa23983f47543d0c9c9c499d1745"
)
result["artifact_note"] = (
    "Post-timing objcopy section extraction rewrote the two observed ELF containers. The original hashes above were captured before extraction. Observed and formatted .text are byte-identical; current derived containers have separate hashes. Original PR447 artifacts were never modified."
)
result["inventory_audit"] = json.loads((OUT / "inventory-audit.json").read_text())
with gzip.open(DEST / "receipts.jsonl.gz", "wt") as f:
    for row in result.pop("rows"):
        f.write(json.dumps(row) + "\n")
(DEST / "evidence.json").write_text(json.dumps(result, indent=2))
for name, rows in [
    ("counts", counts),
    ("cold-observer-cost", cold_costs),
    ("cold-decisions", choices),
    ("overhead", overhead),
    ("heldout-predictions", regression),
]:
    with (DEST / f"{name}.csv").open("w") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
# Keep all complete short physical traces compressed, including every arm.
traces = DEST / "traces"
traces.mkdir(exist_ok=True)
for r in runs:
    if r["trace"]:
        src = OUT / "runs" / f"{r['name']}.result.json.gz"
        (traces / src.name).write_bytes(src.read_bytes())
print(
    json.dumps(
        dict(
            processes=len(runs),
            equality=equality,
            choices=choice_summary,
            regression=reg_summary,
            active_decisions=dict(collections.Counter(a["decision"] for a in active)),
            init_ns=stats([a["initial_setter_ns"] for a in active]),
            switch_ns=stats([s for a in active for s in a["switches_ns"]]),
            reserve_misses=sum(not a["reserve_contains_switches"] for a in active),
        ),
        indent=2,
    )
)
