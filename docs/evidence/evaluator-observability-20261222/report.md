# Evaluator observability investigation, 2026-12-22

Public copy: downstream project identifiers and private repository links have been redacted. Numerical measurements are
unchanged. Original records are retained privately; generic downstream paths and commands are illustrative, not directly
reproducible public dependencies.

The extra measurements improve work accounting and can support an artifact-specific prior. They **do not qualify a
general serial-cost estimate from one cold parallel DC call**. Keep the optional receipt as a diagnostic prototype; do
not make Downstream's default scheduling depend on it. The simple receipt-based admission candidate abstained more often
than the original chunk observer on the fresh RC holdout. A development-trained structural predictor improved held-out
point error, but its rank-deficient feature matrix prevents interpreting the fitted coefficients as independent work
costs.

## Sources and isolation

Read the downstream study, its `specs/features/bosdi-auto-experiment.md`, output-free study notebook, committed receipt,
diagnostic patches and reproduction scripts at `5085084bddd6f4da27a6c1cc3598edc1778aa0c2`. GitHub connector
authentication failed; read-only `gh` access and the existing local Git objects supplied the sources. Read the
repository guidance and Downstream architecture entry point/implementation map. Original source trees and evidence were
read-only throughout.

This isolated BOSDI checkout began at `cced7367a7a012d098e8904e244acf4e55c5b44c`. Compared with the experiment's
`1167de0eea5dcb8a1f9fac22b1081d37fa7b3909`, the checked lane/snapshot/dispatch/ extraction path remains applicable.
Setup parameter handling, legacy-0.5 selection, the exact current ABI tag and temporal transport have changed. The
frozen caller's generic `osdi-0.5` tag is now rejected. The **study adapter only** translates that tag after the Python
harness verifies the original three artifact hashes. The current Descriptor layout is unchanged between these two BOSDI
revisions. Public BOSDI loaders retain exact-tag validation.

The original PR's residual unused-J-plane expectation and PSP103 auxiliary scalar-stamp discrepancy remain open; their
redacted logs are copied in [original-failures.json](original-failures.json). This investigation establishes scheduling
parity on the frozen cases, not independent general PSP correctness. No assertion or tolerance in those tests was
changed.

## What the checked evaluator can observe

The sequence is: validate binding/generation/handle revision and context; acquire an effective configuration;
initialize/reset participant flags; schedule logical ranges; for each lane restore model and instance snapshots, clear
requested output planes, map input/state scratch, invoke eval, extract requested residuals and derivatives, apply
equality rows and validate finite outputs; reduce errors by lowest failing lane; update the success-only legacy worker
query. The host retains responsibility for atomic physical publication and discarding failed outputs. No observer stage
changes this order.

Exact bridge work includes attempted/completed lanes and tasks, logical bytes restored, output f64 elements cleared and
actual eval/extraction invocations. Preparation provides nodes, slots, ABI states and raw derivative-entry capacities.
The receipt distinguishes the effective parallel policy, pool capacity and participating workers, including failed
calls. The complete contract, units, capability negotiation, partial/error receipts, saturation and invalidation are in
[evaluator-observability.md](../../evaluator-observability.md).

These are the three distinct structural signatures observed in full DC:

| Provider                       | Snapshot bytes / 128 lanes | Cleared f64 entries | Raw nodes / states | Resistive / reactive entries per lane |
| ------------------------------ | -------------------------: | ------------------: | -----------------: | ------------------------------------: |
| VA resistor                    |                     17,408 |               1,280 |              2 / 0 |                                 4 / 0 |
| VA capacitor                   |                     21,504 |               1,280 |              2 / 0 |                                 0 / 4 |
| Frozen PSP103, either polarity |                  1,693,696 |              14,592 |             13 / 0 |                               53 / 33 |

Every successful observed full-DC group invoked eval and each of the four extraction callbacks 128 times, even for
zero-width derivative axes. Thus callback counts alone did not discriminate these cheap and expensive groups. Byte and
entry sizes distinguish storage footprints; they do not measure callback arithmetic, internal writes, branching,
instruction counts or FLOPs. Parameter and bias holdouts retain these structural signatures while changing the numerical
work hidden inside the callbacks.

Chunk elapsed times include copies, clearing, provider callbacks, extraction, validation, TLS and descheduling.
Enclosing dispatch wall also includes queueing, reduction and synchronization; bridge wall additionally includes
validation, locks and preparation of dispatch. These clocks overlap. Across observed parallel calls, sum/dispatch ranged
from 0.011 to 3.458, with median 2.943. The tiny ratio outlier is retained. Neither subtracting max from dispatch nor
dividing sum by worker count isolates a serial counterfactual. Serial cache locality, cold scratch, allocation reuse,
contention and OS scheduling remain unidentifiable from this one parallel observation.

## Experiment and numerical equivalence

The [plan](../../../scripts/observability/plan.md) reserved fresh holdouts before measurement: RC changes R to 4700 ohms
and C to 1.5 microfarads; PSP changes low drive to 0.7 V, W by 1.17 and L by 0.93. Other solver, waveform and controller
settings remain frozen. No thresholds were fitted to holdouts.

There are 216 main processes: four cases, 1/4/12 workers, three rotated trials and six arms: unpatched baseline, patch
disabled, original chunk observer, counters only, counters+clocks and separate offline serial controls. Trial zero uses
a short complete trace; trials one and two use the original longer consumer. Another 24 processes exercise the original
real `auto_transfer` decisions with the new receipt. All 240 succeeded and had identical normalized work and retained
physical results within each case/consumer. All 80 short traces retain nonempty x/F/Q at every accepted state: five
states for RC and eleven for PSP. They are preserved under [traces/](traces/), not merely reduced to hashes. Longer
consumers clear saved physical vectors as in the original experiment; their digest equality does not certify every
intermediate physical state.

Observation consumed at most eight naturally required full DC calls per prepared group. RC supplied one, PSP supplied
eight observed calls. Prefixes 2/4/8 are therefore unavailable for RC, rather than filled by probes. Four 32-lane
parallel tasks remained four tasks with twelve workers; actual participation never exceeded four. No runtime
forced-serial sample, replay, extra eval, Newton iteration, continuation/gmin step or global worker change was
introduced. Independent process controls selected serial before solving. All builds finished before timed runs; 480
complete before/after process inventories passed the independent [inventory audit](inventory-audit.json).

Two initial tag-rejection smoke failures and an aborted campaign containing nine chunk-arm crashes are retained
separately with all 49 successful setup rows. The crashes came from sharing a Cargo target directory: the chunk library
was actually the baseline and lacked its diagnostic symbol. A separate target directory and adapter symbol checks fixed
the experimental setup. These rows are not numerical failures or timing observations of the corrected observer.
[setup-receipts.jsonl.gz](setup-receipts.jsonl.gz) preserves all 60 setup rows; [setup-failures/](setup-failures/)
preserves failed stderr. No completed outlier from the corrected campaign was removed or retried.

## Cost estimates and decisions

The original empirical intervals/gates are unchanged. Initialization admission uses
`max(2 us, 4 * measured required initial policy-setter duration)`. A separate candidate additionally requires a complete
exact receipt and uses dispatch wall instead of the larger enclosing bridge wall. Counters do not provide a justified
replacement serial-cost bound.

Each cell below covers 24 first-call group observations: 12 cheap RC groups and 12 PSP groups at 4/12 workers.
Abstention executes the fixed parallel policy. Wrong active choices are assessed against the same-prefix serial control
plus the indicated switch reserve; this is a noisy separate-process counterfactual, not simultaneous ground truth.

| Cohort / observation / rule                  | Serial | Parallel | Abstain | Wrong active choices | Worst control loss, including abstentions |
| -------------------------------------------- | -----: | -------: | ------: | -------------------: | ----------------------------------------: |
| Development, chunk observer, original        |      5 |       12 |       7 |                    0 |                                 11.405 us |
| Development, work receipt, original          |      3 |       12 |       9 |                    2 |                                 27.685 us |
| Development, work receipt, dispatch+counts   |      2 |       12 |      10 |                    2 |                                 27.685 us |
| Fresh holdout, chunk observer, original      |      6 |       12 |       6 |                    0 |                                 28.006 us |
| Fresh holdout, work receipt, original        |      2 |       12 |      10 |                    0 |                                 35.800 us |
| Fresh holdout, work receipt, dispatch+counts |      2 |       12 |      10 |                    0 |                                 35.800 us |

The two development wrong choices were PSP parallel recommendations whose cold bridge times were 228.185/235.259 us,
against serial controls 216.784/219.589 us. They do not overturn PSP's steady-state parallel benefit; they expose
uncertainty in cold-call admission. Worst held-out loss for the new observer was an abstention: 35.800 us, 165% above
the best cold control. Original chunk intervals missed two of 24 controls in each cohort. New-receipt intervals missed
one of 23 development controls and zero of 23 held-out controls, largely with reduced cheap coverage. The missing
intervals are explicit. See [cold-decisions.csv](cold-decisions.csv) and [prefixes.csv](prefixes.csv) for every
comparison, including unavailable prefixes and individual outliers.

An exploratory least-squares structural predictor was fitted **only** to the 24 development offline serial controls. Its
held-out mean absolute percentage error was 7.58%, versus 25.81% for a development-fitted chunk-sum scale. This is a
useful signal for reusing an artifact/host-specific prior. However, ten columns including intercept have rank three and
only three distinct signatures. Coefficients include large negative values, so they cannot be interpreted as measured
independent copy/callback/entry costs. Both PSP polarities share a signature, and no unseen model or host is held out.
No scheduling rule was tuned or admitted from this post-campaign diagnostic fit.
[heldout-predictions.csv](heldout-predictions.csv) retains every prediction and error.

## Required initialization and active switches

Timing the already-required per-handle initial policy setter requires no calibration call. Across the 48 active-run
groups it took 80–1342 ns, median 436 ns. The original policy made nine real serial switches, 24 parallel decisions and
15 fallbacks. Its nine switch durations were 190–520 ns, median 321 ns. All fit the initialization-derived reserve known
before the switch. Initialization did not change the first-call recommendations in this small sample.

This removes an avoidable *unknown* in first-switch admission, but 4x is an empirical reserve, not a future
lock-contention bound. Keep explicit failure, missing/zero timing and budget behavior, and charge possible restoration
as well as switching when comparing a complete DC-only episode. One cold DC call has no remaining DC evaluation to
accelerate. Its benefit would require separately qualified full-DC to transient transfer on the same prepared scope.

The 24 active processes establish real choices and physical equivalence, not a performance qualification. They ran as a
later block, outside the rotated main matrix. Their long-process median changes versus earlier disabled controls were
+6.1%/+33.2% for RC at 4/12 workers and +14.6%/+32.6% for PSP. These nonadjacent comparisons include block drift and
policy bookkeeping and cannot isolate a telemetry cost or establish a speedup. They are retained, not used to select a
favorable claim.

## Instrumentation overhead

Below are medians of four paired long-process percentage differences per cell (two development and two holdout trials).
Negative deltas are timing/code-layout variation; they do not establish negative instrumentation cost. Disabled compares
against the unpatched bridge. Enabled arms compare against the disabled patch. All execute identical numerical work.
Observation is limited to startup DC, so whole-solve deltas are much less sensitive than a per-call benchmark. These are
measured end-to-end effects, not confidence bounds on tiny observer costs.

| Case / workers | Disabled vs baseline | Chunk observer | Counters only | Counters+clocks |
| -------------- | -------------------: | -------------: | ------------: | --------------: |
| RC / 1         |               -2.28% |         -0.15% |        +1.36% |          +0.48% |
| RC / 4         |               -3.62% |         -1.27% |        -1.24% |          -3.71% |
| RC / 12        |               -3.15% |         +4.41% |        +3.67% |          +3.40% |
| PSP / 1        |               +1.78% |         -0.09% |        +2.13% |          -0.68% |
| PSP / 4        |               +4.25% |         -2.68% |        -3.30% |          +0.33% |
| PSP / 12       |               -2.10% |         -2.27% |        -0.11% |          +0.70% |

Cold call comparisons are also noisy but expose costs hidden by whole-solve amortization. New-receipt minus
original-chunk-observer C-call wall deltas had medians +3.527 us (RC/4), -0.641 us (RC/12), +46.898 us (PSP/4) and
-0.661 us (PSP/12), with twelve independently timed, matched first calls per cell. They range widely and include
scratch/cache/scheduling differences between processes; they are not isolated counter-update timings. Every delta is
retained in [cold-observer-cost.csv](cold-observer-cost.csv).

The study adapter's bounded receipt emission happens at teardown outside BOSDI; process times include that emission. It
stores at most eight DC receipts per binding in a fixed 64-row array and never logs during a timed task. The new
per-call clocks also perturb the already cheap tasks. No claim that observation or the disabled patch is free is
supported. Raw paired deltas, short runs and ranges are in [overhead.csv](overhead.csv) and
[evidence.json](evidence.json).

## Patch, validation and recommendation

The prototype adds one optional version query and one versioned checked-bound entry point, with a fixed 312-byte
caller-owned receipt. Existing entry points remain available, disabled by default, with compile-time clock/counter
removal and the original small error reduction. It preserves snapshot restoration, callback diagnostics, residual
Jacobian preservation, validation, error selection and publication semantics. Error receipts describe completed work
without publishing partial physical results. Preparation revision is separate from binding generation. Global pool
replacement still needs caller-owned invalidation; this receipt does not export a pool-creation epoch.

Seven Rust tests pass. Two standalone C-ABI tests pass against the rebuilt final cdylib, covering ordinary and
snapshot-mutating providers, 1/4/12 workers, full/residual requests, callback errors, lowest-lane errors,
incomplete/error receipts, stale binding, rebind versus parameter commit, invalid flags/sizes and clock-disabled
receipts. The original C test's nonfinite-sentinel expectation needed to account for the mutating fixture incrementing
its resistance before checking that sentinel; its initial failed log is preserved. Python lint passes.

Only formatting followed the timed BOSDI implementation in the historical measured build. That formatted rebuild's
`.text` is byte-identical to the timed bridge, SHA256
`115dea43f91b3f5f8a5324fa79a97cf80845924b101556f74e9b8bb692bd41e8`. The post-timing `objcopy` section extraction rewrote
the two generated observed ELF containers; their pre-extraction hashes and distinct derived-container hashes are
recorded explicitly in the evidence. No original PR artifact was modified. Generated binaries remain local under
`build/observability/`.

For PR integration, current main `387ed025f054a66ecef3a231eeb9a0e1fd5eb704` was merged after the experiment and the
merged source passed its Rust unit and standalone observation C-ABI checks. The solve and timing results above remain
pinned to the measured source at `cced7367a7a012d098e8904e244acf4e55c5b44c`; the merged source was not used to rerun or
retune the campaign.

For Downstream, optional receipts are reasonable for exact work verification and preparation-aware diagnostic studies.
Time the required initial policy setter before first-switch admission, retaining a conservative reserve and abstention.
Do not treat callback counts as costs or use structural size to override the cold-call uncertainty. A reusable prior
would need artifact/compiler, prepared scope, host and pool identity plus independent unseen-model/host validation.
Without such prior information or a serial counterfactual, one cold parallel DC observation still cannot identify serial
cache and execution cost. No caching, compiler optimization, affine/Schur solving or alternative numerical provider was
substituted for this investigation.

See [reproduction.md](reproduction.md), [receipts.jsonl.gz](receipts.jsonl.gz), [counts.csv](counts.csv) and the
[interface contract](../../evaluator-observability.md).
