# Preregistered evaluator observability investigation

Source: BOSDI cced736; original study/fixtures: Downstream PR447 5085084b. No original evidence is modified. Runtime
observations consume only naturally required full DC evaluations, budget eight per prepared handle. Separate processes
provide serial controls. No extra evaluations, changed solver work, runtime forced-serial windows or global worker
changes.

Development: original 128-lane matched VA RC and frozen PSP103 fixtures. Fresh holdout (reserved before measurement): RC
R=4700 ohm, C=1.5e-6 F; PSP low drive=0.7 V, W*1.17, L*0.93. Preserve all remaining waveforms and solver settings.
1/4/12 workers; min chunk=32, so four parallel tasks. Three rotated trials of disabled/original chunk/new
counts+clocks/offline serial; short complete accepted traces for each fixture/worker/arm once. Build all binaries before
timing; save pre/post process inventories, exclude build collisions from timing summaries but retain failures/outliers
with no retries.

Candidate information: exact callbacks/restored bytes/cleared entries/completed lanes, structural nodes/states/raw
derivatives, effective dispatch and actual workers, chunk sum/max and enclosing dispatch wall. No
callback/instruction/FLOP equivalence. Clock only per chunk and per dispatch. Counters-only option separates counting
cost from clock cost.

Evaluate original PR447 proposal at prefix one and available prefixes 2/4/8, preserving original thresholds. Test a
conservative candidate that removes incomplete receipts, uses dispatch span to distinguish enclosing overhead, and
increases switch reserve to max(2us,4\*required initial policy setter duration). No holdout threshold fitting. Quantify
abstentions and wrong-choice loss against separate serial control, clearly labelling counterfactual timing comparisons
as noisy controls. Fit exploratory nonnegative structural rate predictor on development only if the feature matrix
supports it; report rank/identifiability and heldout error. Do not select by model name or derivative flags. No general
admission from these fixtures.
