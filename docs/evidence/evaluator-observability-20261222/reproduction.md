# Reproduction

Public copy: downstream project identifiers and private repository links have been redacted. Numerical measurements are
unchanged. Original records are retained privately; generic downstream paths and commands are illustrative, not directly
reproducible public dependencies.

Use a new isolated checkout of this patch. Preserve original PR447 artifacts and receipts. All generated files go under
`build/observability/`, which must not already exist when preparing. Commands below assume the repository's Pixi
environment is active; otherwise prefix commands with `pixi run` using the local manifest. No compiler/model
optimization or numerical solver change is required.

1. Obtain the trusted frozen PR447 study executable and resistor/capacitor/PSP103 artifacts. The helper validates their
   hashes against the original committed evidence. It does not build, benchmark or overwrite an existing output tree.

```sh
python scripts/observability/prepare.py \
  --downstream-evidence /absolute/pr447/specs/evidence/bosdi-auto-20261222.json \
  --executable /absolute/pr447/transient_benchmark \
  --resistor /absolute/resistor.osdi \
  --capacitor /absolute/capacitor.osdi \
  --psp103 /absolute/psp103.osdi
```

2. Build each library with its **own target directory**. Complete all builds before any timed process. In the recorded
   campaign the first shared-target build incorrectly reused the baseline library; the corrected chunk build used a
   separate directory. Do not copy a target artifact without checking symbols.

```sh
cargo rustc --locked --release --lib --crate-type cdylib
cp target/release/libbosdi.so build/observability/observed.so
cargo rustc --manifest-path build/observability/baseline/Cargo.toml \
  --target-dir build/observability/baseline-target \
  --locked --release --lib --crate-type cdylib
cp build/observability/baseline-target/release/libbosdi.so build/observability/baseline.so
cargo rustc --manifest-path build/observability/chunks/Cargo.toml \
  --target-dir build/observability/chunks-target \
  --locked --release --lib --crate-type cdylib
cp build/observability/chunks-target/release/libbosdi.so build/observability/chunks.so
python scripts/observability/build_adapter.py
cargo test --locked
BOSDI_TEST_LIBRARY="$PWD/build/observability/observed.so" \
  pytest --noconftest tests/test_observation.py -q
```

The adapter preserves the frozen caller's diagnostic ABI, forwards registry operations into the selected real bridge and
translates its historical generic current tag only in this trusted study. It verifies all required symbols before
evaluation. It uses no numerical fallback. It captures the duration of the already-required initial per-handle policy
setter. At teardown it emits bounded receipts outside the bridge, with a fixed maximum of eight calls per binding and 64
rows per process. The selected fixtures need at most sixteen rows.

3. Run only on an otherwise idle machine. All processes run serially; pre/post inventories are saved. A build/benchmark
   collision stops later rows. Preserve the completed row rather than retrying it. Trial zero retains complete short
   accepted-state traces; trials one and two use the frozen longer consumer.

```sh
python scripts/observability/campaign.py smoke
python scripts/observability/campaign.py
python - <<'PY'
import sys
sys.path.insert(0, 'scripts/observability')
import campaign
for case in ['rc-dev', 'psp-dev', 'rc-fresh', 'psp-fresh']:
    for workers in [4, 12]:
        for trial in range(3):
            campaign.run(case, workers, trial, 'auto', 'active')
PY
python scripts/observability/audit_inventories.py
```

4. Analyze offline. The original campaign preserved both the timed and formatted libraries, compared their text
   sections, and then recorded the analysis. For a fresh run, keep these original files unchanged and extract sections
   to separate output files; plain `objcopy` without an explicit output filename can rewrite its input ELF container
   even when dumping a section.

```sh
cp build/observability/observed.so build/observability/final.so
objcopy --dump-section .text=build/observability/observed.text \
  build/observability/observed.so /dev/null
objcopy --dump-section .text=build/observability/final.text \
  build/observability/final.so /dev/null
python scripts/observability/analyze.py
```

`analyze.py` writes summary JSON, complete compressed per-process receipts, count/ prefix/decision/overhead/prediction
tables and all short physical traces. For the recorded campaign, pre-extraction original bridge hashes are retained as
named historical fields; a fresh run should record its own measured artifacts before analysis. Compare normalized
physical results and work, not timing fields or worker-count diagnostics. `serial` is always a separate offline process;
neither observer nor actual AUTO adds runtime calibration calls.

The complete local run directory used in this investigation is
`/home/cdaunt/.codex/worktrees/evaluator-observability/bosdi/build/observability`. It retains raw compressed
inputs/results/stderr, inventories, setup failures, source controls, measured implementation sources, builds and logs.
Portable receipts and all complete short traces are included alongside this document.
