# Standalone native runtime qualification — 2026-12-19

Public copy: downstream project identifiers and private repository links have been redacted. Numerical measurements are
unchanged. Original records are retained privately; generic downstream paths and commands are illustrative, not directly
reproducible public dependencies.

## Source readiness

BOSDI base: `23c2c5562f9dc9b7f3da6b9bc513e4481d898f2e` (v0.1.10), plus the uncommitted packaging/test changes in this
worktree. The initial detached checkout was clean at `f679864`; it was advanced to the released source before
implementation. Existing packaging branches/worktrees, `setup.py`, wheel smoke and release validation were inspected. No
prior independent-library packaging or installed discovery implementation was found. Existing release/smoke mechanisms
were extended. Runtime Rust sources, C++ shim, public header and Cargo lockfile are unchanged from v0.1.10; only Cargo's
output types changed.

The supported path is the wheel's independent Rust library, located through `python -I -m bosdi.runtime` or
`runtime_library_path()`. The extension retains its own static Rust runtime. Registries must not be mixed. Source
readiness is **passed for this packaging scope**, with final platform/release checks below.

Independent simplify review ran in separate agent `/root/simplify`. It found a C bit-mask precedence error and missing
MSVC initialization in the Windows test workflow. Both were fixed and independently rechecked; final review reported no
blocking findings and no worthwhile further abstraction. Final changed-file pre-commit checks and `git diff --check`
pass. Nothing was staged or committed.

## Installed-package qualification

The final wheel was built from the newly generated sdist, then installed into a fresh CPython 3.13 venv without shared
site-packages. A second fresh venv installed only BOSDI with `--no-deps`. Both explicit environments and the smoke
script's own disposable fresh-environment modes passed. Native-only discovery imported none of JAX, NumPy, nanobind's
extension or Circulax.

| Artifact                                                              | SHA-256                                                            |
| --------------------------------------------------------------------- | ------------------------------------------------------------------ |
| `bosdi-0.1.11.dev0+g23c2c5562.d20261219-cp313-cp313-linux_x86_64.whl` | `cb29e1724af540c801c7997e4676ab16e775649e7d3798ac22a4ff1e61bcbfba` |
| Matching `.tar.gz` sdist                                              | `13ca02e86c980b2e3da0c24aea0b2b93270d5876b416357c6ec7b6da1bbc523d` |
| Installed `bosdi/libbosdi.so`                                         | `ab76f492aba2372bab0aa8064548551b214af108156b98f7b2c4d4594c8ddec8` |
| Installed `osdi_shim_nb`                                              | `465aee193ba1dd74e19ccb52e430d2dfd562949c2c864cb2161c72bbf5d702cf` |
| Downstream consumer wheel                                             | `db3e21c6fc6b5175cbe3d008163e80f8260ed877f761a990d5b60baeafbbb07e` |

This is a local development version derived by setuptools-scm, not a selected release version. Artifacts and full logs
remain in `build/native-qualification/`. The [machine-readable record](native-runtime-20261219.json) identifies source
inputs, local paths, command results, log/receipt hashes and platform limits.

The independent library loads in a separate C process with `dlopen(RTLD_NOW | RTLD_LOCAL)`, with no Python
initialization or Python linkage. `nm -D --undefined-only` shows no Python symbols; ELF dependencies are libgcc_s, libm,
libc and the dynamic loader. It reports runtime ABI **1**, observed capabilities **479**, and satisfies required bits
**128/256**. The explicit current loader and all four parameter symbols resolve. Loading the Python extension with the
same executable instead produces the expected `PyExc_ValueError` rejection. No libpython workaround is used.

Executed final checks:

- Installed independent-library array suite: **27 passed**, no skips. Defaults, complete overrides, nonlinear F/Q and
  both Jacobians, residual-only preservation, unequal lanes, mixed real scalar/array parameters, delay preparation,
  staged commit/discard, failed-update atomicity and restoring defaults all pass. Its standalone C numerical consumer
  links the installed library.
- Installed extension arrays/current ABI/release/checked groups/staged groups/ embedder suite: **216 passed, 5 expected
  fixture-shape skips** (three zero-size parameter cases and two resistive-extraction cases). The standalone static
  embedder prerequisite was built explicitly; there is no final missing-staticlib skip. Existing metadata, ownership,
  stale-binding and lifecycle checks remain.
- BOSDI Rust unit tests: **6 passed**. The changed ABI-1 capability assertion in the existing temporal test also passes
  in isolation; this is not new temporal ABI-2 qualification.
- Public Downstream Rust reference-array consumer: **1 passed**, explicitly selecting and SHA-256-pinning the installed
  independent library and fresh model manifest.
- Downstream engine `osdi_parameter_arrays`, `osdi_current_abi`, `osdi_bound_step`: **18 passed**, including the
  capability/every-symbol rejection gate and the freshly compiled nonlinear-array probe.
- Fresh installed Downstream Python wheel, running `tools/port_reference_arrays.py --bosdi-library <installed-library>`:
  **497 comparisons and 15 expected rejections passed**.
- Full-dependency wheel smoke, native-only wheel smoke, sdist-to-wheel build, distribution metadata/content validation,
  changed-file hooks and diff checks: **passed**.

Downstream source/tools/tests were exported unchanged from draft PR #429 revision
`0a031f538f29b6e92ba9f72855d86823b3000698`. Its protected wheel build supplied the fresh installed consumer; no
downstream checkout or default pin changed. GPDK sources were exported from `881073a4dff738e7f9142648ebba0e84c41ddb9b`,
without source migration. The verified real-array compiler is the existing binary documented at source revision
`89462f3d2f0d4754606449f51669d782b6966770`, SHA-256 `b8b9168c2baabcd2d0878c98b24a8fa8e24b5168d15148f68ae335dcc27438af`.
Its checkout has since advanced; the binary hash, not current checkout HEAD, was used for qualification.

Executed-analysis route provenance was inspected: 52 DC sweeps, 17 SP calls and 116 AC calls report BOSDI for every
selected group. Three DC sweep preparation reports are recorded separately and do not count as numerical execution. Two
transient calls report three BOSDI groups and one scalar delayed-waveguide group; that scalar route explicitly remains
required because accepted-history delay evaluation is unqualified through BOSDI. No HB execution was qualified. The
receipt retains all route reasons, artifact/manifest hashes and 15 rejection results; no admission/physical-validation
gate was weakened.

An initial exploratory broader run used the current 400-byte producer for the legacy 368-byte OSDI adapter and lacked
legacy compiled resistor/PSP fixtures: 23 failures and 18 setup errors. These were prerequisite mistakes, not waived
failures. Rerunning with the correct legacy producer and the separately hashed legacy fixtures passed 216/5 as above.
The initial extension-only array run's staticlib prerequisite skip was removed by selecting the packaged library for
that C numerical test. No unavailable array-producer skip occurred in final runs.

## Reproduction

Run in this BOSDI worktree. Use fresh output directories for new attempts; commands below show the actual qualification
layout. The build used the existing locked BOSDI Pixi environment; the Downstream build used its existing locked Pixi
environment. No dependency site-packages were shared into consumer venvs.

```bash
ROOT=$PWD
V=$ROOT/build/native-qualification
BP=/home/cdaunt/code/bosdi/pyproject.toml
CP=/home/cdaunt/.codex/worktrees/osdi-port-reference-arrays/downstream/pixi.toml
OV=/home/cdaunt/code/openvaf-r/OpenVAF-gdsf/target/release/openvaf-r
OLD_OV=/home/cdaunt/code/openvaf-r/OpenVAF/target/release/openvaf-r
pixi run --manifest-path "$BP" python -m build --no-isolation --sdist "$ROOT" \
  --outdir "$V/final-dist"
mkdir -p "$V/sdist-source"
tar -xzf "$V"/final-dist/*.tar.gz -C "$V/sdist-source"
SRC=$(find "$V/sdist-source" -mindepth 1 -maxdepth 1 -type d)
pixi run --manifest-path "$BP" python -m build --no-isolation --wheel "$SRC" \
  --outdir "$V/final-dist"
uv venv --python /home/cdaunt/code/bosdi/.pixi/envs/default/bin/python "$V/venv"
uv pip install --python "$V/venv/bin/python" "$V"/final-dist/*.whl pytest
P=$V/venv/bin/python
B=$($P -I -m bosdi.runtime)
pixi run --manifest-path "$BP" python scripts/smoke_wheel.py \
  --install-from "$V/final-dist" --model "$ROOT/tests/compiled_osdi/resistor_va.osdi"
pixi run --manifest-path "$BP" python scripts/smoke_wheel.py \
  --install-from "$V/final-dist" --native-only
BOSDI_TEST_RUNTIME=$B "$P" -m pytest --noconftest -o pythonpath=tests \
  tests/test_parameter_arrays.py -ra --basetemp="$V/final-array-temp"
cargo test --locked
cargo build --locked --release
BOSDI_OPENVAF_05=$OLD_OV BOSDI_OPENVAF_CURRENT=$OV "$P" -m pytest \
  --noconftest -o pythonpath=tests tests/test_parameter_arrays.py \
  tests/test_current_abi.py tests/test_release.py tests/test_checked_groups.py \
  tests/test_staged_groups.py tests/test_embedder_runtime.py -ra \
  --basetemp="$V/final-runtime-temp"
```

The broader regression suite additionally used `resistor_va.osdi`, `resistor.osdi` and `psp103v4_psp103.osdi` from
`/home/cdaunt/code/bosdi/tests/compiled_osdi/`, copied into this checkout's ignored fixture directory. Their exact
hashes are in the JSON record; these historical legacy fixtures do not replace fresh current array artifacts. Compile
equivalent fixtures with the matching legacy producer when replaying elsewhere. `--noconftest` avoids compiling the
unrelated full catalog with an incompatible producer. Tests-only `pythonpath` ensures BOSDI imports resolve from the
installed wheel.

```bash
mkdir -p "$V/downstream-source"
git -C /home/cdaunt/code/downstream archive \
  0a031f538f29b6e92ba9f72855d86823b3000698 | tar -x -C "$V/downstream-source"
git -C /home/cdaunt/code/gpdk archive \
  881073a4dff738e7f9142648ebba0e84c41ddb9b packages/gpdk-va-models | tar -x -C "$V"
pixi run --manifest-path "$CP" python "$V/downstream-source/tools/production.py" \
  build-wheel --out "$V/downstream-wheels"
uv pip install --python "$P" "$V"/downstream-wheels/*.whl
(cd "$V/downstream-source" && "$P" -m tools.port_reference_arrays \
  --openvaf "$OV" \
  --photonics "$V/packages/gpdk-va-models/src-python/gpdk_va_models/photonics" \
  --output "$V/final-array-routes" --bosdi-library "$B")
M=$V/final-array-routes/manifest.json
DOWNSTREAM_REFERENCE_ARRAY_MANIFEST=$M \
DOWNSTREAM_REFERENCE_ARRAY_SHA256=$(sha256sum "$M" | cut -d' ' -f1) \
DOWNSTREAM_REFERENCE_ARRAY_BOSDI_LIBRARY=$B \
DOWNSTREAM_REFERENCE_ARRAY_BOSDI_SHA256=$(sha256sum "$B" | cut -d' ' -f1) \
  cargo test --manifest-path "$V/downstream-source/Cargo.toml" --locked \
  -p downstream --no-default-features --features osdi,rslab \
  --test osdi_reference_arrays -- --include-ignored
DOWNSTREAM_BOSDI_LIBRARY=$B \
DOWNSTREAM_ARRAY_PROBE=$V/final-array-temp/real-parameter-arrays0/nonlinear.osdi \
  cargo test --manifest-path "$V/downstream-source/Cargo.toml" --locked \
  -p downstream-engine --features osdi --test osdi_parameter_arrays \
  --test osdi_current_abi --test osdi_bound_step -- --include-ignored
"$P" -c 'from scripts.release import validate_dist; from pathlib import Path; from packaging.version import Version; from importlib.metadata import version; validate_dist(Path("build/native-qualification/final-dist"),Version(version("bosdi")))'
```

The local version includes a Git suffix, so archive validation called `validate_dist` with that exact version. Release
tag syntax/normalization is covered by unit tests. A real release must use a new authorized canonical tag and rerun the
CLI tag/metadata gate on its newly built artifacts. Build paths and archive timestamps can affect hashes; newly
reproduced artifacts need their own recorded digests.

## Remaining platform gates

Qualified: Linux x86_64, CPython 3.13.12, glibc 2.39 on this host, GCC 13.3 and Rust 1.94.0, using the local
`linux_x86_64` wheel. This is not a manylinux baseline qualification. CPython 3.12, repaired manylinux wheels, macOS
ARM64 and Windows AMD64 still require final installed standalone and Python/numerical checks on the actual platforms.
Full legacy model-catalog/integration suites were not run. Browser execution, general catalog qualification, HB,
integer/string overrides in array-containing models, arbitrary array JSON, parameter AD and temporal ABI 2 remain
outside this qualification.

## Concrete release steps

No commit, push, tag, publication or downstream default change is authorized or performed. After approval: delegate the
commit workflow, select a new version, run the existing release matrix plus the installed-array/Downstream gates on the
final artifacts, record their source/package/library hashes, then authorize publication. Any later Downstream
default-pin promotion is a separate decision and qualification. See the
[maintained release checklist](../native-runtime.md#release-decision).
