# Standalone native runtime distribution

BOSDI wheels include an independent Rust C ABI library alongside the Python/JAX extension. Native hosts can load this
library without initializing Python. The runtime ABI remains **1**; current OSDI admission and fixed-size real parameter
arrays require capability bits **128** and **256** respectively. Check required bits with
`(capabilities & required) == required`, allowing additional bits.

## Installed discovery

Install a built wheel and ask that installation for its absolute runtime path:

```bash
python -m pip install /path/to/bosdi.whl
python -I -m bosdi.runtime
```

Python callers may use `from bosdi.runtime import runtime_library_path`; it returns a `pathlib.Path`. Discovery uses
only the standard library and fails if the packaged library is missing. Native-only deployments can install the wheel
with `pip install --no-deps /path/to/bosdi.whl`; JAX and nanobind are unnecessary for discovery and native execution.
Python/JAX consumers require the normal package dependencies.

The library is `bosdi/libbosdi.so` on Linux, `bosdi/libbosdi.dylib` on macOS, or `bosdi/bosdi.dll` on Windows. The
discovery API is the supported locator; avoid searching extension suffixes or build directories. Resolve the path during
application configuration, then supply it to the native host. Keep the installation and any wheel-repair dependency
directories intact for its entire lifetime. No Python process is needed while the native host runs. On POSIX use
`dlopen(path, RTLD_NOW | RTLD_LOCAL)`; on Windows use the native DLL loader.

Use the matching source distribution's `include/bosdi_runtime.h` for C declarations. The current loader remains
`bosdi_load_osdi_current` with its exact ABI tag and explicit selection. The four array symbols are:

- `bosdi_model_parameter`
- `bosdi_setup_batch_parameters_checked`
- `bosdi_setup_batch_parameters_delays_checked`
- `bosdi_stage_lanes_parameters_checked`

The extension and independent library each own a separate runtime registry. Create, evaluate, stage, commit/discard and
free a model's handles through the same loaded library. Never exchange model IDs, handles, bindings, stage tokens or
temporal sessions between runtime copies. Retain all existing artifact hash, metadata, physical validation, ownership
and lifecycle admission checks in the host. See [the array contract](parameter-arrays.md) and
[the current OSDI contract](current-osdi.md).

## Build and installed-package gates

`pixi run build` builds both the static library used by the JAX extension and the independent `cdylib`. `pixi run wheel`
and source-distribution wheel builds package the latter as an explicit build output; no manually built bridge is needed.

```bash
pixi run dist
pixi run python scripts/smoke_wheel.py --install-from dist
# Also verify native-only installation, without dependency site-packages:
pixi run python scripts/smoke_wheel.py --install-from dist --native-only
```

These commands require a C compiler (`cc` on POSIX; `cl` in an MSVC developer environment on Windows). The gate creates
a fresh venv without shared site-packages, installs the wheel and resolves its runtime in an isolated interpreter. A
separate C executable loads that installed library, checks ABI 1, bits 128/256, the current loader and all four array
symbols. Missing prerequisites fail this gate. Normal mode also checks the installed Python extension, version, symbols
and imports; `--model path/to/resistor.osdi` adds legacy JAX numerical checks. Release archive validation rejects wheels
without the platform's native library or the discovery module. Release and pull-request workflows run the installed
wheel gate, including repaired Linux wheels in the release build.

Array semantics must also pass against the installed library:

```bash
# Run from the source checkout, with a freshly installed wheel's interpreter.
BOSDI_TEST_RUNTIME=$(build/qualification/venv/bin/python -I -m bosdi.runtime) \
  build/qualification/venv/bin/python -m pytest --noconftest \
  -o pythonpath=tests tests/test_parameter_arrays.py -ra
```

The real-array tests require their SHA-256-verified OpenVAF producer (currently the Linux compiler pinned in
`tests/test_parameter_arrays.py`). Record any prerequisite-dependent skips; a skipped real producer is not
qualification. This suite covers defaults, complete overrides, unequal lanes, mixed real scalar/array parameters,
nonlinear F/Q and both Jacobians, residual-only calls, delay preparation, staged commit/discard, failed-update atomicity
and restoring defaults. A standalone C numerical consumer links the selected installed library on Linux. Integer/string
overrides in array-containing models, general array-valued JSON, parameter differentiation and temporal ABI 2 are
outside this packaging change.

## Release decision

Source readiness, installed-package qualification and platform qualification are separate gates. The
[dated qualification record](evidence/native-runtime-20261219.md) contains exact revisions, hashes, commands and
results. Linux qualification does not establish macOS, Windows, other Python versions or manylinux portability.

Before release, after authorization:

1. Commit the reviewed source through the required separate commit agent; choose a new release version/tag rather than
   replacing published v0.1.10 assets.
1. Run source checks and build the sdist and every wheel in the existing release matrix. Rebuild a wheel from the sdist.
   Validate tag/filename/metadata versions with `scripts/release.py TAG --dist DIST`.
1. Run installed standalone and Python smoke checks on the final repaired wheels on each platform. Require the array
   producer and numerical qualification for every platform being promoted; record unsupported/prerequisite-dependent
   cases.
1. Against the final installed runtime, run Downstream's public Rust reference-array consumer, its capability/symbol
   rejection tests, and its freshly installed Python `tools/port_reference_arrays.py --bosdi-library LIBRARY` consumer.
   Inspect executed-analysis route provenance, retaining intentionally scalar history/HB routes and all existing
   admission gates.
1. Record final source, package and installed-library hashes, then publish only after release authorization. Downstream
   default pins require separate approval and fresh qualification against those published artifacts.
