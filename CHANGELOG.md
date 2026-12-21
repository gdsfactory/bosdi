# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- **Breaking:** `osdi-0.5` and version-only 0.5 loading now select the current layout, including Python/Circulax.
  Historical 0.5 layouts and the former source-suffixed tag reject. Version 0.4 remains supported. Python supports
  scalar parameters; arrays still require the checked native parameter API.

## [0.1.11] - 2026-12-19

### Fixed

- Wheels now include an independent Rust shared library for native hosts. Discover its installed path with
  `python -I -m bosdi.runtime`, without importing JAX or initializing Python in the native process. Runtime ABI 1,
  capability bits 128/256 and the explicit current loader and parameter-array symbols are retained.
- Installed-wheel gates now verify standalone native loading, required capability bits and symbols in fresh
  environments. Release validation rejects wheels missing the native runtime or discovery module.

## [0.1.10] - 2026-12-19

### Added

- Static OSDI 0.5 provider loading and separate temporal ABI v2 entry points, with descriptor admission, raw hidden-node
  preservation and capability-gated runtime metadata.

- Checked fixed-size real OSDI parameter arrays, including complete per-lane setup, compiler defaults, delay preparation
  and transactional staged rebinding.

- Explicit checked runtime context options, advertised by capability bit 64, with a current capability mask of 95.
  Legacy context behavior is preserved; callers opt into AC-without-STATIC and delay-input-scope evaluation.

- Owned checked lane-stage tokens with prepared-duration queries, atomic commit, idempotent discard, revision-based
  staleness, immediate payload release after invalidation, and staging concurrent with accepted evaluation.

- NaN provider defaults in staged setup and the new `bosdi_update_lanes_defaults_checked`; the original immediate update
  keeps its finite-only contract. Added capability bits 8 and 16; ABI remains 1.

- An explicit capability registry with bit/symbol gating. An early local prototype used bit 1 for the unregistered
  `BOSDI_CHECKED_BOUND_RETAINED` contract, colliding with this branch's delay-observation bit. The old retained name is
  retired; any future retained-storage feature is permanently reassigned reserved bit 32 with new symbols. Bit 32 is not
  advertised, and all checked calls continue to restore snapshots. Hosts must audit old literal-bit checks.

- Additive checked runtime capabilities (initial mask 7, now extended to 95; ABI v1 retained): OSDI 0.5 raw delay-node
  metadata, literal prepared durations, optional evaluated per-lane durations, and explicit checked preparation for
  compilers which initialize duration slots only during eval. Full/residual DC/AC/transient calls preserve raw hidden
  nodes and leave delay acceptance, history and condensation to the host.

- Actual worker participation for checked calls, allocation-free warmed serial evaluation, and a default parallel
  dispatch threshold of 128 lanes with chunks of 32 lanes; per-handle overrides remain available.

- Atomic checked changed-lane setup with fresh storage, full numerical validation, topology rejection, duration refresh,
  rollback on failure, and binding-generation invalidation until rebind. No library reload or publication during eval.

- Experimental OSDI 0.5 ABI support via `version="0.5"` in `load_osdi_model` and `osdi_component`, preserving the
  selected ABI across analysis and simulator-setting variants. Binary ABI exports are checked before descriptor access.

- Native Kelvin temperature and case-sensitive numeric `$simparam` settings at setup and evaluation, with immutable DC,
  AC and transient analysis modes.

- A process-local registration LRU keyed by binary identity, ABI and simulation settings. Native IDs remain registered
  for the process lifetime after cache eviction.

- Explicit `limiting_only` policy for audited models using state slots solely for `$limit`; native evaluation disables
  limiting. General hidden-state history and native harmonic balance remain unsupported.

- A separate Circulax integration environment and IHP device comparisons.

- Git-derived release versions, artifact version validation and support for updating an existing GitHub release.

- Installed-wheel smoke checks and Linux/Windows integration gates before publishing release artifacts.

### Removed

- `bosdi/va/binding.py` and the optional `openvaf_py` PyO3 dependency. `bosdi.va.compile_va` now resolves to
  `ir_client.compile_va` (`openvaf-r --dump-json`), which was already written as a signature-identical drop-in; every
  other `compile_va_*` entry point already used `ir_client`. The `python -m bosdi.va` CLI default moves with it.
  Consumers that installed `openvaf-py` solely to call `compile_va` no longer need it.

### Fixed

- Select node collapses during per-instance setup instead of applying all descriptor candidates, preserving active
  resistance networks, ground sentinel handling and raw node layouts.

- Apply eager and traced native parameter updates consistently.

- Keep native imports independent of Circulax and lazily import VA adapter exports; use public Circulax Signals/States.

- Correct backend and state-policy documentation, and exclude generated compiler files from source archives.

- Four test files (`test_collapse_allowlist`, `test_branch_state_names`, `test_safe_divide_mode`,
  `test_emitter_keyword_params`) were gated behind `pytest.importorskip("openvaf_py")` and so never ran in CI — which
  meant the v0.1.6 Verilog-A fixes shipped without executing coverage. They now run: 163 passed (was 149).

## [0.1.6] - 2026-09-27

Consolidates the Verilog-A lowering fixes that downstream consumers (notably
[photonflux](https://github.com/alexsludds/photonflux)) have been carrying as local workarounds against 0.1.5.

### Added

- `lower(collapse_nodes=...)` now accepts a `Collection[tuple[str, str]]` allow-list, not just `bool`. OpenVAF emits a
  `CollapseHint` for every conditional `V(a,b) <+ 0`, but whether a hint fires depends on parameters resolved at setup
  (BSIM4's `rdsmod`/`rgatemod`/`rbodymod`, the diode's `Rs`). Applying every hint unconditionally silently shorted live
  resistance networks in exactly the models collapse is recommended for.
- `lower(safe_divide_mode="mask")` — opt-in mode giving dead branches finite values instead of letting inf/NaN leak into
  the Jacobian. Default stays `"overflow"`.
- Windows platform support re-enabled, with OSDI tests in CI.
- Error propagation through the FFI layers.

### Fixed

- Consistent state names for implicit branch-current unknowns. Emitted Python referenced states that did not exist
  (BSIM4 with `rbodymod=1` read `s.i_sbulk`/`s.i_b`/`s.i_bi` while the states tuple declared `i_br18..i_br22`).
- Keyword-safe aliases for VA parameters named after Python keywords — BSIM4 declares `parameter real as` and
  `parameter real lambda`, both of which previously emitted invalid Python.
- `osdi_component` fills unspecified parameters with NaN rather than `0.0`.
- OSDI function pointers are read from the descriptor first, with a fallback.

### Upgrading from 0.1.5

If you post-process bosdi's emitted source to repair any of the above, **remove those repairs in the same bump** — the
defects they targeted are gone, and the repairs would otherwise be applied to already-correct output.

## [0.2.0] - 2025-06-11

### Added

- Verilog-A to JAX lowering compiler (`bosdi.va`) — **alpha**
- Circulax integration subpackage (`bosdi.circulax`) with `@va_component` and `@osdi_component` decorators
- Multi-platform build support (macOS, Windows, Linux)
- Python 3.11–3.14 support
- SCCP optimization pass for constant folding in lowered VA models
- PHI node batching and dominator-based diamond detection

## [0.1.0] - 2025-04-08

### Added

- OSDI 0.4 device model loading via Rust `libloading` with descriptor caching
- Batched parallel evaluation of N device instances via Rayon
- JAX custom call bridge via XLA FFI + nanobind C++ shim
- `@custom_jvp` support using analytical Jacobians (conductances dI/dV, capacitances dQ/dV)
- `osdi_eval()` Python API returning currents, conductances, charges, capacitances, and updated state
- `load_osdi_model()` loader returning `OsdiModel` dataclass with metadata and buffer helpers
- Resistor and capacitor OSDI binaries included for testing
- Full `jax.grad()` / `jax.jit()` composition support through OSDI models

[0.1.0]: https://github.com/gdsfactory/bosdi/releases/tag/v0.1.0
[0.1.10]: https://github.com/gdsfactory/bosdi/releases/tag/v0.1.10
[0.1.6]: https://github.com/gdsfactory/bosdi/releases/tag/v0.1.6
[0.2.0]: https://github.com/gdsfactory/bosdi/releases/tag/v0.2.0
