# Fixed-size real OSDI parameter arrays

Public copy: downstream project identifiers and private repository links have been redacted. Numerical measurements are
unchanged. Original records are retained privately; generic downstream paths and commands are illustrative, not directly
reproducible public dependencies.

BOSDI can initialize one real OSDI descriptor containing a fixed-size array, including a GPDK `port_references`
parameter. Its elements remain contiguous provider storage; they are neither separate exposed parameters nor circuit
nodes. Ordinary setup, delay-aware setup, and staged lane replacement share the same length-aware setup implementation.
Evaluation continues through the generic compatible-instance batch interface for nonlinear F, Q, dF/dx and dQ/dx,
including residual-only evaluation.

## API and compatibility

Require runtime ABI 1, **both capability 256 (`BOSDI_CAP_REAL_PARAMETER_ARRAYS`) and the needed symbols**. The complete
current capability mask is 479; test bits rather than requiring exact mask equality. Existing runtime ABI 1 builds with
mask 223 lack this transport and must remain rejected for arrays. Current OSDI artifacts additionally require capability
128 and the explicit current loader with approved artifact/tag verification. The artifact ABI tag is unchanged:
`osdi-0.5`.

The authoritative declarations are in [`bosdi_runtime.h`](../include/bosdi_runtime.h). The public Rust module
[`parameter_runtime`](../src/parameter_runtime.rs) provides matching `#[repr(C)]` records, constants, typed extern entry
points, and the context/error/callback types. All four new functions are also in the Python extension's
`runtime_addresses()` table for platforms hiding dynamic symbols.

| Symbol                                        | Purpose                                                          |
| --------------------------------------------- | ---------------------------------------------------------------- |
| `bosdi_model_parameter`                       | Query one descriptor's producer flags and length                 |
| `bosdi_setup_batch_parameters_checked`        | Create an independent compatible-instance batch                  |
| `bosdi_setup_batch_parameters_delays_checked` | Create and prepare raw delay durations at supplied coordinates   |
| `bosdi_stage_lanes_parameters_checked`        | Prepare replacement lanes, then use existing commit/discard APIs |

`BosdiParameterMetadata.len=0` means scalar. A positive length denotes an array, even when it is one element long.
`flags & 3` supplies the OSDI type (real is 0); `flags & (3u<<30)` supplies model (0), instance (1\<<30), or opvar
(2\<<30) kind. IDs are OSDI descriptor indices, unchanged by element count.

A `BosdiParameterBatch` contains bounded assignment and double-value buffers. Each assignment is:

```c
BosdiParameterAssignment assignment = {
    .lane = 0, .parameter = port_references_id,
    .value_type = BOSDI_PARAMETER_REAL, .offset = 0, .len = 2
};
double values[] = {1.0, 4.0};
BosdiParameterBatch parameters = {&assignment, 1, values, 2};
uint64_t handle = 0;
BosdiCallError error;
int32_t status = bosdi_setup_batch_parameters_checked(
    model_id, 1, &parameters, &handle, &error, NULL, NULL);
```

Assignment lane is a row in this call. During staging, assignment row `k` targets accepted handle lane `lanes[k]`.
Offsets and lengths count double elements. Assignment order is arbitrary; duplicate `(row, descriptor)` assignments are
rejected, even when identical. Read-only value spans may overlap. All assigned values must be finite. Nonfinite errors
report the lowest failing accepted lane, including the staging row-to-lane mapping. IDs, types, ownership, complete
lengths, overflow, alignment, buffer bounds and duplicates are checked before provider setup. Each provider access
pointer is checked for alignment and containment in the appropriate model/instance allocation before copying. These
checks do not sandbox a native provider, which remains trusted executable code.

Elements are in **OSDI storage order**. Length does not identify source bounds or direction. For example, the probe's
`instance_weights[3:2]` consumes a two-element storage-order vector; its source indices are not exposed by this API.

Omit an assignment to retain compiler defaults. BOSDI does not call `access(SET)` or a given callback for omitted
parameters. Every override supplies the complete array exactly once: writing only one element could mark the whole array
given and suppress remaining compiler defaults. No partial overrides are implemented. Each lane receives its own model
and instance storage, including model parameters. Repeated setup creates independent handles. Staging rebuilds selected
lanes from defaults plus supplied overrides; omission does not retain a previous override.

Existing scalar-only callers retain dense descriptor-order APIs, NaN defaults and integer scalar conversion. Legacy
scalar setup/staging rejects any array model, including length-one arrays; legacy stateless evaluation returns before
touching buffers and sets the loader diagnostic. The new transport accepts real model/instance overrides and rejects
integer/string overrides and opvars. Integer/string descriptors can retain provider defaults. It does not add high-level
Python/JAX array parameter packing, array parameter differentiation, integer arrays, dynamic indexing or
multidimensional arrays. The separate temporal ABI 2 remains explicitly gated against parameter arrays.

Staging owns private candidate snapshots, plans and prepared durations. Validation/setup/evaluation failure leaves
accepted parameters, prepared data, bindings and existing valid tokens unchanged. Discard preserves the accepted handle.
Commit publishes the candidate, invalidates competing stage tokens and advances the accepted handle revision. Existing
bindings then report stale (`-1`) until `bosdi_rebind_buffers` refreshes their revision and generation. No caller-side
per-lane numerical evaluation loop is needed.

## Qualification and reproduction (2026-12-18)

The isolated branch `codex/real-parameter-arrays` starts at latest fetched `origin/main`,
`bcba381d702da1a7060372a7100efac1622d3e99`, including PR #49's current OSDI provider changes. Both `origin` and `bosdi`
remotes point to `git@github.com:gdsfactory/bosdi.git`. The original checkout was clean and is unchanged. The worktree
is `/home/cdaunt/.codex/worktrees/bosdi-real-parameter-arrays/bosdi`. All implementation changes remain uncommitted.

Verified producer:

- Executable: `/home/cdaunt/code/openvaf-r/OpenVAF-gdsf/target/release/openvaf-r`
- Source HEAD: `89462f3d2f0d4754606449f51669d782b6966770` (the supplied merge)
- SHA-256: `b8b9168c2baabcd2d0878c98b24a8fa8e24b5168d15148f68ae335dcc27438af`

Exact runtime binary, probe and source hashes are in
[`evidence/parameter-arrays-20261218.json`](evidence/parameter-arrays-20261218.json). They identify this local
candidate, not a released runtime. Fresh probe sources live in `tests/devices/arrays/`. The direct C inspector verifies
one real `len=2` descriptor, contiguous defaults and complete SET; the standalone C consumer links the public header and
static library and exercises setup, F/Q/Jacobians and staged commit. Focused C fixtures cover length-one arrays,
unsupported types, null/misaligned/out-of-storage access and failed-stage token preservation.

Run from the worktree:

```sh
sha256sum /home/cdaunt/code/openvaf-r/OpenVAF-gdsf/target/release/openvaf-r
# Verify the expected hash above before invoking it.
pixi run build
pixi run cargo test --locked --lib
pixi run ruff check tests/test_parameter_arrays.py
BOSDI_OPENVAF_CURRENT=/home/cdaunt/code/openvaf-r/OpenVAF-gdsf/target/release/openvaf-r \
  pixi run pytest --noconftest -q \
  tests/test_parameter_arrays.py tests/test_embedder_runtime.py \
  tests/test_current_abi.py tests/test_temporal_runtime.py \
  tests/test_staged_groups.py::test_stage_failure_and_legacy_nan_contract \
  tests/test_staged_groups.py::test_stage_while_eval_and_busy_retry \
  tests/test_staged_groups.py::test_registry_equals_documented_enabled_bits \
  tests/test_staged_groups.py::test_stage_does_not_reopen_library \
  tests/test_checked_groups.py::test_update_rollback_collapse_and_binding \
  tests/test_checked_groups.py::test_unsupported_delay_layout \
  tests/test_checked_groups.py::test_raw_nonfinite_td_and_setup_storage \
  tests/test_checked_groups.py::test_delay_collapse_rejected \
  tests/test_checked_groups.py::test_update_busy_and_lowest_lane \
  tests/test_checked_groups.py::test_mutable_provider_restores_both_snapshots
```

Results: **193 passed, 5 skipped**; **6 Rust unit tests passed**; build, Ruff and `git diff --check` passed. The five
embedder skips cover three zero-size fixtures without model parameters and two residual-only variants without resistive
extraction. Fresh array coverage includes defaults, model/instance and mixed scalar/array overrides, repeated setup,
unequal lanes, nonlinear batched F/Q/both Jacobians, residual sentinels,
malformed/partial/duplicate/type/ID/offset/buffer rejections, delay preparation, reordered staged lanes, discard/commit,
setup/evaluation failure rollback, accepted binding usability, and preserving a good stage across a failed update.

Use `--noconftest`: this repository's global hook otherwise compiles unrelated fixtures through a PATH-selected
compiler. An initial run reached that hook and was stopped; none of those outputs is used in this qualification. An
exploratory broad run also selected legacy-ABI compiled tests using the wrong baseline and was interrupted; those are
not counted as passes. The command above selects existing synthetic legacy scalar tests and freshly compiled current-ABI
regression tests explicitly. The full legacy compiler-dependent suite was not qualified here.

An independent simplify review identified two fixes, both applied and independently rechecked: reject array models in
legacy stateless full/residual calls before buffer access; report the lowest failing raw staged lane for unordered
nonfinite assignments. No remaining blocker was found in that focused review.

## Downstream consumer handoff

Read-only context was taken from branch `codex/osdi-port-reference-arrays` in
`/home/cdaunt/.codex/worktrees/osdi-port-reference-arrays/downstream`, including its evidence JSON, `osdi_bosdi.rs` and
`osdi_parameter_arrays.rs`. No files there were changed. Its installed-wheel scalar-native result (497 comparisons and
15 expected rejections) is context, not BOSDI qualification.

To remove its BOSDI array rejection:

1. Update the approved BOSDI source/runtime pin and build a bridge containing this candidate. Retain ABI 1, current
   artifact admission, capability 128, and all existing numerical/physical gates. Resolve bit 256 **and** the four new
   symbols. An old bridge without either must still reject arrays safely.
1. Add matching `#[repr(C)]` assignment/batch/metadata records and function-pointer types to `osdi_bosdi.rs`. Query
   descriptor flags/lengths and compare them with Downstream's native descriptor metadata. Keep descriptor count
   distinct from total element count; never pass `metadata.params` as a flattened array-element stride.
1. Replace array-rejecting admission and construction branches only when the new transport is available. Replace
   `pack_parameters` for this path: resolve existing scalar keys and element keys to descriptor ID/storage index,
   coalesce complete arrays, reject duplicate aliases or missing elements, and emit one assignment per descriptor per
   call row into a bounded value buffer. Omitted arrays emit no assignment. Keep Downstream's finite/positive optical
   reference validation and host-side storage-index semantics.
1. Use `bosdi_setup_batch_parameters_checked` for ordinary groups and `bosdi_setup_batch_parameters_delays_checked` for
   delay groups. Preserve coordinates, context options (including the existing delay-input-scope gate), callback and raw
   duration validation.
1. Use `bosdi_stage_lanes_parameters_checked` in the staged path, where assignment lane indexes the local row and
   `indices[row]` names the accepted lane. Retain staged duration comparison, commit/discard and buffer rebind logic. Do
   not route arrays back into the dense scalar stage API or add numerical per-lane caller loops.
1. Replace the unconditional rejection regression with old-runtime capability/symbol rejection plus admitted array
   setup/rebinding tests. Re-run the installed-wheel numerical/rejection qualification through BOSDI, including delay,
   nonlinear groups, F/Q/Jacobians and failed-update atomicity. This remains a consumer gate.

Remaining gates: Downstream changes and its BOSDI installed-wheel qualification; packaging/installed-wheel tests of this
BOSDI candidate; other hosts/platforms/browser execution; full legacy compiler-dependent suite; full GPDK catalog
numerical admission and any source/catalog migration. No commit, push, merge, issue comment, release or default
promotion has occurred or is authorized by this handoff.
