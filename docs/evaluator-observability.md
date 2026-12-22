# Checked evaluator work receipts (experimental)

BOSDI can expose exact bridge work and bounded elapsed clocks. These receipts do not identify the serial execution time
of an observed parallel call. The [investigation](evidence/evaluator-observability-20261222/report.md) records the
qualification and scheduling recommendation. This is a prototype C ABI; Python, XLA, unchecked, delay-output and
temporal-v2 entry points are not instrumented.

## Optional interface

Resolve `bosdi_observation_capabilities` and `bosdi_eval_bound_observed_v1` with optional symbol lookup. Query version
1: bit 2 means counters, bit 1 permits clocks. Unknown versions return zero. Callers without these symbols use
`bosdi_eval_bound_checked`. Older callers continue using their existing symbols. The runtime ABI version and existing
capability registry are unchanged; there is no new interpretation of their reserved bits. The C layouts are in
[`bosdi_runtime.h`](../include/bosdi_runtime.h).

Pass flags 0 for counters, 1 for counters and monotonic wall durations in integer nanoseconds. All other receipt fields
are unsigned 64-bit counts or identities, except `abstime_bits`, which is the IEEE754 encoding of context seconds.
`parallel`, `residual` and `check_finite` are booleans encoded as 0/1. Capability bits describe supported options; flags
choose clocks for this call. No global observation setting exists. The caller budgets calls; storage and collection per
call are constant, independent of lane count. Parallel reduction uses chunk-local counters, existing worker
participation flags and one reduction. No per-lane clock, telemetry lock, output log or persistent sample history is
introduced. The ordinary checked path selects a compile-time specialization with no clocks or larger Rayon reduction
element.

The caller provides aligned, writable, exclusively owned receipt storage, disjoint from buffers, context, error and
callback-owned storage for the whole call. Its byte size must equal `sizeof(BosdiObservationV1)`; the function suffix
selects the schema. Invalid pointer/size returns -2 without touching storage or executing work. With valid storage, the
receipt is reset before flag validation. Unknown flags return -2 with a zero receipt. Other argument/stale failures
return a versioned header, requested binding/generation and zero work. If the binding and revision checks pass,
handle/revision are available even if context validation subsequently fails. Descriptor/request fields are populated
only after validation. Missing/unaccepted request fields must never be treated as a measured zero-cost call.
`BosdiCallError` remains the authoritative status, not the receipt.

## Counts, proxies and durations

| Field                                              | Meaning                                                                                                                                                                                                                                              |
| -------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| requested_lanes/chunks                             | Validated lane count and scheduled logical tasks. Serial is one whole-range task; parallel uses `ceil(lanes/min_chunk)` tasks.                                                                                                                       |
| attempted_lanes/chunks                             | Entered lane bodies/tasks. No early cancellation occurs on a lane error.                                                                                                                                                                             |
| completed_lanes/chunks                             | Lanes whose scoped callback/output checks succeeded; tasks whose every lane succeeded. An errored task still attempts all its lanes.                                                                                                                 |
| eval_calls                                         | Actual provider eval invocations, including failing ones.                                                                                                                                                                                            |
| resist/react residual/jacobian calls               | Actual extraction invocations. Callback errors may skip extraction; absent callbacks and unrequested extraction contribute zero. A zero-width Jacobian callback can still be invoked.                                                                |
| restored_bytes                                     | Exact logical model+instance bytes copied from setup snapshots to scratch, once per attempted lane. Allocator bookkeeping, cache-line fills and hardware memory traffic are excluded.                                                                |
| cleared_entries                                    | Exact number of f64 elements cleared in the caller's F/Q/G/C arrays. Residual requests clear F/Q only and preserve both Jacobian arrays.                                                                                                             |
| nodes/slots/states/raw derivative entries per lane | Structural capacities, not callback-internal processing counts. Slots include the private ground sink. State scratch reserves/clears twice the state count.                                                                                          |
| pool_workers                                       | Configured pool capacity, not scheduled task count.                                                                                                                                                                                                  |
| participating_workers                              | Distinct workers entering a task, including partial/error calls. Serial reports one executing participant. This per-call receipt remains useful when the existing handle query is reset to zero on error.                                            |
| min_lanes/min_chunk/parallel                       | Effective policy snapshot for this call, including per-handle override.                                                                                                                                                                              |
| sum_ns/max_ns                                      | Sum/maximum elapsed task-body durations including worker marking, TLS/scratch, snapshot copies, model+extraction callbacks, clearing and finite validation. These are elapsed wall times, including descheduling, not CPU time. Serial has one task. |
| dispatch_ns                                        | Enclosing duration starting immediately before task dispatch through reduction and participant counting. Excludes binding/registry locking, argument validation, config acquisition and worker-vector resize/reset.                                  |

BOSDI can also enumerate node maps/equalities and derivative coordinates through existing metadata calls. Input voltage
mapping and state scratch capacity can be derived from descriptors; finite scanning short-circuits on failure. The
receipt does not count actual finite elements inspected or opaque provider reads/writes. Output clearing is counted even
when evaluation subsequently fails. Extraction counts mean calls, not successful physical publication. Callback
internals may perform arbitrary arithmetic, writes, loops, allocation or data-dependent branches; none of these counters
is an instruction count or FLOP count.

Sum and max overlap each other and the enclosing dispatch wall. Do not add them. `dispatch_ns - max_ns` includes
critical-path effects, queueing, scheduling, reduction and synchronization; it is not a measurement of dispatch alone.
The sum can exceed dispatch wall through overlap, but it can also include cache and scheduler effects absent in a serial
control. It cannot be substituted for serial execution time. Distinguishing provider arithmetic, snapshot-copy cost,
cache contention and OS descheduling requires additional interventions or much more invasive clocks. This interface
deliberately avoids such interventions.

## Identity, errors and publication

`binding/generation` identifies buffer validity; `handle/revision/model` identifies prepared numerical storage in this
loaded runtime. A successful preparation update or stage commit advances revision even when values happen to be equal.
Rebinding/relocation advances generation without advancing prepared revision. Topology changes requiring different
collapse/maps need a new handle; checked updates reject incompatible topology. These identities are process-local, not
persistent artifact hashes. Persistent estimates additionally need caller-owned artifact/compiler/host identity. The
caller must invalidate on pool replacement (including replacement with the same worker count); no pool-creation epoch is
exported. Compare context analysis/options/time, full/residual, validation mode, worker capacity and effective policy
before transferring an estimate. Changed input voltages can change opaque callback work despite unchanged preparation;
identity alone does not certify performance transfer.

Validation, callback invocation and scoped diagnostics, snapshots, finite checks, lowest-error-lane selection and
binding exclusivity use the same path as ordinary checked evaluation. A failed call's numerical outputs must still be
discarded. No partial physical result is published by this interface. The work receipt is valid diagnostic evidence of
attempted work even when status is nonzero. All lanes continue after lane errors as before; no task/lane is reordered to
observe it. Error/invalid receipts must consume a caller's finite observation budget.

Counter reductions saturate at UINT64_MAX and set `work.overflow=1`; any such receipt is unsuitable for estimation.
Per-lane counts fit descriptor/allocation bounds on supported 64-bit targets. Durations clamp to UINT64_MAX (about 584
years) and elapsed sums saturate with the overflow flag. No wrapping duration or count is a valid estimate. The ABI does
not recover from callback unwinding, invalid native pointers or trusted-library process crashes.
