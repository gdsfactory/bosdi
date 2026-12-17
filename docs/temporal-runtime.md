# Current OSDI temporal provider transport

This is the native provider continuation of [PR #2](https://github.com/doplaydo/bosdi/pull/2), based on
`0aa199e4db4fc6a6bac4d87fde7345b5c0d5bebb`. It implements the provider operations discussed on
[CircuitSim #417](https://github.com/doplaydo/gdsf-circuitsim/issues/417),
[#418](https://github.com/doplaydo/gdsf-circuitsim/issues/418) and
[#419](https://github.com/doplaydo/gdsf-circuitsim/issues/419).

BOSDI transports compiled model state, events and requests. CircuitSim owns numerical integration, timestep selection,
acceptance, rollback, event localization/scheduling, waveform queues, storage continuity and integration-history
restart. This change does not modify CircuitSim, enable its BOSDI admission, or qualify browser execution.

## Negotiation and admission

The existing runtime ABI query remains **1**, its capability mask remains **223**, bit **32** remains reserved, and
`BosdiEvalContext` is unchanged. Existing static registrations and calls retain their behavior. They continue rejecting
hidden state, events, model step requests, transitions and discontinuities.

The independent `bosdi_temporal_abi_version()` returns **2**. The separately named `bosdi_temporal_capabilities_v2()`
reports independent feature bits; these do not appear in the ABI-1 query:

| Bit   | Required provider operation               | Qualification                                                                                                                                                      |
| ----- | ----------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 256   | Evaluated/accepted next-interval requests | Per-lane capture, invalid/absent/representability checks, rejection, private stages and accepted ownership                                                         |
| 512   | Explicit producer interval                | Exact caller `dt` through eval and matching accept; zero initialization, repeated Newton/line-search, virtual and estimator samples                                |
| 1024  | Accepted hidden lifecycle                 | Isolated evaluated tokens, all-lane accept/validation and atomic multi-session publication; cancellation and whole-segment rollback                                |
| 2048  | Deterministic entity seeds                | Fresh deliberate initialization, stable run/entity mixing, producer site policy, replay across worker counts/orderings and restarted sessions                      |
| 4096  | Initial/final events                      | Transient initial and final calls, filtered forms, compact versus full retained semantics, cancellation/retry                                                      |
| 8192  | Seven-slot transition transport           | Validated offsets (including zero), explicit host output drives, pending/accepted inputs and producer timing; producer acceptance at zero interval/unchanged input |
| 16384 | Discontinuity transport                   | Per-evaluation order with -1 absent; private candidate/accepted ownership and rejection/cancellation isolation                                                     |

Require the bit **and** corresponding `v2` symbols from [the public C header](../include/bosdi_runtime.h). The temporal
mask is **32512**. These bits certify the bounded provider operations, not a host scheduler, ramp algorithm or numerical
analysis implementation. Transition queue/corner/save adjacency and discontinuity/storage-history integration remain
CircuitSim acceptance cases. Merely providing the output slot does not implement a transition waveform.

Use `bosdi_load_osdi_temporal_v2` with the same exact current artifact tag and host manifest/hash checks described in
[current-osdi.md](current-osdi.md). The reference remains OpenVAF `c8f7a30143e8ac28cc68819879ba1f8b2f12e535`, header
SHA-256 `f6347b5636f048c988e6f0e44fb526b06a24672abacd51cd3441152177c69e6f`. The local producer is the clean
osdi05-release build `969c052a93be06c0b9a20e96a21ed3544a37cb19` with the identical header. No producer/reference
simulator implementation was copied into BOSDI.

Only **native transient** registration/evaluation (`analysis=2`) is admitted. Legacy ABI history/limiter slots
(`num_states != 0`), combined temporal/fixed-delay history, unknown module flags, invalid offsets and missing required
accept callbacks are rejected before setup. DC/AC/SP/HB/noise and browser temporal execution are not qualified. The
static ABI remains available for its existing analyses. A temporal registration cannot be evaluated or set up through
ABI-1 paths.

`BosdiTemporalContextV2` starts with two `uint32_t` fields: version and exact structure size. Only this header is read
until both match. New fields are never appended to ABI-1 allocations. Invalid versions/sizes return -10. Remaining
fields are analysis, options (existing 0..3), time, actual producer `dt`, event flags and sample role. Invalid/unknown
values fail before callbacks. The host supplies `dt`; BOSDI never calculates it by subtracting published times.

## Ownership and the host transaction

1. `bosdi_temporal_create_v2` performs deliberate seeded setup and creates one session containing all compatible lanes.
   Setup-model and setup-instance receive separate fresh initialization results. `INIT_HIDDEN_STATE` is set on the
   latter after setup-model has cleared its own flags. Immutable prepared bytes and exclusive accepted bytes are
   distinct.
1. `bosdi_temporal_eval_v2(session, parent=0, ...)` copies accepted state into a new owned candidate and evaluates every
   lane. The returned token names that exact evaluation, including model bytes, instance bytes, voltages, requests and
   context. Repeated Newton/line-search evaluations are independent siblings. Any failed lane invalidates all physical
   outputs and returns no token; accepted state is unchanged.
1. `bosdi_temporal_validate_v2(token, ...)` invokes accept with that candidate's exact interval, event flags, voltages
   and evaluation flags. It uses another isolated copy. Every lane must pass diagnostics, topology and exposed-slot
   checks before the sealed validated candidate replaces the evaluated token. Failure leaves accepted state unchanged
   and the original evaluated token available for discard. No arbitrary opaque bytes are guessed to be floating-point
   state.
1. A validated token may be supplied as `parent` for another evaluation in the same session/revision. Thus a virtual
   midpoint can feed a later endpoint without publishing either. If a later stage fails LTE/Newton, discard the
   segment's tokens; retry starts from accepted state. Parent discard does not invalidate already copied child bytes.
1. The host validates every candidate/group, then checks cancellation. `bosdi_temporal_publish_v2(tokens, count)`
   preflights the entire list, rejecting duplicates, unknown, unvalidated, stale and estimator tokens before changing
   anything. The final publication moves existing snapshots: no allocation, provider callback or fallible validation
   occurs between the first and last session swap. A busy result (-8) is retryable. Host publication decisions must be
   serialized. Every published session advances revision and releases all old sibling/ancestor tokens.
1. `bosdi_temporal_discard_v2` is idempotent and only releases a candidate. Session free releases all its tokens and
   preparation/accepted storage. The registration cannot unload while a session exists. After free, consumed/stale
   tokens cannot publish. The host keeps integration history and chooses when its accepted segment becomes irrevocable.

Estimator samples use role 1: they can be evaluated/observed/discarded but cannot validate, parent another sample or
publish. An estimator cannot replace a chosen Newton candidate or accepted request. Cancellation can be honored after
evaluation or validation by discarding tokens; BOSDI does not inspect a live cross-thread cancellation flag.

The first sample of every session must have INITIAL, time=0 and dt=0. Following samples cannot repeat INITIAL. FINAL is
a separate dt=0 evaluation at the last accepted/private endpoint; after publication the session is finished. A cancelled
final candidate can be discarded/retried. Filtered event bodies receive ANALYSIS_TRAN with the appropriate event bit.
Compact producers may execute event bodies every evaluation; full producers retain only explicitly accepted values.
Setup-time analog initial remains the producer's setup operation, distinct from initial-step analysis events.

A new session is the explicit run/restart/reset boundary. Parameter replacement requires a new session; active parameter
refresh is rejected by API separation rather than accidentally resetting a trajectory. Buffer addresses may change every
call: arrays are borrowed synchronously, copied where needed, and no binding pointers survive. This provides buffer
rebind without resetting accepted state. F/Q and requested JF/JQ remain distinct axes. Residual-only calls neither read
nor write derivative arrays, even when they contain NaNs.

## Requests, seeds and transition slots

`bosdi_temporal_observe_v2(session, token, ...)` copies lane requests and seven transition values into caller-owned
arrays. Token zero observes accepted state. Nonzero observes a specific evaluated/validated candidate. There is no
implicit "last evaluated" state.

A bound is +infinity for absent, otherwise finite positive. Zero, negative, NaN, -infinity and bounds that cannot
advance the evaluation time to a finite greater value are errors. The accepted candidate's evaluated request constrains
the **following interval**. Rejected/estimator requests do not become accepted limits. CircuitSim combines limits across
lanes/providers and user/delay/source/save/event controls and checks the final interval's representability.

The discontinuity order is -1 absent or a nonnegative producer order. Each evaluation captures its own request; no
previous accepted request leaks into an evaluation with no request. Acceptance publishes only the chosen request.
Scheduling/localization, sided evaluation, physical Q/flux continuity and integration restart remain host operations.

All seven transition offsets are validated for range/alignment and overlap with other temporal slots and node-map or
collapse storage. Offset zero is valid; absent descriptor fields use UINT32_MAX. Slot order is tbegin, tr, tf, time_tol,
pending input, accepted input, output. Time/ramp/tolerance values are finite and nonnegative; tbegin=-1 means no posted
transition. Every transition-bearing evaluation requires a finite host-scheduled output drive for each lane/site.
Evaluation reads those drives through the producer; acceptance owns copying pending input and clearing tbegin at dt=0 or
unchanged input. Observe evaluated tokens before validation to capture posted slots that accept may clear. Transport
tests exercise delayed/zero-time, rising/falling, changed/unchanged, interrupted and queued input sequences with
prescribed host drives; they do not qualify CircuitSim's eventual waveform scheduling algorithm.

Entity IDs are unique stable caller-supplied u64 values, not lane numbers or addresses. Seed derivation is published in
the C header and exposed through `bosdi_temporal_entity_seed_v2`: xor the run seed with entity plus the SplitMix64
golden ratio constant, apply the SplitMix64 finalizer, take low 32 bits. Arithmetic wraps modulo 2^64. The producer owns
site seeding. The 32-bit result can collide and is not a uniqueness promise. Reordering equivalent entities or changing
worker counts preserves each entity's trajectory; a new session with the same parameters/seeds replays it. This is
RNG-state transport, not a noise or Monte Carlo analysis API.

## Reproduction and limits

Use Pixi and the producer paths from [current-osdi.md](current-osdi.md). In addition to its commands:

```bash
BOSDI_OPENVAF_CURRENT=/home/cdaunt/code/openvaf-r/OpenVAF-osdi05-release/target/release/openvaf-r \
BOSDI_REFERENCE_HEADER=/home/cdaunt/code/openvaf-r/OpenVAF-osdi05-release/openvaf/osdi/header/osdi_0_5.h \
pixi run pytest tests/test_temporal_runtime.py -q
```

Tests run the actual rebuilt extension through its public C function address table. Fresh compiled full/compact event,
slew, transition/discontinuity and random models supplement the controllable failure provider. Forced trial rejection,
whole-segment rollback, cancelled final events, invalid/no-progress requests, late accept failures, multi-session
publication and observed worker execution exercise ownership separately from physical model expectations. Existing
static F/Q/JF/JQ, residual-only, fixed-delay, setup/rebind and concurrent-worker tests must also pass.

Libraries remain trusted native executable code. This byte-snapshot transport qualifies the pinned producer's inline
state; it does not support arbitrary provider-owned heap resources/pointers. No SIMD, opaque parameter AD, general
Verilog-AMS, browser admission or CircuitSim solver integration is implied. Other architectures need independent layout
and producer qualification.

## Verification and separate simplify review

Initial verification passed 632 Python tests (35 skipped) and 6 Rust tests. The subsequent separate simplify pass
removed an unnecessary synthetic ABI-1 handle from temporal preparation, reused buffer validation by lane count,
replaced the per-lane worker-observer lock with per-worker flags, named metadata bits and simplified request
diagnostics. It also closed drive/output aliasing and explicitly rejected combined temporal/delay history until that
combination is qualified. The existing ABI-1 capability-registry test remains unchanged; temporal constants have their
own namespace.

The original source branch passed 636 Python tests (35 skipped), including 38 temporal tests, and 6 Rust tests. After
integration onto gdsfactory base commit `d81e5beaa504f4ffd064ddfe64b7166a9ad29618`, the rebuilt implementation passed
**637 Python tests** (35 skipped) and **6 Rust tests**. The full suite includes the base branch's hidden-symbol
Jacobian-pair regression. The extended layout check compares all seven upstream transition offsets plus the new BOSDI
context/request layouts against independently compiled C declarations, using the exact pinned upstream header.

The integrated wheel built successfully and passed isolated installed-wheel smoke. Installed-extension checks exercised
current scalar/batch F/Q/JF/JQ, metadata, setup/rebind, fatal errors and concurrent workers, plus temporal rejection,
cancellation, private virtual stages, atomic multi-session publication, seed replay/order/worker independence, actual
dt, full/compact filtered events and transition/discontinuity transport. The extension path was verified to be inside
the isolated environment, not the source checkout. Only x86-64 Linux was executed.

The source changes came from commits `0aa199e4db4fc6a6bac4d87fde7345b5c0d5bebb` (current ABI),
`ec284681c3a8fc21c1a3ec9b8d451803f9d396a6` (temporal provider) and `32568047c70bdd95638f8dc6141fb3741def2d6d` (CI worker
and lookup fixes). They were integrated on top of the gdsfactory checked-delay-groups base above. Reproduction output is
retained in `build/gdsfactory-provider-{build,rust,pytest,wheel,wheel-smoke,installed}.log`.
