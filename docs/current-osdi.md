# Current experimental OSDI 0.5 checked adapter

Tracks [BOSDI #1](https://github.com/doplaydo/bosdi/issues/1) and
[CircuitSim #416](https://github.com/doplaydo/gdsf-circuitsim/issues/416).

## Admission and integration pin

The additive checked runtime remains **ABI 1**. Require both `BOSDI_CAP_CURRENT_OSDI_STATIC = 128` and the
`bosdi_load_osdi_current` symbol. The complete advertised mask is **223** (1|2|4|8|16|64|128); bit 32 remains reserved.
Existing `BosdiEvalContext`, bindings, handles, delay observation and transactional parameter-setup APIs retain their
ABI and ownership contracts. Incompatible artifact tags, exported OSDI versions, descriptor strides and descriptor
indices are rejected before descriptor access/setup. Runtime ABI 1 consumers must reject an incompatible runtime version
before calling its functions.

CircuitSim should use this call after its own approved manifest **and artifact hash** checks, preserving its scalar
metadata qualification and analysis gates:

```c
BosdiModelMetadata m = bosdi_load_osdi_current(
    artifact_path,
    "osdi-0.5-c8f7a30143e8ac28cc68819879ba1f8b2f12e535",
    descriptor_index, temperature, analysis, names, values, count);
```

The tag is an explicit caller assertion of the checked pack contract, not an untrusted string read from the binary.
BOSDI does not implement CircuitSim's manifest allowlist or hash verification. Compiler/header provenance strings are
informational here. Size is necessary but never a future revision detector. Native model libraries remain trusted
executable code.

The interface reference is OpenVAF `c8f7a30143e8ac28cc68819879ba1f8b2f12e535`, header SHA-256
`f6347b5636f048c988e6f0e44fb526b06a24672abacd51cd3441152177c69e6f`. The local compiler used for qualification is the
clean osdi05-release build at `969c052a93be06c0b9a20e96a21ed3544a37cb19` (`OpenVAF-Reloaded 20260616-146-g969c052a`),
executable SHA-256 `8c2576d326fec9c5262f867010185040d7ce8ccfee9d1f365d11693bc875eef7`. Its header has exactly the
reference digest. This does not assert that every other compiler source file is at the reference commit. See
`include/OSDI-NOTICE` for the permissive compatibility-declaration boundary. No compiler/reference solver runtime
implementation was copied.

The read-only simulator integration references are #421 at `b9124c30794424c6001034a54d9fa59f74e86bab` and #422 at
`1bcdfcbff0b0beca3072441d7c69378e9f41ad9c`, under their maintained `gdsf-circuitsim/` source directories. Those drafts
are not evidence of merged support. CircuitSim's disabled BOSDI admission must be updated separately to use this loader
and pin the reviewed BOSDI commit containing this change.

## Selected legacy adapters

Existing load functions deliberately select the historical 0.4 or 0.5 adapter and descriptor zero. They reject
current-layout artifacts. All adapters now require `OSDI_DESCRIPTOR_SIZE` and `OSDI_NUM_DESCRIPTORS` before reading
records. Missing stride exports are rejected; there is no heuristic probing fallback.

The legacy adapter accepts the common historical prefix ending before `module_flags` for 0.4 and before
`jacobian_values` for 0.5, plus their tested optional appended packed-value pointer variants. These are explicit
supported legacy shapes, not a range of accepted sizes. On this x86-64 Linux host they are 344/352 bytes for 0.4 and
360/368 for 0.5; current is 400. Each is computed from `repr(C)` target layout rather than these measurements. Legacy
runtime calls consume the unchanged prefix of the extended SimInfo/InitInfo allocations. Legacy nature metadata is not
reinterpreted as current metadata: coordinate queries return unsupported for legacy registrations.

Some shipped legacy artifacts count writer slots without matching structural flags. The historical projection of their
raw Jacobian arrays is preserved; this update adds no new correctness certificate for those artifacts. Exact count
agreement is mandatory for the current adapter. Existing legacy tests and fresh legacy producers qualify that
compatibility path separately.

## Implemented and gated operations

| Operation                                                                   | Current checked provider                                                                                                   |
| --------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| Prepared compatible-instance batches                                        | Supported; separate instance and derivative axes                                                                           |
| F/Q and F/Q/JF/JQ, scalar versus batch                                      | Supported; provider derivative writers run afresh                                                                          |
| Residual-only                                                               | Supported; unused G/C are neither read nor changed                                                                         |
| COMPACT and ABSTIME metadata                                                | Recognized; neither is an affinity/purity certificate                                                                      |
| Both WEAK_CONST bits                                                        | Recognized; conservatively recomputed across contexts/setup                                                                |
| Strict CONST                                                                | Preserved in producer metadata; no new global-affine inference                                                             |
| Resolved nature indices/inheritance                                         | Supported, including sentinels, parents after children and hidden discipline natures                                       |
| Optical/electrical coordinates                                              | Unknown and residual nature identities stay distinct; root/leaf names, domain and inherited attribute overrides are copied |
| Nature validation                                                           | All declared references, attribute types/ranges/overlap and inheritance cycles checked; no old extra-attribute clipping    |
| Analysis/simulator parameters                                               | Per-call analysis, immutable copied simulator parameters per registration                                                  |
| Setup refresh/rebind                                                        | Existing staged/transactional setup and binding generation rules                                                           |
| Fixed independent delay observation                                         | Existing checked duration observation; host owns history and qualification                                                 |
| Fatal/nonfinite failure                                                     | Whole call invalid; all outputs must be discarded; no accepted state publication                                           |
| Stateless generated no-op accept                                            | Allowed; callback presence alone does not disqualify                                                                       |
| ABI history slots/current hidden state                                      | Rejected by the current adapter                                                                                            |
| Initial/final events                                                        | Rejected, including flags on compact models                                                                                |
| Model step requests, transition/discontinuity slots                         | Rejected before setup/evaluation                                                                                           |
| Temporal dt, entity seed lifecycle                                          | Fields represented; no advertised temporal/seed operation                                                                  |
| SIMD, opaque parameter AD, general noise/Monte Carlo, arbitrary Verilog-AMS | Not introduced                                                                                                             |

Coordinate queries copy owned data through `bosdi_model_coordinate`, `bosdi_model_coordinate_text` and
`bosdi_model_coordinate_attribute`. Resolved nature IDs are producer table indices, never old tagged references.
Inheritance uses graph validation independent of table ordering. Hidden discipline nature attributes are already
producer-resolved and are not appended twice. Numeric attribute values and physical identity are not normalized by unit
strings. `bosdi_model_jacobian_flags` copies exact raw producer flags, retaining strict CONST independently of either
WEAK_CONST bit. This runtime recomputes derivatives; any external affinity proof remains the caller's responsibility.

## Temporal provider continuation (separate ABI 2)

The native temporal continuation uses separate ABI-2 negotiation, context, symbols and capability registry; see
[temporal-runtime.md](temporal-runtime.md) for its provider operations, qualification and host ownership contract. ABI-1
remains static, with the same version, mask 223 and unchanged context layout. It does not advertise any temporal
operation. Bit 32 remains reserved.

Coordination is recorded on [#417](https://github.com/doplaydo/gdsf-circuitsim/issues/417),
[#418](https://github.com/doplaydo/gdsf-circuitsim/issues/418) and
[#419](https://github.com/doplaydo/gdsf-circuitsim/issues/419). The separate temporal registry assigns independent bits
256..16384 after native provider tests; require both each bit and its versioned symbols. Those guarantees cover the
bounded transport, not CircuitSim or browser admission. CircuitSim retains integration, acceptance, rollback and event
scheduling. Its referenced drafts are still independent integration work.

## Reproduction

All commands run in `/home/cdaunt/code/bosdi`, inside Pixi. Set producer paths for your machine; the paths below
document the actual local run. A default `openvaf-r` on this machine emits 0.5 and cannot run tests that explicitly
request 0.4. Use a scoped PATH for the legacy suite; do not alter the user's installation.

```bash
pixi run build
export BOSDI_OPENVAF_CURRENT=/home/cdaunt/code/openvaf-r/OpenVAF-osdi05-release/target/release/openvaf-r
export BOSDI_REFERENCE_HEADER=/home/cdaunt/code/openvaf-r/OpenVAF-osdi05-release/openvaf/osdi/header/osdi_0_5.h
sha256sum "$BOSDI_REFERENCE_HEADER"
pixi run cargo test
pixi run pytest tests/test_current_abi.py -q

mkdir -p build/legacy04-bin
ln -sf /home/cdaunt/code/bosdi/.pixi/envs/integration/lib/python3.13/site-packages/vacask_bin/data/bin/openvaf-r build/legacy04-bin/openvaf-r
PATH="$PWD/build/legacy04-bin:$PATH" \
BOSDI_OPENVAF_05=/home/cdaunt/code/openvaf-r/OpenVAF-mb-experimental/target/release/openvaf-r \
pixi run pytest -q
```

The C/Rust layout test measures every descriptor field plus SimInfo, InitInfo, parameter, nature, discipline and
attribute layouts. With `BOSDI_REFERENCE_HEADER` set it compiles against the independently pinned upstream header
without vendoring that header. Only this host has been executed locally; other targets must run their own
layout/producer checks before admission.

## Verification and separate simplify review

Initial verification passed the fresh current cohort and then the full suite with explicitly selected legacy/current
producers (596 passed, 35 skipped). A separate simplify review replaced boolean adapter selection with a named enum,
centralized recognized metadata bits, removed stale host-offset documentation, and closed the current-descriptor
callback fallback to `_0` symbols. Missing current callbacks now fail rather than accidentally selecting descriptor
zero's function. It also checked raw collapse references and retained exact producer Jacobian flags through a
caller-owned query, so strict CONST remains distinguishable from weak-only constness. The review confirmed that
residual-only checked calls already create empty derivative slices, so no additional derivative scanning path was added.

The first hook bootstrap failed certificate validation. Retrying with the machine's system trust store
(`SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt`) succeeded without disabling verification or skipping hooks. Final
verification passed **598 Python tests** (35 skipped) and **6 Rust tests**, including the exact-header C/Rust layout
comparison. Wheel build, isolated installed-wheel smoke, and installed current-ABI scalar/batch, metadata, setup/rebind,
fatal and concurrent worker checks also passed. All repository hooks and `git diff --check` passed. Only x86-64 Linux
was executed; other targets and the unchanged CircuitSim drafts require their own qualification. The candidate file
hashes and exact command outputs are recorded in the local build logs/manifest and tracker.

The wheel check uses an isolated environment and the freshly built wheel:

```bash
pixi run python -m build --no-isolation --wheel --outdir build/current-wheel
TMPDIR="$PWD/build" pixi run python scripts/smoke_wheel.py \
  --install-from build/current-wheel --model tests/compiled_osdi/resistor_va.osdi
```

The current adapter originated on source base `f679864c29555ec98cb02c9b086baa943f1b5a41` and was integrated with the
temporal provider and CI fixes onto gdsfactory checked-delay-groups base `d81e5beaa504f4ffd064ddfe64b7166a9ad29618`. The
combined implementation passed 637 Python tests (35 skipped), 6 Rust tests, an isolated wheel build/smoke, and installed
current/temporal extension checks on x86-64 Linux. Detailed local output is retained in
`build/gdsfactory-provider-{build,rust,pytest,wheel,wheel-smoke,installed}.log`.
