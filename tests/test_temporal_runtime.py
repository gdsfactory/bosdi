"""Native provider transport: explicit intervals and private accepted segments."""

import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import pytest

from _native_runtime import Metadata, Native, PTR, SIZE, U64
from osdi_runtime import _Buffers
from test_current_abi import TAG
from test_embedder_runtime import Error

ROOT = Path(__file__).parent


class Context(ct.Structure):
    _fields_ = [
        ("version", ct.c_uint32),
        ("size", ct.c_uint32),
        ("analysis", ct.c_uint32),
        ("options", ct.c_uint32),
        ("time", ct.c_double),
        ("dt", ct.c_double),
        ("events", ct.c_uint32),
        ("role", ct.c_uint32),
    ]

    def __init__(self, time=0, dt=0, events=0, role=0):
        super().__init__(2, ct.sizeof(Context), 2, 3, time, dt, events, role)


class Request(ct.Structure):
    _fields_ = [
        ("bound", ct.c_double),
        ("discontinuity", ct.c_int32),
        ("reserved", ct.c_uint32),
    ]


class Temporal:
    def __init__(self, artifact, index=0, native=None):
        self.n = native or Native()
        fn = self.n.function
        self.load = fn(
            "bosdi_load_osdi_temporal_v2",
            Metadata,
            ct.c_char_p,
            ct.c_char_p,
            SIZE,
            ct.c_double,
            ct.c_uint32,
            PTR,
            PTR,
            SIZE,
        )
        self.m = self.load(str(artifact).encode(), TAG, index, 300, 2, None, None, 0)
        assert self.m.success
        self.info = fn(
            "bosdi_temporal_model_info_v2", ct.c_int, ct.c_uint32, PTR, PTR, PTR
        )
        tr, g, c = SIZE(), SIZE(), SIZE()
        assert self.info(self.m.id, ct.byref(tr), ct.byref(g), ct.byref(c)) == 0
        self.tr, self.g, self.c = tr.value, g.value, c.value
        self.create_fn = fn(
            "bosdi_temporal_create_v2",
            ct.c_int,
            ct.c_uint32,
            SIZE,
            SIZE,
            PTR,
            U64,
            PTR,
            PTR,
            PTR,
            PTR,
            PTR,
        )
        self.eval_fn = fn(
            "bosdi_temporal_eval_v2",
            ct.c_int,
            U64,
            U64,
            PTR,
            PTR,
            ct.c_bool,
            PTR,
            SIZE,
            PTR,
            PTR,
            PTR,
            PTR,
        )
        self.validate_fn = fn(
            "bosdi_temporal_validate_v2", ct.c_int, U64, PTR, PTR, PTR
        )
        self.publish_fn = fn("bosdi_temporal_publish_v2", ct.c_int, PTR, SIZE)
        self.observe_fn = fn(
            "bosdi_temporal_observe_v2", ct.c_int, U64, U64, PTR, SIZE, PTR, SIZE
        )
        self.discard = fn("bosdi_temporal_discard_v2", None, U64)
        self.free = fn("bosdi_temporal_free_v2", None, U64)
        self.workers = fn("bosdi_temporal_observed_workers_v2", SIZE, U64)
        self.unload = fn("bosdi_free_model", ct.c_bool, ct.c_uint32)
        self.sessions = {}

    def create(self, entities=(10, 20), seed=42, params=None):
        entities = np.ascontiguousarray(entities, np.uint64)
        params = (
            np.full((len(entities), self.m.params), np.nan)
            if params is None
            else np.asarray(params, np.float64)
        )
        session, e = U64(), Error()
        assert (
            self.create_fn(
                self.m.id,
                len(entities),
                self.m.params,
                params.ctypes.data,
                seed,
                entities.ctypes.data,
                ct.byref(session),
                ct.byref(e),
                None,
                None,
            )
            == 0
        ), e.message
        self.sessions[session.value] = len(entities)
        return session.value

    def evaluate(
        self,
        session,
        x,
        time=0,
        dt=0,
        events=0,
        role=0,
        parent=0,
        residual=False,
        drives=None,
        context=None,
    ):
        x = np.broadcast_to(
            np.asarray(x, np.float64), (self.sessions[session], self.m.nodes)
        ).copy()
        count = len(x)
        arrays = [
            x,
            np.zeros((count, self.m.nodes + 1)),
            np.full((count, self.g), np.nan),
            np.zeros((count, self.m.nodes + 1)),
            np.full((count, self.c), np.nan),
        ]
        buf = _Buffers(*(v for a in arrays for v in (a.ctypes.data, a.size)))
        context = context or Context(time, dt, events, role)
        drives = (
            np.zeros((count, self.tr))
            if drives is None
            else np.broadcast_to(
                np.asarray(drives, np.float64), (count, self.tr)
            ).copy()
        )
        token, e = U64(), Error()
        status = self.eval_fn(
            session,
            parent,
            ct.byref(buf),
            ct.byref(context),
            residual,
            drives.ctypes.data,
            drives.size,
            ct.byref(token),
            ct.byref(e),
            None,
            None,
        )
        assert status == e.status
        if status != 0:
            assert token.value == 0
        return status, token.value, arrays, e

    def trial(self, *args, **kwargs):
        status, token, arrays, error = self.evaluate(*args, **kwargs)
        assert status == 0, (status, error.lane, error.message)
        return token, arrays

    def validate(self, token):
        e = Error()
        status = self.validate_fn(token, ct.byref(e), None, None)
        assert status == e.status
        return status, e

    def stage(self, token):
        status, e = self.validate(token)
        assert status == 0, (status, e.lane, e.message)
        return token

    def publish(self, *tokens):
        return self.publish_fn((U64 * len(tokens))(*tokens), len(tokens))

    def publish_ready(self, *tokens):
        for _ in range(1000):
            status = self.publish(*tokens)
            if status != -8:
                assert status == 0
                return
            time.sleep(0.001)
        pytest.fail("publication remained busy")

    def observe(self, session, token=0):
        count = self.sessions[session]
        req = (Request * count)()
        slots = np.empty((count, self.tr, 7))
        assert (
            self.observe_fn(session, token, req, count, slots.ctypes.data, slots.size)
            == 0
        )
        return np.array([[r.bound, r.discontinuity, r.reserved] for r in req]), slots

    def initial(self, session, x, **kwargs):
        token, arrays = self.trial(session, x, events=1, **kwargs)
        self.stage(token)
        self.publish_ready(token)
        return arrays

    def close(self):
        for s in self.sessions:
            self.free(s)
        assert self.unload(self.m.id)


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    dest = tmp_path_factory.mktemp("temporal-c")

    def compile(flags=()):
        artifact = dest / ("provider" + "_".join(flags).replace("=", "-") + ".osdi")
        subprocess.run(
            [
                "cc",
                "-shared",
                "-fPIC",
                *flags,
                str(ROOT / "fixtures/temporal.c"),
                "-o",
                str(artifact),
            ],
            check=True,
            capture_output=True,
        )
        return artifact

    return compile


@pytest.fixture
def bridge(synthetic):
    b = Temporal(synthetic())
    yield b
    b.close()


def test_versions_and_abi1_isolation(bridge):
    b = bridge
    assert b.n.function("bosdi_runtime_abi_version", ct.c_uint32)() == 1
    assert b.n.function("bosdi_runtime_capabilities", U64)() & 479 == 479
    assert b.n.function("bosdi_temporal_abi_version", ct.c_uint32)() == 2
    s = b.create()
    assert not b.unload(b.m.id)
    out, e = U64(99), Error()
    fn = b.n.function(
        "bosdi_setup_batch_checked",
        ct.c_int,
        ct.c_uint32,
        SIZE,
        SIZE,
        PTR,
        PTR,
        PTR,
        PTR,
        PTR,
    )
    params = np.full((2, b.m.params), np.nan)
    assert (
        fn(
            b.m.id,
            2,
            b.m.params,
            params.ctypes.data,
            ct.byref(out),
            ct.byref(e),
            None,
            None,
        )
        == -7
    )
    assert out.value == 0
    assert b.n.setup(b.m.id, 2, b.m.params, params.ctypes.data) == 0
    # The runtime may only read this 8-byte header on version/size mismatch.
    for header in [(1, ct.sizeof(Context)), (2, 8), (2, ct.sizeof(Context) + 8)]:
        raw = (ct.c_uint32 * 2)(*header)
        token = U64(99)
        assert (
            b.eval_fn(
                s,
                0,
                None,
                ct.byref(raw),
                False,
                None,
                0,
                ct.byref(token),
                ct.byref(e),
                None,
                None,
            )
            == -10
        )
        assert token.value == 0
    c = Context(events=1)
    c.analysis = 1
    assert b.evaluate(s, [1, -1], context=c)[0] == -2


@pytest.mark.parametrize(
    "flags",
    [[f"-DBAD_SLOT={k}"] for k in range(1, 8)]
    + [["-DBAD_OVERLAP"], ["-DBAD_ABI_STATE"]],
)
def test_reject_invalid_metadata_before_setup(synthetic, flags):
    n = Native()
    load = n.function(
        "bosdi_load_osdi_temporal_v2",
        Metadata,
        ct.c_char_p,
        ct.c_char_p,
        SIZE,
        ct.c_double,
        ct.c_uint32,
        PTR,
        PTR,
        SIZE,
    )
    assert not load(
        str(synthetic(flags)).encode(), TAG, 0, 300, 2, None, None, 0
    ).success


def test_matching_candidate_rejection_estimator_and_cancellation(bridge):
    b = bridge
    s = b.create()
    b.initial(s, [1, -1])
    np.testing.assert_array_equal(b.observe(s)[0][:, 0], [1, 1])
    rejected, _ = b.trial(s, [3, -1], time=1, dt=0.1)
    b.stage(rejected)
    b.discard(rejected)  # Forced Newton rejection/cancellation before publication.
    chosen, a = b.trial(s, [2, -1], time=1, dt=0.05)
    np.testing.assert_allclose(a[1][:, 0], 100.1)
    latest, _ = b.trial(s, [9, -1], time=1, dt=0.8)
    estimator, _ = b.trial(s, [5, -1], time=1, dt=0.7, role=1)
    assert b.validate(estimator)[0] == -9
    assert b.publish(estimator) == -9
    b.stage(chosen)  # Must accept the earlier matching bytes/context.
    assert b.publish(chosen) == 0
    np.testing.assert_array_equal(b.observe(s)[0][:, 0], [2, 2])
    assert b.validate(latest)[0] == -1
    assert b.validate(estimator)[0] == -1
    next_token, a = b.trial(s, [1, -1], time=2, dt=0.01)
    np.testing.assert_allclose(a[1][:, 0], 100.11)
    b.stage(next_token)
    b.discard(next_token)  # Cancel after all fallible accept operations.
    _, again = b.trial(s, [1, -1], time=2, dt=0.01)
    np.testing.assert_array_equal(again[1], a[1])


def test_virtual_stages_whole_segment_rollback_and_retry(bridge):
    b = bridge
    s = b.create()
    b.initial(s, [1, -1])
    midpoint, _ = b.trial(s, [2, -1], time=5, dt=0.2)
    b.stage(midpoint)
    endpoint, a = b.trial(s, [4, -1], time=10, dt=0.3, parent=midpoint)
    np.testing.assert_allclose(a[1][:, 0], 101.6)
    b.stage(endpoint)
    # LTE failure: the private midpoint and endpoint never entered accepted state.
    b.discard(endpoint)
    b.discard(midpoint)
    np.testing.assert_array_equal(b.observe(s)[0][:, 0], 1)
    mid2, _ = b.trial(s, [2, -1], time=5, dt=0.2)
    b.stage(mid2)
    end2, again = b.trial(s, [4, -1], time=10, dt=0.3, parent=mid2)
    np.testing.assert_array_equal(again[1], a[1])
    b.stage(end2)
    assert b.publish(end2) == 0
    _, a = b.trial(s, [1, -1], time=11, dt=0.1)
    np.testing.assert_allclose(a[1][:, 0], 101.7)


@pytest.mark.parametrize("mode", [10, 11, 12, 13, 14, 15, 17, 18, 19])
def test_late_lane_failure_is_atomic(bridge, mode):
    b = bridge
    s = b.create()
    b.initial(s, [1, -1])
    x = [[2, -1], [2, mode]]
    status, token, _, e = b.evaluate(s, x, time=1, dt=0.1)
    if mode in [11, 12, 13]:
        assert status == 0
        status, e = b.validate(token)
        assert status == -6
    else:
        assert status == (-6 if mode == 10 else -4)
    assert e.lane == 1
    np.testing.assert_array_equal(b.observe(s)[0][:, 0], 1)
    _, a = b.trial(s, [1, -1], time=2, dt=0.1)
    np.testing.assert_allclose(a[1][:, 0], 100.1)


@pytest.mark.parametrize("bound", [0, -1])
def test_invalid_step_values(bridge, bound):
    s = bridge.create()
    assert bridge.evaluate(s, [bound, -1], events=1)[0] == -4


def test_absent_and_multilane_bounds_residual_and_cross_session_atomicity(bridge):
    b = bridge
    s, other = b.create(), b.create((30, 40))
    b.initial(s, [[2, -1], [0.5, -1]])
    b.initial(other, [1, -1])
    np.testing.assert_array_equal(b.observe(s)[0][:, 0], [2, 0.5])
    token, arrays = b.trial(s, [[3, -1], [4, 16]], time=1, dt=0.1, residual=True)
    assert np.isnan(arrays[2]).all() and np.isnan(arrays[4]).all()
    b.stage(token)
    unready, _ = b.trial(other, [5, -1], time=1, dt=0.1)
    assert b.publish(token, unready) == -9
    np.testing.assert_array_equal(b.observe(s)[0][:, 0], [2, 0.5])
    b.stage(unready)
    assert b.publish(token, token) == -2
    assert b.publish(token, unready) == 0
    assert b.observe(s)[0][0, 0] == 3 and np.isposinf(b.observe(s)[0][1, 0])
    np.testing.assert_array_equal(b.observe(other)[0][:, 0], 5)


def test_restart_parameter_reset_buffer_rebind_and_events(bridge):
    b = bridge
    for _ in range(2):
        s = b.create(params=[[1, 3], [2, 4]])
        initial = b.initial(s, [2, -1])
        np.testing.assert_array_equal(initial[1][:, 0], 100)
        # New output allocations on each call are a safe buffer rebind.
        t, a = b.trial(s, [2, -1], time=1, dt=0.5)
        np.testing.assert_array_equal(a[1][:, 0], 101)
        b.stage(t)
        assert b.publish(t) == 0
        final, a = b.trial(s, [2, -1], time=1, dt=0, events=2)
        np.testing.assert_array_equal(a[1][:, 0], 1101)
        b.stage(final)
        b.discard(final)  # Cancel final callback and retry.
        final, a = b.trial(s, [2, -1], time=1, dt=0, events=2)
        np.testing.assert_array_equal(a[1][:, 0], 1101)
        b.stage(final)
        assert b.publish(final) == 0
        assert b.evaluate(s, [2, -1], time=1)[0] == -2


@pytest.fixture(scope="module")
def producer(tmp_path_factory):
    compiler = os.environ.get("BOSDI_OPENVAF_CURRENT")
    if not compiler:
        pytest.skip("Set BOSDI_OPENVAF_CURRENT to the pinned producer")
    header = os.environ.get("BOSDI_REFERENCE_HEADER")
    if header:
        assert (
            hashlib.sha256(Path(header).read_bytes()).hexdigest()
            == "f6347b5636f048c988e6f0e44fb526b06a24672abacd51cd3441152177c69e6f"
        )
    dest = tmp_path_factory.mktemp("temporal-producer")
    paths = {}
    for source, full, key in [
        ("provider", True, "full"),
        ("provider", False, "compact"),
        ("random", True, "random"),
    ]:
        path = dest / (key + ".osdi")
        subprocess.run(
            [
                compiler,
                *(["-s"] if full else []),
                str(ROOT / f"devices/temporal/{source}.va"),
                "-o",
                str(path),
            ],
            check=True,
            capture_output=True,
        )
        paths[key] = path
    return paths


def test_fresh_slew_actual_dt_and_rejected_virtual_segment(producer):
    b = Temporal(producer["full"], 0)
    try:
        s = b.create()
        b.initial(s, [1, 1])
        t, a = b.trial(s, [2, 2], time=0.01, dt=1e-4)
        np.testing.assert_allclose(a[1][:, :2], 1.1)
        np.testing.assert_allclose(a[2], 0)
        b.stage(t)
        end, a = b.trial(s, [2, 2], time=0.02, dt=1e-4, parent=t)
        np.testing.assert_allclose(a[1][:, :2], 1.2)
        b.stage(end)
        b.discard(end)  # Failed LTE segment including private first sample.
        b.discard(t)
        t, a = b.trial(s, [2, 2], time=0.03, dt=1e-4)
        np.testing.assert_allclose(a[1][:, :2], 1.1)
        b.stage(t)
        assert b.publish(t) == 0
        t, a = b.trial(s, [0, 0], time=0.04, dt=1e-4)
        np.testing.assert_allclose(a[1][:, :2], [[1, 0.9], [1, 0.9]])
        np.testing.assert_allclose(b.observe(s)[0][:, 0], 1.02e-4)
        b.stage(t)
        assert b.publish(t) == 0
        np.testing.assert_allclose(b.observe(s)[0][:, 0], 1e-4)
    finally:
        b.close()


@pytest.mark.parametrize("compact", [False, True])
def test_fresh_filtered_events_and_retained_values(producer, compact):
    b = Temporal(producer["compact" if compact else "full"], 1)
    try:
        s = b.create()
        initial = b.initial(s, [1, 1, 1, 1, 0])
        np.testing.assert_allclose(
            initial[1][:, :4], [[2, 3, 5, 7 if compact else 1]] * 2
        )
        t, a = b.trial(s, [1, 1, 1, 1, 0], time=0.1, dt=0.1)
        np.testing.assert_allclose(
            a[1][:, :4], [[2, 3, 5, 7] if compact else [1, 1, 5, 1]] * 2
        )
        b.stage(t)
        assert b.publish(t) == 0
        final, a = b.trial(s, [1, 1, 1, 1, 0], time=0.1, events=2)
        np.testing.assert_allclose(
            a[1][:, :4], [[2, 3, 5, 7] if compact else [1, 1, 5, 7]] * 2
        )
        b.stage(final)
        assert b.publish(final) == 0
    finally:
        b.close()


def random_sequence(b, entities, threads, seed=55):
    assert b.n.function("bosdi_set_num_threads", ct.c_bool, SIZE)(threads)
    assert b.n.function("bosdi_set_parallel_policy", ct.c_bool, SIZE, SIZE)(1, 1)
    s = b.create(entities, seed=seed)
    rows = [b.initial(s, [1, 1, 1])[1][:, :3].copy()]
    for i in range(3):
        t, a = b.trial(s, [1, 1, 1], time=(i + 1) * 0.1, dt=0.1)
        repeat, again = b.trial(s, [1, 1, 1], time=(i + 1) * 0.1, dt=0.1)
        np.testing.assert_array_equal(again[1], a[1])
        b.stage(repeat)  # Cancel after accept has advanced the private RNG copy.
        b.discard(repeat)
        estimator, _ = b.trial(s, [1, 1, 1], time=(i + 1) * 0.1, dt=0.01, role=1)
        assert b.validate(estimator)[0] == -9
        b.discard(estimator)
        b.stage(t)
        assert b.publish(t) == 0
        rows.append(a[1][:, :3].copy())
    return np.array(rows), s


def test_fresh_seed_reproducibility_worker_order_restart_and_independence(producer):
    b = Temporal(producer["random"])
    try:
        ids = np.arange(100, 164, dtype=np.uint64)
        seq, s = random_sequence(b, ids, 1)
        reverse, parallel = random_sequence(b, ids[::-1], 4)
        np.testing.assert_array_equal(reverse[:, ::-1], seq)
        assert b.workers(parallel) > 1
        replay, _ = random_sequence(b, ids, 2)
        np.testing.assert_array_equal(replay, seq)
        changed, _ = random_sequence(b, ids, 2, seed=56)
        assert np.any(changed != seq)
        assert np.any(seq[:, 0] != seq[:, 1])
        assert np.any(seq[0] != seq[1])
        assert not np.isnan(seq).any()
        assert b.workers(s) == 1
    finally:
        b.n.function("bosdi_set_parallel_policy", ct.c_bool, SIZE, SIZE)(128, 32)
        b.n.function("bosdi_set_num_threads", ct.c_bool, SIZE)(0)
        b.close()


def test_fresh_transition_slot_transport_and_discontinuity(producer):
    b = Temporal(producer["full"], 2)
    try:
        s = b.create()
        b.initial(s, [0, 0])
        np.testing.assert_array_equal(b.observe(s)[1][:, :, 0], -1)
        # Host supplies independently scheduled edge outputs. BOSDI transports
        # them unchanged; it does not implement the host's queue/ramp algorithm.
        parent = 0
        for time, dt, x, drive, expected_disc in [
            (1e-6, 1e-6, [1, 0], [0, 0], 2),  # delayed rising edge
            (2e-6, 1e-6, [1, 1], [0.5, 1], 0),  # ramp + zero-time second site
            (3e-6, 1e-6, [0, 1], [0.25, 1], 0),  # interrupted falling edge
            (4e-6, 1e-6, [1, 0], [0.75, 0], 2),  # queued rising + second falling
            (5e-6, 1e-6, [1, 0], [1, 0], 2),  # unchanged input
        ]:
            token, a = b.trial(s, x, time=time, dt=dt, drives=drive, parent=parent)
            np.testing.assert_allclose(a[1][:, :2], [drive] * 2)
            req, slots = b.observe(s, token)
            np.testing.assert_array_equal(req[:, 1], expected_disc)
            # Producer site order is descriptor order, not an invented model key.
            np.testing.assert_allclose(
                slots[0, :, 1:4], [[2e-6, 3e-6, 1e-9], [0, 0, 0]]
            )
            np.testing.assert_allclose(slots[:, :, 4], [x] * 2)
            b.stage(token)
            accepted_slots = b.observe(s, token)[1]
            np.testing.assert_allclose(accepted_slots[:, :, 5], [x] * 2)
            if time == 5e-6:
                np.testing.assert_array_equal(accepted_slots[:, :, 0], -1)
            parent = token
        np.testing.assert_array_equal(b.observe(s)[0][:, 1], -1)
        assert b.publish(parent) == 0
        np.testing.assert_array_equal(b.observe(s)[0][:, 1], 2)
        retry, _ = b.trial(s, [0, 0], time=6e-6, dt=1e-6, drives=[0.5, 0])
        b.stage(retry)
        b.discard(retry)
        np.testing.assert_array_equal(b.observe(s)[0][:, 1], 2)
        t, _ = b.trial(s, [0, 0], time=6e-6, dt=1e-6, drives=[0.5, 0])
        b.stage(t)
        assert b.publish(t) == 0
        np.testing.assert_array_equal(b.observe(s)[0][:, 1], -1)
    finally:
        b.close()


def test_concurrent_sessions_and_worker_storage(bridge):
    b = bridge
    sessions = [b.create(range(100 * k, 100 * k + 64)) for k in range(3)]

    def solve(s):
        b.initial(s, [2, -1])
        t, a = b.trial(s, [3, -1], time=1, dt=0.1)
        b.stage(t)
        # Publication may be busy while another call holds the store read lock.
        b.publish_ready(t)
        np.testing.assert_allclose(a[1][:, 0], 100.3)

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(solve, sessions))


def test_fresh_parameter_reset_and_jacobian_consistency(producer):
    b = Temporal(producer["full"], 0)
    try:
        import osdi_shim_nb

        names = osdi_shim_nb.get_param_names(b.m.id)
        params = np.full((2, b.m.params), np.nan)
        params[:, names.index("rate")] = [1000, 500]
        s = b.create(params=params)
        b.initial(s, [1, 1])
        token, a = b.trial(s, [2, 2], time=0.01, dt=1e-4)
        np.testing.assert_allclose(a[1][:, 0], [1.1, 1.05])
        b.stage(token)
        assert b.publish(token) == 0
        # Within the rising/falling limits the model follows V with unit JF.
        full, a = b.trial(s, [1.12, 1.12], time=0.02, dt=1e-4)
        residual, r = b.trial(s, [1.12, 1.12], time=0.02, dt=1e-4, residual=True)
        np.testing.assert_array_equal(a[1], r[1])
        np.testing.assert_array_equal(a[3], r[3])
        np.testing.assert_allclose(a[2][:, 0], [1, 0])
        assert np.isnan(r[2]).all() and np.isnan(r[4]).all()
        b.discard(full)
        b.discard(residual)
        # Parameter replacement is an explicit new session/reset, never an
        # implicit initialization of an active session via legacy setup APIs.
        params[:, names.index("rate")] = 200
        reset = b.create(params=params)
        b.initial(reset, [1, 1])
        _, a = b.trial(reset, [2, 2], time=0.01, dt=1e-4)
        np.testing.assert_allclose(a[1][:, 0], 1.02)
        _, original = b.trial(s, [2, 2], time=0.02, dt=1e-4)
        np.testing.assert_allclose(original[1][:, 0], [1.2, 1.1])
    finally:
        b.close()


def test_seed_mixer_and_duplicate_identity_contract(bridge):
    b = bridge
    seed = b.n.function("bosdi_temporal_entity_seed_v2", ct.c_uint32, U64, U64)

    def expected(run, entity):
        mask = 2**64 - 1
        x = run ^ ((entity + 0x9E3779B97F4A7C15) & mask)
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
        return (x ^ (x >> 31)) & (2**32 - 1)

    for run, entity in [(0, 0), (42, 10), (2**64 - 1, 2**64 - 1), (2**63, 13)]:
        assert seed(run, entity) == expected(run, entity)
    entities = np.array([4, 4], np.uint64)
    params = np.full((2, b.m.params), np.nan)
    out, e = U64(99), Error()
    assert (
        b.create_fn(
            b.m.id,
            2,
            b.m.params,
            params.ctypes.data,
            42,
            entities.ctypes.data,
            ct.byref(out),
            ct.byref(e),
            None,
            None,
        )
        == -2
    )
    assert out.value == 0


def test_free_cleans_tokens_and_rejects_reuse(bridge):
    b = bridge
    s = b.create()
    token, _ = b.trial(s, [1, -1], events=1)
    b.stage(token)
    b.free(s)
    assert b.validate(token)[0] == -1
    assert b.publish(token) == -1
    b.discard(token)
    b.discard(token)


def test_standalone_temporal_c_consumer(synthetic, tmp_path):
    static_library = ROOT.parent / "target/release/libbosdi.a"
    if not static_library.exists():
        pytest.skip("source build static library required")
    exe = tmp_path / "temporal-consumer"
    subprocess.run(
        [
            "cc",
            f"-I{ROOT.parent / 'include'}",
            str(ROOT / "fixtures/temporal_smoke.c"),
            str(static_library),
            "-ldl",
            "-lpthread",
            "-lm",
            "-o",
            str(exe),
        ],
        check=True,
        capture_output=True,
    )
    subprocess.run([str(exe), str(synthetic())], check=True, capture_output=True)


def test_temporal_capabilities_have_separate_registry():
    import re

    header = (ROOT.parent / "include/bosdi_runtime.h").read_text()
    assigned = {
        name: int(value)
        for name, value in re.findall(
            r"^#define (BOSDI_TEMPORAL_CAP_\w+) (\d+)ull$", header, re.M
        )
    }
    assert assigned == {
        "BOSDI_TEMPORAL_CAP_NEXT_INTERVAL": 256,
        "BOSDI_TEMPORAL_CAP_PRODUCER_DT": 512,
        "BOSDI_TEMPORAL_CAP_ACCEPTED_HIDDEN": 1024,
        "BOSDI_TEMPORAL_CAP_ENTITY_SEED": 2048,
        "BOSDI_TEMPORAL_CAP_ANALYSIS_EVENTS": 4096,
        "BOSDI_TEMPORAL_CAP_TRANSITION_SLOTS": 8192,
        "BOSDI_TEMPORAL_CAP_DISCONTINUITY": 16384,
    }
    assert (
        Native().function("bosdi_temporal_capabilities_v2", U64)()
        == sum(assigned.values())
        == 32512
    )


def test_extra_buffers_cannot_alias(bridge):
    b = bridge
    s = b.create()
    count = b.sessions[s]
    arrays = [
        np.ones((count, b.m.nodes)),
        np.zeros((count, b.m.nodes + 1)),
        np.zeros((count, b.g)),
        np.zeros((count, b.m.nodes + 1)),
        np.zeros((count, b.c)),
    ]
    buf = _Buffers(*(v for a in arrays for v in (a.ctypes.data, a.size)))
    token, e = U64(99), Error()
    ctx = Context(events=1)
    assert (
        b.eval_fn(
            s,
            0,
            ct.byref(buf),
            ct.byref(ctx),
            False,
            arrays[1].ctypes.data,
            count * b.tr,
            ct.byref(token),
            ct.byref(e),
            None,
            None,
        )
        == -2
    )
    assert token.value == 0
    b.initial(s, [1, -1])
    overlap = np.zeros(2 * 7 * 8, np.uint8)
    assert (
        b.observe_fn(
            s, 0, overlap.ctypes.data, count, overlap.ctypes.data, count * b.tr * 7
        )
        == -2
    )


def test_temporal_delay_combination_stays_gated(producer, tmp_path):
    compiler = os.environ["BOSDI_OPENVAF_CURRENT"]
    artifact = tmp_path / "delay.osdi"
    subprocess.run(
        [compiler, str(ROOT / "devices/delays/fixed_delay.va"), "-o", str(artifact)],
        check=True,
        capture_output=True,
    )
    n = Native()
    load = n.function(
        "bosdi_load_osdi_temporal_v2",
        Metadata,
        ct.c_char_p,
        ct.c_char_p,
        SIZE,
        ct.c_double,
        ct.c_uint32,
        PTR,
        PTR,
        SIZE,
    )
    assert not load(str(artifact).encode(), TAG, 0, 300, 2, None, None, 0).success
