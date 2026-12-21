"""Explicit current ABI admission and checked scalar/instance-batch parity."""

import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading

import numpy as np
import pytest

from _native_runtime import Metadata, Native, PTR, SIZE, U64
import test_embedder_runtime as embedder
from test_embedder_runtime import CALLBACK, Context, Error

ROOT = Path(__file__).parent
TAG = b"osdi-0.5"


def test_current_fixture_header_is_generated():
    subprocess.run(
        [
            sys.executable,
            str(ROOT.parent / "scripts/generate_fixture_header.py"),
            "--check",
        ],
        check=True,
    )


def current_loader(n):
    return n.function(
        "bosdi_load_osdi_current",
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


def load(n, path, index=1, tag=TAG, names=None, values=None):
    return current_loader(n)(
        str(path).encode(),
        tag,
        index,
        300,
        0,
        names,
        values,
        0 if names is None else len(names),
    )


@pytest.fixture(scope="module")
def compile_fixture(tmp_path_factory):
    compiler = shutil.which("cc")
    if not compiler:
        pytest.skip("C compiler required")
    dest = tmp_path_factory.mktemp("current-abi")

    def compile(flags=(), source=None):
        target = dest / f"fixture{len(list(dest.glob('*.osdi')))}.osdi"
        src = ROOT / "fixtures/osdi_current.c"
        if source is not None:
            src = target.with_suffix(".c")
            src.write_text(source)
        subprocess.run(
            [
                compiler,
                "-std=c11",
                "-shared",
                "-fPIC",
                *flags,
                str(src),
                "-o",
                str(target),
            ],
            check=True,
            capture_output=True,
        )
        return target

    return compile


@pytest.fixture
def bridge(compile_fixture, monkeypatch):
    path = compile_fixture()

    class CurrentNative(Native):
        def __init__(self):
            super().__init__()
            self.load = lambda path, version, temp, analysis: current_loader(self)(
                path, TAG, 1, temp, analysis, None, None, 0
            )

    monkeypatch.setattr(embedder, "Native", CurrentNative)
    b = embedder.Bridge((path, "normal"))
    yield b
    b.close()


@pytest.mark.parametrize(
    "flags",
    [
        ("-DCURRENT_FLAGS=2",),
        ("-DCURRENT_FLAGS=4",),
        ("-DCURRENT_FLAGS=8",),
        ("-DCURRENT_FLAGS=32",),
        ("-DSTEP_REQUEST",),
        ("-DTRANSITION_REQUEST",),
        ("-DDISCONTINUITY_REQUEST",),
        ("-DABI_STATE",),
        ("-DBAD_NATURE_CYCLE",),
        ("-DBAD_NATURE_RANGE",),
        ("-DBAD_ATTRIBUTE_RANGE",),
        ("-DBAD_ATTRIBUTE_OVERLAP",),
        ("-DBAD_COORDINATE",),
    ],
)
def test_unsupported_and_invalid_metadata(compile_fixture, flags):
    n = Native()
    assert not load(n, compile_fixture(flags)).success


@pytest.mark.parametrize("size", [None, 0, 1, 368, 401])
def test_poison_descriptor_rejected_before_access(compile_fixture, size):
    # Deliberately invalid memory: even reading descriptor zero would crash.
    source = "#include <stdint.h>\nuint32_t OSDI_VERSION_MAJOR=0, OSDI_VERSION_MINOR=5, OSDI_NUM_DESCRIPTORS=3;\n"
    if size is not None:
        source += f"uint32_t OSDI_DESCRIPTOR_SIZE={size};\n"
    source += "const char *OSDI_DESCRIPTORS[]={(const char*)1};\n"
    assert not load(Native(), compile_fixture(source=source)).success


def test_adapter_selection_and_multiple_descriptors(compile_fixture):
    n = Native()
    path = compile_fixture()
    standard = n.load(str(path).encode(), 5, 300, 0)
    assert standard.success
    assert n.function("bosdi_free_model", ct.c_bool, ct.c_uint32)(standard.id)
    assert not load(n, path, tag=b"osdi-0.5-future-same-size").success
    assert not load(
        n, path, tag=b"osdi-0.5-c8f7a30143e8ac28cc68819879ba1f8b2f12e535"
    ).success
    assert not load(n, path, index=3).success
    release = n.function("bosdi_free_model", ct.c_bool, ct.c_uint32)
    for i in [0, 1, 2]:
        m = load(n, path, index=i)
        assert m.success and (m.nodes, m.params) == (3, 2)
        assert release(m.id)


@pytest.mark.parametrize("bound", [False, True])
def test_fq_jacobian_instance_axes_and_residual_sentinels(bridge, bound):
    b = bridge
    status, h, _ = b.create(r=(1000, 2000, 4000), c=(1e-9, 2e-9, 3e-9))
    assert status == 0
    arrays, buffers = b.buffers(h, count=3)
    arrays[0][:, 0] = [1, 2, 4]
    for analysis in [0, 1, 2, 0]:
        assert b.evaluate(h, buffers, Context(analysis, 3, 0), bound)[0] == 0
        np.testing.assert_allclose(arrays[1][:, 0], [0.001] * 3)
        np.testing.assert_allclose(arrays[3][:, 0], [1e-9, 4e-9, 12e-9])
        np.testing.assert_allclose(arrays[2][:, 0], [1e-3, 0.5e-3, 0.25e-3])
        np.testing.assert_allclose(arrays[4][:, 0], [1e-9, 2e-9, 3e-9])
        arrays[2].fill(np.nan)
        arrays[4].fill(np.nan)
        assert b.evaluate(h, buffers, Context(analysis, 3, 0), bound, True)[0] == 0
        assert np.isnan(arrays[2]).all() and np.isnan(arrays[4]).all()
        np.testing.assert_allclose(arrays[1][:, 0], [0.001] * 3)
    # Compare independently prepared single instances against each batch lane.
    for lane, r in enumerate([1000, 2000, 4000]):
        _, scalar, _ = b.create(r=(r,), c=((lane + 1) * 1e-9,))
        values, buf = b.buffers(scalar, count=1)
        values[0][:] = arrays[0][lane]
        assert b.evaluate(scalar, buf, Context(1, 3, 0))[0] == 0
        np.testing.assert_allclose(values[1], arrays[1][lane : lane + 1])
        np.testing.assert_allclose(values[3], arrays[3][lane : lane + 1])


@pytest.mark.parametrize("r,status", [(-3, -6), (-4, -6), (-5, -4), (-8, -6)])
def test_fatal_and_finite_failure_are_transactional(bridge, r, status):
    b = bridge
    _, h, _ = b.create(r=(1000, r))
    arrays, buf = b.buffers(h)
    assert b.evaluate(h, buf, Context(2, 3, 0))[0] == status
    assert b.native.function("bosdi_handle_observed_workers", SIZE, U64)(h) == 0
    # A failure cannot poison another independently prepared instance.
    _, clean, _ = b.create()
    _, buf = b.buffers(clean)
    assert b.evaluate(clean, buf, Context(2, 3, 0))[0] == 0


def test_independent_concurrent_instances_and_actual_workers(bridge):
    b = bridge
    threads = b.native.function("bosdi_set_num_threads", ct.c_bool, SIZE)
    observed = b.native.function("bosdi_handle_observed_workers", SIZE, U64)
    assert threads(4)
    try:
        handles = [
            b.create(r=(1000 + k,) * 8192, c=(1e-9,) * 8192)[1] for k in range(2)
        ]
        arrays = [b.buffers(h, count=8192) for h in handles]
        for h in handles:
            assert b.policy(h, 1, 1)

        def work(k):
            a, buf = arrays[k]
            for _ in range(3):
                seen, failures = set(), []
                lock, rendezvous = threading.Lock(), threading.Barrier(2)

                @CALLBACK
                def callback(_user, _lane, message, _level):
                    if message != b"worker probe":
                        return
                    identity = threading.get_ident()
                    with lock:
                        wait = identity not in seen and len(seen) < 2
                        seen.add(identity)
                    if wait:
                        try:
                            rendezvous.wait(timeout=10)
                        except threading.BrokenBarrierError:
                            failures.append("a second BOSDI worker never entered eval")

                assert (
                    b.evaluate(
                        handles[k], buf, Context(2, 3, 1024 + k), callback=callback
                    )[0]
                    == 0
                )
                assert not failures
                assert len(seen) > 1
                assert observed(handles[k]) > 1
                np.testing.assert_allclose(a[1][:, 0], 1 / (1000 + k) + 1024 + k)
            return observed(handles[k])

        with ThreadPoolExecutor(2) as pool:
            assert all(v > 1 for v in pool.map(work, [0, 1]))
    finally:
        threads(0)


class Coordinate(ct.Structure):
    _fields_ = [
        (name, ct.c_uint32) for name in ["nature", "base", "ddt", "idt", "domain"]
    ] + [("attributes", SIZE)]


def test_resolved_natures_keep_physical_coordinates(bridge):
    n, m = bridge.native, bridge.model
    get = n.function(
        "bosdi_model_coordinate", ct.c_int, ct.c_uint32, SIZE, ct.c_bool, PTR
    )
    text = n.function(
        "bosdi_model_coordinate_text",
        ct.c_int,
        ct.c_uint32,
        SIZE,
        ct.c_bool,
        SIZE,
        PTR,
        SIZE,
        PTR,
    )
    attr = n.function(
        "bosdi_model_coordinate_attribute",
        ct.c_int,
        ct.c_uint32,
        SIZE,
        ct.c_bool,
        SIZE,
        PTR,
        PTR,
    )
    v = Coordinate()
    assert get(m.id, 0, False, ct.byref(v)) == 0
    assert (v.nature, v.base, v.domain, v.attributes) == (0, 1, 2, 2)

    def string(field, row=False):
        size = SIZE()
        assert text(m.id, 0, row, field, None, 0, ct.byref(size)) == 0
        out = ct.create_string_buffer(size.value)
        assert text(m.id, 0, row, field, out, size, ct.byref(size)) == 0
        return out.raw.decode()

    assert [string(k) for k in range(5)] == [
        "optical.potential",
        "OpticalAmplitude",
        "optical",
        "units",
        "optical-wave",
    ]
    kind, number = ct.c_uint32(), ct.c_double()
    assert attr(m.id, 0, False, 1, ct.byref(kind), ct.byref(number)) == 0
    assert kind.value == 2 and number.value == 1e-8
    assert string(0, True) == "Current"
    assert get(m.id, 2, False, ct.byref(v)) == 0 and v.nature == 2**32 - 1


@pytest.fixture(scope="module")
def producer(tmp_path_factory):
    compiler = os.environ.get("BOSDI_OPENVAF_CURRENT")
    if not compiler:
        pytest.skip("Set BOSDI_OPENVAF_CURRENT to the pinned current producer")
    header = os.environ.get("BOSDI_REFERENCE_HEADER")
    if header:
        assert (
            hashlib.sha256(Path(header).read_bytes()).hexdigest()
            == "f6347b5636f048c988e6f0e44fb526b06a24672abacd51cd3441152177c69e6f"
        )
    dest = tmp_path_factory.mktemp("current-producer")
    artifact = dest / "static.osdi"
    subprocess.run(
        [compiler, str(ROOT / "devices/current/static.va"), "-o", str(artifact)],
        check=True,
        capture_output=True,
    )
    library = ct.CDLL(str(artifact))
    assert ct.c_uint32.in_dll(library, "OSDI_NUM_DESCRIPTORS").value == 3
    return compiler, artifact, dest


def producer_bridge(path, index, gmin=0.0):
    n = Native()
    names = (ct.c_char_p * 1)(b"gmin")
    values = (ct.c_double * 1)(gmin)
    n.load = lambda path, version, temp, analysis: current_loader(n)(
        path, TAG, index, temp, analysis, names, values, 1
    )
    return embedder.Bridge((path, "normal"), native=n)


def prepare(b, r, c):
    import osdi_shim_nb

    names = osdi_shim_nb.get_param_names(b.model.id)
    params = np.full((len(r), b.model.params), np.nan)
    for key, values in [("r", r), ("c", c)]:
        if key in names:
            params[:, names.index(key)] = values
    h, e = U64(), Error()
    status = b.setup(
        b.model.id,
        len(r),
        b.model.params,
        params.ctypes.data,
        ct.byref(h),
        ct.byref(e),
        None,
        None,
    )
    if h.value:
        b.handles.append(h.value)
    return status, h.value, e, params


@pytest.mark.parametrize("index", [0, 1, 2])
@pytest.mark.parametrize("gmin", [0.0, 0.5])
def test_fresh_producer_scalar_batch_fq_jf_jq(producer, index, gmin):
    _, artifact, _ = producer
    b = producer_bridge(artifact, index, gmin)
    try:
        flags = b.native.function(
            "bosdi_model_jacobian_flags", ct.c_int, ct.c_uint32, PTR, SIZE, PTR
        )
        size = SIZE()
        assert flags(b.model.id, None, 0, ct.byref(size)) == 0
        bits = np.empty(size.value, np.uint32)
        assert flags(b.model.id, bits.ctypes.data, bits.size, ct.byref(size)) == 0
        if index == 0:
            assert np.any(bits & 16) and np.any(bits & 32)
        if index == 2:
            assert np.all(bits & 1)  # strict proof survives accompanying WEAK bits
        r = np.array([1000.0, 2000.0, 4000.0])
        c = np.array([1e-9, 2e-9, 4e-9])
        v = np.array([0.5, 1.0, 2.0])
        status, h, e, _ = prepare(b, r, c)
        assert status == 0, e.message
        arrays, buf = b.buffers(h, 3)
        arrays[0][:, 0] = v
        for analysis in [0, 1, 2, 1]:
            assert b.evaluate(h, buf, Context(analysis, 3, 0))[0] == 0
            scale = (3 if analysis == 1 else 2) + gmin
            f, q, jf, jq = (
                (scale * v / r, scale * c * v, scale / r, scale * c)
                if index == 0
                else (v**3 / r, c * v**2, 3 * v**2 / r, 2 * c * v)
                if index == 1
                else (2 * v, np.zeros(3), np.full(3, 2.0), np.zeros(3))
            )
            np.testing.assert_allclose(arrays[1][:, 0], f)
            np.testing.assert_allclose(arrays[3][:, 0], q, atol=1e-22)
            pairs = b.native.function(
                "osdi_handle_jac_pairs_ffi", ct.c_int, U64, ct.c_bool, PTR, SIZE
            )
            for reactive, result, derivative in [
                (False, arrays[2], jf),
                (True, arrays[4], jq),
            ]:
                coords = np.empty((3, result.shape[1], 2), np.int32)
                assert pairs(h, reactive, coords.ctypes.data, coords.size) == 0
                dense = np.zeros((3, 2, 2))
                for lane in range(3):
                    for entry, (a, z) in enumerate(coords[lane]):
                        if a >= 0 and z >= 0:
                            dense[lane, a, z] += result[lane, entry]
                np.testing.assert_allclose(dense[:, 0, 0], derivative, atol=1e-22)
            baseline = [a.copy() for a in arrays[1:]]
            arrays[2].fill(np.nan)
            arrays[4].fill(np.nan)
            assert b.evaluate(h, buf, Context(analysis, 3, 0), residual=True)[0] == 0
            np.testing.assert_allclose(arrays[1], baseline[0])
            np.testing.assert_allclose(arrays[3], baseline[2])
            assert np.isnan(arrays[2]).all() and np.isnan(arrays[4]).all()
            for lane in range(3):
                status, single, e, _ = prepare(
                    b, r[lane : lane + 1], c[lane : lane + 1]
                )
                assert status == 0, e.message
                values, one = b.buffers(single, 1)
                values[0][:] = arrays[0][lane]
                assert b.evaluate(single, one, Context(analysis, 3, 0))[0] == 0
                for got, expected in zip(values[1:], baseline):
                    np.testing.assert_allclose(got[0], expected[lane], atol=1e-22)
    finally:
        b.close()


def test_fresh_producer_setup_fatal_cleanup_and_rebind(producer):
    _, artifact, _ = producer
    b = producer_bridge(artifact, 1)
    try:
        status, h, _, _ = prepare(b, [-1], [1e-9])
        assert status == -5 and h == 0
        status, h, _, _ = prepare(b, [1000, 2000], [1e-9, 2e-9])
        assert status == 0
        arrays, buf = b.buffers(h)
        arrays[0][1, 0] = 101
        status, e = b.evaluate(h, buf, Context(2, 3, 0))
        assert (status, e.lane) == (-6, 1)
        arrays[0][1, 0] = 2
        assert b.evaluate(h, buf, Context(1, 3, 0), bound=True)[0] == 0
        binding = b.bindings[-1]
        old = b.generation(binding)
        rebind = b.native.function("bosdi_rebind_buffers", U64, U64, PTR)
        assert rebind(binding, ct.byref(buf)) != old
        e = Error()
        assert (
            b.bound(
                binding,
                old,
                ct.byref(Context(1, 3, 0)),
                False,
                True,
                ct.byref(e),
                None,
                None,
            )
            == -1
        )
        assert b.evaluate(h, buf, Context(1, 3, 0))[0] == 0
    finally:
        b.close()


def test_fresh_current_fixed_delay_regressions(producer, monkeypatch):
    import test_checked_groups as groups

    compiler, _, dest = producer
    for source in (ROOT / "devices/delays").glob("*.va"):
        subprocess.run(
            [compiler, str(source), "-o", str(dest / (source.stem + ".osdi"))],
            check=True,
            capture_output=True,
        )

    class CurrentNative(Native):
        def __init__(self):
            super().__init__()
            self.load = lambda path, version, temp, analysis: current_loader(self)(
                path, TAG, 0, temp, analysis, None, None, 0
            )

    monkeypatch.setattr(groups, "Native", CurrentNative)
    for name in [
        "fixed_delay",
        "variable_delay",
        "mode_delay",
        "reciprocal_delay",
        "waveguide",
        "duration_voltage",
        "duration_mode",
    ]:
        for residual in [False, True]:
            groups.test_compiled_delay_observation(dest, name, residual)


def test_fresh_optical_hidden_natures(producer):
    compiler, _, dest = producer
    artifact = dest / "natures.osdi"
    subprocess.run(
        [compiler, str(ROOT / "devices/current/natures.va"), "-o", str(artifact)],
        check=True,
        capture_output=True,
    )
    n = Native()
    m = load(n, artifact, index=0)
    assert m.success
    try:
        text = n.function(
            "bosdi_model_coordinate_text",
            ct.c_int,
            ct.c_uint32,
            SIZE,
            ct.c_bool,
            SIZE,
            PTR,
            SIZE,
            PTR,
        )
        get = n.function(
            "bosdi_model_coordinate", ct.c_int, ct.c_uint32, SIZE, ct.c_bool, PTR
        )

        def name(row, field):
            size = SIZE()
            assert text(m.id, 0, row, field, None, 0, ct.byref(size)) == 0
            out = ct.create_string_buffer(size.value)
            assert text(m.id, 0, row, field, out, size, ct.byref(size)) == 0
            return out.raw.decode()

        assert name(False, 0) == "light.potential"
        assert name(False, 1) == "OpticalField"
        assert name(True, 0) == "light.flow"
        assert name(True, 1) == "OpticalFlux"
        assert name(False, 2) == name(True, 2) == "light"
        coordinate = Coordinate()
        assert get(m.id, 0, False, ct.byref(coordinate)) == 0
        assert coordinate.domain == 2
        assert coordinate.nature != coordinate.base
    finally:
        assert n.function("bosdi_free_model", ct.c_bool, ct.c_uint32)(m.id)


def test_current_staged_parameter_refresh_and_rebind(bridge):
    b = bridge
    _, h, _ = b.create()
    arrays, buf = b.buffers(h)
    assert b.evaluate(h, buf, Context(1, 3, 0), bound=True)[0] == 0
    binding = b.bindings[-1]
    old = b.generation(binding)
    lanes = np.array([1], np.uintp)
    params = np.array([[2000.0, 3e-9]])
    voltage = arrays[0][1].copy()
    stage = b.native.function(
        "bosdi_stage_lanes_checked",
        ct.c_int,
        U64,
        SIZE,
        PTR,
        SIZE,
        PTR,
        PTR,
        SIZE,
        PTR,
        PTR,
        PTR,
        PTR,
        PTR,
    )
    token, error = U64(), Error()
    assert (
        stage(
            h,
            1,
            lanes.ctypes.data,
            2,
            params.ctypes.data,
            voltage.ctypes.data,
            voltage.size,
            ct.byref(Context(1, 3, 0)),
            ct.byref(token),
            ct.byref(error),
            None,
            None,
        )
        == 0
    )
    try:
        assert b.evaluate(h, buf, Context(1, 3, 0))[0] == 0
        np.testing.assert_allclose(arrays[1][:, 0], [0.001, 0.001])
        commit = b.native.function("bosdi_commit_stage", ct.c_int, U64)
        assert commit(token) == 0
        assert (
            b.bound(
                binding,
                old,
                ct.byref(Context(1, 3, 0)),
                False,
                True,
                ct.byref(error),
                None,
                None,
            )
            == -1
        )
        generation = b.native.function("bosdi_rebind_buffers", U64, U64, PTR)(
            binding, ct.byref(buf)
        )
        assert generation != old
        assert (
            b.bound(
                binding,
                generation,
                ct.byref(Context(1, 3, 0)),
                False,
                True,
                ct.byref(error),
                None,
                None,
            )
            == 0
        )
        np.testing.assert_allclose(arrays[1][:, 0], [0.001, 0.0005])
        np.testing.assert_allclose(arrays[3][:, 0], [1e-9, 3e-9])
    finally:
        b.native.function("bosdi_discard_stage", None, U64)(token)


def test_public_python_loader_current_version_and_context(producer):
    from osdi_loader import load_osdi_model
    from osdi_jax import osdi_eval_with_handle, osdi_setup_batch
    import jax.numpy as jnp

    _, path, _ = producer
    model = load_osdi_model(
        str(path), version="0.5", analysis="ac", simparams={"gmin": 0.5}
    )
    assert model.osdi_version == "0.5"
    params = np.full((2, model.num_params), np.nan)
    handle = osdi_setup_batch(model.id, params)
    try:
        f, jf, q, jq, _ = osdi_eval_with_handle(
            handle, jnp.array([[1.0, 0.0], [2.0, 0.0]]), jnp.empty((2, 0))
        )
        np.testing.assert_allclose(np.asarray(f)[:, 0], [0.0035, 0.007])
        np.testing.assert_allclose(np.asarray(q)[:, 0], [7e-9, 1.4e-8])
        np.testing.assert_allclose(
            np.asarray(jf).reshape(2, 2, 2)[:, 0, 0], [0.0035, 0.0035]
        )
        np.testing.assert_allclose(
            np.asarray(jq).reshape(2, 2, 2)[:, 0, 0], [7e-9, 7e-9]
        )
    finally:
        handle.free()
    with pytest.raises(ValueError, match="Unknown OSDI version"):
        load_osdi_model(
            str(path), version="osdi-0.5-c8f7a30143e8ac28cc68819879ba1f8b2f12e535"
        )
