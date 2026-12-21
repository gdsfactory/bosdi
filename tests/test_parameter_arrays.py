"""Length-aware checked setup on freshly compiled real OSDI arrays and ABI fixtures."""

import ctypes as ct
import hashlib
import os
import shutil
from pathlib import Path
import subprocess
import sys

import numpy as np
import osdi_shim_nb
import pytest

from _native_runtime import Native, PTR, SIZE, U64
from bosdi.runtime import runtime_library_path
from osdi_runtime import _Buffers
from test_current_abi import current_loader, TAG
from test_embedder_runtime import Context, Error

ROOT = Path(__file__).parent
COMPILER = Path("/home/cdaunt/code/openvaf-r/OpenVAF-gdsf/target/release/openvaf-r")
COMPILER_SHA256 = "b8b9168c2baabcd2d0878c98b24a8fa8e24b5168d15148f68ae335dcc27438af"


class Assignment(ct.Structure):
    _fields_ = [
        ("lane", SIZE),
        ("parameter", ct.c_uint32),
        ("value_type", ct.c_uint32),
        ("offset", SIZE),
        ("len", SIZE),
    ]


class Batch(ct.Structure):
    _fields_ = [
        ("assignments", ct.POINTER(Assignment)),
        ("assignments_len", SIZE),
        ("values", ct.POINTER(ct.c_double)),
        ("values_len", SIZE),
    ]


class Parameter(ct.Structure):
    _fields_ = [("flags", ct.c_uint32), ("len", SIZE)]


def batch(entries=()):
    """entries: (local row, descriptor ID, complete storage-order values)."""
    values, assignments = [], []
    for row, parameter, elements in entries:
        assignments.append(Assignment(row, parameter, 0, len(values), len(elements)))
        values.extend(elements)
    a = (Assignment * len(assignments))(*assignments)
    v = (ct.c_double * len(values))(*values)
    return Batch(a, len(a), v, len(v))  # ctypes retains a and v through pointer fields


@pytest.fixture(scope="module")
def compiled(tmp_path_factory):
    if not COMPILER.is_file():
        pytest.skip(f"verified array compiler required: {COMPILER}")
    assert hashlib.sha256(COMPILER.read_bytes()).hexdigest() == COMPILER_SHA256
    dest = tmp_path_factory.mktemp("real-parameter-arrays")
    result = {}
    for name in ["nonlinear", "delay"]:
        artifact = dest / f"{name}.osdi"
        subprocess.run(
            [
                str(COMPILER),
                str(ROOT / f"devices/arrays/{name}.va"),
                "-o",
                str(artifact),
            ],
            check=True,
            capture_output=True,
        )
        result[name] = artifact
    inspector = dest / "inspect"
    subprocess.run(
        [
            "cc",
            str(ROOT / "fixtures/inspect_parameter_arrays.c"),
            "-o",
            str(inspector),
            "-ldl",
        ],
        check=True,
        capture_output=True,
    )
    subprocess.run([str(inspector), str(result["nonlinear"])], check=True)
    return result


class ArrayBridge:
    def __init__(self, path):
        runtime = os.environ.get("BOSDI_TEST_RUNTIME")
        self.n = Native(runtime)
        self.m = current_loader(self.n)(
            str(path).encode(), TAG, 0, 300, 0, None, None, 0
        )
        assert self.m.success
        if runtime:
            name_len = self.n.function("get_param_name_len", SIZE, ct.c_uint32, SIZE)
            name_copy = self.n.function(
                "get_param_name_ffi", None, ct.c_uint32, SIZE, PTR
            )
            self.names = []
            for i in range(self.m.params):
                buffer = ct.create_string_buffer(name_len(self.m.id, i) + 1)
                name_copy(self.m.id, i, buffer)
                self.names.append(buffer.value.decode())
        else:
            self.names = osdi_shim_nb.get_param_names(self.m.id)
        self.ids = {name: id for id, name in enumerate(self.names)}
        fn = self.n.function
        self.setup = fn(
            "bosdi_setup_batch_parameters_checked",
            ct.c_int,
            ct.c_uint32,
            SIZE,
            PTR,
            PTR,
            PTR,
            PTR,
            PTR,
        )
        self.setup_delays = fn(
            "bosdi_setup_batch_parameters_delays_checked",
            ct.c_int,
            ct.c_uint32,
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
        self.stage = fn(
            "bosdi_stage_lanes_parameters_checked",
            ct.c_int,
            U64,
            SIZE,
            PTR,
            PTR,
            PTR,
            SIZE,
            PTR,
            PTR,
            PTR,
            PTR,
            PTR,
        )
        self.commit = fn("bosdi_commit_stage", ct.c_int, U64)
        self.discard = fn("bosdi_discard_stage", None, U64)
        self.eval = fn(
            "bosdi_eval_handle_checked",
            ct.c_int,
            U64,
            PTR,
            PTR,
            ct.c_bool,
            ct.c_bool,
            PTR,
            PTR,
            PTR,
        )
        self.bind = fn("bosdi_bind_buffers", U64, U64, PTR)
        self.unbind = fn("bosdi_unbind_buffers", None, U64)
        self.generation = fn("bosdi_binding_generation", U64, U64)
        self.bound = fn(
            "bosdi_eval_bound_checked",
            ct.c_int,
            U64,
            U64,
            PTR,
            ct.c_bool,
            ct.c_bool,
            PTR,
            PTR,
            PTR,
        )
        self.metadata = fn(
            "bosdi_model_parameter", ct.c_int, ct.c_uint32, ct.c_uint32, PTR
        )
        self.prepared = fn("bosdi_handle_prepared_delays", ct.c_int, U64, PTR, SIZE)
        self.stage_prepared = fn(
            "bosdi_stage_prepared_delays", ct.c_int, U64, PTR, SIZE
        )
        self.handles, self.bindings, self.stages = [], [], []

    def entries(self, rows):
        return batch(
            (row, self.ids[name], values)
            for row, fields in enumerate(rows)
            for name, values in fields.items()
        )

    def create(self, parameters, count=3, delays=False):
        out, e = U64(99), Error()
        if delays:
            v = np.ones((count, self.m.nodes))
            status = self.setup_delays(
                self.m.id,
                count,
                ct.byref(parameters),
                v.ctypes.data,
                v.size,
                ct.byref(Context(0, 3, 0)),
                ct.byref(out),
                ct.byref(e),
                None,
                None,
            )
        else:
            status = self.setup(
                self.m.id,
                count,
                ct.byref(parameters),
                ct.byref(out),
                ct.byref(e),
                None,
                None,
            )
        if out.value:
            self.handles.append(out.value)
        return status, out.value, e

    def buffers(self, handle, count=3):
        arrays = [
            np.full((count, self.m.nodes), 0.75),
            np.zeros((count, self.m.nodes + 1)),
            np.zeros((count, self.n.jac_count(handle, False))),
            np.zeros((count, self.m.nodes + 1)),
            np.zeros((count, self.n.jac_count(handle, True))),
        ]
        return arrays, _Buffers(*(v for a in arrays for v in (a.ctypes.data, a.size)))

    def run(self, handle, buffers, residual=False):
        e = Error()
        status = self.eval(
            handle,
            ct.byref(buffers),
            ct.byref(Context(0, 3, 0)),
            residual,
            True,
            ct.byref(e),
            None,
            None,
        )
        assert status == 0, (status, e.message)

    def candidate(self, handle, lanes, parameters, voltages):
        out, e = U64(99), Error()
        lanes = (SIZE * len(lanes))(*lanes)
        voltages = np.ascontiguousarray(voltages, dtype="float64")
        status = self.stage(
            handle,
            len(lanes),
            lanes,
            ct.byref(parameters),
            voltages.ctypes.data,
            voltages.size,
            ct.byref(Context(0, 3, 0)),
            ct.byref(out),
            ct.byref(e),
            None,
            None,
        )
        if out.value:
            self.stages.append(out.value)
        return status, out.value, e

    def close(self):
        for stage in self.stages:
            self.discard(stage)
        for binding in self.bindings:
            self.unbind(binding)
        for handle in self.handles:
            self.n.free(handle)
        assert self.n.function("bosdi_free_model", ct.c_bool, ct.c_uint32)(self.m.id)


@pytest.fixture
def bridge(compiled):
    b = ArrayBridge(compiled["nonlinear"])
    yield b
    b.close()


def assert_nonlinear(b, handle, expected, count=3):
    policy = b.n.function(
        "bosdi_set_handle_parallel_policy", ct.c_bool, U64, SIZE, SIZE
    )
    assert policy(handle, 1, 1)
    arrays, buffers = b.buffers(handle, count)
    arrays[0][:, 0] = np.arange(1, count + 1) * 0.25
    b.run(handle, buffers)
    r, i, gain = (
        np.array([x[0] for x in expected]),
        np.array([x[1] for x in expected]),
        np.array([x[2] for x in expected]),
    )
    v = arrays[0][:, 0]
    np.testing.assert_allclose(arrays[1][:, 0], gain * r[:, 0] * i[:, 0] * v**3)
    np.testing.assert_allclose(arrays[3][:, 0], r[:, 1] * i[:, 1] * v**2)
    np.testing.assert_allclose(arrays[2][:, 0], 3 * gain * r[:, 0] * i[:, 0] * v**2)
    np.testing.assert_allclose(arrays[4][:, 0], 2 * r[:, 1] * i[:, 1] * v)
    # Residual-only preserves both raw Jacobian buffers exactly.
    arrays[2].fill(12345)
    arrays[4].fill(67890)
    b.run(handle, buffers, residual=True)
    np.testing.assert_allclose(arrays[1][:, 0], gain * r[:, 0] * i[:, 0] * v**3)
    np.testing.assert_allclose(arrays[3][:, 0], r[:, 1] * i[:, 1] * v**2)
    assert np.all(arrays[2] == 12345) and np.all(arrays[4] == 67890)


def test_fresh_producer_defaults_overrides_and_independent_nonlinear_batch(bridge):
    b = bridge
    assert b.n.function("bosdi_runtime_capabilities", U64)() & 256
    for name, length, kind in [
        ("port_references", 2, 0),
        ("instance_weights", 2, 1 << 30),
        ("gain", 0, 0),
    ]:
        p = Parameter()
        assert b.metadata(b.m.id, b.ids[name], ct.byref(p)) == 0
        assert p.flags & 3 == 0 and p.flags & (3 << 30) == kind and p.len == length
    assert b.names.count("port_references") == 1
    assert b.metadata(b.m.id, b.m.params, ct.byref(Parameter())) == -2
    for delays in [False, True]:
        status, h, e = b.create(batch(), delays=delays)
        assert status == 0, e.message
        assert_nonlinear(b, h, [([1, 4], [2, 5], 3)] * 3)
        rows = [
            {"port_references": [2, 7], "instance_weights": [3, 11], "gain": [5]},
            {"port_references": [4, 13]},
            {"instance_weights": [7, 17], "gain": [2]},
        ]
        status, h, e = b.create(b.entries(rows), delays=delays)
        assert status == 0, e.message
        assert_nonlinear(
            b, h, [([2, 7], [3, 11], 5), ([4, 13], [2, 5], 3), ([1, 4], [7, 17], 2)]
        )


@pytest.mark.parametrize(
    "bad",
    [
        "short",
        "long",
        "id",
        "type",
        "duplicate",
        "lane",
        "offset",
        "overflow",
        "null_values",
        "null_assignments",
        "unaligned_values",
        "nonfinite",
    ],
)
def test_invalid_assignments_before_setup_or_stage(bridge, bad):
    b = bridge
    p = b.entries([{"port_references": [2, 7]}])
    if bad == "short":
        p.assignments[0].len = 1
    elif bad == "long":
        p.assignments[0].len = 3
    elif bad == "id":
        p.assignments[0].parameter = 0xFFFFFFFF
    elif bad == "type":
        p.assignments[0].value_type = 1
    elif bad == "duplicate":
        p = batch([(0, b.ids["port_references"], [2, 7])] * 2)
    elif bad == "lane":
        p.assignments[0].lane = 3
    elif bad == "offset":
        p.assignments[0].offset = 1
    elif bad == "overflow":
        p.assignments[0].offset = SIZE(-1).value
    elif bad == "null_values":
        p.values = ct.POINTER(ct.c_double)()
    elif bad == "null_assignments":
        p.assignments = ct.POINTER(Assignment)()
    elif bad == "unaligned_values":
        p.values = ct.cast(ct.addressof(p.values.contents) + 1, ct.POINTER(ct.c_double))
    elif bad == "nonfinite":
        p.values[1] = float("nan")
    status, h, _ = b.create(p)
    assert status == (-4 if bad == "nonfinite" else -2) and h == 0
    status, h, e = b.create(batch())
    assert status == 0, e.message
    a, _ = b.buffers(h)
    status, stage, _ = b.candidate(h, [0, 1, 2], p, a[0])
    assert status == (-4 if bad == "nonfinite" else -2) and stage == 0
    assert_nonlinear(b, h, [([1, 4], [2, 5], 3)] * 3)


def test_staged_commit_discard_and_failed_setup_preserve_live_binding(bridge):
    b = bridge
    status, h, e = b.create(batch())
    assert status == 0, e.message
    arrays, buffers = b.buffers(h)
    binding = b.bind(h, ct.byref(buffers))
    b.bindings.append(binding)
    gen = b.generation(binding)
    assert binding
    # Keep one good prepared token alive across a failed setup and validation.
    good = b.entries([{"port_references": [2, 7], "instance_weights": [3, 11]}])
    status, stage, e = b.candidate(h, [2], good, arrays[0][:1])
    assert status == 0, e.message
    # Finite scalar fails the compiler's setup constraint.
    status, failed, _ = b.candidate(h, [0], b.entries([{"gain": [-1]}]), arrays[0][:1])
    assert status == -5 and failed == 0
    status, failed, _ = b.candidate(h, [0], good, np.full_like(arrays[0][:1], 1e200))
    assert status == -4 and failed == 0
    status, failed, _ = b.candidate(h, [0, 0], batch(), arrays[0][:2])
    assert status == -2 and failed == 0
    assert b.generation(binding) == gen
    assert (
        b.bound(
            binding,
            gen,
            ct.byref(Context(0, 3, 0)),
            False,
            True,
            ct.byref(Error()),
            None,
            None,
        )
        == 0
    )
    assert_nonlinear(b, h, [([1, 4], [2, 5], 3)] * 3)
    assert b.commit(stage) == 0
    # Commit advances the handle revision; existing binding is stale until rebind.
    assert (
        b.bound(
            binding,
            gen,
            ct.byref(Context(0, 3, 0)),
            False,
            True,
            ct.byref(Error()),
            None,
            None,
        )
        == -1
    )
    rebind = b.n.function("bosdi_rebind_buffers", U64, U64, PTR)
    assert rebind(binding, ct.byref(buffers)) != gen
    assert (
        b.bound(
            binding,
            b.generation(binding),
            ct.byref(Context(0, 3, 0)),
            False,
            True,
            ct.byref(Error()),
            None,
            None,
        )
        == 0
    )
    assert_nonlinear(b, h, [([1, 4], [2, 5], 3)] * 2 + [([2, 7], [3, 11], 3)])
    status, stage, e = b.candidate(h, [2], batch(), arrays[0][:1])
    assert status == 0, e.message
    b.discard(stage)
    assert b.commit(stage) == -1
    assert_nonlinear(b, h, [([1, 4], [2, 5], 3)] * 2 + [([2, 7], [3, 11], 3)])
    status, stage, e = b.candidate(h, [2], batch(), arrays[0][:1])
    assert status == 0, e.message
    assert b.commit(stage) == 0
    assert_nonlinear(b, h, [([1, 4], [2, 5], 3)] * 3)


def test_array_delay_preparation_commit_and_discard(compiled):
    b = ArrayBridge(compiled["delay"])
    try:
        p = b.entries([{"port_references": [2, 7]}, {}, {"port_references": [3, 11]}])
        status, h, e = b.create(p, delays=True)
        assert status == 0, e.message
        td = np.empty(3)
        assert b.prepared(h, td.ctypes.data, td.size) == 0
        np.testing.assert_array_equal(td, [7, 4, 11])
        a, _ = b.buffers(h)
        status, token, e = b.candidate(
            h,
            [2, 0],
            b.entries([{"port_references": [5, 13]}, {"port_references": [7, 17]}]),
            a[0][:2],
        )
        assert status == 0, e.message
        staged = np.empty(2)
        assert b.stage_prepared(token, staged.ctypes.data, 2) == 0
        np.testing.assert_array_equal(staged, [13, 17])
        assert b.prepared(h, td.ctypes.data, 3) == 0
        np.testing.assert_array_equal(td, [7, 4, 11])
        b.discard(token)
        assert b.prepared(h, td.ctypes.data, 3) == 0
        np.testing.assert_array_equal(td, [7, 4, 11])
        status, token, e = b.candidate(
            h, [2], b.entries([{"port_references": [5, 13]}]), a[0][:1]
        )
        assert status == 0, e.message
        assert b.commit(token) == 0
        assert b.prepared(h, td.ctypes.data, 3) == 0
        np.testing.assert_array_equal(td, [7, 4, 13])
    finally:
        b.close()


def test_scalar_apis_reject_arrays_even_when_omitted(bridge):
    b = bridge
    dense = np.full((3, b.m.params), np.nan)
    out, e = U64(99), Error()
    legacy = b.n.function(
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
    assert (
        legacy(
            b.m.id,
            3,
            b.m.params,
            dense.ctypes.data,
            ct.byref(out),
            ct.byref(e),
            None,
            None,
        )
        == -2
    )
    assert out.value == 0
    assert b.n.setup(b.m.id, 3, b.m.params, dense.ctypes.data) == 0


@pytest.fixture
def abi_fixture(tmp_path):
    compiler = shutil.which("cc")
    if compiler is None:
        pytest.skip("C compiler required for synthetic OSDI ABI fixture")
    artifact = tmp_path / "fixture.osdi"
    subprocess.run(
        [
            compiler,
            "-shared",
            "-fPIC",
            str(ROOT / "fixtures/parameter_arrays.c"),
            "-o",
            str(artifact),
        ],
        check=True,
        capture_output=True,
    )
    lib = ct.CDLL(str(artifact))
    lib.configure_array_fixture.argtypes = [ct.c_uint32, ct.c_uint32, ct.c_int]
    return artifact, lib


@pytest.mark.parametrize(
    "length,type,mode,want",
    [
        (1, 0, 0, 0),
        (2, 0, 0, 0),
        (2, 1, 0, -2),
        (2, 2, 0, -2),
        (2, 0, 1, -5),
        (2, 0, 2, -5),
        (2, 0, 3, -5),
    ],
)
def test_abi_array_types_length_one_and_access_bounds(
    abi_fixture, length, type, mode, want
):
    artifact, lib = abi_fixture
    lib.configure_array_fixture(length, type, mode)
    b = ArrayBridge(artifact)
    try:
        p = b.entries([{"r": [1000] * length}])
        status, h, e = b.create(p)
        assert status == want, e.message
        if want:
            assert h == 0
        else:
            assert h
            # len=1 is still an array and must never pass the scalar transport.
            dense = np.full((3, b.m.params), np.nan)
            assert b.n.setup(b.m.id, 3, b.m.params, dense.ctypes.data) == 0
    finally:
        b.close()


def test_failed_array_access_does_not_destroy_prepared_token_or_binding(abi_fixture):
    artifact, lib = abi_fixture
    lib.configure_array_fixture(2, 0, 0)
    b = ArrayBridge(artifact)
    try:
        status, h, e = b.create(b.entries([{"r": [1000, 3]}]))
        assert status == 0, e.message
        a, buffers = b.buffers(h)
        binding = b.bind(h, ct.byref(buffers))
        assert binding
        b.bindings.append(binding)
        generation = b.generation(binding)
        status, good, e = b.candidate(h, [1], b.entries([{"r": [2000, 7]}]), a[0][:1])
        assert status == 0, e.message
        lib.configure_array_fixture(2, 0, 2)
        status, token, _ = b.candidate(h, [0], b.entries([{"r": [3000, 11]}]), a[0][:1])
        assert status == -5 and token == 0
        b.run(h, buffers)
        assert b.generation(binding) == generation
        assert b.commit(good) == 0
    finally:
        b.close()


def test_legacy_stateless_arrays_reject_before_setup_eval_or_buffer_access(bridge):
    b = bridge
    # Poison all input pointers: rejection must precede even constructing slices.
    output = np.full(9, 12345.0)
    for name, outputs in [
        ("batched_osdi_eval_ffi", 5),
        ("batched_osdi_residual_eval_ffi", 3),
    ]:
        fn = b.n.function(
            name, None, ct.c_uint32, SIZE, SIZE, SIZE, SIZE, *([PTR] * (3 + outputs))
        )
        fn(
            b.m.id,
            3,
            b.m.nodes,
            b.m.params,
            b.m.states,
            1,
            1,
            1,
            *([output.ctypes.data] * outputs),
        )
        np.testing.assert_array_equal(output, 12345)
        if b.n.addresses is None:
            last_error = b.n.function("get_last_osdi_error", SIZE, PTR, SIZE)
            message = ct.create_string_buffer(last_error(None, 0) + 1)
            last_error(message, len(message))
            error = message.value.decode()
        else:
            error = osdi_shim_nb.get_last_error()
        assert "array parameters require length-aware" in error


def test_nonfinite_errors_choose_lowest_raw_lane_and_validate_structure_first(bridge):
    b = bridge
    id = b.ids["port_references"]
    p = batch(
        [
            (2, id, [float("nan"), 2]),
            (0, id, [1, float("inf")]),
            (1, id, [float("-inf"), 3]),
        ]
    )
    status, h, error = b.create(p)
    assert status == -4 and h == 0 and error.lane == 0
    status, h, e = b.create(batch())
    assert status == 0, e.message
    a, _ = b.buffers(h)
    # Only rows 0 and 2 fail: raw lanes 2 and 1; row 1 (raw lane 0) is valid.
    mapped = batch([(0, id, [float("nan"), 2]), (2, id, [1, float("inf")])])
    status, stage, error = b.candidate(h, [2, 0, 1], mapped, a[0])
    assert status == -4 and stage == 0 and error.lane == 1
    # An invalid descriptor always wins structural validation before values.
    p.assignments[2].parameter = 0xFFFFFFFF
    status, h, error = b.create(p)
    assert status == -2 and error.lane == SIZE(-1).value


def test_standalone_public_c_parameter_array_consumer(compiled, tmp_path):
    if sys.platform != "linux":
        pytest.skip("public C nonlinear link probe currently qualified on Linux only")
    runtime = os.environ.get("BOSDI_TEST_RUNTIME")
    library = Path(runtime) if runtime else runtime_library_path()
    exe = tmp_path / "array-consumer"
    subprocess.run(
        [
            "cc",
            f"-I{ROOT.parent / 'include'}",
            str(ROOT / "fixtures/parameter_arrays_smoke.c"),
            str(library),
            "-ldl",
            "-lpthread",
            "-lm",
            "-o",
            str(exe),
        ],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [str(exe), str(compiled["nonlinear"])], check=True, capture_output=True
    )


def test_public_python_scalar_loader_rejects_current_parameter_arrays(compiled):
    from osdi_loader import CURRENT_ABI, load_osdi_model

    with pytest.raises(
        ValueError, match="scalar loader does not support parameter arrays"
    ):
        load_osdi_model(str(compiled["nonlinear"]), version=CURRENT_ABI)
