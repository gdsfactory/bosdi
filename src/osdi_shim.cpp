#include "../include/bosdi_runtime.h"
#include <cstdint>
#include <cstddef>
#include <vector>
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/map.h>
#include <map>
#include "xla/ffi/api/ffi.h"

namespace nb = nanobind;
namespace ffi = xla::ffi;

// ---------------------------------------------------------
// 1. DATA STRUCTURES (Must match Rust #[repr(C)])
// ---------------------------------------------------------

using ModelMetadata = BosdiModelMetadata;

extern "C" {
    // Phase 1: The loader — version selects the ABI layout in Rust
    ModelMetadata load_osdi_library(const char* path_ptr, uint32_t version);
    ModelMetadata load_osdi_library_at_temperature(const char* path_ptr, uint32_t version, double temperature);
    ModelMetadata load_osdi_library_with_analysis(const char* path_ptr, uint32_t version, double temperature, uint32_t analysis);

    ModelMetadata load_osdi_library_with_simparams(const char* path_ptr, uint32_t version, double temperature, uint32_t analysis, const char* const* names, const double* values, size_t count);

    // Diagnostic
    void dump_model_info(uint32_t model_id);
    size_t get_last_osdi_error(uint8_t* buf, size_t buf_len);

    // Resistive mask (Vec<bool> not repr(C), so separate two-call pattern)
    size_t get_resistive_mask_len(uint32_t model_id);
    void   get_resistive_mask_ffi(uint32_t model_id, uint8_t* out);

    // Structural introspection — paired len + copy-out functions.
    // Pair accessors write 2*len u32s (node_1, node_2, node_1, node_2, ...).
    size_t get_resist_jac_pairs_len(uint32_t model_id);
    void   get_resist_jac_pairs_ffi(uint32_t model_id, uint32_t* out);
    size_t get_react_jac_pairs_len(uint32_t model_id);
    void   get_react_jac_pairs_ffi(uint32_t model_id, uint32_t* out);
    size_t get_collapsible_pairs_len(uint32_t model_id);
    void   get_collapsible_pairs_ffi(uint32_t model_id, uint32_t* out);
    size_t get_param_flags_len(uint32_t model_id);
    void   get_param_flags_ffi(uint32_t model_id, uint32_t* out);
    size_t get_param_name_len(uint32_t model_id, size_t idx);
    void   get_param_name_ffi(uint32_t model_id, size_t idx, uint8_t* out);

    // Phase 2: The batched execution (Rayon zipper in Rust)
    void batched_osdi_eval_ffi(
        uint32_t model_id,
        size_t num_devices,
        size_t num_pins,
        size_t num_params,
        size_t num_states,
        const double* voltages,
        const double* params,
        const double* old_state,
        double* currents,
        double* conductances,
        double* charges,
        double* capacitances,
        double* new_state
    );

    // Phase 2 (residual-only): skips Jacobian work; returns only
    // (currents, charges, new_state). For Newton inner iterations that reuse
    // a frozen Jacobian from the first iter of the timestep.
    void batched_osdi_residual_eval_ffi(
        uint32_t model_id,
        size_t num_devices,
        size_t num_pins,
        size_t num_params,
        size_t num_states,
        const double* voltages,
        const double* params,
        const double* old_state,
        double* currents,
        double* charges,
        double* new_state
    );

    // Batch handle API: runs setup_model + setup_instance once for N devices
    // and stores the resulting snapshots keyed by a handle id. Eval calls
    // against the handle skip setup entirely.
    uint64_t osdi_setup_batch_ffi(
        uint32_t model_id,
        size_t num_devices,
        size_t num_params,
        const double* params
    );
    int32_t osdi_handle_topology_ffi(uint64_t handle_id, int32_t* out, size_t len);
    size_t osdi_handle_jac_count_ffi(uint64_t handle_id, bool reactive);
    int32_t osdi_handle_jac_pairs_ffi(uint64_t handle_id, bool reactive, int32_t* out, size_t len);
    void osdi_free_handle_ffi(uint64_t handle_id);
    size_t osdi_handle_num_devices(uint64_t handle_id);
    size_t osdi_handle_num_nodes(uint64_t handle_id);
    size_t osdi_model_num_nodes(uint32_t model_id);

    // Handle-based full eval: skips setup entirely. Rust tiles the handle's
    // snapshots across num_devices (must be a multiple of handle.num_devices).
    void batched_osdi_eval_handle_ffi(
        uint64_t handle_id,
        size_t num_devices,
        size_t num_pins,
        size_t num_states,
        const double* voltages,
        const double* old_state,
        double* currents,
        double* conductances,
        double* charges,
        double* capacitances,
        double* new_state
    );

    void batched_osdi_eval_handle_sparse_ffi(
        uint64_t handle_id,
        size_t num_devices,
        size_t num_pins,
        size_t num_states,
        const double* voltages,
        const double* old_state,
        double* currents,
        double* conductances,
        double* charges,
        double* capacitances,
        double* new_state
    );

    // Handle-based residual-only eval: skips setup + Jacobian pass.
    void batched_osdi_residual_eval_handle_ffi(
        uint64_t handle_id,
        size_t num_devices,
        size_t num_pins,
        size_t num_states,
        const double* voltages,
        const double* old_state,
        double* currents,
        double* charges,
        double* new_state
    );
}

// ---------------------------------------------------------
// 2. THE XLA FFI HANDLER (The bridge between JAX and Rust)
// ---------------------------------------------------------

ffi::Error batched_osdi_eval_impl(
    ffi::Buffer<ffi::DataType::U32> model_id_buf,
    ffi::Buffer<ffi::DataType::F64> voltages,
    ffi::Buffer<ffi::DataType::F64> params,
    ffi::Buffer<ffi::DataType::F64> old_state,
    ffi::Result<ffi::Buffer<ffi::DataType::F64>> currents,
    ffi::Result<ffi::Buffer<ffi::DataType::F64>> conductances,
    ffi::Result<ffi::Buffer<ffi::DataType::F64>> charges,
    ffi::Result<ffi::Buffer<ffi::DataType::F64>> capacitances,
    ffi::Result<ffi::Buffer<ffi::DataType::F64>> new_state
) {
    uint32_t model_id = model_id_buf.typed_data()[0];

    auto v_dims = voltages.dimensions();
    auto p_dims = params.dimensions();
    auto s_dims = old_state.dimensions();

    size_t num_devices = v_dims[0];
    size_t num_pins    = v_dims[1];
    size_t num_params  = p_dims[1];
    size_t num_states  = s_dims[1];

    if (num_pins != osdi_model_num_nodes(model_id)) {
        return ffi::Error::InvalidArgument("OSDI voltage width must equal model.num_nodes (all raw nodes)");
    }
    batched_osdi_eval_ffi(
        model_id,
        num_devices,
        num_pins,
        num_params,
        num_states,
        voltages.typed_data(),
        params.typed_data(),
        old_state.typed_data(),
        currents->typed_data(),
        conductances->typed_data(),
        charges->typed_data(),
        capacitances->typed_data(),
        new_state->typed_data()
    );

    return ffi::Error::Success();
}

// ---------------------------------------------------------
// 3. REGISTER THE FFI SYMBOL
// ---------------------------------------------------------

XLA_FFI_DEFINE_HANDLER_SYMBOL(OsdiEvalCpu, batched_osdi_eval_impl,
    ffi::Ffi::Bind()
        .Arg<ffi::Buffer<ffi::DataType::U32>>()
        .Arg<ffi::Buffer<ffi::DataType::F64>>()
        .Arg<ffi::Buffer<ffi::DataType::F64>>()
        .Arg<ffi::Buffer<ffi::DataType::F64>>()
        .Ret<ffi::Buffer<ffi::DataType::F64>>()
        .Ret<ffi::Buffer<ffi::DataType::F64>>()
        .Ret<ffi::Buffer<ffi::DataType::F64>>()
        .Ret<ffi::Buffer<ffi::DataType::F64>>()
        .Ret<ffi::Buffer<ffi::DataType::F64>>()
);

// ---------------------------------------------------------
// 3b. RESIDUAL-ONLY XLA FFI HANDLER
// ---------------------------------------------------------

ffi::Error batched_osdi_residual_eval_impl(
    ffi::Buffer<ffi::DataType::U32> model_id_buf,
    ffi::Buffer<ffi::DataType::F64> voltages,
    ffi::Buffer<ffi::DataType::F64> params,
    ffi::Buffer<ffi::DataType::F64> old_state,
    ffi::Result<ffi::Buffer<ffi::DataType::F64>> currents,
    ffi::Result<ffi::Buffer<ffi::DataType::F64>> charges,
    ffi::Result<ffi::Buffer<ffi::DataType::F64>> new_state
) {
    uint32_t model_id = model_id_buf.typed_data()[0];

    auto v_dims = voltages.dimensions();
    auto p_dims = params.dimensions();
    auto s_dims = old_state.dimensions();

    size_t num_devices = v_dims[0];
    size_t num_pins    = v_dims[1];
    size_t num_params  = p_dims[1];
    size_t num_states  = s_dims[1];

    if (num_pins != osdi_model_num_nodes(model_id)) {
        return ffi::Error::InvalidArgument("OSDI voltage width must equal model.num_nodes (all raw nodes)");
    }
    batched_osdi_residual_eval_ffi(
        model_id,
        num_devices,
        num_pins,
        num_params,
        num_states,
        voltages.typed_data(),
        params.typed_data(),
        old_state.typed_data(),
        currents->typed_data(),
        charges->typed_data(),
        new_state->typed_data()
    );

    return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(OsdiResidualEvalCpu, batched_osdi_residual_eval_impl,
    ffi::Ffi::Bind()
        .Arg<ffi::Buffer<ffi::DataType::U32>>()
        .Arg<ffi::Buffer<ffi::DataType::F64>>()
        .Arg<ffi::Buffer<ffi::DataType::F64>>()
        .Arg<ffi::Buffer<ffi::DataType::F64>>()
        .Ret<ffi::Buffer<ffi::DataType::F64>>()
        .Ret<ffi::Buffer<ffi::DataType::F64>>()
        .Ret<ffi::Buffer<ffi::DataType::F64>>()
);

// ---------------------------------------------------------
// 3c. HANDLE-BASED XLA FFI HANDLERS
// ---------------------------------------------------------
//
// The handle_id is a scalar u64 passed as a 1-element U64 buffer — XLA FFI
// doesn't have scalar attribute support that works cleanly from ffi_call, so
// we wrap it in a buffer like we do for model_id.

ffi::Error batched_osdi_eval_handle_impl(
    ffi::Buffer<ffi::DataType::U64> handle_id_buf,
    ffi::Buffer<ffi::DataType::F64> voltages,
    ffi::Buffer<ffi::DataType::F64> old_state,
    ffi::Result<ffi::Buffer<ffi::DataType::F64>> currents,
    ffi::Result<ffi::Buffer<ffi::DataType::F64>> conductances,
    ffi::Result<ffi::Buffer<ffi::DataType::F64>> charges,
    ffi::Result<ffi::Buffer<ffi::DataType::F64>> capacitances,
    ffi::Result<ffi::Buffer<ffi::DataType::F64>> new_state
) {
    uint64_t handle_id = handle_id_buf.typed_data()[0];

    auto v_dims = voltages.dimensions();
    auto s_dims = old_state.dimensions();

    size_t num_devices = v_dims[0];
    size_t num_pins    = v_dims[1];
    size_t num_states  = s_dims[1];

    if (num_pins != osdi_handle_num_nodes(handle_id)) {
        return ffi::Error::InvalidArgument("OSDI voltage width must equal handle model.num_nodes (all raw nodes)");
    }
    batched_osdi_eval_handle_ffi(
        handle_id,
        num_devices,
        num_pins,
        num_states,
        voltages.typed_data(),
        old_state.typed_data(),
        currents->typed_data(),
        conductances->typed_data(),
        charges->typed_data(),
        capacitances->typed_data(),
        new_state->typed_data()
    );
    return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(OsdiEvalHandleCpu, batched_osdi_eval_handle_impl,
    ffi::Ffi::Bind()
        .Arg<ffi::Buffer<ffi::DataType::U64>>()
        .Arg<ffi::Buffer<ffi::DataType::F64>>()
        .Arg<ffi::Buffer<ffi::DataType::F64>>()
        .Ret<ffi::Buffer<ffi::DataType::F64>>()
        .Ret<ffi::Buffer<ffi::DataType::F64>>()
        .Ret<ffi::Buffer<ffi::DataType::F64>>()
        .Ret<ffi::Buffer<ffi::DataType::F64>>()
        .Ret<ffi::Buffer<ffi::DataType::F64>>()
);

ffi::Error batched_osdi_eval_handle_sparse_impl(
    ffi::Buffer<ffi::DataType::U64> handle_id_buf,
    ffi::Buffer<ffi::DataType::F64> voltages,
    ffi::Buffer<ffi::DataType::F64> old_state,
    ffi::Result<ffi::Buffer<ffi::DataType::F64>> currents,
    ffi::Result<ffi::Buffer<ffi::DataType::F64>> conductances,
    ffi::Result<ffi::Buffer<ffi::DataType::F64>> charges,
    ffi::Result<ffi::Buffer<ffi::DataType::F64>> capacitances,
    ffi::Result<ffi::Buffer<ffi::DataType::F64>> new_state
) {

    if (handle_id_buf.element_count() != 1 || voltages.dimensions().size() != 2 || old_state.dimensions().size() != 2) {
        return ffi::Error::InvalidArgument("OSDI sparse eval expects rank-2 voltage/state buffers");
    }
    uint64_t handle_id = handle_id_buf.typed_data()[0];
    auto v_dims = voltages.dimensions();
    auto s_dims = old_state.dimensions();

    size_t num_devices = v_dims[0];
    size_t num_pins    = v_dims[1];
    size_t num_states  = s_dims[1];

    if (num_pins != osdi_handle_num_nodes(handle_id)) {
        return ffi::Error::InvalidArgument("OSDI voltage width must equal handle model.num_nodes (all raw nodes)");
    }
    size_t handle_devices = osdi_handle_num_devices(handle_id);
    auto shape_is = [](auto buffer, size_t rows, size_t cols) {
        auto dims = buffer.dimensions();
        return dims.size() == 2 && dims[0] == static_cast<int64_t>(rows) && dims[1] == static_cast<int64_t>(cols);
    };
    if (handle_devices == 0 || num_devices % handle_devices != 0 ||
        !shape_is(old_state, num_devices, num_states) ||
        !shape_is(*currents, num_devices, num_pins) ||
        !shape_is(*charges, num_devices, num_pins) ||
        !shape_is(*new_state, num_devices, num_states) ||
        !shape_is(*conductances, num_devices, osdi_handle_jac_count_ffi(handle_id, false)) ||
        !shape_is(*capacitances, num_devices, osdi_handle_jac_count_ffi(handle_id, true))) {
        return ffi::Error::InvalidArgument("OSDI sparse eval buffer shapes do not match handle");
    }
    batched_osdi_eval_handle_sparse_ffi(
        handle_id,
        num_devices,
        num_pins,
        num_states,
        voltages.typed_data(),
        old_state.typed_data(),
        currents->typed_data(),
        conductances->typed_data(),
        charges->typed_data(),
        capacitances->typed_data(),
        new_state->typed_data()
    );
    return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(OsdiEvalHandleSparseCpu, batched_osdi_eval_handle_sparse_impl,
    ffi::Ffi::Bind()
        .Arg<ffi::Buffer<ffi::DataType::U64>>()
        .Arg<ffi::Buffer<ffi::DataType::F64>>()
        .Arg<ffi::Buffer<ffi::DataType::F64>>()
        .Ret<ffi::Buffer<ffi::DataType::F64>>()
        .Ret<ffi::Buffer<ffi::DataType::F64>>()
        .Ret<ffi::Buffer<ffi::DataType::F64>>()
        .Ret<ffi::Buffer<ffi::DataType::F64>>()
        .Ret<ffi::Buffer<ffi::DataType::F64>>()
);

ffi::Error batched_osdi_residual_eval_handle_impl(
    ffi::Buffer<ffi::DataType::U64> handle_id_buf,
    ffi::Buffer<ffi::DataType::F64> voltages,
    ffi::Buffer<ffi::DataType::F64> old_state,
    ffi::Result<ffi::Buffer<ffi::DataType::F64>> currents,
    ffi::Result<ffi::Buffer<ffi::DataType::F64>> charges,
    ffi::Result<ffi::Buffer<ffi::DataType::F64>> new_state
) {
    uint64_t handle_id = handle_id_buf.typed_data()[0];

    auto v_dims = voltages.dimensions();
    auto s_dims = old_state.dimensions();

    size_t num_devices = v_dims[0];
    size_t num_pins    = v_dims[1];
    size_t num_states  = s_dims[1];

    if (num_pins != osdi_handle_num_nodes(handle_id)) {
        return ffi::Error::InvalidArgument("OSDI voltage width must equal handle model.num_nodes (all raw nodes)");
    }
    batched_osdi_residual_eval_handle_ffi(
        handle_id,
        num_devices,
        num_pins,
        num_states,
        voltages.typed_data(),
        old_state.typed_data(),
        currents->typed_data(),
        charges->typed_data(),
        new_state->typed_data()
    );
    return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(OsdiResidualEvalHandleCpu, batched_osdi_residual_eval_handle_impl,
    ffi::Ffi::Bind()
        .Arg<ffi::Buffer<ffi::DataType::U64>>()
        .Arg<ffi::Buffer<ffi::DataType::F64>>()
        .Arg<ffi::Buffer<ffi::DataType::F64>>()
        .Ret<ffi::Buffer<ffi::DataType::F64>>()
        .Ret<ffi::Buffer<ffi::DataType::F64>>()
        .Ret<ffi::Buffer<ffi::DataType::F64>>()
);

// ---------------------------------------------------------
// 4. NANOBIND EXPORT
// ---------------------------------------------------------

NB_MODULE(osdi_shim_nb, m) {
    m.doc() = "OSDI Batched Evaluator for JAX";

    // Address lookup keeps the native C ABI available to Python even when the
    // extension linker hides C symbols (notably Windows). ctypes calls release
    // the GIL; Python owns and retains every registered array.
    m.def("runtime_addresses", []() {
        return std::map<std::string, uintptr_t>{
            {"bosdi_model_jacobian_flags", reinterpret_cast<uintptr_t>(&bosdi_model_jacobian_flags)},
            {"bosdi_temporal_abi_version", reinterpret_cast<uintptr_t>(&bosdi_temporal_abi_version)},
            {"bosdi_temporal_capabilities_v2", reinterpret_cast<uintptr_t>(&bosdi_temporal_capabilities_v2)},
            {"bosdi_load_osdi_temporal_v2", reinterpret_cast<uintptr_t>(&bosdi_load_osdi_temporal_v2)},
            {"bosdi_temporal_model_info_v2", reinterpret_cast<uintptr_t>(&bosdi_temporal_model_info_v2)},
            {"bosdi_temporal_entity_seed_v2", reinterpret_cast<uintptr_t>(&bosdi_temporal_entity_seed_v2)},
            {"bosdi_temporal_create_v2", reinterpret_cast<uintptr_t>(&bosdi_temporal_create_v2)},
            {"bosdi_temporal_free_v2", reinterpret_cast<uintptr_t>(&bosdi_temporal_free_v2)},
            {"bosdi_temporal_eval_v2", reinterpret_cast<uintptr_t>(&bosdi_temporal_eval_v2)},
            {"bosdi_temporal_validate_v2", reinterpret_cast<uintptr_t>(&bosdi_temporal_validate_v2)},
            {"bosdi_temporal_publish_v2", reinterpret_cast<uintptr_t>(&bosdi_temporal_publish_v2)},
            {"bosdi_temporal_discard_v2", reinterpret_cast<uintptr_t>(&bosdi_temporal_discard_v2)},
            {"bosdi_temporal_observe_v2", reinterpret_cast<uintptr_t>(&bosdi_temporal_observe_v2)},
            {"bosdi_temporal_observed_workers_v2", reinterpret_cast<uintptr_t>(&bosdi_temporal_observed_workers_v2)},
            {"bosdi_load_osdi_current", reinterpret_cast<uintptr_t>(&bosdi_load_osdi_current)},
            {"bosdi_model_coordinate", reinterpret_cast<uintptr_t>(&bosdi_model_coordinate)},
            {"bosdi_model_coordinate_text", reinterpret_cast<uintptr_t>(&bosdi_model_coordinate_text)},
            {"bosdi_model_coordinate_attribute", reinterpret_cast<uintptr_t>(&bosdi_model_coordinate_attribute)},

            {"bosdi_model_parameter", reinterpret_cast<uintptr_t>(&bosdi_model_parameter)},
            {"bosdi_setup_batch_parameters_checked", reinterpret_cast<uintptr_t>(&bosdi_setup_batch_parameters_checked)},
            {"bosdi_setup_batch_parameters_delays_checked", reinterpret_cast<uintptr_t>(&bosdi_setup_batch_parameters_delays_checked)},
            {"bosdi_stage_lanes_parameters_checked", reinterpret_cast<uintptr_t>(&bosdi_stage_lanes_parameters_checked)},
            {"bosdi_setup_batch_delays_checked", reinterpret_cast<uintptr_t>(&bosdi_setup_batch_delays_checked)},
            {"bosdi_stage_lanes_checked", reinterpret_cast<uintptr_t>(&bosdi_stage_lanes_checked)},
            {"bosdi_stage_prepared_delays", reinterpret_cast<uintptr_t>(&bosdi_stage_prepared_delays)},
            {"bosdi_commit_stage", reinterpret_cast<uintptr_t>(&bosdi_commit_stage)},
            {"bosdi_discard_stage", reinterpret_cast<uintptr_t>(&bosdi_discard_stage)},
            {"bosdi_update_lanes_defaults_checked", reinterpret_cast<uintptr_t>(&bosdi_update_lanes_defaults_checked)},
            {"bosdi_runtime_capabilities", reinterpret_cast<uintptr_t>(&bosdi_runtime_capabilities)},
            {"bosdi_model_delays", reinterpret_cast<uintptr_t>(&bosdi_model_delays)},
            {"bosdi_handle_prepared_delays", reinterpret_cast<uintptr_t>(&bosdi_handle_prepared_delays)},
            {"bosdi_eval_handle_delays_checked", reinterpret_cast<uintptr_t>(&bosdi_eval_handle_delays_checked)},
            {"bosdi_handle_observed_workers", reinterpret_cast<uintptr_t>(&bosdi_handle_observed_workers)},
            {"bosdi_update_lanes_checked", reinterpret_cast<uintptr_t>(&bosdi_update_lanes_checked)},
            {"bosdi_runtime_abi_version", reinterpret_cast<uintptr_t>(&bosdi_runtime_abi_version)},
            {"bosdi_free_model", reinterpret_cast<uintptr_t>(&bosdi_free_model)},
            {"bosdi_handle_node_maps", reinterpret_cast<uintptr_t>(&bosdi_handle_node_maps)},
            {"bosdi_setup_batch_checked", reinterpret_cast<uintptr_t>(&bosdi_setup_batch_checked)},
            {"bosdi_eval_handle_checked", reinterpret_cast<uintptr_t>(&bosdi_eval_handle_checked)},
            {"bosdi_eval_bound_checked", reinterpret_cast<uintptr_t>(&bosdi_eval_bound_checked)},
            {"set_num_threads", reinterpret_cast<uintptr_t>(&bosdi_set_num_threads)},
            {"num_threads", reinterpret_cast<uintptr_t>(&bosdi_num_threads)},
            {"set_parallel_policy", reinterpret_cast<uintptr_t>(&bosdi_set_parallel_policy)},
            {"set_handle_parallel_policy", reinterpret_cast<uintptr_t>(&bosdi_set_handle_parallel_policy)},
            {"qualify_handle", reinterpret_cast<uintptr_t>(&bosdi_qualify_handle)},
            {"bind_buffers", reinterpret_cast<uintptr_t>(&bosdi_bind_buffers)},
            {"rebind_buffers", reinterpret_cast<uintptr_t>(&bosdi_rebind_buffers)},
            {"unbind_buffers", reinterpret_cast<uintptr_t>(&bosdi_unbind_buffers)},
            {"binding_generation", reinterpret_cast<uintptr_t>(&bosdi_binding_generation)},
            {"qualify_binding", reinterpret_cast<uintptr_t>(&bosdi_qualify_binding)},
            {"eval_bound", reinterpret_cast<uintptr_t>(&bosdi_eval_bound)},
            {"eval_bound_bypass", reinterpret_cast<uintptr_t>(&bosdi_eval_bound_bypass)},
            {"load_osdi_library_with_analysis", reinterpret_cast<uintptr_t>(&load_osdi_library_with_analysis)},
            {"osdi_setup_batch_ffi", reinterpret_cast<uintptr_t>(&osdi_setup_batch_ffi)},
            {"osdi_free_handle_ffi", reinterpret_cast<uintptr_t>(&osdi_free_handle_ffi)},
            {"batched_osdi_eval_handle_ffi", reinterpret_cast<uintptr_t>(&batched_osdi_eval_handle_ffi)},
            {"batched_osdi_eval_handle_sparse_ffi", reinterpret_cast<uintptr_t>(&batched_osdi_eval_handle_sparse_ffi)},
            {"batched_osdi_residual_eval_handle_ffi", reinterpret_cast<uintptr_t>(&batched_osdi_residual_eval_handle_ffi)},
            {"osdi_handle_jac_count_ffi", reinterpret_cast<uintptr_t>(&osdi_handle_jac_count_ffi)},
            {"osdi_handle_jac_pairs_ffi", reinterpret_cast<uintptr_t>(&osdi_handle_jac_pairs_ffi)},
            {"bosdi_qualify_handle", reinterpret_cast<uintptr_t>(&bosdi_qualify_handle)}
        };
    });

    nb::class_<ModelMetadata>(m, "ModelMetadata")
        .def_ro("model_id",     &ModelMetadata::model_id)
        .def_ro("num_pins",     &ModelMetadata::num_pins)
        .def_ro("num_nodes",    &ModelMetadata::num_nodes)
        .def_ro("num_params",   &ModelMetadata::num_params)
        .def_ro("num_states",   &ModelMetadata::num_states)
        .def_ro("osdi_version", &ModelMetadata::osdi_version)
        .def_ro("success",      &ModelMetadata::success);

    m.def("load_osdi_library", [](const std::string& path, uint32_t version, double temperature, uint32_t analysis, const std::map<std::string, double>& simparams, const std::string& artifact_abi) {
        std::vector<const char*> names;
        std::vector<double> values;
        for (const auto& entry : simparams) {
            if (entry.first.empty() || entry.first.find('\0') != std::string::npos)
                throw nb::value_error("Simulator parameter names must be nonempty and contain no NUL");
            names.push_back(entry.first.c_str());
            values.push_back(entry.second);
        }
        if (!artifact_abi.empty()) {
            if (version != 5u)
                throw nb::value_error("Current artifact ABI requires OSDI 0.5");
            auto meta = bosdi_load_osdi_current(path.c_str(), artifact_abi.c_str(), 0, temperature, analysis, names.data(), values.data(), names.size());
            if (meta.success) {
                try {
                    for (uint32_t parameter = 0; parameter < meta.num_params; ++parameter) {
                        BosdiParameterMetadata info{};
                        if (bosdi_model_parameter(meta.model_id, parameter, &info) != 0)
                            throw nb::value_error("Could not inspect current model parameters");
                        if (info.len != 0)
                            throw nb::value_error("Python scalar loader does not support parameter arrays; use the checked native parameter API");
                    }
                } catch (...) {
                    bosdi_free_model(meta.model_id);
                    throw;
                }
            }
            return meta;
        }
        return load_osdi_library_with_simparams(path.c_str(), version, temperature, analysis, names.data(), values.data(), names.size());
    }, nb::arg("path"), nb::arg("version") = 4u, nb::arg("temperature") = 300.0, nb::arg("analysis") = 1u, nb::arg("simparams") = std::map<std::string, double>{}, nb::arg("artifact_abi") = "");

    m.def("batched_osdi_eval", []() {
        return nb::capsule((void*)&OsdiEvalCpu, "xla._CUSTOM_CALL_TARGET");
    });

    m.def("batched_osdi_residual_eval", []() {
        return nb::capsule((void*)&OsdiResidualEvalCpu, "xla._CUSTOM_CALL_TARGET");
    });

    m.def("batched_osdi_eval_handle", []() {
        return nb::capsule((void*)&OsdiEvalHandleCpu, "xla._CUSTOM_CALL_TARGET");
    });

    m.def("batched_osdi_eval_handle_sparse", []() {
        return nb::capsule((void*)&OsdiEvalHandleSparseCpu, "xla._CUSTOM_CALL_TARGET");
    });

    m.def("osdi_handle_jac_pairs", [](uint64_t handle_id, bool reactive) {
        size_t devices = osdi_handle_num_devices(handle_id);
        size_t count = osdi_handle_jac_count_ffi(handle_id, reactive);
        std::vector<int32_t> pairs(devices * count * 2);
        if (osdi_handle_jac_pairs_ffi(handle_id, reactive, pairs.data(), pairs.size()) < 0)
            throw nb::value_error("Unknown or freed OSDI batch handle");
        return nb::make_tuple(pairs, devices, count);
    }, nb::arg("handle_id"), nb::arg("reactive"));

    m.def("batched_osdi_residual_eval_handle", []() {
        return nb::capsule((void*)&OsdiResidualEvalHandleCpu, "xla._CUSTOM_CALL_TARGET");
    });

    m.def("osdi_setup_batch", [](uint32_t model_id, size_t num_devices,
                                  size_t num_params, uintptr_t params_addr) {
        return osdi_setup_batch_ffi(
            model_id, num_devices, num_params,
            reinterpret_cast<const double*>(params_addr)
        );
    }, nb::arg("model_id"), nb::arg("num_devices"),
       nb::arg("num_params"), nb::arg("params_addr"));

    m.def("osdi_handle_topology", [](uint64_t handle_id) {
        size_t devices = osdi_handle_num_devices(handle_id);
        size_t nodes = osdi_handle_num_nodes(handle_id);
        std::vector<int32_t> mapping(devices * nodes);
        int32_t terminals = osdi_handle_topology_ffi(handle_id, mapping.data(), mapping.size());
        if (terminals < 0) throw nb::value_error("Unknown or freed OSDI batch handle");
        return nb::make_tuple(mapping, devices, nodes, terminals);
    }, nb::arg("handle_id"));

    m.def("osdi_free_handle", [](uint64_t handle_id) {
        osdi_free_handle_ffi(handle_id);
    }, nb::arg("handle_id"));

    m.def("osdi_handle_num_devices", [](uint64_t handle_id) {
        return osdi_handle_num_devices(handle_id);
    }, nb::arg("handle_id"));

    m.def("dump_model_info", [](uint32_t model_id) {
        dump_model_info(model_id);
    }, nb::arg("model_id"));

    m.def("get_last_error", []() {
        size_t len = get_last_osdi_error(nullptr, 0);
        if (len == 0) return std::string();
        std::vector<uint8_t> buf(len, 0);
        get_last_osdi_error(buf.data(), len);
        return std::string(reinterpret_cast<const char*>(buf.data()), len);
    });

    m.def("get_resistive_mask", [](uint32_t model_id) {
        size_t n = get_resistive_mask_len(model_id);
        std::vector<uint8_t> buf(n, 0);
        if (n > 0) get_resistive_mask_ffi(model_id, buf.data());
        nb::list result;
        for (size_t i = 0; i < n; i++) result.append(buf[i] != 0);
        return result;
    }, nb::arg("model_id"));

    auto fetch_pairs = [](size_t n, auto&& filler) {
        std::vector<uint32_t> buf(n * 2, 0);
        if (n > 0) filler(buf.data());
        nb::list result;
        for (size_t i = 0; i < n; i++) {
            result.append(nb::make_tuple((int)buf[i * 2], (int)buf[i * 2 + 1]));
        }
        return result;
    };

    m.def("get_resist_jac_pairs", [fetch_pairs](uint32_t model_id) {
        size_t n = get_resist_jac_pairs_len(model_id);
        return fetch_pairs(n, [=](uint32_t* out) { get_resist_jac_pairs_ffi(model_id, out); });
    }, nb::arg("model_id"));

    m.def("get_react_jac_pairs", [fetch_pairs](uint32_t model_id) {
        size_t n = get_react_jac_pairs_len(model_id);
        return fetch_pairs(n, [=](uint32_t* out) { get_react_jac_pairs_ffi(model_id, out); });
    }, nb::arg("model_id"));

    m.def("get_collapsible_pairs", [fetch_pairs](uint32_t model_id) {
        size_t n = get_collapsible_pairs_len(model_id);
        return fetch_pairs(n, [=](uint32_t* out) { get_collapsible_pairs_ffi(model_id, out); });
    }, nb::arg("model_id"));

    m.def("get_param_flags", [](uint32_t model_id) {
        size_t n = get_param_flags_len(model_id);
        std::vector<uint32_t> buf(n, 0);
        if (n > 0) get_param_flags_ffi(model_id, buf.data());
        nb::list result;
        for (size_t i = 0; i < n; i++) result.append(buf[i]);
        return result;
    }, nb::arg("model_id"));

    m.def("get_param_name", [](uint32_t model_id, size_t idx) {
        size_t n = get_param_name_len(model_id, idx);
        if (n == 0) return std::string();
        std::vector<uint8_t> buf(n, 0);
        get_param_name_ffi(model_id, idx, buf.data());
        return std::string(reinterpret_cast<const char*>(buf.data()), n);
    }, nb::arg("model_id"), nb::arg("idx"));

    m.def("get_param_names", [](uint32_t model_id) {
        size_t total = get_param_flags_len(model_id);
        nb::list result;
        for (size_t i = 0; i < total; i++) {
            size_t n = get_param_name_len(model_id, i);
            if (n == 0) { result.append(std::string()); continue; }
            std::vector<uint8_t> buf(n, 0);
            get_param_name_ffi(model_id, i, buf.data());
            result.append(std::string(reinterpret_cast<const char*>(buf.data()), n));
        }
        return result;
    }, nb::arg("model_id"));
}
