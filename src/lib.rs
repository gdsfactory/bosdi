use libloading::{Library, Symbol};
use rayon::prelude::*;
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_void};
use std::sync::RwLock;

// ─────────────────────────────────────────────────────────────────────────────
// 0. RAYON DISPATCH POLICY
// ─────────────────────────────────────────────────────────────────────────────
//
// The default 128/32 dispatch policy is measured on checked optical waveguides,
// resistors and PSP103. Per-handle overrides remain available. Environment
// defaults are read once and never mutated. See docs/handle-runtime.md.
mod abi;
mod metadata;
mod checked_runtime;
mod observation;
mod delay_runtime;
mod staged_runtime;
pub mod parameter_runtime;
mod temporal_runtime;
#[cfg(test)]
static RUNTIME_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
mod handle_runtime;
use handle_runtime::{configuration, minimum_chunk, use_parallel};

// ─────────────────────────────────────────────────────────────────────────────
// 1. OSDI VERSION ABSTRACTION
// ─────────────────────────────────────────────────────────────────────────────

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OsdiVersion {
    V04 = 4,
    V05 = 5,
}

impl OsdiVersion {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            4 => Some(Self::V04),
            5 => Some(Self::V05),
            _ => None,
        }
    }
}

/// All byte offsets and flag constants that vary between OSDI standard versions.
/// Field names match OSDI spec terminology.
#[derive(Clone, Copy)]
struct AbiLayout {
    // OsdiDescriptor byte offsets
    desc_num_nodes:            usize,
    desc_num_terminals:        usize,
    desc_num_params:           usize,
    desc_node_mapping_off:     usize,
    desc_num_states:           usize,
    desc_instance_size:        usize,
    desc_model_size:           usize,
    desc_fn_load_resid:        usize,
    desc_fn_load_resid_react:  usize,
    desc_num_resist_jac:       usize,
    desc_num_react_jac:        usize,
    desc_fn_write_jac_resist:  usize,
    desc_fn_write_jac_react:   usize,
    // Collapsible node pairs (internal node → terminal short-circuit when element = 0)
    desc_num_collapsible:      usize,  // +40: count of collapsible pairs
    desc_collapsible:          usize,  // +48: ptr to OsdiCollapsibleNode[]
    // Jacobian entry array (for mapping write_jacobian output to terminal pairs)
    desc_num_jac_entries:      usize,  // +24: total count (resist + react)
    desc_jac_entries:          usize,  // +32: ptr to OsdiJacobianEntry[]
    // param_opvar and access/given_flag function pointers
    desc_param_opvar:          usize,
    desc_fn_access:            usize,
    desc_fn_setup_model:       usize,
    desc_fn_setup_instance:    usize,
    desc_fn_eval:              usize,
    desc_fn_given_flag_model:  usize,
    desc_fn_given_flag_inst:   usize,
    // Simulation flags
    flag_calc_resist_residual:  u32,
    flag_calc_react_residual:   u32,
    flag_calc_resist_jacobian:  u32,
    flag_calc_react_jacobian:   u32,
    // Exported descriptor symbol
    descriptor_symbol:         &'static [u8],
}

impl AbiLayout {
    fn for_version(ver: OsdiVersion) -> Option<Self> {
        match ver {
            OsdiVersion::V04 => Some(Self::v04()),
            OsdiVersion::V05 => Some(Self::v05()),
        }
    }

    // Only the descriptor prefix is common. Adapter selection and exported
    // stride validation are mandatory before consuming it. The extended
    // SimInfo/InitInfo allocations also safely serve prefix-only legacy calls.
    fn v05() -> Self {
        Self::v04()
    }

    fn v04() -> Self {
        Self {
            desc_num_nodes:            std::mem::offset_of!(abi::Descriptor, num_nodes),
            desc_num_terminals:        std::mem::offset_of!(abi::Descriptor, num_terminals),
            desc_num_params:           std::mem::offset_of!(abi::Descriptor, num_params),
            desc_node_mapping_off:     std::mem::offset_of!(abi::Descriptor, node_mapping_offset),
            desc_num_states:           std::mem::offset_of!(abi::Descriptor, num_states),
            desc_instance_size:        std::mem::offset_of!(abi::Descriptor, instance_size),
            desc_model_size:           std::mem::offset_of!(abi::Descriptor, model_size),
            desc_fn_load_resid:        std::mem::offset_of!(abi::Descriptor, load_residual_resist),
            desc_fn_load_resid_react:  std::mem::offset_of!(abi::Descriptor, load_residual_react),
            desc_num_resist_jac:       std::mem::offset_of!(abi::Descriptor, num_resistive_jacobian_entries),
            desc_num_react_jac:        std::mem::offset_of!(abi::Descriptor, num_reactive_jacobian_entries),
            desc_fn_write_jac_resist:  std::mem::offset_of!(abi::Descriptor, write_jacobian_array_resist),
            desc_fn_write_jac_react:   std::mem::offset_of!(abi::Descriptor, write_jacobian_array_react),
            desc_num_collapsible:      std::mem::offset_of!(abi::Descriptor, num_collapsible),
            desc_collapsible:          std::mem::offset_of!(abi::Descriptor, collapsible),
            desc_num_jac_entries:      std::mem::offset_of!(abi::Descriptor, num_jacobian_entries),
            desc_jac_entries:          std::mem::offset_of!(abi::Descriptor, jacobian_entries),
            desc_param_opvar:          std::mem::offset_of!(abi::Descriptor, param_opvar),
            desc_fn_access:            std::mem::offset_of!(abi::Descriptor, access),
            desc_fn_setup_model:       std::mem::offset_of!(abi::Descriptor, setup_model),
            desc_fn_setup_instance:    std::mem::offset_of!(abi::Descriptor, setup_instance),
            desc_fn_eval:              std::mem::offset_of!(abi::Descriptor, eval),
            desc_fn_given_flag_model:  std::mem::offset_of!(abi::Descriptor, given_flag_model),
            desc_fn_given_flag_inst:   std::mem::offset_of!(abi::Descriptor, given_flag_instance),
            flag_calc_resist_residual:  1,
            flag_calc_react_residual:   2,
            flag_calc_resist_jacobian:  4,
            flag_calc_react_jacobian:   8,
            descriptor_symbol:         b"OSDI_DESCRIPTORS",
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// 2. SHARED OSDI 0.4 / 0.5 ABI TYPES
// ─────────────────────────────────────────────────────────────────────────────

/// OsdiSimParas — 4 pointers, 32 bytes total.
#[repr(C)]
struct OsdiSimParas {
    names:     *mut *mut i8,
    vals:      *mut f64,
    names_str: *mut *mut i8,
    vals_str:  *mut *mut i8,
}
unsafe impl Send for OsdiSimParas {}


/// Current producer context; legacy adapters consume the unchanged prefix.
/// dt is explicit through temporal ABI 2 and zero for ABI-1 static callers.
#[repr(C)]
struct OsdiSimInfo {
    paras:      OsdiSimParas,
    abstime:    f64,
    prev_solve: *mut f64,
    prev_state: *mut f64,
    next_state: *mut f64,
    flags:      u32,
    dt:         f64,
}

#[repr(C)]
struct OsdiInitInfo {
    flags:      u32,
    num_errors: u32,
    errors:     *mut (),
    entity_seed: u32,
}
impl Default for OsdiInitInfo {
    fn default() -> Self {
        Self { flags: 0, num_errors: 0, errors: std::ptr::null_mut(), entity_seed: 0 }
    }
}

/// Parameter metadata layout is checked against the C target compiler.
#[repr(C)]
struct OsdiParamOpvar {
    name: *const *const c_char,
    num_alias: u32,
    description: *const c_char,
    units: *const c_char,
    pub flags: u32,
    pub len: u32,
}

// ─────────────────────────────────────────────────────────────────────────────
// OSDI simulator callbacks
// ─────────────────────────────────────────────────────────────────────────────

/// Silent by default; checked calls collect provider diagnostics in a scoped,
/// per-lane record and optionally forward borrowed messages to the caller.
/// Message allocation ownership remains with the provider, as in the legacy ABI.
unsafe extern "C" fn noop_osdi_log(_handle: *mut c_void, msg: *const c_char, level: u32) {
    checked_runtime::log(msg, level);
}

unsafe extern "C" { fn free(ptr: *mut c_void); }
unsafe extern "C" fn current_osdi_log(handle: *mut c_void, msg: *const c_char, level: u32) {
    noop_osdi_log(handle, msg, level);
    // LOG_FMT_ERR identifies a borrowed literal; all other current messages
    // transfer provider malloc ownership to the host after synchronous delivery.
    if level & 16 == 0 { free(msg as *mut c_void); }
}

// OSDI 0.4 parameter flags (from osdi_0_4.h)
const PARA_TY_MASK:    u32 = 3;
const PARA_TY_INT:     u32 = 1;
const PARA_TY_STR:     u32 = 2;
const PARA_KIND_MASK:  u32 = 3 << 30;
const PARA_KIND_MODEL: u32 = 0 << 30;
const PARA_KIND_INST:  u32 = 1 << 30;
const PARA_KIND_OPVAR: u32 = 2 << 30;
const ACCESS_FLAG_SET:      u32 = 1;
const ACCESS_FLAG_INSTANCE: u32 = 4;

// ─────────────────────────────────────────────────────────────────────────────
// 3. OSDI FUNCTION POINTER TYPES
// ─────────────────────────────────────────────────────────────────────────────

/// Called once per model to fill default model params.
type SetupModelFn = unsafe extern "C" fn(
    handle:    *mut c_void,
    model:     *mut c_void,
    sim_paras: *mut OsdiSimParas,
    init_info: *mut OsdiInitInfo,
);

/// Called once per instance to precompute conductances into the inst block.
type SetupInstanceFn = unsafe extern "C" fn(
    handle:        *mut c_void,
    inst:          *mut c_void,
    model:         *mut c_void,
    temperature:   f64,
    num_terminals: u32,
    sim_paras:     *mut OsdiSimParas,
    init_info:     *mut OsdiInitInfo,
);

/// Called each Newton step to compute residuals.
/// Returns EVAL_RET_FLAG_* bits (0 = ok).
/// Legacy callbacks consume only their context prefix.
type EvalFn = unsafe extern "C" fn(
    handle:   *mut c_void,
    inst:     *mut c_void,
    model:    *mut c_void,
    sim_info: *mut c_void,
) -> u32;

/// Adds this element's currents into dst[node_index] (accumulates).
type LoadResidualFn = unsafe extern "C" fn(inst: *mut c_void, model: *mut c_void, dst: *mut f64);

/// Writes the flat Jacobian array (num_resistive_jac doubles) to dst.
type WriteJacobianFn = unsafe extern "C" fn(inst: *mut c_void, model: *mut c_void, dst: *mut f64);

/// Returns a pointer to parameter slot `id` in the model or instance struct.
/// flags: ACCESS_FLAG_SET(1) to write; OR ACCESS_FLAG_INSTANCE(4) for inst params.
type AccessFn = unsafe extern "C" fn(
    inst:  *mut c_void,
    model: *mut c_void,
    id:    u32,
    flags: u32,
) -> *mut c_void;

/// Sets the "parameter given" bit for model parameter `id`. Returns the flag value.
type GivenFlagModelFn = unsafe extern "C" fn(model: *mut c_void, id: u32) -> u32;

/// Sets the "parameter given" bit for instance parameter `id`. Returns the flag value.
type GivenFlagInstFn = unsafe extern "C" fn(inst: *mut c_void, id: u32) -> u32;

// ─────────────────────────────────────────────────────────────────────────────
// 4. Descriptor prefix access
// ─────────────────────────────────────────────────────────────────────────────
//
// Prefix offsets come from repr(C) compatibility records in abi.rs. Target
// layout tests compile the C declarations independently; no host-size constants.

unsafe fn read_u32(base: *const u8, offset: usize) -> u32 {
    (base.add(offset) as *const u32).read_unaligned()
}

/// Read a function pointer stored in the descriptor (relocated by the dynamic linker).
unsafe fn read_fn<T: Copy>(base: *const u8, offset: usize) -> Option<T> {
    let addr = (base.add(offset) as *const usize).read_unaligned();
    if addr == 0 { None } else { Some(std::mem::transmute_copy(&addr)) }
}

// ─────────────────────────────────────────────────────────────────────────────
// 5. LOADED MODEL & REGISTRY
// ─────────────────────────────────────────────────────────────────────────────

struct LoadedOsdi {
    temporal: Option<temporal_runtime::Metadata>,
    jacobian_flags: Vec<u32>,
    coordinates: Vec<metadata::Coordinate>,
    current_abi: bool,
    delays: Vec<delay_runtime::Delay>,
    delay_error: Option<String>,
    _simparam_names:          Vec<CString>,
    simparam_name_ptrs:       Vec<*mut i8>,
    simparam_values:          Vec<f64>,
    temperature:             f64,
    analysis:                u32,
    _lib:                    Library,
    layout:                  AbiLayout,
    pub num_terminals:       u32,
    pub num_nodes:           u32,
    pub num_resist_jac:      u32,
    pub num_react_jac:       u32,
    pub instance_size:       usize,
    pub model_size:          usize,
    /// Byte offset within inst where the u32 node-index array begins.
    pub node_map_off:        usize,
    pub collapsed_off:       usize,
    // Functions with NULL descriptor slots — looked up by name:
    pub setup_model:         SetupModelFn,
    pub setup_instance:      SetupInstanceFn,
    pub eval:                EvalFn,
    // Resistive functions read from descriptor (relocated by dynamic linker):
    pub load_residual:       LoadResidualFn,
    pub write_jacobian:      WriteJacobianFn,
    // Reactive functions (may be no-ops for resistive-only models):
    pub load_residual_react:  Option<LoadResidualFn>,
    pub write_jacobian_react: Option<WriteJacobianFn>,
    // Parameter mapping — derived from param_opvar at load time.
    /// access(inst, model, id, flags) → raw pointer to the parameter slot.
    pub access:               AccessFn,
    /// given_flag_model(model, id) — marks model parameter id as user-provided.
    pub given_flag_model:     GivenFlagModelFn,
    /// given_flag_inst(inst, id) — marks instance parameter id as user-provided.
    pub given_flag_inst:      GivenFlagInstFn,
    /// param_opvar[i].flags for i in 0..num_params (kind + type bits).
    pub param_flags:          Vec<u32>,
    pub param_lens: Vec<usize>,
    // Jacobian entry pairs — used to route write_jacobian output to terminal
    // pairs in the dense num_terminals^2 output matrix.
    /// (node_1, node_2) for each resistive Jacobian entry, in write order.
    pub resist_jac_pairs:     Vec<(u32, u32)>,
    /// (node_1, node_2) for each reactive Jacobian entry, in write order.
    pub react_jac_pairs:      Vec<(u32, u32)>,
    /// Collapsible node pairs from the descriptor. When a coupling element
    /// (e.g. drain series resistance) is zero, these two nodes become
    /// electrically identical. setup_instance selects the active pairs via
    /// the Boolean array at collapsed_off; candidate pairs alone are insufficient.
    pub collapsible_pairs:    Vec<(u32, u32)>,
    /// resistive_mask[out_idx] = true iff output node out_idx appears as the row
    /// in at least one resist_jac_pair (i.e. F[out_idx] can be non-zero at DC).
    /// Nodes where this is false have G[i,:] = 0 always; exposing them as Newton
    /// unknowns makes DC singular — the caller should regularise those rows.
    pub resistive_mask:       Vec<bool>,
    /// Canonical (alias 0) name of each parameter in param_opvar order.
    /// Empty strings for params with a null name pointer (shouldn't happen in
    /// well-formed .osdi binaries).
    pub param_names:          Vec<String>,
    // ── fixed raw-node buffer layout; topology is selected during setup ─────
    /// Identity mapping written before setup; replaced by the active topology.
    pub node_map:             Vec<i32>,
    /// slot_to_out[slot_idx] → output index, -1 for phantom slots.
    pub slot_to_out:          Vec<i32>,
    /// Scratch slots: every raw node plus a private ground slot.
    pub num_slots:             usize,
    /// Terminals plus every raw internal and auxiliary node.
    pub num_all_nodes:         usize,
    /// Number of ABI state slots. OpenVAF uses these for voltage limiting.
    pub num_states:            usize,
}
unsafe impl Send for LoadedOsdi {}
unsafe impl Sync for LoadedOsdi {}

/// Metadata returned to C++ and then to Python.
#[repr(C)]
pub struct ModelMetadata {
    pub model_id:      u32,
    pub num_pins:      usize,   // = num_terminals (external pins only)
    pub num_nodes:     usize,   // = num_terminals + num_non_collapsed_internal
    pub num_params:    usize,
    pub num_states:    usize,
    pub osdi_version:  u32,
    pub success:       bool,
}

lazy_static::lazy_static! {
    static ref OSDI_REGISTRY: RwLock<HashMap<u32, LoadedOsdi>> =
        RwLock::new(HashMap::new());
    static ref NEXT_MODEL_ID: RwLock<u32> = RwLock::new(1);
}

thread_local! {
    static LAST_OSDI_ERROR: RefCell<String> = RefCell::new(String::new());
}

fn set_last_error(msg: String) {
    eprintln!("{msg}");
    LAST_OSDI_ERROR.with(|e| *e.borrow_mut() = msg);
}

#[no_mangle]
pub extern "C" fn get_last_osdi_error(buf: *mut u8, buf_len: usize) -> usize {
    LAST_OSDI_ERROR.with(|e| {
        let msg = e.borrow();
        let bytes = msg.as_bytes();
        let copy_len = bytes.len().min(buf_len);
        if copy_len > 0 && !buf.is_null() {
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf, copy_len); }
        }
        bytes.len()
    })
}

// ─────────────────────────────────────────────────────────────────────────────
// 6. PHASE 1: LOADING
// ─────────────────────────────────────────────────────────────────────────────

fn fail() -> ModelMetadata {
    ModelMetadata {
        model_id: 0, num_pins: 0, num_nodes: 0, num_params: 0,
        num_states: 0, osdi_version: 0, success: false,
    }
}

#[no_mangle]
pub extern "C" fn load_osdi_library(path_ptr: *const c_char, version: u32) -> ModelMetadata {
    load_osdi_library_at_temperature(path_ptr, version, 300.0)
}

/// Register an immutable setup temperature in kelvin for this model id.
/// Both cached-handle and uncached evaluation use this configuration.
#[no_mangle]
pub extern "C" fn load_osdi_library_at_temperature(
    path_ptr: *const c_char, version: u32, temperature: f64,
) -> ModelMetadata {
    load_osdi_library_with_analysis(path_ptr, version, temperature, 1)
}

/// Analysis mode: 0 = DC, 1 = AC, 2 = transient. Immutable per registration.
#[no_mangle]
pub extern "C" fn load_osdi_library_with_analysis(
    path_ptr: *const c_char, version: u32, temperature: f64, analysis: u32,
) -> ModelMetadata {
    load_osdi_library_with_simparams(
        path_ptr, version, temperature, analysis,
        std::ptr::null(), std::ptr::null(), 0,
    )
}

/// Numeric simulator settings are copied and immutable for this registration.
/// Caller-provided names must be valid NUL-terminated strings for this call.
#[no_mangle]
pub extern "C" fn load_osdi_library_with_simparams(
    path_ptr: *const c_char, version: u32, temperature: f64, analysis: u32,
    names: *const *const c_char, values: *const f64, count: usize,
) -> ModelMetadata {
    load_selected(path_ptr, version, temperature, analysis, names, values, count, if version == 4 { abi::Adapter::Legacy04 } else { abi::Adapter::Current }, 0)
}

/// The caller checks approved manifest/artifact hashes before asserting this tag.
/// The tag selects an adapter; size is a necessary check, never an identity proof.
#[no_mangle]
pub extern "C" fn bosdi_load_osdi_current(
    path_ptr: *const c_char, abi_tag: *const c_char, descriptor_index: usize,
    temperature: f64, analysis: u32, names: *const *const c_char,
    values: *const f64, count: usize,
) -> ModelMetadata {
    if abi_tag.is_null() || unsafe { CStr::from_ptr(abi_tag) }.to_bytes() != abi::CURRENT_TAG.as_bytes() {
        set_last_error("OSDI: unsupported artifact ABI tag".into());
        return fail();
    }
    load_selected(path_ptr, 5, temperature, analysis, names, values, count, abi::Adapter::Current, descriptor_index)
}

fn load_selected(
    path_ptr: *const c_char, version: u32, temperature: f64, analysis: u32,
    names: *const *const c_char, values: *const f64, count: usize,
    adapter: abi::Adapter, descriptor_index: usize,
) -> ModelMetadata {
    let current = matches!(adapter, abi::Adapter::Current | abi::Adapter::CurrentTemporal);
    let temporal = adapter == abi::Adapter::CurrentTemporal;
    if path_ptr.is_null() {
        set_last_error("OSDI: missing library path".into());
        return fail();
    }
    if count > 0 && (names.is_null() || values.is_null()) {
        set_last_error("OSDI: missing simulator parameter arrays".into());
        return fail();
    }
    let mut simparam_names = Vec::with_capacity(count);
    let mut simparam_values = Vec::with_capacity(count);
    for i in 0..count {
        let name = unsafe { *names.add(i) };
        let value = unsafe { *values.add(i) };
        if name.is_null() || !value.is_finite() {
            set_last_error("OSDI: invalid simulator parameter".into());
            return fail();
        }
        let name = unsafe { CStr::from_ptr(name) };
        if name.to_bytes().is_empty() || simparam_names.iter().any(|n: &CString| n.as_c_str() == name) {
            set_last_error("OSDI: empty or duplicate simulator parameter name".into());
            return fail();
        }
        simparam_names.push(name.to_owned());
        simparam_values.push(value);
    }
    if analysis > 2 {
        set_last_error("OSDI: unknown analysis mode".into());
        return fail();
    }
    if !temperature.is_finite() || temperature <= 0.0 {
        set_last_error("OSDI: temperature must be finite and positive (kelvin)".into());
        return fail();
    }
    let ver = match OsdiVersion::from_u32(version) {
        Some(v) => v,
        None    => { set_last_error(format!("OSDI: unknown version {version}")); return fail(); }
    };
    let layout = match AbiLayout::for_version(ver) {
        Some(l) => l,
        None    => { set_last_error(format!("OSDI: version {:?} not yet implemented", ver)); return fail(); }
    };

    let path = unsafe {
        assert!(!path_ptr.is_null());
        match CStr::from_ptr(path_ptr).to_str() {
            Ok(s) => s,
            Err(_) => { set_last_error("OSDI: path is not valid UTF-8".into()); return fail(); }
        }
    };

    let lib = match unsafe { Library::new(path) } {
        Ok(l)  => l,
        Err(e) => {
            set_last_error(format!("OSDI load error for '{path}': {e}"));
            return fail();
        }
    };

    macro_rules! sym {
        ($lib:expr, $name:expr, $ty:ty) => {{
            let s: Symbol<$ty> = match unsafe { $lib.get($name) } {
                Ok(s)  => s,
                Err(e) => {
                    set_last_error(format!("OSDI missing '{}': {e}",
                              std::str::from_utf8($name).unwrap_or("?")));
                    return fail();
                }
            };
            *s
        }};
    }

    // Validate before interpreting any descriptor memory. A caller-selected
    // version must agree with the binary even when the consumed prefix matches.
    let major_ptr = sym!(lib, b"OSDI_VERSION_MAJOR", *const u32);
    let minor_ptr = sym!(lib, b"OSDI_VERSION_MINOR", *const u32);
    let (major, minor) = unsafe { (*major_ptr, *minor_ptr) };
    if major != 0 || minor != version {
        set_last_error(format!(
            "OSDI: binary exports ABI {major}.{minor}, requested 0.{version}"
        ));
        return fail();
    }

    // Validate the exported stride before touching even descriptor zero.
    let stride_ptr = sym!(lib, b"OSDI_DESCRIPTOR_SIZE", *const u32);
    let stride = unsafe { *stride_ptr } as usize;
    if !adapter.accepts(stride) {
        set_last_error(format!("OSDI: incompatible descriptor size {stride} for selected adapter (current={current})"));
        return fail();
    }
    let descriptors_ptr = sym!(lib, b"OSDI_NUM_DESCRIPTORS", *const u32);
    let descriptors = unsafe { *descriptors_ptr } as usize;
    if descriptor_index >= descriptors || descriptors.checked_mul(stride).is_none_or(|n| n > isize::MAX as usize) {
        set_last_error("OSDI: descriptor index out of range".into());
        return fail();
    }

    // ── read descriptor metadata ──────────────────────────────────────────────
    let desc: *const u8 = {
        let desc_sym: Symbol<*const u8> =
            match unsafe { lib.get(layout.descriptor_symbol) } {
                Ok(s)  => s,
                Err(e) => { set_last_error(format!("OSDI missing descriptor symbol: {e}")); return fail(); }
            };
        *desc_sym
    };

    let desc = unsafe { desc.add(descriptor_index * stride) };
    let num_nodes      = unsafe { read_u32(desc, layout.desc_num_nodes) };
    let num_terminals  = unsafe { read_u32(desc, layout.desc_num_terminals) };
    let num_params     = unsafe { read_u32(desc, layout.desc_num_params) };
    let node_map_off   = unsafe { read_u32(desc, layout.desc_node_mapping_off) } as usize;
    let num_states     = unsafe { read_u32(desc, layout.desc_num_states) };
    let instance_size  = unsafe { read_u32(desc, layout.desc_instance_size) } as usize;
    let model_size     = unsafe { read_u32(desc, layout.desc_model_size) } as usize;
    let model_size = model_size.max(1);
    let (delays, delay_error) = if ver == OsdiVersion::V05 {
        unsafe { delay_runtime::read_metadata(desc, num_nodes, num_terminals, instance_size) }
    } else { (Vec::new(), None) };

    let d = desc.cast::<abi::Descriptor>();
    let span = |off: u32, n: usize, width: usize| (off as usize) <= instance_size
        && n <= (instance_size - off as usize) / width;
    if num_nodes == 0 || num_terminals > num_nodes || instance_size == 0
        || !span(node_map_off as u32, num_nodes as usize, 4)
        || node_map_off % std::mem::align_of::<u32>() != 0
        || (num_params > 0 && unsafe { (*d).param_opvar.is_null() })
        || (unsafe { (*d).num_jacobian_entries } > 0 && unsafe { (*d).jacobian_entries.is_null() })
        || (unsafe { (*d).num_collapsible } > 0 && (unsafe { (*d).collapsible.is_null() }
            || !span(unsafe { (*d).collapsed_offset }, unsafe { (*d).num_collapsible } as usize, 1))) {
        set_last_error("OSDI: invalid descriptor storage ranges".into()); return fail();
    }
    if current && (num_states != 0 || unsafe { (*d).module_flags } & !(if temporal { abi::MODULE_FLAGS } else { abi::MODULEFLAG_ABSTIME | abi::MODULEFLAG_COMPACT }) != 0
        || (!temporal && unsafe { (*d).bound_step_offset } != u32::MAX)
        || (!temporal && unsafe { (*d).transition_count } != 0)
        || (!temporal && unsafe { (*d).discontinuity_offset } != u32::MAX)) {
        set_last_error("OSDI: unsupported hidden state, events, transitions, discontinuity or model step request".into());
        return fail();
    }
    let temporal = if temporal {
        match unsafe { temporal_runtime::Metadata::read(&*d) } {
            Ok(v) => Some(v),
            Err(e) => { set_last_error(format!("OSDI: {e}")); return fail(); }
        }
    } else { None };
    let coordinates = if current {
        match unsafe { metadata::read(&lib, &*d) } {
            Ok(v) => v,
            Err(e) => { set_last_error(format!("OSDI: {e}")); return fail(); }
        }
    } else { Vec::new() };

    let num_resist_jac = unsafe { read_u32(desc, layout.desc_num_resist_jac) };
    let num_react_jac  = unsafe { read_u32(desc, layout.desc_num_react_jac) };

    // ── function pointers present in descriptor (filled by dynamic linker) ───
    let load_residual: LoadResidualFn =
        match unsafe { read_fn(desc, layout.desc_fn_load_resid) } {
            Some(f) => f,
            None    => { eprintln!("OSDI: load_residual_resist fn is null"); return fail(); }
        };
    let write_jacobian: WriteJacobianFn =
        match unsafe { read_fn(desc, layout.desc_fn_write_jac_resist) } {
            Some(f) => f,
            None    => { eprintln!("OSDI: write_jacobian_array_resist fn is null"); return fail(); }
        };
    let load_residual_react: Option<LoadResidualFn> =
        unsafe { read_fn(desc, layout.desc_fn_load_resid_react) };
    let write_jacobian_react: Option<WriteJacobianFn> =
        unsafe { read_fn(desc, layout.desc_fn_write_jac_react) };

    // ── param_opvar: cache flags using the target C record layout ─────────────
    let param_opvar_ptr = unsafe {
        let ptr_val = (desc.add(layout.desc_param_opvar) as *const usize).read_unaligned();
        ptr_val as *const u8
    };
    let param_flags: Vec<u32> = (0..num_params as usize).map(|i| {
        unsafe { read_u32(param_opvar_ptr.add(i * std::mem::size_of::<OsdiParamOpvar>()), std::mem::offset_of!(OsdiParamOpvar, flags)) }
    }).collect();
    let param_lens: Vec<usize> = (0..num_params as usize).map(|i| unsafe {
        read_u32(param_opvar_ptr.add(i * std::mem::size_of::<OsdiParamOpvar>()), std::mem::offset_of!(OsdiParamOpvar, len)) as usize
    }).collect();
    // OSDI uses len=0 for scalars; positive len denotes array storage.
    if param_lens.iter().try_fold(0usize, |n, &len| n.checked_add(len.max(1)))
        .is_none_or(|n| n > isize::MAX as usize / 8) {
        set_last_error("parameter element count overflow".into()); return fail();
    }
    // Also cache the canonical (alias 0) parameter name for each OSDI param.
    // OsdiParamOpvar.name is a char** at offset +0; name[0] is the canonical name.
    let param_names: Vec<String> = (0..num_params as usize).map(|i| unsafe {
        let name_pp = (param_opvar_ptr.add(i * std::mem::size_of::<OsdiParamOpvar>()) as *const *const *const c_char).read_unaligned();
        if name_pp.is_null() { return String::new(); }
        let name_p = *name_pp;
        if name_p.is_null() { return String::new(); }
        CStr::from_ptr(name_p).to_string_lossy().into_owned()
    }).collect();

    // ── jacobian entry pairs: route write_jacobian output to terminal pairs ───
    let num_jac_entries = unsafe { read_u32(desc, layout.desc_num_jac_entries) };
    let jac_entries_ptr = unsafe {
        let ptr_val = (desc.add(layout.desc_jac_entries) as *const usize).read_unaligned();
        ptr_val as *const u8
    };
    let mut jacobian_flags = Vec::new();
    let mut resist_jac_pairs: Vec<(u32, u32)> = Vec::new();
    let mut react_jac_pairs:  Vec<(u32, u32)> = Vec::new();
    // OsdiJacobianEntry (16 bytes), per the OSDI 0.4 header:
    //     {OsdiNodePair nodes; uint32_t react_ptr_off; uint32_t flags}
    // Flag bits: _CONST entries carry a pre-computed contribution loaded by
    // load_jacobian_{resist,react}; the non-_CONST RESIST / REACT bits mark
    // entries written per-iteration by write_jacobian_array_{resist,react}.
    // Our scatter reads from the write_jacobian_array outputs, so we index
    // only by the variable (non-_CONST) bits — those counts match the
    // descriptor's num_resistive_jacobian_entries / num_reactive_jacobian_entries.
    // Entries can be dual-flagged (both RESIST and REACT set).
    for i in 0..num_jac_entries as usize {
        let node_1 = unsafe { read_u32(jac_entries_ptr.add(i * 16), 0) };
        let node_2 = unsafe { read_u32(jac_entries_ptr.add(i * 16), 4) };
        let flags  = unsafe { read_u32(jac_entries_ptr.add(i * 16), 12) };
        if node_1 >= num_nodes || node_2 >= num_nodes || flags & !abi::JACOBIAN_FLAGS != 0 {
            set_last_error("OSDI: invalid Jacobian entry".into()); return fail();
        }
        jacobian_flags.push(flags);
        if flags & abi::JACOBIAN_ENTRY_RESIST != 0 {
            resist_jac_pairs.push((node_1, node_2));
        }
        if flags & abi::JACOBIAN_ENTRY_REACT != 0 {
            react_jac_pairs.push((node_1, node_2));
        }
    }
    // Current producer counts must be exact. The deliberately selected legacy
    // adapter preserves its historical raw-array projection: shipped legacy
    // artifacts may count additional writer slots without structural flags.
    if current && (resist_jac_pairs.len() != num_resist_jac as usize || react_jac_pairs.len() != num_react_jac as usize) {
        set_last_error("OSDI: Jacobian entry counts disagree".into()); return fail();
    }

    // ── collapsible node pairs ────────────────────────────────────────────────
    // OsdiCollapsibleNode: {node_1: u32, node_2: u32} = 8 bytes.
    // When the coupling element between node_1 and node_2 is zero, the simulator
    // collapses them to the same MNA row only if setup_instance marks the
    // corresponding collapsed flag. Preserve all candidates for per-instance setup.
    let num_collapsible = unsafe { read_u32(desc, layout.desc_num_collapsible) };
    let collapsible_pairs: Vec<(u32, u32)> = if num_collapsible > 0 {
        let coll_ptr = unsafe {
            let ptr_val = (desc.add(layout.desc_collapsible) as *const usize).read_unaligned();
            ptr_val as *const u8
        };
        (0..num_collapsible as usize).map(|i| {
            let n1 = unsafe { read_u32(coll_ptr.add(i * 8), 0) };
            let n2 = unsafe { read_u32(coll_ptr.add(i * 8), 4) };
            (n1, n2)
        }).collect()
    } else {
        Vec::new()
    };

    if collapsible_pairs.iter().any(|&(a, b)|
        (a != u32::MAX && a >= num_nodes) || (b != u32::MAX && b >= num_nodes)) {
        set_last_error("OSDI: invalid collapsible node reference".into()); return fail();
    }
    if current {
        if let Some(message) = &delay_error { set_last_error(format!("OSDI: {message}")); return fail(); }
    }

    // Retain raw node slots: collapse depends on instance parameters, while
    // JAX batch shapes must remain identical for every instance of a module.
    // The extra private slot is global ground. OSDI load_residual() indexes
    // its destination with node_map entries, so UINT32_MAX/-1 cannot be put
    // into the runtime map (that would write outside the scratch buffer).
    let num_all_nodes = num_nodes as usize;
    let num_slots = num_all_nodes + 1;
    let node_map: Vec<i32> = (0..num_nodes as i32).collect();
    let mut slot_to_out = node_map.clone();
    slot_to_out.push(-1);
    let resistive_mask: Vec<bool> = {
        let mut mask = vec![false; num_all_nodes];
        for &(n1, _) in &resist_jac_pairs {
            if (n1 as usize) < mask.len() { mask[n1 as usize] = true; }
        }
        // Collapsed slots receive voltage-equality equations below, so they
        // must not also receive the reactive-only diagonal regularisation.
        for &(n1, n2) in &collapsible_pairs {
            for n in [n1, n2] {
                if (n as usize) < mask.len() { mask[n as usize] = true; }
            }
        }
        mask
    };

    // ── access and given_flag function pointers ───────────────────────────────
    let access: AccessFn = match unsafe { read_fn(desc, layout.desc_fn_access) } {
        Some(f) => f,
        None    => { eprintln!("OSDI: access fn is null"); return fail(); }
    };
    unsafe extern "C" fn noop_given_model(_: *mut c_void, _: u32) -> u32 { 0 }
    unsafe extern "C" fn noop_given_inst(_: *mut c_void, _: u32) -> u32 { 0 }
    let given_flag_model: GivenFlagModelFn =
        unsafe { read_fn(desc, layout.desc_fn_given_flag_model) }
            .unwrap_or(noop_given_model);
    let given_flag_inst: GivenFlagInstFn =
        unsafe { read_fn(desc, layout.desc_fn_given_flag_inst) }
            .unwrap_or(noop_given_inst);

    // ── setup_model / setup_instance / eval ─────────────────────────────────
    // Try the descriptor function-pointer slots first (filled by the PE/ELF
    // loader via relocation). Fall back to named symbol lookup — the gdsfactory
    // OpenVAF fork exports these as `fname_0`.
    let setup_model: SetupModelFn = match unsafe { read_fn(desc, layout.desc_fn_setup_model) } {
        Some(f) => f,
        None if current => { set_last_error("OSDI: missing current descriptor setup_model callback".into()); return fail(); }
        None    => sym!(lib, b"setup_model_0", SetupModelFn),
    };
    let setup_instance: SetupInstanceFn = match unsafe { read_fn(desc, layout.desc_fn_setup_instance) } {
        Some(f) => f,
        None if current => { set_last_error("OSDI: missing current descriptor setup_instance callback".into()); return fail(); }
        None    => sym!(lib, b"setup_instance_0", SetupInstanceFn),
    };
    let eval: EvalFn = match unsafe { read_fn(desc, layout.desc_fn_eval) } {
        Some(f) => f,
        None if current => { set_last_error("OSDI: missing current descriptor eval callback".into()); return fail(); }
        None    => sym!(lib, b"eval_0", EvalFn),
    };

    // ── install simulator callbacks if the model exports them ─────────────────
    // `osdi_log` is a BSS function-pointer slot (null by default) that some
    // models call to report missing simulator parameters (e.g. $simparam("gmin")).
    // Without a callback they crash; a no-op is sufficient since we fall back to
    // 0.0 for missing params anyway.
    unsafe {
        if let Ok(sym) = lib.get::<*mut c_void>(b"osdi_log") {
            // *sym is the BSS address cast as *mut c_void; reinterpret as *mut fn ptr.
            let slot = *sym as *mut unsafe extern "C" fn(*mut c_void, *const c_char, u32);
            if !slot.is_null() {
                *slot = if current { current_osdi_log } else { noop_osdi_log };
            }
        }
    }

    // CString allocations remain stable when moved into the registration.
    // OSDI queries only read these immutable tables; each invocation owns its
    // OsdiSimParas struct. Cache the pointer table to avoid hot-path allocation.
    let mut simparam_name_ptrs: Vec<_> = simparam_names.iter()
        .map(|n| n.as_ptr() as *mut i8).collect();
    simparam_name_ptrs.push(std::ptr::null_mut());

    let model_id = {
        let mut id = NEXT_MODEL_ID.write().unwrap();
        let cur = *id;
        *id += 1;
        cur
    };

    OSDI_REGISTRY.write().unwrap().insert(model_id, LoadedOsdi {
        temporal,
        coordinates,
        jacobian_flags,
        current_abi: current,
        delays,
        delay_error,
        _simparam_names: simparam_names,
        simparam_name_ptrs,
        simparam_values,
        temperature,
        analysis,
        _lib: lib,
        layout,
        num_terminals,
        num_nodes,
        num_resist_jac,
        num_react_jac,
        instance_size,
        model_size,
        node_map_off,
        collapsed_off: unsafe { read_u32(desc, std::mem::offset_of!(abi::Descriptor, collapsed_offset)) } as usize,
        setup_model,
        setup_instance,
        eval,
        load_residual,
        write_jacobian,
        load_residual_react,
        write_jacobian_react,
        access,
        given_flag_model,
        given_flag_inst,
        param_flags,
        param_lens,
        resist_jac_pairs,
        react_jac_pairs,
        collapsible_pairs,
        resistive_mask,
        param_names,
        node_map,
        slot_to_out,
        num_slots,
        num_all_nodes,
        num_states: num_states as usize,
    });

    ModelMetadata {
        model_id,
        num_pins:     num_terminals as usize,
        num_nodes:    num_all_nodes,
        num_params:   num_params as usize,
        num_states:   num_states as usize,
        osdi_version: version,
        success:      true,
    }
}

/// Deterministic collapse: fold `collapsible_pairs` into an index map, build
/// the slot→output index array, and report the total distinct-slots count.
/// Called after instance setup with only the pairs selected by its flags.
fn compute_collapse_topology(
    num_nodes: usize,
    num_terminals: usize,
    collapsible_pairs: &[(u32, u32)],
) -> (Vec<i32>, Vec<i32>, usize, usize) {
    let mut nm: Vec<i32> = (0..num_nodes as i32).collect();
    for &(n1, n2) in collapsible_pairs {
        // OSDI uses UINT32_MAX for global ground, including inactive
        // branch-current unknowns. Track ground as -1 while merging; setup
        // remaps it to the valid private ground slot before native evaluation.
        let slot = |node: u32| {
            if node == u32::MAX { Some(-1) }
            else { nm.get(node as usize).copied() }
        };
        let (Some(s1), Some(s2)) = (slot(n1), slot(n2)) else { continue; };
        let merged = s1.min(s2); let higher = s1.max(s2);
        for s in nm.iter_mut() { if *s == higher { *s = merged; } }
    }
    let num_slots = nm.iter().filter(|&&s| s >= 0)
        .map(|&s| s as usize + 1).max().unwrap_or(num_terminals);

    let mut slot_occupied = vec![false; num_slots];
    for &s in &nm { if s >= 0 { slot_occupied[s as usize] = true; } }

    let mut slot_to_out = vec![-1i32; num_slots];
    for t in 0..num_terminals {
        if nm[t] >= 0 { slot_to_out[nm[t] as usize] = t as i32; }
    }
    let mut next_out = num_terminals;
    for slot in 0..num_slots {
        if slot_occupied[slot] && slot_to_out[slot] < 0 {
            slot_to_out[slot] = next_out as i32;
            next_out += 1;
        }
    }
    let num_all_nodes = next_out;

    (nm, slot_to_out, num_slots, num_all_nodes)
}

/// Expected voltage width for an OSDI model; zero for an unknown id.
#[no_mangle]
pub extern "C" fn osdi_model_num_nodes(model_id: u32) -> usize {
    OSDI_REGISTRY.read().unwrap().get(&model_id)
        .map(|m| m.num_all_nodes).unwrap_or(0)
}

// ─────────────────────────────────────────────────────────────────────────────
// 6b. RESISTIVE MASK FFI  (separate from ModelMetadata — Vec<bool> is not repr(C))
// ─────────────────────────────────────────────────────────────────────────────

/// Returns the length of the resistive_mask for model_id (= num_nodes).
/// Returns 0 for unknown model IDs.
#[no_mangle]
pub extern "C" fn get_resistive_mask_len(model_id: u32) -> usize {
    OSDI_REGISTRY.read().unwrap()
        .get(&model_id)
        .map(|m| m.resistive_mask.len())
        .unwrap_or(0)
}

/// Copies resistive_mask[0..n] into out[0..n] as u8 (1 = true, 0 = false).
/// Caller must ensure out points to at least get_resistive_mask_len() bytes.
#[no_mangle]
pub extern "C" fn get_resistive_mask_ffi(model_id: u32, out: *mut u8) {
    if let Some(m) = OSDI_REGISTRY.read().unwrap().get(&model_id) {
        for (i, &b) in m.resistive_mask.iter().enumerate() {
            unsafe { *out.add(i) = b as u8; }
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// 6c. STRUCTURAL INTROSPECTION FFI
// Jacobian and collapsible pairs use (node_1, node_2) in raw OSDI indices
// (0..num_nodes, before collapse). Paired 2-call pattern: len first, then fill.
// ─────────────────────────────────────────────────────────────────────────────

fn copy_pairs(pairs: &[(u32, u32)], out: *mut u32) {
    for (i, &(a, b)) in pairs.iter().enumerate() {
        unsafe {
            *out.add(i * 2) = a;
            *out.add(i * 2 + 1) = b;
        }
    }
}

#[no_mangle]
pub extern "C" fn get_resist_jac_pairs_len(model_id: u32) -> usize {
    OSDI_REGISTRY.read().unwrap().get(&model_id).map(|m| m.resist_jac_pairs.len()).unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn get_resist_jac_pairs_ffi(model_id: u32, out: *mut u32) {
    if let Some(m) = OSDI_REGISTRY.read().unwrap().get(&model_id) {
        copy_pairs(&m.resist_jac_pairs, out);
    }
}

#[no_mangle]
pub extern "C" fn get_react_jac_pairs_len(model_id: u32) -> usize {
    OSDI_REGISTRY.read().unwrap().get(&model_id).map(|m| m.react_jac_pairs.len()).unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn get_react_jac_pairs_ffi(model_id: u32, out: *mut u32) {
    if let Some(m) = OSDI_REGISTRY.read().unwrap().get(&model_id) {
        copy_pairs(&m.react_jac_pairs, out);
    }
}

#[no_mangle]
pub extern "C" fn get_collapsible_pairs_len(model_id: u32) -> usize {
    OSDI_REGISTRY.read().unwrap().get(&model_id).map(|m| m.collapsible_pairs.len()).unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn get_collapsible_pairs_ffi(model_id: u32, out: *mut u32) {
    if let Some(m) = OSDI_REGISTRY.read().unwrap().get(&model_id) {
        copy_pairs(&m.collapsible_pairs, out);
    }
}

/// Get parameter name length (in bytes, excluding NUL) for bounds-checking before get_param_name.
/// Returns 0 if model_id or idx is out of range, or the param has no name.
#[no_mangle]
pub extern "C" fn get_param_name_len(model_id: u32, idx: usize) -> usize {
    OSDI_REGISTRY.read().unwrap().get(&model_id)
        .and_then(|m| m.param_names.get(idx))
        .map(|s| s.len())
        .unwrap_or(0)
}

/// Copy the UTF-8 bytes of the param name into `out` (no NUL terminator).
/// `out` must be at least get_param_name_len bytes.
#[no_mangle]
pub extern "C" fn get_param_name_ffi(model_id: u32, idx: usize, out: *mut u8) {
    if let Some(m) = OSDI_REGISTRY.read().unwrap().get(&model_id) {
        if let Some(s) = m.param_names.get(idx) {
            let bytes = s.as_bytes();
            for (i, &b) in bytes.iter().enumerate() {
                unsafe { *out.add(i) = b; }
            }
        }
    }
}

#[no_mangle]
pub extern "C" fn get_param_flags_len(model_id: u32) -> usize {
    OSDI_REGISTRY.read().unwrap().get(&model_id).map(|m| m.param_flags.len()).unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn get_param_flags_ffi(model_id: u32, out: *mut u32) {
    if let Some(m) = OSDI_REGISTRY.read().unwrap().get(&model_id) {
        for (i, &f) in m.param_flags.iter().enumerate() {
            unsafe { *out.add(i) = f; }
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// 7. PHASE 2: SINGLE-DEVICE EVALUATION
// ─────────────────────────────────────────────────────────────────────────────
//
// OSDI 0.4 evaluation protocol. Per device, the sequence is:
//   1. Write params via access() + given_flag_*()       ─┐
//   2. setup_model()                                      │ setup_device()
//   3. setup_instance()                                   ┘  (once per param change)
//   4. eval()                                            ─┐
//   5. load_residual / write_jacobian (and reactive pair)─┘ eval_device_from_setup()
//                                                            (once per Newton iter)
//
// Splitting lets callers (via the OsdiBatchHandle API) keep a snapshot of
// (model_data, inst_data) after step 3 and re-run steps 4–5 any number of times
// with different voltages — the expensive setup_instance doesn't repeat.

/// Grow-to-fit scratch buffers reused across evaluations by one Rayon worker.
/// `clear() + resize(n, v)` preserves capacity — only the first iter per thread
/// allocates.
#[derive(Default)]
struct EvalScratch {
    /// Opaque model struct (written by setup_model, read by eval).
    model_data: Vec<u8>,
    /// Opaque instance struct (written by setup_instance + eval).
    inst_data: Vec<u8>,
    small: SmallScratch,
}

#[derive(Default)]
struct SmallScratch {
    /// Reused post-setup map; no allocation after worker warmup.
    node_map: Vec<i32>,
    /// num_slots f64s — voltages indexed by post-collapse slot.
    vol_buf: Vec<f64>,
    /// num_slots f64s — written by load_residual / load_residual_react.
    node_buf: Vec<f64>,
    /// num_resist_jac or num_react_jac f64s — written by write_jacobian_*.
    jac_buf: Vec<f64>,
    /// 2 * num_states f64s — prev_state (first half) and next_state (second half)
    /// for stateful models (BSIM3v3/4, etc.).  Both halves are zeroed before each
    /// eval so DC analysis starts from zero charges.
    state_buf: Vec<f64>,
}

thread_local! {
    static SCRATCH: RefCell<EvalScratch> = RefCell::new(EvalScratch::default());
}

/// Phase 1: write params, run setup_model + setup_instance, write node_map
/// into inst_data. After this, (model_data, inst_data) is a valid device
/// instance and can be eval'd any number of times.
///
/// Caller is responsible for sizing: model_data = m.model_size bytes (zeroed),
/// inst_data = m.instance_size bytes (zeroed).
fn setup_device(m: &LoadedOsdi, param: &[f64], model_data: &mut [u8], inst_data: &mut [u8]) {
    if m.param_lens.iter().any(|&n| n != 0) {
        checked_runtime::fail(b"array parameters require length-aware setup");
        return;
    }
    setup_device_seeded(m, param, model_data, inst_data, None, false)
}
fn setup_device_seeded(m: &LoadedOsdi, param: &[f64], model_data: &mut [u8], inst_data: &mut [u8], seed: Option<u32>, strict_parameters: bool) {
    debug_assert_eq!(model_data.len(), m.model_size);
    debug_assert_eq!(inst_data.len(), m.instance_size);

    // Initialise the raw node mapping before model/instance setup.
    for (i, &slot) in m.node_map.iter().enumerate() {
        unsafe {
            *(inst_data.as_mut_ptr().add(m.node_map_off + i * 4) as *mut i32) = slot;
        }
    }

    let model_ptr = model_data.as_mut_ptr() as *mut c_void;
    let inst_ptr  = inst_data.as_mut_ptr() as *mut c_void;

    // Helper: write one param via access() + given_flag_*().
    let write_param = |i: usize, values: &[f64], kind: u32, ty: u32| {
        let val = values[0];
        if val.is_nan()            { return; }  // NaN → Verilog-A default
        if kind == PARA_KIND_OPVAR { return; }  // output-only
        if ty   == PARA_TY_STR     { return; }  // can't map str from f64 array

        let access_flags = if kind == PARA_KIND_MODEL {
            ACCESS_FLAG_SET
        } else {
            ACCESS_FLAG_SET | ACCESS_FLAG_INSTANCE
        };

        let ptr = unsafe { (m.access)(inst_ptr, model_ptr, i as u32, access_flags) };
        if ptr.is_null() {
            if strict_parameters { checked_runtime::fail(b"null OSDI parameter access"); }
            return;
        }
        let (base, size) = if kind == PARA_KIND_MODEL { (model_ptr as usize, model_data.len()) } else { (inst_ptr as usize, inst_data.len()) };
        let width = if ty == PARA_TY_INT { 4 } else { 8 };
        if (ptr as usize).checked_sub(base).and_then(|off| off.checked_add(values.len() * width)).is_none_or(|end| end > size)
            || ptr as usize % width != 0 {
            checked_runtime::fail(b"OSDI parameter access outside storage");
            return;
        }

        unsafe {
            if ty == PARA_TY_INT {
                *(ptr as *mut i32) = val as i32;
            } else {
                std::ptr::copy_nonoverlapping(values.as_ptr(), ptr as *mut f64, values.len());
            }
        }

        if kind == PARA_KIND_MODEL {
            unsafe { (m.given_flag_model)(model_ptr, i as u32); }
        } else {
            unsafe { (m.given_flag_inst)(inst_ptr, i as u32); }
        }
    };

    // Pass 1: model params
    for (i, values) in parameter_runtime::rows(m, param) {
        let flags = m.param_flags[i];
        let kind = flags & PARA_KIND_MASK;
        if kind != PARA_KIND_MODEL { continue; }
        write_param(i, values, kind, flags & PARA_TY_MASK);
    }

    // Setup functions may call $simparam just like eval(). Supply a valid
    // immutable, null-terminated settings table rather than a null struct pointer.
    let mut sim_paras = OsdiSimParas {
        names: m.simparam_name_ptrs.as_ptr() as *mut *mut i8,
        vals: m.simparam_values.as_ptr() as *mut f64,
        names_str: std::ptr::null_mut(),
        vals_str: std::ptr::null_mut(),
    };
    checked_runtime::phase(-5);
    let mut init1 = OsdiInitInfo::default();
    unsafe {
        (m.setup_model)(std::ptr::null_mut(), model_ptr, &mut sim_paras, &mut init1);
    }

    let failed = checked_runtime::setup_failed(&init1);
    if m.current_abi && !init1.errors.is_null() { unsafe { free(init1.errors.cast()); } }
    if failed { return; }

    // Pass 2: instance params (after setup_model, before setup_instance)
    for (i, values) in parameter_runtime::rows(m, param) {
        let flags = m.param_flags[i];
        let kind = flags & PARA_KIND_MASK;
        if kind != PARA_KIND_INST { continue; }
        write_param(i, values, kind, flags & PARA_TY_MASK);
    }

    let mut init2 = OsdiInitInfo { flags: u32::from(seed.is_some()), entity_seed: seed.unwrap_or(0), ..Default::default() };
    unsafe {
        (m.setup_instance)(
            std::ptr::null_mut(), inst_ptr, model_ptr,
            m.temperature, m.num_terminals, &mut sim_paras, &mut init2,
        );
    }
    let failed = checked_runtime::setup_failed(&init2);
    if m.current_abi && !init2.errors.is_null() { unsafe { free(init2.errors.cast()); } }
    if failed { return; }
    let active_pairs: Vec<_> = m.collapsible_pairs.iter().enumerate()
        .filter_map(|(i, &pair)| {
            let collapsed = inst_data[m.collapsed_off + i] != 0;
            collapsed.then_some(pair)
        }).collect();
    let (node_map, _, _, _) = compute_collapse_topology(
        m.num_nodes as usize, m.num_terminals as usize, &active_pairs,
    );
    for (i, &slot) in node_map.iter().enumerate() {
        unsafe {
            *(inst_data.as_mut_ptr().add(m.node_map_off + i * 4) as *mut i32) =
                if slot < 0 { m.num_all_nodes as i32 } else { slot };
        }
    }
}

fn evaluation_flags(m: &LoadedOsdi, residual_only: bool) -> u32 {
    let (analysis, options, _) = checked_runtime::context(m.analysis);
    let mut flags = match analysis {
        0 => 2048 | 32768, // ANALYSIS_DC | ANALYSIS_STATIC
        1 => 4096 | if options & checked_runtime::AC_WITHOUT_STATIC == 0 { 32768 } else { 0 }, // opt-in exact AC flags
        _ => 8192,         // ANALYSIS_TRAN
    };
    if m.num_resist_jac > 0 || options & 2 != 0 {
        flags |= m.layout.flag_calc_resist_residual;
        if !residual_only {
            flags |= m.layout.flag_calc_resist_jacobian;
        }
    }
    if (m.num_react_jac > 0 && analysis != 0) || options & 1 != 0 {
        flags |= m.layout.flag_calc_react_residual;
        // OpenVAF uses this flag to select idt's integration equation. Keep
        // it set for residual-only calls too, or line searches see a different
        // equation from the full Newton stamp. Skip array extraction below.
        flags |= m.layout.flag_calc_react_jacobian;
    }

    flags | temporal_runtime::event_flags()
}

/// Phase 2: given an already-set-up (model_data, inst_data), set voltages,
/// call eval(), and extract outputs. May mutate inst_data (OSDI models write
/// op-vars during eval) — callers that reuse setup state across iterations
/// should snapshot inst_data before the first eval and restore before each
/// subsequent eval.
fn eval_device_from_setup(
    m: &LoadedOsdi,
    model_data: &mut [u8],
    inst_data: &mut [u8],
    vol: &[f64],
    cur: &mut [f64],
    cond: &mut [f64],
    chg: &mut [f64],
    cap: &mut [f64],
    residual_only: bool,
    sparse: bool,
    scratch: &mut SmallScratch,
    plan: Option<&handle_runtime::LanePlan>,
    direct_input: bool,
) {
    eval_device_observed::<false>(
        m,
        model_data,
        inst_data,
        vol,
        cur,
        cond,
        chg,
        cap,
        residual_only,
        sparse,
        scratch,
        plan,
        direct_input,
    );
}

fn eval_device_observed<const OBSERVE: bool>(
    m: &LoadedOsdi,
    model_data: &mut [u8],
    inst_data: &mut [u8],
    vol: &[f64],
    cur: &mut [f64],
    cond: &mut [f64],
    chg: &mut [f64],
    cap: &mut [f64],
    residual_only: bool,
    sparse: bool,
    scratch: &mut SmallScratch,
    plan: Option<&handle_runtime::LanePlan>,
    direct_input: bool,
) -> observation::Work {
    let mut work = observation::Work::default();
    let num_slots = m.num_slots;
    let num_all_nodes = m.num_all_nodes;
    let node_map = if let Some(plan) = plan {
        &plan.node_map
    } else {
        scratch.node_map.clear();
        scratch.node_map.extend((0..num_all_nodes).map(|i| unsafe {
            (inst_data.as_ptr().add(m.node_map_off + i * 4) as *const i32).read_unaligned()
        }));
        &scratch.node_map
    };

    let flags = evaluation_flags(m, residual_only);
    let (analysis, options, abstime) = checked_runtime::context(m.analysis);

    // Qualified providers read prev_solve without modifying it. With no
    // private-ground references, raw input storage is already slot-indexed.
    let voltage_ptr = if direct_input && plan.is_some_and(|p| p.direct_voltage) {
        vol.as_ptr() as *mut f64
    } else {
        scratch.vol_buf.clear();
        scratch.vol_buf.resize(num_slots, 0.0);
        for slot in 0..num_slots {
            let out_idx = m.slot_to_out[slot];
            if out_idx >= 0 && (out_idx as usize) < vol.len() {
                scratch.vol_buf[slot] = vol[out_idx as usize];
            }
        }
        scratch.vol_buf.as_mut_ptr()
    };

    let model_ptr = model_data.as_mut_ptr() as *mut c_void;
    let inst_ptr = inst_data.as_mut_ptr() as *mut c_void;

    let sim_paras = OsdiSimParas {
        names: m.simparam_name_ptrs.as_ptr() as *mut *mut i8,
        vals: m.simparam_values.as_ptr() as *mut f64,
        names_str: std::ptr::null_mut(),
        vals_str: std::ptr::null_mut(),
    };

    // Provide valid ABI state pointers. ENABLE_LIM is disabled, so OpenVAF
    // voltage-limiting slots do not participate in F/Q evaluation. Physical
    // charges and integration unknowns are carried by the DAE, not these slots.
    // Generic binaries with history-dependent state still require a separate
    // state lifecycle; the high-level API rejects them unless explicitly opted in.
    let (prev_state_ptr, next_state_ptr) = if m.num_states > 0 {
        scratch.state_buf.clear();
        scratch.state_buf.resize(2 * m.num_states as usize, 0.0);
        let mid = m.num_states as usize;
        (
            scratch.state_buf[..mid].as_mut_ptr(),
            scratch.state_buf[mid..].as_mut_ptr(),
        )
    } else {
        (std::ptr::null_mut(), std::ptr::null_mut())
    };

    let mut sim_info = OsdiSimInfo {
        paras: sim_paras,
        abstime,
        prev_solve: voltage_ptr,
        prev_state: prev_state_ptr,
        next_state: next_state_ptr,
        flags,
        dt: temporal_runtime::interval(),
    };
    checked_runtime::phase(-6);
    if OBSERVE {
        work.eval_calls += 1;
    }
    let eval_status = unsafe {
        (m.eval)(
            std::ptr::null_mut(),
            inst_ptr,
            model_ptr,
            &mut sim_info as *mut _ as *mut c_void,
        )
    };
    if checked_runtime::eval_failed(eval_status) {
        return work;
    }

    // Resistive extraction
    if m.num_resist_jac > 0 || options & 2 != 0 {
        if cur.len() == num_slots {
            if OBSERVE {
                work.resist_residual_calls += 1;
            }
            unsafe {
                (m.load_residual)(inst_ptr, model_ptr, cur.as_mut_ptr());
            }
        } else {
            scratch.node_buf.clear();
            scratch.node_buf.resize(num_slots, 0.0);
            if OBSERVE {
                work.resist_residual_calls += 1;
            }
            unsafe {
                (m.load_residual)(inst_ptr, model_ptr, scratch.node_buf.as_mut_ptr());
            }
            for slot in 0..num_slots {
                let out = m.slot_to_out[slot];
                if out >= 0 {
                    cur[out as usize] = scratch.node_buf[slot];
                }
            }
        }

        if !residual_only {
            if sparse {
                if OBSERVE {
                    work.resist_jacobian_calls += 1;
                }
                unsafe {
                    (m.write_jacobian)(inst_ptr, model_ptr, cond.as_mut_ptr());
                }
            } else {
                scratch.jac_buf.clear();
                scratch.jac_buf.resize(m.num_resist_jac as usize, 0.0);
                if OBSERVE {
                    work.resist_jacobian_calls += 1;
                }
                unsafe {
                    (m.write_jacobian)(inst_ptr, model_ptr, scratch.jac_buf.as_mut_ptr());
                }
                if let Some(plan) = plan {
                    for (idx, target) in plan.resist_targets.iter().enumerate() {
                        if let Some(target) = target {
                            cond[*target] += scratch.jac_buf[idx];
                        }
                    }
                } else {
                    for (idx, &(n1, n2)) in m.resist_jac_pairs.iter().enumerate() {
                        let s1 = node_map.get(n1 as usize).copied().unwrap_or(-1);
                        let s2 = node_map.get(n2 as usize).copied().unwrap_or(-1);
                        if s1 >= 0 && s2 >= 0 {
                            let o1 = m.slot_to_out[s1 as usize];
                            let o2 = m.slot_to_out[s2 as usize];
                            if o1 >= 0 && o2 >= 0 {
                                cond[o1 as usize * num_all_nodes + o2 as usize] +=
                                    scratch.jac_buf[idx];
                            }
                        }
                    }
                }
            }
        }
    }

    // Reactive extraction
    if (m.num_react_jac > 0 && analysis != 0) || options & 1 != 0 {
        if let Some(lr) = m.load_residual_react {
            if chg.len() == num_slots {
                if OBSERVE {
                    work.react_residual_calls += 1;
                }
                unsafe {
                    lr(inst_ptr, model_ptr, chg.as_mut_ptr());
                }
            } else {
                scratch.node_buf.clear();
                scratch.node_buf.resize(num_slots, 0.0);
                if OBSERVE {
                    work.react_residual_calls += 1;
                }
                unsafe {
                    lr(inst_ptr, model_ptr, scratch.node_buf.as_mut_ptr());
                }
                for slot in 0..num_slots {
                    let out = m.slot_to_out[slot];
                    if out >= 0 {
                        chg[out as usize] = scratch.node_buf[slot];
                    }
                }
            }
        }
        if !residual_only {
            if let Some(wj) = m.write_jacobian_react {
                if sparse {
                    if OBSERVE {
                        work.react_jacobian_calls += 1;
                    }
                    unsafe {
                        wj(inst_ptr, model_ptr, cap.as_mut_ptr());
                    }
                } else {
                    scratch.jac_buf.clear();
                    scratch.jac_buf.resize(m.num_react_jac as usize, 0.0);
                    if OBSERVE {
                        work.react_jacobian_calls += 1;
                    }
                    unsafe {
                        wj(inst_ptr, model_ptr, scratch.jac_buf.as_mut_ptr());
                    }
                    if let Some(plan) = plan {
                        for (idx, target) in plan.react_targets.iter().enumerate() {
                            if let Some(target) = target {
                                cap[*target] += scratch.jac_buf[idx];
                            }
                        }
                    } else {
                        for (idx, &(n1, n2)) in m.react_jac_pairs.iter().enumerate() {
                            let s1 = node_map.get(n1 as usize).copied().unwrap_or(-1);
                            let s2 = node_map.get(n2 as usize).copied().unwrap_or(-1);
                            if s1 >= 0 && s2 >= 0 {
                                let o1 = m.slot_to_out[s1 as usize];
                                let o2 = m.slot_to_out[s2 as usize];
                                if o1 >= 0 && o2 >= 0 {
                                    cap[o1 as usize * num_all_nodes + o2 as usize] +=
                                        scratch.jac_buf[idx];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    // Keep a fixed raw-node shape even when setup merges nodes. Unused raw
    // slots carry equality equations; physical KCL/charge stamps go to the
    // surviving node. These constraints also cover residual-only evaluation.
    for (node, &survivor) in node_map.iter().enumerate() {
        if survivor as usize == num_all_nodes {
            cur[node] = vol[node];
            chg[node] = 0.0;
            if !residual_only && !sparse {
                cond[node * num_all_nodes + node] = 1.0;
            }
        } else if survivor as usize != node {
            let survivor = survivor as usize;
            cur[node] = vol[node] - vol[survivor];
            chg[node] = 0.0;
            if !residual_only && !sparse {
                cond[node * num_all_nodes + node] = 1.0;
                cond[node * num_all_nodes + survivor] = -1.0;
            }
        }
    }
    work
}

/// Stateless eval: re-run setup every call using thread-local scratch.
/// Used by the legacy `batched_osdi_eval_ffi` / `batched_osdi_residual_eval_ffi`
/// paths. For Newton inner loops where params are fixed, prefer the handle API
/// which runs setup once and reuses.
fn eval_one_device(
    m: &LoadedOsdi,
    vol: &[f64],
    param: &[f64],
    cur: &mut [f64],
    cond: &mut [f64],
    chg: &mut [f64],
    cap: &mut [f64],
    residual_only: bool,
) {
    SCRATCH.with(|s| {
        let mut scratch = s.borrow_mut();
        scratch.model_data.clear();
        scratch.model_data.resize(m.model_size, 0);
        scratch.inst_data.clear();
        scratch.inst_data.resize(m.instance_size, 0);

        let EvalScratch { model_data, inst_data, small } = &mut *scratch;
        setup_device(m, param, model_data, inst_data);
        eval_device_from_setup(
            m, model_data, inst_data, vol, cur, cond, chg, cap, residual_only, false, small, None, false,
        );
    });
}

// ─────────────────────────────────────────────────────────────────────────────
// 8. PHASE 2: BATCHED FFI ENTRY POINT (called from C++ XLA handler)
// ─────────────────────────────────────────────────────────────────────────────

#[no_mangle]
pub extern "C" fn batched_osdi_eval_ffi(
    model_id:         u32,
    num_devices:      usize,
    num_pins:         usize,   // = num_nodes (terminals + internal); Python passes meta.num_nodes
    num_params:       usize,
    num_states:       usize,
    voltages_ptr:     *const f64,
    params_ptr:       *const f64,
    _old_state_ptr:   *const f64,
    currents_ptr:     *mut f64,
    conductances_ptr: *mut f64,
    charges_ptr:      *mut f64,
    capacitances_ptr: *mut f64,
    new_state_ptr:    *mut f64,
) {
    let registry = OSDI_REGISTRY.read().unwrap();
    let m = registry.get(&model_id).expect("Unknown OSDI model ID");
    if m.temporal.is_some() { set_last_error("OSDI: temporal registration requires ABI 2".into()); return; }
    if m.param_lens.iter().any(|&n| n != 0) {
        set_last_error("OSDI: array parameters require length-aware checked setup".into());
        return;
    }

    // jac_size always matches Python's allocation: num_pins^2.
    let jac_size = num_pins * num_pins;

    let voltages = unsafe { std::slice::from_raw_parts(voltages_ptr, num_devices * num_pins) };
    let params   = unsafe { std::slice::from_raw_parts(params_ptr,   num_devices * num_params) };

    let currents     = unsafe { std::slice::from_raw_parts_mut(currents_ptr,     num_devices * num_pins) };
    let conductances = unsafe { std::slice::from_raw_parts_mut(conductances_ptr, num_devices * jac_size) };
    let charges      = unsafe { std::slice::from_raw_parts_mut(charges_ptr,      num_devices * num_pins) };
    let capacitances = unsafe { std::slice::from_raw_parts_mut(capacitances_ptr, num_devices * jac_size) };

    // State slices (num_states=0 for the resistor — avoid par_chunks_exact(0) panic).
    if num_states == 0 {
        // Adaptive parallelism: small ``num_devices`` runs sequentially to
        // avoid Rayon's per-task scheduling overhead — see the
        // dispatch-policy comment for measurements.
        if use_parallel(num_devices) {
            currents.par_chunks_exact_mut(num_pins)
                .zip(conductances.par_chunks_exact_mut(jac_size))
                .zip(charges.par_chunks_exact_mut(num_pins))
                .zip(capacitances.par_chunks_exact_mut(jac_size))
                .zip(voltages.par_chunks_exact(num_pins))
                .zip(params.par_chunks_exact(num_params))
                .with_min_len(minimum_chunk())
                .for_each(|(((((cur, cond), chg), cap), vol), param)| {
                    cur.fill(0.0);
                    cond.fill(0.0);
                    chg.fill(0.0);
                    cap.fill(0.0);
                    eval_one_device(m, vol, param, cur, cond, chg, cap, false);
                });
        } else {
            currents.chunks_exact_mut(num_pins)
                .zip(conductances.chunks_exact_mut(jac_size))
                .zip(charges.chunks_exact_mut(num_pins))
                .zip(capacitances.chunks_exact_mut(jac_size))
                .zip(voltages.chunks_exact(num_pins))
                .zip(params.chunks_exact(num_params))
                .for_each(|(((((cur, cond), chg), cap), vol), param)| {
                    cur.fill(0.0);
                    cond.fill(0.0);
                    chg.fill(0.0);
                    cap.fill(0.0);
                    eval_one_device(m, vol, param, cur, cond, chg, cap, false);
                });
        }
    } else {
        // ABI state outputs are intentionally not propagated: voltage limiting
        // is disabled. Do not interpret these zero outputs as physical history.
        let new_state = unsafe {
            std::slice::from_raw_parts_mut(new_state_ptr, num_devices * num_states)
        };
        new_state.fill(0.0);

        if use_parallel(num_devices) {
            currents.par_chunks_exact_mut(num_pins)
                .zip(conductances.par_chunks_exact_mut(jac_size))
                .zip(charges.par_chunks_exact_mut(num_pins))
                .zip(capacitances.par_chunks_exact_mut(jac_size))
                .zip(voltages.par_chunks_exact(num_pins))
                .zip(params.par_chunks_exact(num_params))
                .with_min_len(minimum_chunk())
                .for_each(|(((((cur, cond), chg), cap), vol), param)| {
                    cur.fill(0.0);
                    cond.fill(0.0);
                    chg.fill(0.0);
                    cap.fill(0.0);
                    eval_one_device(m, vol, param, cur, cond, chg, cap, false);
                });
        } else {
            currents.chunks_exact_mut(num_pins)
                .zip(conductances.chunks_exact_mut(jac_size))
                .zip(charges.chunks_exact_mut(num_pins))
                .zip(capacitances.chunks_exact_mut(jac_size))
                .zip(voltages.chunks_exact(num_pins))
                .zip(params.chunks_exact(num_params))
                .for_each(|(((((cur, cond), chg), cap), vol), param)| {
                    cur.fill(0.0);
                    cond.fill(0.0);
                    chg.fill(0.0);
                    cap.fill(0.0);
                    eval_one_device(m, vol, param, cur, cond, chg, cap, false);
                });
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// 8b. PHASE 2 (residual-only): skip Jacobian flags + write_jacobian_* calls
// ─────────────────────────────────────────────────────────────────────────────
//
// Intended for Newton inner iterations with a frozen Jacobian: we still need
// the residual (cur) and charge (chg) to evaluate F(x), but the conductance
// and capacitance stamps from the first iter can be reused. For BSIM4/PSP103-
// sized models, the ∂/∂V pass is roughly half of per-device OSDI work.

#[no_mangle]
pub extern "C" fn batched_osdi_residual_eval_ffi(
    model_id:         u32,
    num_devices:      usize,
    num_pins:         usize,
    num_params:       usize,
    num_states:       usize,
    voltages_ptr:     *const f64,
    params_ptr:       *const f64,
    _old_state_ptr:   *const f64,
    currents_ptr:     *mut f64,
    charges_ptr:      *mut f64,
    new_state_ptr:    *mut f64,
) {
    let registry = OSDI_REGISTRY.read().unwrap();
    let m = registry.get(&model_id).expect("Unknown OSDI model ID");
    if m.temporal.is_some() { set_last_error("OSDI: temporal registration requires ABI 2".into()); return; }
    if m.param_lens.iter().any(|&n| n != 0) {
        set_last_error("OSDI: array parameters require length-aware checked setup".into());
        return;
    }

    let voltages = unsafe { std::slice::from_raw_parts(voltages_ptr, num_devices * num_pins) };
    let params   = unsafe { std::slice::from_raw_parts(params_ptr,   num_devices * num_params) };

    let currents = unsafe { std::slice::from_raw_parts_mut(currents_ptr, num_devices * num_pins) };
    let charges  = unsafe { std::slice::from_raw_parts_mut(charges_ptr,  num_devices * num_pins) };

    if num_states == 0 {
        // See ``use_parallel`` rationale at top of file.
        if use_parallel(num_devices) {
            currents.par_chunks_exact_mut(num_pins)
                .zip(charges.par_chunks_exact_mut(num_pins))
                .zip(voltages.par_chunks_exact(num_pins))
                .zip(params.par_chunks_exact(num_params))
                .with_min_len(minimum_chunk())
                .for_each(|(((cur, chg), vol), param)| {
                    cur.fill(0.0);
                    chg.fill(0.0);
                    // Dummy Jacobian buffers — eval_one_device ignores them when
                    // residual_only = true (neither the CALC_*_JACOBIAN flag nor
                    // the write_jacobian_* calls fire).
                    let mut cond_ignored: [f64; 0] = [];
                    let mut cap_ignored:  [f64; 0] = [];
                    eval_one_device(m, vol, param, cur, &mut cond_ignored, chg, &mut cap_ignored, true);
                });
        } else {
            currents.chunks_exact_mut(num_pins)
                .zip(charges.chunks_exact_mut(num_pins))
                .zip(voltages.chunks_exact(num_pins))
                .zip(params.chunks_exact(num_params))
                .for_each(|(((cur, chg), vol), param)| {
                    cur.fill(0.0);
                    chg.fill(0.0);
                    let mut cond_ignored: [f64; 0] = [];
                    let mut cap_ignored:  [f64; 0] = [];
                    eval_one_device(m, vol, param, cur, &mut cond_ignored, chg, &mut cap_ignored, true);
                });
        }
    } else {
        let new_state = unsafe {
            std::slice::from_raw_parts_mut(new_state_ptr, num_devices * num_states)
        };
        new_state.fill(0.0);
        if use_parallel(num_devices) {
            currents.par_chunks_exact_mut(num_pins)
                .zip(charges.par_chunks_exact_mut(num_pins))
                .zip(voltages.par_chunks_exact(num_pins))
                .zip(params.par_chunks_exact(num_params))
                .with_min_len(minimum_chunk())
                .for_each(|(((cur, chg), vol), param)| {
                    cur.fill(0.0);
                    chg.fill(0.0);
                    let mut cond_ignored: [f64; 0] = [];
                    let mut cap_ignored:  [f64; 0] = [];
                    eval_one_device(m, vol, param, cur, &mut cond_ignored, chg, &mut cap_ignored, true);
                });
        } else {
            currents.chunks_exact_mut(num_pins)
                .zip(charges.chunks_exact_mut(num_pins))
                .zip(voltages.chunks_exact(num_pins))
                .zip(params.chunks_exact(num_params))
                .for_each(|(((cur, chg), vol), param)| {
                    cur.fill(0.0);
                    chg.fill(0.0);
                    let mut cond_ignored: [f64; 0] = [];
                    let mut cap_ignored:  [f64; 0] = [];
                    eval_one_device(m, vol, param, cur, &mut cond_ignored, chg, &mut cap_ignored, true);
                });
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// 8c. BATCH HANDLE API — pay setup_model + setup_instance once per param change
// ─────────────────────────────────────────────────────────────────────────────
//
// Inside a Newton inner loop the parameters are fixed; only voltages change
// per iter. The stateless path (`batched_osdi_eval_ffi`) re-runs setup_model +
// setup_instance every call — for BSIM4/PSP103-sized models that's tens of
// microseconds of wasted setup per device per iter.
//
// The handle API splits the workflow:
//   1. `osdi_setup_batch_ffi(model_id, params)` runs setup once for all
//      devices in parallel, stores a flat (model_data ⧺ inst_data) snapshot
//      in HANDLES, returns a handle id.
//   2. `batched_osdi_eval_handle_ffi(handle_id, voltages, ...)` copies the
//      snapshot into thread-local scratch per device and runs eval — no
//      setup_instance, no access() pointer-walks, just the eval + extract.
//      Qualified non-tiled handles use exclusive mutable workspaces instead;
//      generic and tiled handles retain immutable snapshot restoration.
//   3. `batched_osdi_residual_eval_handle_ffi` is the same but residual-only.
//   4. `osdi_free_handle_ffi(handle_id)` drops the entry. Callers (Python
//      `OsdiBatchHandle.__del__`) are responsible for lifetime.

struct OsdiBatchHandle {
    model_id: u32,
    observed_workers: std::sync::atomic::AtomicUsize,
    revision: u64,
    num_devices: usize,
    /// Flat: num_devices * m.model_size bytes (one model snapshot per device).
    model_data_flat: Vec<u8>,
    /// Flat: num_devices * m.instance_size bytes (one inst snapshot per device).
    inst_data_flat: Vec<u8>,
    parallel_policy: RwLock<Option<(usize, usize)>>,
    qualified_work: std::sync::Mutex<Option<Vec<handle_runtime::Lane>>>,
    plans: Vec<handle_runtime::LanePlan>,
}

lazy_static::lazy_static! {
    static ref HANDLES: RwLock<HashMap<u64, OsdiBatchHandle>> =
        RwLock::new(HashMap::new());
    static ref NEXT_HANDLE_ID: RwLock<u64> = RwLock::new(1);
}

/// Runs setup_model + setup_instance in parallel across `num_devices` and
/// stores the post-setup (model_data, inst_data) snapshots in the handle
/// registry. Returns the new handle id, or 0 if the model id is unknown.
#[no_mangle]
pub extern "C" fn osdi_setup_batch_ffi(
    model_id: u32,
    num_devices: usize,
    num_params: usize,
    params_ptr: *const f64,
) -> u64 {
    let registry = OSDI_REGISTRY.read().unwrap();
    let m = match registry.get(&model_id) {
        Some(m) => m,
        None => {
            eprintln!("osdi_setup_batch: unknown model_id={model_id}");
            return 0;
        }
    };

    if m.temporal.is_some() { return 0; }
    if m.param_lens.iter().any(|&n| n != 0) {
        set_last_error("OSDI: array parameters require length-aware checked setup".into());
        return 0;
    }

    let params = if num_devices * num_params == 0 { &[] } else {
        unsafe { std::slice::from_raw_parts(params_ptr, num_devices * num_params) }
    };

    let mut model_data_flat = vec![0u8; num_devices * m.model_size];
    let mut inst_data_flat = vec![0u8; num_devices * m.instance_size];

    let config = configuration();
    config.pool.install(|| {
        let work = |(lane, (model_data, inst_data)): (usize, (&mut [u8], &mut [u8]))| {
            let param = &params[lane * num_params..(lane + 1) * num_params];
            setup_device(m, param, model_data, inst_data);
        };
        if config.parallel(num_devices) {
            model_data_flat.par_chunks_exact_mut(m.model_size)
                .zip(inst_data_flat.par_chunks_exact_mut(m.instance_size))
                .enumerate().with_min_len(config.min_chunk).for_each(work);
        } else {
            model_data_flat.chunks_exact_mut(m.model_size)
                .zip(inst_data_flat.chunks_exact_mut(m.instance_size))
                .enumerate().for_each(work);
        }
    });

    let plans = inst_data_flat
        .chunks_exact(m.instance_size)
        .map(|instance| handle_runtime::LanePlan::new(m, instance))
        .collect();
    drop(registry);
    let mut handles = HANDLES.write().unwrap();
    // An unload may have won the gap between setup and publication.
    if !OSDI_REGISTRY.read().unwrap().contains_key(&model_id) { return 0; }

    let handle_id = {
        let mut id = NEXT_HANDLE_ID.write().unwrap();
        let cur = *id;
        *id += 1;
        cur
    };

    handles.insert(
        handle_id,
        OsdiBatchHandle {
            model_id,
            num_devices,
            observed_workers: std::sync::atomic::AtomicUsize::new(0),
            revision: 0,
            model_data_flat,
            inst_data_flat,
            parallel_policy: RwLock::new(None),
            qualified_work: std::sync::Mutex::new(None),
            plans,
        },
    );

    handle_id
}

/// Removes the handle from the registry, freeing its memory. Safe to call with
/// an unknown id (silent no-op). Python's OsdiBatchHandle.__del__ invokes this.
#[no_mangle]
pub extern "C" fn osdi_free_handle_ffi(handle_id: u64) {
    let mut handles = HANDLES.write().unwrap();
    handles.remove(&handle_id);
    staged_runtime::invalidate_stages(handle_id);
}

/// Returns the num_devices stored in the handle, or 0 if unknown. Used by
/// Python to validate output-buffer sizes before a handle-based eval.
#[no_mangle]
pub extern "C" fn osdi_handle_num_devices(handle_id: u64) -> usize {
    HANDLES.read().unwrap()
        .get(&handle_id)
        .map(|h| h.num_devices)
        .unwrap_or(0)
}

/// Expected voltage width for the model belonging to a cached handle.
#[no_mangle]
pub extern "C" fn osdi_handle_num_nodes(handle_id: u64) -> usize {
    let model_id = HANDLES.read().unwrap().get(&handle_id).map(|h| h.model_id);
    model_id.map(|id| osdi_model_num_nodes(id)).unwrap_or(0)
}

/// Copy the exact post-setup map used by handle evaluation, device-major.
/// Values are raw surviving indices; -1 denotes the private ground sink.
/// Returns the external terminal count, or -1 for an invalid handle/length.
/// No topology is recomputed and evaluation never mutates these snapshots.
#[no_mangle]
pub unsafe extern "C" fn osdi_handle_topology_ffi(
    handle_id: u64, out: *mut i32, len: usize,
) -> i32 {
    let handles = HANDLES.read().unwrap();
    let Some(h) = handles.get(&handle_id) else { return -1; };
    let registry = OSDI_REGISTRY.read().unwrap();
    let Some(m) = registry.get(&h.model_id) else { return -1; };
    if len != h.num_devices * m.num_all_nodes || (len > 0 && out.is_null()) {
        return -1;
    }
    for device in 0..h.num_devices {
        for node in 0..m.num_all_nodes {
            let offset = device * m.instance_size + m.node_map_off + node * 4;
            let slot = (h.inst_data_flat.as_ptr().add(offset) as *const i32).read_unaligned();
            *out.add(device * m.num_all_nodes + node) =
                if slot == m.num_all_nodes as i32 { -1 } else { slot };
        }
    }
    m.num_terminals as i32
}

/// Raw resistive/reactive entry count for the handle's model (zero if invalid).
#[no_mangle]
pub extern "C" fn osdi_handle_jac_count_ffi(handle_id: u64, reactive: bool) -> usize {
    let handles = HANDLES.read().unwrap();
    let Some(h) = handles.get(&handle_id) else { return 0; };
    let registry = OSDI_REGISTRY.read().unwrap();
    let Some(m) = registry.get(&h.model_id) else { return 0; };
    if reactive { m.num_react_jac as usize } else { m.num_resist_jac as usize }
}

/// Output (row, column) per raw entry, device-major. (-1,-1) means ignored.
/// Duplicate targets remain explicit and must be summed in raw-entry order.
/// Equality derivatives are separate from this pattern. Returns 0 or -1.
#[no_mangle]
pub unsafe extern "C" fn osdi_handle_jac_pairs_ffi(
    handle_id: u64, reactive: bool, out: *mut i32, len: usize,
) -> i32 {
    let handles = HANDLES.read().unwrap();
    let Some(h) = handles.get(&handle_id) else { return -1; };
    let registry = OSDI_REGISTRY.read().unwrap();
    let Some(m) = registry.get(&h.model_id) else { return -1; };
    let pairs = if reactive { &m.react_jac_pairs } else { &m.resist_jac_pairs };
    if len != h.num_devices * pairs.len() * 2 || (len > 0 && out.is_null()) { return -1; }
    for device in 0..h.num_devices {
        let map = |node: u32| -> i32 {
            if node as usize >= m.num_all_nodes { return -1; }
            let offset = device * m.instance_size + m.node_map_off + node as usize * 4;
            let slot = (h.inst_data_flat.as_ptr().add(offset) as *const i32).read_unaligned();
            if slot < 0 { -1 } else { m.slot_to_out.get(slot as usize).copied().unwrap_or(-1) }
        };
        for (entry, &(row, col)) in pairs.iter().enumerate() {
            let (r, c) = (map(row), map(col));
            let offset = (device * pairs.len() + entry) * 2;
            *out.add(offset) = if r >= 0 && c >= 0 { r } else { -1 };
            *out.add(offset + 1) = if r >= 0 && c >= 0 { c } else { -1 };
        }
    }
    0
}

/// Full-stamp batched eval reusing the handle's pre-setup state.
/// `num_devices` is the number of devices the CALLER wants evaluated (derived
/// from the voltages buffer). If it's greater than `h.num_devices`, the
/// handle's snapshots are tiled modulo — this is how `jax.vmap` replicates a
/// single-device-group handle across its replica axis.
#[no_mangle]
pub extern "C" fn batched_osdi_eval_handle_ffi(
    handle_id:        u64,
    num_devices:      usize,
    num_pins:         usize,
    num_states:       usize,
    voltages_ptr:     *const f64,
    _old_state_ptr:   *const f64,
    currents_ptr:     *mut f64,
    conductances_ptr: *mut f64,
    charges_ptr:      *mut f64,
    capacitances_ptr: *mut f64,
    new_state_ptr:    *mut f64,
) {
    run_handle_eval(
        handle_id, num_devices, num_pins, num_states,
        voltages_ptr,
        currents_ptr, Some(conductances_ptr), charges_ptr, Some(capacitances_ptr),
        new_state_ptr,
        false, false,
    );
}

/// Raw OSDI Jacobian arrays, device-major, in descriptor entry order.
/// Widths are osdi_handle_jac_count_ffi(handle_id, false/true). Residuals
/// retain dense raw-node layout; equality derivatives are NOT raw entries.
#[no_mangle]
pub extern "C" fn batched_osdi_eval_handle_sparse_ffi(
    handle_id:        u64,
    num_devices:      usize,
    num_pins:         usize,
    num_states:       usize,
    voltages_ptr:     *const f64,
    _old_state_ptr:   *const f64,
    currents_ptr:     *mut f64,
    conductances_ptr: *mut f64,
    charges_ptr:      *mut f64,
    capacitances_ptr: *mut f64,
    new_state_ptr:    *mut f64,
) {
    run_handle_eval(
        handle_id, num_devices, num_pins, num_states,
        voltages_ptr,
        currents_ptr, Some(conductances_ptr), charges_ptr, Some(capacitances_ptr),
        new_state_ptr,
        false, true,
    );
}

/// Residual-only batched eval reusing the handle's pre-setup state.
#[no_mangle]
pub extern "C" fn batched_osdi_residual_eval_handle_ffi(
    handle_id:        u64,
    num_devices:      usize,
    num_pins:         usize,
    num_states:       usize,
    voltages_ptr:     *const f64,
    _old_state_ptr:   *const f64,
    currents_ptr:     *mut f64,
    charges_ptr:      *mut f64,
    new_state_ptr:    *mut f64,
) {
    run_handle_eval(
        handle_id, num_devices, num_pins, num_states,
        voltages_ptr,
        currents_ptr, None, charges_ptr, None,
        new_state_ptr,
        true, false,
    );
}

/// Shared dispatcher for the handle-based eval entry points. When
/// `conductances_ptr` / `capacitances_ptr` are `None`, the caller has opted
/// into residual-only mode — per-device `cond` / `cap` are exposed to
/// `eval_device_from_setup` as empty slices that it never writes.
#[allow(clippy::too_many_arguments)]
fn run_handle_eval(
    handle_id: u64,
    num_devices: usize, // caller-requested device count (≥ h.num_devices)
    num_pins: usize,
    num_states: usize,
    voltages_ptr: *const f64,
    currents_ptr: *mut f64,
    conductances_ptr: Option<*mut f64>,
    charges_ptr: *mut f64,
    capacitances_ptr: Option<*mut f64>,
    new_state_ptr: *mut f64,
    residual_only: bool,
    sparse: bool,
) {
    let buffers = handle_runtime::Buffers {
        voltages: voltages_ptr as usize,
        currents: currents_ptr as usize,
        conductances: conductances_ptr.map_or(0, |p| p as usize),
        charges: charges_ptr as usize,
        capacitances: capacitances_ptr.map_or(0, |p| p as usize),
    };
    let handles = HANDLES.read().unwrap();
    let Some(h) = handles.get(&handle_id) else {
        return;
    };
    let registry = OSDI_REGISTRY.read().unwrap();
    let Some(m) = registry.get(&h.model_id) else {
        return;
    };
    if num_pins != m.num_all_nodes || h.num_devices == 0 || num_devices % h.num_devices != 0 {
        return;
    }
    let config = handle_runtime::configuration_for_handle(h, &configuration());
    // Acquire exclusivity on the host thread, before installing work in Rayon.
    // Blocking a pool worker on a shared handle can starve its owner's tasks.
    let mut workspace = if num_devices == h.num_devices {
        Some(h.qualified_work.lock().unwrap())
    } else {
        None
    };
    if let Some(lanes) = workspace.as_mut().and_then(|w| w.as_mut()) {
        let mut work = || {
            handle_runtime::evaluate_qualified(
                lanes,
                &h.plans,
                m,
                num_devices,
                buffers,
                residual_only,
                sparse,
                &config,
            )
        };
        if config.parallel(num_devices) {
            config.pool.install(work);
        } else {
            work();
        }
    } else {
        drop(workspace);
        let work = || {
            handle_runtime::evaluate_snapshots(
                h,
                m,
                num_devices,
                buffers,
                residual_only,
                sparse,
                &config,
            )
        };
        if config.parallel(num_devices) {
            config.pool.install(work);
        } else {
            work();
        }
    }
    if num_states != 0 {
        unsafe { std::slice::from_raw_parts_mut(new_state_ptr, num_devices * num_states) }
            .fill(0.0);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// 9. DIAGNOSTIC — dump model internals for debugging
// ─────────────────────────────────────────────────────────────────────────────

/// Print a detailed report of param flags, Jacobian entry pairs, and function
/// pointer addresses for a loaded model.  Called from Python via nanobind.
#[no_mangle]
pub extern "C" fn dump_model_info(model_id: u32) {
    let registry = OSDI_REGISTRY.read().unwrap();
    let m = match registry.get(&model_id) {
        Some(m) => m,
        None => { eprintln!("dump_model_info: unknown model_id={model_id}"); return; }
    };

    println!("=== Model {} ===", model_id);
    println!("  num_nodes={} num_terminals={}", m.num_nodes, m.num_terminals);
    println!("  instance_size={} model_size={}", m.instance_size, m.model_size);
    println!("  node_map_off={}", m.node_map_off);
    println!("  num_resist_jac={} num_react_jac={}", m.num_resist_jac, m.num_react_jac);

    println!("\n  param_flags (first 20 of {}):", m.param_flags.len());
    for (i, &f) in m.param_flags.iter().enumerate().take(20) {
        let kind = (f >> 30) & 3;
        let ty   = f & 3;
        let kind_s = ["MODEL","INST","OPVAR","?"][kind as usize];
        let ty_s   = ["REAL","INT","STR","?"][ty as usize];
        println!("    [{i:3}] flags=0x{f:08x}  kind={kind_s}  ty={ty_s}");
    }
    if m.param_flags.len() > 20 {
        // count kinds across all params
        let (n_model, n_inst, n_opvar) = m.param_flags.iter().fold((0usize,0,0), |(a,b,c), &f| {
            let k = (f >> 30) & 3;
            match k { 0 => (a+1,b,c), 1 => (a,b+1,c), 2 => (a,b,c+1), _ => (a,b,c) }
        });
        println!("    ... ({} total: {} MODEL, {} INST, {} OPVAR)",
                 m.param_flags.len(), n_model, n_inst, n_opvar);
    }

    // Build node_map as eval_one_device would
    let mut dbg_node_map: Vec<i32> = (0..m.num_nodes as i32).collect();
    for &(n1, n2) in &m.collapsible_pairs {
        let (n1, n2) = (n1 as usize, n2 as usize);
        if n1 < m.num_nodes as usize && n2 < m.num_nodes as usize {
            let s1 = dbg_node_map[n1]; let s2 = dbg_node_map[n2];
            let merged = s1.min(s2); let higher = s1.max(s2);
            for s in dbg_node_map.iter_mut() { if *s == higher { *s = merged; } }
        }
    }
    let dbg_num_slots = dbg_node_map.iter().max().map(|&m| m as usize + 1)
        .unwrap_or(m.num_nodes as usize);
    println!("\n  node_map after collapsing: {:?}", dbg_node_map);
    println!("  num_slots={}", dbg_num_slots);

    println!("\n  resist_jac_pairs (first 16 of {}):", m.resist_jac_pairs.len());
    for (i, &(n1, n2)) in m.resist_jac_pairs.iter().enumerate().take(16) {
        let is_terminal = n1 < m.num_terminals && n2 < m.num_terminals;
        println!("    [{i:2}] ({n1}, {n2}){}",
                 if is_terminal { " ← terminal-terminal" } else { "" });
    }

    // Count and list terminal-terminal pairs AFTER collapsing
    let nt = m.num_terminals as usize;
    let tt_resist: Vec<_> = m.resist_jac_pairs.iter().enumerate().filter_map(|(idx, &(n1,n2))| {
        let s1 = dbg_node_map.get(n1 as usize).copied().unwrap_or(-1);
        let s2 = dbg_node_map.get(n2 as usize).copied().unwrap_or(-1);
        if s1 >= 0 && s2 >= 0 && (s1 as usize) < nt && (s2 as usize) < nt {
            Some((idx, n1, n2, s1, s2))
        } else { None }
    }).collect();
    let tt_react: Vec<_> = m.react_jac_pairs.iter().enumerate().filter_map(|(idx, &(n1,n2))| {
        let s1 = dbg_node_map.get(n1 as usize).copied().unwrap_or(-1);
        let s2 = dbg_node_map.get(n2 as usize).copied().unwrap_or(-1);
        if s1 >= 0 && s2 >= 0 && (s1 as usize) < nt && (s2 as usize) < nt {
            Some((idx, n1, n2, s1, s2))
        } else { None }
    }).collect();
    println!("\n  Terminal-terminal pairs after collapsing: {} resistive, {} reactive",
             tt_resist.len(), tt_react.len());
    for (idx, n1, n2, s1, s2) in &tt_resist {
        println!("    jac[{idx}] ({n1},{n2}) → slot ({s1},{s2})");
    }
    for (idx, n1, n2, s1, s2) in &tt_react {
        println!("    react_jac[{idx}] ({n1},{n2}) → slot ({s1},{s2})");
    }

    println!("\n  collapsible_pairs ({}):", m.collapsible_pairs.len());
    for (i, &(a, b)) in m.collapsible_pairs.iter().enumerate() {
        let a_term = if a < m.num_terminals { "terminal" } else { "internal" };
        let b_term = if b < m.num_terminals { "terminal" } else { "internal" };
        println!("    [{i}] ({a} {a_term}, {b} {b_term})");
    }
}
