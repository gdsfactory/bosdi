//! Complete fixed-size real parameter overrides, in OSDI storage order.
//! Sparse assignments omit defaults without calling access(SET). Scalar callers
//! can retain the legacy dense APIs on scalar-only models. All arrays, including
//! length-one arrays, use these APIs. Raw pointers obey the public C contract.
use super::*;
use checked_runtime::{diagnostic, finish};
pub use checked_runtime::{BosdiCallError, BosdiEvalContext, LogCallback};

pub const BOSDI_CAP_REAL_PARAMETER_ARRAYS: u64 = 256;
pub const BOSDI_PARAMETER_REAL: u32 = 0;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BosdiParameterAssignment {
    pub lane: usize,
    pub parameter: u32,
    pub value_type: u32,
    pub offset: usize,
    pub len: usize,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BosdiParameterBatch {
    pub assignments: *const BosdiParameterAssignment,
    pub assignments_len: usize,
    pub values: *const f64,
    pub values_len: usize,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct BosdiParameterMetadata {
    pub flags: u32,
    /// Zero means scalar; positive counts mean arrays, even when len=1.
    pub len: usize,
}
/// Query the producer flags and fixed storage length for one descriptor.
///
/// # Safety
/// `out` must point to a writable, aligned metadata record.
#[no_mangle]
pub unsafe extern "C" fn bosdi_model_parameter(
    model: u32,
    parameter: u32,
    out: *mut BosdiParameterMetadata,
) -> i32 {
    let registry = OSDI_REGISTRY.read().unwrap();
    let Some(m) = registry.get(&model) else {
        return -1;
    };
    let id = parameter as usize;
    if out.is_null()
        || out as usize % std::mem::align_of::<BosdiParameterMetadata>() != 0
        || id >= m.param_flags.len()
    {
        return -2;
    }
    *out = BosdiParameterMetadata {
        flags: m.param_flags[id],
        len: m.param_lens[id],
    };
    0
}
pub(super) fn width(m: &LoadedOsdi) -> usize {
    m.param_lens.iter().map(|n| (*n).max(1)).sum()
}
pub(super) fn rows<'a>(
    m: &'a LoadedOsdi,
    values: &'a [f64],
) -> impl Iterator<Item = (usize, &'a [f64])> {
    let mut remaining = values;
    m.param_lens
        .iter()
        .enumerate()
        .map_while(move |(id, &len)| {
            let len = len.max(1);
            if remaining.len() < len {
                return None;
            }
            let (row, rest) = remaining.split_at(len);
            remaining = rest;
            Some((id, row))
        })
}
unsafe fn slice<'a, T>(p: *const T, n: usize) -> Result<&'a [T], BosdiCallError> {
    if n.checked_mul(std::mem::size_of::<T>())
        .is_none_or(|n| n > isize::MAX as usize)
        || (n > 0 && (p.is_null() || p as usize % std::mem::align_of::<T>() != 0))
    {
        return Err(diagnostic(-2, b"invalid parameter buffer"));
    }
    Ok(if n == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(p, n)
    })
}
/// Expand only after every assignment validates. The owned matrix is private
/// candidate data; no provider callback or live state is touched by validation.
unsafe fn expand(
    model: u32,
    count: usize,
    batch: *const BosdiParameterBatch,
    lane_ids: Option<&[usize]>,
) -> Result<(usize, Vec<f64>), BosdiCallError> {
    let registry = OSDI_REGISTRY.read().unwrap();
    let m = registry
        .get(&model)
        .ok_or_else(|| diagnostic(-1, b"unknown model"))?;
    if count == 0
        || batch.is_null()
        || batch as usize % std::mem::align_of::<BosdiParameterBatch>() != 0
    {
        return Err(diagnostic(-2, b"invalid parameter batch"));
    }
    let b = &*batch;
    let assignments = slice(b.assignments, b.assignments_len)?;
    let values = slice(b.values, b.values_len)?;
    let width = width(m);
    let size = count
        .checked_mul(width)
        .filter(|n| *n <= isize::MAX as usize / 8)
        .ok_or_else(|| diagnostic(-2, b"parameter batch overflow"))?;
    let mut offsets = Vec::with_capacity(m.param_lens.len());
    let mut offset = 0;
    for &len in &m.param_lens {
        offsets.push(offset);
        offset += len.max(1);
    }
    let mut seen = std::collections::HashSet::new();
    for a in assignments {
        let id = a.parameter as usize;
        if a.lane >= count
            || id >= m.param_flags.len()
            || a.value_type != BOSDI_PARAMETER_REAL
            || m.param_flags[id] & PARA_TY_MASK != BOSDI_PARAMETER_REAL
            || !matches!(
                m.param_flags[id] & PARA_KIND_MASK,
                PARA_KIND_MODEL | PARA_KIND_INST
            )
            || a.len != m.param_lens[id].max(1)
            || a.offset
                .checked_add(a.len)
                .is_none_or(|end| end > values.len())
            || !seen.insert((a.lane, id))
        {
            return Err(diagnostic(-2, b"invalid or duplicate parameter assignment"));
        }
    }
    let mut nonfinite = BosdiCallError::default();
    for a in assignments {
        if values[a.offset..a.offset + a.len]
            .iter()
            .any(|v| !v.is_finite())
        {
            nonfinite = checked_runtime::lowest(
                nonfinite,
                BosdiCallError {
                    lane: lane_ids.map_or(a.lane, |lanes| lanes[a.lane]),
                    ..diagnostic(-4, b"nonfinite parameter value")
                },
            );
        }
    }
    if nonfinite.status != 0 {
        return Err(nonfinite);
    }
    let mut dense = vec![f64::NAN; size];
    for a in assignments {
        let start = a.lane * width + offsets[a.parameter as usize];
        dense[start..start + a.len].copy_from_slice(&values[a.offset..a.offset + a.len]);
    }
    Ok((width, dense))
}
/// Create an independent compatible-instance batch from complete real overrides.
///
/// # Safety
/// All pointer regions must obey `include/bosdi_runtime.h`: valid aligned input
/// buffers for their declared lengths, disjoint writable outputs, and callback
/// lifetime/reentrancy rules. Input data is borrowed only for this call.
#[no_mangle]
pub unsafe extern "C" fn bosdi_setup_batch_parameters_checked(
    model: u32,
    count: usize,
    parameters: *const BosdiParameterBatch,
    out: *mut u64,
    error: *mut BosdiCallError,
    callback: LogCallback,
    user: *mut c_void,
) -> i32 {
    if !out.is_null() {
        *out = 0;
    }
    let (width, values) = match expand(model, count, parameters, None) {
        Ok(v) => v,
        Err(e) => return finish(e, error),
    };
    checked_runtime::setup_batch_checked_elements(
        model,
        count,
        width,
        values.as_ptr(),
        out,
        error,
        callback,
        user,
        true,
    )
}
/// Setup and prepare raw delay durations at caller-supplied coordinates.
///
/// # Safety
/// Same pointer contract as [`bosdi_setup_batch_parameters_checked`]; voltages
/// contain exactly count*num_nodes values and context is a valid borrowed record.
#[no_mangle]
pub unsafe extern "C" fn bosdi_setup_batch_parameters_delays_checked(
    model: u32,
    count: usize,
    parameters: *const BosdiParameterBatch,
    voltages: *const f64,
    voltages_len: usize,
    context: *const BosdiEvalContext,
    out: *mut u64,
    error: *mut BosdiCallError,
    callback: LogCallback,
    user: *mut c_void,
) -> i32 {
    if !out.is_null() {
        *out = 0;
    }
    let (width, values) = match expand(model, count, parameters, None) {
        Ok(v) => v,
        Err(e) => return finish(e, error),
    };
    delay_runtime::setup_batch_delays_checked_elements(
        model,
        count,
        width,
        values.as_ptr(),
        voltages,
        voltages_len,
        context,
        out,
        error,
        callback,
        user,
        true,
    )
}
/// Prepare a candidate; commit/discard use the established staged runtime API.
/// Assignment lane k selects `lanes[k]`; omitted parameters reset to defaults.
///
/// # Safety
/// Same pointer contract as [`bosdi_setup_batch_parameters_delays_checked`];
/// lanes contains count unique accepted lane IDs. Existing bindings remain
/// usable on failure/discard and must be rebound after a successful commit.
#[no_mangle]
pub unsafe extern "C" fn bosdi_stage_lanes_parameters_checked(
    handle: u64,
    count: usize,
    lanes: *const usize,
    parameters: *const BosdiParameterBatch,
    voltages: *const f64,
    voltages_len: usize,
    context: *const BosdiEvalContext,
    out: *mut u64,
    error: *mut BosdiCallError,
    callback: LogCallback,
    user: *mut c_void,
) -> i32 {
    if !out.is_null() {
        *out = 0;
    }
    let target_lanes = match slice(lanes, count) {
        Ok(lanes) => lanes,
        Err(e) => return finish(e, error),
    };
    let model = {
        let Ok(handles) = HANDLES.try_read() else {
            return finish(diagnostic(-8, b"handles busy"), error);
        };
        let Some(h) = handles.get(&handle) else {
            return finish(diagnostic(-1, b"unknown handle"), error);
        };
        let mut seen = std::collections::HashSet::new();
        if count == 0
            || count > h.num_devices
            || target_lanes
                .iter()
                .any(|&lane| lane >= h.num_devices || !seen.insert(lane))
        {
            return finish(diagnostic(-2, b"invalid or duplicate target lane"), error);
        }
        h.model_id
    };
    let (width, values) = match expand(model, count, parameters, Some(target_lanes)) {
        Ok(v) => v,
        Err(e) => return finish(e, error),
    };
    staged_runtime::stage_lanes_checked_elements(
        handle,
        count,
        lanes,
        width,
        values.as_ptr(),
        voltages,
        voltages_len,
        context,
        out,
        error,
        callback,
        user,
        true,
    )
}
