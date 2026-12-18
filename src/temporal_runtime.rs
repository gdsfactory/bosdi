//! ABI 2 provider transactions. No integration or scheduling occurs here.
//! Lock order: HANDLES (unload only), STORE, OSDI_REGISTRY. Tokens own bytes,
//! never library references; a session pins its registration through STORE.
use super::*;
use checked_runtime::{diagnostic, finish, BosdiCallError, BosdiEvalContext, LogCallback};
use handle_runtime::BosdiBufferBinding;
use std::sync::{
    atomic::{AtomicBool, AtomicUsize},
    atomic::{AtomicU64, Ordering},
    RwLockReadGuard,
};

const INITIAL: u32 = 1;
const FINAL: u32 = 2;
const ESTIMATOR: u32 = 1;
// Enabled individually only after qualification; ABI-1 registry remains 223.
const CAPABILITIES: u64 = 256 | 512 | 1024 | 2048 | 4096 | 8192 | 16384;
type Accept = unsafe extern "C" fn(*mut c_void, *mut c_void, *mut OsdiSimInfo);

pub(super) struct Metadata {
    bound: Option<usize>,
    discontinuity: Option<usize>,
    transitions: Vec<[usize; 7]>,
    accept: Option<Accept>,
}
impl Metadata {
    pub(super) unsafe fn read(d: &abi::Descriptor) -> Result<Self, &'static str> {
        if d.absdelay_count != 0 {
            return Err("combined temporal/delay history transport is not qualified");
        }
        let slot = |off: u32, width: usize, align: usize| {
            let off = off as usize;
            if off % align != 0
                || off
                    .checked_add(width)
                    .is_none_or(|end| end > d.instance_size as usize)
            {
                Err("invalid temporal slot range/alignment")
            } else {
                Ok(off)
            }
        };
        let bound = if d.bound_step_offset == u32::MAX {
            None
        } else {
            Some(slot(d.bound_step_offset, 8, std::mem::align_of::<f64>())?)
        };
        let discontinuity = if d.discontinuity_offset == u32::MAX {
            None
        } else {
            Some(slot(
                d.discontinuity_offset,
                4,
                std::mem::align_of::<i32>(),
            )?)
        };
        if d.transition_count > 0
            && (d.transitions.is_null()
                || d.transitions as usize % std::mem::align_of::<u32>() != 0
                || d.transition_count as usize
                    > isize::MAX as usize / std::mem::size_of::<[u32; 7]>())
        {
            return Err("invalid transition table");
        }
        let mut transitions = Vec::new();
        for i in 0..d.transition_count as usize {
            let raw = (d.transitions as *const [u32; 7]).add(i).read();
            let mut offsets = [0; 7];
            for k in 0..7 {
                offsets[k] = slot(raw[k], 8, std::mem::align_of::<f64>())?;
            }
            transitions.push(offsets);
        }
        let mut regions = Vec::new();
        regions.push((d.node_mapping_offset as usize, d.num_nodes as usize * 4));
        regions.push((d.collapsed_offset as usize, d.num_collapsible as usize));
        for offsets in &transitions {
            for &off in offsets {
                regions.push((off, 8));
            }
        }
        if let Some(off) = bound {
            regions.push((off, 8));
        }
        if let Some(off) = discontinuity {
            regions.push((off, 4));
        }
        for (i, &(a, n)) in regions.iter().enumerate() {
            for &(b, m) in &regions[..i] {
                if n != 0 && m != 0 && a < b + m && b < a + n {
                    return Err("overlapping temporal slots");
                }
            }
        }
        let accept = if d.accept.is_null() {
            None
        } else {
            Some(std::mem::transmute::<*const c_void, Accept>(d.accept))
        };
        if (d.module_flags & abi::MODULEFLAG_HIDDEN_STATE != 0 || !transitions.is_empty())
            && accept.is_none()
        {
            return Err("hidden/transition lifecycle requires accept");
        }
        Ok(Self {
            bound,
            discontinuity,
            transitions,
            accept,
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BosdiTemporalContextV2 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub analysis: u32,
    pub options: u32,
    pub abstime: f64,
    pub dt: f64,
    pub events: u32,
    pub role: u32,
}
impl BosdiTemporalContextV2 {
    fn legacy(self) -> BosdiEvalContext {
        BosdiEvalContext {
            analysis: self.analysis,
            options: self.options,
            abstime: self.abstime,
        }
    }
    unsafe fn read(ptr: *const Self) -> Result<Self, BosdiCallError> {
        if ptr.is_null() || ptr as usize % std::mem::align_of::<Self>() != 0 {
            return Err(bad(-2));
        }
        // Only the two u32 header fields may be accessed before negotiation.
        let header = ptr.cast::<u32>();
        if header.read() != 2 || header.add(1).read() as usize != std::mem::size_of::<Self>() {
            return Err(bad(-10));
        }
        let c = ptr.read();
        if c.analysis != 2
            || c.options & !3 != 0
            || c.events & !3 != 0
            || c.role > ESTIMATOR
            || !c.abstime.is_finite()
            || c.abstime < 0.0
            || !c.dt.is_finite()
            || c.dt < 0.0
            || (c.role == ESTIMATOR && c.events != 0)
        {
            return Err(bad(-2));
        }
        Ok(c)
    }
}
thread_local! { static CONTEXT: RefCell<Option<BosdiTemporalContextV2>> = const { RefCell::new(None) }; }
pub(super) fn interval() -> f64 {
    CONTEXT.with(|c| c.borrow().map_or(0.0, |c| c.dt))
}
pub(super) fn event_flags() -> u32 {
    CONTEXT.with(|c| {
        c.borrow().map_or(0, |c| {
            (if c.events & INITIAL != 0 { 131072 } else { 0 })
                | (if c.events & FINAL != 0 { 262144 } else { 0 })
        })
    })
}
fn scoped(
    c: BosdiTemporalContextV2,
    lane: usize,
    callback: LogCallback,
    user: usize,
    work: impl FnOnce(),
) -> BosdiCallError {
    struct Reset(Option<BosdiTemporalContextV2>);
    impl Drop for Reset {
        fn drop(&mut self) {
            CONTEXT.with(|c| *c.borrow_mut() = self.0);
        }
    }
    let _reset = Reset(CONTEXT.with(|ctx| ctx.replace(Some(c))));
    checked_runtime::scoped(Some(c.legacy()), lane, callback, user, work)
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BosdiTemporalRequestV2 {
    pub bound_step: f64,
    pub discontinuity: i32,
    pub reserved: u32,
}
#[derive(Clone)]
struct Lane {
    model: Vec<u8>,
    instance: Vec<u8>,
    voltage: Vec<f64>,
}
#[derive(Clone)]
struct Snapshot {
    lanes: Vec<Lane>,
    requests: Vec<BosdiTemporalRequestV2>,
    time: f64,
    initialized: bool,
    finished: bool,
}
struct Preparation {
    model_id: u32,
    lanes: Vec<Lane>,
    plans: Vec<handle_runtime::LanePlan>,
    observed_workers: AtomicUsize,
}
struct Session {
    prepared: Preparation,
    accepted: Snapshot,
    revision: u64,
}
struct Candidate {
    session: u64,
    revision: u64,
    snapshot: Snapshot,
    context: BosdiTemporalContextV2,
    residual: bool,
    ready: bool,
}
#[derive(Default)]
pub(super) struct Store {
    sessions: HashMap<u64, Session>,
    candidates: HashMap<u64, Candidate>,
}
lazy_static::lazy_static! { static ref STORE: RwLock<Store> = RwLock::new(Store::default()); }
static NEXT: AtomicU64 = AtomicU64::new(1);
fn next() -> u64 {
    NEXT.fetch_add(1, Ordering::Relaxed)
}
fn bad(status: i32) -> BosdiCallError {
    diagnostic(status, b"temporal transaction rejected")
}
pub(super) fn unload_guard(model: u32) -> Option<RwLockReadGuard<'static, Store>> {
    let store = STORE.try_read().ok()?;
    if store
        .sessions
        .values()
        .any(|s| s.prepared.model_id == model)
    {
        None
    } else {
        Some(store)
    }
}
#[no_mangle]
pub extern "C" fn bosdi_temporal_abi_version() -> u32 {
    2
}
#[no_mangle]
pub extern "C" fn bosdi_temporal_capabilities_v2() -> u64 {
    CAPABILITIES
}
#[no_mangle]
pub extern "C" fn bosdi_load_osdi_temporal_v2(
    path: *const c_char,
    tag: *const c_char,
    index: usize,
    temperature: f64,
    analysis: u32,
    names: *const *const c_char,
    values: *const f64,
    count: usize,
) -> ModelMetadata {
    if tag.is_null()
        || unsafe { CStr::from_ptr(tag) }.to_bytes() != abi::CURRENT_TAG.as_bytes()
        || analysis != 2
    {
        set_last_error(
            "OSDI: temporal ABI requires exact current tag and transient analysis".into(),
        );
        return fail();
    }
    load_selected(
        path,
        5,
        temperature,
        analysis,
        names,
        values,
        count,
        abi::Adapter::CurrentTemporal,
        index,
    )
}
#[no_mangle]
pub unsafe extern "C" fn bosdi_temporal_model_info_v2(
    model: u32,
    transitions: *mut usize,
    resist: *mut usize,
    react: *mut usize,
) -> i32 {
    let registry = OSDI_REGISTRY.read().unwrap();
    let Some(m) = registry.get(&model) else {
        return -1;
    };
    let Some(t) = &m.temporal else {
        return -7;
    };
    if transitions.is_null() || resist.is_null() || react.is_null() {
        return -2;
    }
    *transitions = t.transitions.len();
    *resist = m.num_resist_jac as usize;
    *react = m.num_react_jac as usize;
    0
}
/// SplitMix64 finalizer, low 32 bits; producer derives individual sites.
#[no_mangle]
pub extern "C" fn bosdi_temporal_entity_seed_v2(run: u64, entity: u64) -> u32 {
    let mut x = run ^ entity.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    (x ^ (x >> 31)) as u32
}
#[no_mangle]
pub unsafe extern "C" fn bosdi_temporal_create_v2(
    model: u32,
    count: usize,
    num_params: usize,
    params: *const f64,
    run_seed: u64,
    entities: *const u64,
    out: *mut u64,
    error: *mut BosdiCallError,
    callback: LogCallback,
    user: *mut c_void,
) -> i32 {
    if out.is_null() {
        return finish(bad(-2), error);
    }
    *out = 0;
    let mut store = STORE.write().unwrap();
    let registry = OSDI_REGISTRY.read().unwrap();
    let Some(m) = registry.get(&model) else {
        return finish(bad(-1), error);
    };
    if m.temporal.is_none() || m.delay_error.is_some() {
        return finish(bad(-7), error);
    }
    if count == 0
        || count > isize::MAX as usize / std::mem::size_of::<u64>()
        || entities.is_null()
        || entities as usize % std::mem::align_of::<u64>() != 0
        || m.param_lens.iter().any(|&n| n != 0)
        || num_params != m.param_flags.len()
        || count
            .checked_mul(num_params)
            .is_none_or(|n| n > isize::MAX as usize / 8)
        || count
            .checked_mul(m.instance_size)
            .is_none_or(|n| n > isize::MAX as usize)
        || count
            .checked_mul(m.model_size)
            .is_none_or(|n| n > isize::MAX as usize)
        || (num_params > 0
            && (params.is_null() || params as usize % std::mem::align_of::<f64>() != 0))
    {
        return finish(bad(-2), error);
    }
    let entities = std::slice::from_raw_parts(entities, count);
    let mut unique = std::collections::HashSet::new();
    if entities.iter().any(|id| !unique.insert(*id)) {
        return finish(diagnostic(-2, b"duplicate stable entity identity"), error);
    }
    let params = if num_params == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(params, count * num_params)
    };
    if params.iter().any(|p| !p.is_finite() && !p.is_nan()) {
        return finish(bad(-4), error);
    }
    let mut lanes: Vec<_> = (0..count)
        .map(|_| Lane {
            model: vec![0; m.model_size],
            instance: vec![0; m.instance_size],
            voltage: Vec::new(),
        })
        .collect();
    let config = configuration();
    let user = user as usize;
    let work = |(i, lane): (usize, &mut Lane)| {
        checked_runtime::scoped(None, i, callback, user, || {
            setup_device_seeded(
                m,
                &params[i * num_params..(i + 1) * num_params],
                &mut lane.model,
                &mut lane.instance,
                Some(bosdi_temporal_entity_seed_v2(run_seed, entities[i])),
                false,
            );
        })
    };
    let errors: Vec<_> = if config.parallel(count) {
        config
            .pool
            .install(|| lanes.par_iter_mut().enumerate().map(work).collect())
    } else {
        lanes.iter_mut().enumerate().map(work).collect()
    };
    if let Some(e) = errors.into_iter().find(|e| e.status != 0) {
        return finish(e, error);
    }
    let plans: Vec<_> = lanes
        .iter()
        .map(|l| handle_runtime::LanePlan::new(m, &l.instance))
        .collect();
    if plans.iter().any(|p| !delay_runtime::nodes_preserved(m, p)) {
        return finish(bad(-7), error);
    }
    let prepared = Preparation {
        model_id: model,
        lanes: lanes.clone(),
        plans,
        observed_workers: AtomicUsize::new(0),
    };
    let accepted = Snapshot {
        lanes,
        requests: vec![
            BosdiTemporalRequestV2 {
                bound_step: f64::INFINITY,
                discontinuity: -1,
                reserved: 0
            };
            count
        ],
        time: 0.0,
        initialized: false,
        finished: false,
    };
    let id = next();
    store.sessions.insert(
        id,
        Session {
            prepared,
            accepted,
            revision: 0,
        },
    );
    *out = id;
    finish(BosdiCallError::default(), error)
}
#[no_mangle]
pub extern "C" fn bosdi_temporal_free_v2(session: u64) {
    let mut store = STORE.write().unwrap();
    store.candidates.retain(|_, c| c.session != session);
    store.sessions.remove(&session);
}
#[no_mangle]
pub extern "C" fn bosdi_temporal_discard_v2(candidate: u64) {
    STORE.write().unwrap().candidates.remove(&candidate);
}

fn double(bytes: &[u8], off: usize) -> f64 {
    f64::from_ne_bytes(bytes[off..off + 8].try_into().unwrap())
}
fn put(bytes: &mut [u8], off: usize, value: f64) {
    bytes[off..off + 8].copy_from_slice(&value.to_ne_bytes());
}
fn request(t: &Metadata, bytes: &[u8], time: f64) -> Result<BosdiTemporalRequestV2, &'static [u8]> {
    let bound_step = t.bound.map_or(f64::INFINITY, |off| double(bytes, off));
    if !(bound_step == f64::INFINITY
        || (bound_step.is_finite()
            && bound_step > 0.0
            && time + bound_step > time
            && (time + bound_step).is_finite()))
    {
        return Err(b"invalid/unrepresentable next-interval bound_step");
    }
    let discontinuity = t.discontinuity.map_or(-1, |off| {
        i32::from_ne_bytes(bytes[off..off + 4].try_into().unwrap())
    });
    if discontinuity < -1 {
        return Err(b"invalid discontinuity request");
    }
    for offsets in &t.transitions {
        let v = offsets.map(|off| double(bytes, off));
        if v.iter().any(|v| !v.is_finite())
            || (v[0] != -1.0 && v[0] < 0.0)
            || v[1..4].iter().any(|v| *v < 0.0)
        {
            return Err(b"invalid transition slots");
        }
    }
    Ok(BosdiTemporalRequestV2 {
        bound_step,
        discontinuity,
        reserved: 0,
    })
}

#[no_mangle]
pub unsafe extern "C" fn bosdi_temporal_eval_v2(
    session: u64,
    parent: u64,
    buffers: *const BosdiBufferBinding,
    context: *const BosdiTemporalContextV2,
    residual: bool,
    drives: *const f64,
    drives_len: usize,
    out: *mut u64,
    error: *mut BosdiCallError,
    callback: LogCallback,
    user: *mut c_void,
) -> i32 {
    if out.is_null() {
        return finish(bad(-2), error);
    }
    *out = 0;
    let context = match BosdiTemporalContextV2::read(context) {
        Ok(c) => c,
        Err(e) => return finish(e, error),
    };
    let store = STORE.read().unwrap();
    let Some(s) = store.sessions.get(&session) else {
        return finish(bad(-1), error);
    };
    s.prepared.observed_workers.store(0, Ordering::Relaxed);
    let registry = OSDI_REGISTRY.read().unwrap();
    let m = &registry[&s.prepared.model_id];
    let t = m.temporal.as_ref().unwrap();
    let source = if parent == 0 {
        &s.accepted
    } else {
        let Some(p) = store.candidates.get(&parent) else {
            return finish(bad(-1), error);
        };
        if p.session != session || p.revision != s.revision || !p.ready {
            return finish(bad(-9), error);
        }
        &p.snapshot
    };
    if buffers.is_null()
        || !(*buffers).valid_count(s.prepared.lanes.len(), m)
        || source.finished
        || (!source.initialized
            && (context.events != INITIAL || context.abstime != 0.0 || context.dt != 0.0))
        || (source.initialized && context.events & INITIAL != 0)
        || context.abstime < source.time
        || (context.events & FINAL != 0 && (context.dt != 0.0 || context.abstime != source.time))
        || s.prepared.lanes.len().checked_mul(t.transitions.len()) != Some(drives_len)
        || drives_len > isize::MAX as usize / std::mem::size_of::<f64>()
        || (drives_len > 0
            && (drives.is_null() || drives as usize % std::mem::align_of::<f64>() != 0))
    {
        return finish(bad(-2), error);
    }
    let mut regions = (*buffers).regions().to_vec();
    regions.push((drives as usize, drives_len));
    if !handle_runtime::disjoint_regions(&regions, 8) {
        return finish(bad(-2), error);
    }
    let drives = if drives_len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(drives, drives_len)
    };
    if drives.iter().any(|v| !v.is_finite()) {
        return finish(bad(-4), error);
    }
    let b = (*buffers).buffers();
    let mut snapshot = source.clone();
    let revision = s.revision;
    let config = configuration();
    let user = user as usize;
    // Per-worker owned lane slices and scratch; caller's Jacobians are never
    // touched on residual-only calls, including finite checks.
    let work = |(i, (lane, req)): (usize, (&mut Lane, &mut BosdiTemporalRequestV2))| {
        scoped(context, i, callback, user, || {
            let voltage = handle_runtime::lane_input(b.voltages, i, m.num_all_nodes);
            if voltage.iter().any(|v| !v.is_finite()) {
                checked_runtime::phase(-4);
                checked_runtime::fail(b"nonfinite input");
                return;
            }
            lane.voltage = voltage.to_vec();
            for (j, offsets) in t.transitions.iter().enumerate() {
                put(
                    &mut lane.instance,
                    offsets[6],
                    drives[i * t.transitions.len() + j],
                );
            }
            let f = handle_runtime::lane_mut(b.currents, i, m.num_slots);
            let q = handle_runtime::lane_mut(b.charges, i, m.num_slots);
            let g = handle_runtime::lane_mut(
                b.conductances,
                i,
                if residual {
                    0
                } else {
                    m.num_resist_jac as usize
                },
            );
            let c = handle_runtime::lane_mut(
                b.capacitances,
                i,
                if residual {
                    0
                } else {
                    m.num_react_jac as usize
                },
            );
            f.fill(0.0);
            q.fill(0.0);
            g.fill(0.0);
            c.fill(0.0);
            SCRATCH.with(|scratch| {
                eval_device_from_setup(
                    m,
                    &mut lane.model,
                    &mut lane.instance,
                    voltage,
                    f,
                    g,
                    q,
                    c,
                    residual,
                    true,
                    &mut scratch.borrow_mut().small,
                    Some(&s.prepared.plans[i]),
                    false,
                )
            });
            if checked_runtime::failed() {
                return;
            }
            checked_runtime::phase(-4);
            if f.iter()
                .chain(q.iter())
                .chain(g.iter())
                .chain(c.iter())
                .any(|x| !x.is_finite())
            {
                checked_runtime::fail(b"nonfinite temporal output");
                return;
            }
            match request(t, &lane.instance, context.abstime) {
                Ok(r) => *req = r,
                Err(message) => checked_runtime::fail(message),
            }
        })
    };
    let parallel = config.parallel(snapshot.lanes.len());
    let workers: Vec<_> = (0..config.pool.current_num_threads())
        .map(|_| AtomicBool::new(false))
        .collect();
    let observe = |item| {
        workers[if parallel {
            rayon::current_thread_index().unwrap()
        } else {
            0
        }]
        .store(true, Ordering::Relaxed);
        work(item)
    };
    let errors: Vec<_> = if parallel {
        config.pool.install(|| {
            snapshot
                .lanes
                .par_iter_mut()
                .zip(snapshot.requests.par_iter_mut())
                .enumerate()
                .map(observe)
                .collect()
        })
    } else {
        snapshot
            .lanes
            .iter_mut()
            .zip(snapshot.requests.iter_mut())
            .enumerate()
            .map(observe)
            .collect()
    };
    if let Some(e) = errors.into_iter().find(|e| e.status != 0) {
        return finish(e, error);
    }
    s.prepared.observed_workers.store(
        workers.iter().filter(|w| w.load(Ordering::Relaxed)).count(),
        Ordering::Relaxed,
    );
    snapshot.time = context.abstime;
    snapshot.initialized = true;
    snapshot.finished = context.events & FINAL != 0;
    drop(registry);
    drop(store);
    let mut store = STORE.write().unwrap();
    if store
        .sessions
        .get(&session)
        .is_none_or(|s| s.revision != revision)
    {
        return finish(bad(-9), error);
    }
    let id = next();
    store.candidates.insert(
        id,
        Candidate {
            session,
            revision,
            snapshot,
            context,
            residual,
            ready: false,
        },
    );
    *out = id;
    finish(BosdiCallError::default(), error)
}

/// Validates accept on copies. A late lane failure leaves the token evaluated,
/// every accepted session unchanged, and no partly accepted candidate bytes.
#[no_mangle]
pub unsafe extern "C" fn bosdi_temporal_validate_v2(
    token: u64,
    error: *mut BosdiCallError,
    callback: LogCallback,
    user: *mut c_void,
) -> i32 {
    let mut store = STORE.write().unwrap();
    let Some(candidate) = store.candidates.get(&token) else {
        return finish(bad(-1), error);
    };
    let s = &store.sessions[&candidate.session];
    if candidate.revision != s.revision || candidate.context.role == ESTIMATOR || candidate.ready {
        return finish(bad(-9), error);
    }
    let registry = OSDI_REGISTRY.read().unwrap();
    let m = &registry[&s.prepared.model_id];
    let t = m.temporal.as_ref().unwrap();
    let mut snapshot = candidate.snapshot.clone();
    let context = candidate.context;
    let mut failure = BosdiCallError::default();
    for (i, lane) in snapshot.lanes.iter_mut().enumerate() {
        let e = scoped(context, i, callback, user as usize, || {
            checked_runtime::phase(-6);
            let mut volts = vec![0.0; m.num_slots];
            for (slot, &node) in m.slot_to_out.iter().enumerate() {
                if node >= 0 {
                    volts[slot] = lane.voltage[node as usize];
                }
            }
            let mut info = OsdiSimInfo {
                paras: OsdiSimParas {
                    names: m.simparam_name_ptrs.as_ptr() as *mut _,
                    vals: m.simparam_values.as_ptr() as *mut _,
                    names_str: std::ptr::null_mut(),
                    vals_str: std::ptr::null_mut(),
                },
                abstime: context.abstime,
                prev_solve: volts.as_mut_ptr(),
                prev_state: std::ptr::null_mut(),
                next_state: std::ptr::null_mut(),
                flags: evaluation_flags(m, candidate.residual),
                dt: context.dt,
            };
            if let Some(accept) = t.accept {
                accept(
                    lane.instance.as_mut_ptr().cast(),
                    lane.model.as_mut_ptr().cast(),
                    &mut info,
                );
            }
            if handle_runtime::LanePlan::new(m, &lane.instance).node_map
                != s.prepared.plans[i].node_map
                || lane.instance[m.collapsed_off..m.collapsed_off + m.collapsible_pairs.len()]
                    != s.prepared.lanes[i].instance
                        [m.collapsed_off..m.collapsed_off + m.collapsible_pairs.len()]
            {
                checked_runtime::fail(b"accept changed topology");
            }
            if request(t, &lane.instance, context.abstime).is_err() {
                checked_runtime::fail(b"accept produced invalid temporal slots");
            }
        });
        failure = checked_runtime::lowest(failure, e);
    }
    if failure.status != 0 {
        return finish(failure, error);
    }
    let candidate = store.candidates.get_mut(&token).unwrap();
    candidate.snapshot = snapshot;
    candidate.ready = true;
    finish(BosdiCallError::default(), error)
}

/// Caller performs its cancellation checkpoint immediately before this call.
/// Preflight every session, then only moves existing allocations; no callbacks.
#[no_mangle]
pub unsafe extern "C" fn bosdi_temporal_publish_v2(tokens: *const u64, count: usize) -> i32 {
    if count == 0
        || tokens.is_null()
        || tokens as usize % std::mem::align_of::<u64>() != 0
        || count > isize::MAX as usize / 8
    {
        return -2;
    }
    let tokens = std::slice::from_raw_parts(tokens, count);
    let Ok(mut store) = STORE.try_write() else {
        return -8;
    };
    for (i, token) in tokens.iter().enumerate() {
        let Some(c) = store.candidates.get(token) else {
            return -1;
        };
        let Some(s) = store.sessions.get(&c.session) else {
            return -1;
        };
        if !c.ready || c.revision != s.revision || s.revision == u64::MAX {
            return -9;
        }
        if tokens[..i]
            .iter()
            .any(|t| store.candidates[t].session == c.session)
        {
            return -2;
        }
    }
    for token in tokens {
        let c = store.candidates.remove(token).unwrap();
        let s = store.sessions.get_mut(&c.session).unwrap();
        s.accepted = c.snapshot;
        s.revision += 1;
    }
    // Every sibling/ancestor from the previous revision is invalidated and freed.
    let Store {
        sessions,
        candidates,
    } = &mut *store;
    candidates.retain(|_, c| {
        sessions
            .get(&c.session)
            .is_some_and(|s| c.revision == s.revision)
    });
    0
}
#[no_mangle]
pub unsafe extern "C" fn bosdi_temporal_observe_v2(
    session: u64,
    token: u64,
    requests: *mut BosdiTemporalRequestV2,
    count: usize,
    slots: *mut f64,
    slots_len: usize,
) -> i32 {
    let store = STORE.read().unwrap();
    let Some(s) = store.sessions.get(&session) else {
        return -1;
    };
    let snapshot = if token == 0 {
        &s.accepted
    } else {
        let Some(c) = store.candidates.get(&token) else {
            return -1;
        };
        if c.session != session || c.revision != s.revision {
            return -9;
        }
        &c.snapshot
    };
    let registry = OSDI_REGISTRY.read().unwrap();
    let t = registry[&s.prepared.model_id].temporal.as_ref().unwrap();
    if count != snapshot.lanes.len()
        || requests.is_null()
        || requests as usize % std::mem::align_of::<BosdiTemporalRequestV2>() != 0
        || count
            .checked_mul(t.transitions.len())
            .and_then(|n| n.checked_mul(7))
            != Some(slots_len)
        || (slots_len > 0 && (slots.is_null() || slots as usize % std::mem::align_of::<f64>() != 0))
    {
        return -2;
    }
    let Some(request_bytes) = count.checked_mul(std::mem::size_of::<BosdiTemporalRequestV2>())
    else {
        return -2;
    };
    let Some(slot_bytes) = slots_len.checked_mul(8) else {
        return -2;
    };
    if !handle_runtime::disjoint_regions(
        &[
            (requests as usize, request_bytes),
            (slots as usize, slot_bytes),
        ],
        1,
    ) {
        return -2;
    }
    std::ptr::copy_nonoverlapping(snapshot.requests.as_ptr(), requests, count);
    for (i, lane) in snapshot.lanes.iter().enumerate() {
        for (j, offsets) in t.transitions.iter().enumerate() {
            for k in 0..7 {
                *slots.add((i * t.transitions.len() + j) * 7 + k) =
                    double(&lane.instance, offsets[k]);
            }
        }
    }
    0
}
#[no_mangle]
pub extern "C" fn bosdi_temporal_observed_workers_v2(session: u64) -> usize {
    STORE
        .read()
        .unwrap()
        .sessions
        .get(&session)
        .map_or(0, |s| s.prepared.observed_workers.load(Ordering::Relaxed))
}
