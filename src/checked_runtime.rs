//! Versioned, opt-in embedder calls. Provider diagnostics are scoped to a lane
//! on the executing thread, never to a process-wide counter or mutable model.
use super::*;
use handle_runtime::{BosdiBufferBinding, Buffers};

pub(super) const AC_WITHOUT_STATIC: u32 = 4;
pub(super) const DELAY_INPUT_SCOPE: u32 = 8;
/// Optional explicit context flags; capability 64 and this symbol gate them.
#[no_mangle]
pub extern "C" fn bosdi_runtime_context_options() -> u32 {
    3 | AC_WITHOUT_STATIC | DELAY_INPUT_SCOPE
}

fn finite_delay_inputs(
    m: &LoadedOsdi,
    plan: &handle_runtime::LanePlan,
    f: &[f64],
    q: &[f64],
    g: &[f64],
    c: &[f64],
) -> bool {
    let input_row = |row: usize| m.delays.iter().any(|d| d.y_node as usize == row);
    m.delays
        .iter()
        .all(|d| f[d.y_node as usize].is_finite() && q[d.y_node as usize].is_finite())
        && [(g, &plan.resist_targets), (c, &plan.react_targets)]
            .into_iter()
            .all(|(values, targets)| {
                values.iter().zip(targets).all(|(v, t)| {
                    t.is_none_or(|t| !input_row(t / m.num_all_nodes) || v.is_finite())
                })
            })
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BosdiEvalContext {
    pub analysis: u32,
    pub options: u32,
    pub abstime: f64,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BosdiCallError {
    pub status: i32,
    pub lane: usize,
    pub message: [c_char; 256],
}
impl Default for BosdiCallError {
    fn default() -> Self {
        Self {
            status: 0,
            lane: usize::MAX,
            message: [0; 256],
        }
    }
}
pub type LogCallback = Option<unsafe extern "C" fn(*mut c_void, usize, *const c_char, u32)>;
#[derive(Clone, Copy)]
struct Call {
    context: Option<BosdiEvalContext>,
    error: BosdiCallError,
    phase: i32,
    callback: LogCallback,
    user: usize,
}
thread_local! { static CALL: RefCell<Option<Call>> = const { RefCell::new(None) }; }
pub(super) fn scoped(
    context: Option<BosdiEvalContext>,
    lane: usize,
    callback: LogCallback,
    user: usize,
    work: impl FnOnce(),
) -> BosdiCallError {
    struct Restore(Option<Call>);
    impl Drop for Restore {
        fn drop(&mut self) {
            CALL.with(|c| *c.borrow_mut() = self.0);
        }
    }
    let old = CALL.with(|c| {
        c.replace(Some(Call {
            context,
            error: BosdiCallError {
                lane,
                ..Default::default()
            },
            phase: -5,
            callback,
            user,
        }))
    });
    let _restore = Restore(old);
    work();
    CALL.with(|c| {
        let error = c.borrow().as_ref().unwrap().error;
        if error.status == 0 {
            BosdiCallError::default()
        } else {
            error
        }
    })
}
pub(super) fn context(default_analysis: u32) -> (u32, u32, f64) {
    CALL.with(|c| {
        c.borrow()
            .as_ref()
            .and_then(|c| c.context)
            .map_or((default_analysis, 0, 0.0), |c| {
                (c.analysis, c.options, c.abstime)
            })
    })
}
pub(super) fn phase(phase: i32) {
    CALL.with(|c| {
        if let Some(c) = c.borrow_mut().as_mut() {
            c.phase = phase;
        }
    });
}
pub(super) fn fail(message: &[u8]) {
    CALL.with(|c| {
        if let Some(c) = c.borrow_mut().as_mut() {
            if c.error.status == 0 {
                c.error.status = c.phase;
                for (dst, &src) in c.error.message.iter_mut().take(255).zip(message) {
                    *dst = src as c_char;
                }
            }
        }
    });
}
pub(super) fn failed() -> bool {
    CALL.with(|c| c.borrow().as_ref().is_some_and(|c| c.error.status != 0))
}
pub(super) unsafe fn log(msg: *const c_char, level: u32) {
    if level & 7 >= 4 {
        fail(if msg.is_null() {
            b"OSDI error log"
        } else {
            CStr::from_ptr(msg).to_bytes()
        });
    }
    // Release the TLS borrow before invoking caller code.
    let call = CALL.with(|c| *c.borrow());
    if let Some(c) = call {
        if let Some(callback) = c.callback {
            callback(c.user as *mut c_void, c.error.lane, msg, level);
        }
    }
}
pub(super) fn setup_failed(init: &OsdiInitInfo) -> bool {
    if init.flags != 0 || init.num_errors != 0 {
        fail(b"OSDI setup failed");
    }
    failed()
}
pub(super) fn eval_failed(status: u32) -> bool {
    // LIM is an informational convergence bit; fatal/finish/stop are failures
    // for a numerical host. Preserve unrecognized bits as failures too.
    if status & !1 != 0 {
        fail(b"OSDI eval returned failure status");
    }
    failed()
}
pub(super) unsafe fn finish(error: BosdiCallError, out: *mut BosdiCallError) -> i32 {
    if !out.is_null() {
        *out = error;
    }
    error.status
}
fn invalid() -> BosdiCallError {
    BosdiCallError {
        status: -2,
        ..Default::default()
    }
}
#[no_mangle]
pub extern "C" fn bosdi_runtime_abi_version() -> u32 {
    1
}

/// Reject live handles; registry readers keep the library alive during calls.
#[no_mangle]
pub extern "C" fn bosdi_free_model(id: u32) -> bool {
    // Never wait while holding either lock. Evaluators and setup publication
    // acquire handles before the registry.
    let Ok(handles) = HANDLES.try_write() else {
        return false;
    };
    if handles.values().any(|h| h.model_id == id) {
        return false;
    }
    let Some(_temporal_guard) = temporal_runtime::unload_guard(id) else { return false; };
    let Ok(mut registry) = OSDI_REGISTRY.try_write() else {
        return false;
    };
    registry.remove(&id).is_some()
}
#[no_mangle]
pub unsafe extern "C" fn bosdi_handle_node_maps(
    handle: u64,
    count: usize,
    nodes: usize,
    out: *mut i32,
) -> i32 {
    let handles = HANDLES.read().unwrap();
    let Some(h) = handles.get(&handle) else {
        return -1;
    };
    if count != h.num_devices || out.is_null() {
        return -2;
    }
    let registry = OSDI_REGISTRY.read().unwrap();
    let Some(m) = registry.get(&h.model_id) else {
        return -1;
    };
    if nodes != m.num_all_nodes {
        return -2;
    }
    for (lane, plan) in h.plans.iter().enumerate() {
        for (node, &slot) in plan.node_map.iter().enumerate() {
            *out.add(lane * nodes + node) = if slot == nodes as i32 { -1 } else { slot };
        }
    }
    0
}
#[no_mangle]
pub unsafe extern "C" fn bosdi_setup_batch_checked(
    model_id: u32,
    count: usize,
    num_params: usize,
    params: *const f64,
    out_handle: *mut u64,
    error: *mut BosdiCallError,
    callback: LogCallback,
    user: *mut c_void,
) -> i32 {
    setup_batch_checked_elements(model_id, count, num_params, params, out_handle, error, callback, user, false)
}

pub(super) unsafe fn setup_batch_checked_elements(
    model_id: u32,
    count: usize,
    num_params: usize,
    params: *const f64,
    out_handle: *mut u64,
    error: *mut BosdiCallError,
    callback: LogCallback,
    user: *mut c_void,
    elements: bool,
) -> i32 {
    if !out_handle.is_null() {
        *out_handle = 0;
    }
    let registry = OSDI_REGISTRY.read().unwrap();
    let Some(m) = registry.get(&model_id) else {
        return finish(
            BosdiCallError {
                status: -1,
                ..Default::default()
            },
            error,
        );
    };
    if out_handle.is_null()
        || count == 0
        || num_params != parameter_runtime::width(m)
        || (!elements && m.param_lens.iter().any(|&n| n != 0))
        || count.checked_mul(num_params).is_none()
        || count.checked_mul(m.model_size).is_none()
        || count.checked_mul(m.instance_size).is_none()
        || (num_params > 0 && params.is_null())
    {
        return finish(invalid(), error);
    }
    if m.temporal.is_some() { return finish(diagnostic(-7, b"temporal registration requires ABI 2"), error); }
    if let Some(message) = &m.delay_error {
        return finish(diagnostic(-7, message.as_bytes()), error);
    }
    let params = if num_params == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(params, count * num_params)
    };
    let mut models = vec![0; count * m.model_size];
    let mut instances = vec![0; count * m.instance_size];
    let user = user as usize;
    let config = configuration();
    let work = |(lane, (model, instance)): (usize, (&mut [u8], &mut [u8]))| {
        scoped(None, lane, callback, user, || {
            setup_device_seeded(
                m,
                &params[lane * num_params..(lane + 1) * num_params],
                model,
                instance,
                None,
                elements,
            )
        })
    };
    let errors: Vec<_> = config.pool.install(|| {
        if config.parallel(count) {
            models
                .par_chunks_mut(m.model_size)
                .zip(instances.par_chunks_mut(m.instance_size))
                .enumerate()
                .with_min_len(config.min_chunk)
                .map(work)
                .collect()
        } else {
            models
                .chunks_mut(m.model_size)
                .zip(instances.chunks_mut(m.instance_size))
                .enumerate()
                .map(work)
                .collect()
        }
    });
    if let Some(e) = errors.into_iter().find(|e| e.status != 0) {
        return finish(e, error);
    }
    let plans: Vec<_> = instances
        .chunks(m.instance_size)
        .map(|i| handle_runtime::LanePlan::new(m, i))
        .collect();
    for (lane, plan) in plans.iter().enumerate() {
        if !delay_runtime::nodes_preserved(m, plan) {
            return finish(
                BosdiCallError {
                    status: -7,
                    lane,
                    ..Default::default()
                },
                error,
            );
        }
    }
    drop(registry);
    let mut handles = HANDLES.write().unwrap();
    if !OSDI_REGISTRY.read().unwrap().contains_key(&model_id) {
        return finish(
            BosdiCallError {
                status: -1,
                ..Default::default()
            },
            error,
        );
    }
    let mut next = NEXT_HANDLE_ID.write().unwrap();
    let id = *next;
    *next += 1;
    handles.insert(
        id,
        OsdiBatchHandle {
            model_id,
            num_devices: count,
            observed_workers: std::sync::atomic::AtomicUsize::new(0),
            revision: 0,
            model_data_flat: models,
            inst_data_flat: instances,
            parallel_policy: RwLock::new(None),
            qualified_work: std::sync::Mutex::new(None),
            plans,
        },
    );
    *out_handle = id;
    finish(BosdiCallError::default(), error)
}

/// Shared checked path uses restored snapshots even for qualified handles.
/// This makes context changes independent of any cached provider workspace.
pub(super) unsafe fn evaluate(
    h: &OsdiBatchHandle,
    m: &LoadedOsdi,
    buffers: BosdiBufferBinding,
    context: BosdiEvalContext,
    residual: bool,
    check_finite: bool,
    callback: LogCallback,
    user: usize,
) -> BosdiCallError {
    evaluate_delays(
        h,
        m,
        buffers,
        context,
        residual,
        check_finite,
        callback,
        user,
        0,
    )
}

pub(super) unsafe fn evaluate_delays(
    h: &OsdiBatchHandle,
    m: &LoadedOsdi,
    buffers: BosdiBufferBinding,
    context: BosdiEvalContext,
    residual: bool,
    check_finite: bool,
    callback: LogCallback,
    user: usize,
    delays: usize,
) -> BosdiCallError {
    evaluate_observed::<false>(
        h,
        m,
        buffers,
        context,
        residual,
        check_finite,
        callback,
        user,
        delays,
        0,
        std::ptr::null_mut(),
    )
}

pub(super) unsafe fn evaluate_observed<const OBSERVE: bool>(
    h: &OsdiBatchHandle,
    m: &LoadedOsdi,
    buffers: BosdiBufferBinding,
    context: BosdiEvalContext,
    residual: bool,
    check_finite: bool,
    callback: LogCallback,
    user: usize,
    delays: usize,
    flags: u64,
    output: *mut observation::Receipt,
) -> BosdiCallError {
    use std::sync::atomic::{AtomicBool, Ordering};
    // One cache line per participating worker avoids observer false sharing.
    #[repr(align(64))]
    struct Seen(AtomicBool);
    thread_local! { static WORKERS: RefCell<Vec<Seen>> = const { RefCell::new(Vec::new()) }; }
    h.observed_workers.store(0, Ordering::Relaxed);
    if context.analysis > 2
        || context.options & !bosdi_runtime_context_options() != 0
        || (context.options & AC_WITHOUT_STATIC != 0 && context.analysis != 1)
        || (context.options & DELAY_INPUT_SCOPE != 0
            && (m.delays.is_empty() || residual || delays == 0))
        || !context.abstime.is_finite()
        || context.abstime < 0.0
        || !buffers.valid(h, m)
    {
        return invalid();
    }
    if let Some(message) = &m.delay_error {
        return diagnostic(-7, message.as_bytes());
    }
    let b: Buffers = buffers.buffers();
    let config = handle_runtime::configuration_for_handle(h, &configuration());
    WORKERS.with(|workers| {
        let mut workers = workers.borrow_mut();
        workers.resize_with(config.pool.current_num_threads(), || {
            Seen(AtomicBool::new(false))
        });
        for w in workers.iter() {
            w.0.store(false, Ordering::Relaxed);
        }
        let workers = workers.as_slice();
        let parallel = config.parallel(h.num_devices);
        let timed = OBSERVE && flags & 1 != 0;
        let dispatch_start = timed.then(std::time::Instant::now);
        let work = |range: std::ops::Range<usize>, observed: &mut observation::Work| {
            if OBSERVE {
                observed.attempted_chunks = 1;
            }
            workers[if parallel {
                rayon::current_thread_index().unwrap()
            } else {
                0
            }]
            .0
            .store(true, Ordering::Relaxed);
            let result = SCRATCH.with(|cell| {
                let mut scratch = cell.borrow_mut();
                let mut result = BosdiCallError::default();
                for lane in range {
                    if OBSERVE {
                        observed.merge(observation::Work {
                            attempted_lanes: 1,
                            restored_bytes: (m.model_size as u64)
                                .saturating_add(m.instance_size as u64),
                            cleared_entries: 2 * m.num_slots as u64
                                + if residual {
                                    0
                                } else {
                                    m.num_resist_jac as u64 + m.num_react_jac as u64
                                },
                            ..Default::default()
                        });
                    }
                    let error = scoped(Some(context), lane, callback, user, || {
                        scratch.model_data.clear();
                        scratch.model_data.extend_from_slice(
                            &h.model_data_flat[lane * m.model_size..(lane + 1) * m.model_size],
                        );
                        scratch.inst_data.clear();
                        scratch.inst_data.extend_from_slice(
                            &h.inst_data_flat[lane * m.instance_size..(lane + 1) * m.instance_size],
                        );
                        let EvalScratch {
                            model_data,
                            inst_data,
                            small,
                        } = &mut *scratch;
                        let cur = handle_runtime::lane_mut(b.currents, lane, m.num_slots);
                        let chg = handle_runtime::lane_mut(b.charges, lane, m.num_slots);
                        let g = if residual {
                            0
                        } else {
                            m.num_resist_jac as usize
                        };
                        let c = if residual {
                            0
                        } else {
                            m.num_react_jac as usize
                        };
                        let cond = handle_runtime::lane_mut(b.conductances, lane, g);
                        let cap = handle_runtime::lane_mut(b.capacitances, lane, c);
                        cur.fill(0.0);
                        chg.fill(0.0);
                        cond.fill(0.0);
                        cap.fill(0.0);
                        let callbacks = eval_device_observed::<OBSERVE>(
                            m,
                            model_data,
                            inst_data,
                            handle_runtime::lane_input(b.voltages, lane, m.num_all_nodes),
                            cur,
                            cond,
                            chg,
                            cap,
                            residual,
                            true,
                            small,
                            Some(&h.plans[lane]),
                            false,
                        );
                        if OBSERVE {
                            observed.merge(callbacks);
                        }
                        if delays != 0 {
                            for (index, delay) in m.delays.iter().enumerate() {
                                *(delays as *mut f64).add(lane * m.delays.len() + index) =
                                    delay.duration(inst_data);
                            }
                        }
                        if check_finite {
                            let finite = if context.options & DELAY_INPUT_SCOPE != 0 {
                                finite_delay_inputs(m, &h.plans[lane], cur, chg, cond, cap)
                            } else {
                                cur.iter()
                                    .chain(chg.iter())
                                    .chain(cond.iter())
                                    .chain(cap.iter())
                                    .all(|x| x.is_finite())
                            };
                            if !finite {
                                phase(-4);
                                fail(b"non-finite OSDI output");
                            }
                        }
                    });
                    // Successful lanes need not copy a full error record.
                    if error.status != 0 {
                        result = lowest(result, error);
                    } else if OBSERVE {
                        observed.completed_lanes += 1;
                    }
                }
                result
            });
            result
        };
        let chunk = config.min_chunk;
        let (result, observed) = if OBSERVE {
            let measured = |range: std::ops::Range<usize>| {
                let start = timed.then(std::time::Instant::now);
                let mut observed = observation::Work::default();
                let result = work(range, &mut observed);
                observed.completed_chunks = u64::from(result.status == 0);
                if let Some(start) = start {
                    observed.sum_ns = observation::ns(start.elapsed());
                    observed.max_ns = observed.sum_ns;
                }
                (result, observed)
            };
            if parallel {
                config.pool.install(|| {
                    (0..h.num_devices.div_ceil(chunk))
                        .into_par_iter()
                        .map(|task| measured(task * chunk..((task + 1) * chunk).min(h.num_devices)))
                        .reduce(
                            || (BosdiCallError::default(), observation::Work::default()),
                            |(a, mut ca), (b, cb)| {
                                ca.merge(cb);
                                (lowest(a, b), ca)
                            },
                        )
                })
            } else {
                measured(0..h.num_devices)
            }
        } else {
            let ordinary = |range| work(range, &mut observation::Work::default());
            let result = if parallel {
                config.pool.install(|| {
                    (0..h.num_devices.div_ceil(chunk))
                        .into_par_iter()
                        .map(|task| ordinary(task * chunk..((task + 1) * chunk).min(h.num_devices)))
                        .reduce(BosdiCallError::default, lowest)
                })
            } else {
                ordinary(0..h.num_devices)
            };
            (result, observation::Work::default())
        };
        let participating = workers
            .iter()
            .filter(|w| w.0.load(Ordering::Relaxed))
            .count();
        if OBSERVE {
            (*output).record(
                h,
                m,
                context,
                residual,
                check_finite,
                &config,
                parallel,
                participating,
                observed,
                dispatch_start
                    .map(|s| observation::ns(s.elapsed()))
                    .unwrap_or(0),
            );
        }
        if result.status == 0 {
            h.observed_workers.store(participating, Ordering::Relaxed);
        }
        result
    })
}

#[no_mangle]
pub unsafe extern "C" fn bosdi_eval_handle_checked(
    handle: u64,
    buffers: *const BosdiBufferBinding,
    context: *const BosdiEvalContext,
    residual: bool,
    check_finite: bool,
    error: *mut BosdiCallError,
    callback: LogCallback,
    user: *mut c_void,
) -> i32 {
    if buffers.is_null() || context.is_null() {
        if let Some(h) = HANDLES.read().unwrap().get(&handle) {
            h.observed_workers
                .store(0, std::sync::atomic::Ordering::Relaxed);
        }
        return finish(invalid(), error);
    }
    let handles = HANDLES.read().unwrap();
    let Some(h) = handles.get(&handle) else {
        return finish(
            BosdiCallError {
                status: -1,
                ..Default::default()
            },
            error,
        );
    };
    let registry = OSDI_REGISTRY.read().unwrap();
    let Some(m) = registry.get(&h.model_id) else {
        return finish(invalid(), error);
    };
    finish(
        evaluate(
            h,
            m,
            *buffers,
            *context,
            residual,
            check_finite,
            callback,
            user as usize,
        ),
        error,
    )
}

pub(super) fn lowest(a: BosdiCallError, b: BosdiCallError) -> BosdiCallError {
    if a.status == 0 || (b.status != 0 && b.lane < a.lane) {
        b
    } else {
        a
    }
}

pub(super) fn diagnostic(status: i32, message: &[u8]) -> BosdiCallError {
    let mut error = BosdiCallError {
        status,
        ..Default::default()
    };
    for (dst, &src) in error.message.iter_mut().take(255).zip(message) {
        *dst = src as c_char;
    }
    error
}
