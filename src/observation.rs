//! Opt-in checked-bound receipt. No model-specific cost interpretation.
use super::*;

pub(super) fn ns(d: std::time::Duration) -> u64 {
    d.as_nanos().min(u64::MAX as u128) as u64
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Work {
    pub attempted_lanes: u64,
    pub completed_lanes: u64,
    pub attempted_chunks: u64,
    pub completed_chunks: u64,
    pub restored_bytes: u64,
    pub cleared_entries: u64,
    pub eval_calls: u64,
    pub resist_residual_calls: u64,
    pub resist_jacobian_calls: u64,
    pub react_residual_calls: u64,
    pub react_jacobian_calls: u64,
    pub sum_ns: u64,
    pub max_ns: u64,
    pub overflow: u64,
}
impl Work {
    pub(super) fn merge(&mut self, b: Self) {
        macro_rules! add { ($($f:ident),*) => { $(
            let (n, overflow) = self.$f.overflowing_add(b.$f);
            self.$f = if overflow { u64::MAX } else { n };
            self.overflow |= u64::from(overflow);
        )* }; }
        add!(
            attempted_lanes,
            completed_lanes,
            attempted_chunks,
            completed_chunks,
            restored_bytes,
            cleared_entries,
            eval_calls,
            resist_residual_calls,
            resist_jacobian_calls,
            react_residual_calls,
            react_jacobian_calls,
            sum_ns
        );
        self.max_ns = self.max_ns.max(b.max_ns);
        self.overflow |= b.overflow;
    }
}

/// All fields have fixed-width units; context time is IEEE754 bits, not a count.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Receipt {
    pub version: u64,
    pub flags: u64,
    pub binding: u64,
    pub generation: u64,
    pub handle: u64,
    pub revision: u64,
    pub model: u64,
    pub requested_lanes: u64,
    pub requested_chunks: u64,
    pub pool_workers: u64,
    pub participating_workers: u64,
    pub parallel: u64,
    pub min_lanes: u64,
    pub min_chunk: u64,
    pub analysis: u64,
    pub options: u64,
    pub abstime_bits: u64,
    pub residual: u64,
    pub check_finite: u64,
    pub nodes_per_lane: u64,
    pub slots_per_lane: u64,
    pub states_per_lane: u64,
    pub resist_entries_per_lane: u64,
    pub react_entries_per_lane: u64,
    pub dispatch_ns: u64,
    pub work: Work,
}
impl Receipt {
    pub(super) fn record(
        &mut self,
        h: &OsdiBatchHandle,
        m: &LoadedOsdi,
        context: checked_runtime::BosdiEvalContext,
        residual: bool,
        check_finite: bool,
        config: &handle_runtime::Configuration,
        parallel: bool,
        workers: usize,
        work: Work,
        dispatch_ns: u64,
    ) {
        self.revision = h.revision;
        self.model = h.model_id as u64;
        self.requested_lanes = h.num_devices as u64;
        self.requested_chunks = if parallel {
            h.num_devices.div_ceil(config.min_chunk) as u64
        } else {
            1
        };
        self.pool_workers = config.pool.current_num_threads() as u64;
        self.participating_workers = workers as u64;
        self.parallel = u64::from(parallel);
        self.min_lanes = config.min_lanes as u64;
        self.min_chunk = config.min_chunk as u64;
        self.analysis = context.analysis as u64;
        self.options = context.options as u64;
        self.abstime_bits = context.abstime.to_bits();
        self.residual = u64::from(residual);
        self.check_finite = u64::from(check_finite);
        self.nodes_per_lane = m.num_all_nodes as u64;
        self.slots_per_lane = m.num_slots as u64;
        self.states_per_lane = m.num_states as u64;
        self.resist_entries_per_lane = m.num_resist_jac as u64;
        self.react_entries_per_lane = m.num_react_jac as u64;
        self.dispatch_ns = dispatch_ns;
        self.work = work;
    }
}

/// 0 = unsupported version; 2 = counters, 1 = optional chunk/dispatch clocks.
#[no_mangle]
pub extern "C" fn bosdi_observation_capabilities(version: u32) -> u64 {
    if version == 1 {
        3
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn saturating_receipt_reduction() {
        let mut a = Work {
            attempted_lanes: u64::MAX,
            sum_ns: u64::MAX,
            max_ns: 7,
            ..Default::default()
        };
        a.merge(Work {
            attempted_lanes: 1,
            sum_ns: 1,
            max_ns: 11,
            ..Default::default()
        });
        assert_eq!(
            (a.attempted_lanes, a.sum_ns, a.max_ns, a.overflow),
            (u64::MAX, u64::MAX, 11, 1)
        );
        assert_eq!(bosdi_observation_capabilities(1), 3);
        assert_eq!(bosdi_observation_capabilities(2), 0);
    }
}
