//! OSDI compatibility records. See include/OSDI-NOTICE.
use super::*;
use std::mem::{offset_of, size_of};
pub const CURRENT_TAG: &str = "osdi-0.5-c8f7a30143e8ac28cc68819879ba1f8b2f12e535";
// These bits describe metadata, not analysis or purity certificates.
pub(super) const MODULEFLAG_ABSTIME: u32 = 1;
pub(super) const MODULEFLAG_COMPACT: u32 = 16;
pub(super) const MODULEFLAG_HIDDEN_STATE: u32 = 2;
pub(super) const MODULEFLAG_INITIAL_STEP: u32 = 4;
pub(super) const MODULEFLAG_FINAL_STEP: u32 = 8;
pub(super) const MODULE_FLAGS: u32 = MODULEFLAG_ABSTIME | MODULEFLAG_HIDDEN_STATE
    | MODULEFLAG_INITIAL_STEP | MODULEFLAG_FINAL_STEP | MODULEFLAG_COMPACT;
pub(super) const JACOBIAN_ENTRY_RESIST: u32 = 4;
pub(super) const JACOBIAN_ENTRY_REACT: u32 = 8;
pub(super) const JACOBIAN_ENTRY_RESIST_CONST: u32 = 1;
pub(super) const JACOBIAN_ENTRY_REACT_CONST: u32 = 2;
pub(super) const JACOBIAN_ENTRY_RESIST_WEAK_CONST: u32 = 16;
pub(super) const JACOBIAN_ENTRY_REACT_WEAK_CONST: u32 = 32;
pub(super) const JACOBIAN_FLAGS: u32 = JACOBIAN_ENTRY_RESIST
    | JACOBIAN_ENTRY_REACT
    | JACOBIAN_ENTRY_RESIST_CONST
    | JACOBIAN_ENTRY_REACT_CONST
    | JACOBIAN_ENTRY_RESIST_WEAK_CONST
    | JACOBIAN_ENTRY_REACT_WEAK_CONST;

/// Selection is caller policy, never inferred from descriptor size.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Adapter {
    Legacy04,
    Legacy05,
    Current,
    CurrentTemporal,
}
impl Adapter {
    pub(super) fn accepts(self, stride: usize) -> bool {
        match self {
            Self::Legacy04 => stride == LEGACY04_SIZE || stride == LEGACY04_PACKED_SIZE,
            Self::Legacy05 => stride == LEGACY05_SIZE || stride == LEGACY05_PACKED_SIZE,
            Self::Current | Self::CurrentTemporal => stride == CURRENT_SIZE,
        }
    }
}
#[repr(C)]
pub(super) struct Descriptor {
    pub name: *const c_void,
    pub num_nodes: u32,
    pub num_terminals: u32,
    pub nodes: *const c_void,
    pub num_jacobian_entries: u32,
    pub jacobian_entries: *const c_void,
    pub num_collapsible: u32,
    pub collapsible: *const c_void,
    pub collapsed_offset: u32,
    pub noise_sources: *const c_void,
    pub num_noise_src: u32,
    pub num_params: u32,
    pub num_instance_params: u32,
    pub num_opvars: u32,
    pub param_opvar: *const c_void,
    pub node_mapping_offset: u32,
    pub jacobian_ptr_resist_offset: u32,
    pub num_states: u32,
    pub state_idx_off: u32,
    pub bound_step_offset: u32,
    pub instance_size: u32,
    pub model_size: u32,
    pub access: *const c_void,
    pub setup_model: *const c_void,
    pub setup_instance: *const c_void,
    pub eval: *const c_void,
    pub load_noise: *const c_void,
    pub load_residual_resist: *const c_void,
    pub load_residual_react: *const c_void,
    pub load_limit_rhs_resist: *const c_void,
    pub load_limit_rhs_react: *const c_void,
    pub load_spice_rhs_dc: *const c_void,
    pub load_spice_rhs_tran: *const c_void,
    pub load_jacobian_resist: *const c_void,
    pub load_jacobian_react: *const c_void,
    pub load_jacobian_tran: *const c_void,
    pub given_flag_model: *const c_void,
    pub given_flag_instance: *const c_void,
    pub num_resistive_jacobian_entries: u32,
    pub num_reactive_jacobian_entries: u32,
    pub write_jacobian_array_resist: *const c_void,
    pub write_jacobian_array_react: *const c_void,
    pub num_inputs: u32,
    pub inputs: *const c_void,
    pub load_jacobian_with_offset_resist: *const c_void,
    pub load_jacobian_with_offset_react: *const c_void,
    pub unknown_nature: *const c_void,
    pub residual_nature: *const c_void,
    pub noise_source_type: *const c_void,
    pub load_noise_params: *const c_void,
    pub module_flags: u32,
    pub absdelay_count: u32,
    pub absdelays: *const c_void,
    pub jacobian_values: *const c_void,
    pub accept: *const c_void,
    pub transition_count: u32,
    pub transitions: *const c_void,
    pub discontinuity_offset: u32,
}
pub(super) const CURRENT_SIZE: usize = size_of::<Descriptor>();
pub(super) const LEGACY04_SIZE: usize = offset_of!(Descriptor, module_flags);
#[repr(C)]
struct Legacy04Packed {
    prefix: [u8; LEGACY04_SIZE],
    jacobian_values: *const c_void,
}
pub(super) const LEGACY04_PACKED_SIZE: usize = size_of::<Legacy04Packed>();
pub(super) const LEGACY05_SIZE: usize = offset_of!(Descriptor, jacobian_values);
pub(super) const LEGACY05_PACKED_SIZE: usize = offset_of!(Descriptor, accept);

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    #[test]
    fn current_layout_matches_independent_c_compiler() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let dir = root.join("build/current-layout-test");
        std::fs::create_dir_all(&dir).unwrap();
        let header = std::env::var("BOSDI_REFERENCE_HEADER")
            .unwrap_or_else(|_| root.join("include/osdi_current.h").display().to_string());
        let mut source = format!(
            "#include <stdio.h>\n#include <stddef.h>\n#include \"{}\"\nint main(void) {{\n",
            header
        );
        let mut expected = Vec::new();
        macro_rules! layout {
            ($rust:ty, $c:ident, $($field:ident),* $(,)?) => {
                expected.extend([size_of::<$rust>(), std::mem::align_of::<$rust>()]);
                source.push_str(concat!("printf(\"%zu %zu \", sizeof(", stringify!($c), "), _Alignof(", stringify!($c), "));\n"));
                $(expected.push(offset_of!($rust, $field));
                source.push_str(concat!("printf(\"%zu \", offsetof(", stringify!($c), ", ", stringify!($field), "));\n"));)*
            }
        }
        layout!(
            Descriptor,
            OsdiDescriptor,
            name,
            num_nodes,
            num_terminals,
            nodes,
            num_jacobian_entries,
            jacobian_entries,
            num_collapsible,
            collapsible,
            collapsed_offset,
            noise_sources,
            num_noise_src,
            num_params,
            num_instance_params,
            num_opvars,
            param_opvar,
            node_mapping_offset,
            jacobian_ptr_resist_offset,
            num_states,
            state_idx_off,
            bound_step_offset,
            instance_size,
            model_size,
            access,
            setup_model,
            setup_instance,
            eval,
            load_noise,
            load_residual_resist,
            load_residual_react,
            load_limit_rhs_resist,
            load_limit_rhs_react,
            load_spice_rhs_dc,
            load_spice_rhs_tran,
            load_jacobian_resist,
            load_jacobian_react,
            load_jacobian_tran,
            given_flag_model,
            given_flag_instance,
            num_resistive_jacobian_entries,
            num_reactive_jacobian_entries,
            write_jacobian_array_resist,
            write_jacobian_array_react,
            num_inputs,
            inputs,
            load_jacobian_with_offset_resist,
            load_jacobian_with_offset_react,
            unknown_nature,
            residual_nature,
            noise_source_type,
            load_noise_params,
            module_flags,
            absdelay_count,
            absdelays,
            jacobian_values,
            accept,
            transition_count,
            transitions,
            discontinuity_offset
        );
        layout!(
            OsdiSimInfo,
            OsdiSimInfo,
            paras,
            abstime,
            prev_solve,
            prev_state,
            next_state,
            flags,
            dt
        );
        layout!(
            OsdiInitInfo,
            OsdiInitInfo,
            flags,
            num_errors,
            errors,
            entity_seed
        );
        layout!(
            OsdiParamOpvar,
            OsdiParamOpvar,
            name,
            num_alias,
            description,
            units,
            flags,
            len
        );
        layout!(
            metadata::Nature,
            OsdiNature,
            name,
            parent,
            ddt,
            idt,
            attr_start,
            num_attr
        );
        layout!(
            metadata::Discipline,
            OsdiDiscipline,
            name,
            flow,
            potential,
            domain,
            attr_start,
            num_flow_attr,
            num_potential_attr,
            num_user_attr
        );
        layout!(metadata::Attribute, OsdiAttribute, name, value_type, value);
        source.push_str(&format!("#include \"{}\"\n", root.join("include/bosdi_runtime.h").display()));
        layout!(temporal_runtime::BosdiTemporalContextV2, BosdiTemporalContextV2,
            abi_version, struct_size, analysis, options, abstime, dt, events, role);
        layout!(temporal_runtime::BosdiTemporalRequestV2, BosdiTemporalRequestV2,
            bound_step, discontinuity, reserved);
        expected.extend([size_of::<[u32; 7]>(), std::mem::align_of::<[u32; 7]>()]);
        source.push_str("printf(\"%zu %zu \" , sizeof(OsdiTransition), _Alignof(OsdiTransition));\n");
        for (index, field) in ["tbegin_offset", "tr_offset", "tf_offset", "time_tol_offset", "input_pending_offset", "input_accepted_offset", "output_offset"].iter().enumerate() {
            expected.push(index * size_of::<u32>());
            source.push_str(&format!("printf(\"%zu \", offsetof(OsdiTransition, {field}));\n"));
        }

        source.push_str("return 0; }");
        let path = dir.join("layout.c");
        std::fs::write(&path, source).unwrap();
        let binary = dir.join("layout");
        assert!(
            std::process::Command::new(std::env::var("CC").unwrap_or_else(|_| "cc".into()))
                .args(["-std=c11"])
                .arg(path)
                .arg("-o")
                .arg(&binary)
                .status()
                .unwrap()
                .success()
        );
        let result = std::process::Command::new(binary).output().unwrap();
        assert!(result.status.success());
        let actual: Vec<usize> = std::str::from_utf8(&result.stdout)
            .unwrap()
            .split_whitespace()
            .map(|v| v.parse().unwrap())
            .collect();
        assert_eq!(expected, actual);
    }
}
