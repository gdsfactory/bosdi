//! Owned current-producer coordinate metadata. No runtime/model implementation.
use super::*;

#[repr(C)]
pub(super) struct Nature {
    pub(super) name: *const c_char,
    pub(super) parent: u32,
    pub(super) ddt: u32,
    pub(super) idt: u32,
    pub(super) attr_start: u32,
    pub(super) num_attr: u32,
}
#[repr(C)]
pub(super) struct Discipline {
    pub(super) name: *const c_char,
    pub(super) flow: u32,
    pub(super) potential: u32,
    pub(super) domain: u32,
    pub(super) attr_start: u32,
    pub(super) num_flow_attr: u32,
    pub(super) num_potential_attr: u32,
    pub(super) num_user_attr: u32,
}
#[repr(C)]
pub(super) union Value {
    string: *const c_char,
    integer: i32,
    real: f64,
}
#[repr(C)]
pub(super) struct Attribute {
    pub(super) name: *const c_char,
    pub(super) value_type: u32,
    pub(super) value: Value,
}

pub(super) struct Coordinate {
    nature: u32,
    base: u32,
    ddt: u32,
    idt: u32,
    domain: u32,
    text: [String; 3],
    attributes: Vec<(String, u32, String, f64)>,
}
unsafe fn string(p: *const c_char) -> Result<String, String> {
    if p.is_null() {
        return Err("null nature metadata string".into());
    }
    CStr::from_ptr(p)
        .to_str()
        .map(str::to_owned)
        .map_err(|_| "non-UTF8 nature metadata".into())
}
unsafe fn table<'a, T>(lib: &Library, count: &[u8], name: &[u8]) -> Result<&'a [T], String> {
    let n = lib
        .get::<*const u32>(count)
        .map(|p| **p as usize)
        .unwrap_or(0);
    if n == 0 {
        return Ok(&[]);
    }
    if n > isize::MAX as usize / std::mem::size_of::<T>() {
        return Err("oversized metadata table".into());
    }
    let p = lib
        .get::<*const T>(name)
        .map_err(|_| "missing metadata table")?;
    Ok(std::slice::from_raw_parts(*p, n))
}

pub(super) unsafe fn read(lib: &Library, d: &abi::Descriptor) -> Result<Vec<Coordinate>, String> {
    let ns = table::<Nature>(lib, b"OSDI_NATURES_LEN", b"OSDI_NATURES")?;
    let ds = table::<Discipline>(lib, b"OSDI_DISCIPLINES_LEN", b"OSDI_DISCIPLINES")?;
    let attrs = table::<Attribute>(lib, b"OSDI_ATTRIBUTES_LEN", b"OSDI_ATTRIBUTES")?;
    let valid_ref = |r: u32| r == u32::MAX || (r as usize) < ns.len();
    let mut ranges = Vec::new();
    let mut range = |start: u32, count: usize| -> Result<(), String> {
        let start = start as usize;
        let end = start
            .checked_add(count)
            .filter(|&e| e <= attrs.len())
            .ok_or("invalid nature attribute range")?;
        if count > 0 {
            if ranges.iter().any(|&(a, b)| start < b && a < end) {
                return Err("overlapping nature attribute ranges".into());
            }
            ranges.push((start, end));
        }
        Ok(())
    };
    for n in ns {
        string(n.name)?;
        if !valid_ref(n.parent) || !valid_ref(n.ddt) || !valid_ref(n.idt) {
            return Err("invalid nature reference".into());
        }
        range(n.attr_start, n.num_attr as usize)?;
    }
    for disc in ds {
        string(disc.name)?;
        if !valid_ref(disc.flow) || !valid_ref(disc.potential) || disc.domain > 2 {
            return Err("invalid discipline reference/domain".into());
        }
        let count = (disc.num_flow_attr as usize)
            .checked_add(disc.num_potential_attr as usize)
            .and_then(|v| v.checked_add(disc.num_user_attr as usize))
            .ok_or("attribute count overflow")?;
        range(disc.attr_start, count)?;
    }
    for a in attrs {
        string(a.name)?;
        match a.value_type {
            0 => {
                string(a.value.string)?;
            }
            1 => (),
            2 if a.value.real.is_finite() => (),
            _ => return Err("invalid nature attribute value/type".into()),
        }
    }
    // Iterative graph coloring: validate every inheritance chain, including
    // unreferenced entries, without imposing parent-first ordering or a depth cap.
    let mut colors = vec![0u8; ns.len()];
    for start in 0..ns.len() {
        let mut path = Vec::new();
        let mut index = start as u32;
        while index != u32::MAX && colors[index as usize] == 0 {
            colors[index as usize] = 1;
            path.push(index as usize);
            index = ns[index as usize].parent;
        }
        if index != u32::MAX && colors[index as usize] == 1 {
            return Err("nature inheritance cycle".into());
        }
        for k in path {
            colors[k] = 2;
        }
    }
    let mut result = Vec::new();
    for refs in [d.unknown_nature, d.residual_nature] {
        for node in 0..d.num_nodes as usize {
            let index = if refs.is_null() {
                u32::MAX
            } else {
                *refs.cast::<u32>().add(node)
            };
            if !valid_ref(index) {
                return Err("invalid coordinate nature index".into());
            }
            let mut view = Coordinate {
                nature: index,
                base: u32::MAX,
                ddt: u32::MAX,
                idt: u32::MAX,
                domain: 0,
                text: Default::default(),
                attributes: Vec::new(),
            };
            let mut chain = Vec::new();
            let mut k = index;
            while k != u32::MAX {
                chain.push(k);
                k = ns[k as usize].parent;
            }
            for k in chain.into_iter().rev() {
                let n = &ns[k as usize];
                if view.base == u32::MAX {
                    view.base = k;
                    view.text[1] = string(n.name)?;
                }
                view.text[0] = string(n.name)?;
                if n.ddt != u32::MAX {
                    view.ddt = n.ddt;
                }
                if n.idt != u32::MAX {
                    view.idt = n.idt;
                }
                for a in &attrs[n.attr_start as usize..(n.attr_start + n.num_attr) as usize] {
                    let name = string(a.name)?;
                    let (text, number) = match a.value_type {
                        0 => (string(a.value.string)?, 0.0),
                        1 => (String::new(), a.value.integer as f64),
                        _ => (String::new(), a.value.real),
                    };
                    let entry = (name, a.value_type, text, number);
                    if let Some(old) = view.attributes.iter_mut().find(|e| e.0 == entry.0) {
                        *old = entry;
                    } else {
                        view.attributes.push(entry);
                    }
                }
            }
            // Hidden discipline natures already contain producer overrides.
            // Do not append discipline attribute sections a second time.
            if index != u32::MAX {
                let matching: Vec<_> = ds
                    .iter()
                    .filter(|v| v.flow == index || v.potential == index)
                    .collect();
                if matching.len() > 1 {
                    return Err("ambiguous coordinate discipline".into());
                }
                if let Some(disc) = matching.first() {
                    view.text[2] = string(disc.name)?;
                    view.domain = disc.domain;
                }
            }
            result.push(view);
        }
    }
    Ok(result)
}

#[repr(C)]
pub struct BosdiCoordinateMetadata {
    nature: u32,
    base_nature: u32,
    ddt: u32,
    idt: u32,
    domain: u32,
    num_attributes: usize,
}
fn coordinate(m: &LoadedOsdi, node: usize, residual: bool) -> Option<&Coordinate> {
    if !m.current_abi || node >= m.num_all_nodes {
        return None;
    }
    m.coordinates
        .get(node + usize::from(residual) * m.num_all_nodes)
}
#[no_mangle]
pub unsafe extern "C" fn bosdi_model_coordinate(
    model: u32,
    node: usize,
    residual: bool,
    out: *mut BosdiCoordinateMetadata,
) -> i32 {
    let registry = OSDI_REGISTRY.read().unwrap();
    let Some(m) = registry.get(&model) else {
        return -1;
    };
    if !m.current_abi {
        return -7;
    }
    let Some(v) = coordinate(m, node, residual) else {
        return -2;
    };
    if out.is_null() {
        return -2;
    }
    *out = BosdiCoordinateMetadata {
        nature: v.nature,
        base_nature: v.base,
        ddt: v.ddt,
        idt: v.idt,
        domain: v.domain,
        num_attributes: v.attributes.len(),
    };
    0
}
#[no_mangle]
pub unsafe extern "C" fn bosdi_model_coordinate_text(
    model: u32,
    node: usize,
    residual: bool,
    field: usize,
    out: *mut u8,
    len: usize,
    required: *mut usize,
) -> i32 {
    let registry = OSDI_REGISTRY.read().unwrap();
    let Some(m) = registry.get(&model) else {
        return -1;
    };
    if !m.current_abi {
        return -7;
    }
    let Some(v) = coordinate(m, node, residual) else {
        return -2;
    };
    // 0 nature, 1 base nature, 2 discipline, then (attribute name, string value).
    let text = if field < 3 {
        &v.text[field]
    } else {
        let Some(a) = v.attributes.get((field - 3) / 2) else {
            return -2;
        };
        if (field - 3) % 2 == 0 {
            &a.0
        } else {
            &a.2
        }
    };
    if required.is_null() {
        return -2;
    }
    *required = text.len();
    if out.is_null() && len == 0 {
        return 0;
    }
    if out.is_null() || len < text.len() {
        return -2;
    }
    std::ptr::copy_nonoverlapping(text.as_ptr(), out, text.len());
    0
}
#[no_mangle]
pub unsafe extern "C" fn bosdi_model_coordinate_attribute(
    model: u32,
    node: usize,
    residual: bool,
    attribute: usize,
    kind: *mut u32,
    number: *mut f64,
) -> i32 {
    let registry = OSDI_REGISTRY.read().unwrap();
    let Some(m) = registry.get(&model) else {
        return -1;
    };
    if !m.current_abi {
        return -7;
    }
    let Some(v) = coordinate(m, node, residual) else {
        return -2;
    };
    let Some(a) = v.attributes.get(attribute) else {
        return -2;
    };
    if kind.is_null() || number.is_null() {
        return -2;
    }
    *kind = a.1;
    *number = a.3;
    0
}

/// Preserve exact producer flags for callers that separately prove constness.
#[no_mangle]
pub unsafe extern "C" fn bosdi_model_jacobian_flags(
    model: u32,
    out: *mut u32,
    len: usize,
    count: *mut usize,
) -> i32 {
    let registry = OSDI_REGISTRY.read().unwrap();
    let Some(m) = registry.get(&model) else {
        return -1;
    };
    if !m.current_abi {
        return -7;
    }
    if count.is_null() {
        return -2;
    }
    *count = m.jacobian_flags.len();
    if out.is_null() && len == 0 {
        return 0;
    }
    if len != m.jacobian_flags.len() || (len > 0 && out.is_null()) {
        return -2;
    }
    if len > 0 {
        std::ptr::copy_nonoverlapping(m.jacobian_flags.as_ptr(), out, len);
    }
    0
}
