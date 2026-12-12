//! Detector roles for coupled CSS decoding. IDs always refer to the original DEM.
use pecos_decoder_core::{DecoderError, dem::SparseDem};
use std::collections::{HashMap, HashSet};

/// Resolve an explicit list of helper IDs or infer a split from full mechanisms.
/// An empty explicit list selects single-sector decoding. With automatic selection,
/// ambiguous models use all detectors in the target graph.
///
/// # Errors
///
/// Returns an error for repeated or out-of-range helper IDs, or if automatic
/// inference encounters an invalid probability or detector ID.
pub fn resolve_sectors(
    dem: &SparseDem,
    helper_ids: Option<&[usize]>,
) -> Result<Vec<bool>, DecoderError> {
    if let Some(ids) = helper_ids {
        let mut result = vec![false; dem.num_detectors];
        for &id in ids {
            let Some(role) = result.get_mut(id) else {
                return Err(DecoderError::InvalidConfiguration(format!(
                    "helper detector D{id} exceeds the model width {}",
                    dem.num_detectors
                )));
            };
            if *role {
                return Err(DecoderError::InvalidConfiguration(format!(
                    "duplicate helper detector D{id}"
                )));
            }
            *role = true;
        }
        return Ok(result);
    }
    infer(dem)
}

fn parity_ids(ids: &[u32]) -> Vec<usize> {
    let mut sorted = ids.to_vec();
    sorted.sort_unstable();
    sorted
        .chunk_by(|a, b| a == b)
        .filter(|run| run.len() % 2 == 1)
        .map(|run| run[0] as usize)
        .collect()
}

#[derive(Default)]
struct Evidence {
    logical: bool,
    weight: f64,
}

// If a support is a disjoint union of two observed supports, it may be a
// joint X/Z signature. Such a column is evidence for conditioning, but
// joining every row in it would connect the two graphs before inference.
fn can_split(
    rows: &[usize],
    signatures: &HashMap<Vec<usize>, Evidence>,
    incident: &[Vec<&[usize]>],
) -> bool {
    if rows.len() < 2 {
        return false;
    }
    let anchor = *rows.iter().min_by_key(|&&row| incident[row].len()).unwrap();
    let mut rest = Vec::with_capacity(rows.len());
    for &candidate in &incident[anchor] {
        if candidate.len() >= rows.len() {
            continue;
        }
        rest.clear();
        let mut matched = 0;
        for &r in rows {
            if candidate.get(matched) == Some(&r) {
                matched += 1;
            } else {
                rest.push(r);
            }
        }
        if matched == candidate.len() && signatures.contains_key(rest.as_slice()) {
            return true;
        }
    }
    false
}

struct Components(Vec<usize>);

impl Components {
    fn root(&mut self, mut i: usize) -> usize {
        while self.0[i] != i {
            self.0[i] = self.0[self.0[i]];
            i = self.0[i];
        }
        i
    }
    fn join(&mut self, a: usize, b: usize) {
        let a = self.root(a);
        let b = self.root(b);
        self.0[b] = a;
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum Role {
    Unassigned,
    Target,
    Helper,
}

fn infer(dem: &SparseDem) -> Result<Vec<bool>, DecoderError> {
    let n = dem.num_detectors;
    let all_target = || vec![false; n];
    let mut signatures = HashMap::<Vec<usize>, Evidence>::new();
    for (p, dets, obs) in &dem.mechanisms {
        if !(0.0..=1.0).contains(p) {
            return Err(DecoderError::InvalidConfiguration(
                "invalid DEM fault probability".into(),
            ));
        }
        let support = parity_ids(dets);
        if support.last().is_some_and(|&i| i >= n) {
            return Err(DecoderError::InvalidConfiguration(
                "DEM detector exceeds its declared width".into(),
            ));
        }
        if *p == 0.0 || support.is_empty() {
            continue;
        }
        let entry = signatures.entry(support).or_default();
        entry.logical |= !parity_ids(obs).is_empty();
        entry.weight += p;
    }
    // Canonical traversal also makes floating-point voting deterministic.
    let mut supports: Vec<_> = signatures.keys().map(Vec::as_slice).collect();
    supports.sort_unstable();
    let mut incident = vec![Vec::new(); n];
    for &s in &supports {
        for &i in s {
            incident[i].push(s);
        }
    }
    let mut components = Components((0..n).collect());
    let mut labelled = Vec::new();
    for &s in &supports {
        if can_split(s, &signatures, &incident) {
            continue;
        }
        for &i in &s[1..] {
            components.join(s[0], i);
        }
        if signatures[s].logical {
            labelled.push(s[0]);
        }
    }
    if labelled.is_empty() {
        return Ok(all_target());
    }
    let target_roots: HashSet<_> = labelled.into_iter().map(|i| components.root(i)).collect();
    let roots: Vec<_> = (0..n).map(|i| components.root(i)).collect();
    let mut sizes = vec![0; n];
    for &r in &roots {
        sizes[r] += 1;
    }
    let mut roles: Vec<_> = roots
        .into_iter()
        .map(|r| {
            if target_roots.contains(&r) {
                Role::Target
            } else if sizes[r] > 1 {
                Role::Helper
            } else {
                Role::Unassigned
            }
        })
        .collect();
    if !roles.contains(&Role::Helper) {
        return Ok(all_target());
    }

    // Boundary detectors can be isolated once composite signatures are removed.
    // Assign them in simultaneous rounds using incident supports whose labelled
    // members agree. A two-detector support gives more local evidence.
    while roles.contains(&Role::Unassigned) {
        let mut votes = vec![0.0_f64; n];
        for &s in &supports {
            let has_target = s.iter().any(|&i| roles[i] == Role::Target);
            let has_helper = s.iter().any(|&i| roles[i] == Role::Helper);
            if has_target == has_helper {
                continue;
            }
            #[expect(
                clippy::cast_precision_loss,
                reason = "distinct u32 detector IDs give at most 2^32 entries"
            )]
            let arity = s.len() as f64;
            let strength =
                signatures[s].weight / arity.powi(2) * if s.len() == 2 { 2.0 } else { 1.0 };
            for &i in s {
                if roles[i] == Role::Unassigned {
                    votes[i] += if has_helper { strength } else { -strength };
                }
            }
        }
        let mut changed = false;
        for (role, vote) in roles.iter_mut().zip(votes) {
            if *role == Role::Unassigned && vote != 0.0 {
                *role = if vote > 0.0 {
                    Role::Helper
                } else {
                    Role::Target
                };
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    if roles
        .iter()
        .enumerate()
        .any(|(i, r)| *r == Role::Unassigned && !incident[i].is_empty())
        || supports
            .iter()
            .any(|s| signatures[*s].logical && s.iter().all(|&i| roles[i] == Role::Helper))
    {
        return Ok(all_target());
    }
    Ok(roles.into_iter().map(|r| r == Role::Helper).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logical_connected_component_and_independent_helper() {
        let dem = SparseDem::from_dem_str(
            "error(0.01) D2 D0 L0\nerror(0.02) D3 D1\nerror(0.03) D0 D1 D2 D3 L0",
        )
        .unwrap();
        assert_eq!(
            resolve_sectors(&dem, None).unwrap(),
            [false, true, false, true]
        );
        assert_eq!(resolve_sectors(&dem, Some(&[])).unwrap(), [false; 4]);
        assert_eq!(
            resolve_sectors(&dem, Some(&[0, 2])).unwrap(),
            [true, false, true, false]
        );
        assert!(resolve_sectors(&dem, Some(&[1, 1])).is_err());
        assert!(resolve_sectors(&dem, Some(&[4])).is_err());
    }

    #[test]
    fn no_anchored_partition_uses_single_sector() {
        for model in [
            "error(0.1) D0 D1\nerror(0.2) D2 D3",
            "error(0.1) D0 D1 L0\nerror(0.2) D1 D2",
            "error(0.1) D0 D1 L0\nerror(0.1) D2 D3\nerror(0.1) D4",
        ] {
            let dem = SparseDem::from_dem_str(model).unwrap();
            assert!(resolve_sectors(&dem, None).unwrap().iter().all(|&v| !v));
        }
    }
}
