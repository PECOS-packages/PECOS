//! Sector projection and the mechanism-level Bayes update (Supplement, Eq. S1).
use crate::label::Label;
use std::collections::BTreeMap;

#[derive(Clone, Debug)]
pub(crate) struct Fault<L> {
    pub probability: f64,
    pub detectors: Vec<usize>,
    pub logical_mask: L,
}

pub(crate) struct Sector<L> {
    pub columns: Vec<Vec<usize>>,
    pub logical: Vec<L>,
    pub priors: Vec<f64>,
    pub llr: Vec<f64>,
    pub detectors: Vec<usize>,
}

type Signature<L> = (Vec<usize>, L);

pub(crate) struct Projection<L> {
    pub target: Sector<L>,
    pub helper: Sector<L>,
    pub to_target: Bayes,
    pub to_helper: Bayes,
    pub baseline: Vec<u8>,
    pub logical_offset: L,
}

pub(crate) fn llr(p: f64) -> f64 {
    let p = p.clamp(1e-15, 1.0 - 1e-15);
    (-p).ln_1p() - p.ln()
}

pub(crate) fn probability(llr: f64) -> f64 {
    1.0 / (1.0 + llr.exp())
}

// Odd-parity probability for two independent Bernoulli variables.
fn xor(p: f64, q: f64) -> f64 {
    p * (1.0 - q) + (1.0 - p) * q
}

struct Term {
    source: usize,
    given_zero: f64,
    given_one: f64,
}

pub(crate) struct Bayes {
    independent: Vec<f64>,
    ends: Vec<usize>,
    terms: Vec<Term>,
}

impl Bayes {
    pub fn apply(&self, marginal: &[f64]) -> Vec<f64> {
        let mut result = self.independent.clone();
        let mut start = 0;
        for (p, &end) in result.iter_mut().zip(&self.ends) {
            for term in &self.terms[start..end] {
                let q = marginal[term.source];
                let u = (1.0 - q) * term.given_zero + q * term.given_one;
                *p = xor(*p, u);
            }
            start = end;
        }
        result
    }
}

struct Joint {
    p: f64,
    columns: [Option<usize>; 2],
}

fn coupling(joints: &[Joint], sizes: [usize; 2], src: usize) -> (Vec<f64>, Bayes) {
    let dst = 1 - src;
    let mut by_source = vec![Vec::new(); sizes[src]];
    let mut by_target: Vec<Vec<Term>> = (0..sizes[dst]).map(|_| Vec::new()).collect();
    let mut independent = vec![0.0; sizes[dst]];
    for (i, joint) in joints.iter().enumerate() {
        if let Some(a) = joint.columns[src] {
            by_source[a].push(i);
        } else if let Some(b) = joint.columns[dst] {
            independent[b] = xor(independent[b], joint.p);
        }
    }
    let mut priors = Vec::with_capacity(sizes[src]);
    for (source, group) in by_source.iter().enumerate() {
        // Prefix and suffix parities avoid dividing by (1 - 2p_i) at p_i=1/2.
        let mut prefixes = Vec::with_capacity(group.len());
        let mut prior = 0.0;
        for &i in group {
            prefixes.push(prior);
            prior = xor(prior, joints[i].p);
        }
        priors.push(prior);
        let mut suffix = 0.0;
        for (&i, prefix) in group.iter().zip(prefixes).rev() {
            let joint = &joints[i];
            if let Some(target) = joint.columns[dst] {
                let rest = xor(prefix, suffix);
                let given_zero = joint.p * rest / (1.0 - prior);
                let given_one = joint.p * (1.0 - rest) / prior;
                by_target[target].push(Term {
                    source,
                    given_zero,
                    given_one,
                });
            }
            suffix = xor(suffix, joint.p);
        }
    }
    let mut terms = Vec::new();
    let ends = by_target
        .into_iter()
        .map(|row| {
            terms.extend(row);
            terms.len()
        })
        .collect();
    (
        priors,
        Bayes {
            independent,
            ends,
            terms,
        },
    )
}

impl<L: Label> Projection<L> {
    pub fn compile(helper_detector: &[bool], faults: &[Fault<L>]) -> Result<Self, String> {
        let mut detectors = [Vec::new(), Vec::new()];
        let mut local = Vec::with_capacity(helper_detector.len());
        for (i, &helper) in helper_detector.iter().enumerate() {
            let indices = &mut detectors[usize::from(helper)];
            local.push(indices.len());
            indices.push(i);
        }
        let mut keys: [BTreeMap<Signature<L>, usize>; 2] = Default::default();
        let mut grouped = BTreeMap::new();
        let mut baseline = vec![0; helper_detector.len()];
        let mut logical_offset = L::default();
        for fault in faults {
            let mut p = fault.probability;
            if !(0.0..=1.0).contains(&p) {
                return Err("fault probability must be finite and in [0,1]".into());
            }
            let mut support: [Vec<usize>; 2] = Default::default();
            for &i in &fault.detectors {
                if i >= local.len() {
                    return Err(format!("detector {i} outside model"));
                }
                support[usize::from(helper_detector[i])].push(local[i]);
                if p > 0.5 {
                    baseline[i] ^= 1;
                }
            }
            if p > 0.5 {
                logical_offset.xor_assign(&fault.logical_mask);
                p = 1.0 - p;
            }
            if p == 0.0 {
                continue;
            }
            let mut indices = [None, None];
            for (s, rows) in support.iter_mut().enumerate() {
                rows.sort_unstable();
                let rows: Vec<_> = rows
                    .chunk_by(|a, b| a == b)
                    .filter(|group| group.len() % 2 == 1)
                    .map(|group| group[0])
                    .collect();
                let mask = if s == 0 {
                    fault.logical_mask.clone()
                } else {
                    L::default()
                };
                if !rows.is_empty() || mask != L::default() {
                    let next = keys[s].len();
                    indices[s] = Some(*keys[s].entry((rows, mask)).or_insert(next));
                }
            }
            if indices != [None, None] {
                let prev = grouped.entry(indices).or_insert(0.0);
                *prev = xor(*prev, p);
            }
        }
        // Sort projected columns to give a stable starting order for both deadlines.
        let mut remaps = [vec![0; keys[0].len()], vec![0; keys[1].len()]];
        for (map, remap) in keys.iter().zip(&mut remaps) {
            for (new, &old) in map.values().enumerate() {
                remap[old] = new;
            }
        }
        let joints: Vec<_> = grouped
            .into_iter()
            .map(|([a, b], p)| Joint {
                p,
                columns: [a.map(|i| remaps[0][i]), b.map(|i| remaps[1][i])],
            })
            .collect();
        let sizes = [keys[0].len(), keys[1].len()];
        let (pa, to_helper) = coupling(&joints, sizes, 0);
        let (pb, to_target) = coupling(&joints, sizes, 1);
        let mut sectors =
            keys.into_iter()
                .zip([pa, pb])
                .zip(detectors)
                .map(|((keys, priors), detectors)| {
                    let (columns, logical) = keys.into_keys().unzip();
                    let llr = priors.iter().map(|&p| llr(p)).collect();
                    Sector {
                        columns,
                        logical,
                        priors,
                        llr,
                        detectors,
                    }
                });
        Ok(Self {
            target: sectors.next().unwrap(),
            helper: sectors.next().unwrap(),
            to_target,
            to_helper,
            baseline,
            logical_offset,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn f(p: f64, d: &[usize], mask: u64) -> Fault<u64> {
        Fault {
            probability: p,
            detectors: d.to_vec(),
            logical_mask: mask,
        }
    }

    #[test]
    fn bayes_agrees_with_enumeration_for_shared_and_private_faults() {
        let faults = [
            f(0.01, &[0, 1], 1),
            f(0.18, &[0, 1], 1),
            f(0.11, &[1], 0),
            f(0.23, &[0], 1),
        ];
        let m = Projection::compile(&[false, true], &faults).unwrap();
        let mut mass = [[0.0; 2]; 2];
        for pattern in 0..16 {
            let (mut a, mut b, mut w) = (0, 0, 1.0);
            for (i, f) in faults.iter().enumerate() {
                if pattern >> i & 1 == 1 {
                    a ^= usize::from(f.detectors.contains(&0));
                    b ^= usize::from(f.detectors.contains(&1));
                    w *= f.probability;
                } else {
                    w *= 1.0 - f.probability;
                }
            }
            mass[b][a] += w;
        }
        for (b, row) in mass.iter().enumerate() {
            let actual = m.to_target.apply(&[f64::from(u8::try_from(b).unwrap())])[0];
            assert!((actual - row[1] / (row[0] + row[1])).abs() < 1e-12);
        }
        assert!((m.to_target.apply(&m.helper.priors)[0] - m.target.priors[0]).abs() < 1e-12);
    }
}
