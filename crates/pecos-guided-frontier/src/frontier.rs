//! Bidirectional coset dynamic programming (Guided Frontier, Algorithms 1 and 2).
use crate::label::Label;
use std::collections::HashMap;
use std::hash::Hash;

const BLOCK_SIZE: usize = 4;
const PARITIES: usize = 1 << BLOCK_SIZE;

#[derive(Debug)]
struct Touch {
    block: usize,
    mask: usize,
    edges: Vec<usize>,
}

// Each live check block occupies one nibble. A slot is reused once the block
// closes, since successful transitions always leave its residual at zero.
struct Event {
    block: usize,
    slot: usize,
    mask: usize,
    touch: usize,
    opens: bool,
    after: usize, // next event on this block, or the terminal suffix table
}

struct Step {
    var: usize,
    events: std::ops::Range<usize>,
}

struct Sweep {
    steps: Vec<Step>,
    events: Vec<Event>,
    slots: usize,
}

pub struct Frontier<L> {
    checks: usize,
    block_rows: Vec<Vec<usize>>,
    isolated: Vec<usize>,
    touches: Vec<Vec<Touch>>,
    logical: Vec<L>,
    orders: [Sweep; 2],
}

// Join the most strongly overlapping components first. Quantizing relative
// to the largest edge makes ties insensitive to floating-point summation order.
fn partition(columns: &[Vec<usize>], priors: &[f64], checks: usize) -> Vec<Vec<usize>> {
    use std::cmp::Reverse;
    let mut weights = HashMap::<(usize, usize), f64>::new();
    for (col, &p) in columns.iter().zip(priors) {
        for (i, &a) in col.iter().enumerate() {
            for &b in &col[i + 1..] {
                *weights.entry((a.min(b), a.max(b))).or_default() += p.min(1.0 - p);
            }
        }
    }
    let max_weight = weights.values().copied().fold(0.0, f64::max);
    let mut edges = Vec::new();
    if max_weight > 0.0 {
        let scale = 1e9 / max_weight;
        for ((a, b), weight) in weights {
            if weight > 0.0 {
                // Quantizing positive weights gives integer ordering keys for ties.
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let quantized = (weight * scale).round_ties_even() as u64;
                edges.push((Reverse(quantized), a, b));
            }
        }
        edges.sort_unstable();
    }
    let mut owner: Vec<_> = (0..checks).collect();
    let mut members: Vec<_> = (0..checks).map(|row| vec![row]).collect();
    for (_, a, b) in edges {
        let (left, right) = (owner[a], owner[b]);
        if left != right && members[left].len() + members[right].len() <= BLOCK_SIZE {
            let moved = std::mem::take(&mut members[right]);
            for &row in &moved {
                owner[row] = left;
            }
            members[left].extend(moved);
        }
    }
    members.retain(|block| !block.is_empty());
    for block in &mut members {
        block.sort_unstable();
    }
    members.sort_unstable_by_key(|block| block[0]);
    members
}

// Eq. 23 of Leverrier & Urbanke (arXiv:2606.20513). Reverse ordering
// recomputes both deadlines in reverse coordinates.
fn deadline(columns: &[Vec<usize>], checks: usize, reverse: bool) -> Vec<usize> {
    let n = columns.len();
    let rank = |j: usize| if reverse { n - 1 - j } else { j };
    let mut first = vec![usize::MAX; checks];
    let mut last = vec![0; checks];
    for (j, col) in columns.iter().enumerate() {
        for &r in col {
            first[r] = first[r].min(rank(j));
            last[r] = last[r].max(rank(j));
        }
    }
    let mut order: Vec<_> = (0..n).collect();
    order.sort_by_cached_key(|&j| {
        let rows = &columns[j];
        (
            rows.iter().map(|&r| last[r]).min().unwrap_or(usize::MAX),
            rows.iter().map(|&r| last[r]).max().unwrap_or(usize::MAX),
            rows.iter().map(|&r| first[r]).min().unwrap_or(usize::MAX),
            rank(j),
        )
    });
    order
}

impl<L: Label> Frontier<L> {
    pub fn new(columns: &[Vec<usize>], logical: &[L], priors: &[f64], checks: usize) -> Self {
        assert_eq!(columns.len(), logical.len());
        assert_eq!(columns.len(), priors.len());
        let block_rows = partition(columns, priors, checks);
        let mut row_bit = vec![(0, 0); checks];
        for (i, rows) in block_rows.iter().enumerate() {
            for (bit, &r) in rows.iter().enumerate() {
                row_bit[r] = (i, 1 << bit);
            }
        }
        let mut seen = vec![false; checks];
        let touches: Vec<Vec<Touch>> = columns
            .iter()
            .map(|col| {
                let mut groups: Vec<Touch> = Vec::new();
                for (i, &r) in col.iter().enumerate() {
                    seen[r] = true;
                    let (block, bit) = row_bit[r];
                    if let Some(group) = groups.iter_mut().find(|g| g.block == block) {
                        group.mask |= bit;
                        group.edges.push(i);
                    } else {
                        groups.push(Touch {
                            block,
                            mask: bit,
                            edges: vec![i],
                        });
                    }
                }
                groups
            })
            .collect();
        let isolated = (0..checks).filter(|&r| !seen[r]).collect();
        let orders = [false, true]
            .map(|rev| Sweep::new(deadline(columns, checks, rev), &touches, block_rows.len()));
        Self {
            checks,
            block_rows,
            isolated,
            touches,
            logical: logical.to_vec(),
            orders,
        }
    }

    /// Priors must already be shifted into [0, 1/2]. Messages are check-to-
    /// variable LLRs indexed by variable, then check in its input column.
    /// The second return value records whether the width cap truncated a list.
    pub fn decode(
        &self,
        syndrome: &[u8],
        priors: &[f64],
        messages: &[Vec<f64>],
        delta: f64,
        width: usize,
    ) -> (Option<L>, bool) {
        assert_eq!(syndrome.len(), self.checks);
        assert_eq!(priors.len(), self.touches.len());
        assert_eq!(messages.len(), self.touches.len());
        if width == 0 || self.isolated.iter().any(|&r| syndrome[r] != 0) {
            return (None, false);
        }
        let target: Vec<usize> = self
            .block_rows
            .iter()
            .map(|rows| {
                rows.iter()
                    .enumerate()
                    .fold(0, |s, (i, &r)| s | ((syndrome[r] as usize) << i))
            })
            .collect();
        let q: Vec<Vec<f64>> = self
            .touches
            .iter()
            .enumerate()
            .map(|(j, touches)| {
                let p = priors[j];
                assert!((0.0..=0.5).contains(&p));
                let total: f64 = messages[j].iter().sum();
                let llr = (-p).ln_1p() - p.ln();
                touches
                    .iter()
                    .map(|group| {
                        let inside: f64 = group.edges.iter().map(|&e| messages[j][e]).sum();
                        let z = llr + 0.75 * (total - inside);
                        (1.0 / (1.0 + z.exp())).clamp(p, 1.0 - p)
                    })
                    .collect()
            })
            .collect();

        let mut best: Option<(L, f64)> = None;
        let mut cap_hit = false;
        for order in &self.orders {
            let suffix = order.suffix(&q, &self.block_rows);
            let words = order.slots.div_ceil(16);
            let params = Params {
                priors,
                logical: &self.logical,
                target: &target,
                suffix: &suffix,
                delta,
                width,
            };
            let (classes, hit) = match words {
                0..=1 => order.run(&[0u64; 1], &params),
                2 => order.run(&[0u64; 2], &params),
                3..=4 => order.run(&[0u64; 4], &params),
                5..=8 => order.run(&[0u64; 8], &params),
                9..=16 => order.run(&[0u64; 16], &params),
                _ => order.run(&vec![0u64; words], &params),
            };
            cap_hit |= hit;
            // max_l max_dir Z_dir(l) can be taken over the union of both
            // terminal lists. Counting both lists additively would double-count.
            for (label, mass) in classes {
                let wins = best
                    .as_ref()
                    .is_none_or(|(a, w)| match mass.partial_cmp(w) {
                        Some(std::cmp::Ordering::Equal) => label < *a,
                        Some(std::cmp::Ordering::Greater) => true,
                        _ => false,
                    });
                if wins {
                    best = Some((label, mass));
                }
            }
        }
        (best.map(|(label, _)| label), cap_hit)
    }
}

struct Params<'a, L> {
    priors: &'a [f64],
    logical: &'a [L],
    target: &'a [usize],
    suffix: &'a [[f64; PARITIES]],
    delta: f64,
    width: usize,
}

struct Node<B, L> {
    key: (B, L),
    mass: f64,  // log prefix probability, merged only with physical priors
    guide: f64, // block suffix log probability (up to a common constant)
    score: f64,
}

fn log_add(a: f64, b: f64) -> f64 {
    a.max(b) + (-(a - b).abs()).exp().ln_1p()
}

impl Sweep {
    fn new(order: Vec<usize>, touches: &[Vec<Touch>], blocks: usize) -> Self {
        let mut first = vec![usize::MAX; blocks];
        let mut last = vec![0; blocks];
        for (t, &var) in order.iter().enumerate() {
            for g in &touches[var] {
                first[g.block] = first[g.block].min(t);
                last[g.block] = t;
            }
        }
        let mut free = Vec::new();
        let mut assigned = vec![0; blocks];
        let mut slots = 0;
        let mut steps = Vec::new();
        let mut events = Vec::new();
        for (t, var) in order.into_iter().enumerate() {
            let start = events.len();
            for (touch, g) in touches[var].iter().enumerate() {
                let opens = first[g.block] == t;
                if opens {
                    assigned[g.block] = free.pop().unwrap_or_else(|| {
                        slots += 1;
                        slots - 1
                    });
                }
                events.push(Event {
                    block: g.block,
                    slot: assigned[g.block],
                    mask: g.mask,
                    touch,
                    opens,
                    after: 0,
                });
            }
            for g in &touches[var] {
                if last[g.block] == t {
                    free.push(assigned[g.block]);
                }
            }
            steps.push(Step {
                var,
                events: start..events.len(),
            });
        }
        let mut next = vec![events.len(); blocks];
        for (i, event) in events.iter_mut().enumerate().rev() {
            event.after = next[event.block];
            next[event.block] = i;
        }
        Self {
            steps,
            events,
            slots,
        }
    }

    // Store only changes to a block's suffix table. Before/after lookups
    // then take O(1) and untouched blocks require no time during a transition.
    fn suffix(&self, q: &[Vec<f64>], block_rows: &[Vec<usize>]) -> Vec<[f64; PARITIES]> {
        let mut unit = [0.0; PARITIES];
        unit[0] = 1.0;
        let mut current = vec![unit; block_rows.len()];
        let mut out = vec![[f64::NEG_INFINITY; PARITIES]; self.events.len() + 1];
        out[self.events.len()][0] = 0.0;
        for step in self.steps.iter().rev() {
            for i in step.events.clone() {
                let e = &self.events[i];
                let after = current[e.block];
                let prob = q[step.var][e.touch];
                for u in 0..(1 << block_rows[e.block].len()) {
                    let value = (1.0 - prob) * after[u] + prob * after[u ^ e.mask];
                    current[e.block][u] = value;
                    out[i][u] = value.ln();
                }
            }
        }
        out
    }

    fn run<B, L: Label>(&self, zero: &B, p: &Params<'_, L>) -> (Vec<(L, f64)>, bool)
    where
        B: AsRef<[u64]> + AsMut<[u64]> + Clone + Hash + Eq + Ord,
    {
        let mut frontier = vec![Node {
            key: (zero.clone(), L::default()),
            mass: 0.0,
            guide: 0.0,
            score: 0.0,
        }];
        let mut next: Vec<Node<B, L>> = Vec::new();
        let mut index = HashMap::new();
        let mut cap_hit = false;
        for step in &self.steps {
            let var = step.var;
            let log_weight = [(-p.priors[var]).ln_1p(), p.priors[var].ln()];
            let mut masks = [zero.clone(), zero.clone()];
            for i in step.events.clone() {
                let e = &self.events[i];
                let opened = if e.opens { p.target[e.block] } else { 0 };
                let shift = (e.slot % 16) * BLOCK_SIZE;
                masks[0].as_mut()[e.slot / 16] ^= (opened as u64) << shift;
                masks[1].as_mut()[e.slot / 16] ^= ((opened ^ e.mask) as u64) << shift;
            }
            // On very narrow frontiers a tiny linear scan is cheaper than hashing.
            let hashed = frontier.len() > 4;
            next.clear();
            index.clear();
            for node in &frontier {
                let mut guide = [node.guide; 2];
                for i in step.events.clone() {
                    let e = &self.events[i];
                    let u = if e.opens {
                        p.target[e.block]
                    } else {
                        ((node.key.0.as_ref()[e.slot / 16] >> (4 * (e.slot % 16))) & 15) as usize
                    };
                    let before = p.suffix[i][u];
                    if before == f64::NEG_INFINITY {
                        guide = [f64::NEG_INFINITY; 2];
                        break;
                    }
                    let after = &p.suffix[e.after];
                    guide[0] += after[u] - before;
                    guide[1] += after[u ^ e.mask] - before;
                }
                for choice in 0..2 {
                    if !guide[choice].is_finite() || !log_weight[choice].is_finite() {
                        continue;
                    }
                    let mut key = node.key.clone();
                    for (word, &mask) in key.0.as_mut().iter_mut().zip(masks[choice].as_ref()) {
                        *word ^= mask;
                    }
                    if choice == 1 {
                        key.1.xor_assign(&p.logical[var]);
                    }
                    let mass = node.mass + log_weight[choice];
                    let found = if hashed {
                        index.get(&key).copied()
                    } else {
                        next.iter().position(|other| other.key == key)
                    };
                    if let Some(idx) = found {
                        next[idx].mass = log_add(next[idx].mass, mass);
                    } else {
                        if hashed {
                            index.insert(key.clone(), next.len());
                        }
                        next.push(Node {
                            key,
                            mass,
                            guide: guide[choice],
                            score: 0.0,
                        });
                    }
                }
            }
            if next.is_empty() {
                return (Vec::new(), cap_hit);
            }
            let mut peak = f64::NEG_INFINITY;
            for n in &mut next {
                n.score = n.mass + n.guide;
                peak = peak.max(n.score);
            }
            next.retain(|n| n.score >= peak - p.delta);
            if next.len() > p.width {
                cap_hit = true;
                next.select_nth_unstable_by(p.width, |a, b| {
                    b.score.total_cmp(&a.score).then(a.key.cmp(&b.key))
                });
                next.truncate(p.width);
            }
            std::mem::swap(&mut frontier, &mut next);
        }
        (
            frontier.into_iter().map(|n| (n.key.1, n.mass)).collect(),
            cap_hit,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_sweeps_reproduce_all_unpruned_coset_masses() {
        // Includes a circuit column touching multiple check blocks, identical
        // detector columns with distinct logical actions, and a silent fault.
        let cols = vec![
            vec![0, 1],
            vec![1, 2],
            vec![0, 2],
            vec![0, 1],
            vec![2, 3, 4, 5],
            vec![4, 5],
            vec![3, 5],
            vec![],
            vec![6],
        ];
        let logical = [0_u64, 1, 3, 2, 0, 1, 1, 2, 2];
        let physical = [0.11, 0.24, 0.08, 0.12, 0.09, 0.18, 0.02, 0.04, 0.3];
        let decoder = Frontier::new(&cols, &logical, &physical, 7);
        let mut expected = vec![[0.0; 4]; 128];
        for bits in 0..(1 << cols.len()) {
            let (mut s, mut label, mut weight) = (0, 0, 1.0);
            for (j, col) in cols.iter().enumerate() {
                if bits & (1 << j) == 0 {
                    weight *= 1.0 - physical[j];
                } else {
                    weight *= physical[j];
                    label ^= usize::try_from(logical[j]).unwrap();
                    for &r in col {
                        s ^= 1 << r;
                    }
                }
            }
            expected[s][label] += weight;
        }
        // Deliberately differ from physical priors to catch accidental use of q
        // in terminal weights. Values above 1/2 are legal as block guidance.
        let q: Vec<_> = decoder
            .touches
            .iter()
            .map(|g| vec![0.82; g.len()])
            .collect();
        for direction in &decoder.orders {
            let suffix = direction.suffix(&q, &decoder.block_rows);
            for (s, expected_class) in expected.iter().enumerate() {
                let target: Vec<_> = decoder
                    .block_rows
                    .iter()
                    .map(|rows| {
                        rows.iter()
                            .enumerate()
                            .fold(0, |value, (i, &r)| value | (((s >> r) & 1) << i))
                    })
                    .collect();
                let p = Params {
                    priors: &physical,
                    logical: &logical,
                    target: &target,
                    suffix: &suffix,
                    delta: f64::INFINITY,
                    width: 4096,
                };
                let (classes, cap_hit) = direction.run(&[0], &p);
                assert!(!cap_hit);
                let mut actual = [0.0; 4];
                for (l, mass) in classes {
                    actual[usize::try_from(l).unwrap()] = mass.exp();
                }
                for (a, e) in actual.iter().zip(expected_class) {
                    assert!((a - e).abs() < 1e-12, "syndrome {s}, {a} vs {e}");
                }
            }
        }
    }

    #[test]
    fn checks_width_cap_and_unreachable_syndromes() {
        let decoder = Frontier::new(&[vec![], vec![]], &[1_u64, 2], &[0.2, 0.1], 0);
        assert_eq!(
            decoder.decode(&[], &[0.2, 0.1], &[vec![], vec![]], 13.0, 1),
            (Some(0), true)
        );
        let decoder = Frontier::new(&[vec![0, 1]], &[9_u64], &[0.1], 3);
        assert_eq!(
            decoder.decode(&[1, 1, 0], &[0.1], &[vec![0.0; 2]], 13.0, 1),
            (Some(9), false)
        );
        for s in [[0, 1, 0], [0, 0, 1]] {
            assert_eq!(
                decoder.decode(&s, &[0.1], &[vec![0.0; 2]], 13.0, 1),
                (None, false)
            );
        }
        assert_eq!(
            decoder.decode(&[1, 1, 0], &[0.0], &[vec![0.0; 2]], 13.0, 1),
            (None, false)
        );
    }

    #[test]
    fn deadline_uses_reverse_coordinates_and_defers_silent_columns() {
        let cols = vec![vec![0, 2], vec![], vec![1], vec![0, 1], vec![2]];
        assert_eq!(deadline(&cols, 3, false), vec![3, 2, 0, 4, 1]);
        assert_eq!(deadline(&cols, 3, true), vec![2, 3, 4, 0, 1]);
    }
}
