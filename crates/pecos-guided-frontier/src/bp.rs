//! Layered binary belief propagation. LLRs use log(P(0)/P(1)).

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    FastHelper,
    FastTarget,
    Exchange,
    Guide,
}

/// The Tanner graph and all sweep scratch space are reused across shots.
pub struct Bp {
    row_starts: Vec<usize>,
    row_variables: Vec<usize>,
    column_starts: Vec<usize>,
    column_rows: Vec<usize>,
    column_edges: Vec<usize>,
    posterior: Vec<f64>,
    saved: Vec<f64>,
    check_messages: Vec<f64>,
    residual: Vec<u8>,
    remaining: usize,
    inputs: Vec<f64>,
    prefix: Vec<f64>,
}

/// Attenuate helper information in proportion to the unsatisfied checks left.
pub(crate) fn residual_damping(residual: usize, initial: usize) -> f64 {
    debug_assert!(initial > 0);
    // These are row counts in an allocated Tanner graph, converted for the ratio.
    #[allow(clippy::cast_precision_loss)]
    let ratio_weight = 1.35 * residual as f64 / initial as f64;
    (1.0 - ratio_weight).clamp(0.0, 1.0)
}

impl Bp {
    pub fn new(columns: &[Vec<usize>], checks: usize) -> Self {
        let mut row_starts = vec![0; checks + 1];
        let mut column_starts = Vec::with_capacity(columns.len() + 1);
        let mut column_rows = Vec::new();
        for rows in columns {
            column_starts.push(column_rows.len());
            column_rows.extend_from_slice(rows);
            for &r in rows {
                row_starts[r + 1] += 1;
            }
        }
        column_starts.push(column_rows.len());
        let max_degree = row_starts.iter().copied().max().unwrap_or(0);
        for r in 0..checks {
            row_starts[r + 1] += row_starts[r];
        }
        let mut next = row_starts[..checks].to_vec();
        let mut column_edges = Vec::with_capacity(column_rows.len());
        let mut row_variables = vec![0; column_rows.len()];
        for (col, rows) in columns.iter().enumerate() {
            for &r in rows {
                row_variables[next[r]] = col;
                column_edges.push(next[r]);
                next[r] += 1;
            }
        }
        Self {
            check_messages: vec![0.0; column_rows.len()],
            posterior: vec![0.0; columns.len()],
            saved: vec![0.0; columns.len()],
            residual: vec![0; checks],
            remaining: 0,
            inputs: vec![0.0; max_degree],
            prefix: vec![0.0; max_degree + 1],
            row_starts,
            row_variables,
            column_starts,
            column_rows,
            column_edges,
        }
    }

    pub fn posterior(&self) -> &[f64] {
        &self.posterior
    }

    pub fn residual_weight(&self) -> usize {
        self.remaining
    }

    /// Check-to-variable messages indexed by column and original incident-row position.
    pub fn messages(&self) -> Vec<Vec<f64>> {
        self.column_starts
            .windows(2)
            .map(|w| {
                self.column_edges[w[0]..w[1]]
                    .iter()
                    .map(|&e| self.check_messages[e])
                    .collect()
            })
            .collect()
    }

    /// `FastTarget` indicates acceptance (parity and confidence). The other
    /// modes return syndrome convergence. Exchange tempers extrinsic LLRs on
    /// nonconvergence, before the caller transfers them to the other sector.
    pub fn run(&mut self, prior_llr: &[f64], syndrome: &[u8], mode: Mode) -> bool {
        self.posterior.copy_from_slice(prior_llr);
        self.check_messages.fill(0.0);
        self.residual.copy_from_slice(syndrome);
        self.remaining = syndrome.iter().map(|&v| v as usize).sum();
        for (j, &llr) in prior_llr.iter().enumerate() {
            if llr <= 0.0 {
                self.flip(j);
            }
        }
        match mode {
            Mode::FastHelper | Mode::FastTarget => self.min_sum(syndrome, mode),
            Mode::Exchange | Mode::Guide => self.sum_product(prior_llr, syndrome, mode),
        }
    }

    #[inline]
    fn flip(&mut self, j: usize) {
        for &r in &self.column_rows[self.column_starts[j]..self.column_starts[j + 1]] {
            if self.residual[r] == 0 {
                self.remaining += 1;
            } else {
                self.remaining -= 1;
            }
            self.residual[r] ^= 1;
        }
    }

    #[inline]
    fn update(&mut self, edge: usize, message: f64) {
        let col = self.row_variables[edge];
        let old = self.posterior[col];
        let new = old + (message - self.check_messages[edge]);
        self.check_messages[edge] = message;
        self.posterior[col] = new;
        if (old <= 0.0) != (new <= 0.0) {
            self.flip(col);
        }
    }

    fn min_sum(&mut self, syndrome: &[u8], mode: Mode) -> bool {
        let helper = mode == Mode::FastHelper;
        let iterations = if helper { 28 } else { 20 };
        let mut best = self.remaining;
        let mut best_margin = if best == 0 { self.margin() } else { -1.0 };
        if best == 0 && (helper || best_margin >= 1.5) {
            return true;
        }
        self.saved.copy_from_slice(&self.posterior);
        let mut stall = 0;
        let mut polish = 0;
        for _ in 0..iterations {
            for (r, &parity) in syndrome.iter().enumerate() {
                let start = self.row_starts[r];
                let end = self.row_starts[r + 1];
                let mut first = f64::INFINITY;
                let mut second = f64::INFINITY;
                let mut minimum_edge = start;
                let mut negative = parity != 0;
                for e in start..end {
                    let input = self.posterior[self.row_variables[e]] - self.check_messages[e];
                    self.inputs[e - start] = input;
                    negative ^= input <= 0.0;
                    let mag = input.abs();
                    if mag < first {
                        second = first;
                        first = mag;
                        minimum_edge = e;
                    } else if mag < second {
                        second = mag;
                    }
                }
                let first = (0.875 * first).min(64.0);
                let second = (0.875 * second).min(64.0);
                for e in start..end {
                    let mag = if e == minimum_edge { second } else { first };
                    let sign = negative ^ (self.inputs[e - start] <= 0.0);
                    self.update(e, if sign { -mag } else { mag });
                }
                if helper && self.remaining == 0 {
                    return true;
                }
            }
            if self.remaining == 0 {
                let margin = self.margin();
                if helper || margin >= 1.5 {
                    return true;
                }
                if margin > best_margin {
                    self.saved.copy_from_slice(&self.posterior);
                    best_margin = margin;
                }
                best = 0;
                polish += 1;
                if polish > 3 {
                    break;
                }
            } else if best == 0 {
                break;
            } else if self.remaining < best {
                best = self.remaining;
                self.saved.copy_from_slice(&self.posterior);
                stall = 0;
            } else {
                stall += 1;
                if stall >= 6 {
                    break;
                }
            }
        }
        self.posterior.copy_from_slice(&self.saved);
        self.remaining = best;
        false
    }

    fn margin(&self) -> f64 {
        self.posterior
            .iter()
            .map(|v| v.abs())
            .fold(f64::INFINITY, f64::min)
    }

    fn sum_product(&mut self, priors: &[f64], syndrome: &[u8], mode: Mode) -> bool {
        let guide = mode == Mode::Guide;
        let (iters, rho) = if guide { (24, 0.85) } else { (20, 1.0) };
        let initial = self.remaining;
        let mut best = usize::MAX;
        if guide && initial == 0 {
            return true;
        }
        for it in 0..iters {
            if initial == 0 {
                self.saved.copy_from_slice(&self.posterior);
            }
            for (r, &parity) in syndrome.iter().enumerate() {
                let start = self.row_starts[r];
                let end = self.row_starts[r + 1];
                self.prefix[0] = if parity == 0 { 1.0 } else { -1.0 };
                for e in start..end {
                    let i = e - start;
                    let llr = self.posterior[self.row_variables[e]] - self.check_messages[e];
                    let t = if llr.abs() >= 17.0 {
                        (1.0_f64 - 1e-7).copysign(llr)
                    } else {
                        (llr * 0.5).tanh()
                    };
                    self.inputs[i] = t;
                    self.prefix[i + 1] = self.prefix[i] * t;
                }
                // Prefix/suffix products remain defined when any incoming LLR is zero.
                let mut suffix = 1.0;
                for e in (start..end).rev() {
                    let i = e - start;
                    let t = self.prefix[i] * suffix;
                    let next = if t.abs() >= 1.0 - 3e-7 {
                        15.0_f64.copysign(t)
                    } else {
                        2.0 * t.atanh()
                    };
                    suffix *= self.inputs[i];
                    let old = self.check_messages[e];
                    self.update(e, old + rho * (next - old));
                }
                if guide && self.remaining == 0 {
                    return true;
                }
            }
            if initial == 0 {
                let settled = self
                    .saved
                    .iter()
                    .zip(&self.posterior)
                    .all(|(&a, &b)| (a.clamp(-35.0, 35.0) - b.clamp(-35.0, 35.0)).abs() < 1e-6);
                if self.remaining == 0 && settled {
                    return true;
                }
            } else if self.remaining == 0 {
                return true;
            } else if !guide && (self.remaining < best || (self.remaining == best && it < 10)) {
                best = self.remaining;
                self.saved.copy_from_slice(&self.posterior);
            }
        }
        if !guide && initial != 0 && self.remaining != 0 {
            let fraction = residual_damping(best, initial);
            for (j, &prior) in priors.iter().enumerate() {
                self.posterior[j] = if prior.is_finite() {
                    prior + fraction * (self.saved[j] - prior)
                } else {
                    prior
                };
            }
            self.remaining = best;
        }
        self.remaining == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_target_requires_confidence_as_well_as_valid_parity() {
        let mut bp = Bp::new(&[vec![0], vec![0]], 1);
        assert!(bp.run(&[8.0, 8.0], &[0], Mode::FastTarget));
        assert!(!bp.run(&[0.05, 0.05], &[0], Mode::FastTarget));
        assert_eq!(bp.residual_weight(), 0);
        assert!(!bp.run(&[8.0, 8.0], &[1], Mode::FastTarget));
        assert!(bp.run(&[2.0, 10.0], &[1], Mode::FastTarget));
        assert!(bp.posterior()[0] < 0.0 && bp.posterior()[1] > 0.0);
    }

    #[test]
    fn a_two_variable_check_has_exact_extrinsic_message() {
        let mut bp = Bp::new(&[vec![0], vec![0]], 1);
        assert!(bp.run(&[2.0, 3.0], &[1], Mode::Exchange));
        let messages = bp.messages();
        assert!((messages[0][0] + 3.0).abs() < 1e-12);
        assert!((messages[1][0] + 2.0).abs() < 1e-12);
        assert!(bp.run(&[2.0, 3.0], &[1], Mode::Guide));
        assert!((bp.messages()[0][0] + 2.55).abs() < 1e-12);
    }

    #[test]
    fn impossible_check_is_reported_and_does_not_pollute_next_run() {
        let mut bp = Bp::new(&[vec![0]], 2);
        for mode in [
            Mode::FastTarget,
            Mode::FastHelper,
            Mode::Exchange,
            Mode::Guide,
        ] {
            assert!(!bp.run(&[9.0], &[1, 1], mode));
            assert!(bp.run(&[9.0], &[1, 0], mode));
        }
    }
}
