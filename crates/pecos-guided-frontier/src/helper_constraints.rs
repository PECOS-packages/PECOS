//! Compile exact helper-sector parity constraints once per model. Each row
//! operation is also applied to a symbolic vector of syndrome bits.

pub(crate) struct Constraints {
    dependencies: Vec<Vec<usize>>,
    fixed: Vec<(usize, Vec<usize>)>,
}

impl Constraints {
    pub(crate) fn new(columns: &[Vec<usize>], nchecks: usize) -> Self {
        let cols = columns.len();
        let words = cols.div_ceil(64);
        let total = words + nchecks.div_ceil(64);
        // Working rows contain [H | I]. Reducing the left side carries the
        // corresponding combination of observed check outcomes on the right.
        let mut rows = vec![vec![0_u64; total]; nchecks];
        for (col, checks) in columns.iter().enumerate() {
            for &r in checks {
                rows[r][col / 64] ^= 1 << (col % 64);
            }
        }
        for (r, row) in rows.iter_mut().enumerate() {
            row[words + r / 64] = 1 << (r % 64);
        }

        let mut rank = 0;
        for col in 0..cols {
            if rank == nchecks {
                break;
            }
            let w = col / 64;
            let bit = 1 << (col % 64);
            let Some(pivot) = (rank..nchecks).find(|&r| rows[r][w] & bit != 0) else {
                continue;
            };
            rows.swap(rank, pivot);
            let (above, tail) = rows.split_at_mut(rank);
            let (pivot_row, below) = tail.split_first_mut().unwrap();
            for row in above.iter_mut().chain(below) {
                if row[w] & bit != 0 {
                    for (v, &p) in row[w..].iter_mut().zip(&pivot_row[w..]) {
                        *v ^= p;
                    }
                }
            }
            rank += 1;
        }

        let mut dependencies = Vec::new();
        let mut fixed = Vec::new();
        for (r, row) in rows.iter().enumerate() {
            if r >= rank {
                dependencies.push(set_bits(&row[words..]).collect());
            } else {
                let mut support = set_bits(&row[..words]);
                let pivot = support.next().unwrap();
                if support.next().is_none() {
                    fixed.push((pivot, set_bits(&row[words..]).collect()));
                }
            }
        }
        Self {
            dependencies,
            fixed,
        }
    }

    /// A vanishing combination of parity checks must also vanish on the shot.
    pub(crate) fn feasible(&self, syndrome: &[u8]) -> bool {
        self.dependencies
            .iter()
            .all(|checks| parity(checks, syndrome) == 0)
    }

    /// Overwrite any marginal whose exact value follows from the syndrome alone.
    pub(crate) fn fix(&self, syndrome: &[u8], marginal: &mut [f64]) {
        for (j, checks) in &self.fixed {
            marginal[*j] = f64::from(parity(checks, syndrome));
        }
    }
}

fn set_bits(words: &[u64]) -> impl Iterator<Item = usize> + '_ {
    words.iter().enumerate().flat_map(|(word, &value)| {
        let mut bits = value;
        std::iter::from_fn(move || {
            if bits == 0 {
                return None;
            }
            let next = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            Some(word * 64 + next)
        })
    })
}

fn parity(checks: &[usize], syndrome: &[u8]) -> u8 {
    checks.iter().fold(0, |v, &r| v ^ syndrome[r])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elimination_finds_fixed_bits_and_check_dependencies() {
        // s0=x0+x1+x2, s1=x1+x2, s2=s1, and s3=0.
        let constraints = Constraints::new(&[vec![0], vec![0, 1, 2], vec![0, 1, 2]], 4);
        for s0 in [0, 1] {
            for s1 in [0, 1] {
                let s = [s0, s1, s1, 0];
                assert!(constraints.feasible(&s));
                assert!(!constraints.feasible(&[s0, s1, 1 - s1, 0]));
                assert!(!constraints.feasible(&[s0, s1, s1, 1]));
                let mut p = [0.6; 3];
                constraints.fix(&s, &mut p);
                assert_eq!(
                    p.map(f64::to_bits),
                    [f64::from(s0 ^ s1), 0.6, 0.6].map(f64::to_bits)
                );
            }
        }
    }

    #[test]
    fn handles_empty_and_multiword_models() {
        assert!(Constraints::new(&[], 0).feasible(&[]));
        assert!(!Constraints::new(&[], 2).feasible(&[0, 1]));
        let identity: Vec<_> = (0..70).map(|r| vec![r]).collect();
        let constraints = Constraints::new(&identity, 70);
        let mut s = [0; 70];
        s[64] = 1;
        let mut p = [0.1; 70];
        constraints.fix(&s, &mut p);
        assert_eq!(p.map(f64::to_bits), s.map(|bit| f64::from(bit).to_bits()));
    }
}
