// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.

//! Unit-weight Z-hook signatures for the single-block tricycle extraction screen.

use super::ExtractionSchedule;
use pecos_qec::{
    BivariateTricycleCode, ParityCheckMatrix, connected_cluster_code_distance_with_symmetry,
};
use std::collections::BTreeMap;

/// Maps each distinct joint signature to one physical data support that realizes it.
type Faults = BTreeMap<Vec<u8>, Vec<usize>>;

pub(super) struct ExtractionDistance<'a> {
    code: &'a BivariateTricycleCode,
    singles: Vec<Vec<u8>>,
}

impl<'a> ExtractionDistance<'a> {
    pub(super) fn new(code: &'a BivariateTricycleCode) -> Self {
        let mut rows = code.hx().rows();
        rows.extend(code.logical_x().rows());
        let singles = (0..code.num_qubits())
            .map(|q| rows.iter().map(|row| row[q]).collect())
            .collect();
        Self { code, singles }
    }

    fn signature(&self, support: impl IntoIterator<Item = usize>) -> Vec<u8> {
        let mut bits = vec![0; self.singles[0].len()];
        for q in support {
            for (bit, &single) in bits.iter_mut().zip(&self.singles[q]) {
                *bit ^= single;
            }
        }
        bits
    }

    /// The schedule has already been validated against this code. X components do not
    /// affect the monitored X readout. A data Z gives a single, and an ancilla Z gives
    /// a suffix of the four CNOTs on that check. A simultaneous data Z includes the
    /// current CNOT in the suffix. The full check has zero joint signature, so the
    /// only extra column is the last pair, equivalently the first pair.
    pub(super) fn faults(&self, schedule: &ExtractionSchedule) -> Faults {
        let mut faults: Faults = self
            .singles
            .iter()
            .enumerate()
            .map(|(q, bits)| (bits.clone(), vec![q]))
            .collect();
        let mut pairs = vec![Vec::new(); schedule.checks];
        for &(q, check) in schedule.layers.iter().flatten() {
            if pairs[check].len() < 2 {
                pairs[check].push(q);
            }
        }
        for pair in pairs {
            faults
                .entry(self.signature(pair.iter().copied()))
                .or_insert(pair);
        }
        faults.retain(|bits, _| bits.contains(&1));
        faults
    }

    pub(super) fn distance(&self, faults: &Faults, block_distance: usize) -> Result<usize, String> {
        let columns: Vec<_> = faults.keys().map(Vec::as_slice).collect();
        let rows = |start: usize, count: usize| {
            ParityCheckMatrix::from_dense(
                (start..start + count)
                    .map(|i| columns.iter().map(|bits| bits[i]).collect())
                    .collect(),
            )
            .map_err(|e| e.to_string())
        };
        let checks = self.code.hx().num_checks();
        let h = rows(0, checks)?;
        let l = rows(checks, self.code.logical_x().num_checks())?;

        // Translate physical supports, then look up their complete joint signatures.
        // Explicit schedules can break either symmetry. The solver verifies every
        // proposed permutation and both row-space conditions before reducing its roots.
        let (nx, ny) = self.code.dimensions();
        let area = nx * ny;
        let mut generators = Vec::new();
        for (dx, dy) in [(1, 0), (0, 1)] {
            let permutation: Option<Vec<_>> = faults
                .values()
                .map(|support| {
                    let translated = self.signature(support.iter().map(|&q| {
                        let cell = q % area;
                        (q / area) * area + ((cell / ny + dx) % nx) * ny + (cell % ny + dy) % ny
                    }));
                    columns.binary_search(&translated.as_slice()).ok()
                })
                .collect();
            if let Some(permutation) = permutation {
                generators.push(permutation);
            }
        }
        // A minimum block logical is always realized by data-readout faults alone.
        let witness =
            connected_cluster_code_distance_with_symmetry(&h, &l, block_distance - 1, &generators)
                .map_err(|e| e.to_string())?;
        Ok(witness.map_or(block_distance, |r| r.distance))
    }
}
