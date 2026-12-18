// Copyright 2026 The PECOS Developers
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
// in compliance with the License. You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License
// is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
// or implied. See the License for the specific language governing permissions and limitations under
// the License.

//! Measurement Noise Model (MNM) builder implementation.
//!
//! This module builds a measurement-level noise model from a fault influence
//! map. Unlike a DEM, which maps faults to detector and observable effects,
//! the MNM maps faults directly to raw measurement flips for fast approximate
//! sampling.

use super::DemBuilderError;
use super::types::{
    ContributionProbabilities, IdleChannelFamilies, MeasurementMechanism,
    MeasurementNoiseChannelResidual, MeasurementNoiseModel, NoiseChannelKind, NoiseConfig,
    ReplacementBranchApproximation, combine_independent_prob_set, fit_exclusive_signatures,
    is_two_qubit_noise_gate, validate_exclusive_probabilities,
};
use crate::fault_tolerance::propagator::{DagFaultInfluenceMap, Pauli};
use pecos_core::gate_type::GateType;
use smallvec::SmallVec;

/// Mechanisms and residuals gathered while building a [`MeasurementNoiseModel`].
///
/// Each mechanism keeps all its contribution probabilities until [`Self::finish`]
/// combines them in canonical order, so the model does not depend on the order the
/// fault locations were visited.
#[derive(Default)]
struct PendingMeasurementNoise {
    mechanisms: std::collections::BTreeMap<MeasurementMechanism, ContributionProbabilities>,
    idle_noise_residuals: Vec<MeasurementNoiseChannelResidual>,
}

impl PendingMeasurementNoise {
    fn add_mechanism(&mut self, mechanism: MeasurementMechanism, probability: f64) {
        if mechanism.is_empty() || probability <= 0.0 {
            return;
        }
        self.mechanisms
            .entry(mechanism)
            .or_default()
            .push(probability);
    }

    fn add_idle_noise_residual(&mut self, residual: MeasurementNoiseChannelResidual) {
        self.idle_noise_residuals.push(residual);
    }

    fn finish(self, num_measurements: usize) -> MeasurementNoiseModel {
        MeasurementNoiseModel {
            mechanisms: self
                .mechanisms
                .into_iter()
                .map(|(mechanism, mut probabilities)| {
                    (mechanism, combine_independent_prob_set(&mut probabilities))
                })
                .collect(),
            num_measurements,
            idle_noise_residuals: self.idle_noise_residuals,
        }
    }
}

/// Builder for Measurement Noise Models (MNMs).
pub struct MemBuilder<'a> {
    /// Reference to the fault influence map.
    influence_map: &'a DagFaultInfluenceMap,
    /// Noise configuration.
    noise: NoiseConfig,
}

impl<'a> MemBuilder<'a> {
    /// Creates a new MNM builder from a fault influence map.
    #[must_use]
    pub fn new(influence_map: &'a DagFaultInfluenceMap) -> Self {
        Self {
            influence_map,
            noise: NoiseConfig::default(),
        }
    }

    /// Sets the scalar noise configuration.
    #[must_use]
    pub fn with_noise(mut self, p1: f64, p2: f64, p_meas: f64, p_prep: f64) -> Self {
        self.noise = NoiseConfig::new(p1, p2, p_meas, p_prep);
        self
    }

    /// Sets the full noise configuration.
    #[must_use]
    pub fn with_noise_config(mut self, noise: NoiseConfig) -> Self {
        self.noise = noise;
        self
    }

    /// Builds the Measurement Noise Model.
    ///
    /// # Errors
    ///
    /// Returns an error if the influence map contains a gate that Pauli
    /// propagation cannot faithfully represent, or a configuration error if a noise
    /// input or signature channel is invalid. Configurations with replacement
    /// entries in `BranchImpact` or `ExactBranchReplay` mode are rejected: this
    /// builder does not represent their separate branch channels or circuit replay.
    ///
    /// Per-gate rate tables are honoured, not rejected: the fault paths resolve
    /// them through `rates_1q_for_operation` and `rates_2q_for_operation`. Keys
    /// are validated the same way `DemBuilder` validates them, so a key naming
    /// another scheduled gate's Clifford action is rejected here too instead of
    /// being silently ignored.
    pub fn build(&self) -> Result<MeasurementNoiseModel, DemBuilderError> {
        self.influence_map
            .validate_noise_attributes()
            .map_err(DemBuilderError::ConfigurationError)?;
        self.noise.measurement_noise_kind.reject_record_noise(
            self.noise.p_meas,
            None,
            "MemBuilder",
        )?;
        if let Some(error) = self.influence_map.unsupported_gate() {
            return Err(DemBuilderError::UnsupportedGate(error.clone()));
        }
        // MEM consumes these tables, so it must reject the same mis-keyed
        // entries DemBuilder rejects; otherwise the two builders disagree and
        // MEM drops the rate without a word.
        self.noise
            .validate_gate_rate_keys(&self.influence_map.locations)
            .map_err(|error| DemBuilderError::ConfigurationError(error.to_string()))?;
        // These modes separate replacement branches from the ordinary Pauli
        // rates. MEM has no corresponding branch channels or replay provider.
        if matches!(
            self.noise.p2_replacement_approximation,
            ReplacementBranchApproximation::BranchImpact
                | ReplacementBranchApproximation::ExactBranchReplay
        ) && self
            .noise
            .p2_weights
            .as_ref()
            .is_some_and(super::types::PauliWeights::has_replacement_entries)
        {
            return Err(DemBuilderError::ConfigurationError(format!(
                "MEM cannot represent {:?} replacement branches; separate branch channels or a circuit-aware replay provider are required",
                self.noise.p2_replacement_approximation
            )));
        }
        let num_measurements = self.influence_map.measurements.len();
        let mut mem = PendingMeasurementNoise::default();

        super::builder::validate_sampler_measurements(self.influence_map)?;
        super::builder::validate_idle_noise_targets(
            self.influence_map,
            self.noise.idle_noise_request(),
        )?;

        let mut two_qubit_groups: std::collections::BTreeMap<usize, Vec<usize>> =
            std::collections::BTreeMap::new();

        for (loc_idx, loc) in self.influence_map.locations.iter().enumerate() {
            let mut discarded = PendingMeasurementNoise::default();
            let target = if loc.noiseless {
                &mut discarded
            } else {
                &mut mem
            };
            match loc.gate_type {
                GateType::PZ | GateType::QAlloc if self.noise.p_prep > 0.0 && !loc.before => {
                    self.process_single_pauli_fault(loc_idx, Pauli::X, self.noise.p_prep, target);
                }
                GateType::PX if self.noise.p_prep > 0.0 && !loc.before => {
                    self.process_single_pauli_fault(loc_idx, Pauli::Z, self.noise.p_prep, target);
                }
                GateType::MX if self.noise.p_meas > 0.0 && loc.before => {
                    self.process_single_pauli_fault(loc_idx, Pauli::Z, self.noise.p_meas, target);
                }
                gate_type
                    if gate_type.consumes_measurement_record()
                        && self.noise.p_meas > 0.0
                        && loc.before =>
                {
                    self.process_single_pauli_fault(loc_idx, Pauli::X, self.noise.p_meas, target);
                }
                gate_type if is_two_qubit_noise_gate(gate_type) && !loc.before => {
                    two_qubit_groups.entry(loc.node).or_default().push(loc_idx);
                }
                GateType::H
                | GateType::F
                | GateType::Fdg
                | GateType::SZ
                | GateType::SZdg
                | GateType::SX
                | GateType::SXdg
                | GateType::SY
                | GateType::SYdg
                | GateType::X
                | GateType::Y
                | GateType::Z
                | GateType::T
                | GateType::Tdg
                | GateType::RX
                | GateType::RY
                | GateType::RZ
                | GateType::U
                | GateType::RXY1Q
                    if !loc.before =>
                {
                    self.process_single_qubit_fault(loc_idx, target)?;
                }
                GateType::Idle if !loc.before && self.noise.uses_dedicated_idle_noise() => {
                    let duration = loc.idle_duration;
                    let families = self
                        .noise
                        .try_idle_channel_families(duration)
                        .map_err(|error| DemBuilderError::ConfigurationError(error.to_string()))?;
                    self.process_idle_fault(loc_idx, families, target)?;
                }
                _ => {}
            }
        }

        if self.noise.has_any_p2_noise() {
            for loc_indices in two_qubit_groups.values() {
                for pair in loc_indices.chunks(2) {
                    if pair.len() == 2 {
                        let loc = &self.influence_map.locations[pair[0]];
                        let other = &self.influence_map.locations[pair[1]];
                        debug_assert_eq!(loc.node, other.node);
                        debug_assert_eq!(loc.noiseless, other.noiseless);
                        let mut discarded = PendingMeasurementNoise::default();
                        let target = if loc.noiseless {
                            &mut discarded
                        } else {
                            &mut mem
                        };
                        self.process_two_qubit_fault(pair[0], pair[1], target)?;
                    }
                }
            }
        }

        Ok(mem.finish(num_measurements))
    }

    fn process_single_pauli_fault(
        &self,
        loc_idx: usize,
        pauli: Pauli,
        prob: f64,
        mem: &mut PendingMeasurementNoise,
    ) {
        let mechanism = self.compute_mechanism(loc_idx, pauli);
        if !mechanism.is_empty() {
            mem.add_mechanism(mechanism, prob);
        }
    }

    fn process_single_qubit_fault(
        &self,
        loc_idx: usize,
        mem: &mut PendingMeasurementNoise,
    ) -> Result<(), DemBuilderError> {
        let loc = &self.influence_map.locations[loc_idx];
        let probabilities = self
            .noise
            .rates_1q_for_operation(loc.gate_type, loc.noise_gate_type);
        let context = format!("one-qubit gate at location {loc_idx}");
        validate_exclusive_probabilities(&probabilities, &context)
            .map_err(|error| DemBuilderError::ConfigurationError(error.to_string()))?;
        let mut exclusive = std::collections::BTreeMap::new();
        for (pauli, probability) in [Pauli::X, Pauli::Y, Pauli::Z]
            .into_iter()
            .zip(probabilities)
        {
            let mechanism = self.compute_mechanism(loc_idx, pauli);
            if mechanism.is_empty() || probability == 0.0 {
                continue;
            }
            *exclusive.entry(mechanism).or_insert(0.0) += probability;
        }
        Self::add_exclusive_signatures(
            loc_idx,
            NoiseChannelKind::SingleQubitGate,
            exclusive,
            &context,
            mem,
        )?;
        Ok(())
    }

    fn process_idle_fault(
        &self,
        loc_idx: usize,
        families: IdleChannelFamilies,
        mem: &mut PendingMeasurementNoise,
    ) -> Result<(), DemBuilderError> {
        let x_mechanism = self.compute_mechanism(loc_idx, Pauli::X);
        let y_mechanism = self.compute_mechanism(loc_idx, Pauli::Y);
        let z_mechanism = self.compute_mechanism(loc_idx, Pauli::Z);
        debug_assert_eq!(
            y_mechanism,
            xor_measurement_mechanisms(Some(&x_mechanism), Some(&z_mechanism))
        );

        for (family_index, probabilities) in families.exclusive.into_iter().enumerate() {
            let mut exclusive = std::collections::BTreeMap::new();
            for (mechanism, probability) in [
                (x_mechanism.clone(), probabilities.px),
                (y_mechanism.clone(), probabilities.py),
                (z_mechanism.clone(), probabilities.pz),
            ] {
                if mechanism.is_empty() || probability == 0.0 {
                    continue;
                }
                *exclusive.entry(mechanism).or_insert(0.0) += probability;
            }

            let context = format!("location {loc_idx} exclusive family {family_index}");
            let fit = fit_exclusive_signatures(
                exclusive,
                |left, right| xor_measurement_mechanisms(Some(left), Some(right)),
                &context,
            )
            .map_err(|error| DemBuilderError::ConfigurationError(error.to_string()))?;
            for (mechanism, probability) in fit.mechanisms {
                mem.add_mechanism(mechanism, probability);
            }
            if let Some((mechanism, magnitude)) = fit.residual {
                mem.add_idle_noise_residual(MeasurementNoiseChannelResidual {
                    location_index: u32::try_from(loc_idx)
                        .expect("fault-location index must fit in residual metadata"),
                    channel_kind: NoiseChannelKind::Idle,
                    mechanism,
                    magnitude,
                });
            }
        }
        for probabilities in families.independent {
            for (mechanism, probability) in [
                (x_mechanism.clone(), probabilities.px),
                (y_mechanism.clone(), probabilities.py),
                (z_mechanism.clone(), probabilities.pz),
            ] {
                if !mechanism.is_empty() && probability != 0.0 {
                    mem.add_mechanism(mechanism, probability);
                }
            }
        }
        Ok(())
    }

    fn process_two_qubit_fault(
        &self,
        loc1: usize,
        loc2: usize,
        mem: &mut PendingMeasurementNoise,
    ) -> Result<(), DemBuilderError> {
        let loc = &self.influence_map.locations[loc1];
        let probabilities = self
            .noise
            .rates_2q_for_operation(loc.gate_type, loc.clifford);
        let context = format!("two-qubit gate at locations {loc1} and {loc2}");
        validate_exclusive_probabilities(&probabilities, &context)
            .map_err(|error| DemBuilderError::ConfigurationError(error.to_string()))?;
        let paulis = [Pauli::I, Pauli::X, Pauli::Y, Pauli::Z];

        let mut effects1: [Option<MeasurementMechanism>; 4] = [None, None, None, None];
        let mut effects2: [Option<MeasurementMechanism>; 4] = [None, None, None, None];

        for &p in &[Pauli::X, Pauli::Y, Pauli::Z] {
            effects1[p.as_u8() as usize] = Some(self.compute_mechanism(loc1, p));
            effects2[p.as_u8() as usize] = Some(self.compute_mechanism(loc2, p));
        }

        let mut exclusive = std::collections::BTreeMap::new();
        for &p1 in &paulis {
            for &p2 in &paulis {
                if p1 == Pauli::I && p2 == Pauli::I {
                    continue;
                }

                let mechanism = if p1 == Pauli::I {
                    effects2[p2.as_u8() as usize].clone().unwrap_or_default()
                } else if p2 == Pauli::I {
                    effects1[p1.as_u8() as usize].clone().unwrap_or_default()
                } else {
                    xor_measurement_mechanisms(
                        effects1[p1.as_u8() as usize].as_ref(),
                        effects2[p2.as_u8() as usize].as_ref(),
                    )
                };

                let index = usize::from(p1.as_u8()) * 4 + usize::from(p2.as_u8()) - 1;
                if !mechanism.is_empty() && probabilities[index] != 0.0 {
                    *exclusive.entry(mechanism).or_insert(0.0) += probabilities[index];
                }
            }
        }
        Self::add_exclusive_signatures(
            loc1,
            NoiseChannelKind::TwoQubitGate,
            exclusive,
            &context,
            mem,
        )?;
        Ok(())
    }

    fn add_exclusive_signatures(
        loc_idx: usize,
        channel_kind: NoiseChannelKind,
        exclusive: std::collections::BTreeMap<MeasurementMechanism, f64>,
        context: &str,
        mem: &mut PendingMeasurementNoise,
    ) -> Result<(), DemBuilderError> {
        let fit = fit_exclusive_signatures(
            exclusive,
            |left, right| xor_measurement_mechanisms(Some(left), Some(right)),
            context,
        )
        .map_err(|error| DemBuilderError::ConfigurationError(error.to_string()))?;
        for (mechanism, probability) in fit.mechanisms {
            mem.add_mechanism(mechanism, probability);
        }
        if let Some((mechanism, magnitude)) = fit.residual {
            mem.add_idle_noise_residual(MeasurementNoiseChannelResidual {
                location_index: u32::try_from(loc_idx)
                    .expect("fault-location index must fit in residual metadata"),
                channel_kind,
                mechanism,
                magnitude,
            });
        }
        Ok(())
    }

    fn compute_mechanism(&self, loc_idx: usize, pauli: Pauli) -> MeasurementMechanism {
        let measurements = self
            .influence_map
            .get_detector_indices(loc_idx, pauli.as_u8());

        let mut meas_vec: SmallVec<[u32; 4]> = measurements.iter().copied().collect();
        meas_vec.sort_unstable();

        MeasurementMechanism::from_sorted(meas_vec)
    }
}

fn xor_measurement_mechanisms(
    a: Option<&MeasurementMechanism>,
    b: Option<&MeasurementMechanism>,
) -> MeasurementMechanism {
    match (a, b) {
        (Some(m1), Some(m2)) => {
            let mut result: SmallVec<[u32; 4]> = SmallVec::new();
            let mut i = 0;
            let mut j = 0;

            while i < m1.measurements.len() && j < m2.measurements.len() {
                match m1.measurements[i].cmp(&m2.measurements[j]) {
                    std::cmp::Ordering::Less => {
                        result.push(m1.measurements[i]);
                        i += 1;
                    }
                    std::cmp::Ordering::Greater => {
                        result.push(m2.measurements[j]);
                        j += 1;
                    }
                    std::cmp::Ordering::Equal => {
                        i += 1;
                        j += 1;
                    }
                }
            }

            result.extend_from_slice(&m1.measurements[i..]);
            result.extend_from_slice(&m2.measurements[j..]);
            MeasurementMechanism::from_sorted(result)
        }
        (Some(m), None) | (None, Some(m)) => m.clone(),
        (None, None) => MeasurementMechanism::new(),
    }
}
