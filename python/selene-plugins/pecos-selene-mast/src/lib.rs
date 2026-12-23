// Copyright 2026 The PECOS Developers
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file
// except in compliance with the License. You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the
// License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either
// express or implied. See the License for the specific language governing permissions and
// limitations under the License.

//! PECOS `Mast` (Magic State injection) simulator plugin for the Selene quantum emulator.
//!
//! Wraps the MAST simulator which handles non-Clifford gates via deferred ancilla
//! projection. Bond dimension stays bounded for Clifford+T circuits.

use anyhow::{Result, anyhow, bail};
use pecos_core::{Angle64, QubitId};
use pecos_simulators::stab_tn::stab_mps::mast::Mast;
use pecos_simulators::{ArbitraryRotationGateable, CliffordGateable};
use selene_core::error_model::BatchResult;
use selene_core::export_simulator_plugin;
use selene_core::operation::{BatchOperation, Operation};
use selene_core::simulator::SimulatorInterface;
use selene_core::simulator::interface::SimulatorInterfaceFactory;
use selene_core::utils::MetricValue;
use std::sync::Arc;

const DEFAULT_MAX_NON_CLIFFORD: usize = 100;

pub struct MastSimulator {
    simulator: Mast,
    n_qubits: u64,
    max_non_clifford: usize,
}

enum Rotation {
    Rxy(QubitId, Angle64, Angle64),
    Rz(QubitId, Angle64),
    Rzz(QubitId, QubitId, Angle64),
    Rxyxy2q(QubitId, QubitId, Angle64, Angle64),
}

impl Rotation {
    fn apply(&self, sim: &mut impl ArbitraryRotationGateable) {
        match *self {
            Self::Rxy(q, theta, phi) => sim.rz(-phi, &[q]).rx(theta, &[q]).rz(phi, &[q]),
            Self::Rz(q, theta) => sim.rz(theta, &[q]),
            Self::Rzz(a, b, theta) => sim.rzz(theta, &[(a, b)]),
            Self::Rxyxy2q(a, b, theta, phi) => sim.rxyxy2q(theta, phi, &[(a, b)]),
        };
    }
}

impl MastSimulator {
    fn check_capacity(&self, symbol: &str, needed: usize) -> Result<()> {
        let remaining = self.simulator.remaining_injections();
        if needed > remaining {
            bail!(
                "{symbol} exceeds injection capacity (needed {needed}, remaining {remaining}, max_non_clifford={}). Pass a larger max_non_clifford to MastPlugin (default {DEFAULT_MAX_NON_CLIFFORD}).",
                self.max_non_clifford
            );
        }
        Ok(())
    }

    fn rotate(&mut self, symbol: &str, rotation: &Rotation) -> Result<()> {
        let mut counter = self.simulator.injection_counter();
        rotation.apply(&mut counter);
        self.check_capacity(symbol, counter.injections())?;
        rotation.apply(&mut self.simulator);
        Ok(())
    }

    fn measure_checked(&mut self, symbol: &str, q: QubitId, reset: bool) -> Result<bool> {
        fn apply(sim: &mut impl CliffordGateable, q: QubitId, reset: bool) -> bool {
            let results = if reset { sim.mpz(&[q]) } else { sim.mz(&[q]) };
            results[0].outcome
        }

        let mut counter = self.simulator.injection_counter();
        apply(&mut counter, q, reset);
        self.check_capacity(symbol, counter.injections())?;
        Ok(apply(&mut self.simulator, q, reset))
    }

    #[allow(clippy::cast_possible_truncation)]
    #[inline]
    const fn to_usize(value: u64) -> usize {
        value as usize
    }
}

#[allow(clippy::unnecessary_wraps, clippy::unused_self)]
impl MastSimulator {
    fn shot_start(&mut self, _shot_id: u64, seed: u64) -> Result<()> {
        self.simulator =
            Mast::with_seed(Self::to_usize(self.n_qubits), self.max_non_clifford, seed);
        Ok(())
    }

    fn shot_end(&mut self) -> Result<()> {
        Ok(())
    }

    fn rxy(&mut self, qubit: u64, theta: f64, phi: f64) -> Result<()> {
        let theta_angle = Angle64::try_from_radians(theta)?;
        let phi_angle = Angle64::try_from_radians(phi)?;
        if qubit >= self.n_qubits {
            return Err(anyhow!(
                "RXY(qubit={qubit}) out of bounds (n_qubits={})",
                self.n_qubits
            ));
        }
        let q = QubitId(Self::to_usize(qubit));
        self.rotate("RXY", &Rotation::Rxy(q, theta_angle, phi_angle))
    }

    fn rz(&mut self, qubit: u64, theta: f64) -> Result<()> {
        let theta_angle = Angle64::try_from_radians(theta)?;
        if qubit >= self.n_qubits {
            return Err(anyhow!(
                "RZ(qubit={qubit}) out of bounds (n_qubits={})",
                self.n_qubits
            ));
        }
        self.rotate(
            "RZ",
            &Rotation::Rz(QubitId(Self::to_usize(qubit)), theta_angle),
        )
    }

    fn rzz(&mut self, qubit1: u64, qubit2: u64, theta: f64) -> Result<()> {
        if qubit1 == qubit2 {
            return Err(anyhow!(
                "RZZ requires distinct qubits; repeated qubit {qubit1}"
            ));
        }
        let theta_angle = Angle64::try_from_radians(theta)?;
        if qubit1 >= self.n_qubits || qubit2 >= self.n_qubits {
            return Err(anyhow!(
                "RZZ(qubit1={qubit1}, qubit2={qubit2}) out of bounds (n_qubits={})",
                self.n_qubits
            ));
        }
        let a = QubitId(Self::to_usize(qubit1));
        let b = QubitId(Self::to_usize(qubit2));
        self.rotate("RZZ", &Rotation::Rzz(a, b, theta_angle))
    }

    fn rxyxy2q(&mut self, qubit1: u64, qubit2: u64, theta: f64, phi: f64) -> Result<()> {
        let theta_angle = Angle64::try_from_radians(theta)?;
        let phi_angle = Angle64::try_from_radians(phi)?;
        if qubit1 >= self.n_qubits || qubit2 >= self.n_qubits || qubit1 == qubit2 {
            return Err(anyhow!(
                "RXYXY2Q requires two distinct qubits below {}, got ({qubit1}, {qubit2})",
                self.n_qubits
            ));
        }
        let a = QubitId(Self::to_usize(qubit1));
        let b = QubitId(Self::to_usize(qubit2));
        self.rotate("RXYXY2Q", &Rotation::Rxyxy2q(a, b, theta_angle, phi_angle))
    }

    fn measure(&mut self, qubit: u64) -> Result<bool> {
        if qubit >= self.n_qubits {
            return Err(anyhow!(
                "Measure(qubit={qubit}) out of bounds (n_qubits={})",
                self.n_qubits
            ));
        }
        self.measure_checked("Measure", QubitId(Self::to_usize(qubit)), false)
    }

    fn postselect(&mut self, qubit: u64, target_value: bool) -> Result<()> {
        if qubit >= self.n_qubits {
            return Err(anyhow!(
                "Postselect(qubit={qubit}) out of bounds (n_qubits={})",
                self.n_qubits
            ));
        }
        let outcome = self.measure_checked("Postselect", QubitId(Self::to_usize(qubit)), false)?;
        if outcome != target_value {
            bail!("Postselect(qubit={qubit}, target={target_value}) failed: got {outcome}");
        }
        Ok(())
    }

    fn reset(&mut self, qubit: u64) -> Result<()> {
        if qubit >= self.n_qubits {
            return Err(anyhow!(
                "Reset(qubit={qubit}) out of bounds (n_qubits={})",
                self.n_qubits
            ));
        }
        self.measure_checked("Reset", QubitId(Self::to_usize(qubit)), true)?;
        Ok(())
    }

    fn get_metric(&mut self, nth_metric: u8) -> Result<Option<(String, MetricValue)>> {
        match nth_metric {
            0 => Ok(Some((
                "max_bond_dim".to_string(),
                MetricValue::U64(self.simulator.max_bond_dim() as u64),
            ))),
            1 => Ok(Some((
                "truncation_error".to_string(),
                MetricValue::F64(self.simulator.truncation_error()),
            ))),
            2 => Ok(Some((
                "num_ancillas_used".to_string(),
                MetricValue::U64(self.simulator.num_ancillas_used() as u64),
            ))),
            _ => Ok(None),
        }
    }

    fn dump_state(&mut self, _file: &std::path::Path, _qubits: &[u64]) -> Result<()> {
        Err(anyhow!("State dumping not supported for Mast"))
    }
}

impl SimulatorInterface for MastSimulator {
    fn exit(&mut self) -> Result<()> {
        Ok(())
    }

    fn shot_start(&mut self, shot_id: u64, seed: u64) -> Result<()> {
        Self::shot_start(self, shot_id, seed)
    }

    fn shot_end(&mut self) -> Result<()> {
        Self::shot_end(self)
    }

    fn handle_operations(&mut self, operations: BatchOperation) -> Result<BatchResult> {
        let mut results = BatchResult::default();
        for operation in operations {
            match operation {
                Operation::RXYGate {
                    qubit_id,
                    theta,
                    phi,
                } => Self::rxy(self, qubit_id, theta, phi)?,
                Operation::RZGate { qubit_id, theta } => Self::rz(self, qubit_id, theta)?,
                Operation::RZZGate {
                    qubit_id_1,
                    qubit_id_2,
                    theta,
                } => {
                    Self::rzz(self, qubit_id_1, qubit_id_2, theta)?;
                }
                Operation::Measure {
                    qubit_id,
                    result_id,
                } => {
                    results.set_bool_result(result_id, Self::measure(self, qubit_id)?);
                }
                Operation::MeasureLeaked {
                    qubit_id,
                    result_id,
                } => {
                    results.set_u64_result(result_id, u64::from(Self::measure(self, qubit_id)?));
                }
                Operation::Reset { qubit_id } => Self::reset(self, qubit_id)?,
                Operation::RPPGate {
                    qubit_id_1,
                    qubit_id_2,
                    theta,
                    phi,
                } => {
                    self.rxyxy2q(qubit_id_1, qubit_id_2, theta, phi)?;
                }
                Operation::Custom { .. } => {}
                _ => bail!("Unsupported Selene operation"),
            }
        }
        Ok(results)
    }

    fn postselect(&mut self, qubit: u64, target_value: bool) -> Result<()> {
        Self::postselect(self, qubit, target_value)
    }

    fn get_metric(&mut self, nth_metric: u8) -> Result<Option<(String, MetricValue)>> {
        Self::get_metric(self, nth_metric)
    }

    fn dump_state(&mut self, file: &std::path::Path, qubits: &[u64]) -> Result<()> {
        Self::dump_state(self, file, qubits)
    }
}

#[derive(Default)]
pub struct MastSimulatorFactory;

impl SimulatorInterfaceFactory for MastSimulatorFactory {
    type Interface = MastSimulator;

    fn init(
        self: Arc<Self>,
        n_qubits: u64,
        args: &[impl AsRef<str>],
    ) -> Result<Box<Self::Interface>> {
        // Selene passes a placeholder argv[0] before the plugin arguments.
        let max_nc = if let Some(arg) = args.get(1) {
            let value = arg.as_ref();
            value.parse::<usize>().map_err(|err| {
                anyhow!(
                    "Mast plugin expects a non-negative integer that fits in usize for max_non_clifford, got '{value}': {err}"
                )
            })?
        } else {
            DEFAULT_MAX_NON_CLIFFORD
        };
        if n_qubits == 0 {
            bail!("Number of qubits must be greater than 0");
        }
        let num_qubits = usize::try_from(n_qubits).map_err(|_| {
            anyhow!("n_qubits={n_qubits} exceeds this platform's index range. Use fewer qubits.")
        })?;
        if num_qubits.checked_add(max_nc).is_none() {
            bail!("n_qubits + max_non_clifford exceeds platform capacity");
        }
        Ok(Box::new(MastSimulator {
            simulator: Mast::with_seed(num_qubits, max_nc, 0),
            n_qubits,
            max_non_clifford: max_nc,
        }))
    }
}

export_simulator_plugin!(crate::MastSimulatorFactory);

#[cfg(test)]
mod tests {
    use super::{DEFAULT_MAX_NON_CLIFFORD, MastSimulatorFactory};
    use selene_core::simulator::conformance_testing::run_basic_tests;
    use std::sync::Arc;

    #[test]
    fn factory_rejects_invalid_injection_capacity() {
        use selene_core::simulator::interface::SimulatorInterfaceFactory;
        let too_large = (u128::from(u64::MAX) + 1).to_string();
        for (value, reason) in [
            ("-1", "invalid digit found in string"),
            ("1.5", "invalid digit found in string"),
            (too_large.as_str(), "number too large to fit in target type"),
        ] {
            let error = Arc::new(MastSimulatorFactory)
                .init(1, &["", value])
                .err()
                .expect("invalid capacity must fail before constructing Mast");
            assert_eq!(
                error.to_string(),
                format!(
                    "Mast plugin expects a non-negative integer that fits in usize for max_non_clifford, got '{value}': {reason}"
                )
            );
        }
    }

    #[test]
    fn factory_rejects_overflowing_injection_capacity() {
        use selene_core::simulator::interface::SimulatorInterfaceFactory;
        let error = Arc::new(MastSimulatorFactory)
            .init(1, &["", &usize::MAX.to_string()])
            .err()
            .expect("the injection budget plus one data qubit overflows usize");
        assert_eq!(
            error.to_string(),
            "n_qubits + max_non_clifford exceeds platform capacity"
        );
    }

    #[test]
    fn capacity_errors_precede_every_injection_in_an_operation() -> anyhow::Result<()> {
        use selene_core::simulator::interface::SimulatorInterfaceFactory;
        let mut sim = Arc::new(MastSimulatorFactory).init(2, &["", "1"])?;
        sim.shot_start(0, 17)?;

        // The first RZ in RXY would fit, but the full operation needs three.
        let error = sim
            .rxy(0, 0.37, 0.23)
            .expect_err("RXY must fail before the first RZ");
        assert_eq!(
            error.to_string(),
            format!(
                "RXY exceeds injection capacity (needed 3, remaining 1, max_non_clifford=1). Pass a larger max_non_clifford to MastPlugin (default {DEFAULT_MAX_NON_CLIFFORD})."
            )
        );
        assert_eq!(sim.simulator.num_ancillas_used(), 0);

        sim.rz(1, 0.37)?;
        for (symbol, needed, result) in [
            ("RZ", 1, sim.rz(0, 0.37)),
            ("RXY", 3, sim.rxy(0, 0.37, 0.23)),
            ("RZZ", 1, sim.rzz(0, 1, 0.37)),
            ("RXYXY2Q", 5, sim.rxyxy2q(0, 1, 0.37, 0.23)),
        ] {
            let error = result.expect_err("no injection slots remain");
            assert_eq!(
                error.to_string(),
                format!(
                    "{symbol} exceeds injection capacity (needed {needed}, remaining 0, max_non_clifford=1). Pass a larger max_non_clifford to MastPlugin (default {DEFAULT_MAX_NON_CLIFFORD})."
                )
            );
        }
        assert_eq!(sim.simulator.num_ancillas_used(), 1);
        Ok(())
    }

    #[test]
    fn measurement_handlers_check_pending_rotations_before_projection() -> anyhow::Result<()> {
        use selene_core::simulator::interface::SimulatorInterfaceFactory;
        let mut sim = Arc::new(MastSimulatorFactory).init(1, &["", "0"])?;
        // The plugin normally uses immediate injection. Exercise the same
        // handlers with a pending angle that would be flushed by measurement.
        sim.simulator = super::Mast::with_seed(1, 0, 17).with_merge_rz(true);
        sim.rz(0, 0.37)?;
        for (symbol, result) in [
            ("Measure", sim.measure(0).map(drop)),
            ("Postselect", sim.postselect(0, false)),
            ("Reset", sim.reset(0)),
        ] {
            let error = result.expect_err("measurement must reject a pending injection");
            assert_eq!(
                error.to_string(),
                format!(
                    "{symbol} exceeds injection capacity (needed 1, remaining 0, max_non_clifford=0). Pass a larger max_non_clifford to MastPlugin (default {DEFAULT_MAX_NON_CLIFFORD})."
                )
            );
        }
        sim.rz(0, -0.37)?;
        assert!(!sim.measure(0)?);
        Ok(())
    }

    #[test]
    fn two_qubit_operations_reject_repeated_operands() {
        use selene_core::operation::{BatchOperation, Operation};
        use selene_core::simulator::{SimulatorInterface, interface::SimulatorInterfaceFactory};
        for theta in [
            0.0,
            std::f64::consts::FRAC_PI_2,
            std::f64::consts::PI,
            3.0 * std::f64::consts::FRAC_PI_2,
        ] {
            for (gate, operation) in [
                (
                    "RZZ",
                    Operation::RZZGate {
                        qubit_id_1: 1,
                        qubit_id_2: 1,
                        theta,
                    },
                ),
                (
                    "RXYXY2Q",
                    Operation::RPPGate {
                        qubit_id_1: 1,
                        qubit_id_2: 1,
                        theta,
                        phi: 0.0,
                    },
                ),
            ] {
                let mut sim = Arc::new(MastSimulatorFactory)
                    .init(2, &[String::new()])
                    .expect("create plugin");
                sim.shot_start(0, 17).expect("start shot");
                let error = sim
                    .handle_operations(BatchOperation::error_model(vec![operation]))
                    .err()
                    .expect("repeated operands must return an error, never unwind through FFI");
                let message = error.to_string();
                assert!(message.contains(gate), "{message}");
                assert!(message.contains("distinct"), "{message}");
                assert!(message.contains('1'), "{message}");
            }
        }
    }

    #[test]
    fn nonfinite_runtime_angles_are_errors() {
        use selene_core::operation::{BatchOperation, Operation};
        use selene_core::simulator::{SimulatorInterface, interface::SimulatorInterfaceFactory};
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut sim = std::sync::Arc::new(super::MastSimulatorFactory)
                .init(2, &[String::new()])
                .unwrap();
            sim.shot_start(0, 17).unwrap();
            let error = sim
                .handle_operations(BatchOperation::error_model(vec![Operation::RPPGate {
                    qubit_id_1: 0,
                    qubit_id_2: 1,
                    theta: 0.0,
                    phi: value,
                }]))
                .err()
                .expect("nonfinite axis must fail");
            assert!(error.to_string().contains(&value.to_string()));
        }
    }

    #[test]
    fn basic_conformance_test() {
        let interface = Arc::new(MastSimulatorFactory);
        let args: Vec<String> = vec![String::new()];
        run_basic_tests(interface, args);
    }

    #[test]
    fn rpp_batch_rotates_both_qubits_and_checks_targets() {
        use selene_core::operation::{BatchOperation, Operation};
        use selene_core::simulator::{SimulatorInterface, interface::SimulatorInterfaceFactory};

        let args = vec![String::new()];
        let mut sim = Arc::new(MastSimulatorFactory).init(3, &args).unwrap();
        sim.shot_start(0, 17).unwrap();
        // Two quarter turns give a half turn, so |00> becomes |11> for
        // any shared axis. Qubit 1 isn't targeted and should stay at zero.
        for _ in 0..2 {
            sim.handle_operations(BatchOperation::error_model(vec![Operation::RPPGate {
                qubit_id_1: 2,
                qubit_id_2: 0,
                theta: std::f64::consts::FRAC_PI_2,
                phi: 0.37,
            }]))
            .unwrap();
        }
        let results = sim
            .handle_operations(BatchOperation::error_model(vec![
                Operation::Measure {
                    qubit_id: 0,
                    result_id: 0,
                },
                Operation::Measure {
                    qubit_id: 1,
                    result_id: 1,
                },
                Operation::Measure {
                    qubit_id: 2,
                    result_id: 2,
                },
            ]))
            .unwrap();
        assert_eq!(
            results
                .bool_results
                .iter()
                .map(|r| r.value)
                .collect::<Vec<_>>(),
            vec![true, false, true]
        );
        for (first, second) in [(0, 3), (3, 0), (1, 1)] {
            assert!(
                sim.handle_operations(BatchOperation::error_model(vec![Operation::RPPGate {
                    qubit_id_1: first,
                    qubit_id_2: second,
                    theta: 0.0,
                    phi: 0.0,
                }]))
                .is_err()
            );
        }
    }
}
