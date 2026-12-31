//! The Monte Carlo functions that build a state vector report a program whose
//! register is too large. The simulator constructor panics on it.

use pecos_engines::MonteCarloEngine;
use pecos_engines::noise::PassThroughNoiseModel;
use pecos_qasm::QASMEngine;
use std::str::FromStr;

#[test]
fn monte_carlo_returns_an_error_for_a_register_that_cannot_be_indexed() {
    let engine = |num_qubits| {
        let program =
            format!("OPENQASM 2.0; qreg q[{num_qubits}]; creg c[1]; X q[0]; measure q[0] -> c[0];");
        Box::new(QASMEngine::from_str(&program).unwrap())
    };
    let noise = || Box::new(PassThroughNoiseModel::new());
    let runs = |n| {
        [
            MonteCarloEngine::new_with_defaults(engine(n)).and_then(|mut sim| sim.run(1)),
            MonteCarloEngine::new_with_depolarizing_noise(engine(n), 0.0)
                .and_then(|mut sim| sim.run(1)),
            MonteCarloEngine::run_with_noise_model(engine(n), noise(), 1, 1, None),
            MonteCarloEngine::run_with_noise_model_and_max_qubits(
                engine(1),
                noise(),
                n,
                1,
                1,
                None,
            ),
        ]
    };
    let max = usize::BITS as usize - 1;
    for result in runs(max) {
        assert_eq!(result.unwrap().len(), 1);
    }
    for result in runs(max + 1) {
        let error = result.map(drop).unwrap_err().to_string();
        let size = format!("a {}-qubit register is too large", max + 1);
        assert!(error.contains(&size), "{error}");
    }
}
