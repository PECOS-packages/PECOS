//! Register-bound validation for simulator operands.

use pecos_core::QubitId;

/// Check an operand before narrowing it or accessing simulator state.
///
/// # Panics
/// Panics if `index >= num_qubits`, naming the simulator, index, capacity and remedy.
#[inline]
pub fn check_qubit(index: usize, num_qubits: usize, simulator: &str) {
    if index >= num_qubits {
        reject_qubit(index, num_qubits, simulator);
    }
}

/// Keep the diagnostic out of the gate paths that inline [`check_qubit`].
#[cold]
#[inline(never)]
fn reject_qubit(index: usize, num_qubits: usize, simulator: &str) -> ! {
    panic!(
        "{simulator}: qubit {index} is out of range for a {num_qubits}-qubit register; {}",
        qubit_index_remedy(index, num_qubits)
    );
}

/// Check every operand of a gate or measurement batch with [`check_qubit`].
///
/// Fixed-register backends call this from
/// [`CliffordGateable::validate_qubits`](crate::CliffordGateable::validate_qubits).
///
/// # Panics
/// Panics on the first operand outside the register.
#[inline]
pub fn check_qubits(qubits: &[QubitId], num_qubits: usize, simulator: &str) {
    for qubit in qubits {
        check_qubit(qubit.index(), num_qubits, simulator);
    }
}

/// Largest register whose number of basis states fits in `usize`.
pub const MAX_STATE_VECTOR_QUBITS: usize = usize::BITS as usize - 1;

/// Largest register of a density matrix, which stores two basis-state indices in one `usize`.
pub const MAX_DENSITY_MATRIX_QUBITS: usize = MAX_STATE_VECTOR_QUBITS / 2;

/// Check that a simulator can index every basis state of a register.
///
/// The state vector and density matrix constructors panic on a register that
/// fails this check. Code that can return an error calls it first.
///
/// # Errors
/// Returns a message that names the simulator, the register size and the limit.
pub fn try_register_size(
    num_qubits: usize,
    max_qubits: usize,
    simulator: &str,
) -> Result<(), String> {
    if num_qubits > max_qubits {
        return Err(format!(
            "{simulator}: a {num_qubits}-qubit register is too large; \
             its basis-state indices allow at most {max_qubits} qubits"
        ));
    }
    Ok(())
}

/// Panic if a register fails [`try_register_size`].
pub(crate) fn check_register_size(num_qubits: usize, max_qubits: usize, simulator: &str) {
    if let Err(message) = try_register_size(num_qubits, max_qubits, simulator) {
        panic!("{message}");
    }
}

/// Number of basis states of a register, for storage with one amplitude per state.
pub(crate) fn basis_size(num_qubits: usize, simulator: &str) -> usize {
    check_register_size(num_qubits, MAX_STATE_VECTOR_QUBITS, simulator);
    1 << num_qubits
}

/// Check a basis-state index. Call before changing or reading the state.
#[inline]
pub(crate) fn check_basis_state(basis_state: usize, num_qubits: usize, simulator: &str) {
    assert!(
        basis_state < 1 << num_qubits,
        "{simulator}: basis state {basis_state} is out of range for a {num_qubits}-qubit register"
    );
}

/// Explain how to correct an invalid operand for this register size.
/// Called only when constructing an error, outside successful gate paths.
#[must_use]
pub fn qubit_index_remedy(index: usize, num_qubits: usize) -> String {
    if num_qubits == 0 {
        match index.checked_add(1) {
            Some(required) => format!("construct it with at least {required} qubits"),
            None => "use a smaller qubit index and construct it with enough qubits to contain that index".to_owned(),
        }
    } else {
        format!("use a qubit index below {num_qubits}, or construct the simulator with more qubits")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn valid_last_operand() {
        check_qubit(16383, 16384, "GpuStab");
    }

    #[test]
    #[should_panic(
        expected = "GpuStab: qubit 16384 is out of range for a 16384-qubit register; use a qubit index below 16384, or construct the simulator with more qubits"
    )]
    fn first_invalid_operand() {
        check_qubit(16384, 16384, "GpuStab");
    }
}
