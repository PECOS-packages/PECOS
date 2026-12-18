// Copyright 2026 The PECOS Developers
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
// in compliance with the License. You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the
// License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
// either express or implied. See the License for the specific language governing permissions and
// limitations under the License.

//! Opt-in distance certification using `CaDiCaL` and the formally verified `cake_lpr` checker.
//!
//! Each LRAT proof establishes UNSAT for the emitted CNF. The trusted base comprises the
//! Tseitin/Sinz encoding in [`DistanceProblem::to_dimacs`], the native Rust certification loop
//! (including SAT witness validation and the zero-assignment shortcut), the built `cake_lpr`
//! binary (CakeML-generated assembly, `basis_ffi.c`, and the C compiler and assembler), and the
//! stdout-line protocol that reports verification. The zero assignment violates `L e != 0` in
//! distance problems. For coset problems, PECOS returns zero when all affine targets are zero.
//!
//! Threat model: the result is sound against a *wrong* solver. Every `CaDiCaL` answer is checked:
//! SAT natively, UNSAT by `cake_lpr` on a fresh CNF copy written after the solver exits, and
//! special files (FIFOs, symlinks) are refused. It is not sound against a *malicious* solver that
//! runs as the same user: a process it leaves behind can still replace the checker's copy between
//! writing and checking, and any same-user process could replace `cake_lpr` itself. If that
//! matters, run `CaDiCaL` confined (a separate user or a sandbox without write access to
//! `work_dir`).

use crate::{CertifiedDistance, DistanceCertificationError, DistanceProblem, SolverAnswer};
use sha2::{Digest, Sha256};
use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt as _, PermissionsExt as _};
use std::path::{Path, PathBuf};
use std::process::{self, Command, ExitStatus, Output};
use std::sync::atomic::{AtomicUsize, Ordering};
use thiserror::Error;

/// External proof tools and their artifact directory.
#[derive(Clone, Debug)]
pub struct ProofTools {
    /// Absolute path to the `CaDiCaL` executable.
    pub cadical: PathBuf,
    /// Absolute path to the `cake_lpr` executable.
    pub cake_lpr: PathBuf,
    /// Existing directory in which each call creates a fresh subdirectory.
    pub work_dir: PathBuf,
    /// Keep the call's artifacts on success. Certification failures preserve them for diagnosis.
    pub keep_artifacts: bool,
}

/// Digest record for one bound whose UNSAT proof passed `cake_lpr`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckedUnsat {
    /// Weight bound of the emitted CNF.
    pub weight: usize,
    /// SHA-256 of the exact DIMACS bytes written for this bound, in lowercase hex.
    pub cnf_sha256: String,
    /// SHA-256 of the checked LRAT file, in lowercase hex.
    pub proof_sha256: String,
}

/// Result of a proof-checked search through the requested weight bound.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProofCheckedDistance {
    /// The natively verified witness and exact distance, if found. The
    /// [`CertifiedDistance::unsat_trusted_below`] prefix at positive weights is backed by
    /// `checked_unsat`.
    pub certified: Option<CertifiedDistance>,
    /// One record per positive bound below the distance, or through the clamped maximum when no
    /// witness was found. The zero-assignment shortcut produces no records.
    pub checked_unsat: Vec<CheckedUnsat>,
}

/// Failure to certify a distance using the external proof tools.
#[derive(Debug, Error)]
pub enum ProofCheckError {
    /// The configured path to a tool is relative.
    #[error("{tool} tool path {path:?} is relative. Supply an absolute path to the executable.")]
    RelativeToolPath {
        /// Name of the tool.
        tool: &'static str,
        /// Configured executable path.
        path: PathBuf,
    },
    /// The configured tool path could not be accessed.
    #[error(
        "{tool} tool path {path:?} is unavailable: {source}. Build or install the tool and check the path."
    )]
    ToolUnavailable {
        /// Name of the tool.
        tool: &'static str,
        /// Configured executable path.
        path: PathBuf,
        /// Underlying filesystem error.
        #[source]
        source: io::Error,
    },
    /// The tool path does not refer to an executable file.
    #[error(
        "{tool} tool path {path:?} is not executable. Supply an executable file with permission to run it."
    )]
    ToolNotExecutable {
        /// Name of the tool.
        tool: &'static str,
        /// Configured executable path.
        path: PathBuf,
    },
    /// The configured work directory is missing, inaccessible, or a different file type.
    #[error(
        "proof work directory {path:?} is unavailable: {source}. Create an accessible, writable directory."
    )]
    WorkDirUnavailable {
        /// Configured work directory path.
        path: PathBuf,
        /// Underlying filesystem error.
        #[source]
        source: io::Error,
    },
    /// A filesystem operation on a proof artifact or its directory failed.
    #[error(
        "could not {operation} at {path:?}: {source}. Check the proof work directory and available disk space."
    )]
    ArtifactIo {
        /// Description of the operation that failed.
        operation: &'static str,
        /// Path involved in the failed operation.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: io::Error,
    },
    /// A proof tool could not be run to completion.
    #[error(
        "could not run tool {tool:?} at weight {weight} with CNF {cnf:?} and proof {proof:?}: {source}. Check that the executable can run on this machine."
    )]
    ToolLaunch {
        /// Tool executable path.
        tool: PathBuf,
        /// Weight bound of the decision problem.
        weight: usize,
        /// Path to the DIMACS input.
        cnf: PathBuf,
        /// Path to the LRAT artifact.
        proof: PathBuf,
        /// Underlying subprocess I/O error.
        #[source]
        source: io::Error,
    },
    /// `CaDiCaL` exited without reporting SAT or UNSAT.
    #[error(
        "CaDiCaL gave no answer at weight {weight} ({status}) using {tool:?}, CNF {cnf:?}, and proof {proof:?}. Check the CaDiCaL build and the tool output.\n{output}"
    )]
    NoAnswer {
        /// Solver executable path.
        tool: PathBuf,
        /// Weight bound of the undecided problem.
        weight: usize,
        /// Path to the DIMACS input.
        cnf: PathBuf,
        /// Path designated for the LRAT output.
        proof: PathBuf,
        /// Solver subprocess exit status.
        status: ExitStatus,
        /// First lines of solver stdout and stderr.
        output: String,
    },
    /// `CaDiCaL` reported SAT with an unparsable model.
    #[error(
        "could not parse the CaDiCaL SAT model at weight {weight} ({status}) from {tool:?} for CNF {cnf:?} and proof {proof:?}. Check that CaDiCaL emits DIMACS model lines.\n{details}"
    )]
    SatModel {
        /// Solver executable path.
        tool: PathBuf,
        /// Weight bound at which the solver reported SAT.
        weight: usize,
        /// Path to the DIMACS input.
        cnf: PathBuf,
        /// Path designated for the LRAT output.
        proof: PathBuf,
        /// Solver subprocess exit status.
        status: ExitStatus,
        /// Parse failure and first lines of solver stdout and stderr.
        details: String,
    },
    /// The CNF file differed from the emitted DIMACS before proof checking.
    #[error(
        "CNF {cnf:?} changed at weight {weight} before checking proof {proof:?}. Keep the proof artifacts unchanged during certification."
    )]
    CnfChanged {
        /// Weight bound of the decision problem.
        weight: usize,
        /// Path to the changed DIMACS file.
        cnf: PathBuf,
        /// Path to the proof produced by the solver.
        proof: PathBuf,
    },
    /// The LRAT file had different digests before and after proof checking.
    #[error(
        "LRAT proof {proof:?} at weight {weight} for CNF {cnf:?} has different SHA-256 digests before and after checking. Keep the proof artifacts unchanged during certification."
    )]
    ProofChanged {
        /// Weight bound of the decision problem.
        weight: usize,
        /// Path to the DIMACS input.
        cnf: PathBuf,
        /// Path to the changed LRAT file.
        proof: PathBuf,
    },
    /// `cake_lpr` did not report successful verification on stdout.
    #[error(
        "cake_lpr did not verify the proof (rejected, or failed to run to completion) at weight {weight} ({status}) using {tool:?}, CNF {cnf:?}, and proof {proof:?}. Expected an exact 's VERIFIED UNSAT' stdout line. Check the tool output and the LRAT file.\n{output}"
    )]
    ProofRejected {
        /// Checker executable path.
        tool: PathBuf,
        /// Weight bound of the decision problem.
        weight: usize,
        /// Path to the DIMACS input.
        cnf: PathBuf,
        /// Path to the LRAT proof that was checked.
        proof: PathBuf,
        /// Checker subprocess exit status.
        status: ExitStatus,
        /// First lines of checker stdout and stderr.
        output: String,
    },
    /// The native distance certification loop failed.
    #[error(transparent)]
    Certification(#[from] DistanceCertificationError),
    /// A native certification error with the retained artifacts' location.
    #[error("{source}. Inspect the CaDiCaL witness and the artifacts in {directory:?}.")]
    CertificationArtifacts {
        /// Directory containing the retained artifacts.
        directory: PathBuf,
        /// Underlying certification error.
        #[source]
        source: Box<ProofCheckError>,
    },
    /// A native witness contradicts an earlier proof for the emitted CNF.
    #[error(
        "the SAT answer at weight bound {weight} has a natively verified witness of weight {actual}, contradicting the earlier UNSAT check at weight {actual}. Inspect the distance encoding and artifacts in {directory:?}."
    )]
    EncodingInconsistent {
        /// Bound at which the solver reported SAT.
        weight: usize,
        /// Native weight of the witness.
        actual: usize,
        /// Directory containing the retained artifacts.
        directory: PathBuf,
    },
}

/// Certifies distance through `max_weight` using `CaDiCaL` and an LRAT checker.
///
/// The bound is clamped to the number of bits or physical qubits that carry weight. When the
/// search is clamped and `certified` is `None`, it has excluded all possible weights.
///
/// Concurrent calls may share a `work_dir` you control. Each creates a fresh subdirectory and
/// gives the checker its own copy of the emitted CNF. This is sound against a wrong solver, not
/// against a malicious same-user one (see the module docs). Neither subprocess has a time limit.
/// A hung tool blocks certification.
///
/// # Errors
///
/// Returns an error for invalid tool paths, artifact I/O failures, undecided or malformed solver
/// answers, rejected proofs, or SAT witnesses that fail native verification or contradict an
/// earlier proof. When a call has created artifacts, their location is included in the error.
/// A filesystem error during cleanup can leave a partially removed directory.
pub fn proof_checked_distance(
    problem: &DistanceProblem,
    max_weight: usize,
    tools: &ProofTools,
) -> Result<ProofCheckedDistance, ProofCheckError> {
    validate_tool("CaDiCaL", &tools.cadical)?;
    validate_tool("cake_lpr", &tools.cake_lpr)?;
    let work_dir = std::path::absolute(&tools.work_dir)
        .and_then(|path| {
            if fs::metadata(&path)?.is_dir() {
                Ok(path)
            } else {
                Err(io::Error::from(io::ErrorKind::NotADirectory))
            }
        })
        .map_err(|source| ProofCheckError::WorkDirUnavailable {
            path: tools.work_dir.clone(),
            source,
        })?;
    let directory = create_call_directory(&work_dir)?;

    let mut checked_unsat = Vec::new();
    let mut tool_error = None;
    let max_weight = max_weight.min(problem.max_possible_weight());
    let result = problem.certify_distance_with(max_weight, |dimacs, weight| {
        match solve_bound(tools, &directory, dimacs, weight, problem.num_vars()) {
            Ok((answer, record)) => {
                checked_unsat.extend(record);
                answer
            }
            Err(error) => {
                tool_error = Some(error);
                SolverAnswer::Unknown
            }
        }
    });
    if let Some(error) = tool_error {
        return Err(error);
    }
    let certified = result.map_err(|error| ProofCheckError::CertificationArtifacts {
        directory: directory.clone(),
        source: Box::new(error.into()),
    })?;
    if let Some(result) = &certified
        && result.distance < result.unsat_trusted_below
    {
        return Err(ProofCheckError::EncodingInconsistent {
            weight: result.unsat_trusted_below,
            actual: result.distance,
            directory,
        });
    }
    if !tools.keep_artifacts {
        fs::remove_dir_all(&directory).map_err(|source| {
            artifact_io("remove the completed call directory", &directory, source)
        })?;
    }
    Ok(ProofCheckedDistance {
        certified,
        checked_unsat,
    })
}

fn validate_tool(tool: &'static str, path: &Path) -> Result<(), ProofCheckError> {
    if !path.is_absolute() {
        return Err(ProofCheckError::RelativeToolPath {
            tool,
            path: path.into(),
        });
    }
    let metadata = fs::metadata(path).map_err(|source| ProofCheckError::ToolUnavailable {
        tool,
        path: path.into(),
        source,
    })?;
    #[cfg(unix)]
    let executable = metadata.permissions().mode() & 0o111 != 0;
    #[cfg(not(unix))]
    let executable = true;
    if !metadata.is_file() || !executable {
        return Err(ProofCheckError::ToolNotExecutable {
            tool,
            path: path.into(),
        });
    }
    Ok(())
}

fn create_call_directory(work_dir: &Path) -> Result<PathBuf, ProofCheckError> {
    static NEXT_CALL: AtomicUsize = AtomicUsize::new(0);
    loop {
        let call = NEXT_CALL.fetch_add(1, Ordering::Relaxed);
        let directory = work_dir.join(format!("proof-checked-{}-{call}", process::id()));
        match create_private_directory(&directory) {
            Ok(()) => return Ok(directory),
            Err(source) if source.kind() == io::ErrorKind::AlreadyExists => {}
            Err(source) => {
                return Err(artifact_io("create the call directory", &directory, source));
            }
        }
    }
}

fn create_private_directory(path: &Path) -> io::Result<()> {
    let mut builder = fs::DirBuilder::new();
    builder.recursive(false);
    #[cfg(unix)]
    builder.mode(0o700);
    builder.create(path)
}

fn write_dimacs(path: &Path, dimacs: &str) -> Result<(), ProofCheckError> {
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .and_then(|mut file| file.write_all(dimacs.as_bytes()))
        .map_err(|source| artifact_io("create and write DIMACS", path, source))
}

fn solve_bound(
    tools: &ProofTools,
    directory: &Path,
    dimacs: &str,
    weight: usize,
    num_vars: usize,
) -> Result<(SolverAnswer, Option<CheckedUnsat>), ProofCheckError> {
    let cnf = directory.join(format!("w{weight}.cnf"));
    let proof = cnf.with_extension("lrat");
    write_dimacs(&cnf, dimacs)?;
    // Include dangling symlinks when checking whether CaDiCaL's output path already exists.
    match proof.symlink_metadata() {
        Err(source) if source.kind() == io::ErrorKind::NotFound => {}
        result => {
            let source = result
                .err()
                .unwrap_or_else(|| io::Error::from(io::ErrorKind::AlreadyExists));
            return Err(artifact_io("ensure a fresh proof path", &proof, source));
        }
    }

    let output = run_tool(
        Command::new(&tools.cadical).args(["-q", "--lrat=true", "--binary=false"]),
        weight,
        &cnf,
        &proof,
    )?;
    match output.status.code() {
        Some(10) => {
            let witness = parse_sat_model(&output.stdout, num_vars).map_err(|reason| {
                ProofCheckError::SatModel {
                    tool: tools.cadical.clone(),
                    weight,
                    cnf: cnf.clone(),
                    proof: proof.clone(),
                    status: output.status,
                    details: format!("{reason}\n{}", first_output_lines(&output)),
                }
            })?;
            require_regular_artifact(&proof)?;
            Ok((SolverAnswer::Sat(witness), None))
        }
        Some(20) => {
            // Detect changes to the solver's input and give the checker a fresh copy.
            let cnf_digest = Sha256::digest(dimacs.as_bytes());
            if sha256_file(&cnf)? != cnf_digest {
                return Err(ProofCheckError::CnfChanged { weight, cnf, proof });
            }
            let check_dir = directory.join(format!("check-w{weight}"));
            create_private_directory(&check_dir).map_err(|source| {
                artifact_io("create the checker directory", &check_dir, source)
            })?;
            let cnf = check_dir.join(format!("w{weight}.cnf"));
            write_dimacs(&cnf, dimacs)?;
            let proof_digest = sha256_file(&proof)?;
            check_lrat(&tools.cake_lpr, weight, &cnf, &proof)?;
            if sha256_file(&proof)? != proof_digest {
                return Err(ProofCheckError::ProofChanged { weight, cnf, proof });
            }
            let record = CheckedUnsat {
                weight,
                cnf_sha256: hex_digest(&cnf_digest),
                proof_sha256: hex_digest(&proof_digest),
            };
            Ok((SolverAnswer::Unsat, Some(record)))
        }
        _ => Err(ProofCheckError::NoAnswer {
            tool: tools.cadical.clone(),
            weight,
            cnf,
            proof,
            status: output.status,
            output: first_output_lines(&output),
        }),
    }
}

pub(crate) fn check_lrat(
    cake_lpr: &Path,
    weight: usize,
    cnf: &Path,
    proof: &Path,
) -> Result<(), ProofCheckError> {
    require_regular_artifact(cnf)?;
    require_regular_artifact(proof)?;
    let output = run_tool(&mut Command::new(cake_lpr), weight, cnf, proof)?;
    // cake_lpr also exits successfully when it rejects a proof.
    if String::from_utf8_lossy(&output.stdout)
        .lines()
        .any(|line| line == "s VERIFIED UNSAT")
    {
        Ok(())
    } else {
        Err(ProofCheckError::ProofRejected {
            tool: cake_lpr.into(),
            weight,
            cnf: cnf.into(),
            proof: proof.into(),
            status: output.status,
            output: first_output_lines(&output),
        })
    }
}

fn run_tool(
    command: &mut Command,
    weight: usize,
    cnf: &Path,
    proof: &Path,
) -> Result<Output, ProofCheckError> {
    command
        .env_clear()
        .arg(cnf)
        .arg(proof)
        .output()
        .map_err(|source| ProofCheckError::ToolLaunch {
            tool: command.get_program().into(),
            weight,
            cnf: cnf.into(),
            proof: proof.into(),
            source,
        })
}

fn parse_sat_model(stdout: &[u8], num_vars: usize) -> Result<Vec<bool>, &'static str> {
    let stdout = std::str::from_utf8(stdout).map_err(|_| "stdout is not UTF-8")?;
    if !stdout.lines().any(|line| line == "s SATISFIABLE") {
        return Err("missing 's SATISFIABLE' status line");
    }
    let mut assignment = vec![None; num_vars];
    for line in stdout.lines() {
        let mut tokens = line.split_ascii_whitespace();
        if tokens.next() != Some("v") {
            continue;
        }
        while let Some(token) = tokens.next() {
            let literal: i32 = token.parse().map_err(|_| "invalid model literal")?;
            if literal == 0 {
                if tokens.next().is_some() {
                    return Err("extra tokens after the model terminator");
                }
                // CaDiCaL can omit variables that do not occur in any clause. Default
                // them to false, and let the native witness check validate the assignment.
                return Ok(assignment
                    .into_iter()
                    .map(Option::unwrap_or_default)
                    .collect());
            }
            if literal == i32::MIN {
                return Err("invalid model literal");
            }
            if let Some(value) = assignment.get_mut(literal.unsigned_abs() as usize - 1) {
                let selected = literal > 0;
                if value
                    .replace(selected)
                    .is_some_and(|prior| prior != selected)
                {
                    return Err("contradictory model literals for a primary variable");
                }
            }
        }
    }
    Err("missing terminating 0 in the DIMACS model")
}

fn require_regular_artifact(path: &Path) -> Result<(), ProofCheckError> {
    let check_error = |source| artifact_io("validate the artifact type", path, source);
    if !path.symlink_metadata().map_err(check_error)?.is_file() {
        return Err(check_error(io::Error::new(
            io::ErrorKind::InvalidData,
            "expected a regular file",
        )));
    }
    Ok(())
}

fn sha256_file(path: &Path) -> Result<sha2::digest::Output<Sha256>, ProofCheckError> {
    let read_error = |source| artifact_io("read and hash the artifact", path, source);
    require_regular_artifact(path)?;
    let mut file = File::open(path).map_err(read_error)?;
    let mut hasher = Sha256::new();
    let mut chunk = [0; 8192];
    loop {
        let len = match file.read(&mut chunk) {
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            result => result.map_err(read_error)?,
        };
        if len == 0 {
            return Ok(hasher.finalize());
        }
        hasher.update(&chunk[..len]);
    }
}

fn hex_digest(digest: &[u8]) -> String {
    let mut hex = String::with_capacity(digest.len() * 2);
    for b in digest {
        write!(hex, "{b:02x}").expect("writing to String cannot fail");
    }
    hex
}

fn artifact_io(operation: &'static str, path: &Path, source: io::Error) -> ProofCheckError {
    ProofCheckError::ArtifactIo {
        operation,
        path: path.into(),
        source,
    }
}

fn first_output_lines(output: &Output) -> String {
    fn first_lines(bytes: &[u8]) -> String {
        let output = String::from_utf8_lossy(bytes);
        output
            .lines()
            .take(6)
            .map(|line| line.chars().take(300).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n")
    }

    format!(
        "stdout (first lines):\n{}\nstderr (first lines):\n{}",
        first_lines(&output.stdout),
        first_lines(&output.stderr)
    )
}

#[cfg(test)]
mod tests;
