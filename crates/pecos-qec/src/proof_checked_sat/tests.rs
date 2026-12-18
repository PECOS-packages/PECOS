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

use super::*;
use crate::{ParityCheckMatrix, StabilizerCode, StabilizerCodeSpec, certified_distance};
use rand::{RngExt as _, SeedableRng as _, rngs::SmallRng};
use tempfile::tempdir;

fn tools_from_env(work_dir: &Path) -> ProofTools {
    let tool_path = |variable| {
        std::env::var_os(variable)
            .filter(|path| !path.is_empty())
            .unwrap_or_else(|| panic!("set {variable} to the absolute path of the executable"))
            .into()
    };
    ProofTools {
        cadical: tool_path("PECOS_CADICAL"),
        cake_lpr: tool_path("PECOS_CAKE_LPR"),
        work_dir: work_dir.into(),
        keep_artifacts: false,
    }
}

fn stabilizer_problem(code: &StabilizerCode) -> DistanceProblem {
    let spec = StabilizerCodeSpec::from_stabilizer_code(code).unwrap();
    DistanceProblem::from_stabilizer_spec(&spec).unwrap()
}

fn assert_matches_batsat(problem: &DistanceProblem, max_weight: usize, tools: &ProofTools) {
    let expected = certified_distance(problem, max_weight).unwrap();
    let checked = proof_checked_distance(problem, max_weight, tools).unwrap();
    assert_eq!(
        checked.certified.as_ref().map(|result| result.distance),
        expected.as_ref().map(|result| result.distance),
        "distance mismatch for {problem:?} at bound {max_weight}"
    );
    let expected_weights: Vec<_> = if let Some(result) = &checked.certified {
        assert!(result.sat_certified);
        assert_eq!(result.unsat_trusted_below, result.distance);
        assert_eq!(problem.verify_witness(&result.witness), Ok(result.distance));
        (1..result.distance).collect()
    } else {
        (1..=max_weight).collect()
    };
    assert_eq!(
        checked
            .checked_unsat
            .iter()
            .map(|record| record.weight)
            .collect::<Vec<_>>(),
        expected_weights
    );
}

#[test]
#[ignore = "needs cadical and cake_lpr; run by the proof-tools CI job"]
fn proof_checked_p1_matches_batsat() {
    let work = tempdir().unwrap();
    let tools = tools_from_env(work.path());
    for code in [
        StabilizerCode::steane(),
        StabilizerCode::five_qubit(),
        StabilizerCode::toric(3),
    ] {
        assert_matches_batsat(&stabilizer_problem(&code), 3, &tools);
    }
    assert_matches_batsat(&stabilizer_problem(&StabilizerCode::steane()), 2, &tools);

    let mut rng = SmallRng::seed_from_u64(0xC0DE_D157_A11C_E5E0);
    for width in 3..=8 {
        let mut matrix = |rows| {
            ParityCheckMatrix::from_dense(
                (0..rows)
                    .map(|_| (0..width).map(|_| u8::from(rng.random_bool(0.5))).collect())
                    .collect(),
            )
            .unwrap()
        };
        let problem = DistanceProblem::from_css_checks(&matrix(3), &matrix(2)).unwrap();
        assert_matches_batsat(&problem, width, &tools);
    }

    let group = ParityCheckMatrix::zeros(0, 3);
    for representative in [[0, 0, 0], [1, 1, 0]] {
        let problem = DistanceProblem::coset_weight_problem(&group, &representative).unwrap();
        assert_matches_batsat(&problem, 3, &tools);
    }

    let stabilized =
        StabilizerCodeSpec::from_stabilizers(3, (0..3).map(pecos_core::PauliString::z).collect())
            .unwrap();
    for problem in [
        DistanceProblem::from_css_checks(&group, &group).unwrap(),
        // An infeasible qubit-support fixture has no logical qubits.
        DistanceProblem::from_stabilizer_spec_without_logical_completeness(&stabilized).unwrap(),
    ] {
        let checked = proof_checked_distance(&problem, usize::MAX, &tools).unwrap();
        assert!(checked.certified.is_none());
        assert_eq!(
            checked
                .checked_unsat
                .iter()
                .map(|record| record.weight)
                .collect::<Vec<_>>(),
            [1, 2, 3]
        );
    }
}

fn pigeonhole_cnf() -> String {
    const PIGEONS: usize = 5;
    const HOLES: usize = 4;
    let variable = |pigeon: usize, hole: usize| pigeon * HOLES + hole + 1;
    let mut dimacs = format!(
        "p cnf {} {}\n",
        PIGEONS * HOLES,
        PIGEONS + HOLES * PIGEONS * (PIGEONS - 1) / 2
    );
    for pigeon in 0..PIGEONS {
        for hole in 0..HOLES {
            write!(dimacs, "{} ", variable(pigeon, hole)).unwrap();
        }
        dimacs.push_str("0\n");
    }
    for hole in 0..HOLES {
        for pigeon in 0..PIGEONS {
            for other in 0..pigeon {
                writeln!(
                    dimacs,
                    "-{} -{} 0",
                    variable(pigeon, hole),
                    variable(other, hole)
                )
                .unwrap();
            }
        }
    }
    dimacs
}

#[test]
#[ignore = "needs cadical and cake_lpr; run by the proof-tools CI job"]
fn proof_checked_p2_rejects_corrupt_lrat() {
    let work = tempdir().unwrap();
    let tools = tools_from_env(work.path());
    let cnf = work.path().join("pigeonhole.cnf");
    let proof = cnf.with_extension("lrat");
    fs::write(&cnf, pigeonhole_cnf()).unwrap();
    let output = run_tool(
        Command::new(&tools.cadical).args(["-q", "--lrat=true", "--binary=false"]),
        1,
        &cnf,
        &proof,
    )
    .unwrap();
    assert_eq!(
        output.status.code(),
        Some(20),
        "{}",
        first_output_lines(&output)
    );
    check_lrat(&tools.cake_lpr, 1, &cnf, &proof).unwrap();

    let lrat = fs::read_to_string(&proof).unwrap();
    let lines: Vec<_> = lrat.lines().collect();
    let additions: Vec<_> = lines
        .iter()
        .enumerate()
        .filter_map(|(index, line)| {
            let token = line.split_ascii_whitespace().nth(1)?;
            token.parse::<i32>().ok().map(|literal| (index, literal))
        })
        .collect();
    let &(last, last_literal) = additions.last().unwrap();
    assert_eq!(
        last_literal, 0,
        "the last addition must derive the empty clause"
    );
    let &(nonempty, literal) = additions
        .iter()
        .find(|&&(_, literal)| literal != 0)
        .unwrap_or_else(|| panic!("the LRAT fixture must derive a non-empty clause"));

    let mut truncated = lines.clone();
    truncated.remove(last);
    let mut flipped = lines;
    let mut tokens: Vec<_> = flipped[nonempty].split_ascii_whitespace().collect();
    let negated = (-literal).to_string();
    tokens[1] = &negated;
    let corrupted_line = tokens.join(" ");
    flipped[nonempty] = &corrupted_line;

    for (name, lines) in [("truncated", truncated), ("flipped", flipped)] {
        let proof = work.path().join(format!("{name}.lrat"));
        fs::write(&proof, format!("{}\n", lines.join("\n"))).unwrap();
        let error = check_lrat(&tools.cake_lpr, 1, &cnf, &proof).unwrap_err();
        assert!(
            matches!(&error, ProofCheckError::ProofRejected { status, output, .. } if status.success() && !output.ends_with("stderr (first lines):\n")),
            "{name} proof produced {error}"
        );
    }
}

#[test]
fn proof_checked_p3_validates_paths() {
    let work = tempdir().unwrap();
    let executable = std::env::current_exe().unwrap();
    let missing_tool = work.path().join("missing-cadical");
    let mut tools = ProofTools {
        cadical: missing_tool.clone(),
        cake_lpr: executable.clone(),
        work_dir: work.path().into(),
        keep_artifacts: false,
    };
    let problem = stabilizer_problem(&StabilizerCode::steane());
    assert!(matches!(
        proof_checked_distance(&problem, 1, &tools),
        Err(ProofCheckError::ToolUnavailable { tool: "CaDiCaL", path, source })
            if path == missing_tool && source.kind() == io::ErrorKind::NotFound
    ));

    tools.cadical = executable.clone();
    tools.cake_lpr = "relative-checker".into();
    assert!(matches!(
        proof_checked_distance(&problem, 1, &tools),
        Err(ProofCheckError::RelativeToolPath { tool: "cake_lpr", path })
            if path == tools.cake_lpr
    ));

    tools.cake_lpr = executable;
    tools.work_dir = work.path().join("missing-work-dir");
    assert!(matches!(
        proof_checked_distance(&problem, 1, &tools),
        Err(ProofCheckError::WorkDirUnavailable { path, source })
            if path == tools.work_dir && source.kind() == io::ErrorKind::NotFound
    ));
}

#[test]
#[ignore = "needs cadical and cake_lpr; run by the proof-tools CI job"]
fn proof_checked_p4_artifacts_are_isolated_and_hashes_match() {
    let work = tempdir().unwrap();
    let mut tools = tools_from_env(work.path());
    let problem = stabilizer_problem(&StabilizerCode::five_qubit());
    let clean = proof_checked_distance(&problem, 3, &tools).unwrap();
    assert_eq!(work.path().read_dir().unwrap().count(), 0);

    tools.keep_artifacts = true;
    std::thread::scope(|scope| {
        let first = scope.spawn(|| proof_checked_distance(&problem, 3, &tools));
        let second = proof_checked_distance(&problem, 3, &tools).unwrap();
        assert_eq!(clean.checked_unsat, second.checked_unsat);
        assert_eq!(
            clean.checked_unsat,
            first.join().unwrap().unwrap().checked_unsat
        );
    });

    let directories: Vec<_> = work
        .path()
        .read_dir()
        .unwrap()
        .map(Result::unwrap)
        .collect();
    assert_eq!(directories.len(), 2);
    let distance = clean.certified.unwrap().distance;
    assert_eq!(distance, 3);
    for directory in directories {
        let directory = directory.path();
        #[cfg(unix)]
        assert_eq!(
            directory.metadata().unwrap().permissions().mode() & 0o777,
            0o700
        );
        assert_eq!(
            directory.read_dir().unwrap().count(),
            2 * distance + clean.checked_unsat.len()
        );
        for record in &clean.checked_unsat {
            let cnf_name = format!("w{}.cnf", record.weight);
            let check_dir = directory.join(format!("check-w{}", record.weight));
            #[cfg(unix)]
            assert_eq!(
                check_dir.metadata().unwrap().permissions().mode() & 0o777,
                0o700
            );
            let cnf = fs::read(check_dir.join(&cnf_name)).unwrap();
            assert_eq!(cnf, fs::read(directory.join(cnf_name)).unwrap());
            let proof = fs::read(directory.join(format!("w{}.lrat", record.weight))).unwrap();
            assert_eq!(cnf, problem.to_dimacs(record.weight).as_bytes());
            for (actual, bytes) in [(&record.cnf_sha256, cnf), (&record.proof_sha256, proof)] {
                let expected = Sha256::digest(bytes);
                assert_eq!(actual.len(), 2 * expected.len());
                assert!(
                    actual
                        .bytes()
                        .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
                );
                for (index, &byte) in expected.iter().enumerate() {
                    assert_eq!(u8::from_str_radix(&actual[index * 2..][..2], 16), Ok(byte));
                }
            }
        }
        assert!(directory.join(format!("w{distance}.cnf")).is_file());
        assert!(directory.join(format!("w{distance}.lrat")).is_file());
    }
}

#[cfg(unix)]
fn script(work_dir: &Path, content: &str) -> PathBuf {
    let path = work_dir.join("fake-tool");
    fs::write(&path, format!("#!/bin/sh\n{content}\n")).unwrap();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).unwrap();
    path
}

#[cfg(unix)]
#[test]
fn proof_checked_refuses_fifo_before_starting_checker() {
    let work = tempdir().unwrap();
    let checker = script(work.path(), "exit 1");
    let regular = work.path().join("regular");
    fs::write(&regular, "").unwrap();
    let fifo = work.path().join("fifo");
    assert!(
        Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .unwrap()
            .success()
    );

    for (cnf, proof) in [(&fifo, &regular), (&regular, &fifo)] {
        let result = check_lrat(&checker, 1, cnf, proof);
        assert!(
            matches!(&result, Err(ProofCheckError::ArtifactIo { path, source, .. })
                if path == &fifo && source.kind() == io::ErrorKind::InvalidData),
            "{result:?}"
        );
    }
}

#[cfg(unix)]
#[test]
fn proof_checked_rejects_witness_below_sat_bound() {
    let work = tempdir().unwrap();
    let tool = script(
        work.path(),
        r#"if [ "$#" -eq 5 ]; then
    printf 'proof fixture\n' > "$5"
    if [ "${4##*/}" = w1.cnf ]; then exit 20; fi
    printf 's SATISFIABLE\nv 1 -2 0\n'
    exit 10
fi
test "${1%/*}" != "${2%/*}" || exit 1
printf 's VERIFIED UNSAT\n'"#,
    );
    let tools = ProofTools {
        cadical: tool.clone(),
        cake_lpr: tool,
        work_dir: work.path().into(),
        keep_artifacts: false,
    };
    let h = ParityCheckMatrix::zeros(0, 2);
    let l = ParityCheckMatrix::from_dense(vec![vec![1, 0]]).unwrap();
    let problem = DistanceProblem::from_css_checks(&h, &l).unwrap();
    let error = proof_checked_distance(&problem, 2, &tools).unwrap_err();
    assert!(
        matches!(&error, ProofCheckError::EncodingInconsistent { weight: 2, actual: 1, directory }
            if directory.join("check-w1/w1.cnf").is_file() && directory.join("w2.cnf").is_file()),
        "{error}"
    );
}

#[cfg(unix)]
#[test]
fn proof_checked_rejects_proof_changed_by_checker() {
    let work = tempdir().unwrap();
    let tool = script(
        work.path(),
        r#"if [ "$#" -eq 5 ]; then
    printf 'original proof\n' > "$5"
    exit 20
fi
printf 'changed proof\n' > "$2"
printf 's VERIFIED UNSAT\n'"#,
    );
    let tools = ProofTools {
        cadical: tool.clone(),
        cake_lpr: tool,
        work_dir: work.path().into(),
        keep_artifacts: false,
    };
    let problem = stabilizer_problem(&StabilizerCode::steane());
    let result = proof_checked_distance(&problem, 1, &tools);
    assert!(
        matches!(
            &result,
            Err(ProofCheckError::ProofChanged { weight: 1, proof, .. })
                if fs::read(proof).unwrap() == b"changed proof\n"
        ),
        "{result:?}"
    );
}

#[cfg(unix)]
fn assert_fake_checker_rejected(script_body: &str) {
    let work = tempdir().unwrap();
    let mut tools = tools_from_env(work.path());
    tools.cake_lpr = script(work.path(), script_body);
    let problem = stabilizer_problem(&StabilizerCode::steane());
    let error = proof_checked_distance(&problem, 3, &tools).unwrap_err();
    assert!(
        matches!(&error, ProofCheckError::ProofRejected { weight: 1, cnf, proof, status, .. }
            if status.success() && cnf.is_file() && proof.is_file()
                && cnf != &proof.with_extension("cnf")
                && proof.parent().unwrap().read_dir().unwrap().count() == 3),
        "{error}"
    );
}

#[cfg(unix)]
#[test]
#[ignore = "needs cadical and cake_lpr; run by the proof-tools CI job"]
fn proof_checked_a6_rejects_silent_checker_exit_zero() {
    assert_fake_checker_rejected("exit 0");
}

#[cfg(unix)]
#[test]
#[ignore = "needs cadical and cake_lpr; run by the proof-tools CI job"]
fn proof_checked_a6_rejects_checker_success_line_with_suffix() {
    assert_fake_checker_rejected("printf '%s\\n' 's VERIFIED UNSAT extra'");
}

#[cfg(unix)]
#[test]
#[ignore = "needs cadical and cake_lpr; run by the proof-tools CI job"]
fn proof_checked_a6_preserves_cadical_exit_one_error() {
    let work = tempdir().unwrap();
    let mut tools = tools_from_env(work.path());
    tools.cadical = script(
        work.path(),
        "printf '%s\\n' 'fake CaDiCaL error' >&2\nexit 1",
    );
    let problem = stabilizer_problem(&StabilizerCode::steane());
    let error = proof_checked_distance(&problem, 3, &tools).unwrap_err();
    assert!(
        matches!(&error, ProofCheckError::NoAnswer { tool, weight: 1, cnf, status, output, .. }
            if tool == &tools.cadical && status.code() == Some(1) && cnf.is_file() && output.contains("fake CaDiCaL error")),
        "{error}"
    );
}

#[test]
fn proof_checked_parses_wrapped_model_and_defaults_omitted_variables() {
    let model = b"s SATISFIABLE\nv 4 -5\nv -1 9 0\n";
    assert_eq!(
        parse_sat_model(model, 4),
        Ok(vec![false, false, false, true])
    );
    assert!(parse_sat_model(b"s SATISFIABLE\nv 1\n", 4).is_err());
    assert!(parse_sat_model(b"s SATISFIABLE\nv 1 x 0\n", 4).is_err());
}
