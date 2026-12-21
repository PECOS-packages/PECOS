//! End-to-end span checks with models derived independently of decoder builders.
#![cfg(all(
    feature = "uf",
    feature = "ldpc",
    feature = "tesseract",
    feature = "pymatching",
    feature = "fusion-blossom",
    feature = "relay-bp",
    feature = "mwpf"
))]
use pecos_decoders::{DecodeModel, DecoderError, DecoderSpec};
use std::collections::BTreeMap;
use std::fmt::Write;
fn with_timeout(test: impl FnOnce() + Send + 'static) {
    let (send, receive) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        test();
        let _ = send.send(());
    });
    receive
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("decoder failed or timed out");
}
#[test]
fn beam_phase_two_span_and_nonbinary_bytes() {
    with_timeout(|| {
        let dem = "error(0.1) D0\nerror(0.1) D1\nerror(0.1) D2\nerror(0.1) D3 D4 L0\ndetector(0,0,0) D0\ndetector(1,0,0) D1\ndetector(2,0,0) D2\ndetector(0,0,4) D3\ndetector(1,0,4) D4";
        let mut decoder = DecoderSpec::parse("beamsearch:step=1,buffer=1")
            .unwrap()
            .build(&DecodeModel::SingleDem(dem.into()))
            .unwrap();
        for mask in 0..32 {
            let syndrome: Vec<_> = (0..5).map(|d| u8::from(mask & (1 << d) != 0)).collect();
            let result = decoder.decode_obs(&syndrome);
            assert_eq!(
                result.is_ok(),
                syndrome[3] == syndrome[4],
                "{mask}: {result:?}"
            );
        }
        let error = decoder
            .decode_obs(&[0, 0, 0, 1, 0])
            .unwrap_err()
            .to_string();
        assert!(error.contains("detector 3 is set"), "{error}");
        decoder.decode_obs(&[0, 0, 0, 2, 1]).unwrap();
    });
}
#[test]
fn ensembles_and_perturbed_reject_issue() {
    for spec in ["ensemble:pecos_uf,astar", "perturbed", "perturbed_fb_corr"] {
        with_timeout(move || {
            let mut decoder = DecoderSpec::parse(spec)
                .unwrap()
                .build(&DecodeModel::SingleDem(
                    "error(0.1) D0 D1 L0\nerror(0.1) D2".into(),
                ))
                .unwrap();
            assert!(matches!(
                decoder.decode_obs(&[1, 0, 0]),
                Err(DecoderError::InvalidSyndrome(_))
            ));
        });
    }
}
#[derive(Clone)]
struct Line {
    probability: f64,
    parts: Vec<u8>,
    obs: u8,
}
fn full(line: &Line) -> u8 {
    line.parts.iter().fold(0, |a, c| a ^ c)
}
fn model(lines: &[Line], family: &str) -> (Vec<(u8, u8)>, u8, u8) {
    if matches!(family, "graph" | "pymatching_graph") {
        return (
            lines
                .iter()
                .filter(|l| l.probability > 0.0 && (family == "pymatching_graph" || full(l) != 0))
                .flat_map(|l| {
                    l.parts
                        .iter()
                        .enumerate()
                        .map(|(i, &d)| (d, if i + 1 == l.parts.len() { l.obs } else { 0 }))
                })
                .collect(),
            0,
            0,
        );
    }
    let merge = matches!(family, "merged_reduce" | "mwpf" | "tesseract");
    let reduced = matches!(family, "reduce" | "merged_reduce");
    let mut mechanisms: Vec<_> = lines
        .iter()
        .map(|l| (full(l), l.obs, l.probability))
        .collect();
    if family == "tesseract" {
        // Pinned common.cc:154-160 merges likelihood costs; infinite endpoint
        // pairs can yield NaN, removed by its probability > 0 filter (:242).
        let mut costs = BTreeMap::<(u8, u8), f64>::new();
        for (det, obs, p) in mechanisms {
            let weight = -(p / (1.0 - p)).ln();
            costs
                .entry((det, obs))
                .and_modify(|old| {
                    let sign = weight.signum() * old.signum();
                    *old = sign * weight.abs().min(old.abs())
                        + (-((weight + *old).abs())).exp().ln_1p()
                        - (-((weight - *old).abs())).exp().ln_1p();
                })
                .or_insert(weight);
        }
        mechanisms = costs
            .into_iter()
            .map(|((d, o), w)| (d, o, 1.0 / (1.0 + w.exp())))
            .collect();
    } else if family == "mwpf" {
        // pecos-mwpf/src/decoder.rs:136-170 keeps the highest-prior observable
        // (first on ties) while XOR-merging probabilities by detector set.
        let mut merged = BTreeMap::<u8, (f64, f64, u8)>::new();
        for (d, o, p) in mechanisms {
            if p <= 0.0 || d == 0 {
                continue;
            }
            let entry = merged.entry(d).or_insert((0.0, p, o));
            entry.0 = p * (1.0 - entry.0) + entry.0 * (1.0 - p);
            if p > entry.1 {
                entry.1 = p;
                entry.2 = o;
            }
        }
        mechanisms = merged.into_iter().map(|(d, (p, _, o))| (d, o, p)).collect();
    } else if merge {
        // Reduced BP engines merge by detector and observable support.
        let mut merged = BTreeMap::<(u8, u8), f64>::new();
        for (det, obs, p) in mechanisms {
            let q = merged.entry((det, obs)).or_default();
            *q = p * (1.0 - *q) + *q * (1.0 - p);
        }
        mechanisms = merged.into_iter().map(|((d, o), p)| (d, o, p)).collect();
    }
    let mut bias = 0;
    let mut obs_bias = 0;
    let columns = mechanisms
        .into_iter()
        .filter_map(|(d, o, p)| {
            if reduced && p >= 1.0 {
                bias ^= d;
                obs_bias ^= o;
                None
            } else {
                (p > 0.0).then_some((d, o))
            }
        })
        .collect();
    (columns, bias, obs_bias)
}
fn render(n: usize, lines: &[Line]) -> String {
    let mut dem = String::new();
    for l in lines {
        write!(dem, "error({})", l.probability).unwrap();
        for (i, c) in l.parts.iter().enumerate() {
            if i > 0 {
                dem.push_str(" ^");
            }
            for d in 0..n {
                if c & (1 << d) != 0 {
                    write!(dem, " D{d}").unwrap();
                }
            }
        }
        for o in 0..2 {
            if l.obs & (1 << o) != 0 {
                write!(dem, " L{o}").unwrap();
            }
        }
        dem.push('\n');
    }
    for d in 0..n {
        writeln!(dem, "detector({d},0,0) D{d}").unwrap();
    }
    dem
}
#[test]
fn randomized_decoder_span_differential() {
    let start = std::time::Instant::now();
    let graph_specs = [
        "astar",
        "pecos_uf",
        "pecos_uf:balanced",
        "pecos_uf:accurate",
        "pecos_uf:bp",
        "pecos_uf:bp_serial",
        "pecos_uf_correlated",
        "pymatching",
        "pymatching_uncorrelated",
        "perturbed",
        "beamsearch",
        "belief_matching",
        "belief_matching_correlated",
        "belief_matching_mgbp",
        "k_mwpm",
        "fusion_blossom",
        "fusion_blossom_serial",
        "fusion_blossom_parallel",
        "fusion_blossom_correlated",
        // perturbed_fb_corr is excluded here: pre-existing engine issues #1888.
    ];
    let matrix_specs = [
        ("astar_full", "pcm"),
        ("tesseract", "tesseract"),
        ("tesseract_trellis", "tesseract"),
        ("union_find", "reduce"),
        ("bp_lsd", "merged_reduce"),
        ("bp_osd", "merged_reduce"),
        ("belief_find", "reduce"),
        ("relay_bp", "merged_reduce"),
        ("min_sum_bp", "merged_reduce"),
        ("mwpf", "mwpf"),
    ];
    // ensemble requires an explicit member list rather than a default SingleDem spec.
    // belief_matching_hybrid requires HybridDem; windowed requires explicit window/inner configuration.
    let mut findings = Vec::new();
    let mut prediction_failures = BTreeMap::<String, usize>::new();
    let mut coverage = BTreeMap::<String, (usize, usize)>::new();
    let mut dem_count = 0;
    let mut case_count = 0;
    let mut rng = pecos_random::PecosRng::seed_from_u64(1868);
    let mut next =
        |limit: usize| usize::try_from(rng.next_u64() % u64::try_from(limit).unwrap()).unwrap();
    for n in 6..=8 {
        for trial in 0..20 {
            for matrix in [false, true] {
                let mut lines = vec![Line {
                    probability: 0.1,
                    parts: vec![3],
                    obs: 1,
                }];
                for index in 0..5 {
                    let mut column = 0u8;
                    for _ in 0..=next(if matrix { 4 } else { 2 }) {
                        column |= 1 << (2 + next(n - 3));
                    }
                    let mut parts = vec![column];
                    if index == 2 {
                        let other = 1 << (2 + next(n - 3));
                        if other != column {
                            parts.push(other);
                        }
                    }
                    // In half the population, generate random pair columns without
                    // singleton components. Random-sector parity must then carry
                    // coverage; replacing these columns by boundaries destroys it.
                    if trial % 2 == 0 {
                        let a = 2 + next(n - 3);
                        let mut b = 2 + next(n - 4);
                        if b >= a {
                            b += 1;
                        }
                        parts = vec![(1 << a) | (1 << b)];
                    }
                    lines.push(Line {
                        probability: if index == 0 {
                            0.0
                        } else if matrix && index == 1 {
                            1.0
                        } else {
                            0.1
                        },
                        parts,
                        obs: if trial == 0 {
                            if index == 1 { 2 } else { 0 }
                        } else {
                            u8::try_from(next(4)).unwrap()
                        },
                    });
                }
                lines.push(lines[3].clone());
                if matrix && trial == 2 {
                    // Two certain copies cancel in merging engines, and cancel
                    // their biases in reduced-support engines without merging.
                    lines.push(lines[2].clone());
                }
                if !matrix {
                    // Distinct graphlike components whose full XOR is empty.
                    lines.push(Line {
                        probability: 0.1,
                        parts: vec![12, 24, 20],
                        obs: 2,
                    });
                }
                dem_count += 1;
                let specs: Vec<_> = if matrix {
                    matrix_specs.to_vec()
                } else {
                    graph_specs
                        .iter()
                        .map(|&s| {
                            // Default perturbed members and beam phase 2 are correlated PyMatching
                            // (spec/config.rs:390,447). Use the same model for span and predictions.
                            let family = if matches!(
                                s,
                                "pymatching"
                                    | "pymatching_uncorrelated"
                                    | "perturbed"
                                    | "beamsearch"
                            ) {
                                "pymatching_graph"
                            } else {
                                "graph"
                            };
                            (s, family)
                        })
                        .collect()
                };
                for (name, family) in specs {
                    // Trellis documents a one-observable limit; keep the same
                    // detector model but restrict its observable population.
                    let mut family_lines = lines.clone();
                    if name == "tesseract_trellis" {
                        for line in &mut family_lines {
                            line.obs &= 1;
                        }
                    }
                    let dem = render(n, &family_lines);
                    case_count += 1;
                    let (columns, bias, obs_bias) = model(&family_lines, family);
                    let touched = columns.iter().fold(0u8, |mask, (d, _)| mask | d);
                    let mut joint = vec![false; 1 << (n + 2)];
                    joint[0] = true;
                    for &(d, o) in &columns {
                        let col = usize::from(d) | (usize::from(o) << n);
                        for mask in 0..joint.len() {
                            if joint[mask] {
                                joint[mask ^ col] = true;
                            }
                        }
                    }
                    let mut span = vec![false; 1 << n];
                    span[0] = true;
                    for (col, _) in columns {
                        for s in 0..1 << n {
                            if span[s] {
                                span[s ^ usize::from(col)] = true;
                            }
                        }
                    }
                    let parity_only = (0..1 << n)
                        .filter(|&mask| {
                            let shifted = mask ^ usize::from(bias);
                            mask.trailing_zeros() >= 2
                                && !span[shifted]
                                && shifted & !usize::from(touched) == 0
                        })
                        .count();
                    let category = if family == "graph" || family == "pymatching_graph" {
                        family
                    } else {
                        "matrix"
                    };
                    // Count DEMs once per family, not once per spec.
                    if matches!(name, "astar" | "pymatching" | "astar_full") {
                        let count = coverage.entry(category.into()).or_default();
                        count.0 += usize::from(parity_only > 0);
                        count.1 += parity_only;
                    }
                    let (send_prediction, receive_prediction) = std::sync::mpsc::channel();
                    let dem = dem.clone();
                    let case = format!("{name} n={n} trial={trial}: {dem}");
                    let outcome = std::panic::catch_unwind(|| {
                        with_timeout(move || {
                            eprintln!("case {name} n={n} trial={trial}");
                            let built = DecoderSpec::parse(name)
                                .unwrap()
                                .build(&DecodeModel::SingleDem(dem.clone()));
                            let mut decoder = match built {
                                Ok(decoder) => decoder,
                                Err(error) => {
                                    panic!("build {name} n={n} trial={trial}: {error}; {dem}")
                                }
                            };
                            let mut bad_predictions = 0;
                            let mut span_errors = 0;
                            for mask in 0..1 << n {
                                let syndrome: Vec<_> =
                                    (0..n).map(|d| u8::from(mask & (1 << d) != 0)).collect();
                                let result = decoder.decode_obs(&syndrome);
                                if span[mask ^ usize::from(bias)] {
                                    if let Err(error) = &result {
                                        eprintln!(
                                            "in-span finding {name} n={n} trial={trial} mask={mask}: {error}; {dem}"
                                        );
                                        span_errors += 1;
                                        continue;
                                    }
                                    let predicted = result.unwrap().to_u64().unwrap();
                                    let index = (mask ^ usize::from(bias))
                                        | ((usize::try_from(predicted).unwrap()
                                            ^ usize::from(obs_bias))
                                            << n);
                                    if !joint[index] {
                                        bad_predictions += 1;
                                        // union_find guarantee: spec/build.rs selects
                                        // Inversion; bridge.cpp:809 calls matrix_decode. Pinned LDPC
                                        // d3429964cd4f/src_cpp/union_find.hpp:365-385 solves and checks
                                        // H*c=s; :503-528 grows until every active cluster is valid.
                                        // bp_osd: bridge.cpp:178-198 uses converged BP or OSD;
                                        // pinned bp.hpp:305 checks H*c=s, osd.hpp:116-125 solves it.
                                        // bp_lsd: bridge.cpp:329-350 uses converged BP or LSD;
                                        // pinned lsd.hpp:717-762 grows valid clusters then solves.
                                        // Syndrome input: spec/build.rs:793-809,843-855; order-zero defaults: spec/config.rs:170,205.
                                        // Other predictions are observations, not guarantees. Known
                                        // counterexamples include MWPF negative weights above p=.5,
                                        // A* pruning, and PECOS UF parallel boundary edges carrying
                                        // different observables (round-4 packet). Trellis may guess
                                        // at low_confidence; min-sum BP may not converge. No further
                                        // root cause is inferred from these tallies.
                                        assert!(
                                            !matches!(name, "union_find" | "bp_osd" | "bp_lsd"),
                                            "infeasible prediction {name} mask={mask} prediction={predicted}; {dem}"
                                        );
                                    }
                                } else {
                                    assert!(
                                        matches!(result, Err(DecoderError::InvalidSyndrome(_))),
                                        "out-of-span {name} n={n} trial={trial} mask={mask}: {result:?}; {dem}"
                                    );
                                }
                            }
                            send_prediction
                                .send((bad_predictions, span_errors))
                                .unwrap();
                        });
                    });
                    if let Ok((count, errors)) = receive_prediction.try_recv() {
                        if errors > 0 {
                            findings.push(format!("{case}: {errors} in-span errors"));
                        }
                        *prediction_failures.entry(name.into()).or_default() += count;
                    }
                    if outcome.is_err() {
                        findings.push(case);
                    }
                }
            }
        }
    }
    eprintln!(
        "{dem_count} DEMs, {} specs, {case_count} cases; elapsed={:?}; coverage={coverage:?}; prediction failures={prediction_failures:?}",
        graph_specs.len() + matrix_specs.len(),
        start.elapsed()
    );
    for family in ["graph", "pymatching_graph", "matrix"] {
        let (dems, shots) = coverage
            .get(family)
            .expect("every oracle family is covered");
        assert!(*dems >= 10);
        assert!(*shots >= 100);
    }
    assert!(start.elapsed().as_secs() < 60);
    assert!(findings.is_empty(), "differential findings: {findings:#?}");
}

#[test]
fn composite_nonbinary_global_parity() {
    use pecos_decoder_core::{ObservableDecoder, obs_mask::ObsMask};
    struct One;
    impl ObservableDecoder for One {
        fn decode_obs(&mut self, _: &[u8]) -> Result<ObsMask, DecoderError> {
            Ok(ObsMask::from_u64(1))
        }
    }
    let mut decoder = pecos_decoders::LogicalSubgraphDecoder::from_membership(
        "error(0.1) D3 D4 L1\nerror(0) D0 L0",
        &[vec![0], vec![3, 4]],
        |_| Ok(Box::new(One)),
    )
    .unwrap();
    assert!(
        decoder
            .decode_obs(&[0, 0, 0, 2, 0])
            .unwrap_err()
            .to_string()
            .contains("detector 3 is set")
    );
    let error = decoder
        .decode_count_batched_with_offset(&[vec![0, 0, 0, 2, 0]], &[ObsMask::new()], 19)
        .unwrap_err()
        .to_string();
    assert!(error.contains("shot 19:"));
    assert!(error.contains("detector 3 is set"));
}

#[test]
fn randomized_multiwindow_beam_span() {
    let start = std::time::Instant::now();
    let mut rng = pecos_random::PecosRng::seed_from_u64(1868);
    let mut cases = 0;
    let mut shots = 0;
    for rounds in 2..=5 {
        for step in [1, 2] {
            for buffer in [1, 2] {
                // The final short core is merged into the preceding window.
                if rounds < 2 * step {
                    continue;
                }
                for trial in 0..3 {
                    let n = rounds * 2;
                    let mut columns = Vec::new();
                    let mut times = Vec::new();
                    for round in 0..rounds {
                        columns.push(((1usize << (2 * round)) | (1 << (2 * round + 1)), 0.1_f64));
                        if trial == 1 {
                            columns.push((1usize << (2 * round), 0.2));
                        }
                        times.extend([round, round]);
                        if round > 0 && rng.next_u64().is_multiple_of(2) {
                            columns.push(((1 << (2 * round)) | (1 << (2 * (round - 1))), 0.15));
                        }
                    }
                    let mut dem = String::new();
                    for &(column, prior) in &columns {
                        write!(dem, "error({prior})").unwrap();
                        for d in 0..n {
                            if column & (1 << d) != 0 {
                                write!(dem, " D{d}").unwrap();
                            }
                        }
                        dem.push_str(" L0\n");
                    }
                    for (d, t) in times.iter().enumerate() {
                        writeln!(dem, "detector({d},0,{t}) D{d}").unwrap();
                    }
                    assert!(columns.iter().any(|&(c, prior)| {
                        let ts: Vec<_> = (0..n)
                            .filter(|&d| c & (1 << d) != 0)
                            .map(|d| times[d])
                            .collect();
                        ts.iter().all(|t| t / step == ts[0] / step)
                            && ((1.0 - prior) / prior).ln() <= 2.5
                    }));
                    let mut span = vec![false; 1 << n];
                    span[0] = true;
                    for (c, _) in columns {
                        for m in 0..1 << n {
                            if span[m] {
                                span[m ^ c] = true;
                            }
                        }
                    }
                    cases += 1;
                    shots += 1 << n;
                    with_timeout(move || {
                        let mut decoder =
                            DecoderSpec::parse(&format!("beamsearch:step={step},buffer={buffer}"))
                                .unwrap()
                                .build(&DecodeModel::SingleDem(dem))
                                .unwrap();
                        for (m, valid) in span.into_iter().enumerate() {
                            let shot: Vec<_> =
                                (0..n).map(|d| u8::from(m & (1 << d) != 0)).collect();
                            let result = decoder.decode_obs(&shot);
                            if valid {
                                assert!(
                                    result.is_ok(),
                                    "rounds={rounds} step={step} buffer={buffer} mask={m}: {result:?}"
                                );
                            } else {
                                // Phase 2 also names global detectors. This population checks
                                // feasibility end to end; the handcrafted five-detector test
                                // separately pins the per-window precheck.
                                match result {
                                    Err(DecoderError::InvalidSyndrome(message)) => assert!(
                                        message.contains("must have even parity")
                                            || message.contains("unflippable"),
                                        "{message}"
                                    ),
                                    other => panic!("expected feasibility rejection: {other:?}"),
                                }
                            }
                        }
                    });
                }
            }
        }
    }
    eprintln!(
        "beam cases={cases} shots={shots} elapsed={:?}",
        start.elapsed()
    );
    assert!(start.elapsed().as_secs() < 60);
}
