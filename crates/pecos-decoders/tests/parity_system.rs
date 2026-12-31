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
use std::collections::{BTreeMap, BTreeSet};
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
        // Tesseract common.cc merge_weights can yield NaN for infinite
        // endpoint pairs. remove_zero_probability_errors keeps only p > 0.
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
        // pecos-mwpf/src/decoder.rs merged_edges keeps the highest-prior observable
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

fn assert_prediction_counts(mut counts: BTreeMap<&str, usize>) {
    // These specs return the observable XOR of a correction in model().
    // LDPC projects the correction and restores the observable bias in
    // pecos-decoder-core/src/dem.rs (CheckMatrixObservableDecoder::decode_obs)
    // or pecos-ldpc-decoders/src/decoders.rs (WeightedUnionFindDecoder::decode_obs).
    // See spec/build.rs, pecos-ldpc-decoders/src/bridge.cpp and pinned LDPC
    // d3429964cd4f/src_cpp for how each decoder solves the syndrome equations.
    // - build_union_find and build_belief_find select inversion. decode_union_find
    //   calls union_find.hpp UfDecoder::matrix_decode, which grows clusters until
    //   Cluster::invert_decode verifies H*c=s. In decoders.rs, BeliefFindDecoder::decode
    //   returns converged BP or uses that same inversion.
    // - build_bp_osd and build_bp_lsd select syndrome input. BpOsdConfig::default
    //   and BpLsdConfig::default in spec/config.rs select order zero. decode_bp_osd
    //   and decode_bp_lsd use converged BP (bp.hpp BpDecoder::bp_decode_parallel
    //   checks H*c=s) or solve via osd.hpp OsdDecoder::decode (fast_solve)
    //   or lsd.hpp LsdDecoder::lsd_decode (lu_solve on valid clusters).
    //
    // PyMatching uses positive-prior components even when their full XOR cancels
    // (user_graph.cc detector_error_model_to_user_graph). In pecos-pymatching/src,
    // bridge.cpp PyMatchingGraph::decode_detection_events_64 passes through the
    // matched-path XOR (mwpm_decoding.cc decode_detection_events_for_up_to_64_observables,
    // mwpm.cc MatchingResult::operator+=), unpacked by decoder.rs decode_validated.
    //
    // FusionBlossomDecoder::from_dem_with_solver_type, build_fusion_correlated
    // and build_belief_matching_with_dems use DemMatchingGraph::from_dem_str.
    // Parallel edges retain one component's observables (dem.rs merge_independent_edges).
    // In spec/build.rs, build_fusion_parallel_from_graph uses serial matching
    // for these one-round DEMs.
    // pecos-fusion-blossom/src/decoder.rs decode_to_obs_mask and core_traits.rs
    // decode_with_matching/decode_with_weights XOR the solved subgraph via
    // obs_mask_from_edges. Correlations and BP change weights only, and the
    // final match supplies the mask (pecos-decoder-core/src/two_pass_decoder.rs
    // TwoPassDecoder::decode_obs and bp_matching.rs BpMatchingDecoder::decode_obs).
    for name in [
        "union_find",
        "bp_osd",
        "bp_lsd",
        "belief_find",
        "pymatching",
        "pymatching_uncorrelated",
        "fusion_blossom",
        "fusion_blossom_serial",
        "fusion_blossom_parallel",
        "fusion_blossom_correlated",
        "belief_matching",
        "belief_matching_correlated",
        "belief_matching_mgbp",
    ] {
        assert_eq!(
            counts.remove(name),
            Some(0),
            "{name} infeasible predictions"
        );
    }

    // Per-observable majority votes need not describe a single correction.
    for name in ["perturbed", "k_mwpm", "beamsearch"] {
        counts.remove(name);
    }
    // Above p=0.5 (#1905), mwpf's primal_module.rs weight_preprocessing
    // collects flipped defects in a randomly seeded hashbrown::HashSet.
    // Iteration order can affect ties. The count was stable locally (131),
    // but is not guaranteed across platforms or mwpf versions.
    counts.remove("mwpf");

    // Pin every remaining spec on this population, including zero counts.
    // Update the affected count when a bug is fixed.
    let expected = BTreeMap::from([
        ("astar", 9),       // Search ends without a correction and returns zero (#1904).
        ("astar_full", 48), // Search ends without a correction and returns zero (#1904).
        ("min_sum_bp", 6),  // BP can return a non-converged result.
        // #1906 (parallel boundary edges carrying different observables) is still
        // open; this population does not trigger it.
        ("pecos_uf", 0),
        ("pecos_uf:balanced", 0),
        ("pecos_uf:accurate", 0),
        ("pecos_uf:bp", 0),
        ("pecos_uf:bp_serial", 0),
        ("pecos_uf_correlated", 0),
        ("relay_bp", 0),  // BP can return a non-converged result.
        ("tesseract", 0), // May guess at low confidence.
        // Observed with p = 1 mechanisms: a reproducer decodes correctly at p = 0.999
        // and wrongly at p = 1 (#1917).
        ("tesseract_trellis", 120),
    ]);
    assert_eq!(counts, expected, "infeasible predictions by spec");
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
        // perturbed_fb_corr is excluded here: it builds one edge per full DEM column
        // (XORing `^` components) and skips columns with more than two detectors, so
        // it decodes a different model than the derived graph (#1888).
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
    let mut prediction_failures = BTreeMap::new();
    let mut coverage = BTreeMap::<&str, (usize, usize)>::new();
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
                            // In spec/config.rs, PerturbedConfig::default and BeamSearchConfig::default
                            // select correlated PyMatching for members and phase 2, respectively.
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
                let mut counted = BTreeSet::new();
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
                    // Count this DEM once for each independently derived model.
                    // Trellis masks observables before merging, which can change
                    // the detector span even though it uses the Tesseract model.
                    let key = if name == "tesseract_trellis" {
                        name
                    } else {
                        family
                    };
                    if counted.insert(key) {
                        let count = coverage.entry(key).or_default();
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
                                        eprintln!(
                                            "infeasible prediction {name} n={n} trial={trial} mask={mask} predicted={predicted}; {dem}"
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
                        *prediction_failures.entry(name).or_default() += count;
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
    for family in [
        "graph",
        "pymatching_graph",
        "pcm",
        "reduce",
        "merged_reduce",
        "tesseract",
        "tesseract_trellis",
        "mwpf",
    ] {
        assert!(
            coverage.contains_key(family),
            "missing coverage for {family}"
        );
    }
    for (family, (dems, shots)) in coverage {
        assert!(
            dems >= 10,
            "{family}: {dems} DEMs with parity-only rejections"
        );
        assert!(shots >= 100, "{family}: {shots} parity-only rejections");
    }
    assert!(start.elapsed().as_secs() < 60);
    assert!(findings.is_empty(), "differential findings: {findings:#?}");
    assert_prediction_counts(prediction_failures);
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

// Check end-to-end span acceptance across multiple windows. These windows
// cannot distinguish an early parity rejection from deferral to phase 2.
// See beam_phase_two_span_and_nonbinary_bytes for the residual diagnostic,
// randomized_decoder_span_differential for differing models, and the
// beam_windowed.rs unit tests for window skips and committed corrections.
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
                                // Each round pairs both detectors, so only parity can fail.
                                // `beam_phase_two_span_and_nonbinary_bytes` separately
                                // checks the global detector index.
                                match result {
                                    Err(DecoderError::InvalidSyndrome(message)) => assert!(
                                        message.contains("must have even parity"),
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
