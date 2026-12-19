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
#[allow(clippy::float_cmp)] // Exact endpoint probabilities define deterministic columns.
fn model(lines: &[Line], family: &str) -> (Vec<u8>, u8) {
    if matches!(family, "graph" | "pymatching_graph") {
        return (
            lines
                .iter()
                .filter(|l| l.probability > 0.0 && (family == "pymatching_graph" || full(l) != 0))
                .flat_map(|l| l.parts.clone())
                .collect(),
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
    } else if merge {
        let mut merged = BTreeMap::<(u8, u8), f64>::new();
        for (det, obs, p) in mechanisms {
            let q = merged
                .entry((det, if family == "mwpf" { 0 } else { obs }))
                .or_default();
            *q = p * (1.0 - *q) + *q * (1.0 - p);
        }
        mechanisms = merged.into_iter().map(|((d, o), p)| (d, o, p)).collect();
    }
    let mut bias = 0;
    let columns = mechanisms
        .into_iter()
        .filter_map(|(d, _, p)| {
            if reduced && p == 1.0 {
                bias ^= d;
                None
            } else {
                (p > 0.0).then_some(d)
            }
        })
        .collect();
    (columns, bias)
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
    let mut findings = Vec::new();
    let mut rng = pecos_random::PecosRng::seed_from_u64(1868);
    let mut next =
        |limit: usize| usize::try_from(rng.next_u64() % u64::try_from(limit).unwrap()).unwrap();
    for n in 3..=8 {
        for trial in 0..3 {
            for matrix in [false, true] {
                let mut lines = vec![Line {
                    probability: 0.1,
                    parts: vec![3],
                    obs: 1,
                }];
                for index in 0..5 {
                    let mut column = 0u8;
                    for _ in 0..=next(if matrix { 4 } else { 2 }) {
                        column |= 1 << next(n - 1);
                    }
                    let mut parts = vec![column];
                    if index == 2 {
                        let other = 1 << next(n - 1);
                        if other != column {
                            parts.push(other);
                        }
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
                        obs: u8::try_from(next(4)).unwrap(),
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
                        parts: vec![3, 6, 5],
                        obs: 2,
                    });
                }
                let specs: Vec<_> = if matrix {
                    matrix_specs.to_vec()
                } else {
                    graph_specs
                        .iter()
                        .map(|&s| {
                            // Default perturbed members are correlated PyMatching.
                            let family = if matches!(
                                s,
                                "pymatching" | "pymatching_uncorrelated" | "perturbed"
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
                    let (columns, bias) = model(&family_lines, family);
                    let mut span = vec![false; 1 << n];
                    span[0] = true;
                    for col in columns {
                        for s in 0..1 << n {
                            if span[s] {
                                span[s ^ usize::from(col)] = true;
                            }
                        }
                    }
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
                                Err(error)
                                    if matches!(name, "union_find" | "belief_find")
                                        && error.to_string().contains("Column weight is zero") =>
                                {
                                    eprintln!("documented engine build exclusion {name}: {error}");
                                    return;
                                }
                                Err(error) => {
                                    panic!("build {name} n={n} trial={trial}: {error}; {dem}")
                                }
                            };
                            for mask in 0..1 << n {
                                let syndrome: Vec<_> =
                                    (0..n).map(|d| u8::from(mask & (1 << d) != 0)).collect();
                                let result = decoder.decode_obs(&syndrome);
                                if span[mask ^ usize::from(bias)] {
                                    assert!(
                                        result.is_ok(),
                                        "in-span {name} n={n} trial={trial} mask={mask}: {result:?}; {dem}"
                                    );
                                } else {
                                    assert!(
                                        matches!(result, Err(DecoderError::InvalidSyndrome(_))),
                                        "out-of-span {name} n={n} trial={trial} mask={mask}: {result:?}; {dem}"
                                    );
                                }
                            }
                        });
                    });
                    if outcome.is_err() {
                        findings.push(case);
                    }
                }
            }
        }
    }
    eprintln!(
        "36 DEMs, 29 specs; differential elapsed={:?}",
        start.elapsed()
    );
    assert!(start.elapsed().as_secs() < 60);
    assert!(findings.is_empty(), "differential findings: {findings:#?}");
}
