//! Zero-weight shrink regressions for fusion-blossom 0.2.12 (#1908).
use pecos_decoder_core::{
    DecoderError, ErasureDecoder, correlated_decoder::MatchingDecoder,
    erasure::ObservableErasureDecoder,
};
use pecos_fusion_blossom::{
    FusionBlossomConfig, FusionBlossomDecoder, FusionBlossomError, PartitionConfig, SolverType,
    SyndromeData, VertexRange,
};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::thread;
use std::time::Duration;

struct Graph {
    n: usize,
    virtuals: &'static [usize],
    edges: &'static [(usize, usize, u32)],
    defects: &'static [usize],
    optimum: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Static,
    Erased,
    Dynamic,
}

impl Graph {
    fn build(&self, solver_type: SolverType, mode: Mode) -> (FusionBlossomDecoder, SyndromeData) {
        let mut decoder = FusionBlossomDecoder::new(FusionBlossomConfig {
            num_nodes: Some(self.n),
            solver_type,
            ..Default::default()
        })
        .unwrap();
        let mut zeros = Vec::new();
        for (i, &(a, b, w)) in self.edges.iter().enumerate() {
            let weight = if w == 0 && mode != Mode::Static {
                zeros.push(i);
                10
            } else {
                w
            };
            decoder
                .add_edge(a, b, &[], Some(f64::from(weight) / 1000.0))
                .unwrap();
        }
        decoder.virtual_vertices.extend_from_slice(self.virtuals);
        if solver_type == SolverType::Parallel {
            decoder.set_partition_config(PartitionConfig::new(self.n));
        }
        let mut shot = SyndromeData::from_defects(self.defects.to_vec());
        match mode {
            Mode::Static => (),
            Mode::Erased => shot.erasures = Some(zeros),
            Mode::Dynamic => {
                shot.dynamic_weights = Some(zeros.into_iter().map(|i| (i, 0)).collect());
            }
        }
        (decoder, shot)
    }

    fn check(&self, decoder: &mut FusionBlossomDecoder, shot: SyndromeData, mode: Mode) {
        let result = decoder.decode_advanced(shot).unwrap();
        // Legacy reconstructs paths with static weights even for overrides.
        if decoder.solver_type() == SolverType::Legacy && mode != Mode::Static {
            return;
        }
        let mut odd = vec![false; self.n];
        for &v in self.defects {
            odd[v] = true;
        }
        // DecodingResult.weight reports static costs, so sum the true shot costs here.
        let mut cost = 0;
        for &index in &result.matched_edges {
            let (a, b, w) = self.edges[index];
            odd[a] ^= true;
            odd[b] ^= true;
            cost += w;
        }
        for &v in self.virtuals {
            odd[v] = false;
        }
        assert!(!odd.contains(&true), "invalid T-join {result:?}");
        assert_eq!(
            cost,
            self.optimum,
            "{:?} {mode:?} {result:?}",
            decoder.solver_type()
        );
    }

    fn single_unit(&self) {
        for solver in [SolverType::Serial, SolverType::Legacy, SolverType::Parallel] {
            for mode in [Mode::Static, Mode::Erased, Mode::Dynamic] {
                let (mut decoder, shot) = self.build(solver, mode);
                self.check(&mut decoder, shot, mode);
            }
        }
    }

    fn partition(&self, left_end: usize, right_start: usize) -> PartitionConfig {
        PartitionConfig {
            vertex_num: self.n,
            partitions: vec![
                VertexRange::new(0, left_end),
                VertexRange::new(right_start, self.n),
            ],
            fusions: vec![(0, 1)],
        }
    }

    fn two_leaves(&self, left_end: usize, right_start: usize) {
        let (mut decoder, shot) = self.build(SolverType::Serial, Mode::Static);
        decoder.set_partition_config(self.partition(left_end, right_start));
        self.check(&mut decoder, shot, Mode::Static);
    }
}

#[test]
fn single_unit_a() {
    Graph {
        n: 6,
        virtuals: &[],
        edges: &[(0, 1, 2), (1, 2, 0), (1, 3, 2), (1, 4, 2), (1, 5, 2)],
        defects: &[0, 3, 4, 5],
        optimum: 8,
    }
    .single_unit();
}

#[test]
fn single_unit_b() {
    Graph {
        n: 6,
        virtuals: &[5],
        edges: &[(0, 1, 0), (1, 2, 2), (1, 3, 2), (1, 4, 2), (4, 5, 2)],
        defects: &[2, 3, 4],
        optimum: 6,
    }
    .single_unit();
}

#[test]
fn single_unit_m3() {
    Graph {
        n: 6,
        virtuals: &[],
        edges: &[(4, 0, 2), (2, 3, 4), (0, 1, 0), (0, 2, 2), (0, 5, 2)],
        defects: &[2, 3, 4, 5],
        optimum: 8,
    }
    .single_unit();
}

#[test]
fn single_unit_c() {
    Graph {
        n: 6,
        virtuals: &[5],
        edges: &[(0, 1, 4), (1, 2, 2), (2, 3, 2), (2, 4, 0), (2, 5, 0)],
        defects: &[0, 1, 3],
        optimum: 6,
    }
    .single_unit();
}

#[test]
fn single_unit_d() {
    Graph {
        n: 7,
        virtuals: &[],
        edges: &[
            (0, 1, 2),
            (1, 2, 0),
            (1, 3, 2),
            (1, 4, 2),
            (1, 5, 2),
            (0, 6, 2),
            (2, 6, 0),
        ],
        defects: &[0, 3, 4, 5],
        optimum: 8,
    }
    .single_unit();
}

#[test]
fn single_unit_p1199() {
    Graph {
        n: 8,
        virtuals: &[],
        edges: &[
            (3, 1, 4),
            (1, 2, 2),
            (0, 1, 0),
            (4, 6, 4),
            (5, 4, 0),
            (4, 2, 2),
            (7, 2, 8),
        ],
        defects: &[0, 1, 2, 3, 6, 7],
        optimum: 20,
    }
    .single_unit();
}

const R1: Graph = Graph {
    n: 8,
    virtuals: &[7],
    edges: &[
        (1, 3, 0),
        (2, 1, 4),
        (4, 6, 8),
        (4, 3, 4),
        (0, 1, 2),
        (3, 5, 10),
        (4, 7, 4),
        (2, 4, 0),
    ],
    defects: &[4, 5, 6],
    optimum: 26,
};

#[test]
fn parallel_r1() {
    R1.two_leaves(1, 3);
}

#[test]
fn parallel_r3() {
    Graph {
        n: 7,
        virtuals: &[4],
        edges: &[
            (6, 4, 0),
            (1, 0, 2),
            (4, 2, 4),
            (5, 6, 2),
            (2, 0, 6),
            (5, 1, 0),
            (3, 1, 6),
        ],
        defects: &[0, 2, 3],
        optimum: 12,
    }
    .two_leaves(4, 6);
}

#[test]
fn parallel_r2() {
    // Without stubs the library loops forever on R2, so bound the decode and
    // fail instead of hanging the test run.
    let (done, finished) = mpsc::channel();
    thread::spawn(move || {
        r2().two_leaves(1, 3);
        let _ = done.send(());
    });
    match finished.recv_timeout(Duration::from_secs(60)) {
        Ok(()) => {}
        Err(RecvTimeoutError::Timeout) => {
            panic!(
                "R2 did not finish within 60 s; the stub layout no longer prevents the library loop"
            )
        }
        Err(RecvTimeoutError::Disconnected) => panic!("R2 decode panicked; see the message above"),
    }
}

fn r2() -> Graph {
    Graph {
        n: 10,
        virtuals: &[0],
        edges: &[
            (5, 3, 2),
            (6, 3, 2),
            (5, 2, 2),
            (9, 6, 6),
            (6, 8, 2),
            (3, 1, 10),
            (0, 2, 4),
            (5, 7, 4),
            (3, 4, 0),
        ],
        defects: &[1, 5, 9],
        optimum: 24,
    }
}

// R4 and R5 guard layout and stub weight on positive-weight graphs.

#[test]
fn parallel_r4() {
    Graph {
        n: 9,
        virtuals: &[],
        edges: &[
            (0, 2, 4),
            (5, 1, 8),
            (4, 3, 4),
            (2, 3, 2),
            (3, 7, 6),
            (6, 5, 10),
            (7, 8, 4),
            (5, 2, 2),
        ],
        defects: &[0, 1, 2, 3, 4, 5, 6, 7],
        optimum: 36,
    }
    .two_leaves(1, 3);
}

#[test]
fn parallel_r5() {
    Graph {
        n: 8,
        virtuals: &[5],
        edges: &[
            (0, 2, 10),
            (5, 3, 6),
            (6, 0, 2),
            (4, 2, 2),
            (0, 3, 10),
            (7, 6, 2),
            (1, 0, 10),
        ],
        defects: &[0, 1, 3, 4, 6, 7],
        optimum: 34,
    }
    .two_leaves(6, 7);
}

#[test]
fn serial_then_parallel_r1() {
    let (mut decoder, shot) = R1.build(SolverType::Serial, Mode::Static);
    R1.check(&mut decoder, shot.clone(), Mode::Static);
    decoder.set_partition_config(PartitionConfig::new(7));
    assert!(matches!(decoder.decode_advanced(shot.clone()),
        Err(FusionBlossomError::Configuration(message)) if message.contains("vertex_num 7") && message.contains("all 8 vertices")));

    decoder.set_partition_config(R1.partition(1, 3));
    R1.check(&mut decoder, shot, Mode::Static);
}

fn partitioned() -> FusionBlossomDecoder {
    let (mut decoder, _) = R1.build(SolverType::Serial, Mode::Static);
    decoder.set_partition_config(R1.partition(1, 3));
    decoder
}

fn check_configuration(error: impl Into<DecoderError>) {
    let DecoderError::InvalidConfiguration(message) = error.into() else {
        panic!("expected a configuration error");
    };
    for text in [
        "Parallel",
        "multiple partitions",
        "erasures",
        "dynamic weights",
        "Serial",
    ] {
        assert!(message.contains(text), "{message}");
    }
}

const SYNDROME: [u8; 8] = [0, 0, 0, 0, 1, 1, 1, 0];

#[test]
fn reject_advanced_erasures() {
    let shot = SyndromeData::with_erasures(R1.defects.to_vec(), vec![7]);
    check_configuration(partitioned().decode_advanced(shot).unwrap_err());
}

#[test]
fn reject_advanced_dynamic_weights() {
    let mut shot = SyndromeData::from_defects(R1.defects.to_vec());
    shot.dynamic_weights = Some(vec![(7, 0)]);
    check_configuration(partitioned().decode_advanced(shot).unwrap_err());
}

#[test]
fn reject_erasure_decoder() {
    check_configuration(
        ErasureDecoder::decode_with_erasures(
            &mut partitioned(),
            &ndarray::ArrayView1::from(&SYNDROME),
            &[7],
        )
        .unwrap_err(),
    );
}

#[test]
fn reject_observable_erasures() {
    check_configuration(
        ObservableErasureDecoder::decode_with_erasures(&mut partitioned(), &SYNDROME, &[7])
            .unwrap_err(),
    );
}

#[test]
fn reject_matching_weights() {
    for syndrome in [SYNDROME, [0; 8]] {
        check_configuration(
            MatchingDecoder::decode_with_weights(&mut partitioned(), &syndrome, &[0.01; 8])
                .unwrap_err(),
        );
    }
}

#[test]
fn partitioned_indices_and_empty_overrides() {
    let mut decoder = partitioned();
    let mut shot = SyndromeData::with_erasures(R1.defects.to_vec(), vec![]);
    shot.dynamic_weights = Some(vec![]);
    R1.check(&mut decoder, shot, Mode::Static);
    assert_eq!(decoder.num_nodes(), R1.n);
    assert_eq!(decoder.num_edges(), R1.edges.len());
    assert_eq!(decoder.edge_endpoints(7), Some((2, 4, 0.0)));
    assert_eq!(decoder.edge_endpoints(8), None);
    let invalid = SyndromeData::with_erasures(vec![], vec![8]);
    assert!(
        matches!(decoder.decode_advanced(invalid), Err(FusionBlossomError::InvalidSyndrome(message)) if message.contains("num_edges 8"))
    );
    assert!(
        matches!(decoder.decode_advanced(SyndromeData::from_defects(vec![7])), Err(FusionBlossomError::InvalidSyndrome(message)) if message.contains("[7]"))
    );
}

#[test]
fn fast_mask_maps_defects_and_appended_boundary() {
    let mut decoder = FusionBlossomDecoder::new(FusionBlossomConfig {
        num_nodes: Some(3),
        ..Default::default()
    })
    .unwrap();
    decoder.add_edge(0, 1, &[], Some(0.002)).unwrap();
    decoder.add_edge(1, 2, &[], Some(0.002)).unwrap();
    decoder.add_boundary_edge(2, &[0], Some(0.001)).unwrap();
    decoder.set_partition_config(PartitionConfig::new(3));
    assert!(
        matches!(decoder.decode_to_obs_mask(&[0,0,1]), Err(FusionBlossomError::Configuration(message)) if message.contains("vertex_num 3") && message.contains("all 4 vertices"))
    );
    decoder.set_partition_config(PartitionConfig {
        vertex_num: 4,
        partitions: vec![VertexRange::new(0, 1), VertexRange::new(2, 4)],
        fusions: vec![(0, 1)],
    });
    assert_eq!(decoder.decode_to_obs_mask(&[0, 0, 1]).unwrap(), 1);
    assert_eq!(decoder.edge_endpoints(2), Some((2, 3, 0.0)));
    assert_eq!(decoder.num_nodes(), 3);
    assert_eq!(decoder.num_edges(), 3);
    decoder.clear_solver_cache();
    assert_eq!(decoder.decode_to_obs_mask(&[0, 0, 1]).unwrap(), 1);
}

#[test]
fn virtual_edits_refresh_parity_and_layout() {
    let mut decoder = FusionBlossomDecoder::new(FusionBlossomConfig {
        num_nodes: Some(2),
        ..Default::default()
    })
    .unwrap();
    decoder.add_edge(0, 1, &[0], Some(0.0)).unwrap();
    assert_eq!(decoder.decode_to_obs_mask(&[1, 1]).unwrap(), 1);
    decoder.virtual_vertices.push(1);
    assert_eq!(decoder.decode_to_obs_mask(&[1, 0]).unwrap(), 1);
    decoder.virtual_vertices[0] = 2;
    assert!(
        matches!(decoder.decode_to_obs_mask(&[1,0]), Err(FusionBlossomError::InvalidGraph(message)) if message.contains("virtual vertex 2") && message.contains("below 2"))
    );
}

#[test]
fn invalid_partition_configs() {
    // Construct raw ranges because VertexRange::new asserts ordered endpoints.
    let cases = [
        (
            "inverted",
            vec![[2, 1]],
            vec![],
            "invalid partition IndexRange { range: [2, 1] }",
        ),
        (
            "end beyond graph",
            vec![[0, 4]],
            vec![],
            "invalid partition IndexRange { range: [0, 4] }",
        ),
        (
            "out of order",
            vec![[0, 1], [1, 3]],
            vec![(1, 0)],
            "invalid fusion (1, 0)",
        ),
        (
            "reused left unit",
            vec![[0, 1], [1, 2], [2, 3]],
            vec![(0, 1), (0, 2)],
            "invalid fusion (0, 2)",
        ),
        (
            "missing right unit",
            vec![[0, 1], [1, 3]],
            vec![(0, 3)],
            "invalid fusion (0, 3)",
        ),
        (
            "unfused leaf",
            vec![[0, 3], [3, 3]],
            vec![],
            "incomplete partition",
        ),
        (
            "partial cover",
            vec![[0, 2]],
            vec![],
            "incomplete partition",
        ),
        ("empty", vec![], vec![], "incomplete partition"),
    ];
    for (name, ranges, fusions, expected) in cases {
        let mut decoder = FusionBlossomDecoder::new(FusionBlossomConfig {
            num_nodes: Some(3),
            ..Default::default()
        })
        .unwrap();
        decoder.add_edge(0, 1, &[], Some(0.0)).unwrap();
        decoder.set_partition_config(PartitionConfig {
            vertex_num: 3,
            partitions: ranges
                .into_iter()
                .map(|range| VertexRange { range })
                .collect(),
            fusions,
        });
        let error = decoder.decode_to_obs_mask(&[1, 1, 0]).unwrap_err();
        assert!(
            matches!(&error, FusionBlossomError::Configuration(message) if message.starts_with(expected)),
            "{name}: {error}"
        );
    }
}

#[test]
fn independent_partitions_report_public_edge_and_vertices() {
    let mut decoder = FusionBlossomDecoder::new(FusionBlossomConfig {
        num_nodes: Some(4),
        ..Default::default()
    })
    .unwrap();
    decoder.add_edge(0, 1, &[], Some(0.002)).unwrap();
    decoder.add_edge(1, 2, &[], Some(0.0)).unwrap();
    decoder.virtual_vertices.push(3);
    decoder.set_partition_config(PartitionConfig {
        vertex_num: 4,
        partitions: vec![VertexRange::new(0, 2), VertexRange::new(2, 4)],
        fusions: vec![(0, 1)],
    });
    let error = decoder.decode_to_obs_mask(&[0, 1, 1, 0]).unwrap_err();
    let FusionBlossomError::Configuration(message) = error else {
        panic!("expected a partition configuration error, got {error}");
    };
    for text in [
        "edge index 1 (1, 2)",
        "independent units 0 and 1",
        "interface",
        "ancestor",
    ] {
        assert!(message.contains(text), "{message}");
    }
}
