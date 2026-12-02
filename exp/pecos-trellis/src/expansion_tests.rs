// Copyright 2026 The PECOS Developers
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[test]
fn expansion_widths_collisions_growth_and_base_restart() {
    let decoder = TrellisDecoder::from_dem_str("error(0.1) L0", TrellisConfig::default()).unwrap();
    let updates = ScoreUpdates {
        before: vec![],
        after: vec![],
    };
    for width in 0..=5 {
        for carry in [false, true] {
            for toggle in [0, 1] {
                let column = Column {
                    detector_toggle: vec![0],
                    logical_toggle: (0..width)
                        .map(|i| if i == 0 { toggle } else { 0 })
                        .collect(),
                    close_mask: vec![1],
                    has_closing_detectors: true,
                    active_mask: vec![0],
                    suffix_compatibility: vec![],
                    log_odds: -0.75,
                    log_one_minus_probability: -0.25,
                    log_odds_int: 0,
                    log_one_minus_probability_int: 0,
                    compact: CompactColumn {
                        first_word: 0,
                        parent_words: 1,
                        output: vec![],
                        closing: vec![(0, 0, 1, 0)],
                    },
                };
                for reverse in [false, true] {
                    let mut scratch = FrontierScratch::<f64>::default();
                    assert_eq!(scratch.expansion_base, 0);
                    for count in [0_u32, 1, 2, 17, 129, 3] {
                        let count = if width == 0 { count.min(1) } else { count };
                        scratch.parent.clear(scratch.stride);
                        scratch.branches.clear(scratch.stride);
                        scratch.stride = width + 1;
                        scratch.detector_words = 1;
                        for index in 0..count {
                            let n = if reverse { count - index - 1 } else { index };
                            scratch.parent.words.push(0);
                            scratch
                                .parent
                                .words
                                .extend((0..width).map(|i| if i == 0 { u64::from(n) } else { 0 }));
                            scratch.parent.masses.push(-0.3 * f64::from(n));
                            if carry {
                                scratch.parent.suffix_sums.push(-0.7 * f64::from(n));
                            }
                        }
                        let old_capacity = scratch.expansion_slots.len();
                        // Force interval exhaustion. The focused restart test below
                        // separately seeds slots that would alias live indices.
                        if count == 3 || (width == 0 && count == 1) {
                            scratch.expansion_base = u64::MAX - 1;
                        }
                        let restarted = scratch.expansion_base == u64::MAX - 1;
                        let mut transitions = 0;
                        if carry {
                            scratch.expand_binary::<true>(
                                &column,
                                &[0],
                                &decoder.model.suffix_values,
                                Some(&updates),
                                &mut transitions,
                            );
                        } else {
                            scratch.expand_binary::<false>(
                                &column,
                                &[0],
                                &decoder.model.suffix_values,
                                None,
                                &mut transitions,
                            );
                        }
                        assert_eq!(transitions, u64::from(count) * 2);
                        assert!(scratch.expansion_slots.len() >= old_capacity);
                        assert!(scratch.expansion_slots.len() >= count as usize * 4);
                        assert!(scratch.expansion_slots.len().is_power_of_two());
                        if restarted {
                            assert_eq!(scratch.expansion_base, u64::from(count) * 2);
                        }
                        assert_eq!(scratch.stride, width);
                        assert_eq!(scratch.detector_words, 0);
                        assert_eq!(scratch.branches.words, [] as [u64; 0]);
                        assert_eq!(scratch.branches.masses, [] as [f64; 0]);
                        assert_eq!(
                            scratch.installed_parents.len(),
                            if carry {
                                scratch.parent.masses.len()
                            } else {
                                0
                            }
                        );
                        let expected_count = if width == 0 || toggle == 0 {
                            count
                        } else {
                            count.next_multiple_of(2)
                        };
                        assert_eq!(scratch.parent.masses.len(), expected_count as usize);
                        for i in 0..scratch.parent.masses.len() {
                            let key = scratch.parent.key(i, width);
                            let n = if width == 0 {
                                0
                            } else {
                                u32::try_from(key[0]).unwrap()
                            };
                            let other = if width == 0 {
                                n
                            } else {
                                n ^ u32::try_from(toggle).unwrap()
                            };
                            let mass = |parent| -0.3 * f64::from(parent) - 0.25;
                            let expected = match (n < count, other < count) {
                                (true, true) => logaddexp(mass(n), mass(other) - 0.75),
                                (true, false) => mass(n),
                                (false, true) => mass(other) - 0.75,
                                _ => unreachable!(),
                            };
                            assert_eq!(scratch.parent.masses[i].to_bits(), expected.to_bits());
                            if carry {
                                // Empty update rows carry the parent's score verbatim.
                                // For a same-parent collision both candidate bits are equal.
                                let canonical = n.min(other);
                                assert_eq!(
                                    scratch.parent.suffix_sums[i].to_bits(),
                                    (-0.7 * f64::from(canonical)).to_bits()
                                );
                            }
                        }
                    }
                    // A no-path column must also hand over an empty, consistent buffer.
                    scratch.parent.clear(scratch.stride);
                    scratch.stride = width + 1;
                    scratch.detector_words = 1;
                    scratch.parent.words = vec![0; width + 1];
                    scratch.parent.masses.push(0.0);
                    if carry {
                        scratch.parent.suffix_sums.push(0.0);
                    }
                    let mut transitions = 0;
                    if carry {
                        scratch.expand_binary::<true>(
                            &column,
                            &[1],
                            &decoder.model.suffix_values,
                            Some(&updates),
                            &mut transitions,
                        );
                    } else {
                        scratch.expand_binary::<false>(
                            &column,
                            &[1],
                            &decoder.model.suffix_values,
                            None,
                            &mut transitions,
                        );
                    }
                    assert_eq!(scratch.parent.masses, [] as [f64; 0]);
                    scratch.reset(&[0], &[0], &[0], 0.0);
                    assert_eq!(scratch.parent.words, [0, 0]);
                }
            }
        }
    }
}

// These columns keep every logical word. Only the first word can be toggled.
fn logical_column(width: usize, toggle: u64) -> Column {
    Column {
        detector_toggle: vec![],
        logical_toggle: (0..width)
            .map(|i| if i == 0 { toggle } else { 0 })
            .collect(),
        close_mask: vec![],
        has_closing_detectors: false,
        active_mask: vec![],
        suffix_compatibility: vec![],
        log_odds: -0.75,
        log_one_minus_probability: -0.25,
        log_odds_int: 0,
        log_one_minus_probability_int: 0,
        compact: CompactColumn {
            first_word: 0,
            parent_words: 0,
            output: vec![],
            closing: vec![],
        },
    }
}

// Exercise the actual expansion kernel without its whole-column merge oracle,
// so the assertions below independently check the result and table workspace.
fn expand_focused<const CARRY: bool>(frontier: &mut FrontierScratch<f64>, column: &Column) {
    let values = SuffixValues::new(0, None);
    let updates = ScoreUpdates {
        before: vec![],
        after: vec![],
    };
    let mut transitions = 0;
    let expected_transitions = frontier.parent.masses.len() as u64 * 2;
    macro_rules! expand {
        ($width:literal) => {
            frontier.expand_binary_fixed::<CARRY, $width>(
                column,
                &[],
                &values,
                CARRY.then_some(&updates),
                &mut transitions,
            )
        };
    }
    match frontier.stride {
        1 => expand!(1),
        2 => expand!(2),
        3 => expand!(3),
        4 => expand!(4),
        _ => expand!(0),
    }
    assert_eq!(transitions, expected_transitions);
}

#[test]
fn restart_clears_slots_that_alias_live_indices_at_nonzero_widths() {
    for width in 1..=5 {
        let column = logical_column(width, 0);
        let initial_mass = -0.3;
        let mut frontier = FrontierScratch::<f64> {
            stride: width,
            ..Default::default()
        };
        let key = vec![7; width];
        frontier.parent.words.clone_from(&key);
        frontier.parent.masses.push(initial_mass);
        expand_focused::<false>(&mut frontier, &column);
        let first_base = initial_mass + column.log_one_minus_probability;
        let first_mass = logaddexp(first_base, first_base + column.log_odds);
        assert_eq!(frontier.parent.masses[0].to_bits(), first_mass.to_bits());
        // The preceding column used base zero and installed index zero as 1.
        // Its occupied slot would alias the next column's fresh child at index
        // zero if restart retained that slot. No zero-width key is involved.
        assert_eq!(
            frontier
                .expansion_slots
                .iter()
                .filter(|&&slot| slot == 1)
                .count(),
            1
        );
        frontier.expansion_base = u64::MAX - 1;
        expand_focused::<false>(&mut frontier, &column);
        assert_eq!(
            frontier.expansion_base, 2,
            "base restarts for width {width}"
        );
        assert_eq!(
            frontier.parent.masses.len(),
            1,
            "restart must discard the stale index-zero alias, width={width}"
        );
        assert_eq!(frontier.parent.words, key);
        let second_base = first_mass + column.log_one_minus_probability;
        let second_mass = logaddexp(second_base, second_base + column.log_odds);
        assert_eq!(
            frontier.parent.masses[0].to_bits(),
            second_mass.to_bits(),
            "restarted mass bits, width={width}"
        );
        // `base + span == u64::MAX` is the last column that fits without a restart.
        frontier.expansion_base = u64::MAX - 2;
        expand_focused::<false>(&mut frontier, &column);
        assert_eq!(
            frontier.expansion_base,
            u64::MAX,
            "no restart at the edge, width={width}"
        );
        assert_eq!(frontier.parent.words, key);
        let third_base = second_mass + column.log_one_minus_probability;
        let third_mass = logaddexp(third_base, third_base + column.log_odds);
        assert_eq!(
            frontier
                .parent
                .masses
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            [third_mass.to_bits()],
            "edge mass bits, width={width}"
        );
        expand_focused::<false>(&mut frontier, &column);
        assert_eq!(
            frontier.expansion_base, 2,
            "base restarts after the edge, width={width}"
        );
        assert_eq!(frontier.parent.words, key);
        let fourth_base = third_mass + column.log_one_minus_probability;
        let fourth_mass = logaddexp(fourth_base, fourth_base + column.log_odds);
        assert_eq!(
            frontier
                .parent
                .masses
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            [fourth_mass.to_bits()],
            "mass bits after the edge, width={width}"
        );
    }
}

#[test]
fn cross_parent_duplicates_move_and_remove_both_tail_children() {
    let column = logical_column(1, 1);
    let (larger_mass, smaller_mass) = (-0.3, -1.2);
    let (larger_score, smaller_score) = (-0.7, -1.9);
    let mut frontier = FrontierScratch::<f64> {
        stride: 1,
        ..Default::default()
    };
    frontier.parent.words = vec![1, 0];
    frontier.parent.masses = vec![larger_mass, smaller_mass];
    frontier.parent.suffix_sums = vec![larger_score, smaller_score];
    // The key-1 parent (index 0) installs [1, 0]. The key-0 parent (index 1)
    // emits [0, 1]: its first child duplicates 0, and the sibling must move
    // down before it duplicates 1.
    // A fixed XOR toggle makes both children duplicates here, not just one.
    expand_focused::<true>(&mut frontier, &column);
    assert_eq!(
        frontier.parent.masses.len(),
        2,
        "both duplicate tail children must be removed"
    );
    assert_eq!(
        frontier.parent.words,
        [1, 0],
        "installed keys keep first-installation order"
    );
    let larger_base = larger_mass + column.log_one_minus_probability;
    let smaller_base = smaller_mass + column.log_one_minus_probability;
    let expected = [
        logaddexp(larger_base, smaller_base + column.log_odds),
        logaddexp(larger_base + column.log_odds, smaller_base),
    ];
    for (index, mass) in expected.into_iter().enumerate() {
        assert_eq!(
            frontier.parent.masses[index].to_bits(),
            mass.to_bits(),
            "tail child mass bits for key {}",
            frontier.parent.words[index]
        );
        // Empty update rows preserve scores; parent key 0 is canonical for both.
        assert_eq!(
            frontier.parent.suffix_sums[index].to_bits(),
            smaller_score.to_bits(),
            "canonical tail child score bits"
        );
    }
}

#[test]
fn reduced_capacity_wraps_probes_inside_the_current_prefix() {
    let column = logical_column(1, 0);
    let mut frontier = FrontierScratch::<f64> {
        stride: 1,
        ..Default::default()
    };
    frontier.parent.words = (0..256).collect();
    frontier.parent.masses = vec![-0.3; 256];
    frontier.parent.suffix_sums = vec![-0.7; 256];
    expand_focused::<true>(&mut frontier, &column);
    assert_eq!(frontier.expansion_slots.len(), 1024);
    let base = frontier.expansion_base;
    // Make every slot stale, including the unused part of the high-water table.
    frontier.expansion_slots.fill(base);
    // Both one-word keys hash to slot 7 at capacity 8. The second must probe
    // across the end of that prefix, even though the backing table has 1024 slots.
    frontier.parent.words = vec![144, 148];
    let masses = [-0.9, -1.3];
    let scores = [-0.4, -0.8];
    frontier.parent.masses = masses.to_vec();
    frontier.parent.suffix_sums = scores.to_vec();
    expand_focused::<true>(&mut frontier, &column);
    assert_eq!(frontier.parent.words, [144, 148]);
    assert_eq!(frontier.parent.masses.len(), 2);
    for i in 0..2 {
        let mass = masses[i] + column.log_one_minus_probability;
        assert_eq!(
            frontier.parent.masses[i].to_bits(),
            logaddexp(mass, mass + column.log_odds).to_bits()
        );
        assert_eq!(
            frontier.parent.suffix_sums[i].to_bits(),
            scores[i].to_bits()
        );
    }
    assert_eq!(
        frontier.expansion_slots[7],
        base + 1,
        "first key starts at the end of the small table"
    );
    assert_eq!(
        frontier.expansion_slots[0],
        base + 2,
        "probe must wrap at the current capacity, not the high-water capacity"
    );
    assert!(
        frontier.expansion_slots[8..]
            .iter()
            .all(|&slot| slot == base),
        "probing must leave the stale high-water suffix untouched"
    );
}

fn maximum_occupied_run(slots: &[u64]) -> usize {
    let mut run = 0;
    let mut maximum = 0;
    // Scan twice to include a cluster that wraps across the table boundary.
    for &slot in slots.iter().cycle().take(slots.len() * 2) {
        run = if slot == 0 { 0 } else { run + 1 };
        maximum = maximum.max(run);
    }
    maximum
}

#[test]
fn high_last_word_bits_do_not_form_a_single_probe_cluster() {
    for width in 1..=5 {
        let column = logical_column(width, 0);
        let mut frontier = FrontierScratch::<f64> {
            stride: width,
            ..Default::default()
        };
        for n in 0..512_u32 {
            frontier
                .parent
                .words
                .extend(std::iter::repeat_n(0, width - 1));
            frontier.parent.words.push(u64::from(n) << 48);
            frontier.parent.masses.push(-0.3 * f64::from(n));
            frontier.parent.suffix_sums.push(-0.7 * f64::from(n));
        }
        expand_focused::<true>(&mut frontier, &column);
        assert_eq!(frontier.parent.masses.len(), 512);
        assert_eq!(frontier.expansion_slots.len(), 2048);
        assert_eq!(
            frontier
                .expansion_slots
                .iter()
                .filter(|&&slot| slot != 0)
                .count(),
            512
        );
        // At 25% occupancy this loose, deterministic bound permits collisions.
        // With low-bit indexing these keys all start in one bucket: changes at
        // bits 48+ cannot reach the bottom 11 bits even after hash ^= hash >> 32.
        // That indexing produces a 512-slot run, violating the bound of 64.
        let longest = maximum_occupied_run(&frontier.expansion_slots);
        assert!(
            longest <= 64,
            "high last-word bits must disperse: width={width}, longest run={longest}, bound=64"
        );
        for n in 0..512_u32 {
            let i = n as usize;
            let key = frontier.parent.key(i, width);
            assert!(key[..width - 1].iter().all(|&word| word == 0));
            assert_eq!(key[width - 1], u64::from(n) << 48);
            let mass = -0.3 * f64::from(n) + column.log_one_minus_probability;
            assert_eq!(
                frontier.parent.masses[i].to_bits(),
                logaddexp(mass, mass + column.log_odds).to_bits()
            );
            assert_eq!(
                frontier.parent.suffix_sums[i].to_bits(),
                (-0.7 * f64::from(n)).to_bits()
            );
        }
    }
}

#[test]
fn permuted_mid_decode_frontiers_preserve_results_and_counters() {
    let dem = SparseDem::from_dem_str(include_str!(
        "../../../examples/surface_code_circuits/surface_code_d5_z_stim.dem"
    ))
    .unwrap();
    for incremental_score in [false, true] {
        let decoder = TrellisDecoder::from_sparse_dem(
            &dem,
            TrellisConfig {
                k: 16,
                delta: 100.0,
                dropped_mass: true,
                incremental_score,
                ..TrellisConfig::default()
            },
        )
        .unwrap();
        let model = &decoder.model;
        let Kernel::Binary(columns) = &model.kernel else {
            unreachable!()
        };
        let observed = vec![0; words_for(dem.num_detectors)];
        let params = PruneParams {
            k: 16,
            delta: 100.0,
        };
        let options = BinaryRangeOptions {
            mode: DecodeMode::Full,
            known_count: None,
        };
        let mut middle = BinaryProgress::default();
        middle.reset(model, params);
        model
            .process_binary_range_with_mode(
                &mut middle,
                &observed,
                &model.suffix_values,
                0..100,
                params,
                options,
            )
            .unwrap();
        assert_eq!(middle.frontier.parent.masses.len(), 16);
        assert!(middle.dropped_states > 0);
        let mut expected: Option<(TrellisResult, StateBuffer<f64>)> = None;
        for permutation in 0..5 {
            let mut progress = middle.clone();
            let frontier = &mut progress.frontier;
            let count = frontier.parent.masses.len();
            let mut order: Vec<_> = (0..count).collect();
            match permutation {
                0 => {}
                1 => order.reverse(),
                2 => order.rotate_left(3),
                3 => order.sort_by_key(|i| (i % 2, *i)),
                _ => order.sort_by_key(|i| i ^ (i >> 1)),
            }
            let mut parent = StateBuffer::default();
            for i in order {
                parent.copy_state(&frontier.parent, i, frontier.stride);
            }
            frontier.parent = parent;
            model
                .process_binary_range_with_mode(
                    &mut progress,
                    &observed,
                    &model.suffix_values,
                    100..columns.len(),
                    params,
                    options,
                )
                .unwrap();
            let result = model.finish_binary(&progress, columns.len(), 0.0);
            assert_eq!(
                TrellisModel::finish_binary_prediction(&progress),
                result.predicted
            );
            progress.frontier.sort_parent_by_key();
            if let Some((reference, parent)) = &expected {
                incremental_score_tests::assert_bits(reference, &result);
                assert_eq!(reference.bp_seconds.to_bits(), result.bp_seconds.to_bits());
                assert_eq!(parent.words, progress.frontier.parent.words);
                assert!(
                    parent.masses.iter().map(|x| x.to_bits()).eq(progress
                        .frontier
                        .parent
                        .masses
                        .iter()
                        .map(|x| x.to_bits()))
                );
                assert!(
                    parent.suffix_sums.iter().map(|x| x.to_bits()).eq(progress
                        .frontier
                        .parent
                        .suffix_sums
                        .iter()
                        .map(|x| x.to_bits()))
                );
            } else {
                expected = Some((result, progress.frontier.parent));
            }
        }
    }
}
