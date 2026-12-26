// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.

//! Check augmented systems independently of the packed elimination routines.

use pecos_quantum::F2Matrix;

#[test]
#[should_panic(expected = "missing right-hand side")]
fn missing_rhs_is_rejected_even_without_equations() {
    let _ = F2Matrix::zeros(0, 0).solve_augmented();
}

#[test]
fn empty_and_unique_solutions_keep_the_variable_width() {
    assert_eq!(
        F2Matrix::zeros(0, 4).solve_augmented(),
        Some((vec![0; 3], F2Matrix::identity(3)))
    );
    assert_eq!(
        F2Matrix::zeros(2, 1).solve_augmented(),
        Some((vec![], F2Matrix::zeros(0, 0)))
    );
    assert_eq!(
        F2Matrix::from_rows(vec![vec![1, 1]]).solve_augmented(),
        Some((vec![1], F2Matrix::zeros(0, 1)))
    );
    assert!(F2Matrix::identity(1).solve_augmented().is_none());
}

#[test]
fn rhs_and_free_columns_across_words() {
    for n in [63, 64, 65, 66, 127, 128, 129, 130] {
        // Free columns 0 and n-2. The first pivot requires a swap.
        // The last equation repeats x[n-1] = 1.
        let mut system = F2Matrix::zeros(n - 1, n + 1);
        for i in 1..n - 2 {
            system.set(i, i, 1);
        }
        for i in [0, n - 2] {
            system.set(i, n - 1, 1);
            system.set(i, n, 1);
        }
        system.set(1, n - 2, 1);
        system.set(1, n - 1, 1);

        let mut point = vec![0; n];
        point[1] = 1;
        point[n - 1] = 1;
        let mut directions = F2Matrix::zeros(2, n);
        directions.set(0, 0, 1);
        directions.set(1, 1, 1);
        directions.set(1, n - 2, 1);
        assert_eq!(
            system.clone().solve_augmented(),
            Some((point, directions)),
            "n={n}"
        );

        // Change just the repeated RHS. The contradiction emerges on reduction.
        system.set(n - 2, n, 0);
        assert!(system.solve_augmented().is_none(), "n={n}");
    }
}

#[test]
fn direction_preserves_pivot_coordinates_across_words() {
    // x[pivot] + x[pivot + 1] = 0. The last direction sets both bits.
    for pivot in [63, 64, 127, 128] {
        let n = pivot + 2;
        let mut system = F2Matrix::zeros(1, n + 1);
        system.set(0, pivot, 1);
        system.set(0, pivot + 1, 1);

        let mut expected = F2Matrix::zeros(n - 1, n);
        for i in 0..n - 1 {
            expected.set(i, i, 1);
        }
        expected.set(pivot, pivot + 1, 1);
        assert_eq!(
            system.solve_augmented(),
            Some((vec![0; n], expected)),
            "pivot={pivot}"
        );
    }
}

#[test]
fn small_systems_generate_exactly_the_solutions() {
    for m in 0..=3 {
        for n in 0..=4 {
            let width = n + 1;
            for bits in 0..1_u16 << (m * width) {
                let mut system = F2Matrix::zeros(m, width);
                for i in 0..m {
                    for j in 0..width {
                        system.set(i, j, u8::from(bits & (1 << (i * width + j)) != 0));
                    }
                }
                // Test each assignment directly. Appending a one to x
                // makes the parity of [A | b] · [x | 1] zero iff Ax = b.
                let solutions: Vec<_> = (0..1_u16 << n)
                    .filter(|&x| {
                        (0..m).all(|i| {
                            ((bits >> (i * width)) & (x | (1 << n)))
                                .count_ones()
                                .is_multiple_of(2)
                        })
                    })
                    .collect();
                let case = format_args!("m={m}, n={n}, bits={bits:#b}");
                let Some((point, directions)) = system.solve_augmented() else {
                    assert!(solutions.is_empty(), "{case}");
                    continue;
                };
                assert_eq!(directions.num_cols(), n, "{case}");
                let encode = |row: &[u8]| {
                    assert_eq!(row.len(), n, "{case}, row={row:?}");
                    let mut value = 0_u16;
                    for (j, &bit) in row.iter().enumerate() {
                        assert!(bit <= 1, "{case}, row={row:?}, col={j}");
                        value |= u16::from(bit) << j;
                    }
                    value
                };
                let mut span = vec![encode(&point)];
                let rows = directions.rows();
                let mut prev = None;
                for (i, row) in rows.iter().enumerate() {
                    let delta = encode(row);
                    let free = row
                        .iter()
                        .rposition(|&v| v == 1)
                        .unwrap_or_else(|| panic!("zero direction {i}, {case}"));
                    assert!(
                        prev.is_none_or(|j| j < free),
                        "{case}, direction={i}, prev={prev:?}, free={free}"
                    );
                    prev = Some(free);
                    assert_eq!(point[free], 0, "{case}, free={free}");
                    for (k, other) in rows.iter().enumerate() {
                        assert_eq!(
                            other[free],
                            u8::from(i == k),
                            "{case}, direction={k}, free={free}"
                        );
                    }
                    for k in 0..span.len() {
                        span.push(span[k] ^ delta);
                    }
                }
                // Keep duplicates so dependent directions also fail.
                span.sort_unstable();
                assert_eq!(span, solutions, "{case}");
            }
        }
    }
}
