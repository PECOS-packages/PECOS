// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.

//! Public API checks for binary row reduction and right-kernel extraction.

use pecos_quantum::F2Matrix;

#[test]
fn kernel_handles_empty_axes() {
    assert_eq!(F2Matrix::zeros(0, 0).kernel(), Vec::<Vec<u8>>::new());
    assert_eq!(F2Matrix::zeros(3, 0).kernel(), Vec::<Vec<u8>>::new());
    assert_eq!(F2Matrix::zeros(0, 3).kernel(), F2Matrix::identity(3).rows());
}

#[test]
fn kernel_preserves_pivot_order_across_word_boundaries() {
    for m in [62, 63, 64, 65, 126, 127, 128, 129] {
        // Each of the first m coordinates equals one of the last two.
        // The basis has pivots at 0 and 1, opposite to lexicographic order.
        let mut a = F2Matrix::zeros(m, m + 2);
        let mut expected = vec![vec![0; m + 2]; 2];
        for i in 0..m {
            a.set(i, i, 1);
            a.set(i, m + i % 2, 1);
            expected[i % 2][i] = 1;
        }
        expected[0][m] = 1;
        expected[1][m + 1] = 1;
        assert_eq!(a.kernel(), expected, "matrix with {m} rows");
    }
}

#[test]
fn small_kernels_span_exactly_the_solutions() {
    // Exhaust all matrices through 3 x 3. Enumerate solutions directly from
    // the input bits, without calling matrix multiplication or elimination.
    for m in 0..=3 {
        for n in 0..=3 {
            for bits in 0..1_u16 << (m * n) {
                let mut a = F2Matrix::zeros(m, n);
                for i in 0..m {
                    for j in 0..n {
                        a.set(i, j, u8::from(bits & (1 << (i * n + j)) != 0));
                    }
                }
                let solutions: Vec<u16> = (0..1_u16 << n)
                    .filter(|&v| {
                        (0..m).all(|i| ((bits >> (i * n)) & v).count_ones().is_multiple_of(2))
                    })
                    .collect();
                let mut span = vec![0_u16];
                for row in a.kernel() {
                    assert_eq!(row.len(), n);
                    let mut v = 0_u16;
                    for (j, bit) in row.into_iter().enumerate() {
                        assert!(bit <= 1);
                        v |= u16::from(bit) << j;
                    }
                    for i in 0..span.len() {
                        span.push(span[i] ^ v);
                    }
                }
                // Keeping duplicates also catches a dependent or zero vector.
                span.sort_unstable();
                assert_eq!(span, solutions, "{m}x{n} matrix with bits {bits:#b}");
            }
        }
    }
}

#[test]
fn row_reduction_swaps_rows_and_clears_pivots_across_words() {
    let mut a = F2Matrix::zeros(3, 129);
    for (row, col) in [(0, 64), (0, 128), (1, 0), (1, 64), (2, 0), (2, 128)] {
        a.set(row, col, 1);
    }
    // The third row is the sum of the first two. The first pivot requires a
    // swap and the second must be cleared both above and below its row.
    let (reduced, pivots) = a.row_reduce();
    assert_eq!(pivots, [0, 64]);
    let mut expected = F2Matrix::zeros(3, 129);
    expected.set(0, 0, 1);
    expected.set(0, 128, 1);
    expected.set(1, 64, 1);
    expected.set(1, 128, 1);
    assert_eq!(reduced, expected);
}
