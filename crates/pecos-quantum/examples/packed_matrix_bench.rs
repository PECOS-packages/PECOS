// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.

//! Compare the public packed matrix operations across revisions. See the crate README.
use pecos_quantum::F2Matrix;
use std::hint::black_box;
use std::time::{Duration, Instant};

fn matrix(rows: usize, cols: usize, sparse: bool, seed: &mut u64) -> F2Matrix {
    let mut a = F2Matrix::zeros(rows, cols);
    let mask = if sparse { 63 } else { 1 };
    for i in 0..rows {
        for j in 0..cols {
            // Deterministic xorshift64 stream, with density 1/64 or 1/2.
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            if *seed & mask == 0 {
                a.set(i, j, 1);
            }
        }
    }
    a
}

fn median_ns(run: impl Fn() -> F2Matrix) -> f64 {
    let batch = |iterations| {
        let start = Instant::now();
        for _ in 0..iterations {
            drop(black_box(run()));
        }
        start.elapsed()
    };
    // Warm up and batch small operations to reduce timer noise.
    let mut iterations = 1_u32;
    while batch(iterations) < Duration::from_millis(2) {
        iterations *= 2;
    }
    let mut times = [Duration::ZERO; 7];
    for time in &mut times {
        *time = batch(iterations);
    }
    times.sort_unstable();
    times[times.len() / 2].as_secs_f64() * 1e9 / f64::from(iterations)
}

fn main() {
    let mut seed = std::env::args()
        .nth(1)
        .map_or(42, |s| s.parse().expect("expected a u64 seed"));
    assert_ne!(seed, 0, "xorshift requires a nonzero seed");
    println!("operation,density,shape,median_ns");
    for sparse in [false, true] {
        let density = if sparse { "sparse" } else { "dense" };
        for (m, n) in [
            (8, 8),
            (64, 64),
            (65, 65),
            (256, 256),
            (1024, 1024),
            (8, 2048),
            (2048, 8),
            (128, 1024),
            (1024, 128),
            (32_768, 1024),
            (65_536, 512),
            (524_288, 8),
        ] {
            let a = matrix(m, n, sparse, &mut seed);
            let ns = median_ns(|| black_box(&a).transpose());
            println!("transpose,{density},{m}x{n},{ns:.3}");
        }
        for (m, n, p) in [
            (8, 8, 8),
            (64, 64, 64),
            (65, 65, 65),
            (128, 128, 128),
            (256, 256, 256),
            (8, 1024, 1024),
            (1024, 1024, 8),
            (16, 4096, 16),
            (128, 65, 256),
            (64, 1024, 64),
            (8, 32_768, 1024),
            (8, 65_536, 512),
            (1, 524_288, 8),
        ] {
            let a = matrix(m, n, sparse, &mut seed);
            let b = matrix(n, p, sparse, &mut seed);
            let ns = median_ns(|| black_box(&a).mul(black_box(&b)));
            println!("multiply,{density},{m}x{n}x{p},{ns:.3}");
        }
    }

    // Keep the random stream above identical across benchmark revisions.
    for n in [1024, 2048, 4096] {
        let a = F2Matrix::from_rows(vec![vec![1; n]; n]);
        let ns = median_ns(|| black_box(&a).transpose());
        println!("transpose,ones,{n}x{n},{ns:.3}");
    }
    for x in [0, 1] {
        for y in [0, 1] {
            let a = F2Matrix::from_rows(vec![vec![x]]);
            let b = F2Matrix::from_rows(vec![vec![y]]);
            let ns = median_ns(|| black_box(&a).mul(black_box(&b)));
            println!("multiply,bits-{x}{y},1x1x1,{ns:.3}");
        }
    }

    let n = 65_536;
    let wide = F2Matrix::zeros(0, n);
    let tall = F2Matrix::zeros(n, 0);
    let empty = F2Matrix::zeros(0, 0);
    let ns = median_ns(|| black_box(&wide).transpose());
    println!("transpose,empty,0x{n},{ns:.3}");
    let ns = median_ns(|| black_box(&empty).mul(black_box(&wide)));
    println!("multiply,empty,0x0x{n},{ns:.3}");
    let ns = median_ns(|| black_box(&tall).mul(black_box(&empty)));
    println!("multiply,empty,{n}x0x0,{ns:.3}");

    // Narrow products spend most of their time in long dot products.
    for n in [2048, 4096] {
        let a = matrix(n, n, false, &mut seed);
        for p in [2, 3] {
            let b = matrix(n, p, false, &mut seed);
            let ns = median_ns(|| black_box(&a).mul(black_box(&b)));
            println!("multiply,dense,{n}x{n}x{p},{ns:.3}");
        }
    }
}
