// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Existence of a complete family of runs. The recursion is a Verus
//! harness only. It is verified inductively and never run in production.
use super::*;

verus! {

// Begin a new ghost history at the same signed tableau. Supply the
// selected words without altering the incoming registers.
fn replay(sim: &Machine, words: Vec<u32>) -> (out: Machine)
    requires sim.ready(),
    ensures
        out.ready(), out.model() == sim.model(), out.num_qubits == sim.num_qubits,
        out.history@.len() == 1, out.choices@ == words@,
{
    let mut a = Machine {
        history: sim.history,
        eighths: sim.eighths,
        choices: words,
        num_qubits: sim.num_qubits,
        words_per_col: sim.words_per_col,
        stab_row_x: sim.stab_row_x.clone(),
        stab_row_z: sim.stab_row_z.clone(),
        stab_col_x: sim.stab_col_x.clone(),
        stab_col_z: sim.stab_col_z.clone(),
        stab_signs_minus: sim.stab_signs_minus.clone(),
        stab_signs_i: sim.stab_signs_i.clone(),
        destab_row_x: sim.destab_row_x.clone(),
        destab_row_z: sim.destab_row_z.clone(),
        destab_col_x: sim.destab_col_x.clone(),
        destab_col_z: sim.destab_col_z.clone(),
        destab_signs_minus: sim.destab_signs_minus.clone(),
        destab_signs_i: sim.destab_signs_i.clone(),
        scratch_pivot_x: sim.scratch_pivot_x.clone(),
        scratch_pivot_z: sim.scratch_pivot_z.clone(),
        scratch_row: sim.scratch_row.clone(),
    };
    proof {
        a.history@ = seq![a.frame(Effect::Start)];
        assert(a.model() == sim.model());
    }
    a
}

spec fn covers(c: Program, n: int, f: Ket, prefix: Bits, k: int, runs: Runs) -> bool {
    forall|t: Bits| t.len() == k ==> recorded(c, n, f, prefix+t, #[trigger] runs(t))
}

proof fn merge(c: Program, n: int, f: Ket, prefix: Bits, k: int, left: Runs, right: Runs) -> (r: Runs)
    requires
        k > 0, covers(c, n, f, prefix.push(false), k-1, left),
        covers(c, n, f, prefix.push(true), k-1, right),
    ensures covers(c, n, f, prefix, k, r),
{
    let r = |t: Bits| if t[0] { right(t.skip(1)) } else { left(t.skip(1)) };
    assert forall|t: Bits| t.len() == k implies recorded(c, n, f, prefix+t, #[trigger] r(t)) by {
        let u = t.skip(1);
        assert(prefix+t =~= prefix.push(t[0])+u);
        if t[0] {
            assert(recorded(c, n, f, prefix.push(true)+u, right(u)));
        } else {
            assert(recorded(c, n, f, prefix.push(false)+u, left(u)));
        }
    }
    r
}

// Choose the actual extracted executor once, before selecting the tape.
enum Source<'a> {
    Fixed(&'a [commands::Command]),
    Adaptive(&'a [commands::Step], usize),
    Deferred(&'a [commands::Step], usize),
}

spec fn program(src: Source) -> Program {
    match src {
        Source::Fixed(c) => Program::Fixed(c@),
        Source::Adaptive(p, width) | Source::Deferred(p, width) => Program::Adaptive(p@, width as nat),
    }
}

spec fn admissible(c: Program, n: int) -> bool {
    match c {
        Program::Fixed(q) => commands::validated(q) && commands::supported(q) && commands::fits(q, n),
        Program::Adaptive(p, width) => commands::shapes(p) && adaptive::accepted(p, width as int, n),
    }
}

fn leaf(mut a: Machine, src: &Source, Ghost(f): Ghost<Ket>) -> (out: Ghost<Outcome>)
    requires a.ready(), represents(a.model(), f), admissible(program(*src), a.num_qubits as int),
    ensures recorded(program(*src), a.num_qubits as int, f, bits(a.choices@), out@),
{
    match src {
        Source::Fixed(q) => {
            let ghost offset = a.history@.len() as int;
            let m = end_to_end::run(&mut a, q);
            Ghost(Outcome::Fixed(Run { frames: a.history@, offset, results: m.unwrap()@ }))
        },
        Source::Adaptive(p, width) => {
            let m = adaptive::run_plan(&mut a, p, *width, Ghost(f));
            Ghost(Outcome::Adaptive(a, m.unwrap()))
        },
        Source::Deferred(p, width) => {
            let m = adaptive::deferred::run_deferred_plan(&mut a, p, *width, Ghost(f));
            Ghost(Outcome::Adaptive(a, m.unwrap()))
        },
    }
}

fn construct(sim: &Machine, src: &Source, Ghost(f): Ghost<Ket>,
    mut words: Vec<u32>, k: usize) -> (r: Ghost<Runs>)
    requires
        sim.ready(), represents(sim.model(), f),
        admissible(program(*src), sim.num_qubits as int),
        words.len()+k <= usize::MAX,
    ensures covers(program(*src), sim.num_qubits as int, f, bits(words@), k as int, r@),
    decreases k,
{
    let ghost p = bits(words@);
    let ghost n = sim.num_qubits as int;
    if k == 0 {
        let a = replay(sim, words);
        let leaf_result = leaf(a, src, Ghost(f));
        let ghost outcome = leaf_result@;
        proof {
            assert(recorded(program(*src), n, f, p, outcome));
            assert forall|t: Bits| t.len() == 0 implies recorded(program(*src), n, f, #[trigger] (p+t), outcome) by {
                assert(p+t =~= p);
            }
        }
        Ghost(|_: Bits| outcome)
    } else {
        let mut other = words.clone();
        words.push(0);
        other.push(0x8000_0000);
        proof {
            assert(!high(0) && high(0x8000_0000)) by (compute);
            assert(bits(words@) =~= p.push(false));
            assert(bits(other@) =~= p.push(true));
        }
        let left = construct(sim, src, Ghost(f), words, k-1);
        let right = construct(sim, src, Ghost(f), other, k-1);
        let ghost r;
        proof {
            r = merge(program(*src), n, f, p, k as int, left@, right@);
        }
        Ghost(r)
    }
}
// No family-of-executions premise. For every admissible input ket,
// the executor supplies a witness for every public event at once.
fn complete(sim: &Machine, src: &Source, Ghost(f): Ghost<Ket>, k: usize)
    -> (runs: Ghost<Runs>)
    requires
        sim.ready(), represents(sim.model(), f),
        admissible(program(*src), sim.num_qubits as int),
        k >= budget(script(program(*src))),
    ensures
        experiment(program(*src), sim.num_qubits as int, f, k as int, runs@),
        forall|event: Event| #[trigger] agrees(program(*src), sim.num_qubits as int, f, k as int, runs@, event),
{
    let r = construct(sim, src, Ghost(f), Vec::new(), k);
    proof {
        let n = sim.num_qubits as int;
        let p = bits(seq![]);
        assert forall|t: Bits| t.len() == k implies recorded(program(*src), n, f, t, #[trigger] r@(t)) by {
            assert(p+t =~= t);
        }
        assert(experiment(program(*src), n, f, k as int, r@));
        assert forall|event: Event| #[trigger] agrees(program(*src), n, f, k as int, r@, event) by {
            joint_law(program(*src), n, f, k as int, r@, event);
        }
    }
    r
}

} // verus!
