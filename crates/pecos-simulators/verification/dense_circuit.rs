// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Specialize the Clifford circuit caller to the checked dual-layout kernels.
use super::*;

#[path = "dense_plan.rs"]
mod plan;
use plan::actions;

verus! {

type Pair = (QubitId, QubitId);

spec fn sites_ok(q: Seq<QubitId>, n: int) -> bool {
    forall|i: int| 0 <= i < q.len() ==> #[trigger] q[i].0 < n
}

// The proof only needs distinct operands within each pair. Public
// validation also rejects repeated qubits across different pairs.
spec fn pairs_ok(p: Seq<Pair>, n: int) -> bool {
    forall|i: int| 0 <= i < p.len() ==> {
        let a = #[trigger] p[i];
        a.0.0 < n && a.1.0 < n && a.0.0 != a.1.0
    }
}

// The adapter checks the sign test and its call site against the
// production sources. Uniformity of the word is a separate assumption.
spec fn high(word: u32) -> bool { (word & 0x8000_0000u32) != 0 }

fn draw(word: u32) -> (b: bool)
    ensures b == high(word),
{
    assert(((word as i32) < 0) == ((word & 0x8000_0000u32) != 0)) by (bit_vector);
    (#[verifier::truncate] (word as i32)) < 0
}

spec fn follows(before: Seq<u32>, after: Seq<u32>, m: MeasurementResult) -> bool {
    if m.is_deterministic {
        after == before
    } else if before.len() == 0 {
        !m.outcome && after == before
    } else {
        m.outcome == high(before.last()) && after == before.drop_last()
    }
}

spec fn sampled(before: Seq<u32>, after: Seq<u32>, ms: Seq<MeasurementResult>) -> bool
    decreases ms.len(),
{
    if ms.len() == 0 { before == after } else {
        exists|prefix: Seq<u32>| #[trigger] follows(prefix, after, ms.last())
            && sampled(before, prefix, ms.drop_last())
    }
}

#[derive(Clone, Copy)]
struct MeasurementResult {
    outcome: bool,
    is_deterministic: bool,
}

// Each entry records the actual signed state *after* a primitive.
// Composed gates may span several entries. A CX pass has one entry
// because the two physical passes temporarily break pairing.
enum Effect {
    Start,
    Unitary(Gate),
    Cx(Seq<Pair>),
    Read(int, MeasurementResult),
}

struct Frame {
    // Remaining RNG words, for composing draws across method boundaries.
    tape: Seq<u32>,
    a: State,
    r: Rows,
    d: Rows,
    effect: Effect,
}

spec fn read(a: State, b: State, q: int, m: MeasurementResult) -> bool {
    let mask = column(a.d.x, a.n, q);
    &&& 0 <= q < a.n
    &&& m.is_deterministic == clear(column(a.s.x, a.n, q))
    &&& if m.is_deterministic {
        &&& b == a
        &&& support(tableau(a), mask, a.n) == target(a.n, q)
        &&& product(a.n, mask, a.s.minus, a.s.imag, a.s.x, a.s.z, width(a.n)).phase
            == if m.outcome { 2int } else { 0int }
    } else {
        random_branch(a, b, q, m.outcome)
    }
}

spec fn transition(a: State, f: Frame) -> bool {
    &&& a.n == f.a.n
    &&& valid_dual(f.a, f.r, f.d)
    &&& match f.effect {
        Effect::Start => false,
        Effect::Unitary(g) => legal(g, a.n) && result(g, a, f.a, f.r, f.d),
        Effect::Cx(ps) => batch::in_range(ps, a.n) &&
            batch::paired_run(a, f.a, f.r, f.d, ps, ps.len() as int),
        Effect::Read(q, m) => read(a, f.a, q, m),
    }
}

spec fn linked(prev: Frame, next: Frame) -> bool {
    match next.effect {
        Effect::Read(_, m) => follows(prev.tape, next.tape, m),
        _ => prev.tape == next.tape,
    }
}

spec fn chain(h: Seq<Frame>) -> bool {
    &&& h.len() > 0
    &&& h[0].effect is Start
    &&& valid_dual(h[0].a, h[0].r, h[0].d)
    &&& forall|i: int| 1 <= i < h.len() ==> #[trigger] transition(h[i-1].a, h[i])
    &&& forall|i: int| 1 <= i < h.len() ==> #[trigger] linked(h[i-1], h[i])
}

proof fn append(h: Seq<Frame>, f: Frame)
    requires chain(h), transition(h.last().a, f), linked(h.last(), f),
    ensures chain(h.push(f)), h.is_prefix_of(h.push(f)), actions(h.push(f)) == actions(h).push(f.effect),
{
    plan::push(h, f);
    let t = h.push(f);
    assert forall|i: int| 1 <= i < t.len() implies #[trigger] linked(t[i-1], t[i]) by {
        if i < h.len() { assert(linked(h[i-1], h[i])); }
    }
    assert forall|i: int| 1 <= i < t.len() implies #[trigger] transition(t[i-1].a, t[i]) by {
        if i < h.len() { assert(transition(h[i-1].a, h[i])); }
    }
}

// Specialization of DenseStab with a common width for rows and
// columns. Field selection in the generic backend remains trusted.
struct Machine {
    history: Ghost<Seq<Frame>>,
    // Count the scalar requested by the trait even though DenseStab
    // has no observable global phase. One unit is pi/4 per target.
    eighths: Ghost<int>,
    choices: Vec<u32>,
    num_qubits: usize,
    words_per_col: usize,
    stab_row_x: Vec<u64>,
    stab_row_z: Vec<u64>,
    stab_col_x: Vec<u64>,
    stab_col_z: Vec<u64>,
    stab_signs_minus: Vec<u64>,
    stab_signs_i: Vec<u64>,
    destab_row_x: Vec<u64>,
    destab_row_z: Vec<u64>,
    destab_col_x: Vec<u64>,
    destab_col_z: Vec<u64>,
    destab_signs_minus: Vec<u64>,
    destab_signs_i: Vec<u64>,
    scratch_pivot_x: Vec<usize>,
    scratch_pivot_z: Vec<usize>,
    scratch_row: Vec<u64>,
}

impl Machine {
    spec fn model(&self) -> State {
        state(self.num_qubits as int,
            planes_of(self.stab_col_x@, self.stab_col_z@, self.stab_signs_minus@, self.stab_signs_i@),
            planes_of(self.destab_col_x@, self.destab_col_z@, self.destab_signs_minus@, self.destab_signs_i@))
    }

    spec fn stabs(&self) -> Rows { rows(self.stab_row_x@, self.stab_row_z@) }
    spec fn duals(&self) -> Rows { rows(self.destab_row_x@, self.destab_row_z@) }

    spec fn frame(&self, effect: Effect) -> Frame {
        Frame { tape: self.choices@, a: self.model(), r: self.stabs(), d: self.duals(), effect }
    }

    spec fn ready(&self) -> bool {
        &&& chain(self.history@)
        &&& self.history@.last().a == self.model()
        &&& self.history@.last().tape == self.choices@
        &&& self.history@.last().r == self.stabs()
        &&& self.history@.last().d == self.duals()
        &&& self.words_per_col == width(self.num_qubits as int)
        &&& self.scratch_row.len() == self.words_per_col
        &&& valid_dual(self.model(), self.stabs(), self.duals())
    }

    // The allocator supplies only storage, no logical assumptions on
    // the contents of the register, scratch space, or ghost history.
    spec fn buffers(&self) -> bool {
        let n = self.num_qubits as int;
        let w = self.words_per_col as int;
        &&& 0 < n && w == width(n)
        &&& self.scratch_row.len() == w
        &&& self.stab_row_x.len() == self.stab_row_z.len() == n*w
        &&& self.stab_col_x.len() == self.stab_col_z.len() == n*w
        &&& self.destab_row_x.len() == self.destab_row_z.len() == n*w
        &&& self.destab_col_x.len() == self.destab_col_z.len() == n*w
        &&& self.stab_signs_minus.len() == self.stab_signs_i.len() == w
        &&& self.destab_signs_minus.len() == self.destab_signs_i.len() == w
    }

    fn reset(&mut self)
        requires old(self).buffers(),
        ensures
            final(self).ready(), final(self).num_qubits == old(self).num_qubits,
            initial::initial(final(self).model(), final(self).stabs(), final(self).duals()),
            final(self).history@.len() == 1,
            final(self).choices@ == old(self).choices@,
    {
        initial::reset(self.num_qubits, self.words_per_col,
            &mut self.stab_row_x, &mut self.stab_row_z, &mut self.stab_col_x,
            &mut self.stab_col_z, &mut self.stab_signs_minus, &mut self.stab_signs_i,
            &mut self.destab_row_x, &mut self.destab_row_z, &mut self.destab_col_x,
            &mut self.destab_col_z, &mut self.destab_signs_minus, &mut self.destab_signs_i);
        proof {
            self.history@ = seq![self.frame(Effect::Start)];
            self.eighths@ = 0;
        }
    }

    fn track_phase(&mut self, units: i8, qubits: &[QubitId]) -> (out: &mut Self)
        requires old(self).ready(), sites_ok(qubits@, old(self).num_qubits as int),
        ensures
            preserves(*old(self), *out), *final(self) == *final(out),
            out.history@ == old(self).history@,
            out.eighths@ == old(self).eighths@ + units * qubits.len(),
    {
        proof { self.eighths@ = self.eighths@ + units * qubits.len(); }
        self
    }

    fn h(&mut self, qubits: &[QubitId]) -> (out: &mut Self)
        requires old(self).ready(), sites_ok(qubits@, old(self).num_qubits as int),
        ensures
            preserves(*old(self), *out),
            out.history@.len() == old(self).history@.len() + 1,
            out.choices@ == old(self).choices@,
            out.eighths@ == old(self).eighths@ + unitary::turns::h() * qubits.len(),
            actions(out.history@) == plan::h(actions(old(self).history@), qubits@),
            result(Gate::H(qubits@), old(self).model(), out.model(), out.stabs(), out.duals()),
            *final(self) == *final(out),
    {
        check_both_h(self.num_qubits, qubits,
            &mut self.stab_row_x, &mut self.stab_row_z, &mut self.stab_col_x,
            &mut self.stab_col_z, &mut self.stab_signs_minus, &mut self.stab_signs_i,
            &mut self.destab_row_x, &mut self.destab_row_z, &mut self.destab_col_x,
            &mut self.destab_col_z, &mut self.destab_signs_minus, &mut self.destab_signs_i);
        proof {
            let f = self.frame(Effect::Unitary(Gate::H(qubits@)));
            append(self.history@, f);
            self.history@ = self.history@.push(f);
        }
        self
    }
}

spec fn preserves(a: Machine, b: Machine) -> bool {
    b.ready() && a.num_qubits == b.num_qubits && a.history@.is_prefix_of(b.history@)
}

impl Machine {
    fn cx(&mut self, pairs: &[Pair]) -> (out: &mut Self)
        requires old(self).ready(), pairs_ok(pairs@, old(self).num_qubits as int),
        ensures
            preserves(*old(self), *out), *final(self) == *final(out),
            out.choices@ == old(self).choices@,
            out.eighths@ == old(self).eighths@ + unitary::turns::cx() * pairs.len(),
            actions(out.history@) == plan::cx(actions(old(self).history@), pairs@),
            batch::paired_run(old(self).model(), out.model(), out.stabs(), out.duals(),
                pairs@, pairs@.len() as int),
    {
        proof {
            let n = self.num_qubits as int;
            assert forall|j: int| 0 <= j < pairs@.len() implies
                #[trigger] legal(batch::gate(pairs@, j), n) by { let p = pairs@[j]; }
        }
        batch::check_batch(self.num_qubits, self.words_per_col, pairs,
            &mut self.stab_row_x, &mut self.stab_row_z, &mut self.stab_col_x,
            &mut self.stab_col_z, &self.stab_signs_minus, &self.stab_signs_i,
            &mut self.destab_row_x, &mut self.destab_row_z, &mut self.destab_col_x,
            &mut self.destab_col_z, &self.destab_signs_minus, &self.destab_signs_i);
        proof {
            let f = self.frame(Effect::Cx(pairs@));
            append(self.history@, f);
            self.history@ = self.history@.push(f);
        }
        self
    }

    fn apply_phase(&mut self, q: usize, t: usize, op: Kind)
        requires
            old(self).ready(), operands(op, q as int, t as int, old(self).num_qubits as int),
        ensures
            preserves(*old(self), *final(self)),
            final(self).eighths@ == old(self).eighths@,
            final(self).choices@ == old(self).choices@,
            actions(final(self).history@) == actions(old(self).history@).push(
                Effect::Unitary(gate(op, q as int, t as int))),
            result(gate(op, q as int, t as int), old(self).model(),
                final(self).model(), final(self).stabs(), final(self).duals()),
    {
        unsafe {
            phase_kernel::both(self.num_qubits, self.words_per_col, q, t, op,
                &mut self.stab_row_x, &mut self.stab_row_z, &mut self.stab_col_x,
                &mut self.stab_col_z, &mut self.stab_signs_minus, &mut self.stab_signs_i,
                &mut self.destab_row_x, &mut self.destab_row_z, &mut self.destab_col_x,
                &mut self.destab_col_z, &mut self.destab_signs_minus, &mut self.destab_signs_i);
        }
        proof {
            let f = self.frame(Effect::Unitary(gate(op, q as int, t as int)));
            append(self.history@, f);
            self.history@ = self.history@.push(f);
        }
    }

    fn apply_single(&mut self, qubits: &[QubitId], op: Kind) -> (out: &mut Self)
        requires old(self).ready(), sites_ok(qubits@, old(self).num_qubits as int), !(op is Cz),
        ensures
            preserves(*old(self), *out), *final(self) == *final(out),
            out.eighths@ == old(self).eighths@,
            out.choices@ == old(self).choices@,
            actions(out.history@) == plan::single(actions(old(self).history@), qubits@, op),
    {
        assert(actions(self.history@) =~= plan::single(actions(old(self).history@), qubits@.take(0), op));
        for j in 0..qubits.len()
            invariant
                self.eighths@ == old(self).eighths@,
                self.choices@ == old(self).choices@,
                actions(self.history@) == plan::single(actions(old(self).history@), qubits@.take(j as int), op),
                j <= qubits.len(), !(op is Cz), preserves(*old(self), *self),
                sites_ok(qubits@, self.num_qubits as int),
        {
            let q = qubits[j].0;
            self.apply_phase(q, q, op);
            assert(actions(self.history@) =~= plan::single(actions(old(self).history@), qubits@.take(j+1), op));
        }
        assert(qubits@.take(qubits.len() as int) =~= qubits@);
        self
    }

    fn cz(&mut self, pairs: &[Pair]) -> (out: &mut Self)
        requires old(self).ready(), pairs_ok(pairs@, old(self).num_qubits as int),
        ensures
            preserves(*old(self), *out), *final(self) == *final(out),
            out.eighths@ == old(self).eighths@ + unitary::turns::cz() * pairs.len(),
            actions(out.history@) == plan::cz(actions(old(self).history@), pairs@),
    {
        assert(actions(self.history@) =~= plan::cz(actions(old(self).history@), pairs@.take(0)));
        for j in 0..pairs.len()
            invariant
                self.eighths@ == old(self).eighths@,
                actions(self.history@) == plan::cz(actions(old(self).history@), pairs@.take(j as int)),
                j <= pairs.len(), preserves(*old(self), *self), pairs_ok(pairs@, self.num_qubits as int),
        {
            let (a, b) = pairs[j];
            self.apply_phase(a.0, b.0, Kind::Cz);
            assert(actions(self.history@) =~= plan::cz(actions(old(self).history@), pairs@.take(j+1)));
        }
        assert(pairs@.take(pairs.len() as int) =~= pairs@);
        self
    }

    // The fixed-mask dispatch can update scratch, but never consumes a word
    // or changes the logical state. Share this proof with framed reads.
    fn deterministic_meas(&mut self, q: usize) -> (m: Option<MeasurementResult>)
        requires old(self).ready(), q < old(self).num_qubits,
        ensures
            final(self).ready(), final(self).num_qubits == old(self).num_qubits,
            final(self).model() == old(self).model(),
            final(self).history@ == old(self).history@,
            final(self).choices@ == old(self).choices@,
            final(self).eighths@ == old(self).eighths@,
            m.is_some() == clear(column(old(self).model().s.x, old(self).model().n, q as int)),
            m.is_some() ==> read(old(self).model(), final(self).model(), q as int, m.unwrap()),
    {
        let n = self.num_qubits;
        let w = self.words_per_col;
        proof { layout(n, w, q, self.stab_col_x.len()); }
        let selected = mz_scan::fixed_mask(&self.stab_col_x, &self.destab_col_x, w, q);
        if let Some(selected) = selected {
            proof { usable(self.model(), q as int); }
            production::clear_row(&mut self.scratch_row, 0, w);
            proof { assert(self.scratch_row@ =~= Seq::new(w as nat, |_: int| 0u64)); }
            let outcome = check_layouts(Ghost(tableau(self.model())), q, n, selected,
                &self.stab_signs_minus, &self.stab_signs_i,
                &self.stab_col_x, &self.stab_col_z, &self.stab_row_x, &self.stab_row_z,
                &mut self.scratch_row);
            proof {
                let a = old(self).model();
                assert(selected@ == column(a.d.x, a.n, q as int));
                assert(read(a, self.model(), q as int, MeasurementResult { outcome, is_deterministic: true }));
            }
            Some(MeasurementResult { outcome, is_deterministic: true })
        } else {
            None
        }
    }

    // Supply an arbitrary finite tape of RNG words in reverse order.
    // The empty-tape fallback only models a forced false choice.
    fn measure(&mut self, q: usize) -> (m: MeasurementResult)
        requires old(self).ready(), q < old(self).num_qubits,
        ensures
            preserves(*old(self), *final(self)),
            actions(final(self).history@) == actions(old(self).history@).push(Effect::Read(q as int, m)),
            final(self).history@ == old(self).history@.push(final(self).frame(Effect::Read(q as int, m))),
            read(old(self).model(), final(self).model(), q as int, m),
            follows(old(self).choices@, final(self).choices@, m),
    {
        let n = self.num_qubits;
        let w = self.words_per_col;
        let selected = self.deterministic_meas(q);
        let ghost fixed = selected.is_some();
        let m = if let Some(result) = selected {
            result
        } else {
            let outcome = match self.choices.pop() { Some(word) => draw(word), None => false };
            let repeat = check_measurement(n, w, q, outcome,
                &mut self.stab_col_x, &mut self.stab_col_z, &mut self.stab_signs_minus, &mut self.stab_signs_i,
                &mut self.destab_col_x, &mut self.destab_col_z, &mut self.destab_signs_minus, &mut self.destab_signs_i,
                &mut self.stab_row_x, &mut self.stab_row_z, &mut self.destab_row_x, &mut self.destab_row_z,
                &mut self.scratch_pivot_x, &mut self.scratch_pivot_z, &mut self.scratch_row);
            assert(repeat == Some(outcome));
            MeasurementResult { outcome, is_deterministic: false }
        };
        proof {
            assert(valid_dual(self.model(), self.stabs(), self.duals()));
            assert(self.scratch_row.len() == w);
            assert(fixed == clear(column(old(self).model().s.x, n as int, q as int)));
            assert(read(old(self).model(), self.model(), q as int, m));
            let f = self.frame(Effect::Read(q as int, m));
            append(self.history@, f);
            self.history@ = self.history@.push(f);
        }
        m
    }

    fn mz(&mut self, qubits: &[QubitId]) -> (results: Vec<MeasurementResult>)
        requires old(self).ready(), sites_ok(qubits@, old(self).num_qubits as int),
        ensures
            preserves(*old(self), *final(self)), results.len() == qubits.len(),
            actions(final(self).history@) == plan::mz(actions(old(self).history@), qubits@, results@),
            reports(final(self).history@, old(self).history@.len() as int, qubits@, results@),
            reads(final(self).history@, old(self).history@.len() as int, qubits@, results@),
            sampled(old(self).choices@, final(self).choices@, results@),
    {
        let mut results = Vec::new();
        let ghost offset = self.history@.len() as int;
        let ghost t = actions(self.history@);
        assert(t =~= plan::mz(t, qubits@.take(0), results@));
        for i in 0..qubits.len()
            invariant
                i <= qubits.len(), results.len() == i,
                preserves(*old(self), *self), sites_ok(qubits@, self.num_qubits as int),
                reads(self.history@, offset, qubits@, results@),
                sampled(old(self).choices@, self.choices@, results@),
                actions(self.history@) == plan::mz(t, qubits@.take(i as int), results@),
        {
            let ghost before = self.history@;
            let ghost prior = results@;
            let ghost tape = self.choices@;
            results.push(self.measure(qubits[i].0));
            assert(results@.drop_last() =~= prior);
            assert(follows(tape, self.choices@, results@.last()));
            assert(actions(self.history@) =~= plan::mz(t, qubits@.take(i+1), results@));
            proof {
                assert forall|j: int| 0 <= j <= i implies
                    #[trigger] self.history@[offset + j].effect == Effect::Read(qubits@[j].0 as int, results@[j]) by {
                    if j < i {
                        assert(before[offset + j].effect == Effect::Read(qubits@[j].0 as int, results@[j]));
                    }
                }
            }
        }
        assert(qubits@.take(qubits.len() as int) =~= qubits@);
        results
    }
}

spec fn reports(h: Seq<Frame>, offset: int, qs: Seq<QubitId>, results: Seq<MeasurementResult>) -> bool {
    &&& results.len() == qs.len()
    &&& 0 <= offset && offset + qs.len() <= h.len()
    &&& forall|j: int| 0 <= j < qs.len() ==> #[trigger] h[offset + j].effect ==
        Effect::Read(qs[j].0 as int, results[j])
}

proof fn keep_reports(h: Seq<Frame>, t: Seq<Frame>, offset: int, q: Seq<QubitId>, m: Seq<MeasurementResult>)
    requires reports(h, offset, q, m), h.is_prefix_of(t),
    ensures reports(t, offset, q, m),
{
    assert forall|i: int| 0 <= i < q.len() implies
        #[trigger] t[offset + i].effect == Effect::Read(q[i].0 as int, m[i]) by {
        assert(h[offset + i].effect == Effect::Read(q[i].0 as int, m[i]));
    }
}

spec fn reads(h: Seq<Frame>, offset: int, qs: Seq<QubitId>, results: Seq<MeasurementResult>) -> bool {
    &&& h.len() == offset + results.len()
    &&& forall|j: int| 0 <= j < results.len() ==> #[trigger] h[offset + j].effect ==
        Effect::Read(qs[j].0 as int, results[j])
}

// Verus uses Vec for the stack-spilling buffers and checks the indexed
// versions of the iterator adapters used by CliffordGateable.
fn side(pairs: &[Pair], right: bool, n: usize) -> (qs: Vec<QubitId>)
    requires pairs_ok(pairs@, n as int),
    ensures
        qs@ == plan::half(pairs@, right),
        sites_ok(qs@, n as int), qs.len() == pairs.len(),
        forall|i: int| 0 <= i < qs.len() ==> #[trigger] qs@[i] ==
            if right { pairs@[i].1 } else { pairs@[i].0 },
{
    let mut qs = Vec::new();
    for i in 0..pairs.len()
        invariant
            i <= pairs.len(), qs.len() == i, sites_ok(qs@, n as int), pairs_ok(pairs@, n as int),
            forall|j: int| 0 <= j < i ==> #[trigger] qs@[j] ==
                if right { pairs@[j].1 } else { pairs@[j].0 },
    {
        qs.push(if right { pairs[i].1 } else { pairs[i].0 });
    }
    assert(qs@ =~= plan::half(pairs@, right));
    qs
}

fn reverse(pairs: &[Pair], n: usize) -> (ps: Vec<Pair>)
    requires pairs_ok(pairs@, n as int),
    ensures
        ps@ == plan::reversed(pairs@),
        pairs_ok(ps@, n as int), ps.len() == pairs.len(),
        forall|i: int| 0 <= i < ps.len() ==> #[trigger] ps@[i] == (pairs@[i].1, pairs@[i].0),
{
    let mut ps = Vec::new();
    for i in 0..pairs.len()
        invariant
            i <= pairs.len(), ps.len() == i, pairs_ok(ps@, n as int), pairs_ok(pairs@, n as int),
            forall|j: int| 0 <= j < i ==> #[trigger] ps@[j] == (pairs@[j].1, pairs@[j].0),
    {
        ps.push((pairs[i].1, pairs[i].0));
    }
    assert(ps@ =~= plan::reversed(pairs@));
    ps
}

spec fn corrections(q: Seq<QubitId>, m: Seq<MeasurementResult>, k: int) -> Seq<QubitId>
    decreases k,
{
    if k <= 0 { Seq::empty() } else {
        let prev = corrections(q, m, k - 1);
        if m[k - 1].outcome { prev.push(q[k - 1]) } else { prev }
    }
}

fn select(q: &[QubitId], m: &[MeasurementResult], n: usize) -> (out: Vec<QubitId>)
    requires sites_ok(q@, n as int), q.len() == m.len(),
    ensures sites_ok(out@, n as int), out@ == corrections(q@, m@, q.len() as int),
{
    let mut out = Vec::new();
    for i in 0..q.len()
        invariant
            i <= q.len() == m.len(), sites_ok(q@, n as int),
            sites_ok(out@, n as int), out@ == corrections(q@, m@, i as int),
    {
        if m[i].outcome { out.push(q[i]); }
        assert(out@ == corrections(q@, m@, i + 1));
    }
    out
}

spec fn pair_input(q: Seq<QubitId>) -> bool {
    &&& q.len() % 2 == 0
    &&& forall|i: int| 0 <= i < q.len() / 2 ==> #[trigger] q[2*i].0 != q[2*i+1].0
}

fn flat_to_pairs(q: &[QubitId], n: usize) -> (ps: Vec<Pair>)
    requires sites_ok(q@, n as int), pair_input(q@),
    ensures
        ps@ == plan::pairs(q@),
        pairs_ok(ps@, n as int), 2 * ps.len() == q.len(),
        forall|i: int| 0 <= i < ps.len() ==> #[trigger] ps@[i] == (q@[2*i], q@[2*i+1]),
{
    let mut ps = Vec::new();
    for i in 0..q.len()/2
        invariant
            0 <= 2*i <= q.len(), ps.len() == i, pair_input(q@), sites_ok(q@, n as int),
            pairs_ok(ps@, n as int),
            forall|j: int| 0 <= j < i ==> #[trigger] ps@[j] == (q@[2*j], q@[2*j+1]),
    {
        ps.push((q[2*i], q[2*i+1]));
    }
    assert(ps@ =~= plan::pairs(q@));
    ps
}
} // verus!

// The circuit driver specializes the production command bodies here.
#[cfg(pecos_verus_dispatch)]
include!(env!("PECOS_DENSE_COMMANDS"));

#[cfg(pecos_verus_dispatch)]
#[path = "dense_commands.rs"]
mod commands;

#[macro_use]
#[path = "clifford_matrices.rs"]
mod targets;

#[path = "dense_unitary.rs"]
mod unitary;

#[path = "dense_projection.rs"]
mod projection;
