//! Logical class keys for sorting projected faults and merging frontier states.
use pecos_decoder_core::obs_mask::ObsMask;
use std::cmp::Ordering;
use std::hash::Hash;

pub(crate) trait Label: Clone + Default + Ord + Hash {
    fn toggle(&mut self, index: usize);
    fn xor_assign(&mut self, other: &Self);
    fn as_obs_mask(&self) -> ObsMask;
}

impl Label for u64 {
    fn toggle(&mut self, index: usize) {
        *self ^= 1 << index;
    }
    fn xor_assign(&mut self, other: &Self) {
        *self ^= other;
    }
    fn as_obs_mask(&self) -> ObsMask {
        ObsMask::from_u64(*self)
    }
}

/// Little-endian words with canonical length. This lets hashing and equality
/// merge the same logical class even when its highest bit cancelled earlier.
#[derive(Clone, Debug, Default, Eq, PartialEq, Hash)]
pub(crate) struct WideLabel(Vec<u64>);

impl WideLabel {
    fn trim(&mut self) {
        while self.0.last() == Some(&0) {
            self.0.pop();
        }
    }
}

impl Ord for WideLabel {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0
            .len()
            .cmp(&other.0.len())
            .then_with(|| self.0.iter().rev().cmp(other.0.iter().rev()))
    }
}

impl PartialOrd for WideLabel {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Label for WideLabel {
    fn toggle(&mut self, index: usize) {
        let word = index / 64;
        if word >= self.0.len() {
            self.0.resize(word + 1, 0);
        }
        self.0[word] ^= 1 << (index % 64);
        self.trim();
    }

    fn xor_assign(&mut self, other: &Self) {
        if other.0.len() > self.0.len() {
            self.0.resize(other.0.len(), 0);
        }
        for (a, b) in self.0.iter_mut().zip(&other.0) {
            *a ^= b;
        }
        self.trim();
    }

    fn as_obs_mask(&self) -> ObsMask {
        ObsMask::from_words(&self.0)
    }
}
