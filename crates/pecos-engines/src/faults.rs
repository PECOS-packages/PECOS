// Copyright 2025 The PECOS Developers
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
// in compliance with the License.You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License
// is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
// or implied. See the License for the specific language governing permissions and limitations under
// the License.

use crate::GateType;
use crate::noise::depolarizing::{
    DepolarizingFaultCatalog,
    DepolarizingFaultOutcome,
    DepolarizingFaultSite,
    DepolarizingSampledFault
};
use crate::noise::general::{
    GeneralFaultCatalog,
    GeneralLeakageState,
    GeneralFaultOutcome,
    GeneralFaultSite,
    LeakageEvent,
    GeneralSampledFault, GeneralSampledOutcome, GeneralFaultSiteKind,
    PrepFaultOutcome, IdleFaultOutcome, SingleQubitFaultOutcome,
    TwoQubitFaultOutcome, LeakageFaultOutcome, CrosstalkFaultOutcome,
};
use std::collections::{HashMap, HashSet};

/// FaultOutcome
///
/// At every FaultSite, there are a number of possible
/// outcomes that can occur. This is one of the possible
/// outcomes. For example, this could be an "X" flip
/// for a single qubit or a correlated "XZ" flip for two
/// qubits.
///
/// In the current design, each fault is associated with a:
///  - log_probability: the log probability of the fault
///  - label: a human-readable label for the fault, e.g. "X"
/// The `label()`, `log_probability()`, and `probability()` functions provide
/// access to these.
#[derive(Debug, Clone, PartialEq)]
pub enum FaultOutcome {
    Depolarizing(DepolarizingFaultOutcome),
    General(GeneralFaultOutcome),
}

impl FaultOutcome {
    #[must_use]
    pub fn label(&self) -> &'static str {
        match self {
            Self::Depolarizing(outcome) => outcome.label,
            Self::General(outcome) => outcome.label,
        }
    }

    #[must_use]
    pub fn log_probability_if_leaked(&self) -> f64 {
        match self {
            Self::General(outcome) => outcome.log_probability_if_leaked,
            _ => panic!("Unsupported fault outcome type for log_probablity_if_leaked"),
        }
    }

    #[must_use]
    pub fn log_probability_if_not_leaked(&self) -> f64 {
        match self {
            Self::Depolarizing(outcome) => outcome.log_probability,
            Self::General(outcome) => outcome.log_probability_if_not_leaked,
        }
    }

    #[must_use]
    pub fn log_probability_if_not_leaked_measured_one(&self) -> f64 {
        match self {
            Self::Depolarizing(outcome) => outcome.log_probability,
            Self::General(outcome) => outcome.log_probability_if_not_leaked_measured_one
                .expect("This outcome has no measured-one probability"),
        }
    }

    #[must_use]
    pub fn log_probability_if_not_leaked_measured_zero(&self) -> f64 {
        self.log_probability_if_not_leaked()
    }

    // Leak index specifies which qubit is leaked for single-leaked-qubit probability calculations
    #[must_use]
    pub fn log_probability_if_one_leaked(&self, leaked_index: usize) -> f64 {
        assert!(self.nqubit() == 2 && leaked_index < 2);
        match self {
            Self::General(outcome) => outcome.log_probability_if_one_leaked
                .expect("This outcome has no single-leaked-qubit probabilities")[leaked_index],
            _ => panic!("Unsupported fault outcome type for log_probablity_if_leaked"),
        }
    }

    #[must_use]
    pub fn probability_if_leaked(&self) -> f64 {
        self.log_probability_if_leaked().exp()
    }

    #[must_use]
    pub fn probability_if_not_leaked(&self) -> f64 {
        self.log_probability_if_not_leaked().exp()
    }

    #[must_use]
    pub fn probability_if_not_leaked_measured_one(&self) -> f64 {
        self.log_probability_if_not_leaked_measured_one().exp()
    }

    #[must_use]
    pub fn probability_if_not_leaked_measured_zero(&self) -> f64 {
        self.log_probability_if_not_leaked_measured_zero().exp()
    }

    // Leaked index specifies which qubit is leaked for single-leaked-qubit probability calculations
    #[must_use]
    pub fn probability_if_one_leaked(&self, leaked_index: usize) -> f64 {
        self.log_probability_if_one_leaked(leaked_index).exp()
    }

    /// Computes the log probability of the fault outcome given the leakage and measurement context.
    /// `leaked` is a slice indicating which qubits are leaked.
    /// `measurement` is an optional pre-noise measurement result for the qubits.
    pub fn log_probability(&self, leaked: &[bool], measurement: Option<bool>) -> f64 {
        assert_eq!(leaked.len(), self.nqubit(), "Expected leakage state in site qubit order");
        assert!((1..=2).contains(&leaked.len()), "Expected one or two qubits per outcome");

        // If depolarizing, then leakage and measurement context do not affect the probability
        if let Self::Depolarizing(outcome) = self {
            return outcome.log_probability;
        }

        // Count the number of leaked qubits
        let nleak = leaked.iter().filter(|&&value| value).count();

        // All qubits are leaked (1Q for a 1Q gate)
        if nleak == leaked.len() {
            return self.log_probability_if_leaked();
        }

        // One qubit is leaked on a multi-qubit gate
        if nleak == 1 {
            let index = leaked.iter().position(|&value| value).unwrap();
            return self.log_probability_if_one_leaked(index);
        }

        // Only measurement-dependent channels interpret the supplied bit. Entries
        // at ordinary gate sites may contain arbitrary placeholder bits.
        let Self::General(outcome) = self else { unreachable!() };
        let zero = outcome.log_probability_if_not_leaked;
        match outcome.log_probability_if_not_leaked_measured_one {
            // If no ability to distinguish outcomes, then zero and one have same effect
            None => zero,
            // If there is an ability to distinguish outcomes, then use the measurement context
            Some(one) => match measurement {
                Some(true) => one,
                Some(false) => zero,
                None => {
                    // Throw an error if a measurement isnt provided but is needed if the channel
                    // is dependent on measurement outcome
                    assert_eq!(zero, one,
                        "Asymmetric measurement probabilities require a pre-noise measurement bit");
                    zero
                }
            }
        }
    }

    pub fn probability(&self, leaked: &[bool], measurement: Option<bool>) -> f64 {
        self.log_probability(leaked, measurement).exp()
    }

    pub fn nqubit(&self) -> usize {
        match self {
            Self::Depolarizing(outcome) => outcome.nqubit,
            Self::General(outcome) => outcome.nqubit,
        }
    }

}

/// FaultSite
///
/// A single location where a fault can occur in a given circuit.
/// An example of this might include information about where
/// the fault occurs (i.e. the associated gate, an index for the qubit, etc.)
/// and information about what faults are available, such as a vector
/// of FaultOutcomes.
///
/// In the current implementation, each FaultSite has
///  - uid: a unique identifier
///  - gate_index: a unique index identifying that gate with which it occurs
///  - gate_type: the type of the associated gate
///  - qubits: the qubits involved in the fault
///  - outcomes: a list of possible FaultOutcomes
///
#[derive(Debug, Clone, PartialEq)]
pub enum FaultSite {
    Depolarizing(DepolarizingFaultSite),
    General(GeneralFaultSite),
}

/// Borrow catalog storage during probability scans instead of cloning each site.
enum FaultSiteRef<'a> {
    Depolarizing(&'a DepolarizingFaultSite),
    General(&'a GeneralFaultSite),
}

impl FaultSiteRef<'_> {
    fn uid(&self) -> usize {
        match self {
            Self::Depolarizing(site) => site.uid,
            Self::General(site) => site.uid,
        }
    }

    fn qubits(&self) -> &[usize] {
        match self {
            Self::Depolarizing(site) => &site.qubits,
            Self::General(site) => &site.qubits,
        }
    }

    fn outcome_label_log_probability(
        &self, label: &str, leaked: &[bool], measurement: Option<bool>,
    ) -> Option<f64> {
        // Search borrowed outcomes and copy only the matching, fixed-size record.
        // Keep probability dispatch centralized in FaultOutcome::log_probability.
        let outcome = match self {
            Self::Depolarizing(site) => site.outcomes.iter()
                .find(|outcome| outcome.label == label)
                .map(|outcome| FaultOutcome::Depolarizing(outcome.clone())),
            Self::General(site) => site.outcomes.iter()
                .find(|outcome| outcome.label == label)
                .map(|outcome| FaultOutcome::General(outcome.clone())),
        };
        outcome.map(|outcome| outcome.log_probability(leaked, measurement))
    }
}

impl FaultSite {
    #[must_use]
    pub fn uid(&self) -> usize {
        match self {
            Self::Depolarizing(site) => site.uid,
            Self::General(site) => site.uid,
        }
    }

    #[must_use]
    pub fn gate_index(&self) -> usize {
        match self {
            Self::Depolarizing(site) => site.gate_index,
            Self::General(site) => site.gate_index,
        }
    }

    #[must_use]
    pub fn gate_type(&self) -> GateType {
        match self {
            Self::Depolarizing(site) => site.gate_type,
            Self::General(site) => site.gate_type,
        }
    }

    #[must_use]
    pub fn qubits(&self) -> &[usize] {
        match self {
            Self::Depolarizing(site) => &site.qubits,
            Self::General(site) => &site.qubits,
        }
    }

    /// Iterate over fixed-size outcome records without allocating a vector.
    pub fn iter_outcomes(&self) -> impl Iterator<Item = FaultOutcome> + '_ {
        let count = match self {
            Self::Depolarizing(site) => site.outcomes.len(),
            Self::General(site) => site.outcomes.len(),
        };
        (0..count).map(|index| match self {
            Self::Depolarizing(site) => FaultOutcome::Depolarizing(site.outcomes[index].clone()),
            Self::General(site) => FaultOutcome::General(site.outcomes[index].clone()),
        })
    }

    #[must_use]
    pub fn outcomes(&self) -> Vec<FaultOutcome> {
        match self {
            Self::Depolarizing(site) => site.outcomes.iter().cloned().map(Into::into).collect(),
            Self::General(site) => site.outcomes.iter().cloned().map(Into::into).collect(),
        }
    }

    // Returns the log of the probability of a given outcome, as specified
    // by its human-readable string
    pub fn outcome_label_log_probability(
        &self, label: &str, leaked: &[bool], measurement: Option<bool>,
    ) -> Option<f64> {
        let site = match self {
            Self::Depolarizing(site) => FaultSiteRef::Depolarizing(site),
            Self::General(site) => FaultSiteRef::General(site),
        };
        site.outcome_label_log_probability(label, leaked, measurement)
    }

}

/// SampledFault
///
/// This is a (non-identity) fault that *has* occurred
/// in a circuit.
///
/// Each sampled fault has:
///  - site_uid: the unique identifier of the associated FaultSite
///  - outcome_index: the index of the sampled outcome
///  - outcome_label: the human-readable label of the sampled outcome
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SampledFault {
    Depolarizing(DepolarizingSampledFault),
    General(GeneralSampledFault),
}

impl SampledFault {
    /// Returns the UID of the site where the fault occurred.
    #[must_use]
    pub fn site_uid(&self) -> usize {
        match self {
            Self::Depolarizing(fault) => fault.site_uid,
            Self::General(fault) => fault.site_uid,
        }
    }

    /// Returns the sampled outcome's index in [`FaultSite::outcomes`].
    ///
    /// Unlike `site_uid`, this distinguishes outcomes at the same site
    /// (e.g. `X`, `Y`, or `Z`). `outcome_label` names the same outcome.
    #[must_use]
    pub fn outcome_index(&self) -> u8 {
        match self {
            Self::Depolarizing(fault) => fault.outcome_index,
            Self::General(fault) => match fault.outcome {
                GeneralSampledOutcome::Prep(outcome) => outcome.outcome_index(),
                GeneralSampledOutcome::Meas(outcome) => outcome.outcome_index(),
                GeneralSampledOutcome::Crosstalk(outcome) => outcome.outcome_index(),
                GeneralSampledOutcome::PrepCrosstalk(outcome) => outcome.outcome_index(),
                GeneralSampledOutcome::IdleLinear(outcome) => outcome.outcome_index(),
                GeneralSampledOutcome::IdleSin(outcome) => outcome.outcome_index(),
                GeneralSampledOutcome::SingleQubit(outcome) => outcome.outcome_index(),
                GeneralSampledOutcome::TwoQubit(outcome) => outcome.outcome_index(),
            },
        }
    }

    #[must_use]
    pub fn outcome_label(&self) -> &'static str {
        match self {
            Self::Depolarizing(fault) => fault.outcome_label,
            Self::General(fault) => match fault.outcome {
                GeneralSampledOutcome::Prep(outcome) => outcome.label(),
                GeneralSampledOutcome::Meas(outcome) => outcome.label(),
                GeneralSampledOutcome::Crosstalk(outcome) => outcome.label(),
                GeneralSampledOutcome::PrepCrosstalk(outcome) => outcome.label(),
                GeneralSampledOutcome::IdleLinear(outcome) => outcome.label(),
                GeneralSampledOutcome::IdleSin(outcome) => outcome.label(),
                GeneralSampledOutcome::SingleQubit(outcome) => outcome.label(),
                GeneralSampledOutcome::TwoQubit(outcome) => outcome.label(),
            },
        }
    }
}

/// FaultCatalog
///
/// A full catalog of all faults that *may* occur during
/// execution of a circuit.
///
/// Each FaultCatalog contains the following methods:
///  - len: returns the number of sites in the fault catalog
///  - set_seed: specifies the seed for the PecosRng to be used
///  - fault_history_log_probability: returns the log of the probability of a given fault history
///  - fault_history_probability: returns the probability of a given fault history
///  - fault_histories_probability_ratio: returns the ratio of probabilities of two fault histories
///  - `enumerate_fault_histories`: enumerates all possible fault histories

#[derive(Debug, Clone, PartialEq)]
pub enum FaultCatalog {
    Depolarizing(DepolarizingFaultCatalog),
    General(GeneralFaultCatalog),
}

impl FaultCatalog {
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Depolarizing(catalog) => catalog.sites.len(),
            Self::General(catalog) => catalog.sites.len(),
        }
    }

    /// Returns the site at a position in the catalog.
    ///
    /// `site_index` is a vector position, not a site UID.
    ///
    /// Panics if the index is out of bounds.
    #[must_use]
    pub fn site_at(&self, site_index: usize) -> FaultSite {
        match self {
            Self::Depolarizing(catalog) => {
                let site = &catalog.sites[site_index];
                FaultSite::Depolarizing(site.clone())
            }
            Self::General(catalog) => {
                let site = &catalog.sites[site_index];
                FaultSite::General(site.clone())
            }
        }
    }

    /// Borrow a site by catalog position for internal read-only scans.
    fn site_ref_at(&self, site_index: usize) -> FaultSiteRef<'_> {
        match self {
            Self::Depolarizing(catalog) => FaultSiteRef::Depolarizing(&catalog.sites[site_index]),
            Self::General(catalog) => FaultSiteRef::General(&catalog.sites[site_index]),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Iterate without exposing the concrete catalog.
    pub fn sites(&self) -> impl Iterator<Item = FaultSite> + '_ {
        (0..self.len()).map(|index| self.site_at(index))
    }

    #[must_use]
    pub fn get_site(&self, site_uid: usize) -> FaultSite {
        // Search borrowed entries so only the matching site is cloned.
        let site_index = match self {
            Self::Depolarizing(catalog) => catalog.sites.iter().position(|site| site.uid == site_uid),
            Self::General(catalog) => catalog.sites.iter().position(|site| site.uid == site_uid),
        }
        .unwrap_or_else(|| panic!("Site uid {site_uid} not found in fault catalog"));
        self.site_at(site_index)
    }

    /// Returns a lazy iterator over all possible fault histories.
    ///
    /// Starts with no faults and increments the first site's outcome fastest,
    /// carrying into subsequent sites. Includes zero-probability outcomes.
    /// An empty catalog yields one empty history; a site without outcomes
    /// yields no histories.
    ///
    /// # Panics
    ///
    /// The iterator panics if a nontrivial outcome index does not fit in a `u8`.
    pub fn enumerate_fault_histories(&self) -> impl Iterator<Item = FaultHistory> + '_ {
        // Determine the number of possible outcomes for each site.
        let dimensions: Vec<_> = self.sites().map(|site| site.outcomes().len()).collect();

        // Assign a string of 00000...000 to the starting no-fault representation
        let mut digits = vec![0; dimensions.len()];
        let mut done = dimensions.contains(&0);

        std::iter::from_fn(move || {
            if done {
                return None;
            }

            // Return the fault history with the corresponding digits
            let history = self.fault_history_from_digits(&digits);

            // Increment the digits for the next iteration
            for (digit, &dimension) in digits.iter_mut().zip(&dimensions) {
                *digit += 1;
                if *digit < dimension {
                    return Some(history);
                }
                *digit = 0;
            }
            done = true;
            Some(history)
        })
    }

    fn fault_history_from_digits(&self, digits: &[usize]) -> FaultHistory {
        match self {
            Self::Depolarizing(catalog) => catalog.fault_history_from_digits(digits).into(),
            Self::General(catalog) => catalog.fault_history_from_digits(digits).into(),
        }
    }

    /// Incoming leakage states for every general-model site, in site qubit order.
    /// Depolarizing catalogs return an empty map. Cached states must be discarded
    /// when the history or catalog changes; event order includes deferred crosstalk.
    #[must_use]
    pub fn leakage_from_history(&self, history: &FaultHistory) -> HashMap<usize, Vec<bool>> {
        self.check_valid_fault_history(history);
        self.leakage_from_valid_history(history)
    }

    /// Internal reconstruction for callers that have already validated the history.
    fn leakage_from_valid_history(&self, history: &FaultHistory) -> HashMap<usize, Vec<bool>> {
        // Depolarizing faults never change leakage state.
        let events = match self {
            Self::Depolarizing(_) => return HashMap::new(),
            Self::General(catalog) => catalog.leakage_events.as_ref(),
        };

        let mut leaked_qubits = HashSet::new();
        let mut states = HashMap::new();

        // Create a dictionary mappying site uids to the corresponding faults
        let mut faults = HashMap::new();
        for fault in history.iter() {
            faults.insert(fault.site_uid(), fault);
        }

        // We loop over the leakage events instead of the sites.
        for &event in events {
            match event {
                // If an observation event, then we just check if there was a leak
                LeakageEvent::Observe(uid) => {
                    let site = self.get_site(uid);
                    // Record the incoming leakage state for this site.
                    // If the site is a preparation site, remove the qubit from the set of leaked qubits
                    if matches!(&site, FaultSite::General(site) if site.kind == GeneralFaultSiteKind::Prep) {
                        leaked_qubits.remove(&site.qubits()[0]);
                    }

                    // Make a vector of the involved qubits that are currently leaked
                    let mut leaked = Vec::new();
                    for qubit in site.qubits() {
                        leaked.push(leaked_qubits.contains(qubit));
                    }

                    // Mark them as leaked for this site uid
                    states.insert(site.uid(), leaked);
                }
                // If an apply event, then it changes the leak status
                LeakageEvent::Apply(uid) => {
                    let site = self.get_site(uid);
                    // Update leakage state using the fault at this site, if any.
                    if let Some(fault) = faults.get(&uid) {
                        if let SampledFault::General(fault) = fault {
                            let qubits = site.qubits();
                            match fault.outcome {
                                // Preparation and idle faults that cause leakage
                                GeneralSampledOutcome::Prep(PrepFaultOutcome::Leak(LeakageFaultOutcome::Leak))
                                | GeneralSampledOutcome::IdleLinear(IdleFaultOutcome::Leak(LeakageFaultOutcome::Leak))
                                | GeneralSampledOutcome::IdleSin(IdleFaultOutcome::Leak(LeakageFaultOutcome::Leak))
                                | GeneralSampledOutcome::SingleQubit(SingleQubitFaultOutcome::EmissionLeak(LeakageFaultOutcome::Leak)) => {
                                    leaked_qubits.insert(qubits[0]);
                                }
                                // Single-qubit faults that cause seepage (meaning mark as not leaked)
                                GeneralSampledOutcome::SingleQubit(
                                    SingleQubitFaultOutcome::SeepI | SingleQubitFaultOutcome::SeepX
                                    | SingleQubitFaultOutcome::SeepY | SingleQubitFaultOutcome::SeepZ,
                                ) => { leaked_qubits.remove(&qubits[0]); }
                                // Two-qubit faults that cause leakage
                                GeneralSampledOutcome::TwoQubit(TwoQubitFaultOutcome::Emission(effects)) => {
                                    for (index, effect) in effects.into_iter().enumerate() {
                                        if effect == IdleFaultOutcome::Leak(LeakageFaultOutcome::Leak) {
                                            leaked_qubits.insert(qubits[index]);
                                        }
                                    }
                                }
                                // Two-qubit faults that cause seepage (meaning mark as not leaked)
                                GeneralSampledOutcome::TwoQubit(TwoQubitFaultOutcome::Seep(effects)) => {
                                    for (index, effect) in effects.into_iter().enumerate() {
                                        if effect.is_some() { leaked_qubits.remove(&qubits[index]); }
                                    }
                                }
                                // Crosstalk faults that cause leakage
                                GeneralSampledOutcome::Crosstalk(CrosstalkFaultOutcome::Leak(LeakageFaultOutcome::Leak)) => {
                                    leaked_qubits.insert(qubits[0]);
                                }
                                _ => {},
                            }
                        }
                    }
                }
            }
        }
        states
    }

    /// Leakage state used to evaluate this site's outcome, in site qubit order.
    #[must_use]
    pub fn leakage_at_site(
        &self,
        history: &FaultHistory,
        site_uid: usize,
    ) -> Vec<bool> {
        let site = self.get_site(site_uid);

        let mut leakage = self.leakage_from_history(history);

        match self {
            Self::Depolarizing(_) => vec![false; site.qubits().len()],
            Self::General(_) => leakage
                .remove(&site_uid) // Pull out the leakage state for this site
                .expect("Fault site must have a recorded leakage state"),
        }
    }

    #[must_use]
    pub fn fault_history_log_probability(&self, history: &FaultHistory) -> f64 {
        self.fault_history_log_probability_with_measurements(history, None)
    }

    /// Evaluate a history conditional on pre-noise measurement results.
    /// Bits are indexed by catalog site position; non-measurement bits are ignored.
    /// Asymmetric non-leaked measurement sites require a supplied bit. This does
    /// not include the quantum probability of obtaining those measurement results.
    pub fn fault_history_log_probability_with_measurements(
        &self, history: &FaultHistory,
        measurements: Option<&[bool]>,
    ) -> f64 {
        self.fault_history_log_probability_with_leakage(history, measurements, None)
    }

    /// Evaluate using an already reconstructed leakage state, when supplied.
    /// The state must describe this exact history and unchanged catalog.
    /// Passing None leads to full reconstruction of the leakage state from the history.
    pub fn fault_history_log_probability_with_leakage(
        &self,
        history: &FaultHistory,
        measurements: Option<&[bool]>,
        leakage_state: Option<&GeneralLeakageState>,
    ) -> f64 {
        self.check_valid_fault_history(history);
        if let Some(bits) = measurements {
            assert_eq!(bits.len(), self.len(), "Expected measurement bits indexed by catalog site position");
        }

        // Determine where qubits have leaked
        let leakage = if leakage_state.is_none() {
            self.leakage_from_valid_history(history)
        } else {
            HashMap::new()
        };

        // Accumulate the log-probability of the fault history
        let mut log_probability = 0.0;
        let mut faults = history.iter().peekable();
        for index in 0..self.len() {
            let site = self.site_ref_at(index);
            // Determine the fault label
            let label = if faults.peek().is_some_and(|fault| fault.site_uid() == site.uid()) {
                faults.next().unwrap().outcome_label()
            } else {
                "NoFault"
            };
            // Compute the log-probability of this fault outcome
            // Depolarizing sites need no stored state; general sites must have one.
            let leaked: &[bool] = match &site {
                FaultSiteRef::Depolarizing(_) => &[false; 2][..site.qubits().len()],
                FaultSiteRef::General(_) => match leakage_state {
                    Some(state) => state.incoming_at_site(index),
                    None => &leakage[&site.uid()],
                },
            };
            let site_log_probability = site.outcome_label_log_probability(
                label, leaked, measurements.map(|bits| bits[index]),
            ).expect("Outcome must belong to its site");

            // Exit early if zero probability event is encountered
            if site_log_probability == f64::NEG_INFINITY { return site_log_probability; }

            // Otherwise, accumulate the probability
            log_probability += site_log_probability;
        }
        log_probability
    }

    #[must_use]
    pub fn fault_history_probability(&self, history: &FaultHistory) -> f64 {
        self.fault_history_log_probability(history).exp()
    }

    pub fn fault_history_probability_with_measurements(&self, history: &FaultHistory, measurements: Option<&[bool]>) -> f64 {
        self.fault_history_log_probability_with_measurements(history, measurements).exp()
    }

    #[must_use]
    pub fn fault_histories_log_probability_ratio(&self, a: &FaultHistory, b: &FaultHistory) -> f64 {
        self.fault_histories_log_probability_ratio_with_measurements(a, b, None, None)
    }

    // Computes the log-probability ratio by evaluating each complete history,
    // including its leakage and measurement context.
    pub fn fault_histories_log_probability_ratio_with_measurements(
        &self, a: &FaultHistory, b: &FaultHistory,
        a_measurements: Option<&[bool]>, b_measurements: Option<&[bool]>,
    ) -> f64 {
        let a_probability = self.fault_history_log_probability_with_measurements(a, a_measurements);
        let b_probability = self.fault_history_log_probability_with_measurements(b, b_measurements);
        assert!(!(a_probability == f64::NEG_INFINITY && b_probability == f64::NEG_INFINITY),
            "Probability ratio is undefined when both histories have zero probability");
        a_probability - b_probability
    }

    #[must_use]
    pub fn fault_histories_probability_ratio(&self, a: &FaultHistory, b: &FaultHistory) -> f64 {
        self.fault_histories_log_probability_ratio(a, b).exp()
    }

    // Computes the ratio of probabilities when a single fault history is specified
    // but you want to compare two fault catalogs (each generated by a different error model)
    #[must_use]
    pub fn fault_catalog_probability_ratio(&self, other: &Self, history: &FaultHistory) -> f64 {
        self.fault_catalog_log_probability_ratio(other, history).exp()
    }

    #[must_use]
    pub fn fault_catalog_log_probability_ratio(&self, other: &Self, history: &FaultHistory) -> f64 {
        assert!(
            self.is_catalog_compatible(other),
            "Fault catalogs are not compatible"
        );

        // Try to reuse leakage information between self and other
        if let (Self::General(left), Self::General(_), FaultHistory::General(faults)) =
            (self, other, history)
        {
            if self.has_same_leakage_structure(other) {
                let leakage = GeneralLeakageState::new(left, faults);
                return self.fault_history_log_probability_with_leakage(history, None, Some(&leakage))
                    - other.fault_history_log_probability_with_leakage(history, None, Some(&leakage));
            }
        }
        self.fault_history_log_probability(history) - other.fault_history_log_probability(history)
    }

    /// Whether one history's indexed leakage state can be shared by two catalogs.
    pub fn has_same_leakage_structure(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::General(left), Self::General(right)) => {
                left.sites.len() == right.sites.len()
                    && left.qubit_leakage_histories == right.qubit_leakage_histories
                    && left.sites.iter().zip(right.sites.iter()).all(|(a, b)| {
                        a.uid == b.uid && a.kind == b.kind && a.qubits == b.qubits
                    })
            }
            (Self::Depolarizing(_), Self::Depolarizing(_)) => true,
            _ => false,
        }
    }

    fn check_valid_fault_history(&self, history: &FaultHistory) {
        // A history cannot be used with a catalog from another noise model.
        assert!(
            matches!(
                (self, history),
                (Self::Depolarizing(_), FaultHistory::Depolarizing(_))
                | (Self::General(_), FaultHistory::General(_))
            ),
            "Fault history and catalog were produced by different noise models"
        );
        let mut previous_uid = None;
        for fault in history.iter() {
            assert!(previous_uid.is_none_or(|uid| uid < fault.site_uid()),
                "Fault history site uids must be unique and ascending");
            previous_uid = Some(fault.site_uid());
            let site = self.get_site(fault.site_uid());
            let outcomes = site.outcomes();
            let outcome = outcomes.get(usize::from(fault.outcome_index())).expect("Invalid outcome index");
            assert_eq!(outcome.label(), fault.outcome_label(), "Outcome does not match site");
            if let (FaultSite::General(site), SampledFault::General(fault)) = (&site, &fault) {
                assert!(matches!((site.kind, fault.outcome),
                    (GeneralFaultSiteKind::Prep, GeneralSampledOutcome::Prep(_))
                    | (GeneralFaultSiteKind::PrepCrosstalk, GeneralSampledOutcome::PrepCrosstalk(_))
                    | (GeneralFaultSiteKind::Meas, GeneralSampledOutcome::Meas(_))
                    | (GeneralFaultSiteKind::Crosstalk, GeneralSampledOutcome::Crosstalk(_))
                    | (GeneralFaultSiteKind::IdleLinear, GeneralSampledOutcome::IdleLinear(_))
                    | (GeneralFaultSiteKind::IdleSin(_), GeneralSampledOutcome::IdleSin(_))
                    | (GeneralFaultSiteKind::SingleQubit, GeneralSampledOutcome::SingleQubit(_))
                    | (GeneralFaultSiteKind::TwoQubit, GeneralSampledOutcome::TwoQubit(_))),
                    "Outcome kind does not match site");
            }
        }
    }

    fn is_catalog_compatible(&self, other: &Self) -> bool {
        // Borrow concrete sites rather than cloning every site just to inspect IDs.
        match (self, other) {
            (Self::General(left), Self::General(right)) => {
                left.sites.len() == right.sites.len()
                    && left.sites.iter().zip(right.sites.iter()).all(|(a, b)| {
                        a.uid == b.uid && a.gate_type == b.gate_type
                    })
            }
            (Self::Depolarizing(left), Self::Depolarizing(right)) => {
                left.sites.len() == right.sites.len()
                    && left.sites.iter().zip(right.sites.iter()).all(|(a, b)| {
                        a.uid == b.uid && a.gate_type == b.gate_type
                    })
            }
            _ => false,
        }
    }

    /// Whether each selected outcome is possible for at least one measurement bit.
    /// This is a conservative preflight check; actual bits must still be evaluated.
    pub fn has_possible_support(&self, history: &FaultHistory) -> bool {
        let leakage = self.leakage_from_history(history);
        let mut faults = history.iter().peekable();
        for index in 0..self.len() {
            let site = self.site_ref_at(index);
            let label = if faults.peek().is_some_and(|fault| fault.site_uid() == site.uid()) {
                faults.next().unwrap().outcome_label()
            } else {
                "NoFault"
            };
            let leaked = match &site {
                FaultSiteRef::Depolarizing(_) => &[false; 2][..site.qubits().len()],
                FaultSiteRef::General(_) => leakage[&site.uid()].as_slice(),
            };
            let zero = site.outcome_label_log_probability(label, leaked, Some(false)).unwrap();
            let one = site.outcome_label_log_probability(label, leaked, Some(true)).unwrap();
            if zero == f64::NEG_INFINITY && one == f64::NEG_INFINITY {
                return false;
            }
        }
        true
    }

    /// Whether any channel's probability depends on a pre-noise measurement bit.
    #[must_use]
    pub fn requires_measurements(&self) -> bool {
        let Self::General(catalog) = self else { return false };
        for site in catalog.sites.iter() {
            for outcome in site.outcomes.iter() {
                if let Some(one) = outcome.log_probability_if_not_leaked_measured_one {
                    if one != outcome.log_probability_if_not_leaked {
                        return true;
                    }
                }
            }
        }
        false
    }

}

/// FaultHistory
///
/// A list of all faults that *have* occured during
/// execution of a circuit
///
/// Each fault history contains:
///  - len: the number of faults in the history
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FaultHistory {
    Depolarizing(Vec<DepolarizingSampledFault>),
    General(Vec<GeneralSampledFault>),
}

impl FaultHistory {
    #[must_use]
    pub fn with_outcome(
        &self,
        site: &FaultSite,
        outcome_label: &'static str,
    ) -> Self {

        let outcome_index = site
            .outcomes()
            .iter()
            .position(|outcome| outcome.label() == outcome_label)
            .expect("Selected outcome came from this site") as u8;
        let site_uid = site.uid();

        match (self, site) {
            (Self::Depolarizing(history), FaultSite::Depolarizing(_)) => {
                let mut proposed = history.clone();
                proposed.retain(|fault| fault.site_uid != site_uid);
                if outcome_label != "NoFault" {
                    proposed.push(DepolarizingSampledFault {
                        site_uid,
                        outcome_index,
                        outcome_label,
                    });
                    proposed.sort_by_key(|fault| fault.site_uid);
                }
                Self::Depolarizing(proposed)
            }
            (Self::General(history), FaultSite::General(site)) => {
                let mut proposed = history.clone();
                proposed.retain(|fault| fault.site_uid != site_uid);
                if outcome_label != "NoFault" {
                    let catalog = GeneralFaultCatalog { sites: std::sync::Arc::new(vec![site.clone()]), ..Default::default() };
                    proposed.extend(catalog.fault_history_from_digits(&[usize::from(outcome_index)]));
                    proposed.sort_by_key(|fault| fault.site_uid);
                }
                Self::General(proposed)
            }
            _ => panic!("Fault history and site were produced by different noise models"),
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Depolarizing(history) => history.len(),
            Self::General(history) => history.len(),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Iterate without exposing the concrete history vector.
    pub fn iter(&self) -> impl Iterator<Item = SampledFault> + '_ {
        (0..self.len()).map(|index| self.get(index).unwrap())
    }

    /// Access the concrete representation only at the noise-model boundary.
    pub fn as_depolarizing(&self) -> &[DepolarizingSampledFault] {
        match self {
            Self::Depolarizing(history) => history,
            Self::General(_) => panic!("Expected a depolarizing history"),
        }
    }

    /// Returns a sampled fault at the specified index
    pub fn get(&self, index: usize) -> Option<SampledFault> {
        match self {
            Self::Depolarizing(history) => history.get(index).cloned().map(Into::into),
            Self::General(history) => history.get(index).cloned().map(Into::into),
        }
    }

    /// Returns the number of non-identity operations on qubits caused by this fault history
    pub fn weight(&self) -> usize {
        match self {
            Self::Depolarizing(history) => {
                let mut weight = 0;
                for fault in history {
                    weight += fault.weight();
                }
                weight
            },
            Self::General(history) => history.iter().map(GeneralSampledFault::weight).sum(),
        }
    }

    /// removes an error from a FaultHistory, preserving ordering by UID.
    pub fn remove_error(&mut self, site_uid: usize) -> Option<SampledFault> {
        match self {
            Self::Depolarizing(faults) => {
                let index = faults.binary_search_by_key(&site_uid, |fault| fault.site_uid).ok()?;
                Some(faults.remove(index).into())
            }
            Self::General(faults) => {
                let index = faults.binary_search_by_key(&site_uid, |fault| fault.site_uid).ok()?;
                Some(faults.remove(index).into())
            }
        }
    }

    pub fn add_error(&mut self, error: SampledFault) -> Result<(), &'static str> {
        if error.outcome_label() == "NoFault" {
            return Err("NoFault should be represented by an absent entry");
        }
        match (self, error) {
            (Self::Depolarizing(faults), SampledFault::Depolarizing(fault)) => {
                match faults.binary_search_by_key(&fault.site_uid, |entry| entry.site_uid) {
                    Ok(_) => Err("Site already contains a fault"),
                    Err(index) => { faults.insert(index, fault); Ok(()) }
                }
            }
            (Self::General(faults), SampledFault::General(fault)) => {
                match faults.binary_search_by_key(&fault.site_uid, |entry| entry.site_uid) {
                    Ok(_) => Err("Site already contains a fault"),
                    Err(index) => { faults.insert(index, fault); Ok(()) }
                }
            }
            _ => Err("Fault history and fault were produced by different noise models"),
        }
    }

}

// Promotion of depolarizing instances of fault classes
// to generic versions. This allows the depolarizing versions
// to be used without exposing details to simulation engines.
impl From<DepolarizingFaultSite> for FaultSite {
    fn from(value: DepolarizingFaultSite) -> Self {
        Self::Depolarizing(value)
    }
}

impl From<DepolarizingFaultOutcome> for FaultOutcome {
    fn from(value: DepolarizingFaultOutcome) -> Self {
        Self::Depolarizing(value)
    }
}

impl From<DepolarizingSampledFault> for SampledFault {
    fn from(value: DepolarizingSampledFault) -> Self {
        Self::Depolarizing(value)
    }
}

impl From<DepolarizingFaultCatalog> for FaultCatalog {
    fn from(value: DepolarizingFaultCatalog) -> Self {
        Self::Depolarizing(value)
    }
}

impl From<Vec<DepolarizingSampledFault>> for FaultHistory {
    fn from(value: Vec<DepolarizingSampledFault>) -> Self {
        Self::Depolarizing(value)
    }
}

// TODO: Add some tests for all of this.

impl From<GeneralFaultSite> for FaultSite {
    fn from(value: GeneralFaultSite) -> Self {
        Self::General(value)
    }
}

impl From<GeneralFaultOutcome> for FaultOutcome {
    fn from(value: GeneralFaultOutcome) -> Self {
        Self::General(value)
    }
}

impl From<GeneralSampledFault> for SampledFault {
    fn from(value: GeneralSampledFault) -> Self {
        Self::General(value)
    }
}

impl From<GeneralFaultCatalog> for FaultCatalog {
    fn from(value: GeneralFaultCatalog) -> Self {
        Self::General(value)
    }
}

impl From<Vec<GeneralSampledFault>> for FaultHistory {
    fn from(mut value: Vec<GeneralSampledFault>) -> Self {
        value.sort_by_key(|fault| fault.site_uid);
        Self::General(value)
    }
}


#[cfg(test)]
mod probability_tests {
    use super::*;
    use crate::{ByteMessage, DepolarizingNoiseModel};
    use crate::noise::general::GeneralNoiseModel;

    fn outcome(nqubit: usize, measured_one: Option<f64>) -> FaultOutcome {
        GeneralFaultOutcome {
            label: "NoFault",
            nqubit,
            log_probability_if_not_leaked: 0.8_f64.ln(),
            log_probability_if_leaked: 0.6_f64.ln(),
            log_probability_if_not_leaked_measured_one: measured_one.map(f64::ln),
            log_probability_if_one_leaked: if nqubit == 2 {
                Some([0.4_f64.ln(), 0.3_f64.ln()])
            } else { None },
        }.into()
    }

    fn assert_close(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
    }

    #[test]
    fn outcome_dispatches_leakage_and_measurement_context() {
        let pair = outcome(2, None);
        for (leaked, expected) in [
            ([false, false], 0.8), ([true, false], 0.4),
            ([false, true], 0.3), ([true, true], 0.6),
        ] {
            // A placeholder measurement bit must not affect a gate outcome.
            assert_close(pair.probability(&leaked, Some(true)), expected);
            assert_close(pair.log_probability(&leaked, None), expected.ln());
        }
        let measurement = outcome(1, Some(0.7));
        assert_close(measurement.probability(&[false], Some(false)), 0.8);
        assert_close(measurement.probability(&[false], Some(true)), 0.7);
        assert_close(measurement.probability(&[true], None), 0.6);
        assert_close(outcome(1, Some(0.8)).probability(&[false], None), 0.8);
    }

    #[test]
    #[should_panic(expected = "Asymmetric measurement probabilities require")]
    fn asymmetric_readout_rejects_missing_measurement_context() {
        outcome(1, Some(0.7)).probability(&[false], None);
    }

    fn prep_readout_catalog() -> FaultCatalog {
        let mut noise = GeneralNoiseModel::builder()
            .with_p_prep(0.2).with_prep_leak_ratio(0.4).with_leakage_scale(1.0)
            .with_p_meas_0(0.1).with_p_meas_1(0.3).build();
        noise.set_catalog_faults_enabled(true);
        let input = ByteMessage::quantum_operations_builder().pz(&[0]).mz(&[0]).build();
        noise.apply_noise_on_start(&input).unwrap();
        noise.fault_catalog().unwrap().clone().into()
    }

    #[test]
    fn history_accumulates_sites_and_uses_readout_context() {
        let catalog = prep_readout_catalog();
        let empty = FaultHistory::General(Vec::new());
        let zero_bits = [true, false]; // Preparation ignores its placeholder bit.
        let one_bits = [true, true];
        let zero = catalog.fault_history_probability_with_measurements(&empty, Some(&zero_bits));
        let one = catalog.fault_history_probability_with_measurements(&empty, Some(&one_bits));
        assert_close(zero, 0.8 * 0.9);
        assert_close(one, 0.8 * 0.7);
        assert_close(catalog.fault_histories_log_probability_ratio_with_measurements(
            &empty, &empty, Some(&zero_bits), Some(&one_bits)), (0.9_f64 / 0.7).ln());

        // A preceding leakage event selects the leaked readout row even when
        // the supplied raw simulator bit is zero.
        let leaked = FaultHistory::General(vec![GeneralSampledFault {
            site_uid: 0,
            outcome: GeneralSampledOutcome::Prep(PrepFaultOutcome::Leak(LeakageFaultOutcome::Leak)),
        }]);
        assert_close(catalog.fault_history_probability_with_measurements(&leaked, Some(&zero_bits)),
            0.2 * 0.4 * 0.7);
        assert_close(catalog.fault_history_probability(&leaked), 0.2 * 0.4 * 0.7);
    }

    #[test]
    #[should_panic(expected = "Asymmetric measurement probabilities require")]
    fn history_rejects_missing_readout_context() {
        let _ = prep_readout_catalog().fault_history_probability(&FaultHistory::General(Vec::new()));
    }

    #[test]
    fn depolarizing_enumeration_is_normalized_including_zero_probability_events() {
        let input = ByteMessage::quantum_operations_builder().pz(&[0]).h(&[0]).mz(&[0]).build();
        for p in [0.0, 0.2, 1.0] {
            let catalog: FaultCatalog = DepolarizingNoiseModel::new_uniform(p)
                .build_fault_catalog_from_message(&input).unwrap().into();
            let mut count = 0;
            let mut total = 0.0;
            for history in catalog.enumerate_fault_histories() {
                let probability = catalog.fault_history_probability(&history);
                assert!(probability.is_finite());
                total += probability;
                count += 1;
            }
            assert_eq!(count, 16);
            assert_close(total, 1.0);
        }
    }

    #[test]
    fn incremental_leakage_matches_full_reconstruction_after_each_flip() {
        use crate::{Gate, GateType};
        use crate::noise::general::GeneralLeakageState;
        use pecos_core::QubitId;
        use std::collections::BTreeMap;

        let transitions = BTreeMap::from([("0->L".into(), 1.0), ("1->L".into(), 1.0)]);
        let mut noise = GeneralNoiseModel::builder()
            .with_p_prep(0.2).with_prep_leak_ratio(0.5).with_leakage_scale(1.0)
            .with_p1(0.2).with_p1_emission_ratio(0.5).with_p1_seepage_prob(0.5)
            .with_p2(0.3).with_p2_emission_ratio(0.5).with_p2_seepage_prob(0.5)
            .with_p_meas_crosstalk_local(1.0).with_p_meas_crosstalk_model(&transitions)
            .build();
        noise.set_catalog_faults_enabled(true);
        noise.apply_noise_on_start(&ByteMessage::quantum_operations_builder()
            .pz(&[17, 42]).h(&[17]).cx(&[(17, 42)])
            .add_gate_command(&Gate::new(GateType::MeasCrosstalkLocalPayload,
                vec![], vec![], vec![QubitId(17)]))
            .h(&[17]).build()).unwrap();
        noise.apply_noise_on_continue_processing(
            ByteMessage::outcomes_builder().add_outcomes(&[0]).build()).unwrap();
        // Finish the operations emitted after resolving the crosstalk barrier.
        noise.apply_noise_on_continue_processing(ByteMessage::create_empty()).unwrap();
        noise.apply_noise_on_start(&ByteMessage::quantum_operations_builder()
            .h(&[17]).pz(&[17]).h(&[17]).mz(&[42]).build()).unwrap();
        let general = noise.fault_catalog().unwrap();
        let catalog = FaultCatalog::General(general.clone());
        let mut leaked = Vec::new();
        for site in general.sites.iter().take(2) {
            leaked.push(GeneralSampledFault {
                site_uid: site.uid,
                outcome: GeneralSampledOutcome::Prep(PrepFaultOutcome::Leak(LeakageFaultOutcome::Leak)),
            });
        }
        let mut seeped = leaked.clone();
        seeped.push(GeneralSampledFault {
            site_uid: general.sites[2].uid,
            outcome: GeneralSampledOutcome::SingleQubit(SingleQubitFaultOutcome::SeepI),
        });
        let baselines = [Vec::new(), leaked, seeped];

        // Exercise every typed outcome, including leak/seep removal, with
        // both sweep directions and deferred crosstalk followed by a reset.
        for baseline in baselines {
            for reverse in [false, true] {
                let mut indices: Vec<_> = (0..catalog.len()).collect();
                if reverse { indices.reverse(); }
                for index in indices {
                    let mut history = FaultHistory::General(baseline.clone());
                    let mut state = GeneralLeakageState::new(general, &baseline);
                    let site = catalog.site_at(index);
                    let mut labels: Vec<_> = site.outcomes().iter().map(|outcome| outcome.label()).collect();
                    labels.push("NoFault");
                    for label in labels {
                        history = history.with_outcome(&site, label);
                        let FaultHistory::General(faults) = &history else { unreachable!() };
                        let outcome = faults.iter().find(|fault| fault.site_uid == site.uid())
                            .map(|fault| fault.outcome);
                        state.update_outcome(general, index, outcome);
                        let full = catalog.leakage_from_history(&history);
                        for (site_index, entry) in general.sites.iter().enumerate() {
                            assert_eq!(state.incoming_at_site(site_index), full[&entry.uid]);
                        }
                        // Also check every cached event boundary against a fresh state.
                        assert_eq!(state, GeneralLeakageState::new(general, faults));
                    }
                }
            }
        }
    }

    #[test]
    fn crosstalk_leakage_is_deferred_and_preparation_clears_it() {
        use crate::{Gate, GateType};
        use crate::noise::NoiseModel;
        use pecos_core::QubitId;
        use std::collections::BTreeMap;

        let transitions = BTreeMap::from([("0->L".into(), 1.0), ("1->L".into(), 1.0)]);
        let mut noise = GeneralNoiseModel::builder()
            .with_p1(0.2).with_p1_emission_ratio(0.0)
            .with_p_meas_crosstalk_local(0.3)
            .with_p_meas_crosstalk_model(&transitions)
            .with_leakage_scale(1.0).build();
        noise.set_catalog_faults_enabled(true);
        noise.set_sampled_fault_history_enabled(true);
        let history = vec![GeneralSampledFault {
            site_uid: 1,
            outcome: GeneralSampledOutcome::Crosstalk(
                CrosstalkFaultOutcome::Leak(LeakageFaultOutcome::Leak)),
        }];
        noise.set_replay_fault_history(Some(history.clone())).unwrap();

        // Sites: prep=0, crosstalk=1, same-message gate=2. The gate is
        // processed after the crosstalk measurement result causes leakage.
        let first = ByteMessage::quantum_operations_builder().pz(&[0])
            .add_gate_command(&Gate::new(GateType::MeasCrosstalkLocalPayload,
                vec![], vec![], vec![QubitId(0)]))
            .h(&[0]).build();
        noise.apply_noise_on_start(&first).unwrap();
        noise.apply_noise_on_continue_processing(
            ByteMessage::outcomes_builder().add_outcomes(&[0]).build()).unwrap();
        // Finish the operations emitted after resolving the crosstalk barrier.
        noise.apply_noise_on_continue_processing(ByteMessage::create_empty()).unwrap();

        // Site 3 sees leakage; preparation at site 4 clears it before site 5.
        let next = ByteMessage::quantum_operations_builder().h(&[0]).pz(&[0]).h(&[0]).build();
        noise.apply_noise_on_start(&next).unwrap();
        noise.validate_replay_completion().unwrap();
        assert_eq!(noise.sampled_fault_history().unwrap(), &history);
        let catalog: FaultCatalog = noise.fault_catalog().unwrap().clone().into();
        let history: FaultHistory = history.into();
        assert_eq!(catalog.len(), 6);
        let states = catalog.leakage_from_history(&history);
        assert_eq!(states[&1], vec![false]);
        assert_eq!(states[&2], vec![true]);
        assert_eq!(states[&3], vec![true]);
        assert_eq!(states[&4], vec![false]);
        assert_eq!(states[&5], vec![false]);

        // P(leak)=0.3; both gates before reset are skipped while leaked and
        // have P(NoFault)=1. The gate after reset has P(NoFault)=0.8.
        assert_close(catalog.fault_history_probability(&history), 0.3 * 1.0 * 1.0 * 0.8);

        // Adjacent levels share leakage even when their gate probabilities differ.
        let mut other = catalog.clone();
        if let FaultCatalog::General(general) = &mut other {
            for site in std::sync::Arc::make_mut(&mut general.sites) {
                if site.kind == GeneralFaultSiteKind::SingleQubit {
                    for outcome in std::sync::Arc::make_mut(&mut site.outcomes) {
                        outcome.log_probability_if_not_leaked = if outcome.label == "NoFault" {
                            0.6_f64.ln()
                        } else {
                            outcome.log_probability_if_not_leaked + 2.0_f64.ln()
                        };
                    }
                }
            }
        }
        let expected = catalog.fault_history_log_probability(&history)
            - other.fault_history_log_probability(&history);
        assert_close(catalog.fault_catalog_log_probability_ratio(&other, &history), expected);

        // A different qubit mapping must use its own leakage reconstruction.
        if let FaultCatalog::General(general) = &mut other {
            std::sync::Arc::make_mut(&mut general.sites)[3].qubits = vec![1];
            general.rebuild_qubit_leakage_histories();
        }
        let different_mapping = catalog.fault_history_log_probability(&history)
            - other.fault_history_log_probability(&history);
        assert_ne!(expected, different_mapping);
        assert_close(catalog.fault_catalog_log_probability_ratio(&other, &history), different_mapping);
    }

}
