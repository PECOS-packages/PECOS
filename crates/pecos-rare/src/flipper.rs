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

use pecos_engines::faults::{FaultCatalog, FaultHistory, FaultSite};
use pecos_engines::noise::general::GeneralLeakageState;
use pecos_random::{PecosRng, RngExt};

/// Initialize the leakage state for the given fault catalog and history
/// 
/// # Arguments
/// * `catalog` - The fault catalog describing the system.
/// * `history` - The fault history to initialize the leakage state with.
/// * `leakage` - The optional leakage state to be initialized.
/// 
/// # Panics
/// Panics if the fault catalog and history are produced by different or unsupported noise models
fn initialize_leakage(
    catalog: &FaultCatalog,
    history: &FaultHistory,
    leakage: &mut Option<GeneralLeakageState>,
) {
    match (catalog, history) {
        (FaultCatalog::General(catalog), FaultHistory::General(history)) => {
            leakage.get_or_insert_with(|| GeneralLeakageState::new(catalog, history));
        }
        (FaultCatalog::Depolarizing(_), FaultHistory::Depolarizing(_)) => {}
        _ => panic!("Fault history and catalog were produced by different noise models"),
    }
}

/// Updates the leakage state for a specific site based on its current outcome
/// 
/// # Arguments
/// * `catalog` - The fault catalog describing the system.
/// * `site_index` - The index of the site to update.
/// * `history` - The fault history containing the outcomes.
/// * `leakage` - The optional leakage state to be updated.
/// 
/// # Panics
/// Panics if the fault catalog and history are produced by different or unsupported noise models.
fn update_leakage(
    catalog: &FaultCatalog,
    site_index: usize,
    history: &FaultHistory,
    leakage: &mut Option<GeneralLeakageState>,
) {
    if let (Some(state), FaultCatalog::General(catalog), FaultHistory::General(history)) =
        (leakage, catalog, history)
    {
        // Find the outcome for the given site
        let uid = catalog.sites[site_index].uid;
        let outcome = history.binary_search_by_key(&uid, |fault| fault.site_uid)
            .ok().map(|index| history[index].outcome);

        // Update the leakage state with the found outcome
        state.update_outcome(catalog, site_index, outcome);
    }
}

/// Returns a random integer between 0 and the provided upper bound
pub fn random_int(rng: &mut PecosRng, upper_bound: u64) -> u64 {
    let invalid_threshold = upper_bound.wrapping_neg() % upper_bound;
    let mut bit = rng.next_u64();
    while bit < invalid_threshold {
        bit = rng.next_u64();
    }
    bit % upper_bound
}

/// A proposal and the probabilities evaluated with its evolving leakage cache.
/// The candidate cache is committed separately, after final acceptance.
pub struct FaultProposal {
    pub history: FaultHistory,
    pub log_hastings_correction: f64,
    pub current_log_probability: f64,
    pub proposed_log_probability: f64,
    leakage: Option<GeneralLeakageState>,
}

/// Accepted leakage state for one chain. Proposals update a copy and commit only
/// after final acceptance. Catalog snapshots share their immutable storage.
#[derive(Default)]
pub struct FaultProposalCache {
    catalog: Option<FaultCatalog>,
    history: Option<FaultHistory>,
    leakage: Option<GeneralLeakageState>,
    requires_measurements: bool,
}

impl FaultProposalCache {
    fn prepare(&mut self, catalog: &FaultCatalog, history: &FaultHistory) {
        // Arc identity detects catalog replacement, including copy-on-write edits.
        let same_catalog = match (&self.catalog, catalog) {
            (Some(FaultCatalog::General(a)), FaultCatalog::General(b)) => {
                std::sync::Arc::ptr_eq(&a.sites, &b.sites)
                    && std::sync::Arc::ptr_eq(&a.qubit_leakage_histories, &b.qubit_leakage_histories)
            }
            (Some(FaultCatalog::Depolarizing(a)), FaultCatalog::Depolarizing(b)) => {
                std::sync::Arc::ptr_eq(&a.sites, &b.sites)
            }
            _ => false,
        };
        let same_structure = same_catalog || self.catalog.as_ref()
            .is_some_and(|previous| previous.has_same_leakage_structure(catalog));
        if !same_structure || self.history.as_ref() != Some(history) {
            // Also handles external history changes, such as stabilizer moves.
            self.leakage = None;
            initialize_leakage(catalog, history, &mut self.leakage);
            self.history = Some(history.clone());
        }
        if !same_catalog {
            self.requires_measurements = catalog.requires_measurements();
            self.catalog = Some(catalog.clone());
        }
    }

    /// Commit after both the Metropolis test and logical-failure check accept.
    /// Dropping a rejected proposal leaves this cache unchanged.
    pub fn accept(&mut self, proposal: FaultProposal) -> FaultHistory {
        self.history = Some(proposal.history.clone());
        self.leakage = proposal.leakage;
        proposal.history
    }
}

/// Enum representing different types of fault flippers.
#[derive(Debug, Clone, PartialEq)]
pub enum FaultFlipper {
    BasicSingle(BasicSingleFaultFlipper),
    WeightedSingle(WeightedSingleFaultFlipper),
    BasicSubregion(BasicSubregionFaultFlipper),
    WeightedSubregion(WeightedSubregionFaultFlipper),
}

impl FaultFlipper {
    #[must_use]
    pub fn new_basic(fault_catalog: FaultCatalog) -> Self {
        Self::BasicSingle(BasicSingleFaultFlipper::new(fault_catalog))
    }

    #[must_use]
    pub fn new_basic_subregion(fault_catalog: FaultCatalog, region_probability: f64) -> Self {
        Self::BasicSubregion(BasicSubregionFaultFlipper::new(fault_catalog, region_probability))
    }

    #[must_use]
    pub fn new_weighted(fault_catalog: FaultCatalog) -> Self {
        Self::WeightedSingle(WeightedSingleFaultFlipper::new(fault_catalog))
    }

    #[must_use]
    pub fn new_weighted_subregion(fault_catalog: FaultCatalog, region_probability: f64) -> Self {
        Self::WeightedSubregion(WeightedSubregionFaultFlipper::new(fault_catalog, region_probability))
    }

    pub fn set_seed(&mut self, seed: u64) {
        match self {
            Self::BasicSingle(flipper) => flipper.set_seed(seed),
            Self::WeightedSingle(flipper) => flipper.set_seed(seed),
            Self::BasicSubregion(flipper) => flipper.set_seed(seed),
            Self::WeightedSubregion(flipper) => flipper.set_seed(seed),
        }
    }

    /// Draws the next random f64 from the seeded flipper's RNG.
    pub fn next_f64(&mut self) -> f64 {
        let rng = match self {
            Self::BasicSingle(flipper) => &mut flipper.rng,
            Self::WeightedSingle(flipper) => &mut flipper.rng,
            Self::BasicSubregion(flipper) => &mut flipper.rng,
            Self::WeightedSubregion(flipper) => &mut flipper.rng,
        };
        rng.as_mut().expect("Flipper must be seeded").next_f64()
    }

    /// Get a random integer via `random_range` from the seeded flipper's RNG.
    pub fn random_range(&mut self, range: std::ops::Range<usize>) -> usize {
        let rng = match self {
            Self::BasicSingle(f) => &mut f.rng,
            Self::WeightedSingle(f) => &mut f.rng,
            Self::BasicSubregion(f) => &mut f.rng,
            Self::WeightedSubregion(f) => &mut f.rng,
        };

        rng.as_mut()
            .expect("Flipper must be seeded")
            .random_range(range)
    }

    pub fn random_flip_and_ratio(&mut self, history: &FaultHistory) -> (FaultHistory, f64) {
        match self {
            Self::BasicSingle(flipper) => flipper.random_flip_and_ratio(history),
            Self::WeightedSingle(flipper) => flipper.random_flip_and_ratio(history),
            Self::BasicSubregion(flipper) => flipper.random_flip_and_ratio(history),
            Self::WeightedSubregion(flipper) => flipper.random_flip_and_ratio(history),
        }
    }

    pub fn random_flip_and_log_ratio(&mut self, history: &FaultHistory) -> (FaultHistory, f64) {
        match self {
            Self::BasicSingle(flipper) => flipper.random_flip_and_log_ratio(history),
            Self::WeightedSingle(flipper) => flipper.random_flip_and_log_ratio(history),
            Self::BasicSubregion(flipper) => flipper.random_flip_and_log_ratio(history),
            Self::WeightedSubregion(flipper) => flipper.random_flip_and_log_ratio(history),
        }
    }

    /// Performs a random fault flip then evaluates the resulting fault history probabilities
    pub fn random_flip_with_probabilities(&mut self, history: &FaultHistory) -> FaultProposal {
        self.try_random_flip_with_probabilities(history, &mut FaultProposalCache::default())
            .expect("Measurement-dependent probabilities are not supported by fault proposals")
    }

    /// Reuse a chain's accepted leakage state; report unsupported channels before
    /// drawing randomness. Measurement requirements are checked once per catalog.
    pub fn try_random_flip_with_probabilities(
        &mut self,
        history: &FaultHistory,
        cache: &mut FaultProposalCache,
    ) -> Result<FaultProposal, &'static str> {
        cache.prepare(self.catalog(), history);
        if cache.requires_measurements {
            return Err("Measurement-dependent probabilities are not yet supported by metropolis_step");
        }
        let mut leakage = cache.leakage.clone();

        // Compute the log-probability of the current history
        let current_log_probability = self.catalog()
            .fault_history_log_probability_with_leakage(history, None, leakage.as_ref());

        // Get the flip and hastings correction from the flippers
        let (proposed, log_hastings_correction) = match self {
            Self::BasicSingle(f) => f.random_flip_with_leakage(history, &mut leakage),
            Self::WeightedSingle(f) => f.random_flip_with_leakage(history, &mut leakage),
            Self::BasicSubregion(f) => f.random_flip_with_leakage(history, &mut leakage),
            Self::WeightedSubregion(f) => f.random_flip_with_leakage(history, &mut leakage),
        };

        // Compute the log-probability of the proposed history
        let proposed_log_probability = self.catalog()
            .fault_history_log_probability_with_leakage(&proposed, None, leakage.as_ref());

        // Return the result
        Ok(FaultProposal {
            history: proposed,
            log_hastings_correction,
            current_log_probability,
            proposed_log_probability,
            leakage,
        })
    }

    /// Access the fault catalog associated with this flipper.
    fn catalog(&self) -> &FaultCatalog {
        match self {
            Self::BasicSingle(f) => &f.fault_catalog,
            Self::WeightedSingle(f) => &f.fault_catalog,
            // Use the same catalog that actually samples and updates leakage.
            Self::BasicSubregion(f) => &f.site_flipper.fault_catalog,
            Self::WeightedSubregion(f) => &f.site_flipper.fault_catalog,
        }
    }

    /// Reject histories impossible for every measurement context before replay.
    pub fn has_possible_support(&self, history: &FaultHistory) -> bool {
        self.catalog().has_possible_support(history)
    }

    pub fn requires_measurements(&self) -> bool {
        self.catalog().requires_measurements()
    }

    pub fn log_probability_ratio(
        &self,
        history_a: &FaultHistory,
        history_b: &FaultHistory,
        measurements_a: Option<&[bool]>,
        measurements_b: Option<&[bool]>,
    ) -> f64 {
        self.catalog().fault_histories_log_probability_ratio_with_measurements(
            history_a, history_b, measurements_a, measurements_b,
        )
    }
}

/// Simplest single site fault flipper
/// where a site is chosen at random and then
/// a new event is chosen entirely at random
/// with no respect given to the relative probabilities
/// of events
#[derive(Debug, Clone, PartialEq)]
pub struct BasicSingleFaultFlipper {
    pub rng: Option<PecosRng>,
    pub fault_catalog: FaultCatalog,
}

impl BasicSingleFaultFlipper {
    #[must_use]
    pub fn new(fault_catalog: FaultCatalog) -> Self {
        Self {
            rng: None,
            fault_catalog,
        }
    }

    /// Set the seed for the random number generator used by the flipper.
    /// 
    /// # Arguments
    /// * `seed` - The seed value to initialize the RNG.
    pub fn set_seed(&mut self, seed: u64) {
        self.rng = Some(PecosRng::seed_from_u64(seed));
    }

    /// Randomly select a site index from the fault catalog.
    /// 
    /// # Panics
    /// Panics if the fault flipper seed has not been set or if the fault catalog is empty.
    fn random_site_index(&mut self) -> usize {
        let rng = self
            .rng
            .as_mut()
            .expect("Set the fault flipper seed before requesting a flip");
        let nsite = self.fault_catalog.len() as u64;
        assert!(nsite > 0, "Cannot flip a fault in an empty catalog");
        random_int(rng, nsite) as usize
    }

    /// Randomly flip the outcome of a history at a specified site
    /// Returns the new fault history with the randomly selected outcome
    /// The returned ratio is the log of the hastings correction factor for proposal asymmetry
    ///
    /// # Arguments
    /// * `site_index` - The index of the site to flip.
    /// * `history` - The fault history to modify.
    /// * `leakage` - The optional leakage state to be updated.
    ///
    /// # Returns
    /// A tuple containing the new fault history and the log of the Hastings correction factor for proposal asymmetry.
    fn random_flip_and_log_ratio_at_site(
        &mut self,
        site_index: usize,
        history: &FaultHistory,
        leakage: &mut Option<GeneralLeakageState>,
    ) -> (FaultHistory, f64) {
        // Initialize the leakage state with the current history
        initialize_leakage(&self.fault_catalog, history, leakage);
        let site = self.fault_catalog.site_at(site_index);

        // Grab all the outcomes
        let outcomes = site
            .outcomes()
            .into_iter()
            .collect::<Vec<_>>();
        assert!(!outcomes.is_empty(), "Fault site has no alternative outcome");

        // Select a new random outcome
        let rng = self
            .rng
            .as_mut()
            .expect("Set the fault flipper seed before requesting a flip");
        let chosen_idx = random_int(rng, outcomes.len() as u64) as usize;
        let chosen_outcome = &outcomes[chosen_idx];

        // Get the new history with the randomly selected outcome
        let proposed = history.with_outcome(&site, chosen_outcome.label());
        update_leakage(&self.fault_catalog, site_index, &proposed, leakage);
        (proposed, 0.0)
    }

    /// Randomly flip the outcome of a history at a random site
    /// Returns the new fault history with the randomly selected outcome
    pub fn random_flip_and_log_ratio(&mut self, history: &FaultHistory) -> (FaultHistory, f64) {
        self.random_flip_with_leakage(history, &mut None)
    }

    /// Perform a random flip with a provided leakage state
    fn random_flip_with_leakage(
        &mut self,
        history: &FaultHistory,
        leakage: &mut Option<GeneralLeakageState>,
    ) -> (FaultHistory, f64) {
        let site_index = self.random_site_index();
        self.random_flip_and_log_ratio_at_site(site_index, history, leakage)
    }

    /// Randomly flip the outcome of a history at a random site
    /// Returns the new fault history with the randomly selected outcome
    /// The returned ratio is the hastings correction factor for proposal asymmetry
    pub fn random_flip_and_ratio(&mut self, history: &FaultHistory) -> (FaultHistory, f64) {
        let (new_history, log_ratio) = self.random_flip_and_log_ratio(history);
        (new_history, log_ratio.exp())
    }
}

/// Simplest Subregion fault flipper
/// chooses regions to resample based on a region probability
/// sites chosen for the region are then resampled uniformly
/// from the possible sites without regard for the relative
/// event probabilities.
#[derive(Debug, Clone, PartialEq)]
pub struct BasicSubregionFaultFlipper {
    pub rng: Option<PecosRng>,
    pub region_probability: f64,
    site_flipper: BasicSingleFaultFlipper,
}

impl BasicSubregionFaultFlipper {
    #[must_use]
    pub fn new(fault_catalog: FaultCatalog, region_probability: f64) -> Self {
        let site_flipper = BasicSingleFaultFlipper::new(fault_catalog);
        Self {
            rng: None,
            region_probability,
            site_flipper,
        }
    }

    /// The single catalog used for both sampling and probability evaluation.
    pub fn fault_catalog(&self) -> &FaultCatalog {
        &self.site_flipper.fault_catalog
    }

    /// Update the same catalog used by the per-site flipper.
    pub fn fault_catalog_mut(&mut self) -> &mut FaultCatalog {
        &mut self.site_flipper.fault_catalog
    }

    pub fn set_seed(&mut self, seed: u64) {
    // Generate seeds for the two random streams.
    let mut seed_rng = PecosRng::seed_from_u64(seed);

    let region_seed = seed_rng.next_u64();
    let outcome_seed = seed_rng.next_u64();

    self.rng = Some(PecosRng::seed_from_u64(region_seed));
    self.site_flipper.set_seed(outcome_seed);
    }

    pub fn random_flip_and_log_ratio(&mut self, history: &FaultHistory) -> (FaultHistory, f64) {
        self.random_flip_with_leakage(history, &mut None)
    }

    /// Perform a random flip with a provided leakage state
    fn random_flip_with_leakage(
        &mut self,
        history: &FaultHistory,
        leakage: &mut Option<GeneralLeakageState>,
    ) -> (FaultHistory, f64) {
        let mut new_history = history.clone();
        let mut ratio: f64 = 0.0;

        // Loop through all sites and randomly select sites to flip
        for site_index in 0..self.site_flipper.fault_catalog.len(){
            let mut ratio_contribution = 0.0;
            let random_value = self.rng
                .as_mut()
                .expect("Set the fault flipper seed before requesting a flip")
                .next_f64();

            // Randomly choose whether to flip the site
            if random_value < self.region_probability{
                (new_history, ratio_contribution) = self.site_flipper.random_flip_and_log_ratio_at_site(site_index, &new_history, leakage);
            }
            ratio += ratio_contribution;
        }
        (new_history, ratio)
    }

    /// Return the reverse/forward proposal ratio, without target probabilities.
    pub fn random_flip_and_ratio(&mut self, history: &FaultHistory) -> (FaultHistory, f64) {
        let (history, log_ratio) = self.random_flip_and_log_ratio(history);
        (history, log_ratio.exp())
    }

    pub fn random_flip(&mut self, history: &FaultHistory) -> FaultHistory {
        let (new_history, _) = self.random_flip_and_ratio(history);
        new_history
    }
}

/// Single-site proposals weighted by probabilities conditioned on incoming leakage.
#[derive(Debug, Clone, PartialEq)]
pub struct WeightedSingleFaultFlipper {
    pub rng: Option<PecosRng>,
    pub fault_catalog: FaultCatalog,
}

impl WeightedSingleFaultFlipper {
    #[must_use]
    pub fn new(fault_catalog: FaultCatalog) -> Self {
        Self {
            rng: None,
            fault_catalog,
        }
    }

    pub fn set_seed(&mut self, seed: u64) {
        self.rng = Some(PecosRng::seed_from_u64(seed));
    }

    fn random_site_index(&mut self) -> usize {
        let rng = self
            .rng
            .as_mut()
            .expect("Set the fault flipper seed before requesting a flip");
        let nsite = self.fault_catalog.len() as u64;
        assert!(nsite > 0, "Cannot flip a fault in an empty catalog");
        random_int(rng, nsite) as usize
    }

    fn random_flip_and_log_ratio_at_site(
        &mut self,
        site_index: usize,
        history: &FaultHistory,
        leakage: &mut Option<GeneralLeakageState>,
    ) -> (FaultHistory, f64) {
        initialize_leakage(&self.fault_catalog, history, leakage);
        let site = self.fault_catalog.site_at(site_index);
        let incoming = match leakage.as_ref() {
            Some(state) => state.incoming_at_site(site_index),
            None => &[false; 2][..site.qubits().len()],
        };

        // Compute the proposal correction using leakage before this site's flip.
        let (proposed, correction) = self.random_flip_and_log_ratio_with_leakage(
            &site, history, incoming);
        update_leakage(&self.fault_catalog, site_index, &proposed, leakage);
        (proposed, correction)
    }

    /// Reuse incoming leakage reconstructed for the current proposal history.
    fn random_flip_and_log_ratio_with_leakage(
        &mut self,
        site: &FaultSite,
        history: &FaultHistory,
        leakage: &[bool],
    ) -> (FaultHistory, f64) {
        // Reuse the site already selected by index; no UID lookup or second clone.
        // Grab all the outcomes
        assert!(site.iter_outcomes().next().is_some(), "Fault site has no outcomes");

        // Now figure out the probabilities of each outcome given the leakage state
        let mut total = 0.0;
        for outcome in site.iter_outcomes() {
            total += outcome.probability(leakage, None);
        }
        assert!(total > 0.0, "Fault site has no positive-probability outcomes");

        // Select a random outcome weighted by its probability
        let rng = self.rng.as_mut().expect("Set the fault flipper seed before requesting a flip");
        let threshold = rng.next_f64() * total;
        let mut cumulative = 0.0;
        let mut chosen = None;
        for outcome in site.iter_outcomes() {
            let probability = outcome.probability(leakage, None);
            if probability > 0.0 {
                chosen = Some(outcome);
                cumulative += probability;
                if threshold < cumulative {
                    break;
                }
            }
        }

        let chosen = chosen.expect("Positive total probability guarantees an outcome");

        // Figure out the current outcome at this site in the history
        let current_label = history.iter()
            .find(|fault| fault.site_uid() == site.uid())
            .map_or("NoFault", |fault| fault.outcome_label());
        let current = site.iter_outcomes().find(|outcome| outcome.label() == current_label)
            .expect("Current outcome must belong to its site");

        // Compute the hastings correction
        let log_correction = current.log_probability(leakage, None) - chosen.log_probability(leakage, None);

        // Return the result
        (history.with_outcome(site, chosen.label()), log_correction)
    }

    /// Randomly flip the outcome of a history at a random site
    /// Returns the new fault history with the randomly selected outcome
    pub fn random_flip_and_log_ratio(&mut self, history: &FaultHistory) -> (FaultHistory, f64) {
        self.random_flip_with_leakage(history, &mut None)
    }

    /// Perform a random flip with a provided leakage state
    fn random_flip_with_leakage(
        &mut self,
        history: &FaultHistory,
        leakage: &mut Option<GeneralLeakageState>,
    ) -> (FaultHistory, f64) {
        let site_index = self.random_site_index();
        self.random_flip_and_log_ratio_at_site(site_index, history, leakage)
    }

    /// Randomly flip the outcome of a history at a random site
    /// Returns the new fault history with the randomly selected outcome
    /// The returned ratio is the hastings correction factor for proposal asymmetry
    pub fn random_flip_and_ratio(&mut self, history: &FaultHistory) -> (FaultHistory, f64) {
        let (new_history, log_ratio) = self.random_flip_and_log_ratio(history);
        (new_history, log_ratio.exp())
    }
}

/// Resamples a random subset using leakage-conditioned outcome probabilities.
/// Ascending and descending sweeps are equally likely, pairing each proposal
/// path with its reverse so that single-site log corrections can be summed.
#[derive(Debug, Clone, PartialEq)]
pub struct WeightedSubregionFaultFlipper {
    pub rng: Option<PecosRng>,
    pub region_probability: f64,
    site_flipper: WeightedSingleFaultFlipper,
}

impl WeightedSubregionFaultFlipper {
    #[must_use]
    pub fn new(fault_catalog: FaultCatalog, region_probability: f64) -> Self {
        let site_flipper = WeightedSingleFaultFlipper::new(fault_catalog);
        Self {
            rng: None,
            region_probability,
            site_flipper,
        }
    }

    /// The single catalog used for both sampling and probability evaluation.
    pub fn fault_catalog(&self) -> &FaultCatalog {
        &self.site_flipper.fault_catalog
    }

    /// Update the same catalog used by the per-site flipper.
    pub fn fault_catalog_mut(&mut self) -> &mut FaultCatalog {
        &mut self.site_flipper.fault_catalog
    }

    pub fn set_seed(&mut self, seed: u64) {
        // Generate seeds for the two random streams.
        let mut seed_rng = PecosRng::seed_from_u64(seed);

        let region_seed = seed_rng.next_u64();
        let outcome_seed = seed_rng.next_u64();

        self.rng = Some(PecosRng::seed_from_u64(region_seed));
        self.site_flipper.set_seed(outcome_seed);
    }

    fn randomly_select_sites(&mut self) -> Vec<usize> {
        // Validate here because callers can change the public field after construction.
        assert!((0.0..=1.0).contains(&self.region_probability),
            "Region probability must be finite and between zero and one");
        let mut selected_sites = Vec::new();
        for site_index in 0..self.site_flipper.fault_catalog.len() {
            let random_value = self.rng
                .as_mut()
                .expect("Set the fault flipper seed before requesting a flip")
                .next_f64();
            if random_value < self.region_probability {
                selected_sites.push(site_index);
            }
        }

        // Pair each sweep with an equally likely reverse-order sweep. This is
        // required for summing local corrections when leakage changes along the path.
        if self.rng.as_mut().expect("Set the fault flipper seed before requesting a flip").next_f64() < 0.5 {
            selected_sites.reverse();
        }
        selected_sites
    }

    /// Flips a whole region according to `region_probability`
    /// and returns the new history as well as the history
    /// log reverse/forward proposal ratio (without target probabilities).
    pub fn random_flip_and_log_ratio(&mut self, history: &FaultHistory) -> (FaultHistory, f64) {
        self.random_flip_with_leakage(history, &mut None)
    }

    /// Perform a random flip with a provided leakage state.
    fn random_flip_with_leakage(
        &mut self,
        history: &FaultHistory,
        leakage: &mut Option<GeneralLeakageState>,
    ) -> (FaultHistory, f64) {
        let mut new_history = history.clone();
        let mut ratio: f64 = 0.0;

        let selected_sites = self.randomly_select_sites();
        for site_index in selected_sites {
            let (proposed_history, ratio_contribution) = self.site_flipper
                .random_flip_and_log_ratio_at_site(site_index, &new_history, leakage);
            new_history = proposed_history;
            ratio += ratio_contribution;
        }

        (new_history, ratio)
    }

    /// Return the reverse/forward proposal ratio, without target probabilities.
    pub fn random_flip_and_ratio(&mut self, history: &FaultHistory) -> (FaultHistory, f64) {
        let (history, log_ratio) = self.random_flip_and_log_ratio(history);
        (history, log_ratio.exp())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pecos_engines::{ByteMessage, DepolarizingNoiseModel};
    use pecos_engines::noise::general::GeneralNoiseModel;

    #[test]
    fn persistent_cache_matches_reconstruction_after_acceptance_and_rejection() {
        let input = ByteMessage::quantum_operations_builder()
            .pz(&[0]).pz(&[1]).h(&[0]).cx(&[(0, 1)]).h(&[1]).build();
        let mut model = GeneralNoiseModel::builder()
            .with_p_prep(0.3).with_prep_leak_ratio(0.5)
            .with_p1(0.3).with_p1_emission_ratio(0.5)
            .with_p2(0.3).with_p2_emission_ratio(0.5)
            .with_p1_seepage_prob(0.5).with_p2_seepage_prob(0.5)
            .with_leakage_scale(1.0).build();
        model.set_catalog_faults_enabled(true);
        model.apply_noise_on_start(&input).unwrap();
        let catalog: FaultCatalog = model.fault_catalog().unwrap().clone().into();
        let mut flipper = FaultFlipper::new_weighted_subregion(catalog.clone(), 1.0);
        flipper.set_seed(42);
        let mut cache = FaultProposalCache::default();
        let mut history = FaultHistory::General(Vec::new());
        let mut rejected_leakage_change = false;
        for step in 0..128 {
            let mut reference = flipper.clone();
            let expected = reference.random_flip_with_probabilities(&history);
            let actual = flipper.try_random_flip_with_probabilities(&history, &mut cache).unwrap();
            assert_eq!(actual.history, expected.history);
            assert_eq!(actual.log_hastings_correction, expected.log_hastings_correction);
            assert_eq!(actual.current_log_probability, expected.current_log_probability);
            assert_eq!(actual.proposed_log_probability, expected.proposed_log_probability);
            assert_eq!(actual.leakage, expected.leakage);
            if step % 2 == 0 && actual.proposed_log_probability.is_finite() {
                history = cache.accept(actual);
            } else {
                for index in 0..catalog.len() {
                    rejected_leakage_change |= actual.leakage.as_ref().unwrap().incoming_at_site(index)
                        != cache.leakage.as_ref().unwrap().incoming_at_site(index);
                }
                // Both probability rejection and logical-failure rejection discard
                // the candidate without committing its leakage state.
                drop(actual);
                assert_eq!(cache.history.as_ref(), Some(&history));
            }
        }
        assert!(rejected_leakage_change);

        // External history changes must rebuild the accepted cache.
        history = FaultHistory::General(Vec::new());
        cache.prepare(&catalog, &history);
        let FaultCatalog::General(general) = &catalog else { unreachable!() };
        assert_eq!(cache.leakage.as_ref().unwrap(), &GeneralLeakageState::new(general, &[]));

        // A new catalog with different qubits must also rebuild it.
        let mut changed = catalog.clone();
        let FaultCatalog::General(general) = &mut changed else { unreachable!() };
        for site in std::sync::Arc::make_mut(&mut general.sites) {
            for qubit in &mut site.qubits { *qubit += 10; }
        }
        general.rebuild_qubit_leakage_histories();
        cache.prepare(&changed, &history);
        let FaultCatalog::General(general) = &changed else { unreachable!() };
        assert_eq!(cache.leakage.as_ref().unwrap(), &GeneralLeakageState::new(general, &[]));

        // A probability-only edit retains leakage but refreshes channel validation.
        let mut changed = changed.clone();
        let FaultCatalog::General(general) = &mut changed else { unreachable!() };
        let site = &mut std::sync::Arc::make_mut(&mut general.sites)[0];
        std::sync::Arc::make_mut(&mut site.outcomes)[0]
            .log_probability_if_not_leaked_measured_one = Some(-123.0);
        let previous = cache.leakage.clone();
        let mut flipper = FaultFlipper::new_weighted(changed);
        assert!(flipper.try_random_flip_with_probabilities(&history, &mut cache).is_err());
        assert_eq!(cache.leakage, previous);
    }

    #[test]
    fn subregion_catalog_updates_are_used_for_proposals_and_probabilities() {
        let input = ByteMessage::quantum_operations_builder().h(&[0]).build();
        let original: FaultCatalog = DepolarizingNoiseModel::new_uniform(0.1)
            .build_fault_catalog_from_message(&input).unwrap().into();
        let replacement: FaultCatalog = DepolarizingNoiseModel::new_uniform(0.2)
            .build_fault_catalog_from_message(&input).unwrap().into();
        for weighted in [false, true] {
            let mut updated = if weighted {
                let mut flipper = WeightedSubregionFaultFlipper::new(original.clone(), 1.0);
                *flipper.fault_catalog_mut() = replacement.clone();
                assert_eq!(flipper.fault_catalog(), &replacement);
                FaultFlipper::WeightedSubregion(flipper)
            } else {
                let mut flipper = BasicSubregionFaultFlipper::new(original.clone(), 1.0);
                *flipper.fault_catalog_mut() = replacement.clone();
                assert_eq!(flipper.fault_catalog(), &replacement);
                FaultFlipper::BasicSubregion(flipper)
            };
            let mut reference = if weighted {
                FaultFlipper::new_weighted_subregion(replacement.clone(), 1.0)
            } else {
                FaultFlipper::new_basic_subregion(replacement.clone(), 1.0)
            };
            updated.set_seed(42);
            reference.set_seed(42);
            let history = FaultHistory::Depolarizing(Vec::new());
            for _ in 0..32 {
                let actual = updated.random_flip_with_probabilities(&history);
                let expected = reference.random_flip_with_probabilities(&history);
                assert_eq!(actual.history, expected.history);
                assert_eq!(actual.log_hastings_correction, expected.log_hastings_correction);
                assert_eq!(actual.proposed_log_probability, expected.proposed_log_probability);
                assert_eq!(updated.log_probability_ratio(&actual.history, &history, None, None),
                    reference.log_probability_ratio(&actual.history, &history, None, None));
            }
        }
    }

    #[test]
    fn cached_subregion_matches_reconstruction_after_every_draw() {
        let input = ByteMessage::quantum_operations_builder()
            .pz(&[0]).pz(&[1]).h(&[0]).cx(&[(0, 1)]).h(&[1])
            .pz(&[0]).h(&[0]).build();
        let mut catalogs: Vec<FaultCatalog> = Vec::new();
        catalogs.push(DepolarizingNoiseModel::new_uniform(0.1)
            .build_fault_catalog_from_message(&input).unwrap().into());
        for probability in [0.0, 0.3] {
            let mut model = GeneralNoiseModel::builder()
                .with_p_prep(probability).with_prep_leak_ratio(0.5)
                .with_p1(probability).with_p1_emission_ratio(0.5)
                .with_p2(probability).with_p2_emission_ratio(0.5)
                .with_p1_seepage_prob(0.5).with_p2_seepage_prob(0.5)
                .with_leakage_scale(1.0).build();
            model.set_catalog_faults_enabled(true);
            model.apply_noise_on_start(&input).unwrap();
            catalogs.push(model.fault_catalog().unwrap().clone().into());
        }
        for catalog in catalogs {
            for mut flipper in [
                FaultFlipper::new_basic(catalog.clone()),
                FaultFlipper::new_weighted(catalog.clone()),
                FaultFlipper::new_basic_subregion(catalog.clone(), 1.0),
                FaultFlipper::new_weighted_subregion(catalog.clone(), 1.0),
                FaultFlipper::new_weighted_subregion(catalog.clone(), 0.0),
            ] {
                let mut history = match &catalog {
                    FaultCatalog::Depolarizing(_) => FaultHistory::Depolarizing(Vec::new()),
                    FaultCatalog::General(_) => FaultHistory::General(Vec::new()),
                };
                flipper.set_seed(42);
                for _ in 0..32 {
                    // Compare against full reconstruction and the original proposal API.
                    let mut reference = flipper.clone();
                    let (expected, correction) = reference.random_flip_and_log_ratio(&history);
                    let proposal = flipper.random_flip_with_probabilities(&history);
                    assert_eq!(proposal.history, expected);
                    assert_eq!(proposal.log_hastings_correction, correction);
                    assert_eq!(proposal.current_log_probability,
                        catalog.fault_history_log_probability(&history));
                    assert_eq!(proposal.proposed_log_probability,
                        catalog.fault_history_log_probability(&proposal.history));
                    // Simulate rejection: the next call must still use the old history.
                    if proposal.proposed_log_probability.is_finite() {
                        history = proposal.history;
                    }
                }
            }
            // Both per-site implementations must leave the cache consistent with
            // their returned history, including after unsupported basic proposals.
            for weighted in [false, true] {
                let mut basic = BasicSingleFaultFlipper::new(catalog.clone());
                let mut weighted_flipper = WeightedSingleFaultFlipper::new(catalog.clone());
                basic.set_seed(42);
                weighted_flipper.set_seed(42);
                let mut history = match &catalog {
                    FaultCatalog::Depolarizing(_) => FaultHistory::Depolarizing(Vec::new()),
                    FaultCatalog::General(_) => FaultHistory::General(Vec::new()),
                };
                let mut leakage = None;
                for sweep in 0..8 {
                    for position in 0..catalog.len() {
                        let index = if sweep % 2 == 0 {
                            position
                        } else {
                            catalog.len() - 1 - position
                        };
                        let (proposed, _) = if weighted {
                            weighted_flipper.random_flip_and_log_ratio_at_site(
                                index, &history, &mut leakage)
                        } else {
                            basic.random_flip_and_log_ratio_at_site(
                                index, &history, &mut leakage)
                        };
                        history = proposed;
                        match (&catalog, &history) {
                            (FaultCatalog::General(general), FaultHistory::General(faults)) => {
                                assert_eq!(leakage.as_ref().unwrap(),
                                    &GeneralLeakageState::new(general, faults));
                            }
                            _ => assert!(leakage.is_none()),
                        }
                    }
                }
            }
            for region_probability in [0.0, 0.2, 1.0] {
                let mut history = match &catalog {
                    FaultCatalog::Depolarizing(_) => FaultHistory::Depolarizing(Vec::new()),
                    FaultCatalog::General(_) => FaultHistory::General(Vec::new()),
                };
                for seed in 0..64 {
                    let mut cached = WeightedSubregionFaultFlipper::new(
                        catalog.clone(), region_probability);
                    cached.set_seed(seed);
                    let mut reference = cached.clone();
                    let mut expected = history.clone();
                    let mut expected_ratio = 0.0;
                    // Reference is the original algorithm, including both sweep directions.
                    for index in reference.randomly_select_sites() {
                        let uid = catalog.site_at(index).uid();
                        let incoming = catalog.leakage_at_site(&expected, uid);
                        let (next, correction) = reference.site_flipper
                            .random_flip_and_log_ratio_with_leakage(&catalog.site_at(index), &expected, &incoming);
                        expected = next;
                        expected_ratio += correction;
                    }
                    let (actual, ratio) = cached.random_flip_and_log_ratio(&history);
                    assert_eq!(actual, expected);
                    assert_eq!(ratio, expected_ratio);
                    // Subsequent trials exercise nonempty histories, leakage, and resets.
                    if catalog.has_possible_support(&actual) {
                        history = actual;
                    }
                }
            }
        }
    }
}
