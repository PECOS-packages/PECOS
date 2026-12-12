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

use pecos_engines::faults::{FaultCatalog, FaultHistory};
use pecos_random::{PecosRng, RngExt};

/// Returns a random integer between 0 and the provided upper bound
pub fn random_int(rng: &mut PecosRng, upper_bound: u64) -> u64 {
    let invalid_threshold = upper_bound.wrapping_neg() % upper_bound;
    let mut bit = rng.next_u64();
    while bit < invalid_threshold {
        bit = rng.next_u64();
    }
    bit % upper_bound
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

    /// Reject histories impossible for every measurement context before replay.
    pub fn has_possible_support(&self, history: &FaultHistory) -> bool {
        let catalog = match self {
            Self::BasicSingle(f) => &f.fault_catalog,
            Self::WeightedSingle(f) => &f.fault_catalog,
            Self::BasicSubregion(f) => &f.fault_catalog,
            Self::WeightedSubregion(f) => &f.fault_catalog,
        };
        catalog.has_possible_support(history)
    }

    // Tools to compute history probabilities
    pub fn requires_measurements(&self) -> bool {
        match self {
            Self::BasicSingle(flipper) => flipper.fault_catalog.requires_measurements(),
            Self::WeightedSingle(flipper) => flipper.fault_catalog.requires_measurements(),
            Self::BasicSubregion(flipper) => flipper.fault_catalog.requires_measurements(),
            Self::WeightedSubregion(flipper) => flipper.fault_catalog.requires_measurements(),
        }
    }

    pub fn log_probability_ratio(
        &self,
        history_a: &FaultHistory,
        history_b: &FaultHistory,
        measurements_a: Option<&[bool]>,
        measurements_b: Option<&[bool]>,
    ) -> f64 {
        match self {
            Self::BasicSingle(flipper) => flipper.fault_catalog.fault_histories_log_probability_ratio_with_measurements(
                history_a,
                history_b,
                measurements_a,
                measurements_b,
            ),
            Self::WeightedSingle(flipper) => flipper.fault_catalog.fault_histories_log_probability_ratio_with_measurements(
                history_a,
                history_b,
                measurements_a,
                measurements_b,
            ),
            Self::BasicSubregion(flipper) => flipper.fault_catalog.fault_histories_log_probability_ratio_with_measurements(
                history_a,
                history_b,
                measurements_a,
                measurements_b,
            ),
            Self::WeightedSubregion(flipper) => flipper.fault_catalog.fault_histories_log_probability_ratio_with_measurements(
                history_a,
                history_b,
                measurements_a,
                measurements_b,
            ),
        }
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

    pub fn set_seed(&mut self, seed: u64) {
        self.rng = Some(PecosRng::seed_from_u64(seed));
    }

    fn random_site_uid(&mut self) -> usize {
        let rng = self
            .rng
            .as_mut()
            .expect("Set the fault flipper seed before requesting a flip");
        let nsite = self.fault_catalog.len() as u64;
        assert!(nsite > 0, "Cannot flip a fault in an empty catalog");
        let random_idx = random_int(rng, nsite) as usize;
        self.fault_catalog
            .sites()
            .nth(random_idx)
            .expect("Valid site index")
            .uid()
    }

    /// Randomly flip the outcome of a history at a specified site
    /// Returns the new fault history with the randomly selected outcome
    /// The returned ratio is the log of the hastings correction factor for proposal asymmetry
    fn random_flip_and_log_ratio_at_site(
        &mut self,
        site_uid: usize,
        history: &FaultHistory
    ) -> (FaultHistory, f64) {

        // Get the site and a label for the current outcome
        let site = self.fault_catalog.get_site(site_uid);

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
        (history.with_outcome(&site, chosen_outcome.label()), 0.0)
    }

    /// Randomly flip the outcome of a history at a random site
    /// Returns the new fault history with the randomly selected outcome
    pub fn random_flip_and_log_ratio(&mut self, history: &FaultHistory) -> (FaultHistory, f64) {
        let site_uid = self.random_site_uid();
        self.random_flip_and_log_ratio_at_site(site_uid, history)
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
    pub fault_catalog: FaultCatalog,
    pub region_probability: f64,
    site_flipper: BasicSingleFaultFlipper,
}

impl BasicSubregionFaultFlipper {
    #[must_use]
    pub fn new(fault_catalog: FaultCatalog, region_probability: f64) -> Self {
        let site_flipper = BasicSingleFaultFlipper::new(fault_catalog.clone());
        Self {
            rng: None,
            fault_catalog,
            region_probability,
            site_flipper,
        }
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
        let mut new_history = history.clone();
        let mut ratio: f64 = 0.0;

        // Loop through all sites and randomly select sites to flip
        for site_index in 0..self.fault_catalog.len(){
            let mut ratio_contribution = 0.0;
            let site_uid = self.fault_catalog
                .sites()
                .nth(site_index)
                .expect("Valid site index")
                .uid();
            let random_value = self.rng
                .as_mut()
                .expect("Set the fault flipper seed before requesting a flip")
                .next_f64();

            // Randomly choose whether to flip the site
            if random_value < self.region_probability{
                (new_history, ratio_contribution) = self.site_flipper.random_flip_and_log_ratio_at_site(site_uid, &new_history);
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

    fn random_site_uid(&mut self) -> usize {
        let rng = self
            .rng
            .as_mut()
            .expect("Set the fault flipper seed before requesting a flip");
        let nsite = self.fault_catalog.len() as u64;
        assert!(nsite > 0, "Cannot flip a fault in an empty catalog");
        let random_idx = random_int(rng, nsite) as usize;
        self.fault_catalog
            .sites()
            .nth(random_idx)
            .expect("Valid site index")
            .uid()
    }

    fn random_flip_and_log_ratio_at_site(
        &mut self,
        site_uid: usize,
        history: &FaultHistory,
    ) -> (FaultHistory, f64) {
        
        // Get the site and a label for the current outcome
        let site = self.fault_catalog.get_site(site_uid);

        // Grab all the outcomes
        let outcomes = site
            .outcomes()
            .into_iter()
            .collect::<Vec<_>>();
        assert!(!outcomes.is_empty(), "Fault site has no outcomes");

        // Figure out the leakage at this site
        let leakage = self.fault_catalog.leakage_at_site(history, site_uid);

        // Now figure out the probabilities of each outcome given the leakage state
        let mut total = 0.0;
        for outcome in &outcomes {
            total += outcome.probability(&leakage, None);
        }
        assert!(total > 0.0, "Fault site has no positive-probability outcomes");

        // Select a random outcome weighted by its probability
        let rng = self.rng.as_mut().expect("Set the fault flipper seed before requesting a flip");
        let threshold = rng.next_f64() * total;
        let mut cumulative = 0.0;
        let mut chosen = None;
        for outcome in &outcomes {
            let probability = outcome.probability(&leakage, None);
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
        let current = outcomes.iter().find(|outcome| outcome.label() == current_label)
            .expect("Current outcome must belong to its site");

        // Compute the hastings correction
        let log_correction = current.log_probability(&leakage, None) - chosen.log_probability(&leakage, None);

        // Return the result
        (history.with_outcome(&site, chosen.label()), log_correction)
    }

    /// Resolve a catalog position to its site UID for subregion proposals.
    fn random_flip_and_log_ratio_at_index(
        &mut self,
        site_index: usize,
        history: &FaultHistory,
    ) -> (FaultHistory, f64) {
        let site_uid = self.fault_catalog.site_at(site_index).uid();
        self.random_flip_and_log_ratio_at_site(site_uid, history)
    }

    /// Randomly flip the outcome of a history at a random site
    /// Returns the new fault history with the randomly selected outcome
    pub fn random_flip_and_log_ratio(&mut self, history: &FaultHistory) -> (FaultHistory, f64) {
        let site_uid = self.random_site_uid();
        self.random_flip_and_log_ratio_at_site(site_uid, history)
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
    pub fault_catalog: FaultCatalog,
    pub region_probability: f64,
    site_flipper: WeightedSingleFaultFlipper,
    max_fault_probability: f64,
}

impl WeightedSubregionFaultFlipper {
    #[must_use]
    pub fn new(fault_catalog: FaultCatalog, region_probability: f64) -> Self {
        let site_flipper = WeightedSingleFaultFlipper::new(fault_catalog.clone());
        Self {
            max_fault_probability: Self::max_fault_probability(&fault_catalog),
            rng: None,
            fault_catalog,
            region_probability,
            site_flipper,
        }
    }

    fn max_fault_probability(catalog: &FaultCatalog) -> f64 {
        let FaultCatalog::Depolarizing(catalog) = catalog;
        catalog.sites.iter().map(|site| {
            let mut total = 0.0;
            let mut fault_mass = 0.0;
            for outcome in site.outcomes.iter() {
                let weight = outcome.probability();
                total += weight;
                if outcome.label() != "NoFault" {
                    fault_mass += weight;
                }
            }
            fault_mass / total
        }).fold(0.0, f64::max)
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
        for site_index in 0..self.fault_catalog.len() {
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
        let mut new_history = history.clone();
        let mut ratio: f64 = 0.0;

        // Each flip recomputes incoming leakage from the partially updated history.
        for site_index in self.randomly_select_sites() {
            let (proposed_history, ratio_contribution) = self
                .site_flipper
                .random_flip_and_log_ratio_at_index(site_index, &new_history);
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
