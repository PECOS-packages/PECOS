// Copyright 2026 The PECOS Developers
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
// in compliance with the License. You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License
// is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
// or implied. See the License for the specific language governing permissions and limitations under
// the License.

//! Syndrome-graph Union-Find decoder implementation.
//!
//! The algorithm (Delfosse-Nickerson style):
//!
//! 1. Each defect detector starts as its own cluster (odd parity).
//! 2. Grow all unsatisfied clusters by radius until an edge becomes fusible.
//!    An edge is fusible when the sum of endpoint radii reaches the edge weight.
//!    Two growing clusters fuse at half the weight; boundary needs full weight.
//! 3. Fuse all fusible edges, merging clusters. Parity = XOR of components.
//! 4. Repeat until all clusters have even parity or contain the boundary.
//! 5. Peel a spanning forest (BFS from boundary) to extract the correction:
//!    an edge is in the correction iff its subtree has odd parity.
//!
//! All data structures are flat arrays; the full grow+peel decode path does zero
//! per-shot allocation after init. The optional cluster predecoder
//! ([`UfDecoder::predecode_clusters`]) is the exception: it runs on `&self`
//! (before the per-shot state is reset) and allocates two small scratch buffers
//! per call. It is only entered for trivial syndromes (0-2 isolated defects),
//! falling through to the zero-alloc path otherwise.

use pecos_decoder_core::correlated_decoder::MatchingDecoder;
use pecos_decoder_core::dem::DemMatchingGraph;
use pecos_decoder_core::errors::DecoderError;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Edge in the syndrome graph.
#[derive(Debug, Clone)]
struct Edge {
    /// First endpoint node index.
    node1: u32,
    /// Second endpoint node index (boundary = `num_detectors`).
    node2: u32,
    /// Weight (log-likelihood ratio). Lower = more likely error.
    weight: f64,
    /// Observable bitmask for this edge.
    obs_mask: u64,
}

/// Growth strategy for cluster expansion.
#[derive(Debug, Clone, Copy, Default)]
pub enum GrowthStrategy {
    /// Event-driven with priority queue. Weighted growth (1/size).
    /// Best for larger codes (d >= 7). O(E log E) total.
    #[default]
    EventDriven,
    /// Scan-based: find min increment per round, grow all, fuse.
    /// Lower constant overhead for small codes (d <= 5).
    ScanBased,
}

/// Configuration for the UF decoder.
///
/// Use `UfDecoderConfig::fast()`, `::balanced()`, or `::accurate()` for
/// presets, then override individual fields as needed.
#[derive(Debug, Clone, Copy)]
pub struct UfDecoderConfig {
    /// Maximum growth rounds before giving up (prevents infinite loops).
    /// 0 = auto (100 * `num_detectors`).
    pub max_growth_rounds: usize,
    /// How to grow clusters.
    pub growth: GrowthStrategy,
    /// Enable cluster predecoder for simple syndromes.
    /// Disable for windowed decoding which needs complete edge tracking.
    pub predecoder: bool,
}

impl Default for UfDecoderConfig {
    fn default() -> Self {
        Self::fast()
    }
}

impl UfDecoderConfig {
    /// Fast preset: event-driven growth.
    #[must_use]
    pub fn fast() -> Self {
        Self {
            max_growth_rounds: 0,
            growth: GrowthStrategy::EventDriven,
            predecoder: true,
        }
    }

    /// Balanced preset: the same configuration as [`Self::fast`].
    /// Used as inner decoder for two-pass correlated mode.
    #[must_use]
    pub fn balanced() -> Self {
        Self {
            max_growth_rounds: 0,
            growth: GrowthStrategy::EventDriven,
            predecoder: true,
        }
    }

    /// Accurate preset: same as balanced (UIUF accuracy comes from
    /// the CSS wrapper, not from single-graph config).
    #[must_use]
    pub fn accurate() -> Self {
        Self::balanced()
    }

    /// Windowed preset: no predecoder (need complete edge tracking).
    #[must_use]
    pub fn windowed() -> Self {
        Self {
            max_growth_rounds: 0,
            growth: GrowthStrategy::EventDriven,
            predecoder: false,
        }
    }
}

/// Fast syndrome-graph Union-Find decoder.
pub struct UfDecoder {
    /// Edges in the syndrome graph.
    edges: Vec<Edge>,
    /// CSR adjacency: flat data array of (`edge_index`, `neighbor_node`).
    adj_data: Vec<(usize, u32)>,
    /// CSR adjacency: offset[i]..offset[i+1] is the range in `adj_data` for node i.
    adj_offset: Vec<u32>,
    pub(crate) unflippable: Vec<usize>,
    pub(crate) parity_rules: pecos_decoder_core::feasibility::ParityRules,
    /// Number of detectors.
    num_detectors: usize,
    /// Config. Crate-visible so wrappers (e.g. `BpUfDecoder`) honour the same
    /// flags (notably `predecoder`) instead of silently ignoring them.
    pub(crate) config: UfDecoderConfig,

    // === Per-shot reusable buffers ===
    /// Disjoint-set forest: parent[i] = parent of node i.
    parent: Vec<u32>,
    /// Rank for union-by-rank.
    rank: Vec<u8>,
    /// Cluster parity: true = odd (needs correction).
    parity: Vec<bool>,
    /// Whether cluster contains the boundary node (satisfied regardless of parity).
    has_boundary: Vec<bool>,
    /// Growth radius of each cluster at `last_growth_time` (tracked at root).
    radius: Vec<f64>,
    /// Time when radius was last updated (for lazy computation).
    last_growth_time: Vec<f64>,
    /// Cluster size (number of nodes, tracked at root).
    cluster_size: Vec<u32>,
    /// Defect flags per detector.
    is_defect: Vec<bool>,

    // === Scratch buffers (reused across shots to avoid allocation) ===
    /// Growth event queue.
    growth_events: BinaryHeap<Reverse<(u64, usize, u32, u32)>>,
    /// Peeling: tree parent for each node.
    tree_parent: Vec<Option<(u32, usize)>>,
    /// Peeling: visited flags.
    visited: Vec<bool>,
    /// Peeling: visit order for reverse traversal.
    visit_order: Vec<u32>,
    /// Peeling: subtree parity for each node.
    subtree_parity: Vec<bool>,
    /// Peeling: correction edge indices.
    correction_edges: Vec<usize>,
    /// Weight swap buffer for `decode_with_weights`.
    weight_swap: Vec<(usize, f64)>,
}

impl UfDecoder {
    pub(crate) fn check_unflippable(&self, syndrome: &[u8]) -> Result<(), DecoderError> {
        pecos_decoder_core::errors::check_unflippable_detectors(&self.unflippable, syndrome)?;
        if let Some(violation) = self
            .parity_rules
            .check(|d| syndrome.get(d).is_some_and(|&v| v != 0))
        {
            return Err(DecoderError::InvalidSyndrome(violation.message()));
        }
        Ok(())
    }

    /// Build in the edge order established alongside commit-window provenance.
    ///
    /// # Errors
    /// Returns an error for unsupported observable widths or negative edge weights.
    pub fn from_commit_window(
        window: &pecos_decoder_core::window::CommitWindow,
        config: UfDecoderConfig,
    ) -> Result<Self, DecoderError> {
        Self::check_non_negative_weights(window.matching_graph())?;
        Self::from_matching_graph(window.matching_graph(), config)
    }

    /// Get the adjacency entries for a node (slice into CSR data).
    #[inline]
    fn adj(&self, node: usize) -> &[(usize, u32)] {
        let start = self.adj_offset[node] as usize;
        let end = self.adj_offset[node + 1] as usize;
        &self.adj_data[start..end]
    }

    /// Check that every edge weight in `graph` is non-negative.
    ///
    /// The predecoder's shortcut proofs ("lightest edge is the min-weight
    /// correction", "direct pair <= boundary split") require non-negative
    /// weights. `ln((1-p)/p)` guarantees that for priors p <= 0.5, but a raw
    /// `error(p)` DEM line with p > 0.5 produces a negative weight. Call this
    /// at any boundary where DEM text enters, so bad input is rejected as an
    /// error instead of panicking in `from_matching_graph`.
    ///
    /// # Errors
    ///
    /// Returns `DecoderError::InvalidConfiguration` naming the first offending
    /// edge (negative or NaN weight).
    pub fn check_non_negative_weights(graph: &DemMatchingGraph) -> Result<(), DecoderError> {
        if let Some((idx, e)) = graph
            .edges
            .iter()
            .enumerate()
            .find(|(_, e)| e.weight < 0.0 || e.weight.is_nan())
        {
            return Err(DecoderError::InvalidConfiguration(format!(
                "UfDecoder requires non-negative edge weights (error priors p <= 0.5), \
                 but edge {idx} (node {} -- {:?}) has weight {}",
                e.node1, e.node2, e.weight,
            )));
        }
        Ok(())
    }

    /// Build from a `DemMatchingGraph`.
    ///
    /// # Errors
    ///
    /// Returns [`DecoderError`] if the matching graph carries more than 64
    /// observables: this decoder packs observable flips into a `u64`, so wider
    /// observable sets are rejected rather than silently truncated.
    /// Returns `DecoderError::InvalidGraph` if a node exceeds `num_detectors`,
    /// or the detector count leaves no room for a boundary node in u32 indices.
    /// Node `num_detectors` is the boundary at either endpoint, as is `node2: None`.
    ///
    /// # Panics
    ///
    /// Panics if any edge weight is negative or NaN: the predecoder's
    /// optimality proofs depend on non-negative weights, so violating that
    /// premise must fail loudly rather than silently mis-decode. Callers
    /// holding untrusted DEM input should pre-validate with
    /// [`Self::check_non_negative_weights`] to get an error instead.
    pub fn from_matching_graph(
        graph: &DemMatchingGraph,
        config: UfDecoderConfig,
    ) -> Result<Self, DecoderError> {
        // Fail loud rather than overflow-panic at the `1 << o` packing below: this
        // decoder packs observable flips into a u64 and supports at most 64.
        graph.ensure_observables_fit_u64()?;

        let num_detectors = graph.num_detectors;
        let num_nodes = num_detectors
            .checked_add(1)
            .filter(|&n| u32::try_from(n).is_ok())
            .ok_or_else(|| {
                DecoderError::InvalidGraph(
                    "UF detector count must leave room for one boundary node in u32 indices".into(),
                )
            })?;
        let boundary_node =
            u32::try_from(num_detectors).expect("num_detectors + 1 was just checked to fit in u32");
        for (index, edge) in graph.edges.iter().enumerate() {
            for (endpoint, node) in [("node1", Some(edge.node1)), ("node2", edge.node2)] {
                if let Some(node) = node
                    && node > boundary_node
                {
                    return Err(DecoderError::InvalidGraph(format!(
                        "edge {index} {endpoint} {node} is out of range: detector indices must be below {num_detectors}; use {num_detectors} or node2: None for the boundary"
                    )));
                }
            }
        }

        let mut edges = Vec::with_capacity(graph.edges.len());
        // Build temporary adjacency for sorting, then flatten to CSR.
        let mut temp_adj: Vec<Vec<(usize, u32)>> = vec![Vec::new(); num_nodes];

        for (idx, me) in graph.edges.iter().enumerate() {
            let n1 = me.node1;
            let n2 = me.node2.unwrap_or(boundary_node);

            let mut obs_mask = 0u64;
            for &o in &me.observables {
                obs_mask |= 1 << o;
            }

            edges.push(Edge {
                node1: n1,
                node2: n2,
                weight: me.weight,
                obs_mask,
            });

            temp_adj[n1 as usize].push((idx, n2));
            temp_adj[n2 as usize].push((idx, n1));
        }

        // Construction-time invariant: edge weights are non-negative (true for
        // `ln((1-p)/p)` when p <= 0.5, i.e. real sub-threshold priors). The
        // predecoder's shortcut proofs ("lightest edge is the min-weight
        // correction", "direct pair <= boundary split") depend on it; a negative
        // weight would silently break them, so this is a hard assert (a raw
        // `error(p > 0.5)` DEM line violates it). Checked once here, not per shot.
        assert!(
            edges.iter().all(|e| e.weight >= 0.0),
            "UfDecoder requires non-negative edge weights (error priors p <= 0.5)"
        );

        // Sort each node's adjacency by weight (lightest first).
        for adj in &mut temp_adj {
            adj.sort_by(|a, b| {
                edges[a.0]
                    .weight
                    .partial_cmp(&edges[b.0].weight)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
        }

        // Flatten to CSR format.
        let total_entries: usize = temp_adj.iter().map(std::vec::Vec::len).sum();
        let mut adj_data = Vec::with_capacity(total_entries);
        let mut adj_offset = Vec::with_capacity(num_nodes + 1);
        for adj in &temp_adj {
            adj_offset.push(adj_data.len() as u32);
            adj_data.extend_from_slice(adj);
        }
        adj_offset.push(adj_data.len() as u32);

        let parity_rules = pecos_decoder_core::feasibility::ParityRules::new(
            num_detectors,
            graph.edges.iter().map(|e| {
                std::iter::once(e.node1 as usize)
                    .chain(e.node2.map(|d| d as usize))
                    .filter(|&d| d < num_detectors)
            }),
        );
        // A self-loop touches its node in the adjacency list but flips nothing, so take
        // the unflippable list from the rules rather than from adjacency.
        let unflippable = parity_rules.untouched().to_vec();
        Ok(Self {
            parity_rules,
            edges,
            adj_data,
            unflippable,
            adj_offset,
            num_detectors,
            config,
            parent: vec![0; num_nodes],
            rank: vec![0; num_nodes],
            parity: vec![false; num_nodes],
            has_boundary: vec![false; num_nodes],
            radius: vec![0.0; num_nodes],
            last_growth_time: vec![0.0; num_nodes],
            cluster_size: vec![1; num_nodes],
            is_defect: vec![false; num_nodes],
            growth_events: BinaryHeap::new(),
            tree_parent: vec![None; num_nodes],
            visited: vec![false; num_nodes],
            visit_order: Vec::with_capacity(num_nodes),
            subtree_parity: vec![false; num_nodes],
            correction_edges: Vec::new(),
            weight_swap: Vec::new(),
        })
    }

    /// Build from a DEM string.
    ///
    /// # Errors
    ///
    /// Returns `DecoderError` if the DEM is malformed or contains an error
    /// prior p > 0.5 (negative edge weight, which the predecoder's optimality
    /// proofs do not admit).
    pub fn from_dem(dem: &str, config: UfDecoderConfig) -> Result<Self, DecoderError> {
        let graph = DemMatchingGraph::from_dem_str(dem)?;
        Self::check_non_negative_weights(&graph)?;
        // `from_matching_graph` performs the >64-observable guard.
        Self::from_matching_graph(&graph, config)
    }

    /// Reset per-shot state. Uses bulk fill operations for cache efficiency.
    fn reset(&mut self) {
        let boundary = self.num_detectors;
        let n = boundary + 1;
        // Bulk-fill each array (SIMD-friendly).
        for (i, parent) in self.parent.iter_mut().enumerate().take(n) {
            *parent = i as u32;
        }
        self.rank[..n].fill(0);
        self.parity[..n].fill(false);
        self.has_boundary[..n].fill(false);
        self.has_boundary[boundary] = true;
        self.radius[..n].fill(0.0);
        self.last_growth_time[..n].fill(0.0);
        self.cluster_size[..n].fill(1);
        self.is_defect[..n].fill(false);
    }

    /// Find root of node with path halving (one shortcut per step).
    fn find(&mut self, mut x: u32) -> u32 {
        while self.parent[x as usize] != x {
            let grandparent = self.parent[self.parent[x as usize] as usize];
            self.parent[x as usize] = grandparent;
            x = grandparent;
        }
        x
    }

    /// Union two clusters. Returns the new root.
    fn union(&mut self, a: u32, b: u32) -> u32 {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return ra;
        }

        // Union by rank
        let (root, child) = if self.rank[ra as usize] >= self.rank[rb as usize] {
            (ra, rb)
        } else {
            (rb, ra)
        };

        self.parent[child as usize] = root;
        if self.rank[root as usize] == self.rank[child as usize] {
            self.rank[root as usize] += 1;
        }

        // XOR parities
        self.parity[root as usize] ^= self.parity[child as usize];
        // Propagate boundary membership
        self.has_boundary[root as usize] |= self.has_boundary[child as usize];
        // Keep the larger radius
        self.radius[root as usize] = self.radius[root as usize].max(self.radius[child as usize]);
        // Sum cluster sizes
        self.cluster_size[root as usize] += self.cluster_size[child as usize];

        root
    }

    /// Decode a syndrome and return the observable mask.
    /// Does not validate the syndrome; use the guarded `ObservableDecoder` or `MatchingDecoder` routes.
    pub fn decode_syndrome(&mut self, syndrome: &[u8]) -> u64 {
        // Try cluster-detection predecoder (if enabled).
        if self.config.predecoder
            && let Some(obs) = self.predecode_clusters(syndrome)
        {
            return obs;
        }

        // Full decoder path for complex syndromes.
        self.reset();
        for (i, &v) in syndrome.iter().enumerate() {
            if v != 0 && i < self.num_detectors {
                self.parity[i] = true;
                self.is_defect[i] = true;
            }
        }
        self.grow_clusters();
        self.peel_correction()
    }

    /// Cluster-detection predecoder.
    ///
    /// Finds connected components of defects in the matching graph.
    /// - Size-0 components: no defects, return 0.
    /// - Size-1 components: match to boundary.
    /// - Size-2 components (adjacent pair): match directly if their edge
    ///   is lighter than both boundary alternatives.
    /// - Size 3+: too complex, fall through to full UF.
    ///
    /// This is provably correct: isolated clusters are independent, so
    /// predecoding them individually gives the same result as joint decoding.
    #[must_use]
    pub fn predecode_clusters(&self, syndrome: &[u8]) -> Option<u64> {
        let boundary = self.num_detectors as u32;

        // Mark defects.
        // Use is_defect buffer conceptually but don't mutate self.
        // Instead use a local bitset for small codes.
        let mut defect_flags = vec![false; self.num_detectors];
        let mut defect_list: Vec<u32> = Vec::new();
        for (i, &v) in syndrome.iter().enumerate() {
            if v != 0 && i < self.num_detectors {
                defect_flags[i] = true;
                defect_list.push(i as u32);
            }
        }

        if defect_list.is_empty() {
            return Some(0);
        }

        // Find connected components of defects.
        // Two defects are connected if they share an edge in the matching graph.
        // Use union-find on defect indices (not the full graph -- just defects).
        let n = defect_list.len();
        let mut component: Vec<usize> = (0..n).collect(); // parent array

        // For each defect, check if any neighbor is also a defect.
        for (di, &d) in defect_list.iter().enumerate() {
            for &(_, neighbor) in self.adj(d as usize) {
                if neighbor != boundary
                    && (neighbor as usize) < self.num_detectors
                    && defect_flags[neighbor as usize]
                {
                    // Find the other defect's index in defect_list.
                    if let Some(ni) = defect_list.iter().position(|&x| x == neighbor) {
                        // Union di and ni.
                        let mut ra = di;
                        while component[ra] != ra {
                            ra = component[ra];
                        }
                        let mut rb = ni;
                        while component[rb] != rb {
                            rb = component[rb];
                        }
                        if ra != rb {
                            component[rb] = ra;
                        }
                    }
                }
            }
        }

        // Flatten components.
        for i in 0..n {
            let mut r = i;
            while component[r] != r {
                r = component[r];
            }
            component[i] = r;
        }

        // Count component sizes.
        let mut comp_size: Vec<usize> = vec![0; n];
        for &c in &component {
            comp_size[c] += 1;
        }

        // Check if any component has 3+ defects -- if so, fall through.
        for &s in &comp_size {
            if s >= 3 {
                return None; // Complex cluster, need full UF.
            }
        }

        // All components are size 1 or 2. Predecode each.
        let mut obs_mask = 0u64;
        let mut handled = vec![false; n];

        for di in 0..n {
            if handled[di] {
                continue;
            }
            let root = component[di];

            if comp_size[root] == 1 {
                // Isolated defect: provably optimal only if its lightest edge
                // is a direct boundary edge; otherwise fall through (`?`).
                obs_mask ^= self.predecode_single(defect_list[di])?;
                handled[di] = true;
            } else if comp_size[root] == 2 {
                // Find the other defect in this component.
                let mut ni = None;
                for (dj, &candidate_root) in component.iter().enumerate().take(n).skip(di + 1) {
                    if candidate_root == root {
                        ni = Some(dj);
                        break;
                    }
                }
                let ni = ni?;

                let d0 = defect_list[di];
                let d1 = defect_list[ni];

                // Pairing the two defects directly is provably the global
                // minimum-weight correction ONLY when the shared edge is the
                // lightest incident edge of BOTH defects (a "mutually nearest"
                // adjacent pair -- the signature of a single bulk fault):
                //   - any d0-d1 path costs >= each defect's lightest edge, so
                //     the direct edge is the cheapest pairing, and
                //   - any split to the boundary costs >= lb0 + lb1 = 2*direct_w
                //     > direct_w.
                // In every other case the boundary route (possibly a
                // logical-flipping bulk path) may be cheaper, so we fall through
                // to the full decoder rather than guess from direct edges alone.
                let e0 = self.adj(d0 as usize).first().copied();
                let e1 = self.adj(d1 as usize).first().copied();
                match (e0, e1) {
                    (Some((edge_idx, nbr0)), Some((_, nbr1))) if nbr0 == d1 && nbr1 == d0 => {
                        obs_mask ^= self.edges[edge_idx].obs_mask;
                        handled[di] = true;
                        handled[ni] = true;
                    }
                    _ => return None,
                }
            }
        }

        Some(obs_mask)
    }

    /// Predecode an isolated single defect, if it is provably optimal.
    ///
    /// The optimal correction for an isolated defect is the minimum-weight path
    /// to the boundary, whose weight is at least that of the defect's lightest
    /// incident edge (adjacency is sorted by weight, so that is `adj[0]`). The
    /// predecoder can therefore resolve it cheaply ONLY when the lightest edge
    /// goes directly to the boundary -- then that single edge IS the optimal
    /// path. Otherwise the optimal path routes through the bulk (and may flip an
    /// observable that a direct boundary edge would miss), so we return `None`
    /// and fall through to the full decoder.
    ///
    /// (Returning a direct boundary edge that is not the lightest -- or `0` when
    /// no direct boundary edge exists -- was the historical bug that broke
    /// distance suppression: e.g. a bulk defect whose min-weight correction is a
    /// logical-flipping path was silently decoded as no-flip.)
    fn predecode_single(&self, defect: u32) -> Option<u64> {
        let boundary = self.num_detectors as u32;
        let &(edge_idx, neighbor) = self.adj(defect as usize).first()?;
        if neighbor == boundary {
            Some(self.edges[edge_idx].obs_mask)
        } else {
            None
        }
    }

    /// Returns true if a cluster (given by its root) still needs to grow.
    fn is_unsatisfied(&self, root: usize) -> bool {
        self.parity[root] && !self.has_boundary[root]
    }

    /// Compute the growth rate for a cluster: `1 / size(cluster)`.
    /// Smaller clusters grow faster, producing better pairings.
    fn growth_rate(&self, root: usize) -> f64 {
        1.0 / f64::from(self.cluster_size[root])
    }

    /// Get the effective radius of a cluster at a given time.
    /// Uses lazy computation: radius is only updated when queried.
    fn effective_radius(&self, root: usize, current_time: f64) -> f64 {
        if self.is_unsatisfied(root) && root != self.num_detectors {
            let dt = current_time - self.last_growth_time[root];
            self.radius[root] + dt * self.growth_rate(root)
        } else {
            self.radius[root]
        }
    }

    /// Materialize the lazy radius for a cluster (update stored value).
    fn materialize_radius(&mut self, root: usize, current_time: f64) {
        if self.is_unsatisfied(root) && root != self.num_detectors {
            let dt = current_time - self.last_growth_time[root];
            self.radius[root] += dt * self.growth_rate(root);
        }
        self.last_growth_time[root] = current_time;
    }

    /// Compute when edge becomes fusible given current radii and growth rates.
    /// Returns the absolute time, or 0 if already fusible.
    fn fusible_time(&self, root_u: usize, root_v: usize, weight: f64, current_time: f64) -> f64 {
        let r_u = self.effective_radius(root_u, current_time);
        let r_v = self.effective_radius(root_v, current_time);
        let gap = weight - r_u - r_v;
        if gap <= 0.0 {
            return current_time;
        }

        let u_grows = self.is_unsatisfied(root_u);
        let v_grows = self.is_unsatisfied(root_v);

        let combined_rate = if u_grows && v_grows {
            self.growth_rate(root_u) + self.growth_rate(root_v)
        } else if u_grows {
            self.growth_rate(root_u)
        } else if v_grows {
            self.growth_rate(root_v)
        } else {
            return f64::INFINITY; // neither grows
        };

        current_time + gap / combined_rate
    }

    /// Dispatch to the configured growth strategy.
    fn grow_clusters(&mut self) {
        match self.config.growth {
            GrowthStrategy::EventDriven => self.grow_event_driven(),
            GrowthStrategy::ScanBased => self.grow_scan_based(),
        }
    }

    /// Scan-based growth: simple loop, lower overhead for small codes.
    ///
    /// Each round: scan all cross-cluster edges to find the minimum growth
    /// increment, grow all unsatisfied clusters uniformly, then fuse.
    /// O(R * E) where R is the number of growth rounds.
    fn grow_scan_based(&mut self) {
        let boundary = self.num_detectors;
        let max_rounds = if self.config.max_growth_rounds > 0 {
            self.config.max_growth_rounds
        } else {
            100 * self.num_detectors.max(1)
        };

        for _round in 0..max_rounds {
            // Check for any unsatisfied cluster.
            let mut any_unsatisfied = false;
            for i in 0..=self.num_detectors {
                let root = self.find(i as u32) as usize;
                if root == i && self.is_unsatisfied(root) {
                    any_unsatisfied = true;
                    break;
                }
            }
            if !any_unsatisfied {
                break;
            }

            // Find the minimum growth increment across all cross-cluster edges.
            let mut min_increment = f64::INFINITY;
            for node in 0..=self.num_detectors {
                let root_u = self.find(node as u32) as usize;
                if !self.is_unsatisfied(root_u) {
                    continue;
                }

                let adj_len = self.adj(node).len();
                for adj_i in 0..adj_len {
                    let (edge_idx, neighbor) = self.adj(node)[adj_i];
                    let root_v = self.find(neighbor) as usize;
                    if root_u == root_v {
                        continue;
                    }

                    let w = self.edges[edge_idx].weight;
                    let gap = w - self.radius[root_u] - self.radius[root_v];
                    if gap <= 0.0 {
                        min_increment = 0.0;
                        break;
                    }

                    let v_grows = self.is_unsatisfied(root_v);
                    let needed = if v_grows { gap / 2.0 } else { gap };
                    min_increment = min_increment.min(needed);
                }
                if min_increment == 0.0 {
                    break;
                }
            }

            if min_increment.is_infinite() {
                break;
            }

            // Grow all unsatisfied clusters.
            for i in 0..=self.num_detectors {
                let root = self.find(i as u32) as usize;
                if root == i && self.is_unsatisfied(root) && i != boundary {
                    self.radius[root] += min_increment;
                }
            }

            // Fuse all now-fusible cross-cluster edges.
            // Collect first to avoid borrow issues.
            let mut fuse_count = 0;
            for node in 0..=self.num_detectors {
                let adj_len = self.adj(node).len();
                for adj_i in 0..adj_len {
                    let (_, neighbor) = self.adj(node)[adj_i];
                    let root_u = self.find(node as u32) as usize;
                    let root_v = self.find(neighbor) as usize;
                    if root_u == root_v {
                        continue;
                    }
                    let w = self.edges[self.adj(node)[adj_i].0].weight;
                    if self.radius[root_u] + self.radius[root_v] >= w - 1e-12 {
                        self.union(node as u32, neighbor);
                        fuse_count += 1;
                    }
                }
            }
            if fuse_count == 0 && min_increment == 0.0 {
                break; // No progress
            }
        }
    }

    /// Event-driven weighted cluster growth.
    ///
    /// Smaller clusters grow faster (rate = 1/size), making nearby small
    /// clusters fuse before large clusters can absorb them. This improves
    /// the quality of the UF pairings.
    ///
    /// Uses a priority queue with lazy deletion for O(E log E) total work.
    fn grow_event_driven(&mut self) {
        self.growth_events.clear();

        // Seed events only from defect nodes (unsatisfied singletons).
        // At low error rates, this skips ~95% of nodes.
        for node in 0..self.num_detectors {
            if !self.is_defect[node] {
                continue;
            }

            let adj_len = self.adj(node).len();
            for adj_i in 0..adj_len {
                let (edge_idx, neighbor) = self.adj(node)[adj_i];
                let root_v = self.find(neighbor) as usize;
                if root_v == node {
                    continue; // same cluster (shouldn't happen for singletons)
                }

                let ft = self.fusible_time(node, root_v, self.edges[edge_idx].weight, 0.0);
                if ft.is_finite() {
                    self.growth_events.push(Reverse((
                        ft.to_bits(),
                        edge_idx,
                        node as u32,
                        neighbor,
                    )));
                }
            }
        }

        let mut current_time: f64;
        let max_events = if self.config.max_growth_rounds > 0 {
            self.config.max_growth_rounds
        } else {
            1000 * self.edges.len().max(1)
        };
        let mut events_processed = 0;

        while let Some(Reverse((time_bits, _edge_idx, a, b))) = self.growth_events.pop() {
            events_processed += 1;
            if events_processed > max_events {
                break;
            }
            let event_time = f64::from_bits(time_bits);

            let root_a = self.find(a) as usize;
            let root_b = self.find(b) as usize;
            if root_a == root_b {
                continue;
            }

            let a_unsat = self.is_unsatisfied(root_a);
            let b_unsat = self.is_unsatisfied(root_b);
            if !a_unsat && !b_unsat {
                continue;
            }

            current_time = event_time;

            // Materialize radii for the merging clusters (lazy update).
            self.materialize_radius(root_a, current_time);
            self.materialize_radius(root_b, current_time);

            // Fuse.
            let new_root = self.union(a, b) as usize;
            self.last_growth_time[new_root] = current_time;

            if !self.is_unsatisfied(new_root) {
                continue;
            }

            // Re-insert events for edges from the merge nodes with updated times.
            for &node in &[a, b] {
                let nu = node as usize;
                let adj_len = self.adj(nu).len();
                for adj_i in 0..adj_len {
                    let (edge_idx, neighbor) = self.adj(nu)[adj_i];
                    let root_n = self.find(neighbor) as usize;
                    if root_n == new_root {
                        continue;
                    }

                    let ft = self.fusible_time(
                        new_root,
                        root_n,
                        self.edges[edge_idx].weight,
                        current_time,
                    );
                    if ft.is_finite() {
                        self.growth_events
                            .push(Reverse((ft.to_bits(), edge_idx, node, neighbor)));
                    }
                }
            }
        }
    }

    /// Build a BFS spanning forest and peel to extract the correction.
    /// Returns `(obs_mask, correction_edge_indices)`.
    fn peel_correction_with_edges(&mut self) -> (u64, Vec<usize>) {
        let boundary = self.num_detectors;

        self.tree_parent.fill(None);
        self.visited.fill(false);
        self.visit_order.clear();
        self.correction_edges.clear();

        for seed in std::iter::once(boundary).chain(0..self.num_detectors) {
            if self.visited[seed] {
                continue;
            }
            self.visited[seed] = true;
            self.visit_order.push(seed as u32);

            let mut queue_start = self.visit_order.len() - 1;
            while queue_start < self.visit_order.len() {
                let v = self.visit_order[queue_start] as usize;
                queue_start += 1;

                let adj_len = self.adj(v).len();
                for adj_i in 0..adj_len {
                    let (edge_idx, neighbor) = self.adj(v)[adj_i];
                    let nu = neighbor as usize;
                    if self.visited[nu] {
                        continue;
                    }
                    let v_root = self.find(v as u32);
                    let n_root = self.find(neighbor);
                    if v_root != n_root {
                        continue;
                    }
                    self.visited[nu] = true;
                    self.tree_parent[nu] = Some((v as u32, edge_idx));
                    self.visit_order.push(neighbor);
                }
            }
        }

        self.subtree_parity.fill(false);
        self.subtree_parity[..self.num_detectors]
            .copy_from_slice(&self.is_defect[..self.num_detectors]);

        let mut obs_mask = 0u64;
        for i in (0..self.visit_order.len()).rev() {
            let v = self.visit_order[i];
            if let Some((parent, edge_idx)) = self.tree_parent[v as usize] {
                if self.subtree_parity[v as usize] {
                    obs_mask ^= self.edges[edge_idx].obs_mask;
                    self.correction_edges.push(edge_idx);
                }
                self.subtree_parity[parent as usize] ^= self.subtree_parity[v as usize];
            }
        }

        (obs_mask, self.correction_edges.clone())
    }

    /// Peel correction, returning only the observable mask.
    fn peel_correction(&mut self) -> u64 {
        self.peel_correction_with_edges().0
    }

    /// Number of edges in the matching graph.
    #[must_use]
    pub fn num_edges(&self) -> usize {
        self.edges.len()
    }

    /// Number of detectors.
    #[must_use]
    pub fn num_detectors(&self) -> usize {
        self.num_detectors
    }

    /// Get the observable mask for an edge.
    #[must_use]
    pub fn edge_obs_mask(&self, edge_idx: usize) -> u64 {
        self.edges.get(edge_idx).map_or(0, |e| e.obs_mask)
    }

    /// Get node1 of an edge.
    #[must_use]
    pub fn edge_node1(&self, edge_idx: usize) -> u32 {
        self.edges.get(edge_idx).map_or(0, |e| e.node1)
    }

    /// Get node2 of an edge (boundary = `num_detectors`).
    #[must_use]
    pub fn edge_node2(&self, edge_idx: usize) -> u32 {
        self.edges.get(edge_idx).map_or(0, |e| e.node2)
    }

    /// Get the weight of an edge (log-likelihood ratio).
    #[must_use]
    pub fn edge_weight(&self, edge_idx: usize) -> f64 {
        self.edges.get(edge_idx).map_or(0.0, |e| e.weight)
    }

    /// Decode with full UF (no predecoder) and return matched edges.
    /// Used by windowed decoder which needs complete edge tracking.
    ///
    /// # Errors
    ///
    /// Returns `DecoderError::InvalidSyndrome` if an unflippable detector fires
    /// or the received syndrome violates a parity rule of the decoder's model.
    pub fn decode_full_matching(
        &mut self,
        syndrome: &[u8],
    ) -> Result<(u64, Vec<usize>), DecoderError> {
        self.check_unflippable(syndrome)?;
        self.reset();
        for (i, &v) in syndrome.iter().enumerate() {
            if v != 0 && i < self.num_detectors {
                self.parity[i] = true;
                self.is_defect[i] = true;
            }
        }
        self.grow_clusters();
        Ok(self.peel_correction_with_edges())
    }

    // === UIUF support methods ===

    /// Run syndrome validation (growth phase only, no peeling).
    ///
    /// After calling this, the internal cluster state reflects which nodes
    /// have been merged. Use `edge_in_cluster()` to query which edges are
    /// covered by clusters.
    pub fn syndrome_validate(&mut self, syndrome: &[u8]) {
        self.reset();
        for (i, &v) in syndrome.iter().enumerate() {
            if v != 0 && i < self.num_detectors {
                self.parity[i] = true;
                self.is_defect[i] = true;
            }
        }
        self.grow_clusters();
    }

    /// Check if an edge's two endpoints are in the same cluster.
    ///
    /// Call after `syndrome_validate()`. Returns true if the edge is
    /// "covered" by a cluster (both endpoints merged into one component).
    pub fn edge_in_cluster(&mut self, edge_idx: usize) -> bool {
        if edge_idx >= self.edges.len() {
            return false;
        }
        let n1 = self.edges[edge_idx].node1;
        let n2 = self.edges[edge_idx].node2;
        let root_a = self.find(n1);
        let root_b = self.find(n2);
        root_a == root_b
    }

    /// Decode with pre-seeded erasure edges.
    ///
    /// Erasure edges are pre-merged into clusters before growth begins.
    /// This is used by UIUF Phase 3 after the intersection step identifies
    /// likely Y errors as erasures.
    /// Does not validate the syndrome; this inherent method shadows the guarded `ObservableErasureDecoder` method.
    pub fn decode_with_erasures(&mut self, syndrome: &[u8], erasure_edges: &[usize]) -> u64 {
        self.reset();
        for (i, &v) in syndrome.iter().enumerate() {
            if v != 0 && i < self.num_detectors {
                self.parity[i] = true;
                self.is_defect[i] = true;
            }
        }

        // Pre-merge erasure edges before growth.
        for &edge_idx in erasure_edges {
            if edge_idx < self.edges.len() {
                let n1 = self.edges[edge_idx].node1;
                let n2 = self.edges[edge_idx].node2;
                self.union(n1, n2);
            }
        }

        self.grow_clusters();
        self.peel_correction()
    }
}

impl pecos_decoder_core::EdgeDecoder for UfDecoder {
    /// # Errors
    /// Returns `DecoderError::InvalidSyndrome` if an unflippable detector fires
    /// or the received syndrome violates a parity rule of the decoder's model.
    fn decode_to_edges(&mut self, syndrome: &[u8]) -> Result<Vec<usize>, DecoderError> {
        self.decode_full_matching(syndrome).map(|(_, edges)| edges)
    }
}

// === Trait implementations ===

impl pecos_decoder_core::ObservableDecoder for UfDecoder {
    /// # Errors
    /// Returns `DecoderError::InvalidSyndrome` if an unflippable detector fires
    /// or the received syndrome violates a parity rule of the decoder's model.
    fn decode_obs(
        &mut self,
        syndrome: &[u8],
    ) -> Result<pecos_decoder_core::obs_mask::ObsMask, DecoderError> {
        self.check_unflippable(syndrome)?;
        Ok(pecos_decoder_core::obs_mask::ObsMask::from_u64(
            self.decode_syndrome(syndrome),
        ))
    }
}

impl pecos_decoder_core::correlated_decoder::MatchingDecoder for UfDecoder {
    /// # Errors
    /// Returns `DecoderError::InvalidSyndrome` if an unflippable detector fires
    /// or the received syndrome violates a parity rule of the decoder's model.
    fn decode_with_matching(&mut self, syndrome: &[u8]) -> Result<(u64, Vec<usize>), DecoderError> {
        self.check_unflippable(syndrome)?;
        // Count defects for predecoder.
        let num_defects = syndrome
            .iter()
            .take(self.num_detectors)
            .filter(|&&v| v != 0)
            .count() as u32;

        if num_defects == 0 {
            return Ok((0, Vec::new()));
        }

        // Cluster predecoder (if enabled). Skipped in windowed mode
        // because windowed decoding needs complete edge tracking.
        if self.config.predecoder
            && let Some(obs) = self.predecode_clusters(syndrome)
        {
            return Ok((obs, Vec::new()));
        }

        // Full decode path.
        self.reset();
        for (i, &v) in syndrome.iter().enumerate() {
            if v != 0 && i < self.num_detectors {
                self.parity[i] = true;
                self.is_defect[i] = true;
            }
        }
        self.grow_clusters();
        Ok(self.peel_correction_with_edges())
    }

    /// # Errors
    /// Returns `DecoderError::InvalidSyndrome` if an unflippable detector fires
    /// or the received syndrome violates a parity rule of the decoder's model.
    fn decode_with_weights(
        &mut self,
        syndrome: &[u8],
        weights: &[f64],
    ) -> Result<(u64, Vec<usize>), DecoderError> {
        // Temporarily swap in the new weights
        self.weight_swap.clear();
        for (i, &w) in weights.iter().enumerate() {
            if i < self.edges.len() {
                self.weight_swap.push((i, self.edges[i].weight));
                self.edges[i].weight = w;
            }
        }

        // Note: CSR adjacency sort order is fixed at construction.
        // The weight swap affects growth event ordering but not correctness.
        let result = self.decode_with_matching(syndrome);

        // Restore original weights
        for &(i, w) in &self.weight_swap {
            self.edges[i].weight = w;
        }

        result
    }

    fn num_edges(&self) -> usize {
        self.edges.len()
    }
}

impl pecos_decoder_core::correlated_decoder::EdgeTrackingDecoder for UfDecoder {
    fn edge_node1(&self, edge_idx: usize) -> u32 {
        self.edges.get(edge_idx).map_or(0, |e| e.node1)
    }

    fn edge_node2(&self, edge_idx: usize) -> u32 {
        self.edges.get(edge_idx).map_or(0, |e| e.node2)
    }

    fn edge_weight(&self, edge_idx: usize) -> f64 {
        self.edges.get(edge_idx).map_or(0.0, |e| e.weight)
    }

    fn edge_obs_mask(&self, edge_idx: usize) -> u64 {
        self.edges.get(edge_idx).map_or(0, |e| e.obs_mask)
    }

    fn num_detectors(&self) -> usize {
        self.num_detectors
    }
}

impl pecos_decoder_core::erasure::ObservableErasureDecoder for UfDecoder {
    /// # Errors
    /// Returns `DecoderError::InvalidSyndrome` if an unflippable detector fires
    /// or the received syndrome violates a parity rule of the decoder's model.
    fn decode_with_erasures(
        &mut self,
        syndrome: &[u8],
        erasure_edges: &[usize],
    ) -> Result<u64, DecoderError> {
        if erasure_edges.is_empty() {
            // Use MatchingDecoder path directly.
            use pecos_decoder_core::correlated_decoder::MatchingDecoder;
            let (obs, _) = self.decode_with_matching(syndrome)?;
            return Ok(obs);
        }

        // Set erased edges to weight=0 (certain error), decode, restore.
        let mut modified_weights = Vec::with_capacity(self.edges.len());
        for (i, e) in self.edges.iter().enumerate() {
            if erasure_edges.contains(&i) {
                modified_weights.push(0.0);
            } else {
                modified_weights.push(e.weight);
            }
        }

        let (obs, _) = self.decode_with_weights(syndrome, &modified_weights)?;
        Ok(obs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn caller_graph_boundary_and_invalid_endpoints() {
        use pecos_decoder_core::ObservableDecoder;
        let base = DemMatchingGraph::from_dem_str("error(0.1) D0 L0").unwrap();
        for (node1, node2) in [(0, None), (0, Some(1)), (1, Some(0))] {
            let mut graph = base.clone();
            graph.edges[0].node1 = node1;
            graph.edges[0].node2 = node2;
            let mut decoder =
                UfDecoder::from_matching_graph(&graph, UfDecoderConfig::default()).unwrap();
            assert_eq!(decoder.decode_obs(&[1]).unwrap().to_u64(), Some(1));
        }
        // A self-loop flips nothing, so its detector stays unflippable.
        let mut graph = DemMatchingGraph::from_dem_str("error(0.1) D0 L0\nerror(0.1) D1").unwrap();
        graph.edges[0].node2 = Some(0);
        let mut decoder =
            UfDecoder::from_matching_graph(&graph, UfDecoderConfig::default()).unwrap();
        let error = decoder.decode_obs(&[1, 0]).unwrap_err();
        assert!(error.to_string().contains("detector 0 fired"), "{error}");
        for (node1, node2, endpoint) in [(2, None, "node1"), (0, Some(2), "node2")] {
            let mut graph = base.clone();
            graph.edges[0].node1 = node1;
            graph.edges[0].node2 = node2;
            let result = UfDecoder::from_matching_graph(&graph, UfDecoderConfig::default());
            assert!(
                matches!(result, Err(DecoderError::InvalidGraph(ref message))
                if message.contains("edge 0") && message.contains(endpoint)
                && message.contains("boundary")),
                "expected actionable endpoint error"
            );
        }
    }

    const SIMPLE_DEM: &str = "\
error(0.1) D0 D1 L0
error(0.1) D1
";

    const SURFACE_LIKE_DEM: &str = "\
error(0.01) D0 D1 L0
error(0.01) D1 D2
error(0.01) D2
error(0.01) D0
";

    #[test]
    fn test_no_errors() {
        let mut dec = UfDecoder::from_dem(SIMPLE_DEM, UfDecoderConfig::default()).unwrap();
        assert_eq!(dec.decode_syndrome(&[0, 0]), 0);
    }

    #[test]
    fn test_single_error() {
        let mut dec = UfDecoder::from_dem(SIMPLE_DEM, UfDecoderConfig::default()).unwrap();
        // D0 and D1 both triggered -> edge D0-D1 (carries L0)
        assert_eq!(dec.decode_syndrome(&[1, 1]), 1);
    }

    #[test]
    fn test_boundary_error() {
        let mut dec = UfDecoder::from_dem(SIMPLE_DEM, UfDecoderConfig::default()).unwrap();
        // Only D1 triggered -> boundary edge (no observable)
        assert_eq!(dec.decode_syndrome(&[0, 1]), 0);
    }

    #[test]
    fn test_multiple_shots() {
        let mut dec = UfDecoder::from_dem(SIMPLE_DEM, UfDecoderConfig::default()).unwrap();
        for _ in 0..20 {
            let _ = dec.decode_syndrome(&[1, 1]);
            let _ = dec.decode_syndrome(&[0, 1]);
            let _ = dec.decode_syndrome(&[0, 0]);
        }
    }

    #[test]
    fn test_surface_like() {
        let mut dec = UfDecoder::from_dem(SURFACE_LIKE_DEM, UfDecoderConfig::default()).unwrap();
        // D0 triggered -> boundary edge (no observable)
        assert_eq!(dec.decode_syndrome(&[1, 0, 0]), 0);
        // D0 and D1 -> edge D0-D1 (L0)
        assert_eq!(dec.decode_syndrome(&[1, 1, 0]), 1);
    }

    #[test]
    fn test_observable_decoder_trait() {
        use pecos_decoder_core::ObservableDecoder;
        let mut dec = UfDecoder::from_dem(SIMPLE_DEM, UfDecoderConfig::default()).unwrap();
        let mask = dec.decode_to_observables(&[1, 1]).unwrap();
        assert_eq!(mask, 1);
    }

    #[test]
    fn test_matching_decoder_trait() {
        use pecos_decoder_core::correlated_decoder::MatchingDecoder;
        let mut dec = UfDecoder::from_dem(SIMPLE_DEM, UfDecoderConfig::default()).unwrap();
        let (mask, _edges) = dec.decode_with_matching(&[1, 1]).unwrap();
        assert_eq!(mask, 1);
        // Note: predecoder may return empty edges for simple cases.
    }

    /// Distance-3 repetition code: 3 data qubits, 2 detectors, 2 rounds.
    /// Tests a more realistic graph structure with time-like edges.
    const REP_CODE_D3_DEM: &str = "\
error(0.01) D0 D1
error(0.01) D0 L0
error(0.01) D1
error(0.001) D0 D2
error(0.001) D1 D3
error(0.01) D2 D3
error(0.01) D2 L0
error(0.01) D3
";

    #[test]
    fn test_rep_code_d3() {
        let mut dec = UfDecoder::from_dem(REP_CODE_D3_DEM, UfDecoderConfig::default()).unwrap();
        assert_eq!(dec.num_edges(), 8);
        assert_eq!(dec.num_detectors(), 4);

        // No defects
        assert_eq!(dec.decode_syndrome(&[0, 0, 0, 0]), 0);

        // Single data error in round 1: D0 and D1 both fire
        assert_eq!(dec.decode_syndrome(&[1, 1, 0, 0]), 0);

        // Boundary error: only D0
        assert_eq!(dec.decode_syndrome(&[1, 0, 0, 0]), 1); // L0

        // Single boundary error round 2: only D2
        assert_eq!(dec.decode_syndrome(&[0, 0, 1, 0]), 1); // L0
    }

    #[test]
    fn test_stress_reuse() {
        // Verify buffers are correctly reused over many shots
        let mut dec = UfDecoder::from_dem(REP_CODE_D3_DEM, UfDecoderConfig::default()).unwrap();
        let syndromes: &[&[u8]] = &[
            &[0, 0, 0, 0],
            &[1, 1, 0, 0],
            &[1, 0, 0, 0],
            &[0, 1, 0, 0],
            &[0, 0, 1, 1],
            &[1, 0, 1, 0],
        ];
        for _ in 0..1000 {
            for syn in syndromes {
                let _ = dec.decode_syndrome(syn);
            }
        }
    }
}
