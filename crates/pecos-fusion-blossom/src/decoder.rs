//! Fusion Blossom decoder implementation

use super::errors::{FusionBlossomError, Result, format_detector_list};
use fusion_blossom::{
    example_codes::{
        CircuitLevelPlanarCode, CodeCapacityPlanarCode, CodeCapacityRotatedCode, ExampleCode,
        PhenomenologicalPlanarCode, PhenomenologicalRotatedCode,
    },
    mwpm_solver::{SolverDualParallel, SolverSerial},
    util::{
        EdgeIndex, PartitionConfig, SolverInitializer, SyndromePattern, VertexIndex, VertexRange,
        Weight,
    },
};
use ndarray::{Array2, ArrayView1};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::sync::OnceLock;

#[derive(Clone)]
enum ExclusionError {
    DuplicatePair(String),
    UnsafeWeight(String),
}

struct ParsedEdgeInfo {
    obs: Vec<usize>,
    prob: f64,
    best_prob: f64,
}

/// Solver type selection
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SolverType {
    /// Uses Serial decoding with unlimited tree size, ignoring `max_tree_size`.
    /// Constrained matching requires [`SolverType::Serial`] with no tree limit.
    Legacy,
    /// Default serial solver
    #[default]
    Serial,
    /// Parallel solver (intra-shot parallelism via partitioning)
    Parallel,
}

/// Configuration for Fusion Blossom decoder
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FusionBlossomConfig {
    /// Number of nodes in the graph
    pub num_nodes: Option<usize>,
    /// Number of observables
    pub num_observables: usize,
    /// Solver type to use
    pub solver_type: SolverType,
    /// Maximum alternating-tree size before the tree is collapsed.
    ///
    /// Smaller values approximate union-find decoding behavior. [`None`] leaves
    /// the tree size unlimited.
    pub max_tree_size: Option<usize>,
}

impl Default for FusionBlossomConfig {
    fn default() -> Self {
        Self {
            num_nodes: None,
            num_observables: 1,
            solver_type: SolverType::Serial,
            max_tree_size: None,
        }
    }
}

/// Options for decoding
#[derive(Debug, Clone, Copy, Default)]
pub struct DecodingOptions {
    /// Whether to include perfect matching details in the result
    pub include_perfect_matching: bool,
}

/// Syndrome data with optional erasures and dynamic weights
#[derive(Debug, Clone, Default)]
pub struct SyndromeData {
    /// Defect vertices (syndrome)
    pub defects: Vec<usize>,
    /// Public edge indices to erase (set to zero weight for this shot).
    pub erasures: Option<Vec<usize>>,
    /// Dynamic weight adjustments: (`edge_index`, `new_weight`).
    /// Indices are public. The last entry for each edge wins.
    /// Library weights must be non-negative, even and at most
    /// `Weight::MAX / (num_nodes + 1)`; do not combine with nonempty erasures.
    pub dynamic_weights: Option<Vec<(usize, i32)>>,
}

impl SyndromeData {
    /// Create syndrome data from just defects
    #[must_use]
    pub fn from_defects(defects: Vec<usize>) -> Self {
        Self {
            defects,
            erasures: None,
            dynamic_weights: None,
        }
    }

    /// Create syndrome data with erasures
    #[must_use]
    pub fn with_erasures(defects: Vec<usize>, erasures: Vec<usize>) -> Self {
        Self {
            defects,
            erasures: Some(erasures),
            dynamic_weights: None,
        }
    }
}

/// Perfect matching information
#[derive(Debug, Clone, PartialEq)]
pub struct PerfectMatchingInfo {
    /// Matched vertex pairs: (vertex1, vertex2, `is_virtual`)
    pub matched_pairs: Vec<(VertexIndex, VertexIndex, bool)>,
    /// Total number of matches
    pub match_count: usize,
}

/// Decoding result from Fusion Blossom
#[derive(Debug, Clone, PartialEq)]
pub struct DecodingResult {
    /// The decoded observable errors
    pub observable: Vec<u8>,
    /// Sum of static weights of the matched edges, before any per-shot overrides.
    pub weight: f64,
    /// Public edge indices in the correction. For parallel edges, the member
    /// with the lowest weight after this shot's overrides is reported.
    /// Ties go to the lowest public index (first added).
    pub matched_edges: Vec<EdgeIndex>,
    /// Perfect matching details (if requested)
    pub perfect_matching: Option<PerfectMatchingInfo>,
}

impl fmt::Display for DecodingResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "DecodingResult {{ observables: {:?}, weight: {:.6}, edges: {} }}",
            self.observable,
            self.weight,
            self.matched_edges.len()
        )
    }
}

/// Standard QEC code types
#[derive(Debug, Clone, Copy)]
pub enum StandardCode {
    /// Code capacity planar code
    CodeCapacityPlanar {
        /// Distance of the code
        d: usize,
        /// Physical error rate
        p: f64,
        /// Maximum half weight for edges
        max_half_weight: i32,
    },
    /// Phenomenological planar code
    PhenomenologicalPlanar {
        /// Distance of the code
        d: usize,
        /// Physical error rate
        p: f64,
        /// Measurement error rate
        p_measurement: f64,
        /// Maximum half weight for edges
        max_half_weight: i32,
    },
    /// Circuit-level planar code
    CircuitLevelPlanar {
        /// Distance of the code
        d: usize,
        /// Physical error rate
        p: f64,
        /// Maximum half weight for edges
        max_half_weight: i32,
    },
    /// Code capacity rotated code
    CodeCapacityRotated {
        /// Distance of the code
        d: usize,
        /// Physical error rate
        p: f64,
        /// Maximum half weight for edges
        max_half_weight: i32,
    },
    /// Phenomenological rotated code
    PhenomenologicalRotated {
        /// Distance of the code
        d: usize,
        /// Physical error rate
        p: f64,
        /// Measurement error rate
        p_measurement: f64,
        /// Maximum half weight for edges
        max_half_weight: i32,
    },
}

/// Internal solver enum to hold different solver types
enum Solver {
    /// Serial solver, also used for [`SolverType::Legacy`].
    Serial(Box<SolverSerial>),
    Parallel(Box<SolverDualParallel>),
}

struct CachedSolver {
    solver: Solver,
    /// Public vertex index to library vertex index for this solver only.
    vertices: Vec<VertexIndex>,
}

/// Real vertices in public order, with one library edge per unordered pair.
struct GroupedGraph {
    real: SolverInitializer,
    /// Absent when public and library edge indices are identical.
    groups: Option<EdgeGroups>,
}

struct EdgeGroups {
    group_of: Vec<EdgeIndex>,
    /// (Static weight, public index) in insertion order, for lexicographic minima.
    members: Vec<Vec<(Weight, EdgeIndex)>>,
    static_choice: Vec<EdgeIndex>,
}

impl GroupedGraph {
    fn new(
        vertex_num: usize,
        public: &[(VertexIndex, VertexIndex, Weight)],
        virtuals: Vec<VertexIndex>,
    ) -> Self {
        let mut pairs = HashMap::with_capacity(public.len());
        let mut edges = Vec::with_capacity(public.len());
        let mut group_of = Vec::with_capacity(public.len());
        for &(a, b, weight) in public {
            let group = *pairs.entry((a.min(b), a.max(b))).or_insert_with(|| {
                edges.push((a, b, weight));
                edges.len() - 1
            });
            group_of.push(group);
        }

        let groups = (edges.len() != public.len()).then(|| {
            let mut members = vec![Vec::new(); edges.len()];
            for (edge, &group) in group_of.iter().enumerate() {
                members[group].push((public[edge].2, edge));
            }
            let mut static_choice = Vec::with_capacity(edges.len());
            for (edge, group) in edges.iter_mut().zip(&members) {
                let &(weight, choice) = group
                    .iter()
                    .min()
                    .expect("each group was created by its first public edge");
                edge.2 = weight;
                static_choice.push(choice);
            }
            EdgeGroups {
                group_of,
                members,
                static_choice,
            }
        });
        Self {
            real: SolverInitializer::new(vertex_num, edges, virtuals),
            groups,
        }
    }
}

impl EdgeGroups {
    /// Rewrite only affected groups. Record the last modifier for each public
    /// edge before comparing it with its siblings, including untouched ones.
    fn translate(&self, pattern: &mut SyndromePattern) -> BTreeMap<EdgeIndex, EdgeIndex> {
        let erasing = !pattern.erasures.is_empty();
        let mut overrides = BTreeMap::new();
        for edge in pattern.erasures.drain(..) {
            overrides.insert(edge, 0);
        }
        for (edge, weight) in pattern.dynamic_weights.drain(..) {
            overrides.insert(edge, weight);
        }

        let mut choices = BTreeMap::new();
        for &edge in overrides.keys() {
            let group = self.group_of[edge];
            choices.entry(group).or_insert_with(|| {
                let (weight, choice) = self.members[group]
                    .iter()
                    .map(|&(weight, i)| (overrides.get(&i).copied().unwrap_or(weight), i))
                    .min()
                    .expect("each group contains its first public edge");
                if erasing {
                    pattern.erasures.push(group);
                } else {
                    pattern.dynamic_weights.push((group, weight));
                }
                choice
            });
        }
        choices
    }
}

struct SolverLayout {
    initializer: SolverInitializer,
    vertices: Vec<VertexIndex>,
    partition: PartitionConfig,
}

impl SolverLayout {
    /// A non-virtual degree-one stub can never participate in a T-join. Its
    /// unowned edge keeps the attached vertex off fusion-blossom 0.2.12's
    /// overgrown stack, avoiding stale zero-weight boundaries on shrink (#1908).
    fn new(
        graph: &GroupedGraph,
        mut partition: PartitionConfig,
        stub_weight: Weight,
    ) -> Result<Self> {
        let real = &graph.real;
        let info = partition.info();
        let mut is_virtual = vec![false; real.vertex_num];
        for &v in &real.virtual_vertices {
            is_virtual[v] = true;
        }

        // Each descendant runs its own serial dual module. An interface
        // vertex needs a stub wherever an incident edge mirrors it there.
        let mut mirrors = vec![BTreeSet::new(); info.units.len()];
        if partition.partitions.len() > 1 {
            for (index, &(a, b, _)) in real.weighted_edges.iter().enumerate() {
                let left = info.vertex_to_owning_unit[a];
                let right = info.vertex_to_owning_unit[b];
                if left == right {
                    continue;
                }
                let (vertex, descendant) = if info.units[left].descendants.contains(&right) {
                    (a, right)
                } else if info.units[right].descendants.contains(&left) {
                    (b, left)
                } else {
                    let index = graph
                        .groups
                        .as_ref()
                        .map_or(index, |g| g.members[index][0].1);
                    return Err(FusionBlossomError::Configuration(format!(
                        "edge index {index} ({a}, {b}) crosses independent units {left} and {right} (partitions first, then fusions); \
                         place an endpoint in an interface owned by a common ancestor or change the fusion tree so one owning unit is an ancestor of the other"
                    )));
                };
                if !is_virtual[vertex] {
                    mirrors[descendant].insert(vertex);
                }
            }
        }

        // Emit empty leaves before a nonempty unit at the same start so they
        // retain their position. The library derives interface ranges from leaves.
        let mut units: Vec<_> = info.units.iter().enumerate().collect();
        units
            .sort_unstable_by_key(|(_, unit)| (unit.owning_range.start(), unit.owning_range.end()));
        let mut vertices = vec![0; real.vertex_num];
        let mut stubs = Vec::with_capacity(real.vertex_num);
        let mut next = 0;
        for (index, unit) in units {
            let start = next;
            for v in unit.owning_range.iter() {
                vertices[v] = next;
                next += 1;
            }
            let owners = unit.owning_range.iter().filter(|&v| !is_virtual[v]);
            for v in owners.chain(mirrors[index].iter().copied()) {
                stubs.push((v, next));
                next += 1;
            }
            if let Some(leaf) = partition.partitions.get_mut(index) {
                *leaf = VertexRange::new(start, next);
            }
        }
        partition.vertex_num = next;

        // A mirror may refer to a later block. Resolve endpoints only once
        // the whole map exists, keeping all group indices ahead of the stubs.
        let mut edges = Vec::with_capacity(real.weighted_edges.len() + stubs.len());
        edges.extend(
            real.weighted_edges
                .iter()
                .map(|&(a, b, w)| (vertices[a], vertices[b], w)),
        );
        edges.extend(
            stubs
                .into_iter()
                .map(|(v, stub)| (vertices[v], stub, stub_weight)),
        );
        let virtuals = real.virtual_vertices.iter().map(|&v| vertices[v]).collect();
        Ok(Self {
            initializer: SolverInitializer::new(next, edges, virtuals),
            vertices,
            partition,
        })
    }
}

/// Pre-parsed correlated DEM for fast repeated FB construction.
#[derive(Clone)]
pub struct ParsedCorrelatedDem {
    /// Number of detector nodes.
    pub num_detectors: usize,
    /// Number of observables.
    pub num_observables: usize,
    /// Per mechanism: (`detector_indices`, `observable_indices`, `original_weight`).
    pub mechanisms: Vec<(Vec<usize>, Vec<usize>, f64)>,
}

/// Connected components and reusable parity scratch space for one initializer.
struct ComponentParity {
    component_of: Vec<usize>,
    has_boundary: Vec<bool>,
    is_virtual: Vec<bool>,
    odd: Vec<bool>,
}

impl ComponentParity {
    fn new(initializer: &SolverInitializer) -> Self {
        let mut adjacent = vec![Vec::new(); initializer.vertex_num];
        for &(a, b, _) in &initializer.weighted_edges {
            adjacent[a].push(b);
            adjacent[b].push(a);
        }
        let mut component_of = vec![usize::MAX; initializer.vertex_num];
        let mut has_boundary = Vec::new();
        let mut queue = Vec::new();
        for start in 0..initializer.vertex_num {
            if component_of[start] != usize::MAX {
                continue;
            }
            let component = has_boundary.len();
            has_boundary.push(false);
            component_of[start] = component;
            queue.clear();
            queue.push(start);
            let mut next = 0;
            while next < queue.len() {
                let vertex = queue[next];
                next += 1;
                for &neighbor in &adjacent[vertex] {
                    if component_of[neighbor] == usize::MAX {
                        component_of[neighbor] = component;
                        queue.push(neighbor);
                    }
                }
            }
        }
        let mut is_virtual = vec![false; initializer.vertex_num];
        for &vertex in &initializer.virtual_vertices {
            has_boundary[component_of[vertex]] = true;
            is_virtual[vertex] = true;
        }
        Self {
            component_of,
            odd: vec![false; has_boundary.len()],
            has_boundary,
            is_virtual,
        }
    }

    /// Defects must already be validated and sorted in ascending order.
    fn validate(&mut self, defects: &[VertexIndex]) -> Result<()> {
        if defects.iter().any(|&vertex| self.is_virtual[vertex]) {
            let virtual_defects: Vec<_> = defects
                .iter()
                .copied()
                .filter(|&vertex| self.is_virtual[vertex])
                .collect();
            return Err(FusionBlossomError::InvalidSyndrome(format!(
                "virtual defect indices: {}; virtual (boundary) vertices cannot be detection \
                 events; pass defects only on detector vertices",
                format_detector_list(&virtual_defects)
            )));
        }
        for &vertex in defects {
            self.odd[self.component_of[vertex]] ^= true;
        }
        let failing_component = defects.iter().find_map(|&vertex| {
            let component = self.component_of[vertex];
            (self.odd[component] && !self.has_boundary[component]).then_some(component)
        });
        // Reset only touched components, including on failure, in O(defects).
        for &vertex in defects {
            self.odd[self.component_of[vertex]] ^= true;
        }
        if let Some(component) = failing_component {
            let detectors = defects
                .iter()
                .copied()
                .filter(|&vertex| self.component_of[vertex] == component)
                .collect();
            return Err(FusionBlossomError::NoMatching { detectors });
        }
        Ok(())
    }
}

/// Fusion Blossom decoder
pub struct FusionBlossomDecoder {
    config: FusionBlossomConfig,
    /// Map from edge index to observable mask
    edge_observables: HashMap<EdgeIndex, Vec<usize>>,
    /// Pre-computed observable bitmask per edge (for fast decode path)
    edge_obs_masks: Vec<u64>,
    /// Number of nodes (detectors)
    num_nodes: usize,
    /// Virtual boundary node (if used)
    boundary_node: Option<VertexIndex>,
    /// Public edges in insertion order, including all parallel members.
    weighted_edges: Vec<(VertexIndex, VertexIndex, Weight)>,
    /// Virtual vertices. An out-of-range entry makes decoding return
    /// [`FusionBlossomError::InvalidGraph`] when the graph is initialized.
    pub virtual_vertices: Vec<VertexIndex>,
    /// Cached solver instance for reuse
    solver: Option<Box<CachedSolver>>,
    /// Real graph with public vertex indices and grouped edges, before stubs.
    initializer: Option<GroupedGraph>,
    /// Component structure for the cached initializer, built on first nonempty decode
    component_parity: Option<ComponentParity>,
    /// Cached exclusion weight, or graph validation failure.
    constrained_weight: OnceLock<std::result::Result<Weight, ExclusionError>>,
    /// Partition config for parallel solver (None for serial)
    partition_config: Option<PartitionConfig>,
    /// Reusable buffer for defect vertices
    defect_buf: Vec<VertexIndex>,
}

impl FusionBlossomDecoder {
    fn validate_num_nodes(num_nodes: usize) -> Result<()> {
        num_nodes.checked_add(1).ok_or_else(|| {
            FusionBlossomError::Configuration(format!(
                "num_nodes {num_nodes} plus one boundary node overflows usize; pass fewer nodes"
            ))
        })?;
        Ok(())
    }

    fn observable_output(&self) -> Result<Vec<u8>> {
        let num_observables = self.config.num_observables;
        let mut observable = Vec::new();
        observable.try_reserve_exact(num_observables).map_err(|_| {
            FusionBlossomError::Configuration(format!(
                "cannot allocate num_observables {num_observables} output bytes; pass fewer observables"
            ))
        })?;
        observable.resize(num_observables, 0);
        Ok(observable)
    }

    pub(crate) fn validate_syndrome_length(&self, length: usize) -> Result<()> {
        if length != self.num_nodes {
            return Err(FusionBlossomError::InvalidDimensions {
                expected: self.num_nodes,
                actual: length,
            });
        }
        Ok(())
    }

    fn validate_syndrome_data(&mut self, data: &SyndromeData) -> Result<()> {
        self.defect_buf.clear();
        for &index in &data.defects {
            if index >= self.num_nodes {
                return Err(FusionBlossomError::InvalidSyndrome(format!(
                    "defect index {index} is out of range for num_nodes {}; pass indices below num_nodes",
                    self.num_nodes
                )));
            }
            self.defect_buf.push(index as VertexIndex);
        }
        // Reuse the fast decode buffer; sorting in place needs no allocation.
        self.defect_buf.sort_unstable();
        if let Some([index, _]) = self.defect_buf.windows(2).find(|pair| pair[0] == pair[1]) {
            return Err(FusionBlossomError::InvalidSyndrome(format!(
                "duplicate defect index {} for num_nodes {}; pass each defect once",
                index, self.num_nodes
            )));
        }
        if data
            .erasures
            .as_ref()
            .is_some_and(|edges| !edges.is_empty())
            && data
                .dynamic_weights
                .as_ref()
                .is_some_and(|weights| !weights.is_empty())
        {
            return Err(FusionBlossomError::InvalidSyndrome(
                "erasures and dynamic_weights cannot both be nonempty; pass one of them"
                    .to_string(),
            ));
        }
        let bound = self.max_safe_weight();
        for &(index, weight) in data.dynamic_weights.iter().flatten() {
            if weight < 0 || weight % 2 != 0 {
                return Err(FusionBlossomError::InvalidSyndrome(format!(
                    "dynamic weight {weight} at edge index {index} is invalid; weights must be even and non-negative"
                )));
            }
            if weight as Weight > bound {
                return Err(FusionBlossomError::InvalidSyndrome(format!(
                    "dynamic weight {weight} at edge index {index} exceeds max safe weight {bound}; pass a smaller weight"
                )));
            }
        }
        for (kind, index) in data
            .erasures
            .iter()
            .flatten()
            .map(|&i| ("erasure", i))
            .chain(
                data.dynamic_weights
                    .iter()
                    .flatten()
                    .map(|&(i, _)| ("dynamic weight", i)),
            )
        {
            if index >= self.weighted_edges.len() {
                return Err(FusionBlossomError::InvalidSyndrome(format!(
                    "{kind} edge index {index} is out of range for num_edges {}; pass indices below num_edges",
                    self.weighted_edges.len()
                )));
            }
        }
        Ok(())
    }

    fn compute_exclusion_weight(&self) -> std::result::Result<Weight, ExclusionError> {
        let mut pairs = BTreeSet::new();
        let mut sum: Weight = 0;
        let bound = self.max_safe_weight();
        let unsafe_weight = |reason: &str| {
            ExclusionError::UnsafeWeight(format!(
                "exclusion H {reason}; bound {bound}, edge count {}; reduce edge weights or edge count",
                self.weighted_edges.len()
            ))
        };
        for &(a, b, weight) in &self.weighted_edges {
            let pair = (a.min(b), a.max(b));
            if !pairs.insert(pair) {
                return Err(ExclusionError::DuplicatePair(format!(
                    "duplicate endpoint pair {pair:?}; merge parallel edges as from_dem does"
                )));
            }
            sum = sum
                .checked_add(weight)
                .ok_or_else(|| unsafe_weight("sum overflow"))?;
        }
        let h = sum
            .checked_add(2)
            .ok_or_else(|| unsafe_weight("overflow"))?;
        if h > bound {
            return Err(unsafe_weight(&format!("{h} exceeds safe limit")));
        }
        Ok(h)
    }

    fn constrained_graph_error(error: ExclusionError) -> FusionBlossomError {
        match error {
            ExclusionError::DuplicatePair(message) => FusionBlossomError::InvalidGraph(message),
            ExclusionError::UnsafeWeight(message) => FusionBlossomError::Configuration(message),
        }
    }

    fn exclusion_weight(&self) -> Result<Weight> {
        self.constrained_weight
            .get_or_init(|| self.compute_exclusion_weight())
            .clone()
            .map_err(Self::constrained_graph_error)
    }

    /// Solve using full-width library weights, without narrowing to public i32 overrides.
    pub(crate) fn decode_with_exact_weights(
        &mut self,
        defects: Vec<usize>,
        weights: Vec<(EdgeIndex, Weight)>,
    ) -> Result<Vec<usize>> {
        // Caller has validated the original syndrome and flipped commitments.
        // Flipping graph edges preserves component parity.
        // decode_constrained checks all edge indices and supplies only H,
        // guaranteed positive, even and within the safe bound by compute_exclusion_weight.
        if defects.is_empty() {
            return Ok(vec![]);
        }
        let pattern = SyndromePattern::new_dynamic_weights(defects, vec![], weights);
        if self.config.solver_type != SolverType::Serial {
            return Err(FusionBlossomError::Configuration(format!(
                "exact weights require Serial solver, got {:?}",
                self.config.solver_type
            )));
        }
        self.solve_subgraph(pattern)
    }

    pub(crate) fn max_safe_weight(&self) -> Weight {
        // Constructors check num_nodes + 1. Reserve a boundary vertex even
        // before one is added, so later boundary edges cannot invalidate weights.
        // Degree-one stubs cannot be interior to a path. A distance gains
        // at most one stub hop: num_nodes * bound + bound <= Weight::MAX.
        Weight::try_from((Weight::MAX as usize) / (self.num_nodes + 1))
            .expect("dividing Weight::MAX by a positive vertex count fits Weight")
    }

    /// Convert every floating edge weight into safe, even library milliunits.
    fn checked_weight(&self, weight: f64, bound: Weight) -> std::result::Result<Weight, String> {
        if !weight.is_finite() || weight < 0.0 {
            return Err(format!(
                "weight {weight} is invalid; pass a finite non-negative weight"
            ));
        }
        let scaled = weight * 1000.0;
        // The integer comparison also catches a bound rounded upward by its
        // f64 conversion. u128 holds every non-negative library Weight exactly.
        if scaled > bound as f64 || scaled as u128 > bound as u128 {
            return Err(format!(
                "weight {weight} scales to {scaled}, above max safe weight {bound} for {} vertices; pass a smaller weight",
                self.num_nodes + 1
            ));
        }
        Ok(((scaled as Weight) / 2) * 2)
    }

    fn static_weight(&self, weight: Option<f64>) -> Result<Weight> {
        let bound = self.max_safe_weight();
        if bound < 2 {
            return Err(FusionBlossomError::InvalidGraph(format!(
                "no valid stub weight exists for safe bound {bound} below 2; reduce num_nodes"
            )));
        }
        self.checked_weight(weight.unwrap_or(1.0), bound)
            .map_err(FusionBlossomError::InvalidGraph)
    }

    pub(crate) fn dynamic_weight(
        &self,
        weight: f64,
        bound: Weight,
    ) -> std::result::Result<i32, String> {
        let converted = self.checked_weight(weight, bound)?;
        i32::try_from(converted).map_err(|_| {
            format!("dynamic weight {weight} scales to {converted}, above i32::MAX {}; pass a smaller weight", i32::MAX)
        })
    }

    /// Create a builder for configuring a new Fusion Blossom decoder
    ///
    /// This is the recommended way to construct a decoder:
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use pecos_fusion_blossom::FusionBlossomDecoder;
    ///
    /// let decoder = FusionBlossomDecoder::builder()
    ///     .num_nodes(4)
    ///     .num_observables(2)
    ///     .add_edge(0, 1, vec![0], Some(1.0))
    ///     .add_edge(1, 2, vec![1], Some(1.0))
    ///     .build()?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn builder() -> crate::builder::FusionBlossomBuilder {
        crate::builder::FusionBlossomBuilder::new()
    }

    /// Create a new decoder with the given configuration
    ///
    /// # Errors
    ///
    /// Returns [`FusionBlossomError::Configuration`] if `num_nodes` is absent or
    /// `num_nodes + 1` overflows.
    pub fn new(config: FusionBlossomConfig) -> Result<Self> {
        let num_nodes = config.num_nodes.ok_or_else(|| {
            FusionBlossomError::Configuration("num_nodes must be specified".to_string())
        })?;

        Self::validate_num_nodes(num_nodes)?;

        Ok(Self {
            config,
            edge_observables: HashMap::new(),
            edge_obs_masks: Vec::new(),
            partition_config: None,
            num_nodes,
            boundary_node: None,
            weighted_edges: Vec::new(),
            virtual_vertices: Vec::new(),
            solver: None,
            initializer: None,
            component_parity: None,
            constrained_weight: OnceLock::new(),
            defect_buf: Vec::new(),
        })
    }

    /// Create decoder from a `DemMatchingGraph`.
    ///
    /// # Errors
    ///
    /// Returns error if the graph is empty or construction fails.
    pub fn from_matching_graph(graph: &pecos_decoder_core::dem::DemMatchingGraph) -> Result<Self> {
        Self::from_matching_graph_with_solver_type(graph, SolverType::Serial)
    }

    /// Create decoder from a `DemMatchingGraph` with an explicit supported solver.
    ///
    /// # Errors
    ///
    /// Returns an error if the graph is invalid, construction fails, or the
    /// parallel solver is requested without its required partition configuration.
    pub fn from_matching_graph_with_solver_type(
        graph: &pecos_decoder_core::dem::DemMatchingGraph,
        solver_type: SolverType,
    ) -> Result<Self> {
        Self::validate_dem_solver_type(solver_type)?;
        // Matching decoders pack observable flips into a u64; reject >64-observable
        // DEMs as an error rather than overflow-panicking in the `1 << o` loop below.
        graph
            .ensure_observables_fit_u64()
            .map_err(FusionBlossomError::from)?;
        let config = FusionBlossomConfig {
            num_nodes: Some(graph.num_detectors),
            num_observables: graph.num_observables,
            solver_type,
            max_tree_size: None,
        };
        Self::check_matching_graph_priors(graph)?;
        let mut decoder = Self::new(config)?;
        for edge in &graph.edges {
            let obs: Vec<usize> = edge.observables.iter().map(|&o| o as usize).collect();
            match edge.node2 {
                Some(n2) => {
                    decoder.add_edge(edge.node1 as usize, n2 as usize, &obs, Some(edge.weight))?;
                }
                None => {
                    decoder.add_boundary_edge(edge.node1 as usize, &obs, Some(edge.weight))?;
                }
            }
        }
        decoder.build_obs_masks();
        Ok(decoder)
    }

    /// Reject a DEM matching graph holding an edge whose prior gives a negative weight.
    ///
    /// # Errors
    ///
    /// Returns [`FusionBlossomError::Configuration`] naming the first edge
    /// probability above 0.5.
    pub fn check_matching_graph_priors(
        graph: &pecos_decoder_core::dem::DemMatchingGraph,
    ) -> Result<()> {
        graph
            .edges
            .iter()
            .try_for_each(|edge| check_prior_weight(edge.probability))
    }

    /// Create decoder from a DEM string.
    ///
    /// # Errors
    ///
    /// Returns error if the DEM is malformed.
    pub fn from_dem(dem: &str) -> Result<Self> {
        Self::from_dem_with_solver_type(dem, SolverType::Serial)
    }

    /// Create decoder from a DEM string with an explicit supported solver.
    ///
    /// # Errors
    ///
    /// Returns an error if the DEM is malformed or the parallel solver is
    /// requested without its required partition configuration.
    pub fn from_dem_with_solver_type(dem: &str, solver_type: SolverType) -> Result<Self> {
        let graph = pecos_decoder_core::dem::DemMatchingGraph::from_dem_str(dem)
            .map_err(FusionBlossomError::from)?;
        Self::from_matching_graph_with_solver_type(&graph, solver_type)
    }

    /// Parse a DEM string into a reusable structure for correlated FB construction.
    ///
    /// # Errors
    ///
    /// Returns error if the DEM is malformed, or a
    /// [`FusionBlossomError::Configuration`] if a graphlike mechanism's prior
    /// is above 0.5.
    pub fn parse_correlated_dem(dem: &str) -> Result<ParsedCorrelatedDem> {
        use pecos_decoder_core::dem::DemCheckMatrix;

        let dcm = DemCheckMatrix::from_dem_str(dem).map_err(FusionBlossomError::from)?;

        let mut mechanisms = Vec::new();
        for m in 0..dcm.num_mechanisms {
            let p = dcm.error_priors[m];
            if p <= 0.0 {
                continue;
            }

            let detectors: Vec<usize> = (0..dcm.num_detectors)
                .filter(|&d| dcm.check_matrix[[d, m]] != 0)
                .collect();

            let obs: Vec<usize> = (0..dcm.num_observables)
                .filter(|&o| dcm.observable_matrix[[o, m]] != 0)
                .collect();

            // Only graphlike (1-2 detector) mechanisms.
            if detectors.len() > 2 {
                continue;
            }
            // Check the prior itself: a weight cannot represent p = 1, and
            // perturbation clamps negative weights to a positive floor.
            if !detectors.is_empty() {
                check_prior_weight(p)?;
            }
            let weight = if p < 1.0 { ((1.0 - p) / p).ln() } else { 0.0 };
            mechanisms.push((detectors, obs, weight));
        }

        Ok(ParsedCorrelatedDem {
            num_detectors: dcm.num_detectors,
            num_observables: dcm.num_observables,
            mechanisms,
        })
    }

    /// Build a correlated FB decoder from pre-parsed data with optional weight perturbation.
    ///
    /// `weight_factors[i]` multiplies the i-th mechanism's weight. Pass `None` for no perturbation.
    /// Mechanisms on the same endpoints are merged as independent events,
    /// `p1 * (1 - p2) + p2 * (1 - p1)`, matching PM's INDEPENDENT strategy, and
    /// the edge keeps the highest-probability mechanism's observables (the
    /// first such mechanism's on ties).
    ///
    /// # Errors
    ///
    /// Returns error if construction fails, or a
    /// [`FusionBlossomError::Configuration`] if a mechanism's unperturbed prior
    /// is above 0.5.
    pub fn from_parsed_correlated(
        parsed: &ParsedCorrelatedDem,
        weight_factors: Option<&[f64]>,
    ) -> Result<Self> {
        // Matching decoders pack observable flips into a u64; reject >64-observable
        // DEMs as an error rather than overflow-panicking in build_obs_masks.
        if parsed.num_observables > 64 {
            return Err(FusionBlossomError::Configuration(format!(
                "this matching decoder packs observables into a u64 and supports at most 64 \
                 observables, but the DEM has {}; use the 'pymatching' decoder or \
                 LogicalSubgraphDecoder for wider observable sets",
                parsed.num_observables
            )));
        }
        let config = FusionBlossomConfig {
            num_nodes: Some(parsed.num_detectors),
            num_observables: parsed.num_observables,
            ..Default::default()
        };
        let mut decoder = Self::new(config)?;

        // Deduplicate edges: merge probabilities as independent (XOR) events and
        // keep the highest-probability mechanism's observables, the first on ties.
        // Key: (min_node, max_node, is_boundary). Value: (obs, prob, best_prob).
        let mut edge_map: BTreeMap<(usize, usize, bool), ParsedEdgeInfo> = BTreeMap::new();

        for (i, (detectors, obs, base_weight)) in parsed.mechanisms.iter().enumerate() {
            let key = match detectors.len() {
                1 => (detectors[0], usize::MAX, true),
                2 => {
                    let (a, b) = if detectors[0] < detectors[1] {
                        (detectors[0], detectors[1])
                    } else {
                        (detectors[1], detectors[0])
                    };
                    (a, b, false)
                }
                _ => continue,
            };
            // Check the unperturbed prior: the weight floor below would turn a
            // negative weight (prior above 0.5) into a positive one.
            check_prior_weight(1.0 / (1.0 + base_weight.exp()))?;

            let weight = if let Some(factors) = weight_factors {
                if i < factors.len() {
                    (base_weight * factors[i]).max(0.01)
                } else {
                    *base_weight
                }
            } else {
                *base_weight
            };
            // Convert weight to probability for merging.
            let prob = 1.0 / (1.0 + weight.exp());

            match edge_map.entry(key) {
                std::collections::btree_map::Entry::Vacant(entry) => {
                    entry.insert(ParsedEdgeInfo {
                        obs: obs.clone(),
                        prob,
                        best_prob: prob,
                    });
                }
                std::collections::btree_map::Entry::Occupied(mut entry) => {
                    let entry = entry.get_mut();
                    entry.prob =
                        pecos_decoder_core::correlation_table::bernoulli_xor(entry.prob, prob);
                    if prob > entry.best_prob {
                        entry.obs.clone_from(obs);
                        entry.best_prob = prob;
                    }
                }
            }
        }

        // Every merged prior is at most 0.5: each input is, and so is their XOR.
        for ((n1, n2, is_boundary), info) in &edge_map {
            // Convert combined probability back to weight.
            let p = info.prob.clamp(1e-15, 1.0 - 1e-15);
            let weight = ((1.0 - p) / p).ln();
            if *is_boundary {
                decoder.add_boundary_edge(*n1, &info.obs, Some(weight))?;
            } else {
                decoder.add_edge(*n1, *n2, &info.obs, Some(weight))?;
            }
        }

        decoder.build_obs_masks();
        Ok(decoder)
    }

    /// Create a Legacy decoder from a pre-parsed `DemCheckMatrix`.
    ///
    /// Like [`Self::from_dem_correlated`] but skips DEM string parsing. It keeps
    /// separate public edges for parallel mechanisms. The lowest-weight member
    /// supplies the observables, with ties going to the first added. Optional
    /// `weight_factors` multiply mechanism weights, with a floor of 0.01, before
    /// this comparison. It sets [`SolverType::Legacy`], which decodes like
    /// Serial; this only means `solver_type()` reports Legacy and constrained
    /// matching is rejected.
    ///
    /// # Errors
    ///
    /// Returns error if construction fails.
    pub fn from_check_matrix_correlated(
        dcm: &pecos_decoder_core::dem::DemCheckMatrix,
        weight_factors: Option<&[f64]>,
    ) -> Result<Self> {
        // Matching decoders pack observable flips into a u64; reject >64-observable
        // DEMs as an error rather than overflow-panicking in build_obs_masks.
        dcm.ensure_observables_fit_u64()
            .map_err(FusionBlossomError::from)?;
        let config = FusionBlossomConfig {
            num_nodes: Some(dcm.num_detectors),
            num_observables: dcm.num_observables,
            solver_type: SolverType::Legacy,
            ..Default::default()
        };
        let mut decoder = Self::new(config)?;

        // Each mechanism with a positive prior on one or two detectors gets its
        // own public edge. The wrapper merges parallel edges before the library
        // sees them.
        for m in 0..dcm.num_mechanisms {
            let p = dcm.error_priors[m];
            if p <= 0.0 {
                continue;
            }

            let detectors: Vec<usize> = (0..dcm.num_detectors)
                .filter(|&d| dcm.check_matrix[[d, m]] != 0)
                .collect();

            let obs: Vec<usize> = (0..dcm.num_observables)
                .filter(|&o| dcm.observable_matrix[[o, m]] != 0)
                .collect();

            let mut weight = if p < 1.0 { ((1.0 - p) / p).ln() } else { 0.0 };

            if let Some(factors) = weight_factors
                && m < factors.len()
            {
                weight *= factors[m];
                weight = weight.max(0.01);
            }
            if matches!(detectors.len(), 1 | 2) {
                check_prior_weight(p)?;
            }

            match detectors.len() {
                1 => {
                    decoder.add_boundary_edge(detectors[0], &obs, Some(weight))?;
                }
                2 => {
                    decoder.add_edge(detectors[0], detectors[1], &obs, Some(weight))?;
                }
                _ => {}
            }
        }

        decoder.build_obs_masks();
        Ok(decoder)
    }

    /// Create a Serial decoder from a DEM, keeping a public edge for each
    /// positive-probability one- or two-detector mechanism.
    ///
    /// Unlike [`Self::from_dem`], this preserves parallel mechanisms as
    /// separate public edges. The solver sees their minimum weight. The
    /// first member attaining that minimum for the shot supplies the
    /// reported edge index and observables. Hyperedges are skipped.
    ///
    /// # Errors
    ///
    /// Returns error if the DEM is malformed.
    pub fn from_dem_correlated(dem: &str) -> Result<Self> {
        Self::from_dem_correlated_with_solver_type(dem, SolverType::Serial)
    }

    /// Create a correlated decoder from a DEM string with an explicit supported solver.
    ///
    /// Both Serial and Legacy preserve public parallel edges as in
    /// [`Self::from_dem_correlated`]. The lowest-weight member for the shot
    /// supplies the observables, with ties going to the first added.
    ///
    /// # Errors
    ///
    /// Returns an error if the DEM is malformed or the parallel solver is
    /// requested without its required partition configuration.
    pub fn from_dem_correlated_with_solver_type(
        dem: &str,
        solver_type: SolverType,
    ) -> Result<Self> {
        use pecos_decoder_core::dem::DemCheckMatrix;

        Self::validate_dem_solver_type(solver_type)?;
        let dcm = DemCheckMatrix::from_dem_str(dem).map_err(FusionBlossomError::from)?;
        // Matching decoders pack observable flips into a u64; reject >64-observable
        // DEMs as an error rather than overflow-panicking in build_obs_masks.
        dcm.ensure_observables_fit_u64()
            .map_err(FusionBlossomError::from)?;

        let config = FusionBlossomConfig {
            num_nodes: Some(dcm.num_detectors),
            num_observables: dcm.num_observables,
            solver_type,
            max_tree_size: None,
        };
        let mut decoder = Self::new(config)?;

        for m in 0..dcm.num_mechanisms {
            let p = dcm.error_priors[m];
            if p <= 0.0 {
                continue;
            }

            let detectors: Vec<usize> = (0..dcm.num_detectors)
                .filter(|&d| dcm.check_matrix[[d, m]] != 0)
                .collect();

            let obs: Vec<usize> = (0..dcm.num_observables)
                .filter(|&o| dcm.observable_matrix[[o, m]] != 0)
                .collect();

            let weight = if p < 1.0 { ((1.0 - p) / p).ln() } else { 0.0 };
            if matches!(detectors.len(), 1 | 2) {
                check_prior_weight(p)?;
            }

            match detectors.len() {
                1 => {
                    decoder.add_boundary_edge(detectors[0], &obs, Some(weight))?;
                }
                2 => {
                    decoder.add_edge(detectors[0], detectors[1], &obs, Some(weight))?;
                }
                _ => {} // Skip hyperedges
            }
        }

        decoder.build_obs_masks();
        Ok(decoder)
    }

    fn validate_dem_solver_type(solver_type: SolverType) -> Result<()> {
        if solver_type == SolverType::Parallel {
            return Err(FusionBlossomError::Configuration(
                "solver_type 'parallel' requires a partition configuration, which the DEM constructor does not accept"
                    .to_string(),
            ));
        }
        Ok(())
    }

    /// Create decoder from a standard QEC code
    ///
    /// # Errors
    ///
    /// Returns [`FusionBlossomError::Configuration`] for invalid code distance,
    /// probability, maximum half-weight, observable count or node count.
    pub fn from_standard_code(code: StandardCode, config: FusionBlossomConfig) -> Result<Self> {
        let (d, p, max_half_weight) = match code {
            StandardCode::CodeCapacityPlanar {
                d,
                p,
                max_half_weight,
            }
            | StandardCode::PhenomenologicalPlanar {
                d,
                p,
                max_half_weight,
                ..
            }
            | StandardCode::CircuitLevelPlanar {
                d,
                p,
                max_half_weight,
            }
            | StandardCode::CodeCapacityRotated {
                d,
                p,
                max_half_weight,
            }
            | StandardCode::PhenomenologicalRotated {
                d,
                p,
                max_half_weight,
                ..
            } => (d, p, max_half_weight),
        };
        if let Some(num_nodes) = config.num_nodes {
            Self::validate_num_nodes(num_nodes)?;
        }
        if d < 3 || d.is_multiple_of(2) {
            return Err(FusionBlossomError::Configuration(format!(
                "distance d {d} is invalid; pass an odd distance at least 3"
            )));
        }
        // Circuit-level diagonal edges have probability p/3, so they retain
        // positive weights at p=0.5. Other standard codes have no positive
        // maximum weight at that endpoint, which the library rejects.
        let circuit_level = matches!(code, StandardCode::CircuitLevelPlanar { .. });
        if !(0.0..=0.5).contains(&p) || (!circuit_level && p >= 0.5) {
            let range = if circuit_level {
                "[0, 0.5]"
            } else {
                "[0, 0.5)"
            };
            return Err(FusionBlossomError::Configuration(format!(
                "error probability p {p} is invalid for standard-code weights; pass a probability in {range}"
            )));
        }
        if max_half_weight < 0 || (max_half_weight as Weight).checked_mul(2).is_none() {
            return Err(FusionBlossomError::Configuration(format!(
                "max_half_weight {max_half_weight} is invalid; pass a non-negative half-weight whose double fits the library weight type"
            )));
        }
        if config.num_observables == 0 {
            return Err(FusionBlossomError::Configuration(
                "num_observables 0 cannot label standard-code edges; pass at least one observable"
                    .to_string(),
            ));
        }
        let example_code: Box<dyn ExampleCode> = match code {
            StandardCode::CodeCapacityPlanar {
                d,
                p,
                max_half_weight,
            } => Box::new(CodeCapacityPlanarCode::new(
                d as VertexIndex,
                p,
                max_half_weight as Weight,
            )),
            StandardCode::PhenomenologicalPlanar {
                d,
                p,
                p_measurement: _,
                max_half_weight,
            } => {
                // Note: PhenomenologicalPlanarCode takes noisy_measurements count, not probability
                // Using d-1 as a reasonable default for number of measurement rounds
                Box::new(PhenomenologicalPlanarCode::new(
                    d as VertexIndex,
                    (d - 1) as VertexIndex,
                    p,
                    max_half_weight as Weight,
                ))
            }
            StandardCode::CircuitLevelPlanar {
                d,
                p,
                max_half_weight,
            } => {
                // CircuitLevelPlanarCode also needs noisy_measurements count
                Box::new(CircuitLevelPlanarCode::new(
                    d as VertexIndex,
                    (d - 1) as VertexIndex,
                    p,
                    max_half_weight as Weight,
                ))
            }
            StandardCode::CodeCapacityRotated {
                d,
                p,
                max_half_weight,
            } => Box::new(CodeCapacityRotatedCode::new(
                d as VertexIndex,
                p,
                max_half_weight as Weight,
            )),
            StandardCode::PhenomenologicalRotated {
                d,
                p,
                p_measurement: _,
                max_half_weight,
            } => {
                // Using d-1 measurement rounds
                Box::new(PhenomenologicalRotatedCode::new(
                    d as VertexIndex,
                    (d - 1) as VertexIndex,
                    p,
                    max_half_weight as Weight,
                ))
            }
        };

        let initializer = example_code.get_initializer();
        let num_nodes = initializer.vertex_num;
        Self::validate_num_nodes(num_nodes)?;

        // Extract edge observables from the code
        let mut edge_observables = HashMap::new();
        // Note: Fusion Blossom's example codes don't directly expose observables,
        // so we'll use a simple mapping based on edge index
        for (i, _) in initializer.weighted_edges.iter().enumerate() {
            let observable = i % config.num_observables;
            if observable >= 64 {
                return Err(FusionBlossomError::Configuration(format!(
                    "num_observables {} generates observable index {observable}, outside the u64 mask; pass at most 64 observables",
                    config.num_observables
                )));
            }
            edge_observables.insert(i as EdgeIndex, vec![observable]);
        }

        let mut decoder = Self {
            config: FusionBlossomConfig {
                num_nodes: Some(num_nodes),
                ..config
            },
            edge_observables,
            edge_obs_masks: Vec::new(),
            num_nodes,
            boundary_node: None,
            weighted_edges: initializer.weighted_edges,
            virtual_vertices: initializer.virtual_vertices,
            solver: None,
            initializer: None,
            component_parity: None,
            constrained_weight: OnceLock::new(),
            partition_config: None,
            defect_buf: Vec::new(),
        };

        // Identify boundary nodes from virtual vertices
        if !decoder.virtual_vertices.is_empty() {
            decoder.boundary_node = Some(decoder.virtual_vertices[0]);
        }

        Ok(decoder)
    }

    /// Fail loud if any observable index is `>= 64`: this decoder packs
    /// observable flips into a `u64` (`1 << index`) in `build_obs_masks`, so a
    /// wider index would overflow-panic. Reject it where observables enter the
    /// decoder (every edge-construction path) rather than at the later shift.
    fn check_observable_indices(observables: &[usize]) -> Result<()> {
        if let Some(&o) = observables.iter().find(|&&o| o >= 64) {
            return Err(FusionBlossomError::InvalidGraph(format!(
                "observable index {o} exceeds the 64 this decoder packs into a u64; use the \
                 'pymatching' decoder or LogicalSubgraphDecoder for wider observable sets"
            )));
        }
        Ok(())
    }

    /// Add an edge to the graph
    ///
    /// Parallel edges are allowed in either orientation.
    /// Each gets its own public index. The decoder reports the member with
    /// the lowest weight for the shot, choosing the first added on ties.
    /// Weights round down to even milliunits, and are compared after rounding.
    /// Values below 0.002 cost zero.
    ///
    /// # Errors
    ///
    /// Returns [`FusionBlossomError::InvalidGraph`] if:
    /// - Either node index is out of bounds, or both endpoints are the same
    /// - The weight is negative, non-finite or scales above `Weight::MAX / (num_nodes + 1)`
    /// - Any observable index is `>= 64`
    /// - The safe bound is below the minimum stub weight 2; reduce `num_nodes`
    pub fn add_edge(
        &mut self,
        node1: usize,
        node2: usize,
        observables: &[usize],
        weight: Option<f64>,
    ) -> Result<()> {
        if node1 >= self.num_nodes || node2 >= self.num_nodes {
            return Err(FusionBlossomError::InvalidGraph(format!(
                "Node indices {} or {} out of bounds (must be < {})",
                node1, node2, self.num_nodes
            )));
        }
        if node1 == node2 {
            return Err(FusionBlossomError::InvalidGraph(format!(
                "self-loop edge ({node1}, {node2}) is invalid; pass two distinct nodes"
            )));
        }
        Self::check_observable_indices(observables)?;

        let weight_int = self.static_weight(weight)?;

        let edge_idx = self.weighted_edges.len() as EdgeIndex;
        self.weighted_edges
            .push((node1 as VertexIndex, node2 as VertexIndex, weight_int));

        if !observables.is_empty() {
            self.edge_observables.insert(edge_idx, observables.to_vec());
        }

        self.clear_solver_cache();
        self.edge_obs_masks.clear();
        Ok(())
    }

    /// Add a boundary edge (connects a node to the boundary)
    ///
    /// Parallel boundary edges from the same node are allowed.
    /// Each gets its own public index. The decoder reports the member with
    /// the lowest weight for the shot, choosing the first added on ties.
    /// Weights round down to even milliunits, and are compared after rounding.
    /// Values below 0.002 cost zero.
    ///
    /// # Errors
    ///
    /// Returns [`FusionBlossomError::InvalidGraph`] if:
    /// - The node index is out of bounds
    /// - The weight is negative, non-finite or scales above `Weight::MAX / (num_nodes + 1)`
    /// - Any observable index is `>= 64`
    /// - The safe bound is below the minimum stub weight 2; reduce `num_nodes`
    pub fn add_boundary_edge(
        &mut self,
        node: usize,
        observables: &[usize],
        weight: Option<f64>,
    ) -> Result<()> {
        if node >= self.num_nodes {
            return Err(FusionBlossomError::InvalidGraph(format!(
                "Node index {} out of bounds (must be < {})",
                node, self.num_nodes
            )));
        }
        Self::check_observable_indices(observables)?;

        let weight_int = self.static_weight(weight)?;

        // Create a virtual boundary node if not already created.
        let boundary_node = *self.boundary_node.get_or_insert_with(|| {
            self.virtual_vertices.push(self.num_nodes as VertexIndex);
            self.num_nodes as VertexIndex
        });

        let edge_idx = self.weighted_edges.len() as EdgeIndex;
        self.weighted_edges
            .push((node as VertexIndex, boundary_node, weight_int));

        if !observables.is_empty() {
            self.edge_observables.insert(edge_idx, observables.to_vec());
        }

        self.clear_solver_cache();
        self.edge_obs_masks.clear();
        Ok(())
    }

    /// Create decoder from a check matrix
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - [`FusionBlossomError::Configuration`] if `num_nodes` cannot be set
    /// - [`FusionBlossomError::InvalidCheckMatrix`] if a column has more than 2 non-zero entries
    /// - [`FusionBlossomError::InvalidGraph`] if edge addition fails
    pub fn from_check_matrix(
        check_matrix: &Array2<u8>,
        weights: Option<&[f64]>,
        config: FusionBlossomConfig,
    ) -> Result<Self> {
        let num_rows = check_matrix.nrows();
        let num_cols = check_matrix.ncols();
        if let Some(weights) = weights
            && weights.len() != num_cols
        {
            return Err(FusionBlossomError::Configuration(format!(
                "weights length {} does not match {num_cols} columns; pass one weight per column",
                weights.len()
            )));
        }

        let mut decoder = Self::new(FusionBlossomConfig {
            num_nodes: Some(num_rows),
            ..config
        })?;

        // Process each column (error)
        for col in 0..num_cols {
            let mut non_zero_rows = Vec::new();
            for row in 0..num_rows {
                if check_matrix[[row, col]] != 0 {
                    non_zero_rows.push(row);
                }
            }

            let weight = weights.map(|w| w[col]);

            match non_zero_rows.len() {
                0 => {
                    // No edge for this error
                }
                1 => {
                    // Boundary edge
                    decoder.add_boundary_edge(non_zero_rows[0], &[col], weight)?;
                }
                2 => {
                    // Regular edge between two nodes
                    decoder.add_edge(non_zero_rows[0], non_zero_rows[1], &[col], weight)?;
                }
                _ => {
                    return Err(FusionBlossomError::InvalidCheckMatrix(format!(
                        "Column {} has {} non-zero entries, expected 1 or 2",
                        col,
                        non_zero_rows.len()
                    )));
                }
            }
        }

        Ok(decoder)
    }

    /// Set partition config for parallel solving.
    ///
    /// The partition config splits the matching graph across threads for
    /// intra-shot parallelism. This switches the solver type to Parallel and
    /// rebuilds the solver on the next decode.
    ///
    /// When building the solver, decoding returns [`FusionBlossomError::Configuration`]
    /// for invalid partitions instead of panicking. `vertex_num` must include every
    /// vertex, including an appended boundary and any isolated trailing vertices.
    /// Edges between independent units require an interface or a fusion that makes
    /// one owner an ancestor of the other. With multiple leaves, erasures and dynamic
    /// weights also return `Configuration`. Use the Serial solver for those shots.
    pub fn set_partition_config(&mut self, config: PartitionConfig) {
        self.partition_config = Some(config);
        self.config.solver_type = SolverType::Parallel;
        self.solver = None; // force solver recreation
    }

    /// Drop the cached solver so the next solve rebuilds it.
    ///
    /// Decodes need no `clear()` between shots. Each solve starts with clean state.
    pub fn clear(&mut self) {
        self.solver = None;
    }

    /// The appended boundary is extra. Standard codes count virtuals in `num_nodes`.
    fn real_vertex_count(&self) -> usize {
        self.num_nodes + usize::from(self.boundary_node == Some(self.num_nodes))
    }

    fn get_or_create_initializer(&mut self) -> Result<&GroupedGraph> {
        if self.initializer.is_none() {
            let vertex_num = self.real_vertex_count();
            if let Some(&v) = self.virtual_vertices.iter().find(|&&v| v >= vertex_num) {
                return Err(FusionBlossomError::InvalidGraph(format!(
                    "virtual vertex {v} is out of range; pass a vertex below {vertex_num}"
                )));
            }
            self.initializer = Some(GroupedGraph::new(
                vertex_num,
                &self.weighted_edges,
                self.virtual_vertices.clone(),
            ));
        }
        Ok(self
            .initializer
            .as_ref()
            .expect("real initializer was built above"))
    }

    /// Validate the sorted defect buffer against the graph used by the solver.
    fn validate_component_parity(&mut self) -> Result<()> {
        // Public virtual vertices can change without going through an edge setter.
        if self
            .initializer
            .as_ref()
            .is_some_and(|graph| graph.real.virtual_vertices != self.virtual_vertices)
        {
            self.clear_solver_cache();
        }
        if self.defect_buf.is_empty() {
            return Ok(());
        }
        if self.component_parity.is_none() {
            let initializer = self.get_or_create_initializer()?;
            self.component_parity = Some(ComponentParity::new(&initializer.real));
        }
        self.component_parity
            .as_mut()
            .expect("component parity is initialized above")
            .validate(&self.defect_buf)
    }

    pub(crate) fn partition_count(&self) -> usize {
        self.partition_config
            .as_ref()
            .map_or(0, |p| p.partitions.len())
    }

    // PartitionConfig::info asserts its input invariants. Check caller-supplied
    // ranges and fusion dependencies before using them to index the real graph.
    fn solver_partition(&self) -> Result<PartitionConfig> {
        let n = self.real_vertex_count();
        if self.config.solver_type != SolverType::Parallel {
            return Ok(PartitionConfig::new(n));
        }
        let config = self.partition_config.as_ref().ok_or_else(|| {
            FusionBlossomError::Configuration(
                "solver type Parallel requires a partition config; set a partition config before decoding".to_string()
            )
        })?;
        if config.vertex_num != n {
            return Err(FusionBlossomError::Configuration(format!(
                "partition vertex_num {} does not match the graph; include all {n} vertices, including the boundary",
                config.vertex_num
            )));
        }
        let mut active = Vec::new();
        for &leaf in &config.partitions {
            if leaf.start() > leaf.end() || leaf.end() > n {
                return Err(FusionBlossomError::Configuration(format!(
                    "invalid partition {leaf:?}; use an ordered range within 0..{n}"
                )));
            }
            active.push(Some(leaf));
        }
        for &(left, right) in &config.fusions {
            let invalid = || {
                FusionBlossomError::Configuration(format!(
                    "invalid fusion ({left}, {right}); fuse two available non-overlapping units in vertex order"
                ))
            };
            let a = active
                .get_mut(left)
                .and_then(Option::take)
                .ok_or_else(invalid)?;
            let b = active
                .get_mut(right)
                .and_then(Option::take)
                .ok_or_else(invalid)?;
            if a.end() > b.start() {
                return Err(invalid());
            }
            active.push(Some(VertexRange::new(a.start(), b.end())));
        }
        let mut roots = active.into_iter().flatten();
        if roots.next() != Some(VertexRange::new(0, n)) || roots.next().is_some() {
            return Err(FusionBlossomError::Configuration(format!(
                "incomplete partition {config:?}; fuse all units into one range covering 0..{n}"
            )));
        }
        Ok(config.clone())
    }

    fn take_or_create_solver(&mut self) -> Result<Box<CachedSolver>> {
        if let Some(cached) = self.solver.take() {
            return Ok(cached);
        }
        let partition = self.solver_partition()?;
        let stub_weight = self.max_safe_weight() & !1;
        let SolverLayout {
            initializer,
            vertices,
            partition,
        } = SolverLayout::new(self.get_or_create_initializer()?, partition, stub_weight)?;

        let solver = match self.config.solver_type {
            // The library's LegacySolverSerial uses the same modules as
            // SolverSerial but builds correction paths without the shot's
            // erasures or dynamic weights (#1923), so Legacy runs SolverSerial.
            SolverType::Legacy => Solver::Serial(Box::new(SolverSerial::new(&initializer))),
            SolverType::Serial => {
                let solver = SolverSerial::new(&initializer);
                if let Some(max_tree_size) = self.config.max_tree_size {
                    solver.primal_module.write().max_tree_size = max_tree_size;
                }
                Solver::Serial(Box::new(solver))
            }
            SolverType::Parallel => {
                let solver =
                    SolverDualParallel::new(&initializer, &partition.info(), serde_json::json!({}));
                if let Some(max_tree_size) = self.config.max_tree_size {
                    solver.primal_module.write().max_tree_size = max_tree_size;
                }
                Solver::Parallel(Box::new(solver))
            }
        };

        Ok(Box::new(CachedSolver { solver, vertices }))
    }

    /// Translate public modifiers to group indices and restore public edges
    /// for every caller, including fast-mask and constrained decodes.
    fn solve_subgraph(&mut self, mut pattern: SyndromePattern) -> Result<Vec<EdgeIndex>> {
        use fusion_blossom::mwpm_solver::PrimalDualSolver;

        let graph = self.get_or_create_initializer()?;
        let group_count = graph.real.weighted_edges.len();
        let choices = match &graph.groups {
            Some(groups) if !pattern.erasures.is_empty() || !pattern.dynamic_weights.is_empty() => {
                groups.translate(&mut pattern)
            }
            _ => BTreeMap::new(),
        };

        // Return the solver to the cache only after a successful solve. If
        // the library unwinds, its partially modified state goes with it.
        let mut cached = self.take_or_create_solver()?;
        for v in &mut pattern.defect_vertices {
            *v = cached.vertices[*v];
        }
        // Clear before solving so the previous shot's syndrome, erasures and
        // dynamic weights are gone.
        let mut edges = match &mut cached.solver {
            Solver::Serial(s) => {
                s.clear();
                s.solve(&pattern);
                s.subgraph()
            }
            Solver::Parallel(s) => {
                s.clear();
                s.solve(&pattern);
                s.subgraph()
            }
        };
        assert!(
            edges.iter().all(|&edge| edge < group_count),
            "a T-join contains only real edges because a stub is a non-defect leaf"
        );
        self.solver = Some(cached);
        if let Some(groups) = self.initializer.as_ref().and_then(|g| g.groups.as_ref()) {
            for edge in &mut edges {
                *edge = choices
                    .get(edge)
                    .copied()
                    .unwrap_or(groups.static_choice[*edge]);
            }
        }
        Ok(edges)
    }

    /// Decode a syndrome with advanced options and decoding options
    ///
    /// # Errors
    ///
    /// Returns [`FusionBlossomError::InvalidSyndrome`] for out-of-range or
    /// duplicate defects, defects on virtual (boundary) vertices,
    /// out-of-range erasure or dynamic-weight edge indices,
    /// simultaneous nonempty erasures and dynamic weights, or negative/odd integer
    /// dynamic weights (weights must be even), or weights above
    /// `Weight::MAX / (num_nodes + 1)`.
    /// Returns [`FusionBlossomError::NoMatching`] for an odd number of detection
    /// events in a connected component with no boundary.
    /// Returns [`FusionBlossomError::Configuration`] for a missing or invalid Parallel
    /// partition config or for erasures or dynamic weights with multiple partitions.
    /// Returns [`FusionBlossomError::Configuration`] if observable output cannot
    /// be allocated.
    pub fn decode_with_options(
        &mut self,
        syndrome_data: SyndromeData,
        _options: DecodingOptions,
    ) -> Result<DecodingResult> {
        self.validate_syndrome_data(&syndrome_data)?;
        let erasures = syndrome_data.erasures.unwrap_or_default();
        let dynamic_weights = syndrome_data.dynamic_weights.unwrap_or_default();
        // The parallel dual module sends global edge indices to unit-local lists.
        let partitions = self.partition_count();
        if partitions > 1 && (!erasures.is_empty() || !dynamic_weights.is_empty()) {
            return Err(FusionBlossomError::Configuration(format!(
                "Parallel with multiple partitions ({partitions}) cannot apply erasures or dynamic weights using global edge indices; use the Serial solver"
            )));
        }
        self.validate_component_parity()?;
        let mut observable = self.observable_output()?;

        if syndrome_data.defects.is_empty() {
            // No defects, return empty result
            return Ok(DecodingResult {
                observable,
                weight: 0.0,
                matched_edges: Vec::new(),
                perfect_matching: None,
            });
        }

        let pattern = SyndromePattern::new_dynamic_weights(
            syndrome_data.defects,
            erasures,
            dynamic_weights
                .into_iter()
                .map(|(index, weight)| (index, weight as Weight))
                .collect(),
        );
        let matched_edges = self.solve_subgraph(pattern)?;

        // Calculate observables
        let mut total_weight = 0.0;

        for &edge_idx in &matched_edges {
            if let Some(obs_indices) = self.edge_observables.get(&edge_idx) {
                for &obs_idx in obs_indices {
                    if obs_idx < self.config.num_observables {
                        observable[obs_idx] ^= 1;
                    }
                }
            }

            total_weight += self.weighted_edges[edge_idx].2 as f64 / 1000.0;
        }

        Ok(DecodingResult {
            observable,
            weight: total_weight,
            matched_edges,
            perfect_matching: None,
        })
    }

    /// Decode a syndrome with advanced options (backwards compatibility)
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::decode_with_options`].
    pub fn decode_advanced(&mut self, syndrome_data: SyndromeData) -> Result<DecodingResult> {
        self.decode_with_options(syndrome_data, DecodingOptions::default())
    }

    /// Decode a syndrome (simple interface)
    ///
    /// # Errors
    ///
    /// Returns [`FusionBlossomError::InvalidDimensions`] if the syndrome length doesn't
    /// match the number of nodes in the decoder, and the syndrome, allocation and
    /// solver configuration errors documented by [`Self::decode_with_options`].
    pub fn decode(&mut self, syndrome: &ArrayView1<u8>) -> Result<DecodingResult> {
        self.validate_syndrome_length(syndrome.len())?;

        // Find defect vertices
        let mut defects = Vec::new();
        for (i, &val) in syndrome.iter().enumerate() {
            if val != 0 {
                defects.push(i);
            }
        }

        self.decode_advanced(SyndromeData::from_defects(defects))
    }

    /// Get a summary of the graph structure
    #[must_use]
    pub fn graph_summary(&self) -> String {
        format!(
            "FusionBlossomDecoder: {} nodes, {} edges, {} observables",
            self.num_nodes,
            self.weighted_edges.len(),
            self.config.num_observables
        )
    }

    /// Clear solver cache for weight reset
    pub fn clear_solver_cache(&mut self) {
        self.solver = None;
        self.initializer = None;
        self.component_parity = None;
        self.constrained_weight = OnceLock::new();
    }

    /// Get the boundary node index, if one exists.
    #[must_use]
    pub fn boundary_node(&self) -> Option<VertexIndex> {
        self.boundary_node
    }

    /// Get number of nodes.
    #[must_use]
    pub fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    /// Get the configured solver type.
    #[must_use]
    pub fn solver_type(&self) -> SolverType {
        self.config.solver_type
    }

    /// Get number of edges
    #[must_use]
    pub fn num_edges(&self) -> usize {
        self.weighted_edges.len()
    }

    /// Get node endpoints and weight of an edge by index.
    #[must_use]
    pub fn edge_endpoints(&self, edge_idx: usize) -> Option<(u32, u32, f64)> {
        self.weighted_edges
            .get(edge_idx)
            .map(|&(n1, n2, w)| (n1 as u32, n2 as u32, (w as f64) / 1000.0))
    }

    /// Get per-edge observable bitmask.
    #[must_use]
    pub fn edge_obs_mask(&self, edge_idx: usize) -> u64 {
        self.edge_obs_masks
            .get(edge_idx)
            .copied()
            .unwrap_or_else(|| {
                self.edge_observables.get(&edge_idx).map_or(0, |indices| {
                    indices.iter().fold(0, |mask, &index| mask | (1 << index))
                })
            })
    }

    /// Compute observable mask from a set of matched edge indices.
    /// Uses pre-computed bitmasks (builds them on first call).
    pub fn obs_mask_from_edges(&mut self, matched_edges: &[usize]) -> u64 {
        if self.edge_obs_masks.is_empty() && !self.edge_observables.is_empty() {
            self.build_obs_masks();
        }
        let mut mask = 0u64;
        for &edge_idx in matched_edges {
            if let Some(&m) = self.edge_obs_masks.get(edge_idx) {
                mask ^= m;
            }
        }
        mask
    }

    /// Build pre-computed observable bitmasks for fast decode path.
    /// Call once after all edges are added.
    pub fn build_obs_masks(&mut self) {
        let n = self.weighted_edges.len();
        self.edge_obs_masks = vec![0u64; n];
        for (&edge_idx, obs_indices) in &self.edge_observables {
            if edge_idx < n {
                let mut mask = 0u64;
                for &obs_idx in obs_indices {
                    mask |= 1 << obs_idx;
                }
                self.edge_obs_masks[edge_idx] = mask;
            }
        }
    }

    /// Fast decode: syndrome bytes -> observable bitmask.
    /// Uses reusable buffers and pre-computed observable masks.
    ///
    /// # Errors
    ///
    /// Returns [`FusionBlossomError::InvalidDimensions`] unless the syndrome has
    /// exactly `num_nodes` entries, or [`FusionBlossomError::Configuration`] for
    /// Parallel with a missing or invalid partition config.
    /// Returns [`FusionBlossomError::InvalidSyndrome`] for defects on virtual (boundary) vertices.
    /// Returns [`FusionBlossomError::NoMatching`] for an odd number of detection
    /// events in a connected component with no boundary.
    pub fn decode_to_obs_mask(&mut self, syndrome: &[u8]) -> Result<u64> {
        self.validate_syndrome_length(syndrome.len())?;
        // Build obs masks on first call
        if self.edge_obs_masks.is_empty() && !self.edge_observables.is_empty() {
            self.build_obs_masks();
        }

        // Fill defect buffer from the detector syndrome.
        self.defect_buf.clear();
        for (i, &v) in syndrome.iter().enumerate() {
            if v != 0 {
                self.defect_buf.push(i as VertexIndex);
            }
        }

        if self.defect_buf.is_empty() {
            return Ok(0);
        }

        self.validate_component_parity()?;
        let syndrome_pattern = SyndromePattern::new_vertices(self.defect_buf.clone());
        let matched_edges = self.solve_subgraph(syndrome_pattern)?;
        Ok(self.obs_mask_from_edges(&matched_edges))
    }
}

/// Reject a DEM prior whose matching weight `ln((1 - p) / p)` is negative.
///
/// The prior comes from the caller's DEM, so this is a configuration error,
/// not a malformed graph.
fn check_prior_weight(probability: f64) -> Result<()> {
    if probability > 0.5 {
        return Err(FusionBlossomError::Configuration(format!(
            "DEM edge probability {probability} is above 0.5, which gives a negative matching \
             weight; Fusion Blossom accepts only non-negative weights, so keep each edge's \
             probability (merged parallel mechanisms combine) at most 0.5"
        )));
    }
    Ok(())
}

impl pecos_decoder_core::correlated_decoder::ConstrainedMatchingDecoder for FusionBlossomDecoder {
    fn check_constrained_support(
        &self,
    ) -> std::result::Result<(), pecos_decoder_core::DecoderError> {
        use pecos_decoder_core::DecoderError;
        if self.config.solver_type != SolverType::Serial || self.config.max_tree_size.is_some() {
            return Err(DecoderError::InvalidConfiguration(format!(
                "constrained matching requires exact Serial: solver {:?}, max_tree_size {:?}",
                self.config.solver_type, self.config.max_tree_size
            )));
        }
        self.exclusion_weight()
            .map(|_| ())
            .map_err(DecoderError::from)
    }

    /// # Errors
    /// Returns an invalid-edge error naming the index and edge count if out of range.
    fn edge_cost(
        &self,
        edge_idx: usize,
    ) -> std::result::Result<u64, pecos_decoder_core::DecoderError> {
        let edge = self.weighted_edges.get(edge_idx).ok_or_else(|| {
            pecos_decoder_core::DecoderError::InvalidEdge(format!(
                "edge index {edge_idx} >= num_edges {}",
                self.weighted_edges.len()
            ))
        })?;
        Ok(u64::try_from(edge.2).expect("static weights are non-negative"))
    }

    /// Milliunit likelihood scale for DEM graphs; standard-code graphs use the
    /// library's own scaling, so these scores are not probability ratios.
    fn cost_unit(&self) -> f64 {
        0.001
    }

    fn decode_constrained(
        &mut self,
        syndrome: &[u8],
        committed: &[usize],
        excluded: &[usize],
    ) -> std::result::Result<Option<Vec<usize>>, pecos_decoder_core::DecoderError> {
        use pecos_decoder_core::DecoderError;
        self.check_constrained_support()?;
        self.validate_syndrome_length(syndrome.len())?;
        let h = self.exclusion_weight()?;
        let mut removed = BTreeSet::new();
        for &edge in committed.iter().chain(excluded) {
            if edge >= self.weighted_edges.len() {
                return Err(DecoderError::InvalidEdge(format!(
                    "edge index {edge} >= num_edges {}",
                    self.weighted_edges.len()
                )));
            }
            if !removed.insert(edge) {
                return Err(DecoderError::InvalidEdge(format!(
                    "repeated or overlapping edge {edge}"
                )));
            }
        }
        self.defect_buf.clear();
        for (index, &value) in syndrome.iter().enumerate() {
            if value != 0 {
                self.defect_buf.push(index);
            }
        }
        self.validate_component_parity()?;
        let mut residual = std::mem::take(&mut self.defect_buf);
        for &edge in committed {
            let (a, b, _) = self.weighted_edges[edge];
            for vertex in [a, b] {
                if !self.virtual_vertices.contains(&vertex) {
                    match residual.binary_search(&vertex) {
                        Ok(index) => {
                            residual.remove(index);
                        }
                        Err(index) => residual.insert(index, vertex),
                    }
                }
            }
        }
        let defects = residual;
        let weights = removed.iter().map(|&edge| (edge, h)).collect();
        let edges = self.decode_with_exact_weights(defects, weights)?;
        if edges.iter().any(|edge| removed.contains(edge)) {
            return Ok(None);
        }
        Ok(Some(edges))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fusion_blossom::pointers::RwLockPtr;
    use fusion_blossom::primal_module_serial::PrimalModuleSerialPtr;

    #[test]
    fn out_of_bounds_node_on_an_empty_graph_is_an_invalid_graph() {
        let mut decoder = FusionBlossomDecoder::new(FusionBlossomConfig {
            num_nodes: Some(0),
            ..Default::default()
        })
        .unwrap();
        let error = decoder.add_edge(0, 0, &[], None).unwrap_err();
        assert!(
            matches!(&error, FusionBlossomError::InvalidGraph(message)
                if message == "Node indices 0 or 0 out of bounds (must be < 0)"),
            "{error:?}"
        );
        let error = decoder.add_boundary_edge(0, &[], None).unwrap_err();
        assert!(
            matches!(&error, FusionBlossomError::InvalidGraph(message)
                if message == "Node index 0 out of bounds (must be < 0)"),
            "{error:?}"
        );
    }

    #[test]
    fn endpoint_and_perturbed_priors_are_rejected_before_weight_clamping() {
        for probability in [0.7, 1.0] {
            let dem = format!("error({probability}) D0 L0\nerror(0.1) D0 D1\nerror(0.1) D1");
            let matrix = pecos_decoder_core::DemCheckMatrix::from_dem_str(&dem).unwrap();
            let factors = vec![1.0; matrix.num_mechanisms];
            for factors in [None, Some(factors.as_slice())] {
                assert!(
                    matches!(
                        FusionBlossomDecoder::from_check_matrix_correlated(&matrix, factors),
                        Err(FusionBlossomError::Configuration(_))
                    ),
                    "probability={probability}, factors={factors:?}"
                );
            }
            assert!(matches!(
                FusionBlossomDecoder::from_dem_correlated(&dem),
                Err(FusionBlossomError::Configuration(_))
            ));
            assert!(matches!(
                FusionBlossomDecoder::from_dem(&dem),
                Err(FusionBlossomError::Configuration(_))
            ));
            let factors = vec![1.0; 3];
            for factors in [None, Some(factors.as_slice())] {
                assert!(
                    matches!(
                        FusionBlossomDecoder::parse_correlated_dem(&dem).and_then(|parsed| {
                            FusionBlossomDecoder::from_parsed_correlated(&parsed, factors)
                        }),
                        Err(FusionBlossomError::Configuration(_))
                    ),
                    "probability={probability}, factors={factors:?}"
                );
            }
        }
    }

    #[test]
    fn parsed_negative_weight_is_rejected_before_perturbation_clamps_it() {
        // p = 0.7 as a weight; the 0.01 perturbation floor would make it positive.
        let parsed = ParsedCorrelatedDem {
            num_detectors: 2,
            num_observables: 1,
            mechanisms: vec![
                (vec![0], vec![0], (0.3_f64 / 0.7).ln()),
                (vec![0, 1], vec![], (0.9_f64 / 0.1).ln()),
            ],
        };
        for factors in [None, Some([1.0, 1.0].as_slice())] {
            match FusionBlossomDecoder::from_parsed_correlated(&parsed, factors) {
                Err(FusionBlossomError::Configuration(message)) => {
                    assert!(
                        message.starts_with("DEM edge probability 0.7 is above 0.5"),
                        "{message}"
                    );
                }
                Err(error) => panic!("expected a configuration error, got {error:?}"),
                Ok(_) => panic!("expected a configuration error for factors={factors:?}"),
            }
        }
    }

    #[test]
    fn parsed_correlated_merges_each_mechanism_once() {
        // One mechanism keeps its prior; two combine as independent events,
        // 0.1 * 0.9 + 0.1 * 0.9 = 0.18.
        for (dem, prior) in [
            ("error(0.1) D0 D1", 0.1_f64),
            ("error(0.1) D0 D1\nerror(0.1) D0 D1", 0.18),
        ] {
            let parsed = FusionBlossomDecoder::parse_correlated_dem(dem).unwrap();
            let decoder = FusionBlossomDecoder::from_parsed_correlated(&parsed, None).unwrap();
            let mut expected = FusionBlossomDecoder::new(FusionBlossomConfig {
                num_nodes: Some(2),
                ..Default::default()
            })
            .unwrap();
            expected
                .add_edge(0, 1, &[], Some(((1.0 - prior) / prior).ln()))
                .unwrap();
            assert_eq!(decoder.num_edges(), 1, "{dem}");
            assert_eq!(
                decoder.edge_endpoints(0),
                expected.edge_endpoints(0),
                "{dem}"
            );
        }
    }

    #[test]
    fn parsed_correlated_merges_parallel_mechanisms_as_independent_events() {
        // XOR gives 0.42, a legal prior; OR would give 0.51 and reject the model.
        let parsed =
            FusionBlossomDecoder::parse_correlated_dem("error(0.3) D0 D1\nerror(0.3) D0 D1 L0")
                .unwrap();
        let decoder = FusionBlossomDecoder::from_parsed_correlated(&parsed, None).unwrap();
        assert_eq!(decoder.num_edges(), 1);
    }

    #[test]
    fn parallel_mechanisms_above_half_are_rejected_before_merging() {
        // Each prior is above 0.5, though their XOR, 0.42, is not.
        let dem = "error(0.7) D0 D1\nerror(0.7) D0 D1";
        match FusionBlossomDecoder::from_dem(dem) {
            Err(FusionBlossomError::Configuration(message)) => {
                assert!(
                    message.starts_with("DEM error probability 0.7 is above 0.5"),
                    "{message}"
                );
            }
            Err(error) => panic!("expected a configuration error, got {error:?}"),
            Ok(_) => panic!("expected a configuration error"),
        }
    }

    #[test]
    fn dem_prior_above_half_is_a_configuration_error() {
        let dem = "error(0.7) D0 L0\nerror(0.1) D0 D1\nerror(0.1) D1";
        let check = |result: Result<FusionBlossomDecoder>, prefix: &str| match result {
            Err(FusionBlossomError::Configuration(message)) => {
                assert!(
                    message.starts_with(&format!("{prefix} probability 0.7 is above 0.5")),
                    "{message}"
                );
            }
            Err(error) => panic!("expected a configuration error, got {error:?}"),
            Ok(_) => panic!("expected a configuration error, got a decoder"),
        };
        // The matching-graph parser checks each mechanism's prior itself.
        check(FusionBlossomDecoder::from_dem(dem), "DEM error");
        check(FusionBlossomDecoder::from_dem_correlated(dem), "DEM edge");
        check(
            FusionBlossomDecoder::parse_correlated_dem(dem)
                .and_then(|parsed| FusionBlossomDecoder::from_parsed_correlated(&parsed, None)),
            "DEM edge",
        );
        let dcm = pecos_decoder_core::dem::DemCheckMatrix::from_dem_str(dem).unwrap();
        check(
            FusionBlossomDecoder::from_check_matrix_correlated(&dcm, None),
            "DEM edge",
        );
        assert!(FusionBlossomDecoder::from_dem("error(0.5) D0 L0\nerror(0.1) D0 D1").is_ok());
    }

    #[test]
    fn modifiers_preserve_kind_and_use_one_entry_per_group() {
        let graph = GroupedGraph::new(3, &[(1, 2, 20), (2, 1, 12), (0, 1, 16), (1, 2, 14)], vec![]);
        assert_eq!(graph.real.weighted_edges, [(1, 2, 12), (0, 1, 16)]);
        let groups = graph.groups.unwrap();
        let mut shot = SyndromePattern::new_dynamic_weights(
            vec![1, 2],
            vec![],
            vec![(0, 2), (0, 18), (1, 20), (2, 10)],
        );
        let choices = groups.translate(&mut shot);
        assert_eq!(shot.erasures, Vec::<EdgeIndex>::new());
        assert_eq!(shot.dynamic_weights, [(0, 14), (1, 10)]);
        assert_eq!(choices[&0], 3);

        let mut shot = SyndromePattern::new(vec![1, 2], vec![3, 1, 3]);
        let choices = groups.translate(&mut shot);
        assert_eq!(shot.erasures, [0]);
        assert_eq!(shot.dynamic_weights, Vec::<(EdgeIndex, Weight)>::new());
        assert_eq!(choices[&0], 1);
    }

    #[test]
    fn nested_partition_layout_preserves_real_edges_and_orders_stubs_by_unit() {
        // Unit 4 owns vertex 2. Its parent owns 4 and virtual 5. Both edges
        // from the first leaf to 4 need just one mirror stub in that leaf.
        let real = GroupedGraph::new(
            8,
            &[
                (0, 4, 0),
                (4, 1, 2),
                (2, 4, 0),
                (3, 5, 2),
                (6, 4, 0),
                (0, 2, 4),
            ],
            vec![5],
        );
        let partition = PartitionConfig {
            vertex_num: 8,
            partitions: vec![
                VertexRange::new(0, 2),
                VertexRange::new(3, 4),
                VertexRange::new(6, 8),
                // Listed after the nonempty leaf starting at the same vertex.
                VertexRange::new(6, 6),
            ],
            fusions: vec![(0, 1), (3, 2), (4, 5)],
        };
        let sw = (Weight::MAX / 9) & !1;
        let layout = SolverLayout::new(&real, partition, sw).unwrap();
        assert_eq!(layout.vertices, [0, 1, 6, 9, 11, 12, 14, 15]);
        assert_eq!(layout.partition.vertex_num, 19);
        assert_eq!(
            layout.partition.partitions,
            [
                VertexRange::new(0, 6),
                VertexRange::new(9, 11),
                VertexRange::new(14, 19),
                VertexRange::new(14, 14),
            ]
        );
        assert_eq!(layout.partition.fusions, [(0, 1), (3, 2), (4, 5)]);
        assert_eq!(layout.initializer.vertex_num, 19);
        assert_eq!(layout.initializer.virtual_vertices, [12]);
        assert_eq!(
            layout.initializer.weighted_edges,
            [
                (0, 11, 0),
                (11, 1, 2),
                (6, 11, 0),
                (9, 12, 2),
                (14, 11, 0),
                (0, 6, 4),
                (0, 2, sw),
                (1, 3, sw),
                (6, 4, sw),
                (11, 5, sw),
                (6, 7, sw),
                (11, 8, sw),
                (9, 10, sw),
                (11, 13, sw),
                (14, 16, sw),
                (15, 17, sw),
                (11, 18, sw),
            ]
        );
    }

    #[test]
    fn clear_drops_cached_solver_and_decoding_still_works() {
        let mut decoder = FusionBlossomDecoder::new(FusionBlossomConfig {
            num_nodes: Some(2),
            ..FusionBlossomConfig::default()
        })
        .unwrap();
        decoder.add_edge(0, 1, &[0], Some(1.0)).unwrap();
        let shot = || SyndromeData::from_defects(vec![0, 1]);
        let first = decoder.decode_advanced(shot()).unwrap();
        assert!(decoder.solver.is_some());
        decoder.clear();
        assert!(decoder.solver.is_none());
        let second = decoder.decode_advanced(shot()).unwrap();
        assert_eq!(second.matched_edges, first.matched_edges);
        assert_eq!(second.observable, first.observable);
    }

    #[test]
    fn legacy_clears_dirty_solver_before_decoding() {
        use fusion_blossom::dual_module::DualModuleImpl;

        let mut decoder = FusionBlossomDecoder::new(FusionBlossomConfig {
            num_nodes: Some(3),
            solver_type: SolverType::Legacy,
            ..FusionBlossomConfig::default()
        })
        .unwrap();
        decoder.add_edge(0, 2, &[], Some(0.005)).unwrap();
        decoder.add_edge(0, 1, &[], Some(0.005)).unwrap();
        decoder.add_edge(1, 2, &[], Some(0.003)).unwrap();

        // Leave erasures that free the two-edge path loaded in the cached
        // solver, as an earlier shot does until the next clear.
        let mut cached = decoder.take_or_create_solver().unwrap();
        let Solver::Serial(solver) = &mut cached.solver else {
            panic!("expected serial solver");
        };
        solver.subgraph_builder.load_erasures(&[1, 2]);
        solver.dual_module.load_erasures(&[1, 2]);
        decoder.solver = Some(cached);

        let result = decoder
            .decode_advanced(SyndromeData::from_defects(vec![0, 2]))
            .unwrap();
        assert_eq!(result.matched_edges, [0]);
    }

    #[test]
    fn legacy_ignores_max_tree_size_override() {
        let mut decoder = FusionBlossomDecoder::new(FusionBlossomConfig {
            num_nodes: Some(4),
            solver_type: SolverType::Legacy,
            max_tree_size: Some(1),
            ..FusionBlossomConfig::default()
        })
        .unwrap();

        let Solver::Serial(solver) = &decoder.take_or_create_solver().unwrap().solver else {
            panic!("expected serial solver");
        };
        assert_eq!(
            solver.primal_module.read_recursive().max_tree_size,
            usize::MAX
        );
    }

    #[test]
    fn serial_max_tree_size_override_reaches_solver() {
        let mut decoder = FusionBlossomDecoder::new(FusionBlossomConfig {
            num_nodes: Some(4),
            max_tree_size: Some(1),
            ..FusionBlossomConfig::default()
        })
        .unwrap();

        let Solver::Serial(solver) = &decoder.take_or_create_solver().unwrap().solver else {
            panic!("expected serial solver");
        };
        assert_eq!(solver.primal_module.read_recursive().max_tree_size, 1);
    }

    #[test]
    fn serial_default_max_tree_size_is_unlimited() {
        let mut decoder = FusionBlossomDecoder::new(FusionBlossomConfig {
            num_nodes: Some(4),
            ..FusionBlossomConfig::default()
        })
        .unwrap();

        let Solver::Serial(solver) = &decoder.take_or_create_solver().unwrap().solver else {
            panic!("expected serial solver");
        };
        assert_eq!(
            solver.primal_module.read_recursive().max_tree_size,
            usize::MAX
        );
    }

    #[test]
    fn parallel_max_tree_size_override_reaches_solver() {
        let mut decoder = FusionBlossomDecoder::new(FusionBlossomConfig {
            num_nodes: Some(4),
            solver_type: SolverType::Parallel,
            max_tree_size: Some(1),
            ..FusionBlossomConfig::default()
        })
        .unwrap();
        decoder.set_partition_config(PartitionConfig::new(4));

        let Solver::Parallel(solver) = &decoder.take_or_create_solver().unwrap().solver else {
            panic!("expected parallel solver");
        };
        assert_eq!(solver.primal_module.read_recursive().max_tree_size, 1);
    }

    #[test]
    fn component_parity_reuses_buffers_after_warmup() {
        let mut decoder = FusionBlossomDecoder::new(FusionBlossomConfig {
            num_nodes: Some(4),
            ..Default::default()
        })
        .unwrap();
        decoder.add_edge(0, 1, &[], Some(0.0)).unwrap();
        decoder.add_edge(2, 3, &[], Some(1.0)).unwrap();
        decoder.defect_buf.extend([0, 1, 2, 3]);
        decoder.validate_component_parity().unwrap();
        let buffers = |decoder: &FusionBlossomDecoder| {
            let parity = decoder.component_parity.as_ref().unwrap();
            (
                parity.component_of.as_ptr(),
                parity.has_boundary.as_ptr(),
                parity.is_virtual.as_ptr(),
                parity.odd.as_ptr(),
                decoder.defect_buf.as_ptr(),
                decoder.defect_buf.capacity(),
            )
        };
        let original = buffers(&decoder);
        for _ in 0..100 {
            decoder.defect_buf.clear();
            decoder.defect_buf.extend([0, 1]);
            decoder.validate_component_parity().unwrap();
            assert_eq!(buffers(&decoder), original);
            decoder.defect_buf.pop();
            assert!(decoder.validate_component_parity().is_err());
            assert_eq!(buffers(&decoder), original);
            assert!(
                decoder
                    .component_parity
                    .as_ref()
                    .unwrap()
                    .odd
                    .iter()
                    .all(|&odd| !odd)
            );
        }
    }

    #[test]
    fn sparse_validation_reuses_defect_buffer_after_warmup() {
        let mut decoder = FusionBlossomDecoder::new(FusionBlossomConfig {
            num_nodes: Some(4),
            ..Default::default()
        })
        .unwrap();
        let data = SyndromeData::from_defects(vec![3, 1, 0, 2]);
        decoder.validate_syndrome_data(&data).unwrap();
        assert!(decoder.defect_buf.capacity() >= data.defects.len());
        let pointer = decoder.defect_buf.as_ptr();
        let capacity = decoder.defect_buf.capacity();
        for _ in 0..100 {
            decoder.validate_syndrome_data(&data).unwrap();
            assert_eq!(decoder.defect_buf.as_ptr(), pointer);
            assert_eq!(decoder.defect_buf.capacity(), capacity);
            assert_eq!(data.defects, [3, 1, 0, 2]);
        }
        assert!(matches!(
            decoder.validate_syndrome_data(&SyndromeData::from_defects(vec![3, 1, 3])),
            Err(FusionBlossomError::InvalidSyndrome(_))
        ));
        decoder.validate_syndrome_data(&data).unwrap();
        assert_eq!(decoder.defect_buf.as_ptr(), pointer);
    }

    /// Edge 0 is a direct (0, 1) edge of weight 20; the path 1, 2 costs 12.
    fn detour_decoder() -> FusionBlossomDecoder {
        let mut decoder = FusionBlossomDecoder::new(FusionBlossomConfig {
            num_nodes: Some(3),
            ..Default::default()
        })
        .unwrap();
        decoder.add_edge(0, 1, &[0], Some(0.02)).unwrap();
        decoder.add_edge(0, 2, &[], Some(0.006)).unwrap();
        decoder.add_edge(2, 1, &[], Some(0.006)).unwrap();
        decoder
    }

    /// A clone of the cached Serial solver's primal module. Holding it keeps the
    /// allocation alive, so a rebuilt solver cannot reuse its address.
    fn serial_primal(decoder: &FusionBlossomDecoder) -> PrimalModuleSerialPtr {
        let Solver::Serial(solver) = &decoder.solver.as_deref().unwrap().solver else {
            panic!("detour_decoder builds a Serial solver");
        };
        solver.primal_module.clone()
    }

    #[test]
    fn decodes_return_the_solver_to_the_cache() {
        let mut decoder = detour_decoder();
        decoder.add_edge(1, 0, &[], Some(0.04)).unwrap();
        let static_shot = || SyndromeData::from_defects(vec![0, 1]);
        assert_eq!(
            decoder
                .decode_advanced(static_shot())
                .unwrap()
                .matched_edges,
            [1, 2]
        );
        let cached = serial_primal(&decoder);
        let mut erased = static_shot();
        erased.erasures = Some(vec![3]);
        assert_eq!(decoder.decode_advanced(erased).unwrap().matched_edges, [3]);
        assert_eq!(decoder.decode_to_obs_mask(&[1, 1, 0]).unwrap(), 0);
        assert!(cached.ptr_eq(&serial_primal(&decoder)));
    }

    #[test]
    fn panic_during_solve_drops_the_partly_modified_solver() {
        let mut decoder = detour_decoder();
        let static_shot = || SyndromeData::from_defects(vec![0, 1]);
        assert_eq!(
            decoder
                .decode_advanced(static_shot())
                .unwrap()
                .matched_edges,
            [1, 2]
        );
        // Public decodes reject out-of-range indices. Here the library applies
        // the first modifier, then panics indexing the second.
        let pattern =
            SyndromePattern::new_dynamic_weights(vec![0, 1], vec![], vec![(0, 2), (99, 2)]);
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            decoder.solve_subgraph(pattern)
        }));
        assert!(unwound.is_err());
        assert!(decoder.solver.is_none());
        assert_eq!(
            decoder
                .decode_advanced(static_shot())
                .unwrap()
                .matched_edges,
            [1, 2]
        );
        let mut cheap = static_shot();
        cheap.dynamic_weights = Some(vec![(0, 2)]);
        assert_eq!(decoder.decode_advanced(cheap).unwrap().matched_edges, [0]);
    }
}
