//! Complete C++ bridge implementation for PyMatching
#include "rust/cxx.h"
#include "pecos-pymatching/src/bridge.rs.h"
#include <memory>
#include <vector>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <random>
#include <algorithm>
#include <queue>
#include <iostream>
#include <mutex>

// PyMatching includes
#include "pymatching/sparse_blossom/driver/user_graph.h"
#include "pymatching/sparse_blossom/driver/mwpm_decoding.h"
#include "pymatching/sparse_blossom/search/search_graph.h"
#include "pymatching/rand/rand_gen.h"

// Stim includes
#include "stim.h"

// Global mutex to protect PyMatching's global RNG state
static std::mutex g_pymatching_rng_mutex;

// Errors are classified by the phase that failed, not by exception type.
//
// Graph phase: parsing or building a graph from DEM text, creating a graph,
// adding edges, setting the boundary, computing the edge weight normalising
// constant, and building the matcher. These depend only on the caller's graph
// or DEM content and arguments, so any std::exception here is a rejection of the
// graph. That includes std::bad_alloc and std::length_error, since the graph's
// size comes from caller values. rethrow_graph_error marks it with
// pymatching_input_error_prefix(), which the Rust side reports as
// PyMatchingError::InvalidGraph.
//
// Missing noise probabilities are graph content: Rust checks the edge query
// before allocating outputs and reports InvalidGraph.
//
// Decode phase: the decode calls, noise sampling and the shortest-path query.
// They fail because of the syndrome (for example an odd-parity syndrome with no
// perfect matching), the query or an upstream invariant, so rethrow_decode_error
// leaves them unmarked; they stay FFI errors.
//
// A failed rust::Vec allocation ends the process and cannot be caught here.
// Output that copies data already held in memory, and is at most its size
// (edge data, the boundary, matched pairs and edges, a shortest path), stays a
// rust::Vec. Output that a small input can make large (observable rows sized by
// the graph's observable count, one row per shot or sample) is allocated by the
// Rust caller and passed in as a slice.
//
// Both must be called from inside a catch block for a std::exception.
[[noreturn]] static void rethrow_graph_error(const std::string& context) {
    try {
        throw;
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string(pymatching_input_error_prefix()) + context + e.what());
    }
}

[[noreturn]] static void rethrow_decode_error(const std::string& context) {
    try {
        throw;
    } catch (const std::exception& e) {
        throw std::runtime_error(context + e.what());
    }
}

// Implementation class using PIMPL pattern
class PyMatchingGraph::Impl {
public:
    std::unique_ptr<pm::UserGraph> user_graph_;
    std::unique_ptr<pm::Mwpm> mwpm_;
    pm::SearchFlooder* search_flooder_ = nullptr;
    double normalising_constant_ = 1.0;
    bool enable_correlations_ = false;

    // Constructor
    Impl(size_t num_nodes, size_t num_observables) {
        user_graph_ = std::make_unique<pm::UserGraph>(num_nodes, num_observables);
    }

    // Initialize MWPM decoder when needed
    void ensure_mwpm(bool include_search_graph) {
        if (!mwpm_ || (include_search_graph && !search_flooder_)) {
            // Use the same doubled discretization constant as upstream decode.
            auto flooder = user_graph_->to_mwpm(pm::NUM_DISTINCT_WEIGHTS, include_search_graph);
            mwpm_ = std::make_unique<pm::Mwpm>(std::move(flooder));
            normalising_constant_ = mwpm_->flooder.graph.normalising_constant;

            // Search flooder is included when requested
            search_flooder_ = include_search_graph ? &mwpm_->search_flooder : nullptr;
        }
    }

    // Build the matcher if needed, as a graph-phase step: a failure here is a
    // rejection of the graph, not of the syndrome being decoded.
    void build_matcher(bool include_search_graph) {
        try {
            ensure_mwpm(include_search_graph);
        } catch (const std::exception&) {
            rethrow_graph_error("Failed to build the matcher: ");
        }
    }

    // Grow the node list to hold `node`, a graph-phase step. Upstream grows it
    // too when an edge is added, but its failure does not name the node. The
    // Rust caller rejects SIZE_MAX, so `node + 1` does not wrap. A failed
    // resize leaves the node list unchanged.
    void grow_to_hold(size_t node, const std::string& context) {
        auto& nodes = user_graph_->nodes;
        if (node < nodes.size()) {
            return;
        }
        try {
            nodes.resize(node + 1);
        } catch (const std::exception&) {
            rethrow_graph_error(context + "node " + std::to_string(node) + " needs a graph of " +
                                std::to_string(node + 1) + " nodes, which cannot be allocated: ");
        }
    }

    // Reset decoder state after each use
    void reset_mwpm() {
        if (mwpm_) {
            mwpm_->reset();
        }
    }
};

// ===== PyMatchingGraph Implementation =====

PyMatchingGraph::PyMatchingGraph(size_t num_nodes)
    : pimpl_(std::make_unique<Impl>(num_nodes, 64)) {}

PyMatchingGraph::PyMatchingGraph(size_t num_nodes, size_t num_observables)
    : pimpl_(std::make_unique<Impl>(num_nodes, num_observables)) {}

PyMatchingGraph::~PyMatchingGraph() = default;

std::unique_ptr<PyMatchingGraph> PyMatchingGraph::from_dem(
    const std::string& dem_string, bool enable_correlations) {
    try {
        auto dem = stim::DetectorErrorModel(dem_string.c_str());

        // Create user graph from DEM
        auto user_graph = pm::detector_error_model_to_user_graph(
            dem, enable_correlations, pm::NUM_DISTINCT_WEIGHTS);

        // Create PyMatchingGraph and move the user graph
        auto graph = std::make_unique<PyMatchingGraph>(
            user_graph.get_num_nodes(),
            user_graph.get_num_observables()
        );

        // Replace the default user graph with the one from DEM
        graph->pimpl_->user_graph_ = std::make_unique<pm::UserGraph>(std::move(user_graph));
        graph->pimpl_->enable_correlations_ = enable_correlations;

        return graph;
    } catch (const std::exception&) {
        rethrow_graph_error("Failed to parse DEM: ");
    }
}

// ===== Edge Management =====

void PyMatchingGraph::add_edge(
    size_t node1,
    size_t node2,
    const rust::Slice<const size_t> observables,
    double weight,
    double error_probability,
    MergeStrategy merge_strategy) {

    // Convert merge strategy enum
    pm::MERGE_STRATEGY pm_strategy;
    switch (merge_strategy) {
        case MergeStrategy::Disallow:
            pm_strategy = pm::DISALLOW;
            break;
        case MergeStrategy::Independent:
            pm_strategy = pm::INDEPENDENT;
            break;
        case MergeStrategy::SmallestWeight:
            pm_strategy = pm::SMALLEST_WEIGHT;
            break;
        case MergeStrategy::KeepOriginal:
            pm_strategy = pm::KEEP_ORIGINAL;
            break;
        case MergeStrategy::Replace:
            pm_strategy = pm::REPLACE;
            break;
    }

    pimpl_->grow_to_hold(std::max(node1, node2), "Failed to add edge: ");
    try {
        // Use data()+size() instead of begin()/end() iterators to avoid
        // Xcode 15.4 libc++ pointer_traits incompatibility with cxx iterators in C++20
        std::vector<size_t> obs_vec(observables.data(), observables.data() + observables.size());
        pimpl_->user_graph_->add_or_merge_edge(node1, node2, obs_vec, weight, error_probability, pm_strategy);
        pimpl_->mwpm_.reset();  // Invalidate cached MWPM
    } catch (const std::exception&) {
        rethrow_graph_error("Failed to add edge: ");
    }
}

void PyMatchingGraph::add_boundary_edge(
    size_t node,
    const rust::Slice<const size_t> observables,
    double weight,
    double error_probability,
    MergeStrategy merge_strategy) {

    // Convert merge strategy
    pm::MERGE_STRATEGY pm_strategy;
    switch (merge_strategy) {
        case MergeStrategy::Disallow:
            pm_strategy = pm::DISALLOW;
            break;
        case MergeStrategy::Independent:
            pm_strategy = pm::INDEPENDENT;
            break;
        case MergeStrategy::SmallestWeight:
            pm_strategy = pm::SMALLEST_WEIGHT;
            break;
        case MergeStrategy::KeepOriginal:
            pm_strategy = pm::KEEP_ORIGINAL;
            break;
        case MergeStrategy::Replace:
            pm_strategy = pm::REPLACE;
            break;
    }

    pimpl_->grow_to_hold(node, "Failed to add boundary edge: ");
    try {
        std::vector<size_t> obs_vec(observables.data(), observables.data() + observables.size());
        pimpl_->user_graph_->add_or_merge_boundary_edge(node, obs_vec, weight, error_probability, pm_strategy);
        pimpl_->mwpm_.reset();  // Invalidate cached MWPM
    } catch (const std::exception&) {
        rethrow_graph_error("Failed to add boundary edge: ");
    }
}

void PyMatchingGraph::set_all_error_probabilities(double error_probability) {
    double weight = std::log((1 - error_probability) / error_probability);
    // Edit each edge through upstream's own edge update (REPLACE keeps its
    // observables), which also marks upstream's cached matcher, used by
    // get_shortest_path, for rebuilding. Writing the edges directly would leave
    // that matcher stale. Each edge sits once in its node1's neighbour list, as
    // the entry whose neighbour is node2 (pos 1).
    auto& graph = *pimpl_->user_graph_;
    for (size_t node = 0; node < graph.nodes.size(); node++) {
        auto& neighbors = graph.nodes[node].neighbors;
        for (size_t i = 0; i < neighbors.size(); i++) {
            if (neighbors[i].pos == 1) {
                graph.merge_edge_or_boundary_edge(
                    node, i, neighbors[i].edge_it->observable_indices, weight, error_probability, pm::REPLACE);
            }
        }
    }
    pimpl_->mwpm_.reset();
}

// ===== Graph Queries =====

size_t PyMatchingGraph::get_num_nodes() const {
    return pimpl_->user_graph_->get_num_nodes();
}

size_t PyMatchingGraph::get_num_detectors() const {
    return pimpl_->user_graph_->get_num_detectors();
}

size_t PyMatchingGraph::get_num_edges() const {
    return pimpl_->user_graph_->get_num_edges();
}

size_t PyMatchingGraph::get_num_observables() const {
    return pimpl_->user_graph_->get_num_observables();
}

void PyMatchingGraph::set_min_num_observables(size_t num_observables) {
    pimpl_->user_graph_->set_min_num_observables(num_observables);
    pimpl_->mwpm_.reset();  // Invalidate cached MWPM
}

bool PyMatchingGraph::has_edge(size_t node1, size_t node2) const {
    return pimpl_->user_graph_->has_edge(node1, node2);
}

bool PyMatchingGraph::has_boundary_edge(size_t node) const {
    return pimpl_->user_graph_->has_boundary_edge(node);
}

EdgeData PyMatchingGraph::get_edge_data(size_t node1, size_t node2) const {
    // Find the edge in the list
    for (const auto& edge : pimpl_->user_graph_->edges) {
        if ((edge.node1 == node1 && edge.node2 == node2) ||
            (edge.node1 == node2 && edge.node2 == node1)) {
            EdgeData data;
            data.node1 = node1;
            data.node2 = node2;
            data.observables = rust::Vec<size_t>();
            for (auto obs : edge.observable_indices) {
                data.observables.push_back(obs);
            }
            data.weight = edge.weight;
            data.error_probability = edge.error_probability;
            return data;
        }
    }

    throw std::runtime_error("Edge not found");
}

EdgeData PyMatchingGraph::get_boundary_edge_data(size_t node) const {
    // Check if this is a boundary node
    if (!pimpl_->user_graph_->has_boundary_edge(node)) {
        throw std::runtime_error("Boundary edge not found");
    }

    // Find boundary edge (edge with node2 == SIZE_MAX)
    for (const auto& edge : pimpl_->user_graph_->edges) {
        if (edge.node1 == node && edge.node2 == SIZE_MAX) {
            EdgeData data;
            data.node1 = node;
            data.node2 = std::numeric_limits<size_t>::max();  // Sentinel for boundary
            data.observables = rust::Vec<size_t>();
            for (auto obs : edge.observable_indices) {
                data.observables.push_back(obs);
            }
            data.weight = edge.weight;
            data.error_probability = edge.error_probability;
            return data;
        }
    }

    throw std::runtime_error("Boundary edge not found");
}

rust::Vec<EdgeData> PyMatchingGraph::get_all_edges() const {
    rust::Vec<EdgeData> all_edges;

    // Add all edges (regular and boundary)
    for (const auto& edge : pimpl_->user_graph_->edges) {
        EdgeData data;
        data.node1 = edge.node1;
        data.node2 = edge.node2;
        data.observables = rust::Vec<size_t>();
        for (auto obs : edge.observable_indices) {
            data.observables.push_back(obs);
        }
        data.weight = edge.weight;
        data.error_probability = edge.error_probability;
        all_edges.push_back(data);
    }

    return all_edges;
}

// ===== Boundary Management =====

rust::Vec<size_t> PyMatchingGraph::get_boundary() const {
    rust::Vec<size_t> boundary;
    auto boundary_set = pimpl_->user_graph_->get_boundary();
    for (auto node : boundary_set) {
        boundary.push_back(node);
    }
    return boundary;
}

void PyMatchingGraph::set_boundary(const rust::Slice<const size_t> boundary) {
    try {
        std::set<size_t> boundary_set(boundary.data(), boundary.data() + boundary.size());
        // Grow the node list first: upstream records the new boundary before it
        // grows the list, so a failed growth there would leave boundary ids past
        // the end. A failed resize here leaves the graph unchanged.
        auto& nodes = pimpl_->user_graph_->nodes;
        if (!boundary_set.empty() && *boundary_set.rbegin() >= nodes.size()) {
            nodes.resize(*boundary_set.rbegin() + 1);
        }
        pimpl_->user_graph_->set_boundary(boundary_set);
        pimpl_->mwpm_.reset();  // Invalidate cached MWPM
    } catch (const std::exception&) {
        rethrow_graph_error("Failed to set the boundary: ");
    }
}

bool PyMatchingGraph::is_boundary_node(size_t node) const {
    return pimpl_->user_graph_->is_boundary_node(node);
}

// ===== Decoding Methods =====

ExtendedMatchingResult PyMatchingGraph::decode_detection_events_64(
    const rust::Slice<const uint8_t> detection_events) {

    // Convert detection events to vector of indices
    std::vector<uint64_t> detections;
    for (size_t i = 0; i < detection_events.size(); i++) {
        if (detection_events[i]) {
            detections.push_back(i);
        }
    }

    pimpl_->build_matcher(pimpl_->enable_correlations_);

    try {
        auto result = pm::decode_detection_events_for_up_to_64_observables(
            *pimpl_->mwpm_, detections, pimpl_->enable_correlations_);
        pimpl_->reset_mwpm();

        ExtendedMatchingResult ext_result;
        ext_result.observables = rust::Vec<uint8_t>();

        // Pack obs_mask into bytes
        for (size_t i = 0; i < 8; i++) {
            ext_result.observables.push_back((result.obs_mask >> (i * 8)) & 0xFF);
        }

        ext_result.weight = static_cast<double>(result.weight) / pimpl_->normalising_constant_;
        return ext_result;
    } catch (const std::exception&) {
        pimpl_->reset_mwpm();
        rethrow_decode_error("Decoding failed: ");
    }
}

double PyMatchingGraph::decode_detection_events_extended(
    const rust::Slice<const uint8_t> detection_events,
    rust::Slice<uint8_t> observables) {

    // Convert detection events
    std::vector<uint64_t> detections;
    for (size_t i = 0; i < detection_events.size(); i++) {
        if (detection_events[i]) {
            detections.push_back(i);
        }
    }

    pimpl_->build_matcher(pimpl_->enable_correlations_);
    // Upstream writes one byte per matcher observable into `observables`.
    if (observables.size() != pimpl_->mwpm_->flooder.graph.num_observables) {
        throw std::logic_error("observable buffer does not match the matcher's observable count");
    }

    try {
        pm::total_weight_int weight = 0;
        pm::decode_detection_events(
            *pimpl_->mwpm_, detections, observables.data(), weight, pimpl_->enable_correlations_);
        pimpl_->reset_mwpm();
        return static_cast<double>(weight) / pimpl_->normalising_constant_;
    } catch (const std::exception&) {
        pimpl_->reset_mwpm();
        rethrow_decode_error("Decoding failed: ");
    }
}

rust::Vec<MatchedPair> PyMatchingGraph::decode_to_matched_pairs(
    const rust::Slice<const uint8_t> detection_events) {

    // Convert detection events
    std::vector<uint64_t> detections;
    for (size_t i = 0; i < detection_events.size(); i++) {
        if (detection_events[i]) {
            detections.push_back(i);
        }
    }

    pimpl_->build_matcher(pimpl_->enable_correlations_);

    try {
        // Call PyMatching's decode to match edges
        pm::decode_detection_events_to_match_edges(*pimpl_->mwpm_, detections);

        // Extract the matched pairs from mwpm
        rust::Vec<MatchedPair> pairs;
        for (const auto& match_edge : pimpl_->mwpm_->flooder.match_edges) {
            MatchedPair pair;
            pair.detector1 = match_edge.loc_from - &pimpl_->mwpm_->flooder.graph.nodes[0];
            pair.detector2 = match_edge.loc_to ?
                match_edge.loc_to - &pimpl_->mwpm_->flooder.graph.nodes[0] : -1;
            pairs.push_back(pair);
        }

        pimpl_->reset_mwpm();
        return pairs;
    } catch (const std::exception&) {
        pimpl_->reset_mwpm();
        rethrow_decode_error("Decode to matched pairs failed: ");
    }
}

rust::Vec<MatchedPair> PyMatchingGraph::decode_to_edges(
    const rust::Slice<const uint8_t> detection_events) {

    // Convert detection events
    std::vector<uint64_t> detections;
    for (size_t i = 0; i < detection_events.size(); i++) {
        if (detection_events[i]) {
            detections.push_back(i);
        }
    }

    // Edge extraction needs the search flooder.
    pimpl_->build_matcher(true);

    try {
        // Call PyMatching's decode to edges
        std::vector<int64_t> edges;
        if (pimpl_->enable_correlations_) {
            pm::decode_detection_events_to_edges_with_edge_correlations(
                *pimpl_->mwpm_, detections, edges);
        } else {
            pm::decode_detection_events_to_edges(*pimpl_->mwpm_, detections, edges);
        }

        // Convert to MatchedPair format
        rust::Vec<MatchedPair> edge_pairs;
        for (size_t i = 0; i < edges.size() / 2; i++) {
            MatchedPair pair;
            pair.detector1 = edges[2 * i];
            pair.detector2 = edges[2 * i + 1];
            edge_pairs.push_back(pair);
        }

        pimpl_->reset_mwpm();
        return edge_pairs;
    } catch (const std::exception&) {
        pimpl_->reset_mwpm();
        rethrow_decode_error("Decode to edges failed: ");
    }
}

void PyMatchingGraph::decode_batch(
    const rust::Slice<const uint8_t> shots,
    size_t num_detectors,
    bool bit_packed_shots,
    bool bit_packed_predictions,
    rust::Slice<uint8_t> predictions,
    rust::Slice<double> weights) {

    pimpl_->build_matcher(pimpl_->enable_correlations_);

    // The caller allocates the output, one weight and one prediction row per
    // shot, since a failed rust::Vec allocation here would end the process.
    // Written as divisions so the check cannot wrap.
    size_t num_shots = weights.size();
    size_t num_obs = pimpl_->mwpm_->flooder.graph.num_observables;
    size_t obs_bytes_per_shot = bit_packed_predictions ? (num_obs / 8 + (num_obs % 8 != 0)) : num_obs;
    size_t det_bytes_per_shot = bit_packed_shots ? (num_detectors / 8 + (num_detectors % 8 != 0)) : num_detectors;
    if (num_shots != 0 && (predictions.size() % num_shots != 0 ||
                           predictions.size() / num_shots != obs_bytes_per_shot)) {
        throw std::logic_error("batch prediction buffer does not match the shot and observable counts");
    }

    // Bit-packing more than 64 observables needs one unpacked shot. It is sized
    // by the graph's observable count, so failing to allocate it is a rejection
    // of the graph.
    std::vector<uint8_t> obs_vec;
    if (num_obs > 64 && bit_packed_predictions) {
        try {
            obs_vec.resize(num_obs);
        } catch (const std::exception&) {
            rethrow_graph_error("Failed to allocate one shot's observables: ");
        }
    }

    try {
        for (size_t shot = 0; shot < num_shots; shot++) {
            // Extract detection events for this shot
            std::vector<uint64_t> detections;
            size_t shot_offset = shot * det_bytes_per_shot;

            if (bit_packed_shots) {
                // Unpack bit-packed detection events
                for (size_t byte = 0; byte < det_bytes_per_shot; byte++) {
                    if (shot_offset + byte < shots.size()) {
                        uint8_t byte_val = shots[shot_offset + byte];
                        for (size_t bit = 0; bit < 8 && (byte * 8 + bit) < num_detectors; bit++) {
                            if (byte_val & (1 << bit)) {
                                detections.push_back(byte * 8 + bit);
                            }
                        }
                    }
                }
            } else {
                // Direct unpacked format
                for (size_t i = 0; i < num_detectors; i++) {
                    if (shot_offset + i < shots.size() && shots[shot_offset + i]) {
                        detections.push_back(i);
                    }
                }
            }

            uint8_t* shot_predictions = predictions.data() + shot * obs_bytes_per_shot;

            // Decode
            if (num_obs <= 64) {
                auto res = pm::decode_detection_events_for_up_to_64_observables(
                    *pimpl_->mwpm_, detections, pimpl_->enable_correlations_);

                if (bit_packed_predictions) {
                    // Pack obs_mask into bytes
                    for (size_t byte = 0; byte < obs_bytes_per_shot; byte++) {
                        uint8_t val = 0;
                        for (size_t bit = 0; bit < 8 && byte * 8 + bit < num_obs; bit++) {
                            if (res.obs_mask & (1ULL << (byte * 8 + bit))) {
                                val |= (1 << bit);
                            }
                        }
                        shot_predictions[byte] = val;
                    }
                } else {
                    // Unpacked format - one byte per observable
                    for (size_t i = 0; i < num_obs; i++) {
                        shot_predictions[i] = (res.obs_mask >> i) & 1;
                    }
                }

                weights[shot] = static_cast<double>(res.weight) / pimpl_->normalising_constant_;
            } else {
                pm::total_weight_int weight = 0;

                if (bit_packed_predictions) {
                    std::fill(obs_vec.begin(), obs_vec.end(), 0);
                    pm::decode_detection_events(
                        *pimpl_->mwpm_, detections, obs_vec.data(), weight, pimpl_->enable_correlations_);
                    // Pack observables into bytes
                    for (size_t byte = 0; byte < obs_bytes_per_shot; byte++) {
                        uint8_t val = 0;
                        for (size_t bit = 0; bit < 8 && byte * 8 + bit < num_obs; bit++) {
                            if (obs_vec[byte * 8 + bit]) {
                                val |= (1 << bit);
                            }
                        }
                        shot_predictions[byte] = val;
                    }
                } else {
                    // Unpacked format - decode into the caller's zeroed shot
                    pm::decode_detection_events(
                        *pimpl_->mwpm_, detections, shot_predictions, weight, pimpl_->enable_correlations_);
                }

                weights[shot] = static_cast<double>(weight) / pimpl_->normalising_constant_;
            }

            pimpl_->reset_mwpm();
        }
    } catch (const std::exception&) {
        pimpl_->reset_mwpm();
        rethrow_decode_error("Batch decoding failed: ");
    }
}

// ===== Path Finding =====

rust::Vec<size_t> PyMatchingGraph::get_shortest_path(size_t source, size_t target) {
    // Upstream builds its own search-graph matcher inside the query; build it
    // first so that a failure there is reported as a rejection of the graph.
    try {
        pimpl_->user_graph_->get_mwpm_with_search_graph();
    } catch (const std::exception&) {
        rethrow_graph_error("Failed to build the matcher: ");
    }

    std::vector<size_t> nodes;
    try {
        pimpl_->user_graph_->get_nodes_on_shortest_path_from_source(source, target, nodes);
    } catch (const std::exception&) {
        rethrow_decode_error("Shortest path failed: ");
    }

    // A copy of `nodes`, which is at most one entry per node of the graph.
    rust::Vec<size_t> path;
    path.reserve(nodes.size());
    for (size_t node : nodes) {
        path.push_back(node);
    }
    return path;
}

// ===== Noise Simulation =====

void PyMatchingGraph::add_noise(
    size_t num_samples,
    uint64_t rng_seed,
    rust::Slice<uint8_t> errors,
    rust::Slice<uint8_t> syndromes) const {

    // Upstream writes one byte per observable into a sample's errors, and one
    // byte per node (boundary nodes included) into its syndrome. The caller
    // allocates both, zeroed, since a failed rust::Vec allocation here would end
    // the process. Written as divisions so the check cannot wrap.
    size_t num_observables = pimpl_->user_graph_->get_num_observables();
    size_t num_nodes = pimpl_->user_graph_->get_num_nodes();
    if (num_samples != 0 &&
        (errors.size() % num_samples != 0 || errors.size() / num_samples != num_observables ||
         syndromes.size() % num_samples != 0 || syndromes.size() / num_samples != num_nodes)) {
        throw std::logic_error("noise output buffers do not match num_samples and the graph");
    }

    try {
        // Lock mutex for entire noise generation to ensure deterministic results
        std::lock_guard<std::mutex> lock(g_pymatching_rng_mutex);

        // Seed the internal RNG
        pm::set_seed((uint32_t)rng_seed);

        for (size_t sample = 0; sample < num_samples; sample++) {
            // Mirror UserGraph::add_noise, but read the edges instead of its
            // sticky private probability flag. Preserve edge order and RNG draws.
            for (const auto& edge : pimpl_->user_graph_->edges) {
                if (pm::rand_float(0.0, 1.0) < edge.error_probability) {
                    for (auto obs : edge.observable_indices) {
                        errors[sample * num_observables + obs] ^= 1;
                    }
                    syndromes[sample * num_nodes + edge.node1] ^= 1;
                    if (edge.node2 != SIZE_MAX) {
                        syndromes[sample * num_nodes + edge.node2] ^= 1;
                    }
                }
            }
            for (auto node : pimpl_->user_graph_->boundary_nodes) {
                syndromes[sample * num_nodes + node] = 0;
            }
        }
    } catch (const std::exception&) {
        rethrow_decode_error("Noise simulation failed: ");
    }
}

// ===== Weight Information =====

double PyMatchingGraph::get_edge_weight_normalising_constant(size_t num_distinct_weights) const {
    try {
        return pimpl_->user_graph_->get_edge_weight_normalising_constant(num_distinct_weights);
    } catch (const std::exception&) {
        rethrow_graph_error("Failed to compute the edge weight normalising constant: ");
    }
}

MissingProbabilityEdge PyMatchingGraph::first_edge_without_error_probability() const {
    for (const auto& edge : pimpl_->user_graph_->edges) {
        if (!(edge.error_probability >= 0 && edge.error_probability <= 1)) {
            return {true, edge.node1, edge.node2};
        }
    }
    return {false, 0, 0};
}

// ===== Validation =====

void PyMatchingGraph::validate_detector_indices(const rust::Slice<const uint8_t> detection_events) const {
    size_t num_detectors = pimpl_->user_graph_->get_num_detectors();

    if (detection_events.size() > num_detectors) {
        throw std::runtime_error("Detection events array larger than number of detectors");
    }
}

// ===== Free Functions for FFI =====

std::unique_ptr<PyMatchingGraph> create_pymatching_graph(size_t num_nodes) {
    try {
        return std::make_unique<PyMatchingGraph>(num_nodes);
    } catch (const std::exception&) {
        rethrow_graph_error("Failed to create the graph: ");
    }
}

std::unique_ptr<PyMatchingGraph> create_pymatching_graph_with_observables(
    size_t num_nodes, size_t num_observables) {
    try {
        return std::make_unique<PyMatchingGraph>(num_nodes, num_observables);
    } catch (const std::exception&) {
        rethrow_graph_error("Failed to create the graph: ");
    }
}

std::unique_ptr<PyMatchingGraph> create_pymatching_graph_from_dem(const rust::Str dem_string) {
    return PyMatchingGraph::from_dem(std::string(dem_string), false);
}

std::unique_ptr<PyMatchingGraph> create_pymatching_graph_from_dem_with_correlations(
    const rust::Str dem_string, bool enable_correlations) {
    return PyMatchingGraph::from_dem(std::string(dem_string), enable_correlations);
}

void add_edge(
    PyMatchingGraph& graph,
    size_t node1,
    size_t node2,
    const rust::Slice<const size_t> observables,
    double weight,
    double error_probability,
    MergeStrategy merge_strategy) {
    graph.add_edge(node1, node2, observables, weight, error_probability, merge_strategy);
}

void add_boundary_edge(
    PyMatchingGraph& graph,
    size_t node,
    const rust::Slice<const size_t> observables,
    double weight,
    double error_probability,
    MergeStrategy merge_strategy) {
    graph.add_boundary_edge(node, observables, weight, error_probability, merge_strategy);
}

void pymatching_set_all_error_probabilities(
    PyMatchingGraph& graph, double error_probability) {
    graph.set_all_error_probabilities(error_probability);
}

size_t pymatching_get_num_nodes(const PyMatchingGraph& graph) {
    return graph.get_num_nodes();
}

size_t pymatching_get_num_detectors(const PyMatchingGraph& graph) {
    return graph.get_num_detectors();
}

size_t pymatching_get_num_edges(const PyMatchingGraph& graph) {
    return graph.get_num_edges();
}

size_t pymatching_get_num_observables(const PyMatchingGraph& graph) {
    return graph.get_num_observables();
}

void pymatching_set_min_num_observables(PyMatchingGraph& graph, size_t num_observables) {
    graph.set_min_num_observables(num_observables);
}

bool has_edge(const PyMatchingGraph& graph, size_t node1, size_t node2) {
    return graph.has_edge(node1, node2);
}

bool has_boundary_edge(const PyMatchingGraph& graph, size_t node) {
    return graph.has_boundary_edge(node);
}

EdgeData pymatching_get_edge_data(const PyMatchingGraph& graph, size_t node1, size_t node2) {
    return graph.get_edge_data(node1, node2);
}

EdgeData pymatching_get_boundary_edge_data(const PyMatchingGraph& graph, size_t node) {
    return graph.get_boundary_edge_data(node);
}

rust::Vec<EdgeData> pymatching_get_all_edges(const PyMatchingGraph& graph) {
    return graph.get_all_edges();
}

rust::Vec<size_t> pymatching_get_boundary(const PyMatchingGraph& graph) {
    return graph.get_boundary();
}

void pymatching_set_boundary(PyMatchingGraph& graph, const rust::Slice<const size_t> boundary) {
    graph.set_boundary(boundary);
}

bool pymatching_is_boundary_node(const PyMatchingGraph& graph, size_t node) {
    return graph.is_boundary_node(node);
}

ExtendedMatchingResult decode_detection_events_64(
    PyMatchingGraph& graph,
    const rust::Slice<const uint8_t> detection_events) {
    return graph.decode_detection_events_64(detection_events);
}

double decode_detection_events_extended(
    PyMatchingGraph& graph,
    const rust::Slice<const uint8_t> detection_events,
    rust::Slice<uint8_t> observables) {
    return graph.decode_detection_events_extended(detection_events, observables);
}

rust::Vec<MatchedPair> decode_to_matched_pairs(
    PyMatchingGraph& graph,
    const rust::Slice<const uint8_t> detection_events) {
    return graph.decode_to_matched_pairs(detection_events);
}

rust::Vec<MatchedPair> decode_to_edges(
    PyMatchingGraph& graph,
    const rust::Slice<const uint8_t> detection_events) {
    return graph.decode_to_edges(detection_events);
}

void decode_batch(
    PyMatchingGraph& graph,
    const rust::Slice<const uint8_t> shots,
    size_t num_detectors,
    bool bit_packed_shots,
    bool bit_packed_predictions,
    rust::Slice<uint8_t> predictions,
    rust::Slice<double> weights) {
    graph.decode_batch(shots, num_detectors, bit_packed_shots, bit_packed_predictions, predictions, weights);
}

rust::Vec<size_t> get_shortest_path(
    PyMatchingGraph& graph,
    size_t source,
    size_t target) {
    return graph.get_shortest_path(source, target);
}

void add_noise(
    const PyMatchingGraph& graph,
    size_t num_samples,
    uint64_t rng_seed,
    rust::Slice<uint8_t> errors,
    rust::Slice<uint8_t> syndromes) {
    graph.add_noise(num_samples, rng_seed, errors, syndromes);
}

double get_edge_weight_normalising_constant(
    const PyMatchingGraph& graph,
    size_t num_distinct_weights) {
    return graph.get_edge_weight_normalising_constant(num_distinct_weights);
}

MissingProbabilityEdge first_edge_without_error_probability(const PyMatchingGraph& graph) {
    return graph.first_edge_without_error_probability();
}

void validate_detector_indices(
    const PyMatchingGraph& graph,
    const rust::Slice<const uint8_t> detection_events) {
    graph.validate_detector_indices(detection_events);
}

// ===== Random Number Generation Functions =====

void pymatching_set_seed(uint32_t seed) {
    // Lock mutex to protect global RNG state
    std::lock_guard<std::mutex> lock(g_pymatching_rng_mutex);
    pm::set_seed(seed);
}

void pymatching_randomize() {
    // Lock mutex to protect global RNG state
    std::lock_guard<std::mutex> lock(g_pymatching_rng_mutex);
    pm::randomize();
}

double pymatching_rand_float(double from, double to) {
    // Lock mutex to protect global RNG state
    std::lock_guard<std::mutex> lock(g_pymatching_rng_mutex);
    return pm::rand_float(from, to);
}
