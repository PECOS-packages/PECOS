#include "pecos-ldpc-decoders/src/v3.rs.h"
#include "ldpc/ldpc.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace pecos_ldpc_v3 {
namespace {
using Bytes = std::vector<std::uint8_t>;
using Vibe = ldpc::EnsembleLsdDecoder<float>;

// Rust checks all COO bounds and integer widths before this conversion.
// Preserve column numbering and order each row like a canonical CSR matrix.
ldpc::PCM make_pcm(int rows, int cols, rust::Slice<const std::uint32_t> row_indices,
                   rust::Slice<const std::uint32_t> col_indices) {
    std::vector<int> offsets(rows + 1);
    for (auto row : row_indices) ++offsets[row + 1];
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    auto cursor = offsets;
    std::vector<int> indices(col_indices.size());
    for (std::size_t i = 0; i < indices.size(); ++i) {
        indices[cursor[row_indices[i]]++] = static_cast<int>(col_indices[i]);
    }
    for (int row = 0; row < rows; ++row) {
        std::sort(indices.begin() + offsets[row], indices.begin() + offsets[row + 1]);
    }
    return ldpc::PCM(rows, cols, offsets, indices);
}

rust::Vec<std::uint8_t> copy_bits(const Bytes& row) {
    rust::Vec<std::uint8_t> bits;
    bits.reserve(row.size());
    for (auto bit : row) bits.push_back(bit);
    return bits;
}

template<class D>
struct MatrixDecoder final : NativeDecoder {
    D decoder;

    template<class... Args>
    explicit MatrixDecoder(Args&&... args) : decoder(std::forward<Args>(args)...) {}

    DecodingResult decode(rust::Slice<const std::uint8_t> syndrome) override {
        // The next call overwrites the native row, so copy it before returning.
        auto bits = copy_bits(decoder.decode(Bytes(syndrome.begin(), syndrome.end())));
        bool bp_converged = decoder.last_converged();
        if constexpr (requires { decoder.last_converged_bp(); }) {
            bp_converged = decoder.last_converged_bp();
        }
        return {std::move(bits), decoder.last_converged(), bp_converged,
                static_cast<std::size_t>(decoder.last_iters())};
    }

    // Use the same flat CPU kernels as the v3 Python bindings. The nested
    // C++ overload aborts the entire batch if even one repair is unsolved.
    void batch(std::size_t shots, rust::Slice<const std::uint8_t> inputs,
               rust::Slice<std::uint8_t> outputs) override {
        using namespace ldpc::detail;
        if (!shots || inputs.size() % shots || outputs.size() % shots) {
            throw std::invalid_argument("invalid LDPC 3 batch shape");
        }
        const auto checks = inputs.size() / shots;
        const auto bits = outputs.size() / shots;
        SyndromeRowsView in{inputs.data(), checks, shots, checks};
        MutableRowsView out{outputs.data(), bits, shots, bits};
        constexpr BatchSatisfaction keep_rows{nullptr, true};
        if constexpr (std::is_same_v<D, Vibe>) {
            FlatBatchAccess::decode(decoder, in, out, nullptr, nullptr, nullptr, nullptr,
                                    1, false, nullptr, keep_rows);
        } else if constexpr (std::is_same_v<D, ldpc::BpDecoder<float>>) {
            FlatBatchAccess::decode(decoder, in, out, nullptr, 1, false);
        } else {
            FlatBatchAccess::begin_public_batch(decoder);
            FlatBatchAccess::decode(decoder, in, out, nullptr, 1, false, keep_rows);
        }
    }
};
}  // namespace

std::unique_ptr<NativeDecoder> create(
    std::uint32_t rows, std::uint32_t cols,
    rust::Slice<const std::uint32_t> row_indices, rust::Slice<const std::uint32_t> col_indices,
    rust::Slice<const double> probabilities, const Config& config) {
    if (config.algorithm != Algorithm::Vibe && (config.ensemble_size != 0 || config.seed != 0)) {
        throw std::invalid_argument("ensemble_size and seed require Vibe");
    }
    if (config.max_iterations < 0 || (config.algorithm == Algorithm::Vibe && config.max_iterations == 0)) {
        throw std::invalid_argument("max_iterations must be non-negative, and positive for Vibe");
    }
    if (!std::isfinite(config.min_sum_normalization) || config.min_sum_normalization <= 0) {
        throw std::invalid_argument("min_sum_normalization must be finite and positive");
    }
    const auto pcm = make_pcm(rows, cols, row_indices, col_indices);
    const std::vector<float> probs(probabilities.begin(), probabilities.end());
    ldpc::BpOptions<float> bp;
    bp.max_iterations = config.max_iterations;
    bp.min_sum_normalization = config.min_sum_normalization;
    constexpr auto history = ldpc::LlrHistoryMode::RoundMinimum;
    switch (config.algorithm) {
        case Algorithm::Bp:
            if (config.refinement != 0) throw std::invalid_argument("BP alone has no repair to refine");
            // The positional BP constructor defaults to flooding. Match v3's
            // Python schedule explicitly, just as the repair pipelines do.
            return std::make_unique<MatrixDecoder<ldpc::BpDecoder<float>>>(
                pcm, probs, bp.max_iterations, true, bp.min_sum_offset, bp.min_sum_normalization,
                bp.min_sum_clamp, bp.product_sum_offset, bp.product_sum_normalization,
                bp.product_sum_clamp, nullptr, nullptr, bp.schedule);
        case Algorithm::BpOsd: {
            ldpc::OsdOptions<float> osd;
            osd.osd_refine = config.refinement;
            return std::make_unique<MatrixDecoder<ldpc::BpOsdDecoder<float>>>(
                pcm, probs, bp, osd, nullptr, nullptr, history);
        }
        case Algorithm::BpLsd: {
            ldpc::LsdOptions<float> lsd;
            lsd.lsd_refine = ldpc::checked_lsd_refine(config.refinement);
            return std::make_unique<MatrixDecoder<ldpc::BpLsdDecoder<float>>>(
                pcm, probs, bp, lsd, nullptr, nullptr, history);
        }
        case Algorithm::Vibe: {
            const int count = config.ensemble_size == 0 ? (rows == 1 ? 1 : 2) : config.ensemble_size;
            auto members = ldpc::SerialScheduleEnsemble<float>::generate_members(pcm, count, config.seed);
            ldpc::SerialEnsembleOptions<float> options;
            options.bp = bp;
            options.member_seed = config.seed;
            options.correction_limit = count <= 2 ? 1 : count;
            ldpc::LsdOptions<float> lsd;
            lsd.lsd_refine = ldpc::checked_lsd_refine(config.refinement);
            return std::make_unique<MatrixDecoder<Vibe>>(pcm, probs, std::move(members), options, lsd);
        }
        default:
            throw std::invalid_argument("unknown LDPC 3 algorithm");
    }
}
}  // namespace pecos_ldpc_v3
