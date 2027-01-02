#pragma once

#include "rust/cxx.h"
#include <cstdint>
#include <memory>

namespace pecos_ldpc_v3 {
struct Config;
struct DecodingResult;

struct NativeDecoder {
    virtual ~NativeDecoder() = default;
    virtual DecodingResult decode(rust::Slice<const std::uint8_t> syndrome) = 0;
    virtual void batch(std::size_t shots, rust::Slice<const std::uint8_t> inputs,
                       rust::Slice<std::uint8_t> outputs) = 0;
};

std::unique_ptr<NativeDecoder> create(
    std::uint32_t rows, std::uint32_t cols,
    rust::Slice<const std::uint32_t> row_indices, rust::Slice<const std::uint32_t> col_indices,
    rust::Slice<const double> probabilities, const Config& config);
}  // namespace pecos_ldpc_v3
