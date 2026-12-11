// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include <array>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>

namespace ecm_opencl::ntt {

// The vendor OpenCL declarations and the SDK headers use different name
// definitions. Keep their translation units separate.
struct NativePrpll;
struct NativePrpllSpectrum;
struct NativePrpllWords;
struct NativePrpllEdwardsScratch;
struct PrpllRejected : std::runtime_error {
    const char* reason;
    PrpllRejected()
        : std::runtime_error("OpenCL PRPLL FP32 quotient or roundoff exceeded the guarded range"),
          reason("roundoff") {}
    explicit PrpllRejected(const std::string& message)
        : std::runtime_error(message), reason("build") {}
};
struct NativePrpllDeleter {
    void operator()(NativePrpll*) const noexcept;
};
using NativePrpllHandle = std::unique_ptr<NativePrpll, NativePrpllDeleter>;
struct NativePrpllSpectrumDeleter {
    void operator()(NativePrpllSpectrum*) const noexcept;
};
using NativePrpllSpectrumHandle = std::unique_ptr<NativePrpllSpectrum, NativePrpllSpectrumDeleter>;
struct NativePrpllWordsDeleter {
    void operator()(NativePrpllWords*) const noexcept;
};
using NativePrpllWordsHandle = std::unique_ptr<NativePrpllWords, NativePrpllWordsDeleter>;
struct NativePrpllEdwardsScratchDeleter {
    void operator()(NativePrpllEdwardsScratch*) const noexcept;
};
using NativePrpllEdwardsScratchHandle = std::unique_ptr<NativePrpllEdwardsScratch, NativePrpllEdwardsScratchDeleter>;
inline constexpr std::size_t native_prpll_edwards_spectrum_count = 7;
inline constexpr std::size_t native_prpll_edwards_product_count = 4;
using NativePrpllCoordinates = std::array<NativePrpllWords*, native_prpll_edwards_product_count>;

struct NativePrpllShape {
    unsigned type, length, maximum;
};
struct NativePrpllLayout {
    unsigned width, height, pfa;
};
NativePrpllShape native_prpll_shape(const std::string& fft);
NativePrpllHandle native_prpll_create(void* context, void* device, void* queue,
                                      unsigned exponent, const std::string& fft, const std::string& uses);
std::size_t native_prpll_bytes(const NativePrpll&);
std::size_t native_prpll_spectrum_bytes(const NativePrpll&);
void* native_prpll_digits(const NativePrpll&);
NativePrpllLayout native_prpll_layout(const NativePrpll&);
void* native_prpll_operand(const NativePrpll&, bool right);
NativePrpllSpectrumHandle native_prpll_prepare(NativePrpll&);
void native_prpll_product(NativePrpll&, NativePrpllSpectrum* rhs);
void native_prpll_square_repeat(NativePrpll&, unsigned count);
void native_prpll_begin_guard(NativePrpll&);
void native_prpll_check_guard(NativePrpll&);

// Bind one exact-sized OpenCL memory object with the plan's native signed
// digit layout. Allocation and any slicing are owned by the caller.
NativePrpllWordsHandle native_prpll_bind_words(NativePrpll&, void* memory, std::shared_ptr<void> lease = {});
void* native_prpll_word_memory(NativePrpll&, NativePrpllWords&);
void native_prpll_square_words(NativePrpll&, NativePrpllWords& out, NativePrpllWords& a);
void native_prpll_multiply_words(NativePrpll&, NativePrpllWords& out, NativePrpllWords& a, NativePrpllWords& b);
NativePrpllSpectrumHandle native_prpll_prepare_words(NativePrpll&, NativePrpllWords& a);
void native_prpll_multiply_prepared_words(NativePrpll&, NativePrpllWords& out, NativePrpllWords& a, NativePrpllSpectrum& b);
void native_prpll_decode_words(NativePrpll&, NativePrpllWords& a);
bool native_prpll_supports_edwards_double(const NativePrpll&);
bool native_prpll_supports_edwards_products(const NativePrpll&);
bool native_prpll_supports_batched_middle(const NativePrpll&);
bool native_prpll_uses_batched_middle(const NativePrpllEdwardsScratch&);
bool native_prpll_uses_batched_width(const NativePrpllEdwardsScratch&);
bool native_prpll_uses_batched_tail(const NativePrpllEdwardsScratch&);
bool native_prpll_uses_batched_carry(const NativePrpllEdwardsScratch&);
NativePrpllEdwardsScratchHandle native_prpll_prepare_edwards_double(NativePrpll&);
NativePrpllEdwardsScratchHandle native_prpll_prepare_edwards_products(NativePrpll&, bool batch_middle);
void native_prpll_edwards_products(NativePrpll&, NativePrpllEdwardsScratch&,
                                  const NativePrpllCoordinates& outputs, const NativePrpllCoordinates& terms);
void native_prpll_edwards_quadratics(NativePrpll&, NativePrpllEdwardsScratch&,
                                    const NativePrpllCoordinates& outputs,
                                    const std::array<NativePrpllWords*, 3>& coordinates);
void native_prpll_edwards_double_words(NativePrpll&, NativePrpllEdwardsScratch&,
                                      NativePrpllWords& x, NativePrpllWords& y, NativePrpllWords& z,
                                      NativePrpllWords* t, unsigned rounds);

} // namespace ecm_opencl::ntt
