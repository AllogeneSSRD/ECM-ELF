#include "opencl/ntt/mersenne.h"
#include "opencl/ntt/prpll.h"
#include "opencl/ntt/prpll_vendor.h"
#include <gmp.h>

#include <algorithm>
#include <charconv>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ntt = ecm_opencl::ntt;

namespace {

struct Integer {
    mpz_t value;

    Integer() { mpz_init(value); }
    ~Integer() { mpz_clear(value); }
    Integer(const Integer&) = delete;
    Integer& operator=(const Integer&) = delete;
};

unsigned number(std::string_view text) {
    unsigned value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size())
        throw std::invalid_argument("unsigned integer required: " + std::string(text));
    return value;
}

void verify(ntt::Runtime& runtime, const ntt::MersenneOptions& options) {
    ntt::MersennePlan plan(runtime, options);
    const auto& shape = plan.shape();
    const std::size_t limbs = shape.limbs;
    constexpr std::size_t offset = 3;
    constexpr ntt::Word padding = 0x6712894c4bce210fULL;
    const auto operand = runtime.allocate(limbs + offset);
    const auto right = runtime.allocate(limbs + offset);
    const auto product = runtime.allocate(limbs + 2 * offset);
    const ntt::MersenneView a{operand, offset}, b{right, offset}, out{product, offset};
    std::vector<ntt::Word> input(limbs), other(limbs), expected(limbs);
    std::vector<ntt::Word> actual(product.words(), padding);
    runtime.upload(product, actual.data(), actual.size());

    Integer x, y, modulus;
    mpz_setbit(modulus.value, options.exponent);
    mpz_sub_ui(modulus.value, modulus.value, 1);
    constexpr std::size_t nails = sizeof(ntt::Word) * 8 - 32;
    const auto check_result = [&](const std::string& operation) {
        runtime.download(product, actual.data(), actual.size());
        std::fill(expected.begin(), expected.end(), 0);
        mpz_export(expected.data(), nullptr, -1, sizeof(ntt::Word), 0, nails, x.value);
        const auto mismatch = std::mismatch(expected.begin(), expected.end(), actual.begin() + offset).first;
        if (mismatch != expected.end())
            throw std::runtime_error(operation + " differs from GMP at limb " +
                                     std::to_string(mismatch - expected.begin()));
        const auto is_padding = [padding](auto word) { return word == padding; };
        if (!std::all_of(actual.begin(), actual.begin() + offset, is_padding) ||
            !std::all_of(actual.end() - offset, actual.end(), is_padding))
            throw std::runtime_error("PRPLL wrote outside the output view");
    };
    std::mt19937 random(12345);
    for (unsigned sample = 0; sample < 5; ++sample) {
        for (std::size_t i = 0; i < limbs; ++i) {
            input[i] = sample >= 2 ? random() : 0;
            other[i] = sample >= 2 ? random() : 0;
        }
        if (sample == 1) {
            input.front() = 123;
            other.front() = 7357;
        }
        if (const auto top = options.exponent % 32) {
            const auto mask = (ntt::Word(1) << top) - 1;
            input.back() &= mask;
            other.back() &= mask;
        }
        runtime.upload(operand, input.data(), limbs, offset);
        runtime.upload(right, other.data(), limbs, offset);
        const bool square = sample == 3;
        if (square) plan.square(out, a, 1);
        else plan.multiply(out, a, b, 1);

        mpz_import(x.value, limbs, -1, sizeof(ntt::Word), 0, nails, input.data());
        mpz_import(y.value, limbs, -1, sizeof(ntt::Word), 0, nails, other.data());
        mpz_mul(x.value, x.value, square ? x.value : y.value);
        mpz_mod(x.value, x.value, modulus.value);
        check_result("sample " + std::to_string(sample));
    }

    const auto prepared = plan.prepare(b, 1);
    std::fill(other.begin(), other.end(), 0);
    runtime.upload(right, other.data(), limbs, offset);
    plan.begin_guard();
    plan.multiply(out, a, prepared, 1);
    plan.multiply(out, out, prepared, 1);
    plan.check_guard();
    mpz_mul(x.value, x.value, y.value);
    mpz_mod(x.value, x.value, modulus.value);
    check_result("prepared product after source overwrite");

    constexpr unsigned square_group = 5;
    plan.begin_guard();
    plan.square_repeat(out, out, 1, square_group);
    plan.check_guard();
    for (unsigned i = 0; i < square_group; ++i) {
        mpz_mul(x.value, x.value, x.value);
        mpz_mod(x.value, x.value, modulus.value);
    }
    check_result("grouped in-place squares");
    if (shape.type == 74) {
        auto& native = *plan.prpll_plan();
        if (auto scratch = native.prepare_edwards_products()) {
            std::array<ntt::NativePrpllWordsHandle, 4> terms, outputs;
            ntt::NativePrpllCoordinates input_words{}, output_words{};
            std::array<std::vector<ntt::Word>, 4> samples;
            for (size_t i = 0; i < terms.size(); ++i) {
                terms[i] = native.bind_words(runtime.allocate(shape.length));
                outputs[i] = native.bind_words(runtime.allocate(shape.length));
                input_words[i] = terms[i].get();
                output_words[i] = outputs[i].get();
                auto& sample = samples[i];
                sample.resize(limbs);
                std::generate(sample.begin(), sample.end(), [&] { return random(); });
                if (const auto top = options.exponent % 32)
                    sample.back() &= (ntt::Word(1) << top) - 1;
                runtime.upload(operand, sample.data(), limbs, offset);
                native.pack_words(*terms[i], a);
            }
            plan.begin_guard();
            native.edwards_products(*scratch, output_words, input_words);
            plan.check_guard();
            constexpr std::pair<unsigned, unsigned> factors[]{{0, 1}, {2, 3}, {1, 2}, {0, 3}};
            for (size_t i = 0; i < outputs.size(); ++i) {
                const auto [lhs_index, rhs_index] = factors[i];
                mpz_import(x.value, limbs, -1, sizeof(ntt::Word), 0, nails, samples[lhs_index].data());
                mpz_import(y.value, limbs, -1, sizeof(ntt::Word), 0, nails, samples[rhs_index].data());
                mpz_mul(x.value, x.value, y.value);
                mpz_mod(x.value, x.value, modulus.value);
                native.unpack_words(out, *outputs[i]);
                check_result("resident Edwards product " + std::to_string(i));
            }
            std::cout << "opencl_prpll_resident_products_verified: count=4\n";
            if (ntt::PrpllPlan::batches_edwards_middle(*scratch)) {
                plan.begin_guard();
                native.edwards_quadratics(*scratch, output_words, {input_words[0], input_words[1], input_words[2]});
                plan.check_guard();
                constexpr std::pair<unsigned, unsigned> doubled[]{{0, 0}, {1, 1}, {2, 2}, {0, 1}};
                for (size_t i = 0; i < outputs.size(); ++i) {
                    const auto [lhs_index, rhs_index] = doubled[i];
                    mpz_import(x.value, limbs, -1, sizeof(ntt::Word), 0, nails, samples[lhs_index].data());
                    mpz_import(y.value, limbs, -1, sizeof(ntt::Word), 0, nails, samples[rhs_index].data());
                    mpz_mul(x.value, x.value, y.value);
                    mpz_mod(x.value, x.value, modulus.value);
                    native.unpack_words(out, *outputs[i]);
                    check_result("resident Edwards quadratic " + std::to_string(i));
                }
                std::cout << "opencl_prpll_resident_quadratics_verified: count=4\n";
            }
        }
    }
    std::cout << "opencl_prpll_verified: device=\"" << runtime.device().name << "\" type=" << shape.type
              << " exponent=" << shape.exponent << " fft=" << shape.prpll_fft
              << " sample_count=5 prepared_products=2 square_group=" << square_group
              << " payload_peak_bytes=" << runtime.memory().peak_bytes << '\n';
}

void verify_guard(ntt::Runtime& runtime, const ntt::MersenneOptions& options) {
    ntt::MersennePlan plan(runtime, options);
    const auto& shape = plan.shape();
    std::vector<ntt::Word> midpoint(shape.limbs);
    for (unsigned digit = 1; digit <= shape.length; ++digit) {
        const auto bit = ((std::uint64_t(digit) * shape.exponent + shape.length - 1) / shape.length) - 1;
        midpoint[bit / 32] |= ntt::Word(1) << (bit % 32);
    }
    const auto input = runtime.allocate(shape.limbs);
    const auto output = runtime.allocate(shape.limbs);
    std::vector<ntt::Word> sentinel(shape.limbs, 0xfa665512);
    runtime.upload(input, midpoint.data(), midpoint.size());
    runtime.upload(output, sentinel.data(), sentinel.size());
    const auto expect_rejection = [](const auto& operation) {
        try {
            operation();
        } catch (const ntt::PrpllRejected&) {
            return;
        }
        throw std::runtime_error("selected FFT and exponent did not trigger the PRPLL quotient guard");
    };
    expect_rejection([&] { plan.square({output}, {input}, 1); });
    std::vector<ntt::Word> actual(shape.limbs);
    runtime.download(output, actual.data(), actual.size());
    if (actual != sentinel) throw std::runtime_error("guarded PRPLL operation changed the output");

    auto& native = *plan.prpll_plan();
    auto native_input = native.bind_words(runtime.allocate(shape.length));
    auto native_output = native.bind_words(runtime.allocate(shape.length));
    native.pack_words(*native_input, {input});
    plan.begin_guard();
    native.square_words(*native_output, *native_input);
    expect_rejection([&] { plan.check_guard(); });

    if (auto scratch = native.prepare_edwards_products();
        scratch && ntt::PrpllPlan::batches_edwards_carry(*scratch)) {
        std::array<ntt::NativePrpllWordsHandle, 4> outputs;
        ntt::NativePrpllCoordinates output_words{};
        for (size_t i = 0; i < outputs.size(); ++i) {
            outputs[i] = native.bind_words(runtime.allocate(shape.length));
            output_words[i] = outputs[i].get();
        }
        plan.begin_guard();
        native.edwards_quadratics(*scratch, output_words, {native_input.get(), native_input.get(), native_input.get()});
        expect_rejection([&] { plan.check_guard(); });
        std::cout << "opencl_prpll_batched_carry_guard_verified\n";
    }

    plan.begin_guard();
    plan.square({output}, {input}, 1);
    std::fill(midpoint.begin(), midpoint.end(), 0);
    midpoint.front() = 17;
    runtime.upload(input, midpoint.data(), midpoint.size());
    plan.square({output}, {input}, 1);
    expect_rejection([&] { plan.check_guard(); });

    plan.square({output}, {input}, 1);
    runtime.download(output, actual.data(), actual.size());
    midpoint.front() = 289;
    if (actual != midpoint) throw std::runtime_error("PRPLL quotient guard was not reset after rejection");
    std::cout << "opencl_prpll_guard_verified: exponent=" << shape.exponent << " fft=" << shape.prpll_fft
              << " deferred=1\n";
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 5 || argc > 7) {
        std::cerr << "usage: opencl_prpll_probe DEVICE TYPE EXPONENT RESOURCE_ROOT [FFT] [--guard]\n";
        return 2;
    }
    try {
        ntt::Options options;
        options.device = number(argv[1]);
        options.resource_root = argv[4];
        ntt::MersenneOptions mersenne;
        mersenne.type = number(argv[2]);
        if (mersenne.type != 71 && mersenne.type != 74) throw std::invalid_argument("PRPLL type must be 71 or 74");
        mersenne.exponent = number(argv[3]);
        const bool guard = argc > 5 && std::string_view(argv[argc - 1]) == "--guard";
        if (argc - int(guard) > 5) mersenne.prpll_fft = argv[5];
        if ((guard && mersenne.type != 74) || (!guard && argc > 6)) throw std::invalid_argument("invalid probe options");
        ntt::Runtime runtime(options);
        if (guard) verify_guard(runtime, mersenne);
        else verify(runtime, mersenne);
        if (runtime.memory().live_bytes) throw std::runtime_error("OpenCL PRPLL payload was not released");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "opencl_prpll_failed: " << error.what() << '\n';
        return 1;
    }
}
