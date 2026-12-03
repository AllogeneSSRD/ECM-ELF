#include <stdint.h>

namespace {
constexpr unsigned limbs = 16;
constexpr unsigned header_words = 32;

void multiply(const uint32_t* a, const uint32_t* b, const uint32_t* modulus,
              uint32_t inverse, uint32_t* out) {
    uint32_t t[limbs + 1] = {};
    for (unsigned i = 0; i < limbs; ++i) {
        uint64_t carry = 0;
        for (unsigned j = 0; j < limbs; ++j) {
            const uint64_t sum = uint64_t(a[j]) * b[i] + t[j] + carry;
            t[j] = uint32_t(sum);
            carry = sum >> 32;
        }
        const uint64_t top = uint64_t(t[limbs]) + carry;

        // The correction makes the low word zero. Store the remaining words shifted down.
        const uint32_t correction = t[0] * inverse;
        carry = (uint64_t(correction) * modulus[0] + t[0]) >> 32;
        for (unsigned j = 1; j < limbs; ++j) {
            const uint64_t sum = uint64_t(correction) * modulus[j] + t[j] + carry;
            t[j - 1] = uint32_t(sum);
            carry = sum >> 32;
        }
        const uint64_t last = uint32_t(top) + carry;
        t[limbs - 1] = uint32_t(last);
        t[limbs] = uint32_t((top >> 32) + (last >> 32));
    }

    // The result is below 2*modulus. Include the extra word in the subtraction decision.
    uint32_t difference[limbs];
    uint64_t borrow = 0;
    for (unsigned j = 0; j < limbs; ++j) {
        const uint64_t subtrahend = uint64_t(modulus[j]) + borrow;
        difference[j] = uint32_t(t[j] - subtrahend);
        borrow = uint64_t(t[j]) < subtrahend;
    }
    const uint32_t* reduced = t[limbs] < borrow ? t : difference;
    for (unsigned j = 0; j < limbs; ++j) {
        out[j] = reduced[j];
    }
}
}  // namespace

extern "C" void montgomery_512(const uint32_t* input, uint32_t* output) {
    const uint32_t inverse = input[limbs];
    const uint32_t steps = input[limbs + 1];
    const uint32_t instances = input[limbs + 2];
    for (uint32_t i = 0; i < instances; ++i) {
        const uint32_t* a = input + header_words + i * 2 * limbs;
        const uint32_t* b = a + limbs;
        uint32_t* out = output + i * limbs;
        multiply(a, b, input, inverse, out);
        for (uint32_t step = 1; step < steps; ++step) {
            multiply(out, b, input, inverse, out);
        }
    }
}
