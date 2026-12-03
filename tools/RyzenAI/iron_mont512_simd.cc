#define NOCPP
#include "montgomery512.h"

using namespace xdna::montgomery512;

extern "C" void montgomery_512_simd(const int16_t* input, int16_t* output) {
    constexpr unsigned header_words = 64;
    const int16_t inverse = input[limbs];
    const unsigned steps = input[limbs + 1];
    const unsigned blocks = input[limbs + 2];
    for (unsigned block = 0; block < blocks; ++block) {
        const int16_t* a = input + header_words + block * 2 * words;
        const int16_t* b = a + words;
        int16_t* out = output + block * words;
        multiply(a, b, input, inverse, out);
        for (unsigned step = 1; step < steps; ++step) {
            multiply(out, b, input, inverse, out);
        }
    }
}
