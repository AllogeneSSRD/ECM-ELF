#include "ecm/stage1/cuda/ntt/pm1_crt.h"
#include "ecm/integer.h"
#include <algorithm>
#include <charconv>
#include <climits>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string_view>

namespace {
unsigned decimal(std::string_view text) {
    unsigned value = 0;
    const auto last = text.data()+text.size();
    const auto result = std::from_chars(text.data(),last,value);
    if (result.ec != std::errc{} || result.ptr != last) throw std::invalid_argument("expected an unsigned integer");
    return value;
}

void verify_residue(const std::vector<uint32_t>& input,const std::vector<uint32_t>& output,
                    unsigned p,unsigned steps,unsigned scale) {
    ecm_edwards::Integer expected,actual,modulus;
    mpz_import(expected.v,input.size(),-1,sizeof(uint32_t),0,0,input.data());
    mpz_import(actual.v,output.size(),-1,sizeof(uint32_t),0,0,output.data());
    mpz_setbit(modulus.v,p);
    mpz_sub_ui(modulus.v,modulus.v,1);
    for (unsigned i = 0; i < steps; ++i) {
        mpz_mul(expected.v,expected.v,expected.v);
        mpz_mul_ui(expected.v,expected.v,scale);
        mpz_mod(expected.v,expected.v,modulus.v);
    }
    if (mpz_cmp(expected.v,actual.v)) throw std::runtime_error("CRT residue differs from GMP");
}
}

int main(int argc,char** argv) try {
    const bool graph4 = argc > 7 && std::string_view(argv[argc-1])=="--graph4";
    if (graph4) --argc;
    const bool verify_input = argc == 9 && std::string_view(argv[argc-1])=="--verify-input";
    if (verify_input) --argc;
    if (argc < 7 || argc > 8)
        throw std::invalid_argument("usage: probe DEVICE P LENGTH STEPS SCALE RESIDUE_FILE [INPUT_FILE [--verify-input]|--verify|--verify-near] [--graph4]");
    const unsigned p = decimal(argv[2]), length = decimal(argv[3]);
    const unsigned steps = decimal(argv[4]), scale = decimal(argv[5]);
    const auto device = decimal(argv[1]);
    if (device > INT_MAX) throw std::invalid_argument("invalid CUDA device");
    ecm_stage1::Stage1NttOptions options;
    options.length = length;
    if (ecm_mersenne_ntt::pm1_crt_length(p,options) != length || !steps || (scale != 1 && scale != 3))
        throw std::invalid_argument("unsupported probe geometry or iteration parameters");
    std::vector<uint32_t> initial((p+31)/32);
    initial[0] = 3;
    const unsigned bytes = (p+7)/8;
    const uint32_t tail_mask = UINT32_MAX >> ((32-p%32)%32);
    const std::string_view input = argc==8 ? argv[7] : "";
    const bool verify = verify_input || input=="--verify" || input=="--verify-near";
    if (input=="--verify") {
        uint32_t rng = 0x8ec8c5b3;
        for (auto& word : initial) {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            word = rng;
        }
        initial.back() &= tail_mask;
    } else if (input=="--verify-near") {
        std::fill(initial.begin(),initial.end(),UINT32_MAX);
        initial.back() &= tail_mask;
        initial.front() -= 2;
    } else if (!input.empty()) {
        std::ifstream file(argv[7],std::ios::binary);
        file.read(reinterpret_cast<char*>(initial.data()),bytes);
        if (!file || file.peek()!=EOF || initial.back()>tail_mask ||
            (initial.back()==tail_mask && std::all_of(initial.begin(),initial.end()-1,
                [](uint32_t word){ return word==UINT32_MAX; })))
            throw std::invalid_argument("input must be a canonical little-endian residue");
    }
    const auto [residue,ms] = ecm_mersenne_ntt::pm1_crt_square_probe(
        int(device),p,length,initial,steps,scale,graph4);
    if (verify) verify_residue(initial,residue,p,steps,scale);
    std::ofstream output(argv[6],std::ios::binary);
    output.write(reinterpret_cast<const char*>(residue.data()),bytes);
    if (!output) throw std::runtime_error("could not write probe residue");
    std::printf("p=%u length=%u steps=%u scale=%u graph=%u total_ms=%.6f us_per_step=%.6f verified=%s\n",
                p,length,steps,scale,graph4 && steps >= 4 ? 4 : 0,ms,1000.*ms/steps,verify ? "GMP" : "no");
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr,"%s\n",error.what());
    return 1;
}
