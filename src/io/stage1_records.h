#pragma once
#include "binary.h"
#include <gmp.h>
#include <limits>

// Portable records inside ECMS1B3. The enclosing curve supplies identity,
// sigma and integrity. Standalone/legacy files still use their own codecs.
namespace ecm_stage1_checkpoint::record {
using ecm_io::binary::Reader;
using ecm_io::binary::u32;
using ecm_io::binary::u64;
constexpr std::string_view done = "RES1", mont = "MNT1", ed = "EDN1";
enum class Result : uint32_t { Point = 1, Factor = 2, Identity = 3, Degenerate = 4 };

inline void integer(std::string& out, mpz_srcptr x) {
    const auto n = mpz_sgn(x) ? (mpz_sizeinbase(x, 2) + 7) / 8 : 0;
    if (mpz_sgn(x) < 0 || n > UINT32_MAX) throw std::runtime_error("invalid Stage1 integer");
    u32(out, uint32_t(n));
    if (n) {
        const auto at = out.size();
        out.resize(at + n);
        mpz_export(out.data() + at, nullptr, -1, 1, 0, 0, x);
    }
}

inline void integer(Reader& in, mpz_ptr x) {
    auto bytes = in.take(in.u32());
    if (!bytes.empty() && !bytes.back()) throw std::runtime_error("noncanonical Stage1 integer");
    mpz_import(x, bytes.size(), -1, 1, 0, 0, bytes.data());
}

inline std::string result(Result kind, mpz_srcptr value, std::string_view x = {}, std::string_view z = {}) {
    std::string bytes(done);
    u32(bytes, uint32_t(kind));
    integer(bytes, value);
    if (kind == Result::Factor) {
        for (auto text : {x, z}) {
            if (text.size() > UINT32_MAX) throw std::length_error("Stage1 endpoint too large");
            u32(bytes, uint32_t(text.size()));
            bytes.append(text);
        }
    }
    return bytes;
}

inline Result result(std::string_view bytes, mpz_srcptr n, mpz_ptr value,
                     std::string* x = nullptr, std::string* z = nullptr) {
    Reader in(bytes);
    if (in.take(4) != done) throw std::runtime_error("missing Stage1 outcome");
    const auto kind = Result(in.u32());
    integer(in, value);
    if (mpz_cmp(value, n) >= 0) throw std::runtime_error("invalid Stage1 residue");
    if (kind == Result::Factor) {
        if (mpz_cmp_ui(value, 1) <= 0 || !mpz_divisible_p(n, value))
            throw std::runtime_error("invalid Stage1 factor");
        for (auto* coordinate : {x, z}) {
            const auto text = in.take(in.u32());
            if ((!coordinate && !text.empty()) || text.size() > (mpz_sizeinbase(n, 2) + 3) / 4 ||
                text.find_first_not_of("0123456789abcdef") != text.npos)
                throw std::runtime_error("invalid Stage1 factor endpoint");
            if (coordinate) *coordinate = text;
        }
        if (x && z && x->empty() != z->empty()) throw std::runtime_error("partial Stage1 endpoint");
    } else if (kind != Result::Point &&
               ((kind != Result::Identity && kind != Result::Degenerate) || mpz_sgn(value))) {
        throw std::runtime_error("invalid Stage1 outcome");
    }
    if (in.left()) throw std::runtime_error("trailing Stage1 outcome data");
    return kind;
}
} // namespace ecm_stage1_checkpoint::record
