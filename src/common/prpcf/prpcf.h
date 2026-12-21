// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include "chain.h"
#include "ecm/stage1/prp_power.h"
#include "ecm/stage1/prp_points.h"
#include "io/files.h"
#include "io/stage1_binary.h"
#include <filesystem>
#include <chrono>

namespace ecm_prpcf {
namespace fs = std::filesystem;
using ecm_edwards::Integer;
struct Options {
    unsigned p = 0, power = 0, stop_after = 0, stop_after_level = 0;
    unsigned long checkpoint_ms = 600000;
    GpuOptions gpu;
    bool tune = false;
    fs::path cache, out, import_proof;
    std::vector<std::string> factors;
    std::string backend;
    bool cpu = false, cert = false, keep_points = false;
    double chain_rate = 0, test_seconds = 0;
    std::chrono::steady_clock::time_point preparation_start{};
    unsigned factor_bits = 0;
    std::function<bool()> stopped;
    std::string aid, user, computer;
    std::function<bool(unsigned)> progress;
    void execute(Chain& chain) const;
};

struct Interrupted {};
Options parse(int argc, char** argv);
int check_assignments(std::istream& in, std::string_view power);
inline std::string directory(unsigned p) { return "M" + std::to_string(p) + "-3"; }
int run(const Options&, std::string* summary = nullptr, std::string* submission = nullptr);
void cleanup_standalone(const Options&, const fs::path& dir) noexcept;
void cleanup_delivered(const fs::path& cache, const fs::path& output, const std::string& submission) noexcept;
int cleanup_command(int argc, char** argv, const fs::path& default_root);

inline void import(mpz_ptr x, std::string_view s) {
    mpz_import(x, s.size(), -1, 1, 0, 0, s.data());
}
inline std::string encode(mpz_srcptr x, unsigned p) {
    if (mpz_sgn(x) <= 0 || mpz_sizeinbase(x, 2) > p)
        throw std::runtime_error("invalid residue");
    std::string bytes((p + 7) / 8, '\0');
    mpz_export(bytes.data(), nullptr, -1, 1, 0, 0, x);
    return bytes;
}
inline Words words(mpz_srcptr x, unsigned p) {
    Words w((p + 31) / 32);
    if (mpz_sgn(x) <= 0 || mpz_sizeinbase(x, 2) > p)
        throw std::runtime_error("invalid checkpoint value");
    mpz_export(w.data(), nullptr, -1, 4, 0, 0, x);
    return w;
}
inline void unpack(mpz_ptr x, const Words& w) {
    mpz_import(x, w.size(), -1, 4, 0, 0, w.data());
}

struct Store {
    fs::path dir;
    unsigned p;
    mpz_srcptr modulus;
    std::string load(const std::string& name, size_t size) const;
    void save(const std::string& name, const std::string& body) const;
    bool point(unsigned i, mpz_ptr x) const;
    void checkpoint(const Progress& s, bool permanent, bool rotating) const;
    Progress resume(unsigned limit) const;
};

std::string load_proof(const Options&, const Store&, mpz_ptr x, bool hit);
std::string proof(const Options&, const Store&, const std::string& endpoint, std::string data, const Prepare&);
}
