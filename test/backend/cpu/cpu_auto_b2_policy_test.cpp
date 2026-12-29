#include "common/stage2/planning/cpu_auto_b2.h"
#include "common/tune/cpu_stage1_runtime.h"
#include "common/stage2/planning/tune_portable.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(std::string("FAIL: ") + msg);
}

void test_memory_cap() {
    using namespace ecm_stage2::cpu_auto;
    // Large modulus (1,000,000 bits -> ~444 KB per gwnum) in 512 MiB -> ~1150 numvals -> cap ~115,000 < 1,000,000.
    const auto wide_cap = memory_linked_b2_ratio_cap(512, 1000000, 1000000);
    require(wide_cap >= 100000 && wide_cap <= 150000, "wide modulus 512 MiB memory cap");
    // Small modulus (12409 bits -> ~5.6 KB per gwnum) in 2048 MiB -> >300k numvals -> saturates hard_ratio_max.
    const auto small_cap = memory_linked_b2_ratio_cap(2048, 12409, 1000000);
    require(small_cap == 1000000, "small modulus 2048 MiB hits hard cap");
    // Tiny memory floors at 100.
    const auto tiny_cap = memory_linked_b2_ratio_cap(1, 2000000, 1000000);
    require(tiny_cap == 100, "tiny memory floors at 100");
}

void test_cold_guard() {
    using namespace ecm_stage2::cpu_auto;
    require(cold_extrapolation_guard(44000000, 440000000000ull, false) == 1.0, "ratio 10000 has guard 1.0");
    require(cold_extrapolation_guard(44000000, 4400000000000ull, true) == 1.0, "empirical always has guard 1.0");
    const double g100k = cold_extrapolation_guard(44000000, 4400000000000ull, false);
    require(std::abs(g100k - 1.15) < 1e-9, "ratio 100000 has guard 1.15");
    const double g1m = cold_extrapolation_guard(44000000, 44000000000000ull, false);
    require(std::abs(g1m - 1.30) < 1e-9, "ratio 1000000 has guard 1.30");
    const double g_huge = cold_extrapolation_guard(1000, 1000000000000ull, false);
    require(std::abs(g_huge - 1.50) < 1e-9, "huge ratio caps guard at 1.50");
}

void test_gwnum_stage1_ref() {
    using namespace ecm_stage2::cpu_auto;
    // M12409, B1=44M, 1 thread, serial_mul=3e-6s -> ~1448.7s
    const double s1 = gwnum_edwards_stage1_seconds(44000000, 3e-6, 3.2e-6, 1);
    require(s1 > 1400.0 && s1 < 1500.0, "1-thread M12409 gwnum reference ~1450s");
    // 4 threads with stream_mul = 0.8e-6s -> uses stream_mul (~386s)
    const double s4 = gwnum_edwards_stage1_seconds(44000000, 3e-6, 0.8e-6, 4);
    require(s4 > 370.0 && s4 < 400.0, "4-thread gwnum reference uses stream_mul");
}

void test_knee_point() {
    using namespace ecm_stage2::cpu_auto;
    struct Item { uint64_t b2; double et; };
    std::vector<Item> flat = {
        {1000000, 105.0},
        {5000000, 101.8}, // within 2% of 100.0 -> should be picked!
        {10000000, 100.5},
        {20000000, 100.0},
    };
    const size_t idx = select_knee_index(
        flat, [](const Item& x) { return x.b2; }, [](const Item& x) { return x.et; });
    require(idx == 1, "knee point selects smallest B2 within 2% ET");

    std::vector<Item> steep = {
        {1000000, 130.0},
        {5000000, 105.0},
        {10000000, 100.0},
    };
    const size_t idx2 = select_knee_index(
        steep, [](const Item& x) { return x.b2; }, [](const Item& x) { return x.et; });
    require(idx2 == 2, "steep curve keeps minimum ET");
}

void test_cpu_stage1_runtime_roundtrip() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "ecm_cpu_stage1_runtime_test";
    fs::create_directories(dir);
    const fs::path tune = dir / "tune.toml";
    {
        std::ofstream out(tune, std::ios::binary);
        out << "[cpu_gwnum_fft]\nformat = 1\n# foreign section preserved\n";
    }

    ecm_cpu_stage1_runtime::Row r1;
    r1.cpu = "12th Gen Intel(R) Core(TM) i7   ";
    r1.impl = "simd_ibdwt";
    r1.isa = "AVX2";
    r1.curve = "edwards";
    r1.fft_length = 768;
    r1.fft_shape = "3x256";
    r1.min_exp = 11500;
    r1.max_exp = 13500;
    r1.reference_bits = 12000;
    r1.arithmetic_bits = 12409;
    r1.b1 = 44000000;
    r1.threads = 1;
    r1.lanes = 4;
    r1.seconds_per_curve = 1600.0;
    r1.curves = 4;
    ecm_cpu_stage1_runtime::record(tune, r1);

    // Record second batch of same FFT bucket at a DIFFERENT exponent & B1 -> must merge into 1 row!
    r1.reference_bits = 12500;
    r1.arithmetic_bits = 12829;
    r1.b1 = 11000000;
    r1.seconds_per_curve = 425.0; // ~1700s equivalent at B1=44M
    ecm_cpu_stage1_runtime::record(tune, r1);

    const auto bytes = ecm_io::read_tune_file(tune).value_or("");
    require(bytes.find("# foreign section preserved") != std::string::npos, "foreign section preserved");
    require(bytes.find("[cpu_stage1_runtime]") != std::string::npos, "cpu_stage1_runtime section written");
    require(bytes.find("format = 2") != std::string::npos, "cpu_stage1_runtime writes format = 2");
    require(bytes.find("cpu = \"12th Gen Intel(R) Core(TM) i7\"") != std::string::npos, "trimmed section cpu");
    require(bytes.find("\"min_exp\"") < bytes.find("\"fft_length\"") &&
            bytes.find("\"fft_length\"") < bytes.find("\"steps_per_sec\"") &&
            bytes.find("\"steps_per_sec\"") < bytes.find("\"threads\"") &&
            bytes.find("\"threads\"") < bytes.find("\"last_b1\""),
            "format 2 column ordering matches [ntt] grouping");

    const auto parsed = ecm_cpu_stage1_runtime::parse_profile(bytes);
    require(parsed.rows.size() == 1 && parsed.rows[0].curves == 8 &&
            parsed.rows[0].tested_min == 12409 && parsed.rows[0].tested_max == 12829,
            "different exponents and B1 values in same FFT bucket merge into 1 row");

    // Portable tune parser must preserve [cpu_stage1_runtime] without throwing.
    const auto portable = ecm_stage2::tune::portable::Profile::parse(bytes, true, tune);
    require(portable.cpu_stage2_tables.find("[cpu_stage1_runtime]") != std::string::npos,
            "portable tune parser retains cpu_stage1_runtime");

    // Exact FFT range lookup at another exponent (12959) and B1=44M -> reuses merged bucket!
    const auto exact = ecm_cpu_stage1_runtime::estimate_seconds(
        bytes, "12th Gen Intel(R) Core(TM) i7", "edwards", 12900, 12959, 44000000, 768);
    require(exact.seconds > 1600.0 && exact.seconds < 1700.0 && exact.curves == 8 && exact.threads == 1,
            "merged FFT bucket lookup returns robust seconds and stage1 threads");

    // Cross-B1 projection (B1 = 11M -> ~1/4 of 44M)
    const auto scaled_b1 = ecm_cpu_stage1_runtime::estimate_seconds(
        bytes, "12th Gen Intel(R) Core(TM) i7", "edwards", 12000, 12409, 11000000, 768);
    require(scaled_b1.seconds > 400.0 && scaled_b1.seconds < 430.0,
            "cross-B1 projection scales linearly via steps_per_sec");

    // Backward compatibility: parse legacy format = 1 table with trailing spaces in CPU name.
    const std::string legacy_v1 =
        "[cpu_stage1_runtime]\nformat = 1\nmatrix = [\n"
        "  [\"cpu\", \"impl\", \"curve\", \"reference_bits\", \"arithmetic_bits\", \"b1\", \"threads\", \"lanes\", \"seconds_per_curve\", \"curves\", \"updated_at\"],\n"
        "  [\"AMD EPYC 7R32 48-Core Processor                \", \"simd_ibdwt\", \"edwards\", 12543, 12829, 44000000, 1, 4, 736.16, 100, \"2026-12-28T19:57:18Z\"],\n"
        "]\n";
    const auto v1_est = ecm_cpu_stage1_runtime::estimate_seconds(
        legacy_v1, "AMD EPYC 7R32 48-Core Processor", "edwards", 12543, 12829, 44000000);
    require(v1_est.exact && std::abs(v1_est.seconds - 736.16) < 0.05 && v1_est.threads == 1,
            "legacy format 1 compatibility with trimmed CPU name");

    // Non-Mersenne target (exponent=0) must NOT reuse FFT/IBDWT row.
    const auto non_mersenne = ecm_cpu_stage1_runtime::estimate_seconds(
        bytes, "12th Gen Intel(R) Core(TM) i7", "edwards", 12000, 0, 44000000);
    require(non_mersenne.seconds == 0.0, "non-Mersenne does not reuse simd_ibdwt row");

    // Wrong CPU must not match.
    const auto wrong_cpu = ecm_cpu_stage1_runtime::estimate_seconds(
        bytes, "AMD Ryzen 9", "edwards", 12000, 12409, 44000000);
    require(wrong_cpu.seconds == 0.0, "wrong CPU does not match");

    fs::remove_all(dir);
}

} // namespace

int main() {
    test_memory_cap();
    test_cold_guard();
    test_gwnum_stage1_ref();
    test_knee_point();
    test_cpu_stage1_runtime_roundtrip();
    std::printf("ALL cpu_auto_b2_policy_test PASSED\n");
    return 0;
}
