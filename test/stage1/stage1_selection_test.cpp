#include "ecm/stage1/selection.h"

#include <cstdlib>
#include <iostream>

static void require(bool condition, const char *message) {
    if (!condition) {
        std::cerr << message << '\n';
        std::exit(1);
    }
}

int main() {
    using namespace ecm_stage1;
    Selection selection;
    require(parse_curve_model("ED", selection.curve) &&
            selection.curve == CurveModel::Edwards, "Edwards curve model must parse");
    require(parse_execution_target("cpu", selection.target) &&
            selection.target == ExecutionTarget::Cpu, "CPU target must parse");
    require(parse_curve_model("mont", selection.curve) &&
            selection.curve == CurveModel::Montgomery, "Montgomery curve model must parse");
    require(parse_execution_target("gpu", selection.target) &&
            selection.target == ExecutionTarget::Gpu, "GPU target must parse");
    require(!parse_curve_model("gpu", selection.curve) &&
            !parse_execution_target("ed", selection.target) &&
            !parse_curve_model("montgomery", selection.curve) &&
            !parse_curve_model("", selection.curve),
            "curve model and execution target must not accept mixed or empty values");
    selection.curve = CurveModel::Edwards;
    require(!valid_route(selection), "GPU Edwards must be rejected before execution");
    require(valid_route(selection,true), "CUDA Edwards capability must enable the route");
    selection.target = ExecutionTarget::Cpu;
    require(valid_route(selection), "CPU Edwards must remain available");
    require(static_cast<int>(CpuImplementation::Auto) == 0 &&
            static_cast<int>(SimdReduction::Auto) == 0,
            "all automatic selection enums must use zero");

    CpuImplementation cpu = CpuImplementation::Auto;
    SimdReduction reduction = SimdReduction::Auto;
    CpuMontgomeryChain chain = CpuMontgomeryChain::Ladder;
    ScalarConstruction scalar = ScalarConstruction::PrimePowerLcm;
    require(parse_cpu_implementation("scalar", cpu) && cpu == CpuImplementation::GmpScalar,
            "CPU implementation must parse");
    require(parse_cpu_implementation("GWNUM", cpu) && cpu == CpuImplementation::Gwnum,
            "GWNUM implementation must parse case-insensitively");
    require(parse_simd_reduction("mersenne-fold", reduction) && reduction == SimdReduction::MersenneFold,
            "SIMD reduction must parse");
    require(parse_cpu_montgomery_chain("PRAC", chain) && chain == CpuMontgomeryChain::Prac &&
            parse_cpu_montgomery_chain("ladder", chain) && chain == CpuMontgomeryChain::Ladder &&
            !parse_cpu_montgomery_chain("unknown", chain), "CPU Montgomery chain selection must parse");
    require(parse_scalar_construction("1", scalar) &&
            scalar == ScalarConstruction::PrimePowerLcm, "scalar construction must parse");
    require(parse_scalar_construction("12", scalar) &&
            scalar == ScalarConstruction::PrimePowerLcmTimes12,
            "times12 scalar construction must parse");
    require(!parse_cpu_implementation("unknown", cpu) &&
            !parse_simd_reduction("unknown", reduction) &&
            !parse_scalar_construction("unknown", scalar) &&
            !parse_cpu_implementation("gmp_scalar", cpu) &&
            !parse_scalar_construction("choose12", scalar),
            "unknown and removed option values must be rejected");

    for (const auto curve : {CurveModel::Edwards, CurveModel::Montgomery}) {
        selection.curve = curve;
        selection.cpu_implementation = CpuImplementation::Auto;
        const auto min_curves = curve == CurveModel::Edwards ? 8u : 2u;
        require(resolve_cpu_implementation(selection, 10240, min_curves - 1, true) ==
                    CpuImplementation::GmpScalar &&
                resolve_cpu_implementation(selection, 10240, min_curves, true) ==
                    CpuImplementation::IfmaSimd &&
                resolve_cpu_implementation(selection, 10240, min_curves, false) ==
                    CpuImplementation::GmpScalar,
                "narrow automatic CPU selection must preserve scalar and IFMA thresholds");
        require(resolve_cpu_implementation(selection, 10241, 1, true) ==
                    CpuImplementation::IfmaSimd &&
                !resolve_cpu_implementation(selection, 10241, 1, false) &&
                !resolve_cpu_implementation(selection, 10241, 8, false),
                "wide automatic CPU selection must require IFMA even for a single curve");
        selection.cpu_implementation = CpuImplementation::IfmaSimd;
        require(resolve_cpu_implementation(selection, 10240, 1, true) ==
                    CpuImplementation::IfmaSimd &&
                !resolve_cpu_implementation(selection, 10240, 1, false),
                "explicit SIMD must require IFMA for every batch size");
        selection.cpu_implementation = CpuImplementation::GmpScalar;
        const auto wide_scalar = resolve_cpu_implementation(selection, 10241, 1, false);
        require(resolve_cpu_implementation(selection, 10240, 8, true) ==
                    CpuImplementation::GmpScalar &&
                (curve == CurveModel::Edwards ? wide_scalar == CpuImplementation::GmpScalar
                                               : !wide_scalar),
                "only Edwards provides a wide GMP scalar implementation");
        selection.cpu_implementation = CpuImplementation::Gwnum;
        const auto gw = resolve_cpu_implementation(selection, 12511, 1, false);
        require(gw == CpuImplementation::Gwnum,
                "GWNUM must be explicit and independent of IFMA for both curve families");
    }

    selection.curve = CurveModel::Montgomery;
    require(parse_cpu_implementation_policy(
                "simd[:6144], scalar[ : 4096 ], gwnum[4096:], auto[\xEF\xBC\x9A]", selection),
            "CPU policy must accept overlapping ranges, whitespace and full-width colon");
    std::string decisions;
    CpuImplementationCapabilities caps{true, true, false, true, []() -> const char* { return nullptr; }};
    auto choose = [&](std::size_t bits) {
        return resolve_cpu_implementation_policy(selection, bits, 1, caps, decisions);
    };
    require(choose(4095) == CpuImplementation::IfmaSimd && choose(6143) == CpuImplementation::IfmaSimd &&
                choose(6144) == CpuImplementation::Gwnum,
            "policy must try SIMD first and exclude its stop boundary");
    caps.has_ifma = false;
    require(choose(4095) == CpuImplementation::GmpScalar && choose(4096) == CpuImplementation::Gwnum,
            "policy must continue past unavailable SIMD and honor the scalar stop boundary");
    caps.gwnum = []() -> const char* { return "missing test DLL"; };
    require(choose(6144) == CpuImplementation::GmpScalar && decisions.find("missing test DLL") != decisions.npos,
            "policy must continue to the explicit automatic fallback after a missing DLL");
    require(!choose(10241), "wide automatic fallback must still require IFMA");
    selection.curve = CurveModel::Edwards;
    require(choose(6144) == CpuImplementation::GmpScalar && decisions.find("missing test DLL") != decisions.npos,
            "policy must skip Edwards GWNUM if its DLL is unavailable");
    caps.gwnum = []() -> const char* { return nullptr; };
    require(choose(12511) == CpuImplementation::Gwnum, "wide Edwards GWNUM without IFMA");
    selection.curve = CurveModel::Montgomery;
    selection.simd_reduction = SimdReduction::MersenneFold;
    caps.has_ifma = true;
    require(!choose(4095) && decisions.find("full Mersenne") != decisions.npos,
            "policy must report unsatisfied explicit reduction rather than ignoring it");
    caps.mersenne_fold = true;
    require(choose(4095) == CpuImplementation::IfmaSimd, "policy must accept eligible SIMD reduction");
    selection.simd_reduction = SimdReduction::Auto;
    selection.cpu_montgomery_chain = CpuMontgomeryChain::Prac;
    caps.prac_bound = false;
    require(!choose(4095) && decisions.find("PRAC requires") != decisions.npos,
            "policy must validate the requested PRAC mode before execution");
    selection.cpu_montgomery_chain = CpuMontgomeryChain::Ladder;
    require(parse_cpu_implementation_policy("simd[:6144]", selection) && !choose(6144),
            "an exhausted rule list must fail without inventing an automatic fallback");
    for (const auto* invalid : {"simd[4096:4096]", "simd[:1]", "simd[0:]", "simd[1:2:3]",
                               "simd[],,auto[]", "simd[],", "unknown[]", "auto:[ ]",
                               "simd[18446744073709551616:]"})
        require(!parse_cpu_implementation_policy(invalid, selection), "invalid CPU range policy was accepted");
    require(parse_cpu_implementation_policy("", selection) && selection.cpu_implementation_rules.empty() &&
                selection.cpu_implementation == CpuImplementation::Auto,
            "an empty CPU implementation must restore the existing automatic mode");
    require(parse_cpu_implementation_policy("auto[]", selection) && choose(12511) == CpuImplementation::IfmaSimd,
            "empty brackets must select automatic execution at any width");

    // simd_ibdwt explicit & slice policy tests
    require(parse_cpu_implementation_policy("simd_ibdwt", selection) &&
                selection.cpu_implementation == CpuImplementation::SimdIbdwt &&
                selection.cpu_implementation_rules.empty(),
            "explicit simd_ibdwt must select SimdIbdwt");
    require(parse_cpu_implementation_policy("simd_ibdwt[:9700], gwnum[9700:], auto[]", selection) &&
                selection.cpu_implementation_rules.size() == 3 &&
                selection.cpu_implementation_rules[0].implementation == CpuImplementation::SimdIbdwt &&
                selection.cpu_implementation_rules[0].first_bit == 1 &&
                selection.cpu_implementation_rules[0].end_bit == 9700,
            "simd_ibdwt slice policy must parse bounds and preserve order");
    {
        Selection ed_sel = selection;
        ed_sel.curve = CurveModel::Edwards;
        CpuImplementationCapabilities cap_ok{true, true, true, true, []() -> const char* { return nullptr; }, true, 5003};
        std::string decisions;
        require(resolve_cpu_implementation_policy(ed_sel, 5003, 8, cap_ok, decisions) == CpuImplementation::SimdIbdwt,
                "simd_ibdwt slice must match Edwards on eligible Mersenne modulus");
        require(resolve_cpu_implementation_policy(ed_sel, 12511, 8, cap_ok, decisions) == CpuImplementation::Gwnum,
                "widths at or above stop must advance to the next slice");
        CpuImplementationCapabilities cap_non_mersenne = cap_ok;
        cap_non_mersenne.ibdwt_mersenne_bits = 0;
        require(resolve_cpu_implementation_policy(ed_sel, 5003, 8, cap_non_mersenne, decisions) == CpuImplementation::IfmaSimd,
                "non-Mersenne input must skip simd_ibdwt slice and fall through to auto[]");
        Selection mont_sel = selection;
        mont_sel.curve = CurveModel::Montgomery;
        require(resolve_cpu_implementation_policy(mont_sel, 5003, 8, cap_ok, decisions) == CpuImplementation::IfmaSimd,
                "Montgomery curve must skip simd_ibdwt slice and fall through to auto[]");
    }

    // auto default routing with SimdIbdwt capabilities (AVX-512+IFMA and AVX2-without-IFMA)
    {
        Selection auto_ed{};
        auto_ed.target = ExecutionTarget::Cpu;
        auto_ed.curve = CurveModel::Edwards;
        auto_ed.cpu_implementation = CpuImplementation::Auto;

        // AVX-512 + IFMA CPU (8-lane IBDWT)
        CpuImplementationCapabilities cap_avx512{
            true, true, true, true, []() -> const char* { return nullptr; }, true, 521, 8};
        require(resolve_cpu_implementation(auto_ed, 521, 8, cap_avx512) == CpuImplementation::IfmaSimd,
                "auto on IFMA CPU below 768 bits must keep IfmaSimd");
        cap_avx512.ibdwt_mersenne_bits = 919;
        require(resolve_cpu_implementation(auto_ed, 919, 7, cap_avx512) == CpuImplementation::GmpScalar,
                "auto below lane threshold within fixed width must keep GmpScalar");
        require(resolve_cpu_implementation(auto_ed, 919, 8, cap_avx512) == CpuImplementation::SimdIbdwt,
                "auto on IFMA CPU at >=768 bits with full batch must select SimdIbdwt");
        cap_avx512.ibdwt_mersenne_bits = 14401;
        require(resolve_cpu_implementation(auto_ed, 14401, 1, cap_avx512) == CpuImplementation::SimdIbdwt,
                "auto above 10240 bits on eligible Mersenne Edwards must select SimdIbdwt even for 1 curve");
        auto_ed.simd_reduction = SimdReduction::MersenneFold;
        cap_avx512.ibdwt_mersenne_bits = 5003;
        require(resolve_cpu_implementation(auto_ed, 5003, 8, cap_avx512) == CpuImplementation::IfmaSimd,
                "explicit SIMD reduction must bypass SimdIbdwt in auto mode");
        auto_ed.simd_reduction = SimdReduction::Auto;
        cap_avx512.ibdwt_mersenne_bits = 0;
        require(resolve_cpu_implementation(auto_ed, 5003, 8, cap_avx512) == CpuImplementation::IfmaSimd,
                "non-Mersenne auto must fall back to IfmaSimd");

        // AVX2-only CPU (no IFMA, 4-lane IBDWT)
        CpuImplementationCapabilities cap_avx2{
            false, true, false, true, []() -> const char* { return nullptr; }, true, 251, 4};
        require(resolve_cpu_implementation(auto_ed, 251, 3, cap_avx2) == CpuImplementation::GmpScalar,
                "AVX2-only auto below 4 curves within fixed width must keep GmpScalar");
        require(resolve_cpu_implementation(auto_ed, 251, 4, cap_avx2) == CpuImplementation::SimdIbdwt,
                "AVX2-only auto at >=4 curves must select SimdIbdwt even below 768 bits");
        cap_avx2.ibdwt_mersenne_bits = 14401;
        require(resolve_cpu_implementation(auto_ed, 14401, 1, cap_avx2) == CpuImplementation::SimdIbdwt,
                "AVX2-only wide Mersenne Edwards auto must select SimdIbdwt");
        cap_avx2.ibdwt_mersenne_bits = 0;
        require(!resolve_cpu_implementation(auto_ed, 14401, 4, cap_avx2),
                "AVX2-only wide non-Mersenne auto must still report unavailable");

        // Montgomery must never auto-route to SimdIbdwt
        Selection auto_mont = auto_ed;
        auto_mont.curve = CurveModel::Montgomery;
        cap_avx512.ibdwt_mersenne_bits = 5003;
        require(resolve_cpu_implementation(auto_mont, 5003, 8, cap_avx512) == CpuImplementation::IfmaSimd,
                "Montgomery auto must never select SimdIbdwt");
    }

    require(parse_gpu_algorithm_policy("NTT[ 16384: ], CgBn[:], thread[:1025]", selection) &&
                selection.gpu_algorithm_rules.size() == 3 &&
                selection.gpu_algorithm_rules[0].algorithm == GpuAlgorithm::Ntt &&
                selection.gpu_algorithm_rules[0].first_bit == 16384 &&
                !selection.gpu_algorithm_rules[0].end_bit &&
                selection.gpu_algorithm_rules[1].algorithm == GpuAlgorithm::Cgbn &&
                selection.gpu_algorithm_rules[1].first_bit == 1 &&
                !selection.gpu_algorithm_rules[1].end_bit &&
                selection.gpu_algorithm_rules[2].end_bit == 1025,
            "GPU rules must retain their order, open bounds and exclusive stop");
    for (const auto* invalid : {"", "auto[]", "ntt[0:]", "ntt[:1]", "ntt[16384:16384]",
                               "cgbn[],", "cgbn[],,ntt[]", "ntt[], cgbn"})
        require(!parse_gpu_algorithm_policy(invalid, selection), "invalid GPU policy was accepted");
    require(parse_gpu_algorithm_policy("+2", selection) &&
                selection.gpu_algorithm == GpuAlgorithm::Ntt && selection.gpu_algorithm_rules.empty(),
            "single GPU algorithm must clear a previously selected policy");

    require(parse_gpu_algorithm_policy("PARAM3[:1019], cgbn[]", selection) &&
                selection.gpu_algorithm_rules.size() == 2 &&
                selection.gpu_algorithm_rules[0].algorithm == GpuAlgorithm::Param3 &&
                selection.gpu_algorithm_rules[0].end_bit == 1019 &&
                parse_gpu_algorithm_policy("4", selection) && selection.gpu_algorithm == GpuAlgorithm::Param3 &&
                std::string(gpu_algorithm_name(selection.gpu_algorithm)) == "param3",
            "OpenCL PARAM3 policy and explicit algorithm");
    int param = -1;
    require(resolve_gpu_param(3, false, 0, param) && param == 0,
            "sigma prefix must select PARAM0");
    require(resolve_gpu_param(3, false, 2, param) && param == 2,
            "sigma prefix must select PARAM2");
    require(resolve_gpu_param(0, false, 3, param) && param == 3,
            "sigma prefix must select PARAM3");
    require(resolve_gpu_param(3, true, 3, param) && param == 3,
            "matching explicit parameter must be accepted");
    require(!resolve_gpu_param(3, true, 2, param),
            "contradictory sigma and explicit parameter must be rejected");
    require(!resolve_gpu_param(1, false, -1, param) &&
            !resolve_gpu_param(3, false, 1, param),
            "unknown parametrization must be rejected");
    return 0;
}
