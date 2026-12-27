#include "ecm/stage1/selection.h"
#include "ecm/stage1/ntt_options.h"
#include "../../cpu/arithmetic/scalar/modular_mpn_limits.h"
#include "ecm/application/configuration/bit_width_policy.h"
#include <utility>

namespace ecm_stage1 {

std::string lower_ascii(std::string_view value) {
    std::string out(value);
    for (char &ch : out) {
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
    }
    return out;
}

bool parse_curve_model(std::string_view value, CurveModel &out) {
    const std::string v = lower_ascii(value);
    if (v == "mont") out = CurveModel::Montgomery;
    else if (v == "ed") out = CurveModel::Edwards;
    else return false;
    return true;
}

bool parse_execution_target(std::string_view value, ExecutionTarget &out) {
    const std::string v = lower_ascii(value);
    if (v == "cpu") out = ExecutionTarget::Cpu;
    else if (v == "gpu") out = ExecutionTarget::Gpu;
    else if (v == "npu") out = ExecutionTarget::Npu;
    else return false;
    return true;
}

bool parse_cpu_implementation(std::string_view value, CpuImplementation &out) {
    const std::string v = lower_ascii(value);
    if (v == "auto") out = CpuImplementation::Auto;
    else if (v == "simd") out = CpuImplementation::IfmaSimd;
    else if (v == "scalar") out = CpuImplementation::GmpScalar;
    else if (v == "gwnum") out = CpuImplementation::Gwnum;
    else if (v == "simd_ibdwt") out = CpuImplementation::SimdIbdwt;
    else return false;
    return true;
}

using ecm_config::bit_width_policy::normalize_policy;
using ecm_config::bit_width_policy::parse_policy_ranges;

bool parse_ntt_curve_init_policy(std::string_view value, Stage1NttOptions& options) {
    const auto parse = [](std::string_view name, NttCurveInit& backend) {
        if (name == "auto") backend = NttCurveInit::Automatic;
        else if (name == "gmp") backend = NttCurveInit::Gmp;
        else if (name == "gwnum") backend = NttCurveInit::Gwnum;
        else if (name == "gpu") backend = NttCurveInit::Gpu;
        else return false;
        return true;
    };
    const auto normalized = lower_ascii(normalize_policy(value));
    NttCurveInit single = NttCurveInit::Automatic;
    std::vector<NttCurveInitRule> rules;
    if (!normalized.empty() && !parse(normalized, single) &&
        !parse_policy_ranges<NttCurveInit>(normalized, parse, rules, true))
        return false;
    options.curve_init = single;
    options.curve_init_rules = std::move(rules);
    return true;
}

bool parse_cpu_implementation_policy(std::string_view value, Selection& selection) {
    const auto normalized = normalize_policy(value);
    CpuImplementation single = CpuImplementation::Auto;
    std::vector<CpuImplementationRule> rules;
    if (!normalized.empty() && !parse_cpu_implementation(normalized, single) &&
        !parse_policy_ranges<CpuImplementation>(normalized, parse_cpu_implementation, rules))
        return false;
    selection.cpu_implementation = single;
    selection.cpu_implementation_rules = std::move(rules);
    return true;
}

namespace {

constexpr std::size_t kIbdwtAutoMinBitsWithIfma = 768;
constexpr std::size_t kGwnumAutoMinBitsAvx = 1792;
constexpr std::size_t kGwnumAutoMinBitsSse2MontMers = 2048;
constexpr std::size_t kGwnumAutoMinBitsSse2EdMers = 2560;
constexpr std::size_t kGwnumAutoMinBitsSse2MontGeneral = 3072;
constexpr std::size_t kGwnumAutoMinBitsSse2EdGeneral = 3584;
constexpr std::size_t kIfmaAutoMaxBitsMontMersWithGwnum = 3584;
constexpr std::size_t kIfmaAutoMaxBitsGeneralWithGwnum = 5120;
constexpr std::size_t kMaxGwnumBits = (INT32_MAX / 32) * 32u;

std::optional<CpuImplementation> resolve_implementation(
    CpuImplementation requested, const Selection& selection, std::size_t modulus_bits,
    std::uint32_t curves, const CpuImplementationCapabilities& capability) {
    const CurveModel curve = selection.curve;
    const bool wide = modulus_bits > ecm_cpu::gmp_fixed_width_bits;
    if (requested == CpuImplementation::Gwnum)
        return CpuImplementation::Gwnum;
    if (requested == CpuImplementation::SimdIbdwt)
        return CpuImplementation::SimdIbdwt;
    if (requested == CpuImplementation::GmpScalar) {
        if (wide && curve == CurveModel::Montgomery)
            return std::nullopt;
        return CpuImplementation::GmpScalar;
    }
    if (requested == CpuImplementation::IfmaSimd) {
        return capability.has_ifma ? std::optional<CpuImplementation>(CpuImplementation::IfmaSimd)
                                   : std::nullopt;
    }

    // Explicit SIMD-only modes (PRAC or forced reduction) require IfmaSimd.
    if (selection.simd_reduction != SimdReduction::Auto ||
        (curve == CurveModel::Montgomery &&
         selection.cpu_montgomery_chain == CpuMontgomeryChain::Prac)) {
        return capability.has_ifma ? std::optional<CpuImplementation>(CpuImplementation::IfmaSimd)
                                   : std::nullopt;
    }

    // Probe optional GWNUM lazily so narrow workloads never touch gwnum.dll.
    int gwnum_cached = -1;
    auto gwnum_usable = [&]() -> bool {
        if (gwnum_cached < 0) {
            gwnum_cached = (capability.odd_modulus && modulus_bits <= kMaxGwnumBits &&
                            capability.gwnum && capability.gwnum() == nullptr)
                               ? 1
                               : 0;
        }
        return gwnum_cached == 1;
    };

    const bool has_avx_or_better = capability.has_ifma || capability.has_ibdwt_isa;

    if (curve == CurveModel::Edwards) {
        const bool ibdwt_eligible =
            capability.has_ibdwt_isa && capability.ibdwt_mersenne_bits != 0;
        if (ibdwt_eligible) {
            // Below 768 bits on IFMA CPUs, IFMA Mersenne-fold beats SimdIbdwt by 1.2x-2.0x.
            if (capability.has_ifma && modulus_bits < kIbdwtAutoMinBitsWithIfma) {
                return curves >= 3u ? CpuImplementation::IfmaSimd : CpuImplementation::GmpScalar;
            }
            const std::uint32_t lanes = capability.ibdwt_lanes ? capability.ibdwt_lanes : 8u;
            if (modulus_bits >= kGwnumAutoMinBitsAvx && gwnum_usable()) {
                // Compare padded SIMD-IBDWT batch time against single-curve GWNUM.
                const std::uint32_t min_ibdwt_curves =
                    modulus_bits < 4096u ? 3u : (lanes >= 8u ? 6u : 4u);
                return curves >= min_ibdwt_curves ? CpuImplementation::SimdIbdwt
                                                  : CpuImplementation::Gwnum;
            }
            if (wide) {
                return CpuImplementation::SimdIbdwt;
            }
            const std::uint32_t min_ibdwt_curves = modulus_bits >= 2048u ? 2u : 3u;
            return curves >= min_ibdwt_curves ? CpuImplementation::SimdIbdwt
                                              : CpuImplementation::GmpScalar;
        }

        // General odd Edwards, Mersenne > 65536 bits, or SSE2-only CPUs.
        const std::size_t gwnum_min_bits =
            has_avx_or_better
                ? kGwnumAutoMinBitsAvx
                : (capability.mersenne_fold ? kGwnumAutoMinBitsSse2EdMers
                                            : kGwnumAutoMinBitsSse2EdGeneral);
        const bool prefer_gwnum = modulus_bits >= gwnum_min_bits && gwnum_usable();
        if (capability.has_ifma) {
            if (prefer_gwnum) {
                // Above 5120 bits, GWNUM beats IFMA CIOS at every curve count.
                if (modulus_bits >= kIfmaAutoMaxBitsGeneralWithGwnum) {
                    return CpuImplementation::Gwnum;
                }
                return curves >= 4u ? CpuImplementation::IfmaSimd : CpuImplementation::Gwnum;
            }
            if (wide) {
                return CpuImplementation::IfmaSimd;
            }
            return curves >= 3u ? CpuImplementation::IfmaSimd : CpuImplementation::GmpScalar;
        }
        if (prefer_gwnum) {
            return CpuImplementation::Gwnum;
        }
        return wide ? std::nullopt : std::optional<CpuImplementation>(CpuImplementation::GmpScalar);
    }

    // Montgomery curve (PARAM0).
    const std::size_t gwnum_min_bits =
        has_avx_or_better
            ? kGwnumAutoMinBitsAvx
            : (capability.mersenne_fold ? kGwnumAutoMinBitsSse2MontMers
                                        : kGwnumAutoMinBitsSse2MontGeneral);
    const bool prefer_gwnum = modulus_bits >= gwnum_min_bits && gwnum_usable();
    if (capability.has_ifma) {
        if (prefer_gwnum) {
            const std::size_t ifma_max_bits =
                capability.mersenne_fold ? kIfmaAutoMaxBitsMontMersWithGwnum
                                         : kIfmaAutoMaxBitsGeneralWithGwnum;
            if (modulus_bits >= ifma_max_bits) {
                return CpuImplementation::Gwnum;
            }
            return curves >= 4u ? CpuImplementation::IfmaSimd : CpuImplementation::Gwnum;
        }
        if (wide) {
            return CpuImplementation::IfmaSimd;
        }
        return curves >= 3u ? CpuImplementation::IfmaSimd : CpuImplementation::GmpScalar;
    }
    if (prefer_gwnum) {
        return CpuImplementation::Gwnum;
    }
    return wide ? std::nullopt : std::optional<CpuImplementation>(CpuImplementation::GmpScalar);
}

const char* implementation_name(CpuImplementation implementation) {
    switch (implementation) {
    case CpuImplementation::Auto: return "auto";
    case CpuImplementation::IfmaSimd: return "simd";
    case CpuImplementation::GmpScalar: return "scalar";
    case CpuImplementation::Gwnum: return "gwnum";
    case CpuImplementation::SimdIbdwt: return "simd_ibdwt";
    }
    return "unknown";
}

const char* unavailable_reason(const Selection& selection, CpuImplementation implementation,
                               std::size_t modulus_bits, const CpuImplementationCapabilities& capability) {
    if (selection.cpu_montgomery_chain == CpuMontgomeryChain::Prac &&
        (selection.curve != CurveModel::Montgomery || implementation != CpuImplementation::IfmaSimd ||
         !capability.prac_bound))
        return "PRAC requires Montgomery SIMD and B1 in 2..4294967295";
    if (selection.simd_reduction != SimdReduction::Auto && implementation != CpuImplementation::IfmaSimd)
        return "explicit reduction requires SIMD";
    if (implementation == CpuImplementation::GmpScalar && !capability.odd_modulus &&
        (selection.curve == CurveModel::Montgomery || modulus_bits <= ecm_cpu::gmp_fixed_width_bits))
        return "fixed-width scalar arithmetic requires an odd modulus greater than one";
    if (implementation == CpuImplementation::IfmaSimd) {
        if (!capability.odd_modulus) return "SIMD requires an odd modulus greater than one";
        if (selection.simd_reduction == SimdReduction::MersenneFold && !capability.mersenne_fold)
            return "mersenne-fold requires a full Mersenne modulus of at least 64 bits";
    }
    if (implementation == CpuImplementation::Gwnum) {
        if (!capability.odd_modulus) return "GWNUM requires an odd modulus greater than one";
        if (modulus_bits > (INT32_MAX / 32) * 32u) return "GWNUM exceeds its supported modulus width";
        return capability.gwnum ? capability.gwnum() : "GWNUM requires a compatible DLL";
    }
    if (implementation == CpuImplementation::SimdIbdwt) {
        if (selection.curve != CurveModel::Edwards) return "simd_ibdwt currently supports Edwards only";
        if (!capability.has_ibdwt_isa) return "simd_ibdwt requires AVX2+FMA or AVX-512F/DQ";
        if (capability.ibdwt_mersenne_bits == 0)
            return "simd_ibdwt requires a full Mersenne modulus or verified Mersenne cofactor (13..65536 bits)";
    }
    return nullptr;
}

} // namespace

std::optional<CpuImplementation> resolve_cpu_implementation(
    const Selection& selection, std::size_t modulus_bits, std::uint32_t curves, bool has_ifma) {
    CpuImplementationCapabilities capability{};
    capability.has_ifma = has_ifma;
    return resolve_implementation(selection.cpu_implementation, selection, modulus_bits, curves, capability);
}

std::optional<CpuImplementation> resolve_cpu_implementation(
    const Selection& selection, std::size_t modulus_bits, std::uint32_t curves,
    const CpuImplementationCapabilities& capability) {
    return resolve_implementation(selection.cpu_implementation, selection, modulus_bits, curves, capability);
}

std::optional<CpuImplementation> resolve_cpu_implementation_policy(
    const Selection& selection, std::size_t modulus_bits, std::uint32_t curves,
    const CpuImplementationCapabilities& capability, std::string& decisions) {
    decisions.clear();
    for (const auto& rule : selection.cpu_implementation_rules) {
        if (!decisions.empty()) decisions += "; ";
        decisions += std::string(implementation_name(rule.implementation)) + '[' +
                     std::to_string(rule.first_bit) + ':';
        if (rule.end_bit) decisions += std::to_string(*rule.end_bit);
        decisions += "] ";
        if (modulus_bits < rule.first_bit || (rule.end_bit && modulus_bits >= *rule.end_bit)) {
            decisions += "outside range";
            continue;
        }
        const auto implementation = resolve_implementation(rule.implementation, selection,
                                                           modulus_bits, curves, capability);
        if (!implementation) {
            if (rule.implementation == CpuImplementation::GmpScalar)
                decisions += "scalar Montgomery exceeds its supported modulus width";
            else
                decisions += "requires AVX512-F/DQ/IFMA";
            continue;
        }
        if (const char* error = unavailable_reason(selection, *implementation, modulus_bits, capability)) {
            decisions += error;
            continue;
        }
        decisions += std::string("selected ") + implementation_name(*implementation);
        return implementation;
    }
    return std::nullopt;
}

bool parse_simd_reduction(std::string_view value, SimdReduction &out) {
    const std::string v = lower_ascii(value);
    if (v == "auto") out = SimdReduction::Auto;
    else if (v == "mersenne-fold")
        out = SimdReduction::MersenneFold;
    else if (v == "montgomery")
        out = SimdReduction::Montgomery;
    else return false;
    return true;
}

bool parse_cpu_montgomery_chain(std::string_view value, CpuMontgomeryChain& out) {
    const auto mode = lower_ascii(value);
    if (mode == "ladder") out = CpuMontgomeryChain::Ladder;
    else if (mode == "prac") out = CpuMontgomeryChain::Prac;
    else return false;
    return true;
}

bool parse_gpu_algorithm(std::string_view value, GpuAlgorithm& out) {
    const auto v = lower_ascii(value);
    if (v == "1" || v == "+1" || v == "cgbn") out = GpuAlgorithm::Cgbn;
    else if (v == "2" || v == "+2" || v == "ntt") out = GpuAlgorithm::Ntt;
    else if (v == "3" || v == "+3" || v == "thread") out = GpuAlgorithm::Thread;
    else if (v == "4" || v == "+4" || v == "param3") out = GpuAlgorithm::Param3;
    else return false;
    return true;
}

bool parse_gpu_algorithm_policy(std::string_view value, Selection& selection) {
    const auto normalized = normalize_policy(value);
    GpuAlgorithm single = GpuAlgorithm::Cgbn;
    std::vector<GpuAlgorithmRule> rules;
    if (!parse_gpu_algorithm(normalized, single) &&
        !parse_policy_ranges<GpuAlgorithm>(normalized, parse_gpu_algorithm, rules))
        return false;
    selection.gpu_algorithm = single;
    selection.gpu_algorithm_rules = std::move(rules);
    return true;
}

const char* gpu_algorithm_name(GpuAlgorithm algorithm) {
    switch (algorithm) {
    case GpuAlgorithm::Cgbn: return "cgbn";
    case GpuAlgorithm::Ntt: return "ntt";
    case GpuAlgorithm::Thread: return "thread";
    case GpuAlgorithm::Param3: return "param3";
    }
    return "unknown";
}

bool parse_scalar_construction(std::string_view value, ScalarConstruction &out) {
    const std::string v = lower_ascii(value);
    if (v == "1") out = ScalarConstruction::PrimePowerLcm;
    else if (v == "12")
        out = ScalarConstruction::PrimePowerLcmTimes12;
    else return false;
    return true;
}

bool valid_route(const Selection &selection, bool gpu_edwards) {
    if (selection.target == ExecutionTarget::Npu)
        return selection.curve == CurveModel::Montgomery && selection.gpu_param == 3;
    return selection.target != ExecutionTarget::Gpu ||
           selection.curve == CurveModel::Montgomery || gpu_edwards;
}

bool valid_gpu_param(int value) { return value == 0 || value == 2 || value == 3; }

// -sigma i:s selects i unless --gpu-param explicitly selects another value.
bool resolve_gpu_param(int configured, bool explicit_param, int sigma_claim,
                              int &resolved) {
    if (!valid_gpu_param(configured) ||
        (sigma_claim >= 0 && !valid_gpu_param(sigma_claim))) return false;
    if (sigma_claim >= 0 && explicit_param && sigma_claim != configured) return false;
    resolved = sigma_claim >= 0 ? sigma_claim : configured;
    return true;
}

const char *curve_model_name(CurveModel curve) {
    return curve == CurveModel::Edwards ? "ed" : "mont";
}

const char *execution_target_name(ExecutionTarget target) {
    if (target == ExecutionTarget::Npu) return "npu";
    return target == ExecutionTarget::Gpu ? "gpu" : "cpu";
}

} // namespace ecm_stage1
