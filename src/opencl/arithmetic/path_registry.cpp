#include "path_registry.h"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace {

// Keep the historical aliases (including the missing "b" through 512 bits).
#define ECM_MONT_ALIASES(side, bits)                                                  \
    static const char *const kMontAliases_##side##_unroll_##bits##b[] = {             \
        "unroll_" #bits "b", "unroll_" #bits,                                         \
        bits <= 512 ? "mont_" #side "_priv_unroll_only_" #bits                        \
                    : "mont_" #side "_priv_unroll_only_" #bits "b", nullptr};

#define ECM_ADD_SUB_ALIASES(side, prefix, bits)                                       \
    static const char *const k##side##Aliases_asm_##bits##b[] = {                      \
        "asm_" #bits "b", prefix "_asm_" #bits "b", nullptr};                         \
    static const char *const k##side##Aliases_unroll_##bits##b[] = {                   \
        "unroll_" #bits "b", prefix "_unroll_" #bits "b", nullptr};

#define ECM_ADD_SUB_WIDTH(bits)                                                       \
    ECM_ADD_SUB_ALIASES(Add, "add_mod", bits)                                         \
    ECM_ADD_SUB_ALIASES(Sub, "sub_mod", bits)
ECM_ADD_SUB_WIDTH(128)
#define ECM_WIDTH(bits, mont, add, sm)                                                \
    ECM_MONT_ALIASES(mul, bits)                                                       \
    ECM_MONT_ALIASES(sqr, bits)                                                       \
    ECM_ADD_SUB_WIDTH(bits)                                                           \
    static const char *const kSpecialMultAliases_unroll_##bits##b[] = {                \
        "unroll_" #bits "b", nullptr};
#include "widths.def"
#undef ECM_WIDTH

#define ECM_MONT_ALIAS_TABLE(side, S)                                                 \
    static const char *const kMontAliases_##side##_unroll64_4096[] = {"unroll64_4096", nullptr};  \
    static const char *const kMontAliases_##side##_fios[] = {"fios", nullptr};                    \
    static const char *const kMontAliases_##side##_fips[] = {"fips", nullptr};                    \
    static const char *const kMontAliases_##side##_fips_ptx[] = {"fips_ptx", nullptr};            \
    static const char *const kMontAliases_##side##_fips4096[] = {"fips4096", nullptr};            \
    static const char *const kMontAliases_##side##_karatsuba_2048b[] = {"karatsuba_2048b", nullptr}; \
    static const char *const kMontAliases_##side##_karatsuba_2048b_mt4[] = {"karatsuba_2048b_mt4", nullptr}; \
    static const char *const kMontAliases_##side##_fips4096_mt8[] = {"fips4096_mt8", nullptr};    \
    static const char *const kMontAliases_##side##_fips4096_mt16[] = {"fips4096_mt16", nullptr};  \
    static const char *const kMontAliases_##side##_unroll32[] = {                                 \
        "unroll32", "mont_" S "_priv_unroll32", "mont_" S "_stage1_unroll32", nullptr};           \
    static const char *const kMontAliases_##side##_priv_opt[] = {                                 \
        "priv_opt", "mont_" S "_priv_opt", "mont_" S "_stage1_priv_opt", nullptr}; \
\
    static const char *const kMontAliases_##side##_unroll_manual_192b[] = {                       \
        "unroll_manual_192b", "unroll_manual_192", "mont_" S "_priv_unroll_manual_192b", nullptr};      \
    static const char *const kMontAliases_##side##_unroll_manual_256b[] = {                       \
        "unroll_manual_256b", "unroll_manual_256", "mont_" S "_priv_unroll_manual_256b", nullptr};      \
    static const char *const kMontAliases_##side##_unroll_manual_384b[] = {                       \
        "unroll_manual_384b", "unroll_manual_384", "mont_" S "_priv_unroll_manual_384b", nullptr};      \
    static const char *const kMontAliases_##side##_unroll_manual_512b[] = {                       \
        "unroll_manual_512b", "unroll_manual_512", "mont_" S "_priv_unroll_manual_512b", nullptr};      \
    static const char *const kMontAliases_##side##_unroll_manual_768b[] = {                       \
        "unroll_manual_768b", "unroll_manual_768", "mont_" S "_priv_unroll_manual_768b", nullptr};      \
    static const char *const kMontAliases_##side##_unroll_manual_1024b[] = {                      \
        "unroll_manual_1024b", "unroll_manual_1024", "mont_" S "_priv_unroll_manual_1024b", nullptr};

ECM_MONT_ALIAS_TABLE(mul, "mul")
ECM_MONT_ALIAS_TABLE(sqr, "sqr")

// Manual straight-line variants are available by explicit request on all platforms.
#define ECM_MONT_EXTRAS(X) \
    X(unroll64_4096, unroll_4096b,  23,  96, 128, 128, OS_ANY, GPU_ANY, true, 1, 0, true)     \
    X(fios, fios,                  -1,   6,  32,  32, OS_ANY, GPU_ANY, false, 1, 0, false, true) \
    X(fips, fips,                  -1,   6,  16,  16, OS_ANY, GPU_ANY, false, 1, 0, false, true)     \
    X(fips_ptx, fips,              -1,   6,  16,  16, OS_DESKTOP, GPU_NVIDIA, false, 1, 0, false, true) \
    X(fips4096, fips_4096b,         27,  96, 128, 128, OS_ANY, GPU_ANY, true, 1, 0)     \
    X(karatsuba_2048b, karatsuba_2048b, -1,  48,  64,  64, OS_ANY, GPU_ANY, true, 1, 0)  \
    X(karatsuba_2048b_mt4, karatsuba_2048b, -1,  48,  64,  64, OS_ANY, GPU_ANY, true, 4, 320)  \
    X(fips4096_mt8, fips_4096b,     29,  96, 128, 128, OS_ANY, GPU_ANY, true, 8, 897)   \
    X(fips4096_mt16, fips_4096b,    31,  96, 128, 128, OS_ANY, GPU_ANY, true, 16, 897)  \
\
    X(unroll32, unroll_32,   -1,   0,   0,   0, OS_ANY, GPU_ANY, false, 1, 0) \
    X(priv_opt, priv_opt,   127,   0,   0,   0, OS_ANY, GPU_ANY, false, 1, 0) \
\
    X(unroll_manual_192b,   unroll_manual_192b,  -1,   0,   6,   6, OS_ANY, GPU_ANY, true, 1, 0)  \
    X(unroll_manual_256b,   unroll_manual_256b,  -1,   0,   8,   8, OS_ANY, GPU_ANY, true, 1, 0)  \
    X(unroll_manual_384b,   unroll_manual_384b,  -1,   0,  12,  12, OS_ANY, GPU_ANY, true, 1, 0)  \
    X(unroll_manual_512b,   unroll_manual_512b,  -1,   0,  16,  16, OS_ANY, GPU_ANY, true, 1, 0)  \
    X(unroll_manual_768b,   unroll_manual_768b,  -1,   0,  24,  24, OS_ANY, GPU_ANY, true, 1, 0)  \
    X(unroll_manual_1024b,  unroll_manual_1024b, -1,   0,  32,  32, OS_ANY, GPU_ANY, true, 1, 0)

#define ECM_MONT_MUL_ROW(idt, path, ...)                                                       \
    {#idt, "mont_mul_" #path, kMontAliases_mul_##idt, "mont_mul/mont_mul_" #path ".cl", __VA_ARGS__},
#define ECM_MONT_SQR_ROW(idt, path, ...)                                                       \
    {#idt, "mont_sqr_" #path, kMontAliases_sqr_##idt, "mont_mul/mont_mul_" #path ".cl", __VA_ARGS__},

constexpr EcmMontPathDescriptor kMontMulRegistry[] = {
#define ECM_WIDTH(bits, mont, add, sm) ECM_MONT_MUL_ROW(unroll_##bits##b, unroll_##bits##b, \
    mont, 0, bits/32, bits/32, OS_ANY, GPU_ANY, true, 1, 0, true, bits <= 1024)
#include "widths.def"
#undef ECM_WIDTH
    ECM_MONT_EXTRAS(ECM_MONT_MUL_ROW)
};
static const char *const kMontAliases_sqr_fios_sym[] = {"fios_sym", nullptr};
constexpr EcmMontPathDescriptor kMontSqrRegistry[] = {
    ECM_MONT_SQR_ROW(fios_sym, fios_sym, -1, 6, 24, 24, OS_ANY, GPU_ANY, false, 1, 0, false, true)
#define ECM_WIDTH(bits, mont, add, sm) ECM_MONT_SQR_ROW(unroll_##bits##b, unroll_##bits##b, \
    mont, 0, bits/32, bits/32, OS_ANY, GPU_ANY, true, 1, 0, true, bits <= 1024)
#include "widths.def"
#undef ECM_WIDTH
    ECM_MONT_EXTRAS(ECM_MONT_SQR_ROW)
};

#define ECM_ADDSUB_ROW(side, prefix, id, priority, limbs, os, gpu)                    \
    {#id, prefix "_" #id, k##side##Aliases_##id, prefix "/" prefix "_" #id ".cl",    \
     priority, 0, limbs, limbs, os, gpu},
#define ECM_ADDSUB_WIDTH(side, prefix, bits, priority)                                \
    ECM_ADDSUB_ROW(side, prefix, asm_##bits##b, priority, bits/32, OS_DESKTOP, GPU_AMD) \
    ECM_ADDSUB_ROW(side, prefix, unroll_##bits##b, priority+1, bits/32, OS_ANY, GPU_ANY)
#define ECM_FUSED_ALIASES(side, prefix)                                               \
    static const char *const k##side##Aliases_fused[] = {"fused", prefix "_fused", nullptr}; \
    static const char *const k##side##Aliases_fused_unroll[] = {"fused_unroll", prefix "_fused_unroll", nullptr};
#define ECM_FUSED_ROWS(side, prefix)                                                  \
    ECM_ADDSUB_ROW(side, prefix, fused, 1000, 0, OS_ANY, GPU_ANY)                      \
    ECM_ADDSUB_ROW(side, prefix, fused_unroll, 1001, 0, OS_ANY, GPU_ANY)
ECM_FUSED_ALIASES(Add, "add_mod")
ECM_FUSED_ALIASES(Sub, "sub_mod")
constexpr EcmAddSubPathDescriptor kAddModRegistry[] = {
    ECM_ADDSUB_WIDTH(Add, "add_mod", 128, 4)
#define ECM_WIDTH(bits, mont, add, sm) ECM_ADDSUB_WIDTH(Add, "add_mod", bits, add)
#include "widths.def"
#undef ECM_WIDTH
    ECM_FUSED_ROWS(Add, "add_mod")
};
constexpr EcmAddSubPathDescriptor kSubModRegistry[] = {
    ECM_ADDSUB_WIDTH(Sub, "sub_mod", 128, 4)
#define ECM_WIDTH(bits, mont, add, sm) ECM_ADDSUB_WIDTH(Sub, "sub_mod", bits, add)
#include "widths.def"
#undef ECM_WIDTH
    ECM_FUSED_ROWS(Sub, "sub_mod")
};

static const char *const kSpecialMultAliases_generic[] = {"generic", nullptr};
constexpr EcmSpecialMultPathDescriptor kSpecialMultRegistry[] = {
#define ECM_WIDTH(bits, mont, add, sm)                                                \
    {"unroll_" #bits "b", "special_mult_ui32_unroll_" #bits "b",                     \
     kSpecialMultAliases_unroll_##bits##b, "special_mult/special_mult_unroll_" #bits "b.cl", \
     sm, bits/32, bits/32, OS_ANY, GPU_ANY},
#include "widths.def"
#undef ECM_WIDTH
    {"generic", "special_mult_ui32_generic", kSpecialMultAliases_generic,
     "special_mult/special_mult_generic.cl", 1000, 0, 0, OS_ANY, GPU_ANY}
};

bool ecm_path_mask_fits(uint32_t required_mask, uint32_t runtime_mask) {
    if (required_mask != 0u && required_mask != OS_ANY && required_mask != GPU_ANY) {
        if ((runtime_mask & required_mask) == 0u) {
            return false;
        }
    }
    return true;
}

static constexpr const char *kEcmStage1CommonConfig = "common/stage1_config.h.cl";
static constexpr const char *kEcmStage1CommonMpPriv = "common/mp_priv.h.cl";
static constexpr const char *kEcmStage1LadderHelpers = "common/ladder_helpers.h.cl";
static constexpr const char *kEcmStage1AsmCommon = "common/asm_common.h.cl";
static constexpr const char *kEcmStage1OperatorIface = "common/operator_iface.h.cl";
static constexpr const char *kEcmStage1Coop = "ecm_stage1_coop.cl";
static constexpr const char *kEcmStage1Entry = "ecm_stage1.cl";
static constexpr const char *kEcmStage1EntryLocal = "ecm_stage1_local.cl";

std::string mont_kernel_path_local(const EcmMontPathDescriptor *desc) {
    if (desc == nullptr || desc->kernel_path == nullptr) return "";
    std::string s(desc->kernel_path);
    // kernel_path is e.g. "mont_mul/mont_mul_unroll_8192b.cl"
    // → needs to become  "mont_mul/mont_mul_unroll_8192b_local.cl"
    size_t dot = s.rfind(".cl");
    if (dot != std::string::npos) {
        s.insert(dot, "_local");
    }
    return s;
}
static constexpr const char *kMontFips4096Kernel = "mont_mul/mont_mul_fips_4096b.cl";

bool mont_kernel_path_needs_fips4096(const char *kernel_path) {
    return kernel_path != nullptr && strcmp(kernel_path, kMontFips4096Kernel) == 0;
}

bool addsub_kernel_path_needs_asm_base(const char *kernel_path) {
    return kernel_path != nullptr && strstr(kernel_path, "_asm_") != nullptr;
}

bool plan_needs_asm_common(const EcmStage1KernelBuildPlan &plan) {
    return (plan.add != nullptr && addsub_kernel_path_needs_asm_base(plan.add->kernel_path)) ||
           (plan.sub != nullptr && addsub_kernel_path_needs_asm_base(plan.sub->kernel_path));
}

int stage1_coop_wg_for_plan(const EcmStage1KernelBuildPlan &plan) {
    int coop_wg = 1;
    if (plan.mul != nullptr) {
        coop_wg = std::max(coop_wg, static_cast<int>(plan.mul->coop_work_group_size));
    }
    if (plan.sqr != nullptr) {
        coop_wg = std::max(coop_wg, static_cast<int>(plan.sqr->coop_work_group_size));
    }
    return coop_wg;
}

void append_unique_kernel_path(std::vector<std::string>& paths, const std::string& path) {
    if (!path.empty() && std::find(paths.begin(), paths.end(), path) == paths.end())
        paths.push_back(path);
}

void append_impl_macro(std::string &out, const char *name, const char *symbol) {
    out += "#define ";
    out += name;
    out += " ";
    out += symbol;
    out += "\n";
}

int addsub_id_kernel_path(const char *id) {
    if (id == nullptr) {
        return ECM_ADDSUB_PATH_FUSED_UNROLL;
    }
    static const struct {
        const char *id;
        int path;
    } kMap[] = {
        {"fused", ECM_ADDSUB_PATH_FUSED},
        {"fused_unroll", ECM_ADDSUB_PATH_FUSED_UNROLL},
        {"unroll_4096b", ECM_ADDSUB_PATH_FUSED_UNROLL_B32},
        {"asm_4096b", ECM_ADDSUB_PATH_ASM_B32},
        {"unroll_512b", ECM_ADDSUB_PATH_FUSED_UNROLL_B16},
        {"asm_512b", ECM_ADDSUB_PATH_ASM_B16},
        {"unroll_128b", ECM_ADDSUB_PATH_UNROLL_128B},
        {"asm_128b", ECM_ADDSUB_PATH_ASM_128B},
        {"unroll_192b", ECM_ADDSUB_PATH_UNROLL_192B},
        {"asm_192b", ECM_ADDSUB_PATH_ASM_192B},
        {"unroll_256b", ECM_ADDSUB_PATH_UNROLL_256B},
        {"asm_256b", ECM_ADDSUB_PATH_ASM_256B},
        {"unroll_384b", ECM_ADDSUB_PATH_UNROLL_384B},
        {"asm_384b", ECM_ADDSUB_PATH_ASM_384B},
    };
    for (const auto &entry : kMap) {
        if (strcmp(id, entry.id) == 0) {
            return entry.path;
        }
    }
    return ECM_ADDSUB_PATH_FUSED_UNROLL;
}

bool alias_matches(const char *path, const char *alias) {
    return path != nullptr && alias != nullptr && strcmp(path, alias) == 0;
}

bool aliases_contain(const char *const *aliases, const char *path) {
    if (aliases == nullptr || path == nullptr) {
        return false;
    }
    for (const char *const *p = aliases; *p != nullptr; ++p) {
        if (alias_matches(path, *p)) {
            return true;
        }
    }
    return false;
}


// -----------------------------------------------------------------------------
// Generic operator resolver (shared by mul/sqr, add/sub, special_mult).
//
// All descriptor types expose `.id`, `.aliases`, `.auto_priority`; the only
// family-specific piece is the `fits(desc, limbs, runtime_mask)` predicate, which
// is passed in. Resolution is uniform:
//
//   * "auto"/"default"/empty -> first descriptor that fits, in auto_priority order
//     (manual-only entries, auto_priority < 0, are skipped).
//   * explicit id/alias      -> first alias match that fits this platform/container;
//                               if an alias matched but none fit, fall back to the
//                               same auto best-fit (NO hardcoded per-family fallback
//                               id such as priv_opt / fused_unroll / generic).
//   * unknown alias          -> nullptr, *unknown_path = true.
//
// Registry contract: every family includes one unconstrained, auto-eligible
// catch-all (e.g. priv_opt / fused_unroll / generic) so auto best-fit always
// resolves; that contract -- not special-case code -- guarantees a fallback.
// -----------------------------------------------------------------------------
template <class D, class FitsFn>
const D *resolve_operator_path(const D *reg, size_t count, const char *path, uint32_t limbs,
                               uint32_t runtime_mask, FitsFn fits, bool *unknown_path) {
    if (unknown_path != nullptr) {
        *unknown_path = false;
    }
    auto first_fitting_by_priority = [&]() -> const D * {
        const D* best = nullptr;
        for (size_t i = 0; i < count; ++i) {
            const auto& op = reg[i];
            if (op.auto_priority >= 0 && (!best || op.auto_priority < best->auto_priority)
                && fits(&op, limbs, runtime_mask))
                best = &op;
        }
        return best;
    };

    if (opencl_ecm_path_is_auto(path)) {
        return first_fitting_by_priority();
    }
    const D *matched = nullptr;
    for (size_t i = 0; i < count; ++i) {
        if (!aliases_contain(reg[i].aliases, path)) {
            continue;
        }
        if (fits(&reg[i], limbs, runtime_mask)) {
            return &reg[i];
        }
        if (matched == nullptr) {
            matched = &reg[i];
        }
    }
    if (matched != nullptr) {
        return first_fitting_by_priority();
    }
    if (unknown_path != nullptr) {
        *unknown_path = true;
    }
    return nullptr;
}

const EcmAddSubPathDescriptor *find_addsub_by_kernel_path(const EcmAddSubPathDescriptor *registry,
                                                          size_t count, int kernel_path) {
    for (size_t i = 0; i < count; ++i) {
        if (ecm_addsub_descriptor_kernel_path(&registry[i]) == kernel_path) {
            return &registry[i];
        }
    }
    return nullptr;
}

void append_define(std::string &opts, const char *macro, int value) {
    if (macro == nullptr || macro[0] == '\0') {
        return;
    }
    opts += " -D";
    opts += macro;
    opts += '=';
    opts += std::to_string(value);
}

int mont_kernel_path_for_plan(const EcmMontPathDescriptor *desc, uint32_t plan_limbs) {
    if (desc == nullptr || !desc->fixed_width) {
        return 0;
    }
    const uint32_t operator_limbs = ecm_mont_operator_limbs(desc);
    if (operator_limbs == 0u || plan_limbs != operator_limbs) {
        return 0;
    }
    return ecm_coop_kernel_path_from_desc(desc);
}

} // namespace

bool ecm_path_limbs_fits(uint32_t min_limbs, uint32_t max_limbs, uint32_t limbs) {
    if (min_limbs > 0 && limbs < min_limbs) {
        return false;
    }
    if (max_limbs == 0) {
        return true;
    }
    return limbs <= max_limbs;
}

uint32_t ecm_path_host_os_mask() {
#if defined(_WIN32)
    return OS_WINDOWS;
#elif defined(__ANDROID__)
    return OS_ANDROID;
#elif defined(__APPLE__)
    return OS_MACOS;
#elif defined(__linux__)
    return OS_LINUX;
#else
    return OS_ANY;
#endif
}

uint32_t ecm_path_gpu_vendor_from_cl_vendor_string(const char *vendor_lower) {
    if (vendor_lower == nullptr || vendor_lower[0] == '\0') {
        return 0;
    }
    if (std::strstr(vendor_lower, "advanced micro devices") != nullptr ||
        std::strstr(vendor_lower, "amd") != nullptr) {
        return GPU_AMD;
    }
    if (std::strstr(vendor_lower, "nvidia") != nullptr) {
        return GPU_NVIDIA;
    }
    if (std::strstr(vendor_lower, "intel") != nullptr) {
        return GPU_INTEL;
    }
    if (std::strstr(vendor_lower, "qualcomm") != nullptr) {
        return GPU_QUALCOMM;
    }
    if (std::strstr(vendor_lower, "huawei") != nullptr ||
        std::strstr(vendor_lower, "hisilicon") != nullptr) {
        return GPU_HUAWEI;
    }
    if (std::strstr(vendor_lower, "apple") != nullptr) {
        return GPU_APPLE;
    }
    return 0;
}

uint32_t ecm_mont_operator_limbs(const EcmMontPathDescriptor *desc) {
    if (desc == nullptr || !desc->fixed_width || desc->max_limbs == 0) {
        return 0;
    }
    return desc->max_limbs;
}

bool ecm_mont_path_fits(const EcmMontPathDescriptor *desc, uint32_t limbs, uint32_t runtime_mask) {
    if (desc == nullptr) {
        return false;
    }
    // Fixed-width operators must declare their exact container size.
    assert(!desc->fixed_width || desc->max_container_limbs > 0);
    if (!ecm_path_limbs_fits(desc->min_limbs, desc->max_limbs, limbs)) {
        return false;
    }
    if (!ecm_path_mask_fits(desc->os_mask, runtime_mask & OS_ANY)) {
        return false;
    }
    if (!ecm_path_mask_fits(desc->gpu_vendor_mask, runtime_mask & GPU_ANY)) {
        return false;
    }
    // max_container_limbs check
    if (desc->max_container_limbs == 0) {
        return true;
    }
    if (desc->fixed_width && desc->max_limbs > 0) {
        return limbs >= desc->max_limbs;
    }
    return limbs <= desc->max_container_limbs;
}

bool ecm_addsub_path_fits(const EcmAddSubPathDescriptor *desc, uint32_t limbs, uint32_t runtime_mask) {
    if (desc == nullptr) {
        return false;
    }
    if (!ecm_path_limbs_fits(desc->min_limbs, desc->max_limbs, limbs)) {
        return false;
    }
    if (desc->max_container_limbs > 0 && limbs > desc->max_container_limbs) {
        return false;
    }
    if (!ecm_path_mask_fits(desc->os_mask, runtime_mask & OS_ANY)) {
        return false;
    }
    if (!ecm_path_mask_fits(desc->gpu_vendor_mask, runtime_mask & GPU_ANY)) {
        return false;
    }
    return true;
}

bool ecm_special_mult_path_fits(const EcmSpecialMultPathDescriptor *desc, uint32_t limbs,
                                    uint32_t runtime_mask) {
    if (desc == nullptr) {
        return false;
    }
    if (!ecm_path_limbs_fits(desc->min_limbs, desc->max_limbs, limbs)) {
        return false;
    }
    if (!ecm_path_mask_fits(desc->os_mask, runtime_mask & OS_ANY)) {
        return false;
    }
    if (!ecm_path_mask_fits(desc->gpu_vendor_mask, runtime_mask & GPU_ANY)) {
        return false;
    }
    return true;
}

bool opencl_ecm_path_is_auto(const char *path) {
    return path == nullptr || path[0] == '\0' || strcmp(path, "auto") == 0 ||
           strcmp(path, "default") == 0;
}

int ecm_addsub_descriptor_kernel_path(const EcmAddSubPathDescriptor *desc) {
    return addsub_id_kernel_path(desc != nullptr ? desc->id : nullptr);
}

int ecm_coop_kernel_path_from_desc(const EcmMontPathDescriptor *desc) {
    if (desc == nullptr || desc->cl_name == nullptr) return 0;
    if (strstr(desc->cl_name, "fips4096_mt16"))  return EcmCoopKernelPath_FIPS4096_MT16;
    if (strstr(desc->cl_name, "fips4096_mt8"))   return EcmCoopKernelPath_FIPS4096_MT8;
    if (strstr(desc->cl_name, "fips_4096b"))     return EcmCoopKernelPath_FIPS4096;
    if (strstr(desc->cl_name, "karatsuba_2048b")) return EcmCoopKernelPath_K2048_MT4;
    return EcmCoopKernelPath_None;
}

std::vector<std::string> opencl_ecm_stage1_kernel_source_paths(
    const EcmStage1KernelBuildPlan &plan) {
    std::vector<std::string> paths;
    append_unique_kernel_path(paths, kEcmStage1CommonConfig);
    append_unique_kernel_path(paths, kEcmStage1CommonMpPriv);
    append_unique_kernel_path(paths, kEcmStage1LadderHelpers);
    if (plan_needs_asm_common(plan)) {
        append_unique_kernel_path(paths, kEcmStage1AsmCommon);
    }
    for (const auto* op : {plan.mul, plan.sqr}) {
        if (op) append_unique_kernel_path(paths, plan.local ? mont_kernel_path_local(op) : op->kernel_path);
    }
    if (plan.add != nullptr) {
        append_unique_kernel_path(paths, plan.add->kernel_path);
    }
    if (plan.sub != nullptr) {
        append_unique_kernel_path(paths, plan.sub->kernel_path);
    }
    if (plan.special_mult != nullptr && plan.special_mult->kernel_path != nullptr) {
        append_unique_kernel_path(paths, plan.special_mult->kernel_path);
    }
    if (!plan.local) {
        append_unique_kernel_path(paths, kEcmStage1OperatorIface);
        if (stage1_coop_wg_for_plan(plan) > 1) {
            append_unique_kernel_path(paths, kEcmStage1Coop);
        }
    }
    append_unique_kernel_path(paths, plan.local ? kEcmStage1EntryLocal : kEcmStage1Entry);
    return paths;
}

std::string opencl_ecm_stage1_assemble_kernel_source(
    const EcmStage1KernelBuildPlan &plan,
    const std::function<std::string(const char *rel_path)> &load_file) {
    std::string source;
    source.reserve(65536);
    if (plan.mul == nullptr || plan.sqr == nullptr || plan.add == nullptr || plan.sub == nullptr ||
        plan.special_mult == nullptr) {
        return source;
    }
    if (plan.local) {
        // Local kernel: suffix _local on mont mul/sqr cl_names and kernel paths.
        std::string mul_local(plan.mul->cl_name);
        mul_local += "_local";
        std::string sqr_local(plan.sqr->cl_name);
        sqr_local += "_local";
        append_impl_macro(source, "ECM_STAGE1_MUL_IMPL", mul_local.c_str());
        append_impl_macro(source, "ECM_STAGE1_SQR_IMPL", sqr_local.c_str());
    } else {
        append_impl_macro(source, "ECM_STAGE1_MUL_IMPL", plan.mul->cl_name);
        append_impl_macro(source, "ECM_STAGE1_SQR_IMPL", plan.sqr->cl_name);
    }
    append_impl_macro(source, "ECM_STAGE1_ADD_IMPL", plan.add->cl_name);
    append_impl_macro(source, "ECM_STAGE1_SUB_IMPL", plan.sub->cl_name);
    append_impl_macro(source, "ECM_STAGE1_SPECIAL_MULT_IMPL", plan.special_mult->cl_name);
    source += "\n";

    for (const auto& path : opencl_ecm_stage1_kernel_source_paths(plan)) {
        const std::string chunk = load_file(path.c_str());
        if (chunk.empty()) {
            return std::string();
        }
        if (!source.empty() && source.back() != '\n') {
            source += "\n";
        }
        source += chunk;
        if (chunk.back() != '\n') {
            source += "\n";
        }
    }
    return source;
}

size_t opencl_ecm_mont_mul_registry_count() {
    return sizeof(kMontMulRegistry) / sizeof(kMontMulRegistry[0]);
}

const EcmMontPathDescriptor *opencl_ecm_mont_mul_registry_entry(size_t index) {
    if (index >= opencl_ecm_mont_mul_registry_count()) {
        return nullptr;
    }
    return &kMontMulRegistry[index];
}

size_t opencl_ecm_mont_sqr_registry_count() {
    return sizeof(kMontSqrRegistry) / sizeof(kMontSqrRegistry[0]);
}

const EcmMontPathDescriptor *opencl_ecm_mont_sqr_registry_entry(size_t index) {
    if (index >= opencl_ecm_mont_sqr_registry_count()) {
        return nullptr;
    }
    return &kMontSqrRegistry[index];
}

const EcmMontPathDescriptor *opencl_ecm_resolve_mont_mul(const char *path, const EcmPathContext &ctx,
                                                         bool *unknown_path) {
    return resolve_operator_path(kMontMulRegistry, opencl_ecm_mont_mul_registry_count(), path,
                                 ctx.limbs, ctx.os_mask | ctx.gpu_vendor_mask, ecm_mont_path_fits,
                                 unknown_path);
}

const EcmMontPathDescriptor *opencl_ecm_resolve_mont_sqr(const char *path, const EcmPathContext &ctx,
                                                         bool *unknown_path) {
    return resolve_operator_path(kMontSqrRegistry, opencl_ecm_mont_sqr_registry_count(), path,
                                 ctx.limbs, ctx.os_mask | ctx.gpu_vendor_mask, ecm_mont_path_fits,
                                 unknown_path);
}

size_t opencl_ecm_addmod_registry_count() {
    return sizeof(kAddModRegistry) / sizeof(kAddModRegistry[0]);
}

const EcmAddSubPathDescriptor *opencl_ecm_addmod_registry_entry(size_t index) {
    if (index >= opencl_ecm_addmod_registry_count()) {
        return nullptr;
    }
    return &kAddModRegistry[index];
}

const EcmAddSubPathDescriptor *opencl_ecm_addmod_descriptor_by_kernel_path(int kernel_path) {
    return find_addsub_by_kernel_path(kAddModRegistry, opencl_ecm_addmod_registry_count(),
                                      kernel_path);
}

const EcmAddSubPathDescriptor *opencl_ecm_resolve_addmod_path(const char *path,
                                                              const EcmPathContext &ctx) {
    return resolve_operator_path(kAddModRegistry, opencl_ecm_addmod_registry_count(), path,
                                 ctx.limbs, ctx.os_mask | ctx.gpu_vendor_mask, ecm_addsub_path_fits,
                                 nullptr);
}

size_t opencl_ecm_submod_registry_count() {
    return sizeof(kSubModRegistry) / sizeof(kSubModRegistry[0]);
}

const EcmAddSubPathDescriptor *opencl_ecm_submod_registry_entry(size_t index) {
    if (index >= opencl_ecm_submod_registry_count()) {
        return nullptr;
    }
    return &kSubModRegistry[index];
}

const EcmAddSubPathDescriptor *opencl_ecm_submod_descriptor_by_kernel_path(int kernel_path) {
    return find_addsub_by_kernel_path(kSubModRegistry, opencl_ecm_submod_registry_count(),
                                      kernel_path);
}

const EcmAddSubPathDescriptor *opencl_ecm_resolve_submod_path(const char *path,
                                                              const EcmPathContext &ctx) {
    return resolve_operator_path(kSubModRegistry, opencl_ecm_submod_registry_count(), path,
                                 ctx.limbs, ctx.os_mask | ctx.gpu_vendor_mask, ecm_addsub_path_fits,
                                 nullptr);
}

size_t opencl_ecm_special_mult_registry_count() {
    return sizeof(kSpecialMultRegistry) / sizeof(kSpecialMultRegistry[0]);
}

const EcmSpecialMultPathDescriptor *opencl_ecm_special_mult_registry_entry(size_t index) {
    if (index >= opencl_ecm_special_mult_registry_count()) {
        return nullptr;
    }
    return &kSpecialMultRegistry[index];
}

const EcmSpecialMultPathDescriptor *opencl_ecm_resolve_special_mult(const char *path,
                                                                     const EcmPathContext &ctx) {
    return resolve_operator_path(kSpecialMultRegistry, opencl_ecm_special_mult_registry_count(),
                                 path, ctx.limbs, ctx.os_mask | ctx.gpu_vendor_mask,
                                 ecm_special_mult_path_fits, nullptr);
}

int ecm_special_mult_descriptor_kernel_path(const EcmSpecialMultPathDescriptor *desc) {
    if (desc == nullptr || desc->id == nullptr) {
        return 0;
    }
    if (strcmp(desc->id, "unroll_512b") == 0) return 1;
    if (strcmp(desc->id, "generic") == 0) return 0;
    return 0;
}

EcmStage1KernelBuildPlan opencl_ecm_stage1_make_build_plan(
    uint32_t limbs, uint32_t tpi, const EcmMontPathDescriptor *mul,
    const EcmMontPathDescriptor *sqr, const EcmAddSubPathDescriptor *add,
    const EcmAddSubPathDescriptor *sub, const EcmSpecialMultPathDescriptor *special_mult,
    int stage1_force_normalize, int add_mod_fused_unroll, bool local, int wg_size) {
    EcmStage1KernelBuildPlan plan{};
    plan.limbs = limbs;
    plan.tpi = tpi;
    plan.stage1_force_normalize = stage1_force_normalize < 0
        ? int(local || !mul || !sqr || !mul->canonical_from_2n || !sqr->canonical_from_2n)
        : stage1_force_normalize;
    plan.add_mod_fused_unroll = add_mod_fused_unroll;
    plan.mul = mul;
    plan.sqr = sqr;
    plan.add = add;
    plan.sub = sub;
    plan.special_mult = special_mult;
    plan.local = local;
    plan.wg_size = wg_size;
    return plan;
}

bool opencl_ecm_stage1_build_plan_equal(const EcmStage1KernelBuildPlan &a,
                                        const EcmStage1KernelBuildPlan &b) {
    return a.limbs == b.limbs && a.tpi == b.tpi &&
           a.stage1_force_normalize == b.stage1_force_normalize &&
           a.add_mod_fused_unroll == b.add_mod_fused_unroll && a.mul == b.mul && a.sqr == b.sqr &&
           a.add == b.add && a.sub == b.sub && a.special_mult == b.special_mult &&
           a.local == b.local && a.wg_size == b.wg_size && a.compact_cios == b.compact_cios &&
           a.wide_inputs == b.wide_inputs;
}

std::string opencl_ecm_stage1_generate_build_options(const EcmStage1KernelBuildPlan &plan) {
    std::string opts;
    opts.reserve(512);
    opts += "-DMAX_LIMBS=";
    opts += std::to_string(plan.limbs);
    opts += " -DTPI=";
    opts += std::to_string(plan.tpi);
    append_define(opts, "ECM_STAGE1_FORCE_NORMALIZE", plan.stage1_force_normalize);
    append_define(opts, "MP_ADD_MOD_FUSED_UNROLL", plan.add_mod_fused_unroll);
    append_define(opts, "ECM_STAGE1_KERNEL_REV", 14);
    append_define(opts, "MP_LIMB_BITS", 32);
    if (plan.wide_inputs) append_define(opts, "ECM_STAGE1_WIDE_INPUTS", 1);
    if (plan.compact_cios) append_define(opts, "ECM_STAGE1_COMPACT_CIOS", 1);

    if (plan.mul && strcmp(plan.mul->id, "fips_ptx") == 0) append_define(opts, "ECM_FIPS_MUL_PTX", 1);
    if (plan.sqr && strcmp(plan.sqr->id, "fips_ptx") == 0) append_define(opts, "ECM_FIPS_SQR_PTX", 1);

    append_define(opts, "ECM_STAGE1_MUL_PATH", mont_kernel_path_for_plan(plan.mul, plan.limbs));
    append_define(opts, "ECM_STAGE1_SQR_PATH", mont_kernel_path_for_plan(plan.sqr, plan.limbs));

    const int coop_wg = stage1_coop_wg_for_plan(plan);
    int coop_scratch = 0;
    uint32_t coop_container_limbs = 128u;
    if (plan.mul != nullptr && plan.mul->coop_work_group_size > 1u) {
        coop_scratch = std::max(coop_scratch, static_cast<int>(plan.mul->local_scratch_u32));
        if (plan.mul->max_container_limbs > 0u)
            coop_container_limbs = plan.mul->max_container_limbs;
    }
    if (plan.sqr != nullptr && plan.sqr->coop_work_group_size > 1u) {
        coop_scratch = std::max(coop_scratch, static_cast<int>(plan.sqr->local_scratch_u32));
        if (plan.sqr->max_container_limbs > 0u)
            coop_container_limbs = plan.sqr->max_container_limbs;
    }
    const bool has_fips4096 =
        mont_kernel_path_needs_fips4096(plan.mul != nullptr ? plan.mul->kernel_path : nullptr) ||
        mont_kernel_path_needs_fips4096(plan.sqr != nullptr ? plan.sqr->kernel_path : nullptr);
    append_define(opts, "ECM_STAGE1_COOP_WG", coop_wg);
    if (coop_wg > 1) append_define(opts, "ECM_STAGE1_USE_COOP_WG", 1);
    append_define(opts, "ECM_STAGE1_COOP_SCRATCH_U32", coop_scratch);
    append_define(opts, "ECM_COOP_CONTAINER_LIMBS", coop_container_limbs);
    append_define(opts, "ECM_STAGE1_HAS_FIPS4096", has_fips4096 ? 1 : 0);

    if (plan.local) {
        uint32_t wg = (plan.wg_size > 0) ? (uint32_t)plan.wg_size
                        : (plan.limbs <= 128u) ? 16u : 8u;
        append_define(opts, "ECM_STAGE1_WG_SIZE", static_cast<int>(wg));
    } else if (plan.wg_size > 0) {
        append_define(opts, "ECM_STAGE1_WG_SIZE", plan.wg_size);
    }

    return opts;
}

const char *opencl_ecm_special_mult_cl_name(const EcmSpecialMultPathDescriptor *desc,
                                             const char *fallback_cl_name) {
    if (desc != nullptr && desc->cl_name != nullptr) {
        return desc->cl_name;
    }
    return fallback_cl_name != nullptr ? fallback_cl_name : "special_mult_ui32_generic";
}

int opencl_ecm_parse_addsub_path(const char *path) {
    if (opencl_ecm_path_is_auto(path)) {
        return -1;
    }
    for (size_t i = 0; i < opencl_ecm_addmod_registry_count(); ++i) {
        const EcmAddSubPathDescriptor *desc = opencl_ecm_addmod_registry_entry(i);
        if (desc != nullptr && aliases_contain(desc->aliases, path)) {
            return ecm_addsub_descriptor_kernel_path(desc);
        }
    }
    for (size_t i = 0; i < opencl_ecm_submod_registry_count(); ++i) {
        const EcmAddSubPathDescriptor *desc = opencl_ecm_submod_registry_entry(i);
        if (desc != nullptr && aliases_contain(desc->aliases, path)) {
            return ecm_addsub_descriptor_kernel_path(desc);
        }
    }
    return -2;
}

const char *opencl_ecm_addsub_path_name(int path_id) {
    const EcmAddSubPathDescriptor *add_d = opencl_ecm_addmod_descriptor_by_kernel_path(path_id);
    if (add_d != nullptr && add_d->cl_name != nullptr) {
        return add_d->cl_name;
    }
    const EcmAddSubPathDescriptor *sub_d = opencl_ecm_submod_descriptor_by_kernel_path(path_id);
    if (sub_d != nullptr && sub_d->cl_name != nullptr) {
        return sub_d->cl_name;
    }
    return "unknown";
}

bool opencl_ecm_addsub_path_needs_asm_b32(int path_id) {
    const EcmAddSubPathDescriptor *add_d = opencl_ecm_addmod_descriptor_by_kernel_path(path_id);
    if (add_d != nullptr && strcmp(add_d->id, "asm_4096b") == 0) {
        return true;
    }
    const EcmAddSubPathDescriptor *sub_d = opencl_ecm_submod_descriptor_by_kernel_path(path_id);
    return sub_d != nullptr && strcmp(sub_d->id, "asm_4096b") == 0;
}

bool opencl_ecm_addsub_path_needs_asm_b16(int path_id) {
    const EcmAddSubPathDescriptor *add_d = opencl_ecm_addmod_descriptor_by_kernel_path(path_id);
    if (add_d != nullptr && strcmp(add_d->id, "asm_512b") == 0) {
        return true;
    }
    const EcmAddSubPathDescriptor *sub_d = opencl_ecm_submod_descriptor_by_kernel_path(path_id);
    return sub_d != nullptr && strcmp(sub_d->id, "asm_512b") == 0;
}

bool opencl_ecm_addsub_path_needs_addsub_bits(int path_id) {
    static const char *const kBitsIds[] = {"asm_128b", "unroll_128b", "asm_192b", "unroll_192b",
                                           "asm_256b", "unroll_256b", "asm_384b", "unroll_384b"};
    const EcmAddSubPathDescriptor *add_d = opencl_ecm_addmod_descriptor_by_kernel_path(path_id);
    const EcmAddSubPathDescriptor *sub_d = opencl_ecm_submod_descriptor_by_kernel_path(path_id);
    for (const char *bid : kBitsIds) {
        if (add_d != nullptr && add_d->id != nullptr && strcmp(add_d->id, bid) == 0) {
            return true;
        }
        if (sub_d != nullptr && sub_d->id != nullptr && strcmp(sub_d->id, bid) == 0) {
            return true;
        }
    }
    return false;
}

const EcmAddSubPathDescriptor *opencl_ecm_resolve_addsub_add_path(const char *path,
                                                                  const EcmPathContext &ctx) {
    return opencl_ecm_resolve_addmod_path(path, ctx);
}

const EcmAddSubPathDescriptor *opencl_ecm_resolve_addsub_sub_path(const char *path,
                                                                  const EcmPathContext &ctx) {
    return opencl_ecm_resolve_submod_path(path, ctx);
}

namespace {

std::string showkernel_fmt_aliases(const char *const *aliases, const char *id) {
    std::string s;
    if (aliases != nullptr) {
        for (const char *const *p = aliases; *p != nullptr; ++p) {
            if (id != nullptr && std::strcmp(*p, id) == 0) {
                continue;  // primary id is shown separately; skip it in the alias list
            }
            if (!s.empty()) {
                s += ", ";
            }
            s += *p;
        }
    }
    return s;
}

const char *showkernel_os_name(uint32_t bit) {
    switch (bit) {
    case OS_WINDOWS: return "win";
    case OS_ANDROID: return "android";
    case OS_LINUX: return "linux";
    case OS_MACOS: return "mac";
    default: return "?";
    }
}

const char *showkernel_gpu_name(uint32_t bit) {
    switch (bit) {
    case GPU_AMD: return "amd";
    case GPU_NVIDIA: return "nvidia";
    case GPU_INTEL: return "intel";
    case GPU_QUALCOMM: return "qualcomm";
    case GPU_HUAWEI: return "huawei";
    case GPU_APPLE: return "apple";
    default: return "?";
    }
}

std::string showkernel_join_bits(uint32_t mask, const char *(*nm)(uint32_t)) {
    std::string s;
    for (uint32_t b = mask; b != 0u; b &= (b - 1u)) {
        const uint32_t lb = b & (0u - b);
        if (!s.empty()) {
            s += "|";
        }
        s += nm(lb);
    }
    return s.empty() ? std::string("-") : s;
}

// Decode os/gpu whitelist masks.
std::string showkernel_platform(uint32_t os_mask, uint32_t gpu_mask) {
    std::string s = "os=";
    s += (os_mask == 0u || os_mask == OS_ANY)
            ? "any"
            : showkernel_join_bits(os_mask & OS_ANY, showkernel_os_name);
    s += " gpu=";
    s += (gpu_mask == 0u || gpu_mask == GPU_ANY)
            ? "any"
            : showkernel_join_bits(gpu_mask & GPU_ANY, showkernel_gpu_name);
    return s;
}

void showkernel_print_row(FILE *out, const char *id, const char *cl_name, const char *kernel_path,
                            const char *const *aliases, int prio, uint32_t min_limbs,
                            uint32_t max_limbs, const std::string &platform) {
    const std::string al = showkernel_fmt_aliases(aliases, id);
    fprintf(out, "  %-20s -> %s\n", id != nullptr ? id : "(null)",
            cl_name != nullptr ? cl_name : "(null)");
    fprintf(out, "      file=%s  prio=%d  limbs=%u..%u  %s\n",
            kernel_path != nullptr ? kernel_path : "-", prio, min_limbs, max_limbs,
            platform.c_str());
    if (!al.empty()) {
        fprintf(out, "      aliases: %s\n", al.c_str());
    }
}

} // namespace

void opencl_ecm_print_available_kernels(FILE *out) {
    if (out == nullptr) {
        out = stdout;
    }
    fprintf(out, "ECM OpenCL operator registry (mul/sqr, add, sub, special_mult resolved "
                 "independently).\n");
    fprintf(out, "Select with --mul/--sqr/--add/--sub/--special-mult <id|alias> (or auto/default).\n");
    fprintf(out, "prio: lower = preferred by auto-select (-1 = manual only); limbs: container "
                 "range; excl: excluded OS/GPU.\n\n");

    fprintf(out, "== Montgomery mul (--mul) ==\n");
    for (size_t i = 0; i < opencl_ecm_mont_mul_registry_count(); ++i) {
        const EcmMontPathDescriptor *d = opencl_ecm_mont_mul_registry_entry(i);
        if (d == nullptr) continue;
        showkernel_print_row(
            out, d->id, d->cl_name, d->kernel_path, d->aliases,
            d->auto_priority, d->min_limbs, d->max_limbs, 
            showkernel_platform(d->os_mask, d->gpu_vendor_mask)
        );
    }

    fprintf(out, "\n== Montgomery sqr (--sqr) ==\n");
    for (size_t i = 0; i < opencl_ecm_mont_sqr_registry_count(); ++i) {
        const EcmMontPathDescriptor *d = opencl_ecm_mont_sqr_registry_entry(i);
        if (d == nullptr) continue;
        showkernel_print_row(
            out, d->id, d->cl_name, d->kernel_path, d->aliases,
            d->auto_priority, d->min_limbs, d->max_limbs, 
            showkernel_platform(d->os_mask, d->gpu_vendor_mask)
        );
    }

    fprintf(out, "\n== Modular add (--add) ==\n");
    for (size_t i = 0; i < opencl_ecm_addmod_registry_count(); ++i) {
        const EcmAddSubPathDescriptor *d = opencl_ecm_addmod_registry_entry(i);
        if (d == nullptr) continue;
        showkernel_print_row(
            out, d->id, d->cl_name, d->kernel_path, d->aliases,
            d->auto_priority, d->min_limbs, d->max_limbs, 
            showkernel_platform(d->os_mask, d->gpu_vendor_mask)
        );
    }

    fprintf(out, "\n== Modular sub (--sub) ==\n");
    for (size_t i = 0; i < opencl_ecm_submod_registry_count(); ++i) {
        const EcmAddSubPathDescriptor *d = opencl_ecm_submod_registry_entry(i);
        if (d == nullptr) continue;
        showkernel_print_row(
            out, d->id, d->cl_name, d->kernel_path, d->aliases,
            d->auto_priority, d->min_limbs, d->max_limbs, 
            showkernel_platform(d->os_mask, d->gpu_vendor_mask)
        );
    }

    fprintf(out, "\n== special_mult (--special-mult) ==\n");
    for (size_t i = 0; i < opencl_ecm_special_mult_registry_count(); ++i) {
        const EcmSpecialMultPathDescriptor *d = opencl_ecm_special_mult_registry_entry(i);
        if (d == nullptr) continue;
        showkernel_print_row(
            out, d->id, d->cl_name, d->kernel_path, d->aliases,
            d->auto_priority, d->min_limbs, d->max_limbs, 
            showkernel_platform(d->os_mask, d->gpu_vendor_mask)
        );
    }
    fprintf(out, "\nSee docs/architecture/OPENCL.md for details.\n");
}
