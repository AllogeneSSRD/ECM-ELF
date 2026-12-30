#pragma once
#include "ecm/stage1/ntt_length.h"
#include "ecm/stage1/ntt_uses.h"
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ecm_stage1 {

enum class NttConvolution { Automatic, Linear, Weighted, Prpll3161, Crt13, Crt20, Crt21, Prpll323161 };
enum class NttCurveInit { Automatic, Gmp, Gwnum, Gpu };
struct NttCurveInitRule {
    NttCurveInit backend;
    std::size_t first_bit;
    std::optional<std::size_t> end_bit;
};

struct NttBatchPolicy {
    enum Mode { Target, Throughput, Balanced, Latency };
    Mode mode = Target;
    double penalty = 0.1;
    double max_latency_factor = 0;
    bool legacy() const { return mode == Target && !max_latency_factor; }
    static std::optional<Mode> parse(std::string_view name) {
        if (name == "target") return Target;
        if (name == "throughput") return Throughput;
        if (name == "balanced") return Balanced;
        if (name == "latency") return Latency;
        return {};
    }
    void apply(const NttTuneGrid& grid) {
        if (!grid.batch_policy.empty()) mode = parse(grid.batch_policy).value();
        if (grid.penalty >= 0) penalty = grid.penalty;
        if (grid.latency >= 0) max_latency_factor = grid.latency;
    }
    const char* name() const {
        switch (mode) {
            case Throughput: return "throughput";
            case Balanced: return "balanced";
            case Latency: return "latency";
            default: return "target";
        }
    }
};

struct Stage1NttOptions {
    unsigned length = 0, bpw = 0, tile = 0, outer_max = 0;
    unsigned profile = 0;
    int window = -1, warp_tail = -1;
    NttConvolution convolution = NttConvolution::Automatic;
    NttCurveInit curve_init = NttCurveInit::Automatic;
    unsigned memory_mib = 0;
    std::string tune_file;
    bool tight_weighted_bound = true;
    bool pad_batch = false;
    bool observe_batch = false; // Runtime tuning uses normally scheduled task batches.
    bool allow_known_factors = true;
    enum class MixedLayout { Automatic, Twiddle, Pfa, Coalesced };
    MixedLayout mixed_layout = MixedLayout::Automatic;
    bool fused_radix5_inverse = false;
    bool fused_radix5_forward = false;
    enum class CrtFusion { Automatic, Separate, FourWay };
    CrtFusion crt_fusion = CrtFusion::Automatic;
    NttUses uses;
    bool runtime_enabled = true;
    unsigned max_batch = stage1_ntt_max_curves;
    unsigned max_batch_pm1 = 0;
    unsigned type_pm1 = 1;
    uint64_t pm1_stage0_max_b1 = 2000000000ULL; // Max B1 in Stage 0 (base-3 fast path); 0 = full monolithic B1.
    unsigned pm1_extension_window_bits = 0;     // 0 = auto sliding window (L2-aware w=6..7), 1 = binary, 2..8 = explicit.
    bool pm1_stage1_cost_budget = true;         // Exact 256-NTT cost budgeting for CRT32 Stage 1 batched dispatch.
    bool pm1_stage_group_batch = true;          // Prefer grouping same-stage (Stage 0 / Stage 1) P-1 tasks in queue batching.
    std::string prpll_plan;
    std::string prpll_fft, prpll_uses, prpll_cache_dir;
    bool prpll_l2 = true;
    unsigned batch_target_percent = 95;
    NttBatchPolicy batch_policy;
    unsigned naf_gpu_min_bits = 0;
    std::vector<NttCurveInitRule> curve_init_rules;
    struct OpenClLayout {
        unsigned work_group;
        bool split_multiply, radix4, fused_pack, fused_carry, fused_product = true;
    };
    std::optional<OpenClLayout> opencl_layout;
    bool opencl_pm1_auto = false;

    bool automatic() const { return convolution == NttConvolution::Automatic; }
    bool weighted() const { return convolution == NttConvolution::Weighted; }
    unsigned edwards_prpll_type() const {
        if (convolution == NttConvolution::Prpll3161) return 71;
        if (convolution == NttConvolution::Prpll323161) return 74;
        return 0;
    }
    unsigned edwards_crt_type() const {
        switch (convolution) {
            case NttConvolution::Crt13: return 13;
            case NttConvolution::Crt20: return 20;
            case NttConvolution::Crt21: return 21;
            default: return 0;
        }
    }
    unsigned pm1_batch_limit() const { return max_batch_pm1 ? max_batch_pm1 : max_batch; }
};

bool parse_ntt_curve_init_policy(std::string_view, Stage1NttOptions&);

} // namespace ecm_stage1
