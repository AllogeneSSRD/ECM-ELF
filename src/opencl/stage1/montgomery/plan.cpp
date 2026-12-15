#include "plan.h"

#include <algorithm>
#include <utility>
#include <string_view>

namespace ecm_opencl_stage1::param3 {
namespace {
uint32_t container(size_t bits) {
    // Include intermediate and generic containers even where no fixed operator exists.
    constexpr uint32_t widths[] = {128, 192, 256, 384, 512, 768, 1024, 1280, 1536, 1792, 2048,
        2560, 3072, 3584, 4096, 4608, 5120, 5632, 6144, 6656, 7168, 7680, 8192, 8704, 9216};
    for (auto width : widths)
        if (bits <= width - ECM_STAGE1_MONT_CARRY_BITS) return width / 32;
    return 0;
}

} // namespace

bool valid_tpi(uint32_t limbs, uint32_t tpi) {
    return tpi && tpi <= 32 && !(tpi & (tpi - 1)) && limbs % tpi == 0;
}

bool resolve(const Request& r, Plan& plan, std::string& error) {
    error.clear();
    auto fail = [&](std::string reason) { error = std::move(reason); return false; };
    uint32_t limbs = container(r.modulus_bits);
    if (!limbs || r.modulus_bits < 2) return fail("unsupported PARAM3 modulus width");
    if (r.work_group < 0) return fail("invalid work-group size");
    EcmPathContext ctx{limbs, r.modulus_bits, limbs, r.os, r.vendor};
    const auto& ops = r.operators;
    auto add = opencl_ecm_resolve_addmod_path(ops.add, ctx);
    auto sub = opencl_ecm_resolve_submod_path(ops.sub, ctx);
    if (!add) return fail(std::string("unknown --add path ") + ops.add);
    if (!sub) return fail(std::string("unknown --sub path ") + ops.sub);
    // A wider fixed add/sub operator can enlarge the Montgomery domain. Re-resolve
    // both sides in the final domain, including any incompatible explicit choices.
    limbs = std::max({limbs, add->max_container_limbs, sub->max_container_limbs});
    if (limbs != ctx.limbs) {
        ctx.container_limbs = ctx.limbs = limbs;
        add = opencl_ecm_resolve_addmod_path(ops.add, ctx);
        sub = opencl_ecm_resolve_submod_path(ops.sub, ctx);
    }
    auto mul = opencl_ecm_resolve_mont_mul(ops.mul, ctx, nullptr);
    auto sqr = opencl_ecm_resolve_mont_sqr(ops.sqr, ctx, nullptr);
    auto sm = opencl_ecm_resolve_special_mult(ops.short_mul, ctx);
    if (!mul) return fail(std::string("unknown --mul path ") + ops.mul);
    if (!sqr) return fail(std::string("unknown --sqr path ") + ops.sqr);
    if (!sm) return fail(std::string("unknown --special-mult path ") + ops.short_mul);
    if (r.local && (!mul->has_local_variant || !sqr->has_local_variant))
        return fail("--local requires fixed-width CIOS mul and sqr with LDS variants");
    const auto coop = std::max(mul->coop_work_group_size, sqr->coop_work_group_size);
    if (coop > 1 && r.work_group && r.work_group != coop)
        return fail("--wg conflicts with cooperative operator width");
    uint32_t tpi = r.tpi;
    if (!tpi || tpi > 32 || (tpi & (tpi - 1))) tpi = 8;
    while (!valid_tpi(limbs, tpi)) tpi >>= 1;
    int wg = r.work_group;
    if (!wg && r.local) wg = limbs <= 128 ? 16 : 8;
    plan.build = opencl_ecm_stage1_make_build_plan(limbs, tpi, mul, sqr, add, sub, sm,
        r.normalize, r.fused_unroll == 1 ? 1 : 2, r.local, wg);
    // Keep explicit operator tests and normalization overrides on the
    // canonical ladder. Automatic elision already checked both contracts.
    plan.build.wide_inputs = r.normalize < 0 && !plan.build.stage1_force_normalize &&
        opencl_ecm_path_is_auto(ops.add) && opencl_ecm_path_is_auto(ops.sub) &&
        opencl_ecm_path_is_auto(ops.short_mul);
    // Cap the outer loop only for measured fixed CIOS families. The inner
    // loop remains unrolled for scalar promotion.
    auto fixed_cios = [](const EcmMontPathDescriptor* op) {
        return std::string_view(op->id) == "unroll_384b" || std::string_view(op->id) == "unroll_512b";
    };
    plan.build.compact_cios = r.os == OS_WINDOWS && r.vendor == GPU_NVIDIA && !r.local &&
        (fixed_cios(mul) || fixed_cios(sqr));
    return true;
}

size_t Plan::group_size() const {
    const auto coop = std::max(build.mul->coop_work_group_size, build.sqr->coop_work_group_size);
    return coop > 1 ? coop : build.wg_size;
}

size_t Plan::global_size(uint32_t curves, size_t preferred_multiple) const {
    // Both entry points map get_global_id(0) to a curve and guard the padded tail.
    // A prime global size can force the driver's automatic local size down to
    // one. Leave local size automatic, but give the driver a full SIMD group.
    size_t wg = group_size();
    if (!wg && curves > 1) wg = preferred_multiple;
    return wg ? ((size_t(curves) + wg - 1) / wg) * wg : curves;
}
} // namespace ecm_opencl_stage1::param3
