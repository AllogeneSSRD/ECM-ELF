#include "../workflow.h"
#include "common/stage1/cached_scalar.h"
#include "engine.h"
#include "tune.h"
#include "../../../common/stage1/sigma.h"
#include "../../../io/stage1_checkpoint.h"
#include "ecm/integer.h"
#include "ecm/io/results.h"
#include "ecm/stage1/gpu_backend.h"

#include <iostream>
#include <stdexcept>

namespace ecm_opencl_stage1 {
using namespace ecm_stage1;

ComputationResult run_mont_stage1(const Stage1Request& request, ExecutionOptions& opt,
                                  ecm_stage1_checkpoint::Context& checkpoint) {
    const auto& exec = opt.execution;
    const auto& selection = exec.selection;
    const auto curves = request.curves;
    const auto n = request.modulus;
    ComputationResult result;
    result.fail(FailureSource::Preparation);
    if (!curves || selection.gpu_param != 3) {
        std::cerr << "OpenCL Montgomery requires PARAM3 and at least one curve\n";
        return result;
    }

    const unsigned multiplier =
        selection.scalar_construction == ScalarConstruction::PrimePowerLcmTimes12 ? 12u : 1u;
    ecm_edwards::Integer scalar;
    if (!prepare_cached_scalar(scalar.v, request.b1, multiplier, opt.persistence.exponent_cache_dir)) {
        std::cerr << "Failed to compute batch_s\n";
        return result;
    }
    const param3::Operators ops{exec.gpu_mul_path.c_str(), exec.gpu_sqr_path.c_str(),
                                exec.gpu_add_path.c_str(), exec.gpu_sub_path.c_str(),
                                exec.gpu_special_mult_path.c_str()};
    param3::Schedule schedule;
    if (!param3::prepare(opt, mpz_sizeinbase(n, 2), curves, request.b1, ops, schedule)) {
        std::cerr << "GPU: backend prepare failed\n";
        return result;
    }

    uint64_t first = 0;
    try {
        checkpoint.saved_sigma(0, first);
        first = select_batch_sigma(first, opt.identity.sigma_fixed, opt.identity.fixed_sigma64, curves, 3);
        checkpoint.set_seed(1, first);
        first = checkpoint.sigma(0, first);
        for (uint32_t i = 1; i < curves; ++i)
            if (checkpoint.sigma(i, first + i) != first + i)
                throw std::invalid_argument("Non-contiguous PARAM3 checkpoint sigmas");
    } catch (const std::invalid_argument& error) {
        std::cerr << error.what() << '\n';
        return result;
    }

    if (!montgomery_sigma_batch_fits(first, curves, 3)) return result;
    std::cout << "Using B1=" << request.b1 << ", B2=" << request.b2
              << " (" << curves << " curves, " << ecm_backend_name() << ")" << std::endl;
    float gputime = 0;
    auto sigma = static_cast<uint32_t>(first);
    const auto select = [&](unsigned remaining, unsigned restored, param3::Plan& plan) {
        return schedule.select(remaining,restored,exec.verbose,plan);
    };
    const int status = param3::execute(checkpoint, result, n, scalar.v, curves, sigma,
                                       opt.persistence.ckpt_ms, gputime, exec.verbose, ops, &schedule.base, nullptr, select);
    std::cout << "GPU stage1 returned: " << status << " gputime=" << gputime << " ms\n";
    if (status == ECM_ERROR) {
        if (ecm_stage1_stop_requested()) result.stop();
        else result.fail(FailureSource::Execution);
        return result;
    }
    for (const auto& curve : result.curves) {
        if (curve.kind == CurveKind::Factor && !validate_stage1_factor(n, curve.value)) {
            result.fail(FailureSource::Publication);
            return result;
        }
    }
    result.completion = ComputationResult::Completion::Completed;
    result.failure = FailureSource::None;
    result.legacy_code = status;
    return result;
}
} // namespace ecm_opencl_stage1
