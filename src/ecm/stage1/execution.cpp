#include "../../common/stage1/execution.h"
#include "../../xdna/stage1/montgomery/workflow.h"
#if ECM_HAS_CUDA_STAGE1
#include "../../cuda/stage1/ntt/workflow.h"
#elif !defined(ECM_STAGE1_DLL_PILOT)
#include "../../opencl/stage1/edwards/workflow.h"
#include "../../opencl/stage1/montgomery/workflow.h"
#if ECM_HAS_OPENCL_STAGE1_NTT
#include "../../opencl/stage1/ntt/workflow.h"
#endif
#endif

namespace ecm_stage1 {

Stage1Entry select_stage1_entry(const Selection& selection) {
    if (selection.target == ExecutionTarget::Npu)
        return ecm_xdna_stage1::run_param3;
    if (selection.target == ExecutionTarget::Cpu)
        return selection.curve == CurveModel::Edwards ? ecm_cpu_stage1::run_edwards_stage1
                                                      : ecm_cpu_stage1::run_mont_stage1;
#if ECM_HAS_CUDA_STAGE1
    if (selection.gpu_algorithm == GpuAlgorithm::Ntt)
        return ecm_cuda_stage1::run_ntt_stage1;
#if defined(ECM_CUDA_STAGE1_NTT_ONLY)
    return nullptr; // The selection validator rejects unbuilt backends.
#else
    if (selection.gpu_algorithm == GpuAlgorithm::Thread)
        return ecm_cuda_stage1::run_edwards_thread_stage1;
    return selection.curve == CurveModel::Edwards ? ecm_cuda_stage1::run_edwards_stage1
                                                  : ecm_cuda_stage1::run_mont_stage1;
#endif
#elif defined(ECM_STAGE1_DLL_PILOT)
    return nullptr; // The loaded backend owns the GPU command.
#else
#if ECM_HAS_OPENCL_STAGE1_NTT
    if (selection.gpu_algorithm == GpuAlgorithm::Ntt)
        return ecm_opencl_stage1::run_ntt_stage1;
#endif
    return selection.curve == CurveModel::Edwards ? ecm_opencl_stage1::run_edwards_stage1
                                                  : ecm_opencl_stage1::run_mont_stage1;
#endif
}
} // namespace ecm_stage1
