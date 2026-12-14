#include "program.h"
#include "../../diagnostics/selftest.h"
#include "debug_utils.h"
#include "ecm/application/configuration/runtime.h"
#include "ecm/platform/logging.h"

#include <cctype>
#include <chrono>

namespace ecm_opencl_stage1::param3 {
namespace {
bool fail(const std::string& reason) {
    ecm_ts_fprintf(stderr, "OpenCL PARAM3: %s\n", reason.c_str());
    return false;
}

void device_info(cl_device_id device, int index, double ms) {
    char name[512]{}, driver[256]{};
    clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(name), name, nullptr);
    clGetDeviceInfo(device, CL_DRIVER_VERSION, sizeof(driver), driver, nullptr);
    ecm_ts_fprintf(stdout, "GPU: will use device %d: %s, driver %s\n", index, name, driver);
    ecm_ts_fprintf(stdout, "GPU: Selection and initialization of the device took %.0fms\n", ms);
}
} // namespace

Program::~Program() { release(); }

void Program::release() {
    if (kernel_) clReleaseKernel(kernel_);
    kernel_ = nullptr;
    if (check_kernel_) clReleaseKernel(check_kernel_);
    check_kernel_ = nullptr;
    cgbn::opencl::destroy_context(context_);
    index_ = -1;
}

bool Program::select(int index, size_t bits, Operators ops, Plan& plan) {
    const auto& config = ecm_runtime_config();
    if (!context_.ctx || index_ != index || profiling_ != config.profile_ops) {
        release();
        const cl_int status = cgbn::opencl::create_context_with_device_index(context_, index, config.profile_ops);
        if (status != CL_SUCCESS) return fail("cannot create context " + std::to_string(status));
        index_ = index;
        profiling_ = config.profile_ops;
        char vendor[256]{};
        clGetDeviceInfo(context_.device, CL_DEVICE_VENDOR, sizeof(vendor), vendor, nullptr);
        for (char& c : vendor) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        vendor_ = ecm_path_gpu_vendor_from_cl_vendor_string(vendor);
    }
    const Request request{bits, ops, ecm_path_host_os_mask(), vendor_, config.tpi, config.gpu_local,
                          config.wg_size, config.stage1_force_normalize, config.add_mod_fused_unroll};
    std::string error;
    return resolve(request, plan, error) || fail(error);
}

bool Program::prepare(const Plan& plan, int verbose) {
    const auto& build = plan.build;
    const auto root = cgbn::opencl::stage1_resource_root();
    if (kernel_ && root == root_ && opencl_ecm_stage1_build_plan_equal(loaded_, build)) return true;

    const auto start = std::chrono::steady_clock::now();
    size_t max_group = 0;
    cl_ulong local_capacity = 0;
    if (clGetDeviceInfo(context_.device, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(max_group), &max_group, nullptr)
        || clGetDeviceInfo(context_.device, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(local_capacity), &local_capacity, nullptr))
        return fail("cannot query device limits");
    if (plan.group_size() > max_group) return fail("--wg exceeds device capacity");
    if (build.local && plan.group_size() * 2ull * (build.limbs + 2) * sizeof(cl_uint) > local_capacity)
        return fail("--local scratch exceeds device capacity");

    std::string missing;
    const auto source = opencl_ecm_stage1_assemble_kernel_source(build, [&](const char* path) {
        auto text = cgbn::opencl::load_ecm_stage1_kernel_file(path);
        if (text.empty()) missing = path;
        return text;
    });
    if (source.empty()) return fail("cannot assemble kernel, missing " + missing);
    const auto options = opencl_ecm_stage1_generate_build_options(build);
    cl_int status = CL_SUCCESS;
    auto program = cgbn::opencl::build_program_from_source(context_, source.c_str(), options.c_str(), status,
        std::string(plan.entry()) + "-" + std::to_string(build.limbs * 32) + "b");
    if (!program || status != CL_SUCCESS) {
        if (program) clReleaseProgram(program);
        return fail("build failed " + std::to_string(status));
    }
    auto kernel = clCreateKernel(program, plan.entry(), &status);
    clReleaseProgram(program); // The new kernel retains its program.
    if (!kernel || status != CL_SUCCESS) return fail(std::string("cannot create ") + plan.entry());
    cl_ulong local_bytes = 0;
    if (clGetKernelWorkGroupInfo(kernel, context_.device, CL_KERNEL_WORK_GROUP_SIZE,
                                 sizeof(max_group), &max_group, nullptr) ||
        clGetKernelWorkGroupInfo(kernel, context_.device, CL_KERNEL_LOCAL_MEM_SIZE,
                                 sizeof(local_bytes), &local_bytes, nullptr) ||
        plan.group_size() > max_group || local_bytes > local_capacity) {
        clReleaseKernel(kernel);
        return fail("work-group or local memory exceeds compiled kernel limits");
    }
    if (kernel_) clReleaseKernel(kernel_);
    kernel_ = kernel;
    size_t multiple = 0;
    const auto info = clGetKernelWorkGroupInfo(kernel,context_.device,CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE,
                                                sizeof(multiple),&multiple,nullptr);
    preferred_multiple_ = !info && multiple && multiple <= max_group ? multiple : 1;
    if (check_kernel_ && (loaded_.limbs != build.limbs || root_ != root)) {
        clReleaseKernel(check_kernel_);
        check_kernel_ = nullptr;
    }
    root_ = root;
    loaded_ = build;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    device_info(context_.device, index_, ms);
    ocl_log_verbose(verbose, "OpenCL: built kernel MAX_LIMBS=%u TPI=%u ADDMOD_UNROLL=%d NORM=%d "
                    "mul=%s sqr=%s add=%s sub=%s special_mult=%s entry=%s source_bytes=%zu (%.0fms)\n",
                    build.limbs, build.tpi, build.add_mod_fused_unroll, build.stage1_force_normalize,
                    build.mul->id, build.sqr->id, build.add->id, build.sub->id, build.special_mult->id,
                    plan.entry(), source.size(), ms);
    return true;
}

bool Program::check_multiply(mpz_srcptr modulus, uint32_t np0) {
    // Reuse only the executable. Check the actual modulus on every fresh batch.
    if (!check_kernel_)
        check_kernel_ = opencl_build_mont_check(context_, loaded_.limbs);
    return check_kernel_ && opencl_check_mont_mul(context_, check_kernel_, modulus, loaded_.limbs, np0);
}
} // namespace ecm_opencl_stage1::param3
