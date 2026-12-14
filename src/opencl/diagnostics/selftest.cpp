#include "selftest.h"

#include "../../../include/ecm/platform/logging.h"
#include "../stage1/montgomery/montgomery.h"

#include <CL/cl.h>

#include "ecm/integer.h"
#include <memory>
#include <type_traits>
#include <cstdio>
#include <string>

int opencl_ecm_selftest_montgomery(const mpz_t N, uint32_t bits) {
    const uint32_t limbs = bits / 32;
    uint32_t buf[OPENCL_ECM_MAX_LIMBS] = {0};
    mpz_t two, mont_mpz, back;
    mpz_init(two);
    mpz_init(mont_mpz);
    mpz_init(back);
    mpz_set_ui(two, 2);
    ecm_to_montgomery(buf, two, N, bits, limbs);
    ecm_to_mpz(mont_mpz, buf, limbs);
    ecm_from_montgomery(back, mont_mpz, N, ecm_find_np0(N), limbs);
    int ok = (mpz_cmp(back, two) == 0);
    if (!ok) {
        ecm_ts_fprintf(stderr, "GPU: Montgomery self-test failed (2 -> mont -> 2)\n");
    }
    mpz_clear(two);
    mpz_clear(mont_mpz);
    mpz_clear(back);
    return ok ? 0 : -1;
}

cl_kernel opencl_build_mont_check(cgbn::opencl::context_t& ctx, uint32_t limbs) {
    const auto source = cgbn::opencl::load_kernel_file("bench/mont.cl");
    if (source.empty()) return nullptr;
    const auto options = "-DMAX_LIMBS=" + std::to_string(limbs);
    cl_int err = CL_SUCCESS;
    auto program = cgbn::opencl::build_program_from_source(ctx, source.c_str(), options.c_str(), err,
        "cgbn_mont_mul-" + std::to_string(32 * limbs) + "b");
    if (!program) return nullptr;
    auto kernel = err == CL_SUCCESS ? clCreateKernel(program, "cgbn_mont_mul", &err) : nullptr;
    clReleaseProgram(program);
    return kernel;
}

bool opencl_check_mont_mul(cgbn::opencl::context_t& ctx, cl_kernel kernel, mpz_srcptr n,
                           uint32_t limbs, uint32_t np0) {
    using Buffer = std::unique_ptr<std::remove_pointer_t<cl_mem>, decltype(&clReleaseMemObject)>;
    const auto bytes = limbs * sizeof(uint32_t);
    const auto bits = limbs * 32;
    ecm_edwards::Integer value;
    uint32_t words[OPENCL_ECM_MAX_LIMBS]{};
    auto input = [&]() {
        return Buffer(clCreateBuffer(ctx.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                     bytes, words, nullptr), clReleaseMemObject);
    };
    mpz_set_ui(value.v, 2);
    ecm_to_montgomery(words, value.v, n, bits, limbs);
    auto a = input();
    mpz_set_ui(value.v, 3);
    ecm_to_montgomery(words, value.v, n, bits, limbs);
    auto b = input();
    ecm_from_mpz(n, words, limbs);
    auto modulus = input();
    Buffer out(clCreateBuffer(ctx.ctx, CL_MEM_WRITE_ONLY, bytes, nullptr, nullptr), clReleaseMemObject);
    const cl_mem args[] = {a.get(), b.get(), modulus.get(), out.get()};
    for (cl_uint i = 0; i < 4; ++i)
        if (!args[i] || clSetKernelArg(kernel, i, sizeof(cl_mem), &args[i])) return false;
    if (clSetKernelArg(kernel, 4, sizeof(np0), &np0) ||
        clSetKernelArg(kernel, 5, sizeof(limbs), &limbs)) return false;
    const size_t global = 1;
    if (clEnqueueNDRangeKernel(ctx.queue, kernel, 1, nullptr, &global, nullptr, 0, nullptr, nullptr) ||
        clEnqueueReadBuffer(ctx.queue, out.get(), CL_TRUE, 0, bytes, words, 0, nullptr, nullptr))
        return false;
    ecm_to_mpz(value.v, words, limbs);
    ecm_from_montgomery(value.v, value.v, n, np0, limbs);
    ecm_edwards::Integer expected;
    mpz_set_ui(expected.v, 6);
    mpz_mod(expected.v, expected.v, n);
    return mpz_cmp(value.v, expected.v) == 0;
}
