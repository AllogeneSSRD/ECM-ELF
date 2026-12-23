// Validate PARAM3 dispatch without a device, optionally run the selected operators against GMP.
#include "opencl/stage1/montgomery/plan.h"
#include "opencl/runtime/cgbn_opencl.h"
#include "opencl/runtime/cache_path.h"
#include "opencl/stage1/montgomery/batches.h"
#include <algorithm>
#include <gmp.h>
#include <cctype>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <vector>

using namespace ecm_opencl_stage1::param3;
namespace cl = cgbn::opencl;

static void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

static Plan selected(const Request& request) {
    Plan p;
    std::string error;
    if (!resolve(request, p, error)) throw std::runtime_error(error);
    return p;
}

static std::string source(const Plan& plan) {
    auto text = opencl_ecm_stage1_assemble_kernel_source(plan.build, cl::load_ecm_stage1_kernel_file);
    require(!text.empty() && text.find(plan.entry()) != std::string::npos, "missing production source");
    require(text.find("kernel_double_add_sliced") == std::string::npos, "unexpected sliced kernel");
    return text;
}

static void check_host() {
    require(next_batch_bits(10, 0, 0) == 40 && next_batch_bits(10, 45, 0) == 10 &&
            next_batch_bits(10, 100, 0) == 5 && next_batch_bits(10, 50, 10) == 2 &&
            next_batch_bits(1, 100, 0) == 1 && next_batch_bits(65536, 0.01, 0) == 65536,
            "adaptive batch guardrails");
    const auto cache = cl::program_cache_paths("cache/", "../foo", "0123456789abcdef");
    require(cache.named == "cache/___foo-0123456789abcdef.bin" &&
            cache.legacy == "cache/opencl_0123456789abcdef.bin", "cache path");

    for (auto vendor : {GPU_NVIDIA, GPU_AMD, GPU_INTEL, GPU_QUALCOMM}) {
        Request r{2, {}, vendor == GPU_QUALCOMM ? OS_ANDROID : OS_WINDOWS, vendor};
        for (unsigned width : {128,192,256,384,512,768,1024,1536,2048,2560,3072,3584,4096,
                               4608,5120,5632,6144,6656,7168,7680,8192}) {
            r.modulus_bits = width - 6;
            r.local = false;
            auto p = selected(r);
            const auto& b = p.build;
            require(b.limbs * 32 == width && valid_tpi(b.limbs, b.tpi), "width or TPI");
            require(std::string(b.mul->id) == (width == 4096 ? "unroll64_4096" :
                    "unroll_" + std::to_string(width) + "b"), "auto multiply priority");
            require((std::string(b.add->id).find("asm_") == 0) == (vendor == GPU_AMD), "ASM selection");
            require(b.compact_cios == (vendor == GPU_NVIDIA && (width == 384 || width == 512)),
                    "CIOS outer unroll policy");
            require(b.stage1_force_normalize == int(width > 1024), "CIOS normalization policy");
            const auto text = source(p);
            if (width < 1024) require(text.find("mont_mul_unroll_1024b") == std::string::npos, "wide dependency");
            r.local = true;
            const auto local = selected(r);
            require(local.build.stage1_force_normalize == 1, "LDS canonical range not assumed");
            require(!local.build.compact_cios, "local CIOS unroll policy");
            const auto paths = opencl_ecm_stage1_kernel_source_paths(local.build);
            source(local);
            require(paths == opencl_ecm_stage1_kernel_source_paths(local.build), "unstable paths");
            r.local = false;
            ++r.modulus_bits;
            require(selected(r).build.limbs * 32 > width, "headroom boundary");
        }
    }
    Request r{240, {}, OS_WINDOWS, GPU_NVIDIA};
    r.operators.mul = "mont_mul_priv_unroll_only_256";
    r.operators.sqr = "unroll_manual_256";
    r.work_group = 16;
    auto p = selected(r);
    require(std::string(p.build.mul->id) == "unroll_256b" &&
            std::string(p.build.sqr->id) == "unroll_manual_256b", "legacy aliases");
    require(p.global_size(17) == 32 && p.global_size(16) == 16 && p.global_size(1) == 16, "tail");
    require(p.global_size(17,64) == 32, "explicit group takes precedence");
    const auto automatic = selected({127,{},OS_WINDOWS,GPU_NVIDIA});
    require(automatic.global_size(12289,32) == 12320 && automatic.global_size(6144,32) == 6144 &&
            automatic.global_size(1,32) == 1 && automatic.global_size(17) == 17, "automatic group alignment");
    auto other = selected(r);
    require(opencl_ecm_stage1_build_plan_equal(p.build, other.build), "unstable build plan");
    ++other.build.wg_size;
    require(!opencl_ecm_stage1_build_plan_equal(p.build, other.build), "work-group cache collision");
    r.operators.add = "unroll_512b";
    require(selected(r).build.limbs == 16, "operator promotion");
    r.operators = {};
    r.modulus_bits = 1019;
    require(selected(r).build.limbs == 48, "promote 1280 to 1536");
    r.modulus_bits = 1531;
    require(selected(r).build.limbs == 64, "promote 1792 to 2048");
    for (const char* id : {"fips", "fips_ptx"}) {
        Request f{506, {id, id}, OS_WINDOWS, GPU_NVIDIA};
        const auto fp = selected(f);
        const auto& fb = fp.build;
        require(!strcmp(fb.mul->id, id) && !strcmp(fb.sqr->id, id), "FIPS selection");
        const auto paths = opencl_ecm_stage1_kernel_source_paths(fb);
        require(std::count(paths.begin(), paths.end(), "mont_mul/mont_mul_fips.cl") == 1, "FIPS source");
        source(fp);
        const auto options = opencl_ecm_stage1_generate_build_options(fb);
        const bool ptx = !strcmp(id, "fips_ptx");
        require((options.find("ECM_FIPS_MUL_PTX=1") != std::string::npos) == ptx &&
                (options.find("ECM_FIPS_SQR_PTX=1") != std::string::npos) == ptx, "FIPS build flags");
        Request mixed = f;
        mixed.operators = {id, nullptr};
        const auto mp = selected(mixed);
        const auto mo = opencl_ecm_stage1_generate_build_options(mp.build);
        require(!opencl_ecm_stage1_build_plan_equal(fb, mp.build) && mp.build.compact_cios &&
                mo.find("ECM_FIPS_SQR_PTX") == std::string::npos &&
                !strcmp(mp.build.sqr->id, "unroll_512b"), "independent FIPS/CIOS selection");
        f.local = true;
        Plan invalid;
        std::string reason;
        require(!resolve(f, invalid, reason), "no FIPS LDS");
        f.local = false;
        f.modulus_bits = 507;
        require(!strcmp(selected(f).build.mul->id, "unroll_768b"), "FIPS width fallback");
        f.modulus_bits = 127;
        f.vendor = GPU_INTEL;
        require(!strcmp(selected(f).build.mul->id, !strcmp(id,"fips") ? id : "unroll_192b"),
                "FIPS vendor policy");
    }
    Request mixed_range{250, {"fios", "fips"}, OS_WINDOWS, GPU_NVIDIA};
    auto canonical = selected(mixed_range);
    require(canonical.build.wide_inputs && !canonical.build.stage1_force_normalize, "automatic canonical combination");
    mixed_range.normalize = 0;
    auto narrow = selected(mixed_range);
    require(!narrow.build.wide_inputs && !narrow.build.stage1_force_normalize &&
            !opencl_ecm_stage1_build_plan_equal(canonical.build, narrow.build), "wide input plan identity");
    mixed_range.normalize = -1;
    mixed_range.operators.add = "fused";
    require(!selected(mixed_range).build.wide_inputs, "explicit add must be exercised");
    mixed_range.operators.add = nullptr;
    mixed_range.normalize = 1;
    auto forced = selected(mixed_range);
    require(forced.build.stage1_force_normalize &&
            !opencl_ecm_stage1_build_plan_equal(forced.build, canonical.build), "forced normalization");
    mixed_range.normalize = -1;
    mixed_range.operators.sqr = "priv_opt";
    require(selected(mixed_range).build.stage1_force_normalize == 1, "unverified square range");
    mixed_range.operators = {"priv_opt", "fios"};
    require(selected(mixed_range).build.stage1_force_normalize == 1, "unverified multiplier range");
    mixed_range.normalize = 0;
    require(!selected(mixed_range).build.stage1_force_normalize, "disabled normalization");
    mixed_range.modulus_bits = 1019;
    mixed_range.operators = {"fios", "fios"};
    require(!strcmp(selected(mixed_range).build.mul->id, "unroll_1536b"), "FIOS width fallback");
    r.modulus_bits = 8187;
    require(selected(r).build.limbs == 272, "generic 8704");
    r.modulus_bits = 9210;
    require(std::string(selected(r).build.mul->id) == "priv_opt", "generic fallback");
    r.modulus_bits++;
    std::string error;
    require(!resolve(r, p, error), "oversize modulus");
    r.modulus_bits = 127;
    r.operators.mul = "missing";
    require(!resolve(r, p, error), "unknown mul");
    r.operators.mul = "priv_opt";
    r.local = true;
    require(!resolve(r, p, error), "missing LDS variant");
    r.local = false;
    r.operators.short_mul = "missing";
    require(!resolve(r, p, error), "invalid short multiplier");
    std::cout << "PASS PARAM3 host plans, sources, aliases and tails\n";
}

// In-place operands exercise the same aliasing as the ladder.
static const char* probe = R"cl(
__kernel void probe(__global uint *rows, uint np0) {
#if ECM_STAGE1_WIDE_INPUTS
    const uint slots = 12;
#else
    const uint slots = 8;
#endif
    uint j = get_global_id(0), k = j * slots * MAX_LIMBS;
    uint n[MAX_LIMBS], a[MAX_LIMBS], b[MAX_LIMBS], t[MAX_LIMBS];
    for (uint i=0;i<MAX_LIMBS;i++) {
        n[i]=rows[k+i]; a[i]=rows[k+MAX_LIMBS+i]; b[i]=rows[k+2*MAX_LIMBS+i];
    }
    #define STORE(q) for(uint i=0;i<MAX_LIMBS;i++) rows[k+(q)*MAX_LIMBS+i]=t[i]
    #define RESET for(uint i=0;i<MAX_LIMBS;i++) t[i]=a[i]
    RESET; mont_mul(t,t,b,n,np0,MAX_LIMBS); STORE(3);
    RESET; mont_sqr(t,t,n,np0,MAX_LIMBS); STORE(4);
    RESET; add_mod(t,t,b,n,MAX_LIMBS); STORE(5);
    RESET; sub_mod(t,t,b,n,MAX_LIMBS); STORE(6);
    RESET; special_mult(t,0xffffffffu-j,n,np0,MAX_LIMBS); STORE(7);
#if ECM_STAGE1_WIDE_INPUTS
    uint s[MAX_LIMBS];
    RESET; ladder_pair(s,t,t,b,n,MAX_LIMBS); STORE(8);
    mp_copy(t,s,MAX_LIMBS); STORE(9);
    // Add N to both inputs, including the N-1 cases. REDC must return
    // the same canonical words, even for a = b = 2N-1.
    mp_add_n(t,a,n,MAX_LIMBS); mp_add_n(s,b,n,MAX_LIMBS);
    mont_mul(t,t,s,n,np0,MAX_LIMBS); STORE(10);
    mp_add_n(t,a,n,MAX_LIMBS); mont_sqr(t,t,n,np0,MAX_LIMBS); STORE(11);
#endif
}
)cl";

template<class T, auto release>
using Handle = std::unique_ptr<std::remove_pointer_t<T>, decltype(release)>;

static void check_gpu(cl::context_t& ctx, const Request& request) {
    const auto p = selected(request);
    const auto& b = p.build;
    const size_t count = 32, words = b.limbs, slots = b.wide_inputs ? 12 : 8;
    auto text = source(p) + probe;
    auto options = opencl_ecm_stage1_generate_build_options(b);
    cl_int err;
    Handle<cl_program, clReleaseProgram> program(
        cl::build_program_from_source(ctx, text.c_str(), options.c_str(), err, "param3_probe"), clReleaseProgram);
    require(program && err == CL_SUCCESS, "device build");
    Handle<cl_kernel, clReleaseKernel> kernel(clCreateKernel(program.get(), "probe", &err), clReleaseKernel);
    require(kernel && !err, "create probe");
    std::vector<uint32_t> rows(count * words * slots);
    std::mt19937 random(20261213);
    mpz_t n, a, v, x, ri, inv32;
    mpz_inits(n, a, v, x, ri, inv32, nullptr);
    mpz_setbit(n, request.modulus_bits);
    mpz_sub_ui(n, n, 159);
    mpz_setbit(x, 32);
    mpz_invert(ri, n, x);
    const cl_uint np0 = 0u - static_cast<cl_uint>(mpz_get_ui(ri));
    mpz_invert(inv32, x, n);
    mpz_set_ui(x, 0);
    mpz_setbit(x, 32 * words);
    mpz_invert(ri, x, n);
    for (size_t j=0; j<count; ++j) {
        auto operand = [&](mpz_t dst, unsigned which) {
            std::vector<uint32_t> data(words);
            std::generate(data.begin(), data.end(), [&]() { return random(); });
            mpz_import(dst, words, -1, 4, 0, 0, data.data());
            mpz_mod(dst, dst, n);
            if (which < 2) mpz_set_ui(dst, which);
            if (which == 2) mpz_sub_ui(dst, n, 1);
        };
        operand(a, j < 9 ? j / 3 : 3);
        operand(v, j < 9 ? j % 3 : 3);
        auto store = [&](size_t slot, mpz_srcptr value) {
            mpz_export(rows.data() + (slots*j + slot)*words, nullptr, -1, 4, 0, 0, value);
        };
        store(0,n); store(1,a); store(2,v);
        mpz_mul(x,a,v); mpz_mul(x,x,ri); mpz_mod(x,x,n); store(3,x);
        mpz_mul(x,a,a); mpz_mul(x,x,ri); mpz_mod(x,x,n); store(4,x);
        mpz_add(x,a,v); mpz_mod(x,x,n); store(5,x);
        mpz_sub(x,a,v); mpz_mod(x,x,n); store(6,x);
        mpz_mul_ui(x,a,UINT32_MAX-j); mpz_mul(x,x,inv32); mpz_mod(x,x,n); store(7,x);
        if (b.wide_inputs) {
            mpz_add(x,a,n); mpz_sub(x,x,v); store(8,x);
            mpz_add(x,a,v); store(9,x);
            const auto* product = rows.data() + (slots*j+3)*words;
            std::copy_n(product, 2*words, rows.data() + (slots*j+10)*words);
        }
    }
    mpz_clears(n, a, v, x, ri, inv32, nullptr);
    auto actual = rows;
    for (size_t j=0; j<count; ++j)
        std::fill_n(actual.data()+(slots*j+3)*words, (slots-3)*words, 0xdeadbeefu);
    const size_t bytes = actual.size()*4;
    Handle<cl_mem, clReleaseMemObject> data(clCreateBuffer(ctx.ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
        bytes, actual.data(), &err), clReleaseMemObject);
    auto raw = data.get();
    require(raw && !err && !clSetKernelArg(kernel.get(),0,sizeof(raw),&raw) &&
            !clSetKernelArg(kernel.get(),1,sizeof(np0),&np0), "probe arguments");
    require(!clEnqueueNDRangeKernel(ctx.queue,kernel.get(),1,nullptr,&count,nullptr,0,nullptr,nullptr) &&
            !clEnqueueReadBuffer(ctx.queue,raw,CL_TRUE,0,bytes,actual.data(),0,nullptr,nullptr), "probe run");
    for (size_t i=0; i<actual.size(); ++i)
        if (actual[i] != rows[i]) throw std::runtime_error(std::string(b.mul->id) +
            " GMP mismatch row " + std::to_string(i/words/slots) + " slot " + std::to_string(i/words%slots));
    std::cout << "PASS " << words*32 << " " << b.mul->id << " " << b.sqr->id << " " << b.add->id << " " << (slots-3)*count << " GMP comparisons\n";
}

int main(int argc, char** argv) {
    cl::context_t ctx;
    try {
        check_host();
        if (argc == 1) return 0;
        require(argc == 2, "usage: opencl_param3_check [device-index]");
        require(!cl::create_context_with_device_index(ctx, std::stoi(argv[1])), "OpenCL device");
        char vendor[256]{};
        require(!clGetDeviceInfo(ctx.device, CL_DEVICE_VENDOR, sizeof(vendor), vendor, nullptr), "vendor");
        for (char& c : vendor) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        Request r{0, {}, ecm_path_host_os_mask(), ecm_path_gpu_vendor_from_cl_vendor_string(vendor)};
        for (unsigned width : {128,192,256,384,512,768,1024}) {
            r.modulus_bits = width - 6;
            check_gpu(ctx, r);
        }
        for (unsigned width : {128,192,256,384,512}) {
            r.modulus_bits = width - 6;
            r.operators = {"fips","fips"};
            check_gpu(ctx, r);
            if (r.vendor == GPU_NVIDIA && (r.os & OS_DESKTOP)) {
                r.operators = {"fips_ptx","fips_ptx"};
                check_gpu(ctx, r);
            }
        }
        for (unsigned width : {128,192,256,384,512,768,1024}) {
            r.modulus_bits = width - 6;
            r.operators = {"fios","fios"};
            const auto fios = selected(r);
            require(!strcmp(fios.build.mul->id, "fios") && !strcmp(fios.build.sqr->id, "fios"),
                    "FIOS selected");
            check_gpu(ctx, r);
            r.operators.sqr = "fios_sym";
            if (width > 768) {
                require(!strcmp(selected(r).build.sqr->id, "unroll_1024b"), "symmetric FIOS fallback");
                continue;
            }
            require(!strcmp(selected(r).build.sqr->id, "fios_sym"), "symmetric FIOS selected");
            check_gpu(ctx, r);
        }
        r.modulus_bits = 250;
        r.operators = {"priv_opt","priv_opt","fused","fused","generic"};
        check_gpu(ctx, r);
        r.operators = {"unroll_manual_256b","unroll_manual_256b"};
        check_gpu(ctx, r);
        cl::destroy_context(ctx);
    } catch (const std::exception& ex) {
        cl::destroy_context(ctx);
        std::cerr << "FAIL " << ex.what() << '\n';
        return 1;
    }
}
