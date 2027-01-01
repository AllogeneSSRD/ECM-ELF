// Montgomery PARAM3 batch execution and canonical result conversion.

#include "api.h"
#include "engine.h"
#include "batches.h"
#include "ecm/integer.h"
#include "program.h"
#include <memory>
#include "../../../common/stage1/libecm_compat.h"
#include "../../../common/stage1/sigma.h"
#include "../../../opencl/runtime/cgbn_opencl.h"
#include "opencl/stage1/montgomery/checkpoint.h"
#include "common/stage1/execution_details.h"
#include "../../../io/stage1_checkpoint.h"
#include "debug_utils.h"
#include "../../../../include/ecm/platform/logging.h"
#include "opencl/arithmetic/montgomery.h"
#include "../../../opencl/arithmetic/path_registry.h"
#include "../../../../include/ecm/application/configuration/runtime.h"
#include "../../../opencl/diagnostics/selftest.h"

#include <CL/cl.h>
#include <gmp.h>

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <ctime>

#include "ecm/stage1/progress.h"

namespace param3 = ecm_opencl_stage1::param3;
param3::Program& param3::worker_program() {
    static thread_local Program instance;
    return instance;
}

struct ecm_ops_profile_counts_t {
    uint64_t kernel_bits_processed = 0;   // bits processed by kernel loop only
    uint64_t double_add_calls = 0;        // per curve, per processed bit
    uint64_t mp_add_mod = 0;
    uint64_t mp_sub_mod = 0;
    uint64_t mont_mul_priv = 0;
    uint64_t mont_sqr_priv = 0;
    uint64_t mont_normalize = 0;
    uint64_t special_mult_ui32 = 0;
    uint64_t mp_shift_left_1_mod = 0;
};

static ecm_ops_profile_counts_t compute_ops_profile_counts(uint64_t kernel_bits_processed,
                                                           uint32_t curves, bool normalize) {
    const uint64_t calls = kernel_bits_processed * (uint64_t)curves;
    ecm_ops_profile_counts_t c;
    c.kernel_bits_processed = kernel_bits_processed;
    c.double_add_calls = calls;
    // Logical ladder counts include fused sum/difference pairs. The operator
    // log separately records whether those pairs were reduced before use.
    c.mp_add_mod = calls * 4ull;
    c.mp_sub_mod = calls * 4ull;
    c.mont_mul_priv = calls * 4ull;
    c.mont_sqr_priv = calls * 4ull;
    c.mont_normalize = normalize ? calls * 8ull : 0;
    c.special_mult_ui32 = calls;
    c.mp_shift_left_1_mod = calls;
    return c;
}

static void emit_ops_profile(const ecm_ops_profile_counts_t &c, uint32_t curves, uint64_t s_num_bits,
                             int batches_complete, float gputime_ms, int verbose) {
    (void)verbose;
    ecm_ts_fprintf(stdout,
            "ECM_PROFILE_OPS: curves=%u s_bits=%llu kernel_bits=%llu batches=%d gputime_ms=%.3f\n",
            curves, (unsigned long long)s_num_bits, (unsigned long long)c.kernel_bits_processed,
            batches_complete, gputime_ms);
    ecm_ts_fprintf(stdout,
            "ECM_PROFILE_OPS: double_add_v2=%llu, mp_add_mod=%llu, mp_sub_mod=%llu, "
            "mont_mul_priv=%llu, mont_sqr_priv=%llu, mont_normalize=%llu, "
            "special_mult_ui32=%llu, mp_shift_left_1_mod=%llu\n",
            (unsigned long long)c.double_add_calls, (unsigned long long)c.mp_add_mod,
            (unsigned long long)c.mp_sub_mod, (unsigned long long)c.mont_mul_priv,
            (unsigned long long)c.mont_sqr_priv, (unsigned long long)c.mont_normalize,
            (unsigned long long)c.special_mult_ui32,
            (unsigned long long)c.mp_shift_left_1_mod);
    fflush(stdout);

    if (!ecm_runtime_config().profile_ops) {
        return;
    }
    const char *csv_path = ecm_runtime_config().profile_ops_file.c_str();
    std::ofstream out(csv_path, std::ios::out | std::ios::app);
    if (!out.is_open()) {
        ecm_ts_fprintf(stderr, "ECM_PROFILE_OPS: failed to open %s for append\n", csv_path);
        return;
    }
    if (out.tellp() == std::streampos(0)) {
        out << "curves,s_num_bits,kernel_bits_processed,batches,gputime_ms,double_add_calls,"
               "mp_add_mod,mp_sub_mod,mont_mul_priv,mont_sqr_priv,mont_normalize,"
               "special_mult_ui32,mp_shift_left_1_mod\n";
    }
    out << curves << "," << s_num_bits << "," << c.kernel_bits_processed << "," << batches_complete
        << "," << gputime_ms << "," << c.double_add_calls << "," << c.mp_add_mod << ","
        << c.mp_sub_mod << "," << c.mont_mul_priv << "," << c.mont_sqr_priv << ","
        << c.mont_normalize << "," << c.special_mult_ui32 << "," << c.mp_shift_left_1_mod
        << "\n";
}


// Store P=(2:1), 2P=(9:8+sigma/2^26) directly in the Montgomery domain.
// Consecutive seeds differ by the same reduced increment R/2^26.
static void initialize_rows(uint32_t* data, mpz_srcptr n, uint32_t curves,
                            uint32_t sigma, uint32_t limbs) {
    const auto bits = limbs * 32u;
    ecm_edwards::Integer value, step, z;
    ecm_from_mpz(n, data, limbs);
    const uint32_t fixed[] = {2, 1, 9};
    for (unsigned i = 0; i < 3; ++i) {
        mpz_set_ui(value.v, fixed[i]);
        ecm_to_montgomery(data + (i + 1) * limbs, value.v, n, bits, limbs);
    }
    mpz_setbit(step.v, bits - 26);
    mpz_mod(step.v, step.v, n);
    mpz_setbit(z.v, bits + 3);
    mpz_addmul_ui(z.v, step.v, sigma);
    mpz_mod(z.v, z.v, n);
    for (uint32_t i = 0; i < curves; ++i) {
        auto* row = data + 5ull * i * limbs;
        if (i) {
            std::copy_n(data, 4 * limbs, row);
            mpz_add(z.v, z.v, step.v);
            if (mpz_cmp(z.v, n) >= 0) mpz_sub(z.v, z.v, n);
        }
        ecm_from_mpz(z.v, row + 4 * limbs, limbs);
    }
}

// A24 = sigma / 2^32. For odd N test the three singular cases after
// clearing the denominator. The largest numerator is below 2^36.
static bool degenerate_param3(mpz_srcptr n, uint32_t sigma) {
    if (mpz_sizeinbase(n, 2) > 36) return false;
    ecm_edwards::Integer t, scale;
    mpz_setbit(scale.v, 32);
    mpz_set_ui(t.v, sigma);
    if (mpz_divisible_p(t.v, n)) return true;
    mpz_sub_ui(t.v, scale.v, sigma);
    if (mpz_divisible_p(t.v, n)) return true;
    mpz_set_ui(t.v, sigma);
    mpz_mul_2exp(t.v, t.v, 3);
    mpz_add(t.v, t.v, scale.v);
    return mpz_divisible_p(t.v, n) != 0;
}

static int process_results(ecm_stage1::ComputationResult& result, mpz_srcptr n,
                           const uint32_t* data, uint32_t limbs, uint32_t curves, uint32_t sigma) {
    using ecm_stage1::CurveKind;
    // R is a unit modulo odd n. X*R / (Z*R) and gcd(Z*R, n) therefore give
    // the canonical point and factor without four per-curve REDC conversions.
    ecm_edwards::Integer x, z, divisor, initial_x, initial_z;
    mpz_setbit(initial_z.v, 32u * limbs);
    mpz_mod(initial_z.v, initial_z.v, n);
    mpz_mul_ui(initial_x.v, initial_z.v, 2);
    mpz_mod(initial_x.v, initial_x.v, n);
    const auto& config = ecm_runtime_config();
    int status = ECM_NO_FACTOR_FOUND;
    unsigned unchanged = 0, invalid = 0;
    result.curves.resize(curves);
    for (uint32_t i = 0; i < curves; ++i) {
        const uint32_t* row = data + 5ull * i * limbs;
        ecm_to_mpz(x.v, row, limbs);
        if (mpz_cmp(x.v, n) != 0) {
            ecm_ts_fprintf(stderr, "GPU: curve %u modulus mismatch\n", i);
            return ECM_ERROR;
        }
        const auto seed = sigma + i;
        if (degenerate_param3(n, seed)) {
            result.set_curve(i, CurveKind::Degenerate, nullptr, seed);
            continue;
        }
        ecm_to_mpz(x.v, row + limbs, limbs);
        ecm_to_mpz(z.v, row + 2 * limbs, limbs);
        if (mpz_cmp(x.v, initial_x.v) == 0 && mpz_cmp(z.v, initial_z.v) == 0 && ++unchanged < 10)
            ecm_ts_fprintf(stderr, "GPU: curve %u may not have computed (still at initial point)\n", i);

        auto& curve = result.curves[i];
        curve.sigma = seed;
        if (mpz_invert(curve.value, z.v, n)) {
            mpz_mul(curve.value, curve.value, x.v);
            mpz_mod(curve.value, curve.value, n);
            curve.kind = CurveKind::Stage2Point;
            continue;
        }
        mpz_gcd(curve.value, z.v, n);
        if (mpz_cmp(curve.value, n) == 0) {
            result.set_curve(i, CurveKind::CompletedWithoutPoint, nullptr, seed);
            continue;
        }
        if (config.verify_gpu_results) {
            mpz_gcd(divisor.v, z.v, n);
            if (!ecm_stage1::validate_stage1_factor(n, curve.value) || mpz_cmp(divisor.v, curve.value)) {
                ecm_ts_fprintf(stderr, "GPU verify: curve %u invalid factor, sigma=%u\n", i, seed);
                ++invalid;
                if (config.verify_gpu_strict) return ECM_ERROR;
                continue;
            }
        }
        curve.kind = CurveKind::Factor;
        status = ECM_FACTOR_FOUND_STEP1;
        ecm_ts_fprintf(stderr, "GPU: factor found in Step 1 with curve %u (-sigma %d:%u)\n",
                       i, ECM_PARAM_BATCH_32BITS_D, seed);
    }
    return unchanged > 2 || invalid ? ECM_ERROR : status;
}

extern "C" int gpu_prepare_opencl(size_t n_log2, int verbose, const char *gpu_mul_path,
                                  const char *gpu_sqr_path, const char *gpu_add_path,
                                  const char *gpu_sub_path,
                                  const char *gpu_special_mult_path) {
    auto& program = param3::worker_program();
    param3::Plan plan;
    const param3::Operators ops{gpu_mul_path, gpu_sqr_path, gpu_add_path, gpu_sub_path, gpu_special_mult_path};
    return program.select(ecm_runtime_config().device_index, n_log2, ops, plan)
            && program.prepare(plan, verbose) ? ECM_NO_FACTOR_FOUND : ECM_ERROR;
}

namespace {
using Buffer = std::unique_ptr<std::remove_pointer_t<cl_mem>, decltype(&clReleaseMemObject)>;
using std::chrono::steady_clock;

// Before the four-limb tier existed, small moduli used R = 2^192.
// Restore both the completed prefix and the active pair in R = 2^128.
// N is odd. Multiplication by 2^-64 preserves each affine point and gcd.
void narrow_checkpoint(uint32_t* dst, const uint32_t* src, size_t count, mpz_srcptr n) {
    ecm_edwards::Integer scale, x;
    mpz_setbit(scale.v,64);
    mpz_invert(scale.v,scale.v,n);
    for (size_t i = 0; i < count; ++i, dst += 20, src += 30) {
        std::copy_n(src,4,dst);
        for (unsigned slot = 1; slot < 5; ++slot) {
            ecm_to_mpz(x.v,src + slot*6,6);
            mpz_mul(x.v,x.v,scale.v);
            mpz_mod(x.v,x.v,n);
            ecm_from_mpz(x.v,dst + slot*4,4);
        }
    }
}

// Host rows are a contiguous prefix of finished endpoints and one active batch.
// Device memory, the kernel's lane count and the sigma argument cover only that batch.
struct LadderTask {
    ecm_stage1_checkpoint::Context& checkpoint;
    const char* filename;
    mpz_srcptr modulus;
    cl_mem scalar;
    uint32_t* rows;
    uint32_t total, first, np0;
    uint64_t scalar_bits;
    unsigned long checkpoint_ms;
    int verbose;
    bool tuning;
    steady_clock::time_point start = steady_clock::now(), last_checkpoint = start, last_report = start;
    uint64_t active_ns = 0, wall_ns = 0, iterations = 0, dispatches = 0;
    unsigned speed_width = 0;
    ecm_stage1_gpu_progress::SpeedWindow speed{};
    opencl_dump_ctx_t dump{};

    int run(const param3::Plan& plan, unsigned offset, unsigned curves, uint64_t s_partial,
            int batches_complete, bool ckpt_loaded, bool announce);
};

int LadderTask::run(const param3::Plan& plan, unsigned offset, unsigned curves, uint64_t s_partial,
                    int batches_complete, bool ckpt_loaded, bool announce) {
    auto& program = param3::worker_program();
    auto& ctx = program.context();
    const auto& build = plan.build;
    const auto limbs = build.limbs;
    const auto BITS = limbs * 32u;
    const auto tpi = build.tpi;
    const size_t data_size = size_t(curves) * 5 * limbs * sizeof(uint32_t);
    auto* data = rows + size_t(offset) * 5 * limbs;
    const auto sigma = first + offset;
    const auto N = modulus;
    const auto n_log2 = mpz_sizeinbase(N,2);
    const int device_index = ecm_runtime_config().device_index;
    const auto s_num_bits = scalar_bits;
    const auto checkpoint_interval_ms = checkpoint_ms;
    if (!ckpt_loaded) initialize_rows(data,N,curves,sigma,limbs);
    if (!tuning && speed_width != curves) {
        // Per-lane progress cannot divide an earlier, wider sample by the new tail width.
        if (speed_width) speed = ecm_stage1_gpu_progress::SpeedWindow{};
        speed_width = curves;
    }
    cl_int err = CL_SUCCESS;
    Buffer rows_buffer(clCreateBuffer(ctx.ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
        data_size, data, &err), clReleaseMemObject);
    if (!rows_buffer || err != CL_SUCCESS) return ECM_ERROR;
    const cl_mem gpu_s_bits = scalar, gpu_data = rows_buffer.get();
    const auto t_global_start = steady_clock::now();
    uint64_t batch_size = 10;
    const auto active_kernel = program.kernel();
    const bool profile = !tuning && ecm_runtime_config().profile_ops;
    bool timing_valid = profile;
    cl_ulong kernel_ns = 0;
    const cl_uint count_arg = curves, sigma_arg = sigma, np0_arg = np0, limbs_arg = limbs;
    err = clSetKernelArg(active_kernel, 0, sizeof(cl_mem), &gpu_s_bits);
    err |= clSetKernelArg(active_kernel, 1, sizeof(cl_ulong), &s_num_bits);
    err |= clSetKernelArg(active_kernel, 4, sizeof(cl_mem), &gpu_data);
    err |= clSetKernelArg(active_kernel, 5, sizeof(cl_uint), &count_arg);
    err |= clSetKernelArg(active_kernel, 6, sizeof(cl_uint), &sigma_arg);
    err |= clSetKernelArg(active_kernel, 7, sizeof(cl_uint), &np0_arg);
    err |= clSetKernelArg(active_kernel, 8, sizeof(cl_uint), &limbs_arg);
    if (err != CL_SUCCESS) {
        ecm_ts_fprintf(stderr, "OpenCL PARAM3: cannot bind batch inputs (%d)\n", err);
        return ECM_ERROR;
    }
    const size_t local_wg = plan.group_size(), global = plan.global_size(curves,program.preferred_multiple());
    const size_t* local_ptr = local_wg ? &local_wg : nullptr;
    if (!tuning && announce) {
        ecm_ts_fprintf(stdout, "GPU: sigma=%u (param %d, %u curves)%s\n",
                       sigma, ECM_PARAM_BATCH_32BITS_D, curves,
                       ckpt_loaded ? " [restored from checkpoint]" : " [computed]");
        ecm_ts_fprintf(stdout, "GPU: OpenCL<%u limbs, %zu WI> kernel, %zu-bit N, s=%llu bits, np0=0x%08x\n",
                       limbs, global, n_log2, (unsigned long long)s_num_bits, np0);
        ecm_ts_fprintf(stdout, "GPU: stage1 operators: mul=%s, sqr=%s, add=%s, sub=%s, special_mult=%s "
                       "extra_normalize=%d wide_inputs=%d\n",
                       build.mul->id, build.sqr->id, build.add->cl_name, build.sub->cl_name, build.special_mult->cl_name,
                       build.stage1_force_normalize, int(build.wide_inputs));
        if (checkpoint_interval_ms > 0) {
            ecm_ts_fprintf(stderr, "Checkpoint autosave interval: %.0f seconds\n",
                           checkpoint_interval_ms / 1000.0);
        } else {
            ecm_ts_fprintf(stderr, "Checkpoint autosave disabled\n");
        }
        fflush(stdout);

        ecm_stage1::log_execution_details(ecm_stage1::CurveModel::Montgomery, 3, "opencl",
            "algorithm=param3 field_mul=" + std::string(build.mul->id) + " field_sqr=" + build.sqr->id +
            " kernel_weight=" + std::to_string(BITS) +
            " tpi=" + std::to_string(tpi) +
            " kernel=" + (build.local ? "local" : "global") +
            " workgroup=" + (local_ptr ? std::to_string(local_wg) : "auto") +
            " chain=ladder iter_total=" + std::to_string(s_num_bits - 1) + " modulus_bits=" + std::to_string(n_log2) +
            " device=" + std::to_string(device_index) +
            " curves=" + std::to_string(curves) +
            " ckpt_ms=" + std::to_string(checkpoint_interval_ms) +
            " resume=" + std::to_string(ckpt_loaded));
    }
    const bool sync_each_batch = !tuning && (dump.enabled || ecm_runtime_config().sync_each_batch);

    if (!sync_each_batch && plan.ns_per_step > 0) {
        const double target_ms = checkpoint_interval_ms ? std::min(5.0, double(checkpoint_interval_ms)) : 5.0;
        batch_size = uint64_t(std::clamp(target_ms * 1e6 / plan.ns_per_step, 1.0, 1024.0));
    }
    const auto active_start = active_ns;
    const auto initial_batches = batches_complete;
    const auto initial_cursor = s_partial;
    auto save_progress = [&]() {
        const auto status = clEnqueueReadBuffer(ctx.queue, gpu_data, CL_TRUE, 0, data_size, data,
                                                 0, nullptr, nullptr);
        if (status != CL_SUCCESS) {
            ecm_ts_fprintf(stderr, "Warning: checkpoint GPU readback failed (%d)\n", status);
            return false;
        }
        opencl_ecm_checkpoint_header_t header{};
        header.magic = OPENCL_ECM_CHECKPOINT_MAGIC;
        header.version = curves == total ? OPENCL_ECM_CHECKPOINT_VERSION : OPENCL_ECM_SPLIT_CHECKPOINT_VERSION;
        header.reserved = offset;
        header.s_partial = s_partial;
        header.s_num_bits = s_num_bits;
        header.batches_complete = batches_complete;
        header.curves = total;
        header.sigma = first;
        header.BITS = BITS;
        header.TPI = tpi;
        header.gpu_param = 3;
        header.data_size = size_t(offset + curves) * 5 * limbs * sizeof(uint32_t);
        header.timestamp = time(nullptr);
        return opencl_ecm_checkpoint_save(checkpoint, filename, &header, rows, header.data_size)
               == ECM_NO_FACTOR_FOUND;
    };
    auto dump_state = [&](const char* phase, int batch, uint64_t cursor, uint64_t count) {
        std::vector<uint32_t> copy(data, data + data_size / sizeof(uint32_t));
        ecm_curves_from_montgomery(copy.data(), curves, limbs, N, np0);
        dump_opencl_state_rows(dump, phase, batch, cursor, count, sigma, curves, BITS,
                               tpi, copy.data(), limbs);
    };
    while (s_partial < s_num_bits) {
        const uint64_t this_batch = std::min(batch_size, s_num_bits - s_partial);
        if (dump.enabled) dump_state("begin", batches_complete, s_partial, this_batch);

        const cl_ulong start_bit = s_partial, bit_count = this_batch;
        err = clSetKernelArg(active_kernel, 2, sizeof(cl_ulong), &start_bit);
        err |= clSetKernelArg(active_kernel, 3, sizeof(cl_ulong), &bit_count);
        if (err != CL_SUCCESS) {
            ecm_ts_fprintf(stderr, "clSetKernelArg failed\n");
            break;
        }

        cl_event event = nullptr;
        auto t0 = steady_clock::now();
        err = clEnqueueNDRangeKernel(ctx.queue, active_kernel, 1, nullptr, &global, local_ptr, 0,
                                     nullptr, timing_valid ? &event : nullptr);
        if (err != CL_SUCCESS) {
            ecm_ts_fprintf(stderr, "kernel enqueue failed (%d)\n", err);
            break;
        }
        err = clFinish(ctx.queue);
        const auto finished = steady_clock::now();
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(finished - t0).count();
        if (event) {
            cl_ulong begin = 0, end = 0;
            auto stamp = [&](cl_profiling_info field, cl_ulong& ns) {
                return clGetEventProfilingInfo(event, field, sizeof(ns), &ns, nullptr) == CL_SUCCESS;
            };
            timing_valid = stamp(CL_PROFILING_COMMAND_START, begin) &&
                           stamp(CL_PROFILING_COMMAND_END, end) && end >= begin;
            if (timing_valid) kernel_ns += end - begin;
            clReleaseEvent(event);
        }
        if (err != CL_SUCCESS) {
            ecm_ts_fprintf(stderr, "kernel wait failed (%d)\n", err);
            break;
        }

        active_ns += ns;
        if (sync_each_batch) {
            err = clEnqueueReadBuffer(ctx.queue, gpu_data, CL_TRUE, 0, data_size, data, 0,
                                      nullptr, nullptr);
            if (err != CL_SUCCESS) break;
            if (dump.enabled) dump_state("end", batches_complete + 1, s_partial + this_batch, this_batch);
        }

        auto t1 = steady_clock::now();
        const double batch_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (!sync_each_batch) {
            batch_size = param3::next_batch_bits(this_batch, batch_ms, checkpoint_interval_ms);
        } else {
            // Preserve diagnostic sampling cadence for state dumps and synchronized replay.
            if (batch_ms < 80.0) batch_size = 11 * batch_size / 10;
            else if (batch_ms > 120.0) batch_size = std::max<uint64_t>(10, 9 * batch_size / 10);
        }

        s_partial += this_batch;
        if (batches_complete < INT32_MAX) ++batches_complete;
        ++dispatches;

        if (checkpoint_interval_ms > 0) {
            const auto now_wall = steady_clock::now();
            const auto since_last_ckpt_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                                now_wall - last_checkpoint)
                                                .count();
            if (since_last_ckpt_ms >= (long long)checkpoint_interval_ms && save_progress())
                last_checkpoint = now_wall;
        }

        if (!tuning) {
            speed.add(double(this_batch) * curves, double(ns) / 1e6);
            const auto steps = s_num_bits - 1;
            const auto done = steps * offset + (s_partial - 1) * curves;
            if (done == steps * total || finished - last_report >= std::chrono::seconds(1)) {
                const auto delta = done / total - (done - this_batch * curves) / total;
                const auto text = ecm_stage1_gpu_progress::line(
                    100.0 * double(done) / double(steps * total), done / total, delta, "bits",
                    speed.per_curve(steps,1), std::chrono::duration<double>(finished-start).count(),
                    speed.remaining(steps * total,done), speed.speed() * 1000 / curves);
                ecm_ts_fprintf(stdout, "%s\n", text.c_str());
                std::fflush(stdout);
                last_report = finished;
            }
        }

        // ── Ctrl+C → break early ─────────────────────────────────────
        if (ecm_stage1_stop_requested()) break;
    }

    // ── Ctrl+C: save checkpoint before normal exit ─────────────────────
    if (ecm_stage1_stop_requested()) {
        if (tuning) return ECM_ERROR;
        ecm_ts_fprintf(stderr, "\nInterrupted — saving checkpoint before exit...\n");
        fflush(stderr);
        if (err == CL_SUCCESS && !save_progress())
            ecm_ts_fprintf(stderr, "OpenCL: interrupted checkpoint save failed\n");
        return ECM_ERROR;
    }

    if (err == CL_SUCCESS && (!sync_each_batch || s_partial == initial_cursor)) {
        err = clEnqueueReadBuffer(ctx.queue, gpu_data, CL_TRUE, 0, data_size, data, 0,
                                  nullptr, nullptr);
        if (err != CL_SUCCESS) {
            ecm_ts_fprintf(stderr, "final GPU readback failed (%d)\n", err);
        }
    }

    auto t_global_end = steady_clock::now();
    const auto elapsed_ms = std::chrono::duration<float, std::milli>(t_global_end - t_global_start).count();
    wall_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(t_global_end - t_global_start).count();
    const uint64_t kernel_bits_processed = s_partial - initial_cursor;
    if (profile) {
        if (timing_valid)
            ecm_ts_fprintf(stdout, "ECM_PROFILE_OPS: device_kernel_ms=%.6f\n", double(kernel_ns) / 1e6);
        const ecm_ops_profile_counts_t counts =
            compute_ops_profile_counts(kernel_bits_processed, curves, build.stage1_force_normalize != 0);
        emit_ops_profile(counts, curves, s_num_bits, batches_complete - initial_batches, elapsed_ms, verbose);
    }

    if (err != CL_SUCCESS) return ECM_ERROR;
    iterations += curves * kernel_bits_processed;
    if (!tuning && total != curves && (announce || offset + curves == total))
        ecm_ts_fprintf(stdout, "stage1_param3_batch_complete: completed=%u total=%u curves=%u active_ns=%llu wall_ms=%.6f\n",
                       offset+curves,total,curves,(unsigned long long)(active_ns-active_start),double(elapsed_ms));
    return ECM_NO_FACTOR_FOUND;
}
} // namespace

int param3::execute(ecm_stage1_checkpoint::Context& checkpoint, ecm_stage1::ComputationResult& result,
                    mpz_srcptr N, mpz_srcptr s, uint32_t curves, uint32_t& first,
                    unsigned long checkpoint_interval_ms, float& elapsed_ms, int verbose, Operators ops,
                    const Plan* selected, Trial* trial, const BatchSelector& select) {
    if (mpz_cmp_ui(N, 1) <= 0 || mpz_even_p(N)) return ECM_ERROR;
    uint32_t sigma = first;
    if (!ecm_stage1::montgomery_sigma_batch_fits(sigma, curves, 3)) {
        ecm_ts_fprintf(stderr, "Invalid sigma/curves range\n");
        return ECM_ERROR;
    }

    const size_t n_log2 = mpz_sizeinbase(N, 2);

    const int device_index = ecm_runtime_config().device_index;
    auto& program = param3::worker_program();
    param3::Plan plan;
    if (selected) plan = *selected;
    else if (!program.select(device_index, n_log2, ops, plan)) return ECM_ERROR;
    auto& ctx = program.context();
    const auto limbs = plan.build.limbs;
    const auto BITS = limbs * 32u;
    if (!curves || curves > UINT32_MAX / (5u * limbs) || mpz_sgn(s) <= 0)
        return ECM_ERROR; // The kernel indexes the five slots with 32-bit offsets.
    const size_t data_size = size_t(curves) * 5 * limbs * sizeof(uint32_t);
    const uint64_t s_num_bits = mpz_sizeinbase(s, 2);
    std::vector<uint32_t> scalar((s_num_bits + 31) / 32);
    mpz_export(scalar.data(), nullptr, -1, sizeof(uint32_t), 0, 0, s);

    const auto ckpt_filename_storage = trial ? std::string{} : opencl_ecm_checkpoint_filename(checkpoint, N);
    const char* ckpt_filename = ckpt_filename_storage.c_str();
    using Rows = std::unique_ptr<uint32_t, decltype(&std::free)>;
    Rows rows(nullptr, &std::free);
    uint64_t s_partial = 1;
    int batches_complete = 0;
    unsigned offset = 0, restored = 0;
    for (const auto& candidate : trial ? std::vector<std::string>{} : checkpoint.candidates(ckpt_filename)) {
        opencl_ecm_checkpoint_header_t h{};
        uint32_t* raw = nullptr;
        size_t bytes = 0;
        if (opencl_ecm_checkpoint_load(checkpoint, candidate.c_str(), &h, &raw, &bytes)
                != ECM_NO_FACTOR_FOUND) continue;
        Rows saved(raw, &std::free);
        const bool split = h.version == OPENCL_ECM_SPLIT_CHECKPOINT_VERSION;
        const unsigned completed = split ? h.reserved : 0;
        const bool narrow = h.BITS == 192 && BITS == 128;
        const auto saved_limbs = narrow ? 6u : limbs;
        const size_t stride = 5 * saved_limbs * sizeof(uint32_t);
        const size_t stored = bytes / stride;
        if (h.curves != curves || h.s_num_bits != s_num_bits || !h.s_partial ||
            h.s_partial > s_num_bits || h.batches_complete < 0 ||
            h.gpu_param != 3 || !ecm_stage1::montgomery_sigma_batch_fits(h.sigma, curves, 3) ||
            h.BITS != saved_limbs * 32 || bytes % stride || stored <= completed || stored > curves ||
            (!split && stored != curves) || !param3::valid_tpi(saved_limbs, h.TPI)) {
            ocl_log_verbose(verbose, "Checkpoint parameters mismatch, skipping %s\n", candidate.c_str());
            continue;
        }
        // Check the embedded modulus before committing any restored identity or cursor.
        std::vector<uint32_t> modulus(saved_limbs);
        ecm_from_mpz(N, modulus.data(), saved_limbs);
        bool match = true;
        for (size_t i = 0; i < stored && match; ++i)
            match = std::equal(modulus.begin(), modulus.end(), raw + i * 5 * saved_limbs);
        if (!match) continue;
        if (!narrow && bytes == data_size) rows = std::move(saved);
        else {
            rows.reset(static_cast<uint32_t*>(std::malloc(data_size)));
            if (!rows) return ECM_ERROR;
            if (narrow) narrow_checkpoint(rows.get(),raw,stored,N);
            else std::memcpy(rows.get(),raw,bytes);
        }
        offset = completed;
        restored = unsigned(stored) - completed;
        sigma = static_cast<uint32_t>(h.sigma);
        s_partial = h.s_partial;
        batches_complete = h.batches_complete;
        if (!select && !narrow) plan.build.tpi = h.TPI;
        if (candidate != ckpt_filename) {
            checkpoint.mark_bad_primary(ckpt_filename);
            ecm_ts_fprintf(stderr, "Restored Stage1 backup: %s\n", candidate.c_str());
        }
        ecm_ts_fprintf(stderr, "Resuming from checkpoint: s_partial=%llu/%llu\n",
                       (unsigned long long)s_partial, (unsigned long long)s_num_bits);
        break;
    }
    const auto next_run = [&]() {
        if (select) return select(curves-offset,restored,plan);
        return BatchRun{restored ? restored : curves-offset};
    };
    auto run = next_run();
    if (!run.width || !program.prepare(plan,verbose)) return ECM_ERROR;
    const bool ckpt_loaded = bool(rows);
    const uint32_t np0 = ecm_find_np0(N);
    if (!ckpt_loaded) {
        if (!trial && opencl_ecm_selftest_montgomery(N, BITS) != 0) return ECM_ERROR;
        if (!trial && !program.check_multiply(N, np0))
            ecm_ts_fprintf(stderr, "GPU: warning: mont.cl mul self-test failed\n");
        rows.reset(static_cast<uint32_t*>(std::malloc(data_size)));
        if (!rows) return ECM_ERROR;
    }
    uint32_t* data = rows.get();
    cl_int err = CL_SUCCESS;
    Buffer scalar_buffer(clCreateBuffer(ctx.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
        scalar.size() * sizeof(uint32_t), scalar.data(), &err), clReleaseMemObject);
    if (!scalar_buffer || err != CL_SUCCESS) return ECM_ERROR;
    LadderTask task{checkpoint,ckpt_filename,N,scalar_buffer.get(),data,curves,sigma,np0,s_num_bits,
                    checkpoint_interval_ms,verbose,trial != nullptr};
    if (!trial) opencl_dump_begin(task.dump,verbose);
    unsigned batches = 0;
    bool announce = true;
    while (offset < curves) {
        const auto width = run.width;
        if (!width || !run.repeats || run.repeats > (curves-offset)/width || plan.build.limbs != limbs) return ECM_ERROR;
        if (task.run(plan,offset,width,s_partial,batches_complete,restored != 0,announce) == ECM_ERROR)
            return ECM_ERROR;
        offset += width;
        ++batches;
        if (offset == curves) break;
        s_partial = 1;
        batches_complete = 0;
        restored = 0;
        announce = --run.repeats == 0;
        if (announce) run = next_run();
    }
    opencl_dump_end(task.dump);
    elapsed_ms = float(double(task.wall_ns) / 1e6);
    if (trial) {
        trial->active_ns = task.active_ns;
        trial->wall_ns = task.wall_ns;
        trial->rows.assign(data, data + data_size / sizeof(uint32_t));
        return ECM_NO_FACTOR_FOUND;
    }
    first = sigma;
    const auto status = process_results(result,N,data,limbs,curves,sigma);
    if (status != ECM_ERROR) {
        const double rate = task.active_ns ? double(task.iterations)*1e9/task.active_ns : 0;
        ecm_ts_fprintf(stdout, "stage1_param3_timing: curves=%u scalar_bits=%llu steps=%llu dispatches=%llu"
                       " active_ns=%llu wall_ms=%.6f iter_per_s=%.3f resume=%d batches=%u iterations=%llu\n",
                       curves, (unsigned long long)s_num_bits, (unsigned long long)(task.iterations/curves),
                       (unsigned long long)task.dispatches, (unsigned long long)task.active_ns, double(elapsed_ms),
                       rate, int(ckpt_loaded), batches, (unsigned long long)task.iterations);
    }
    return status;
}

// Compatibility entry for callers using the old factor/flag arrays.
extern "C" int cgbn_ecm_stage1(void* context, mpz_t* factors, int* found, const mpz_t n,
                              const mpz_t scalar, uint32_t curves, uint32_t* first,
                              unsigned long interval, float* elapsed, int verbose,
                              const char* mul, const char* sqr, const char* add,
                              const char* sub, const char* short_mul) {
    if (!context || !factors || !found || !first || !elapsed) return ECM_ERROR;
    ecm_stage1::ComputationResult result;
    const auto status = param3::execute(*static_cast<ecm_stage1_checkpoint::Context*>(context),
        result, n, scalar, curves, *first, interval, *elapsed, verbose, {mul, sqr, add, sub, short_mul});
    if (status != ECM_ERROR) {
        for (uint32_t i = 0; i < curves; ++i) {
            mpz_swap(factors[i], result.curves[i].value);
            found[i] = result.curves[i].kind == ecm_stage1::CurveKind::Factor
                           ? ECM_FACTOR_FOUND_STEP1 : ECM_NO_FACTOR_FOUND;
        }
    }
    return status;
}

int opencl_ecm_stage1(void* checkpoint_context, mpz_t *factors,
                      int *array_found,
                      const mpz_t n,
                      const mpz_t s,
                      uint32_t curves,
                      uint32_t *sigma,
                      unsigned long checkpoint_interval_ms,
                      float *gputime,
                      int verbose,
                      const char *gpu_mul_path,
                      const char *gpu_sqr_path,
                      const char *gpu_add_path,
                      const char *gpu_sub_path,
                      const char *gpu_special_mult_path)
{
    if (factors == nullptr || array_found == nullptr || sigma == nullptr || gputime == nullptr) {
        return -1;
    }

    if (mpz_cmp_ui(n, 1) <= 0 || mpz_divisible_2exp_p(n, 1)) {
        return -2;
    }

    return cgbn_ecm_stage1(checkpoint_context, factors,
                           array_found,
                           n,
                           s,
                           curves,
                           sigma,
                           checkpoint_interval_ms,
                           gputime,
                           verbose,
                           gpu_mul_path,
                           gpu_sqr_path,
                           gpu_add_path,
                           gpu_sub_path,
                           gpu_special_mult_path);
}
