#pragma once

#include <stdint.h>
#include <gmp.h>
#include <ecm/cuda/cgbn.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

#include "eds_coop_kernels.cuh"
#include "eds_coop_tier_table.h"

namespace ecm_cuda_eds {

namespace {

inline cudaStream_t as_stream(void* s) { return static_cast<cudaStream_t>(s); }

inline void check_launch(const char* name) {
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(name) + ": " + cudaGetErrorString(err));
    }
}

template <int W, int T>
struct CoopTierImpl {
    static constexpr int tpb = 128;
    static constexpr uint64_t per_blk = tpb / T;

    static unsigned grid(uint64_t count) {
        return static_cast<unsigned>((count + per_blk - 1) / per_blk);
    }

    static void setup(EdsModulusDev m, uint64_t curves, unsigned long long* d_cv, void* s) {
        coop::eds_coop_setup_kernel<W, T><<<grid(curves), tpb, 0, as_stream(s)>>>(m, curves, d_cv);
        check_launch("eds_coop_setup_kernel");
    }

    static void psi(EdsModulusDev m, uint64_t curves, uint64_t nk, const int64_t* d_ks,
                    const unsigned long long* d_cv, EdsOpd out, void* s) {
        coop::eds_coop_psi_kernel<W, T><<<grid(curves * nk), tpb, 0, as_stream(s)>>>(
            m, curves, nk, d_ks, d_cv, out);
        check_launch("eds_coop_psi_kernel");
    }

    static void rec(EdsModulusDev m, uint64_t curves, uint64_t ch, uint64_t lc, uint64_t total_len,
                    const unsigned long long* d_A, const unsigned long long* d_B,
                    const unsigned long long* d_st, uint64_t st_sc,
                    unsigned long long* d_num, unsigned long long* d_den,
                    unsigned long long* d_q_out, void* s) {
        coop::eds_coop_rec_kernel<W, T><<<grid(curves * ch), tpb, 0, as_stream(s)>>>(
            m, curves, ch, lc, total_len, d_A, d_B, d_st, st_sc, d_num, d_den, d_q_out);
        check_launch("eds_coop_rec_kernel");
    }

    static void vop(EdsModulusDev m, int mode, uint64_t curves, uint64_t len,
                    EdsOpd r, EdsOpd a, EdsOpd b, int alt, void* s) {
        coop::eds_coop_vop_kernel<W, T><<<grid(curves * len), tpb, 0, as_stream(s)>>>(
            m, mode, curves, len, r, a, b, alt);
        check_launch("eds_coop_vop_kernel");
    }

    static void inv_split(EdsModulusDev m, uint64_t curves, uint64_t len,
                          EdsOpd out, EdsOpd inv, EdsOpd num, EdsOpd den, EdsOpd q_inv, void* s) {
        coop::eds_coop_inv_split_kernel<W, T><<<grid(curves * len), tpb, 0, as_stream(s)>>>(
            m, curves, len, out, inv, num, den, q_inv);
        check_launch("eds_coop_inv_split_kernel");
    }

    static void tree(EdsModulusDev m, int mode, uint64_t count, const unsigned long long* d_a,
                     uint64_t na, unsigned long long* d_b, unsigned long long* d_out, void* s) {
        coop::eds_coop_tree_kernel<W, T><<<grid(count), tpb, 0, as_stream(s)>>>(
            m, mode, count, d_a, na, d_b, d_out);
        check_launch("eds_coop_tree_kernel");
    }

    static void seg_inv_up(EdsModulusDev m, uint64_t count, uint64_t seg,
                           const unsigned long long* d_vals,
                           unsigned long long* d_pre, unsigned long long* d_seg_prod, void* s) {
        const uint64_t nseg = (count + seg - 1) / seg;
        coop::eds_coop_seg_inv_up_kernel<W, T><<<grid(nseg), tpb, 0, as_stream(s)>>>(
            m, count, seg, d_vals, d_pre, d_seg_prod);
        check_launch("eds_coop_seg_inv_up_kernel");
    }

    static void seg_inv_down(EdsModulusDev m, uint64_t count, uint64_t seg,
                             unsigned long long* d_vals,
                             const unsigned long long* d_pre, const unsigned long long* d_seg_inv,
                             void* s) {
        const uint64_t nseg = (count + seg - 1) / seg;
        coop::eds_coop_seg_inv_down_kernel<W, T><<<grid(nseg), tpb, 0, as_stream(s)>>>(
            m, count, seg, d_vals, d_pre, d_seg_inv);
        check_launch("eds_coop_seg_inv_down_kernel");
    }

    static void scan(EdsModulusDev m, int mode, uint64_t curves, uint64_t ch, uint64_t lch,
                     uint64_t len, EdsOpd v, unsigned long long* d_tot, void* s) {
        const uint64_t total = (mode == 0) ? (curves * ch) : (curves * len);
        coop::eds_coop_scan_kernel<W, T><<<grid(total), tpb, 0, as_stream(s)>>>(
            m, mode, curves, ch, lch, len, v, d_tot);
        check_launch("eds_coop_scan_kernel");
    }

    static void schoolbook_mp(EdsModulusDev m, uint64_t curves,
                              const unsigned long long* d_u, uint64_t u_sc, uint64_t n1,
                              const unsigned long long* d_ker, uint64_t ker_sc,
                              unsigned long long* d_out, uint64_t out_sc, uint64_t M, void* s) {
        coop::eds_coop_schoolbook_mp_kernel<W, T><<<grid(curves * M), tpb, 0, as_stream(s)>>>(
            m, curves, d_u, u_sc, n1, d_ker, ker_sc, d_out, out_sc, M);
        check_launch("eds_coop_schoolbook_mp_kernel");
    }

    static const CoopTierOps* ops() {
        static const CoopTierOps table = {
            &setup, &psi, &rec, &vop, &inv_split, &tree,
            &seg_inv_up, &seg_inv_down, &scan, &schoolbook_mp
        };
        return &table;
    }
};

}  // namespace
}  // namespace ecm_cuda_eds
