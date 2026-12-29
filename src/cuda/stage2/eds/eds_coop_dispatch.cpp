#include "eds_coop_tier_table.h"

#include <stdexcept>

namespace ecm_cuda_eds {

namespace {

const CoopTierOps* resolve_tier(int nw) {
    if (nw <= 32)  return get_coop_tier_lo(nw);
    if (nw <= 160) return get_coop_tier_mid(nw);
    if (nw <= 256) return get_coop_tier_hi(nw);
    throw std::runtime_error("Unsupported CUDA EDS cooperative nw > 256");
}

}  // namespace

void launch_eds_setup(int, EdsModulusDev mod, uint64_t curves, unsigned long long* d_cv, void* stream) {
    if (curves == 0) return;
    resolve_tier(mod.nw)->setup(mod, curves, d_cv, stream);
}

void launch_eds_psi(int, EdsModulusDev mod, uint64_t curves, uint64_t nk,
                    const int64_t* d_ks, const unsigned long long* d_cv, EdsOpd out, void* stream) {
    if (curves * nk == 0) return;
    resolve_tier(mod.nw)->psi(mod, curves, nk, d_ks, d_cv, out, stream);
}

void launch_eds_rec(int, EdsModulusDev mod, uint64_t curves, uint64_t ch, uint64_t lc,
                    uint64_t total_len, const unsigned long long* d_A, const unsigned long long* d_B,
                    const unsigned long long* d_st, uint64_t st_sc,
                    unsigned long long* d_num, unsigned long long* d_den,
                    unsigned long long* d_q_out, void* stream) {
    if (curves * ch == 0) return;
    resolve_tier(mod.nw)->rec(mod, curves, ch, lc, total_len, d_A, d_B, d_st, st_sc,
                              d_num, d_den, d_q_out, stream);
}

void launch_eds_vop(int, EdsModulusDev mod, int mode, uint64_t curves, uint64_t len,
                    EdsOpd r, EdsOpd a, EdsOpd b, int alt, void* stream) {
    if (curves * len == 0) return;
    resolve_tier(mod.nw)->vop(mod, mode, curves, len, r, a, b, alt, stream);
}

void launch_eds_inv_split(int, EdsModulusDev mod, uint64_t curves, uint64_t len,
                          EdsOpd out, EdsOpd inv, EdsOpd num, EdsOpd den, EdsOpd q_inv, void* stream) {
    if (curves * len == 0) return;
    resolve_tier(mod.nw)->inv_split(mod, curves, len, out, inv, num, den, q_inv, stream);
}

void launch_eds_tree(int, EdsModulusDev mod, int mode, uint64_t count,
                     const unsigned long long* d_a, uint64_t na,
                     unsigned long long* d_b, unsigned long long* d_out, void* stream) {
    if (count == 0) return;
    resolve_tier(mod.nw)->tree(mod, mode, count, d_a, na, d_b, d_out, stream);
}

void launch_eds_seg_inv_up(int, EdsModulusDev mod, uint64_t count, uint64_t seg,
                           const unsigned long long* d_vals,
                           unsigned long long* d_pre, unsigned long long* d_seg_prod, void* stream) {
    if (count == 0) return;
    resolve_tier(mod.nw)->seg_inv_up(mod, count, seg, d_vals, d_pre, d_seg_prod, stream);
}

void launch_eds_seg_inv_down(int, EdsModulusDev mod, uint64_t count, uint64_t seg,
                             unsigned long long* d_vals,
                             const unsigned long long* d_pre, const unsigned long long* d_seg_inv,
                             void* stream) {
    if (count == 0) return;
    resolve_tier(mod.nw)->seg_inv_down(mod, count, seg, d_vals, d_pre, d_seg_inv, stream);
}

void launch_eds_scan(int, EdsModulusDev mod, int mode, uint64_t curves,
                     uint64_t ch, uint64_t lch, uint64_t len,
                     EdsOpd v, unsigned long long* d_tot, void* stream) {
    if ((mode == 0 ? curves * ch : curves * len) == 0) return;
    resolve_tier(mod.nw)->scan(mod, mode, curves, ch, lch, len, v, d_tot, stream);
}

void launch_eds_schoolbook_mp(int, EdsModulusDev mod, uint64_t curves,
                              const unsigned long long* d_u, uint64_t u_sc, uint64_t n1,
                              const unsigned long long* d_ker, uint64_t ker_sc,
                              unsigned long long* d_out, uint64_t out_sc, uint64_t M, void* stream) {
    if (curves * M == 0 || n1 == 0) return;
    resolve_tier(mod.nw)->schoolbook_mp(mod, curves, d_u, u_sc, n1, d_ker, ker_sc, d_out, out_sc, M, stream);
}

}  // namespace ecm_cuda_eds
