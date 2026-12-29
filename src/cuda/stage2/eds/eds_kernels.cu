#include "eds_kernels.cuh"

#include <cuda_runtime.h>
#include <stdexcept>

namespace ecm_cuda_eds {

namespace {

inline int block_threads_for_cap(int cap) {
    return (cap > 128) ? 32 : 64;
}

inline unsigned grid_blocks(uint64_t count, int threads) {
    if (count == 0) return 0;
    return static_cast<unsigned>((count + static_cast<uint64_t>(threads) - 1) /
                                 static_cast<uint64_t>(threads));
}

inline cudaStream_t as_stream(void* stream) {
    return static_cast<cudaStream_t>(stream);
}

inline void check_launch(const char* name) {
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(name) + ": " + cudaGetErrorString(err));
    }
}

#define ECM_EDS_DISPATCH_CAP(CAP, CALL) \
    switch (CAP) {                      \
        case 4: {                       \
            constexpr int NW = 4;       \
            CALL;                       \
            break;                      \
        }                               \
        case 8: {                       \
            constexpr int NW = 8;       \
            CALL;                       \
            break;                      \
        }                               \
        case 16: {                      \
            constexpr int NW = 16;      \
            CALL;                       \
            break;                      \
        }                               \
        case 32: {                      \
            constexpr int NW = 32;      \
            CALL;                       \
            break;                      \
        }                               \
        case 64: {                      \
            constexpr int NW = 64;      \
            CALL;                       \
            break;                      \
        }                               \
        case 128: {                     \
            constexpr int NW = 128;     \
            CALL;                       \
            break;                      \
        }                               \
        case 256: {                     \
            constexpr int NW = 256;     \
            CALL;                       \
            break;                      \
        }                               \
        default:                        \
            throw std::runtime_error("Unsupported CUDA EDS scalar capacity"); \
    }

}  // namespace

void launch_eds_setup(int cap, EdsModulusDev mod, uint64_t curves, unsigned long long* d_cv,
                      void* stream) {
    if (curves == 0) return;
    const int threads = block_threads_for_cap(cap);
    const unsigned blocks = grid_blocks(curves, threads);
    ECM_EDS_DISPATCH_CAP(cap, (eds_setup_kernel<NW><<<blocks, threads, 0, as_stream(stream)>>>(
                                  mod, curves, d_cv)));
    check_launch("eds_setup_kernel");
}

void launch_eds_psi(int cap, EdsModulusDev mod, uint64_t curves, uint64_t nk,
                    const int64_t* d_ks, const unsigned long long* d_cv, EdsOpd out,
                    void* stream) {
    const uint64_t total = curves * nk;
    if (total == 0) return;
    const int threads = block_threads_for_cap(cap);
    const unsigned blocks = grid_blocks(total, threads);
    ECM_EDS_DISPATCH_CAP(cap, (eds_psi_kernel<NW><<<blocks, threads, 0, as_stream(stream)>>>(
                                  mod, curves, nk, d_ks, d_cv, out)));
    check_launch("eds_psi_kernel");
}

void launch_eds_rec(int cap, EdsModulusDev mod, uint64_t curves, uint64_t ch, uint64_t lc,
                    uint64_t total_len, const unsigned long long* d_A, const unsigned long long* d_B,
                    const unsigned long long* d_st, uint64_t st_sc,
                    unsigned long long* d_num, unsigned long long* d_den,
                    unsigned long long* d_q_out, void* stream) {
    const uint64_t total = curves * ch;
    if (total == 0) return;
    const int threads = block_threads_for_cap(cap);
    const unsigned blocks = grid_blocks(total, threads);
    ECM_EDS_DISPATCH_CAP(cap, (eds_rec_kernel<NW><<<blocks, threads, 0, as_stream(stream)>>>(
                                  mod, curves, ch, lc, total_len, d_A, d_B, d_st, st_sc,
                                  d_num, d_den, d_q_out)));
    check_launch("eds_rec_kernel");
}

void launch_eds_vop(int cap, EdsModulusDev mod, int mode, uint64_t curves, uint64_t len,
                    EdsOpd r, EdsOpd a, EdsOpd b, int alt, void* stream) {
    const uint64_t total = curves * len;
    if (total == 0) return;
    const int threads = block_threads_for_cap(cap);
    const unsigned blocks = grid_blocks(total, threads);
    ECM_EDS_DISPATCH_CAP(cap, (eds_vop_kernel<NW><<<blocks, threads, 0, as_stream(stream)>>>(
                                  mod, mode, curves, len, r, a, b, alt)));
    check_launch("eds_vop_kernel");
}

void launch_eds_inv_split(int cap, EdsModulusDev mod, uint64_t curves, uint64_t len,
                          EdsOpd out, EdsOpd inv, EdsOpd num, EdsOpd den, EdsOpd q_inv,
                          void* stream) {
    const uint64_t total = curves * len;
    if (total == 0) return;
    const int threads = block_threads_for_cap(cap);
    const unsigned blocks = grid_blocks(total, threads);
    ECM_EDS_DISPATCH_CAP(cap, (eds_inv_split_kernel<NW><<<blocks, threads, 0, as_stream(stream)>>>(
                                  mod, curves, len, out, inv, num, den, q_inv)));
    check_launch("eds_inv_split_kernel");
}

void launch_eds_tree(int cap, EdsModulusDev mod, int mode, uint64_t count,
                     const unsigned long long* d_a, uint64_t na,
                     unsigned long long* d_b, unsigned long long* d_out,
                     void* stream) {
    if (count == 0) return;
    const int threads = block_threads_for_cap(cap);
    const unsigned blocks = grid_blocks(count, threads);
    ECM_EDS_DISPATCH_CAP(cap, (eds_tree_kernel<NW><<<blocks, threads, 0, as_stream(stream)>>>(
                                  mod, mode, count, d_a, na, d_b, d_out)));
    check_launch("eds_tree_kernel");
}

void launch_eds_scan(int cap, EdsModulusDev mod, int mode, uint64_t curves,
                     uint64_t ch, uint64_t lch, uint64_t len,
                     EdsOpd v, unsigned long long* d_tot, void* stream) {
    const uint64_t total = (mode == 0) ? (curves * ch) : (curves * len);
    if (total == 0) return;
    const int threads = block_threads_for_cap(cap);
    const unsigned blocks = grid_blocks(total, threads);
    ECM_EDS_DISPATCH_CAP(cap, (eds_scan_kernel<NW><<<blocks, threads, 0, as_stream(stream)>>>(
                                  mod, mode, curves, ch, lch, len, v, d_tot)));
    check_launch("eds_scan_kernel");
}

}  // namespace ecm_cuda_eds
