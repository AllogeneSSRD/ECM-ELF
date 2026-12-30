#include "middle_product.h"
#include "../s4.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <stdexcept>
#include <string>

namespace ecm_cuda_eds {

struct EdsMiddleProduct::S4State {
    PolyLayer layer;
    NttArena arena;
    S4Ctx s4_ctx;
    S4Reduce reducer;
    unsigned long long* d_meta = nullptr;
    std::vector<unsigned long long> h_meta;
    bool ready = false;

    ~S4State() {
        if (d_meta) {
            cudaFree(d_meta);
            d_meta = nullptr;
        }
        s4_ctx.release_buffers();
        s4_ctx.red = nullptr;
        layer.s4 = nullptr;
        layer.arena = nullptr;
    }
};

EdsMiddleProduct::EdsMiddleProduct() = default;

EdsMiddleProduct::~EdsMiddleProduct() {
    release();
}

void EdsMiddleProduct::release() {
    for (auto& blk : blocks_) {
        if (blk.ws) {
            stage2_two_axis::release(blk.ws);
            blk.ws = nullptr;
        }
    }
    blocks_.clear();
    s4_.reset();
    if (d_u_plain_) {
        cudaFree(d_u_plain_);
        d_u_plain_ = nullptr;
    }
    d_u_mont_ = nullptr;
    n1_ = 0;
    block_M_ = 0;
    mode_ = Mode::Schoolbook;
}

void EdsMiddleProduct::prepare(GpuEdsContext& ctx, const unsigned long long* d_u, size_t n1,
                               size_t max_M, size_t memory_limit_bytes, bool retain_source) {
    release();
    n1_ = n1;
    d_u_mont_ = d_u;
    mem_limit_ = memory_limit_bytes;
    if (n1 == 0 || max_M == 0) return;

    const bool short_conv = (n1 <= 16) || (n1 * max_M <= 4096);
    if (short_conv) {
        mode_ = Mode::Schoolbook;
        block_M_ = max_M;
        return;
    }

    const uint64_t curves = ctx.curves();
    const size_t nw = static_cast<size_t>(ctx.nw());

    // Convert d_u once from Montgomery form to ordinary form: u_plain = mont_mul(u_mont, 1_raw).
    // Then NTT(u_plain, ker_mont) outputs exact Montgomery form directly!
    d_u_plain_ = ctx.alloc_elements(curves * n1);
    launch_eds_vop(ctx.cap(), ctx.mod_dev(), VO_MUL, curves, n1,
                   make_opd(d_u_plain_, n1, 1),
                   make_opd(const_cast<unsigned long long*>(d_u), n1, 1),
                   make_opd(const_cast<unsigned long long*>(ctx.d_raw_one()), 0, 0));

    if (ctx.carrier_exponent() > 0) {
        // Two-axis Mersenne NTT path.
        const unsigned p = ctx.carrier_exponent();
        const size_t max_rows = stage2_two_axis::max_input_rows;  // 32768

        size_t H = n1;
        size_t Mb = max_M;
        if (H > max_rows / 2) H = max_rows / 2;
        if (H + Mb - 1 > max_rows) Mb = max_rows - H + 1;
        if (Mb == 0) Mb = 1;
        block_M_ = Mb;

        const size_t nbk = (n1 + H - 1) / H;
        const size_t per_ws_limit = memory_limit_bytes / std::max<size_t>(1, nbk);
        const bool single_curve_retain = (curves == 1) && retain_source;

        blocks_.reserve(nbk);
        bool all_ok = true;
        for (size_t b = 0; b < nbk; ++b) {
            BlockWorkspace blk;
            blk.u_offset = b * H;
            blk.u_len = std::min(H, n1 - blk.u_offset);
            const size_t ker_len = blk.u_len + Mb - 1;
            const char* fallback = nullptr;
            blk.ws = stage2_two_axis::create_product(
                p, static_cast<unsigned>(blk.u_len), static_cast<unsigned>(ker_len),
                static_cast<unsigned>(blk.u_len - 1), static_cast<unsigned>(Mb),
                /*host=*/false, per_ws_limit, fallback, /*batch=*/1);
            if (!blk.ws) {
                all_ok = false;
                break;
            }
            if (single_curve_retain) {
                blk.spec = stage2_two_axis::retain(
                    *blk.ws, 0, d_u_plain_ + blk.u_offset * nw,
                    static_cast<unsigned>(blk.u_len), per_ws_limit);
            }
            blocks_.push_back(blk);
        }

        if (all_ok) {
            mode_ = Mode::TwoAxis;
            return;
        }
        // Fallback to schoolbook if workspace budget is insufficient.
        release();
        n1_ = n1;
        d_u_mont_ = d_u;
        mode_ = Mode::Schoolbook;
        block_M_ = max_M;
        return;
    }

    // General-modulus Goldilocks 1D NTT + S4 device reduction path.
    auto st = std::make_unique<S4State>();
    int dev = 0;
    cudaGetDevice(&dev);
    st->layer.device = dev;
    st->arena.device = dev;
    st->arena.cap_bytes = mem_limit_;
    std::string err;
    char* n_hex = mpz_get_str(nullptr, 16, ctx.target_n());
    const bool cfg_ok = n_hex && st->layer.configure(n_hex, 16, 0, err);
    if (n_hex) {
        void (*ff)(void*, size_t) = nullptr;
        mp_get_memory_functions(nullptr, nullptr, &ff);
        ff(n_hex, std::strlen(n_hex) + 1);
    }
    if (!cfg_ok) {
        release();
        n1_ = n1;
        d_u_mont_ = d_u;
        mode_ = Mode::Schoolbook;
        block_M_ = max_M;
        return;
    }
    std::vector<unsigned long long> hn(nw, 0);
    size_t written = 0;
    mpz_export(hn.data(), &written, -1, sizeof(unsigned long long), 0, 0, ctx.target_n());
    if (s4_reduce_init(st->reducer, ctx.target_n(), nw, hn, ctx.mod_dev().ninv) != 0) {
        release();
        n1_ = n1;
        d_u_mont_ = d_u;
        mode_ = Mode::Schoolbook;
        block_M_ = max_M;
        return;
    }
    st->s4_ctx.red = &st->reducer;
    st->layer.arena = &st->arena;
    st->layer.s4 = &st->s4_ctx;

    // Limit single S4 convolution block output so memory stays well bounded.
    const size_t cap_M = std::max<size_t>(n1, 16384);
    block_M_ = std::min(max_M, cap_M);
    // Stage u_plain in s4_ctx.d_rawB so S4DeviceBatch (BC_FOLD) satisfies raw_capacity(src_b).
    st->s4_ctx.raw_reserve(0, curves * n1 * nw);
    cudaMemcpy(st->s4_ctx.d_rawB, d_u_plain_,
               curves * n1 * nw * sizeof(unsigned long long),
               cudaMemcpyDeviceToDevice);
    st->h_meta = {0ull, 0ull, 0ull};
    if (cudaMalloc(&st->d_meta, 3 * sizeof(unsigned long long)) != cudaSuccess) {
        release();
        n1_ = n1;
        d_u_mont_ = d_u;
        mode_ = Mode::Schoolbook;
        block_M_ = max_M;
        return;
    }
    cudaMemcpy(st->d_meta, st->h_meta.data(), 3 * sizeof(unsigned long long), cudaMemcpyHostToDevice);
    st->ready = true;
    s4_ = std::move(st);
    mode_ = Mode::S4General;
}

void EdsMiddleProduct::execute(GpuEdsContext& ctx, const unsigned long long* d_ker,
                               uint64_t ker_sc, unsigned long long* d_out,
                               uint64_t out_sc, size_t M) {
    if (n1_ == 0 || M == 0) return;

    if (mode_ == Mode::Schoolbook) {
        launch_eds_schoolbook_mp(ctx.cap(), ctx.mod_dev(), ctx.curves(),
                                 d_u_mont_, n1_, n1_, d_ker, ker_sc, d_out, out_sc, M);
        return;
    }

    const size_t nw = static_cast<size_t>(ctx.nw());
    const uint64_t curves = ctx.curves();

    if (mode_ == Mode::S4General && s4_ && s4_->ready) {
        std::vector<unsigned long long> dummy_out;
        for (size_t out_off = 0; out_off < M; out_off += block_M_) {
            const size_t chunk_M = std::min(block_M_, M - out_off);
            const size_t ker_len = n1_ + chunk_M - 1;
            for (uint64_t c = 0; c < curves; ++c) {
                const unsigned long long* src_ptr = d_ker + (c * ker_sc + out_off) * nw;
                unsigned long long* dst_ptr = d_out + (c * out_sc + out_off) * nw;
                S4ResidentOwner borrowed_owner;
                borrowed_owner.data[0] = const_cast<unsigned long long*>(src_ptr);
                borrowed_owner.words[0] = ker_len * nw;
                borrowed_owner.data[1] = dst_ptr;
                borrowed_owner.words[1] = chunk_M * nw;

                S4DeviceBatch batch{};
                batch.src = src_ptr;
                batch.src_words = ker_len * nw;
                batch.src_b = s4_->s4_ctx.d_rawB + (c * n1_) * nw;
                batch.src_b_words = n1_ * nw;
                batch.dst = dst_ptr;
                batch.dst_words = chunk_M * nw;
                batch.meta = s4_->d_meta;
                batch.host_meta = s4_->h_meta.data();
                batch.nbatch = 1;
                batch.owner = &borrowed_owner;
                poly_mul_batch_modN(s4_->layer, nullptr, nullptr, ker_len, n1_, 1,
                                    dummy_out, BC_FOLD, nullptr, n1_ - 1, chunk_M, &batch);
                borrowed_owner.data[0] = nullptr;
                borrowed_owner.data[1] = nullptr;
                borrowed_owner.words[0] = 0;
                borrowed_owner.words[1] = 0;
                ++ntt_calls_;
            }
        }
        return;
    }

    // Two-axis Mersenne NTT path (with automatic blocked accumulation if blocks_.size() > 1).
    unsigned long long* d_tmp = (blocks_.size() > 1) ? ctx.alloc_elements(M) : nullptr;
    for (size_t out_off = 0; out_off < M; out_off += block_M_) {
        const size_t chunk_M = std::min(block_M_, M - out_off);
        for (uint64_t c = 0; c < curves; ++c) {
            unsigned long long* out_ptr = d_out + (c * out_sc + out_off) * nw;
            for (size_t b = 0; b < blocks_.size(); ++b) {
                auto& blk = blocks_[b];
                const size_t ker_base = out_off + (n1_ - blk.u_offset - blk.u_len);
                const size_t ker_len = blk.u_len + chunk_M - 1;
                const unsigned long long* ker_ptr = d_ker + (c * ker_sc + ker_base) * nw;
                unsigned long long* dst_ptr = (b == 0) ? out_ptr : d_tmp;

                if (curves == 1 && blk.spec.data != nullptr) {
                    stage2_two_axis::multiply_retained(
                        *blk.ws, ker_ptr, static_cast<unsigned>(ker_len),
                        blk.spec, dst_ptr,
                        static_cast<unsigned>(blk.u_len - 1),
                        static_cast<unsigned>(chunk_M), 0);
                } else {
                    const unsigned long long* u_ptr = d_u_plain_ + (c * n1_ + blk.u_offset) * nw;
                    stage2_two_axis::multiply(
                        *blk.ws, u_ptr, static_cast<unsigned>(blk.u_len),
                        ker_ptr, static_cast<unsigned>(ker_len),
                        dst_ptr, static_cast<unsigned>(chunk_M),
                        static_cast<unsigned>(blk.u_len - 1), false);
                }
                ++ntt_calls_;

                if (b > 0) {
                    launch_eds_vop(ctx.cap(), ctx.mod_dev(), VO_ADD, 1, chunk_M,
                                   make_opd(out_ptr, chunk_M, 1),
                                   make_opd(out_ptr, chunk_M, 1),
                                   make_opd(d_tmp, chunk_M, 1));
                }
            }
        }
    }

    if (d_tmp) ctx.free_elements(d_tmp);
}

}  // namespace ecm_cuda_eds
