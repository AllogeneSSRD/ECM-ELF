// Allocation, leases, events and destruction of the Stage2 owners. No curve orchestration.
#include "product.h"
#include "points.h"
#include "remainder.h"
#include "checks.h"
#include "options.h"
#include "point_launch.h"

#include <stdexcept>

GfinvBatch::~GfinvBatch() {
    if (enabled) {
        for (size_t j = 0; j <= GROUP; ++j)
            mpz_clear(prefix[j]);
        for (size_t j = 0; j < GROUP; ++j)
            mpz_clear(inverse[j]);
        mpz_clears(acc, value, nullptr);
    }
}

size_t S4Ctx::raw_capacity(const unsigned long long* p) const {
    return p == d_rawA ? d_rawA_cap : p == d_rawB ? d_rawB_cap : 0;
}

void S4Ctx::raw_reserve(size_t a, size_t b) {
    // Each operand/frontier keeps its own capacity; a larger A never implies a larger B.
    if (a > d_rawA_cap) {
        if (d_rawA)
            CK(cudaFree(d_rawA));
        d_rawA = nullptr;
        d_rawA_cap = 0;
        CK(cudaMalloc(&d_rawA, a * 8));
        d_rawA_cap = a;
    }
    if (b > d_rawB_cap) {
        if (d_rawB)
            CK(cudaFree(d_rawB));
        d_rawB = nullptr;
        d_rawB_cap = 0;
        CK(cudaMalloc(&d_rawB, b * 8));
        d_rawB_cap = b;
    }
}

size_t S4Ctx::raw_release() {
    // All G roots have been consumed or copied at the G/fold -> descent
    // boundary. cudaFree completes any queued default-stream readers.
    const size_t bytes = 8 * (d_rawA_cap + d_rawB_cap);
    if (d_rawA)
        CK(cudaFree(d_rawA));
    if (d_rawB)
        CK(cudaFree(d_rawB));
    d_rawA = d_rawB = nullptr;
    d_rawA_cap = d_rawB_cap = 0;
    return bytes;
}

void GrootMetadata::reserve(size_t words) {
    if (words <= capacity)
        return;
    release();
    CK(cudaMalloc(&device, words * sizeof(*device)));
    capacity = words;
    if (g_s4_async && cudaHostAlloc(&pinned, words * sizeof(*pinned), cudaHostAllocDefault) != cudaSuccess) {
        pinned = nullptr;
        cudaGetLastError();
    }
}

void GrootMetadata::release() {
    // Free the device allocation before releasing its host upload source.
    if (device)
        CK(cudaFree(device));
    if (pinned)
        CK(cudaFreeHost(pinned));
    device = pinned = nullptr;
    std::vector<unsigned long long>().swap(pageable);
    std::vector<Level>().swap(levels);
    capacity = leaves = word_width = frontier = 0;
}

GrootMetadata::~GrootMetadata() {
    release();
}

size_t S4Ctx::output_release() {
    // Only at phase boundaries after the result has been copied to host
    // or to an independent owner. cudaFree completes queued default-stream
    // scatter/readback/oracle snapshots; delayed CPU checks own host copies.
    const size_t bytes = 8 * d_out_cap;
    if (d_out)
        CK(cudaFree(d_out));
    d_out = nullptr;
    d_out_cap = 0;
    return bytes;
}

size_t S4Ctx::release_two_axis() {
    for (auto& entry : two_axis_plans)
        stage2_two_axis::release(entry.workspace);
    two_axis_plans.clear();
    const auto bytes = two_axis_bytes;
    two_axis_bytes = 0;
    return bytes;
}

size_t S4Ctx::release_buffers() {
    const auto bytes = release_two_axis() + raw_release() + output_release() +
                       8 * d_pack_cap * (unsigned(d_packA != nullptr) + unsigned(d_packB != nullptr));
    if (d_packA)
        CK(cudaFree(d_packA));
    if (d_packB)
        CK(cudaFree(d_packB));
    d_packA = d_packB = nullptr;
    d_pack_cap = 0;
    return bytes;
}

S4Ctx::~S4Ctx() {
    release_two_axis();
    if (d_out)
        cudaFree(d_out);
    if (d_rawA)
        cudaFree(d_rawA);
    if (d_rawB)
        cudaFree(d_rawB);
    if (d_packA)
        cudaFree(d_packA);
    if (d_packB)
        cudaFree(d_packB);
}

S4Reduce::Shape::~Shape() {
    if (dy)
        cudaFree(dy);
    dt_destroy();
}

S4Reduce::~S4Reduce() {
    s4_oracle_release(*this); /* snapshots reference shapes and N: drain FIRST */
    for (Shape* s : shapes)
        delete s;
    if (dn)
        cudaFree(dn);
    if (dbad)
        cudaFree(dbad);
    if (h_dbad)
        cudaFreeHost(h_dbad);
    if (ev_dbad)
        cudaEventDestroy(ev_dbad);
    mpz_clear(N);
}

S4ResidentOwner::~S4ResidentOwner() {
    release();
}

void S4ResidentOwner::release() {
    for (int i = 0; i < 2; ++i)
        if (data[i]) {
            CK(cudaFree(data[i]));
            data[i] = nullptr;
            words[i] = 0;
        }
}

bool S4ResidentOwner::owns(const unsigned long long* p, size_t n) const {
    return (p == data[0] && n <= words[0]) || (p == data[1] && n <= words[1]);
}

FoldDeviceState::~FoldDeviceState() {
    release();
}

void FoldDeviceState::release() {
    stage2_two_axis::release(two_axis);
    borrowed_root = nullptr;
    f_spectrum.release();
    memory.release();
    if (map) {
        CK(cudaFree(map));
        map = nullptr;
    }
    if (length) {
        CK(cudaFree(length));
        length = nullptr;
    }
    if (modulus) {
        CK(cudaFree(modulus));
        modulus = nullptr;
    }
    if (digest) {
        CK(cudaFree(digest));
        digest = nullptr;
    }
    active = false;
}

S3Workspace::~S3Workspace() {
    release();
}

void S3Workspace::release() noexcept {
    for (auto ptr : {&dn, &dqx, &dqz, &da24, &dmone, &djs, &dx, &dz, &giant_base, &dvals, &dprod, &dsegfix}) {
        if (*ptr)
            cudaFree(*ptr);
        *ptr = nullptr;
    }
    segfix_cap = js_cap = pt_cap = val_cap = prod_cap = bytes = 0;
    giant_base_d = 0;
    giant_base_unit = false;
}

size_t S3Workspace::release_points() {
    const auto before = bytes, nw = C->nw;
    for (auto ptr : {&dqx, &dqz, &da24, &dmone, &djs, &dx, &dz, &giant_base, &dsegfix}) {
        if (*ptr)
            CK(cudaFree(*ptr));
        *ptr = nullptr;
    }
    bytes = (1 + val_cap + prod_cap) * nw * 8; // Tail products still need the modulus.
    segfix_cap = js_cap = pt_cap = 0;
    giant_base_d = 0;
    giant_base_unit = false;
    return before - bytes;
}

void S3Workspace::init(const LadderCtx& context) {
    C = &context;
    const size_t size = C->nw * sizeof(*dn);
    CK(cudaMalloc(&dn, size));
    CK(cudaMemcpy(dn, C->hn.data(), size, cudaMemcpyHostToDevice));
    bytes = size;
    allocate_point_inputs();
}

void S3Workspace::allocate_point_inputs() {
    const size_t size = C->nw * sizeof(*dn);
    CK(cudaMalloc(&dqx, size));
    CK(cudaMalloc(&dqz, size));
    CK(cudaMalloc(&da24, size));
    CK(cudaMalloc(&dmone, size));
    CK(cudaMemcpy(dqx, C->hqx.data(), size, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dqz, C->hqz.data(), size, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(da24, C->ha24.data(), size, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dmone, C->hmone.data(), size, cudaMemcpyHostToDevice));
    bytes += 4 * size;
}

void S3Workspace::need_segfix(size_t seg) {
    if (seg <= segfix_cap)
        return;
    const size_t nw = C->nw;
    std::vector<unsigned long long> powers((seg + 1) * nw, 0), word(nw);
    mpz_t N, R, p;
    mpz_inits(N, R, p, nullptr);
    words_to_mpz(N, C->hn.data(), nw);
    words_to_mpz(R, C->hmone.data(), nw);
    mpz_set_ui(p, 1);
    for (size_t m = 0; m <= seg; ++m) {
        mpz_to_words(word, nw, p);
        std::copy(word.begin(), word.end(), powers.begin() + m * nw);
        mpz_mul(p, p, R);
        mpz_mod(p, p, N);
    }
    mpz_clears(N, R, p, nullptr);
    if (dsegfix) {
        CK(cudaFree(dsegfix));
        bytes -= (segfix_cap + 1) * nw * 8;
    }
    dsegfix = nullptr;
    CK(cudaMalloc(&dsegfix, powers.size() * 8));
    CK(cudaMemcpy(dsegfix, powers.data(), powers.size() * 8, cudaMemcpyHostToDevice));
    segfix_cap = seg;
    bytes += powers.size() * 8;
}

void S3Workspace::need_pts(size_t n) {
    if (n <= pt_cap)
        return;
    // A tail replay may request points after release_points() but before release().
    if (!dn)
        throw std::logic_error("point workspace is not initialized");
    if (!dqx)
        allocate_point_inputs();
    if (dx)
        cudaFree(dx);
    if (dz)
        cudaFree(dz);
    dx = nullptr;
    dz = nullptr;
    need_indices(n);
    const size_t nw = C->nw;
    CK(cudaMalloc(&dx, n * nw * 8));
    CK(cudaMalloc(&dz, n * nw * 8));
    bytes += 2 * (n - pt_cap) * nw * 8;
    pt_cap = n;
}

void S3Workspace::need_indices(size_t n) {
    if (n <= js_cap)
        return;
    if (djs)
        CK(cudaFree(djs));
    djs = nullptr;
    CK(cudaMalloc(&djs, n * 8));
    bytes += (n - js_cap) * 8;
    js_cap = n;
}

void S3Workspace::need_vals(size_t n) {
    if (n <= val_cap)
        return;
    if (s3_compact_products_requested()) {
        if (dvals)
            CK(cudaFree(dvals));
        dvals = nullptr;
        CK(cudaMalloc(&dvals, n * C->nw * 8));
        bytes -= (size_t)val_cap * C->nw * 8;
        bytes += n * C->nw * 8;
        val_cap = n;
        return; // Products are unused during descent; reserve at their consumer.
    }
    if (dvals)
        cudaFree(dvals);
    if (dprod)
        cudaFree(dprod);
    dvals = nullptr;
    dprod = nullptr;
    const size_t nw = C->nw;
    CK(cudaMalloc(&dvals, n * nw * 8));
    CK(cudaMalloc(&dprod, n * nw * 8));
    bytes -= (val_cap + prod_cap) * nw * 8;
    bytes += 2 * n * nw * 8;
    val_cap = n;
    prod_cap = n;
}

void S3Workspace::need_products(size_t n) {
    if (n <= prod_cap)
        return;
    if (dprod)
        CK(cudaFree(dprod));
    dprod = nullptr;
    CK(cudaMalloc(&dprod, n * C->nw * 8));
    bytes -= prod_cap * C->nw * 8;
    bytes += n * C->nw * 8;
    prod_cap = n;
}

ResidentGiant::~ResidentGiant() {
    if (own) {
        if (x)
            CK(cudaFree(x));
        if (z)
            CK(cudaFree(z));
    }
    if (segments)
        CK(cudaFree(segments));
    if (groups_device)
        CK(cudaFree(groups_device));
    if (group_fix)
        CK(cudaFree(group_fix));
}

BabyBuffer::~BabyBuffer() {
    if (ptr)
        CK(cudaFree(ptr));
}

bool BabyBuffer::allocate(size_t bytes) {
    const auto code = cudaMalloc(&ptr, bytes);
    if (code == cudaErrorMemoryAllocation) {
        cudaGetLastError();
        ptr = nullptr;
        return false;
    }
    CK(code);
    return true;
}

unsigned long long* BabyBuffer::words() {
    return static_cast<unsigned long long*>(ptr);
}

ScaledFrontierDevice::~ScaledFrontierDevice() {
    release();
}

void ScaledFrontierDevice::release() {
    if (metadata) {
        CK(cudaFree(metadata));
        metadata = nullptr;
    }
    leaves = product_output = nullptr;
}
