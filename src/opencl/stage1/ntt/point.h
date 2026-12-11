#pragma once

#include "opencl/ntt/mersenne.h"
#include <array>
#include <functional>
#include <initializer_list>

namespace ecm_opencl_stage1 {

enum class NttChain { Ladder, EdwardsNaf, EdwardsNaf2XY, Pm1 };
class PointTile;
class PrpllEdwardsPoint;

// Coordinates are in slot / curve / limb order. One word stores one 32-bit
// limb. The scalar cursor remains on the host, while every coordinate stays
// resident between initialization and a checkpoint or final readback.
class NttPoints {
public:
    NttPoints(ecm_opencl::ntt::Runtime&, const ecm_opencl::ntt::MersenneOptions&,
              NttChain, unsigned entries = 0);
    ~NttPoints();
    const ecm_opencl::ntt::MersenneShape& shape() const;
    unsigned state_slots() const;
    unsigned input_slots() const;
    size_t plane_words() const;
    void initialize(const std::vector<uint64_t>&);
    void ladder(bool bit);
    void edwards(int digit);
    void edwards(const std::vector<int16_t>& columns, unsigned first, unsigned count);
    bool prepare_columns(const std::vector<int16_t>&);
    bool prepare_bits(const std::vector<uint64_t>&, unsigned count);
    bool tile_uses_warp() const;
    bool uses_prpll_point() const;
    bool reuses_prpll_edwards_products() const;
    bool batches_prpll_middle() const;
    bool batches_prpll_width() const;
    bool batches_prpll_tail() const;
    bool batches_prpll_carry() const;
    bool fuses_prpll_doubling() const;
    void submit_slice(unsigned first, unsigned count);
    void begin_arithmetic_guard();
    void check_arithmetic_guard();
    void begin_verified_slice();
    std::vector<uint64_t> rejected_slice_state();
    // Seeds X,Y,d, then generate projective odd multiples in the dictionary slots.
    // Call initialize() with the normalized affine table before replaying NAF.
    std::vector<uint64_t> projective_dictionary(const std::vector<uint64_t>&,
                                                const std::function<void()>& checkpoint);
    std::vector<uint64_t> auxiliary_points(const std::vector<uint64_t>& sigmas,
                                           const std::function<void()>& checkpoint);
    std::vector<uint64_t> download();
    void restore(const std::vector<uint64_t>&);

private:
    struct LinearPlan;
    using LinearOp = std::array<unsigned, 4>;
    static constexpr unsigned term(unsigned slot, int scale = 1) {
        return (slot + 1) | (scale < 0 ? 1u << 16 : 0u) | (scale == 2 || scale == -2 ? 1u << 17 : 0u);
    }
    bool linear(std::initializer_list<LinearOp>);
    ecm_opencl::ntt::MersenneView view(unsigned slot) const;
    ecm_opencl::ntt::MersenneProduct product(unsigned out, unsigned a, unsigned b) const;
    void add(unsigned out, unsigned a, unsigned b);
    void sub(unsigned out, unsigned a, unsigned b);
    void mul(unsigned out, unsigned a, unsigned b);
    void mul_fixed(unsigned out, unsigned a, unsigned fixed);
    void square(unsigned out, unsigned a);
    void copy(unsigned out, unsigned in, size_t first, size_t count);
    void copy(unsigned out, unsigned in) { copy(out, in, 0, batch_); }
    void auxiliary_double(unsigned in, unsigned out);
    void auxiliary_add(unsigned in, unsigned out);
    void edwards_doubling(unsigned in, unsigned out, unsigned work, bool extended);

    ecm_opencl::ntt::Runtime& runtime_;
    bool grouped_squares_ = false;
    ecm_opencl::ntt::MersennePlan field_;
    ecm_opencl::ntt::MersenneOptions options_;
    NttChain chain_;
    unsigned entries_;
    size_t batch_, plane_;
    ecm_opencl::ntt::Buffer state_;
    ecm_opencl::ntt::Buffer verified_state_;
    std::vector<uint64_t> verified_host_;
    bool verified_on_host_ = false;
    std::unique_ptr<LinearPlan> linear_;
    std::unique_ptr<PointTile> point_tile_;
    std::unique_ptr<PrpllEdwardsPoint> prpll_point_;
    bool linear_unavailable_ = false;
    std::vector<ecm_opencl::ntt::MersennePrepared> prepared_;
    bool cache_spectra_ = false;
    unsigned bank_ = 0;
};

} // namespace ecm_opencl_stage1
