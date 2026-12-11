#pragma once

#include "runtime.h"
#include <array>
#include <initializer_list>

namespace ecm_opencl::ntt {

struct MersenneOptions {
    unsigned exponent = 0;
    unsigned length = 0;
    unsigned digit_bits = 0;
    unsigned type = 1;
    std::size_t batch = 1;
    bool tight_weighted_bound = true;
    bool fused_pack = true;
    bool fused_carry = true;
    bool fused_product = true;
    bool grouped_global = true;
    bool fused_edwards = true;
    bool fused_edwards_point = true;
    bool crt_double_shared = true;
    bool point_tile = true;
    unsigned prpll_edwards_double_group = 0;
    bool radix5_pfa = false;
    bool pm1 = false;
    std::string prpll_fft, prpll_uses;
    PlanOptions transform;
};

struct MersenneShape {
    unsigned exponent = 0, length = 0, digit_bits = 0, digits = 0;
    unsigned type = 0, radix = 1, limbs = 0;
    Word coefficient_bound = 0;
    unsigned coefficient_bits = 0;
    bool radix5_pfa = false;
    std::string prpll_fft;
    bool weighted() const { return type == 1 || type == 12 || type == 20 || type == 21; }
};

// Establishes the integer coefficient bound before selecting a field transform.
MersenneShape mersenne_shape(const MersenneOptions &);

// Each ulong stores one little-endian 32-bit limb. Zero stride means the
// plan's limb count. Exact aliasing and disjoint slots in one slab are valid.
struct MersenneView {
    Buffer buffer;
    std::size_t offset = 0, stride = 0;
};
struct MersenneProduct {
    MersenneView out,a,b;
};

struct MersenneTileTables {
    const Plan *transform=nullptr;
    Buffer geometry, weights, inverse_weights, scaled_inverse_weights, outer_roots;
};

struct MersenneState;
struct PrpllPrepared;
class PrpllPlan;
class MersennePrepared {
    std::shared_ptr<MersenneState> owner_;
    Buffer spectrum_, prime_;
    std::shared_ptr<PrpllPrepared> prpll_;
    std::size_t batch_=0;
    friend class MersennePlan;
public:
    MersennePrepared() = default;
    explicit operator bool() const { return bool(owner_); }
};

class MersennePlan {
    std::shared_ptr<MersenneState> state_;
    bool edwards_execute(const std::array<MersenneView,4>&,const std::array<MersenneView,3>&,
                         std::size_t batch,unsigned point_outputs,unsigned rounds);
public:
    MersennePlan(Runtime &, const MersenneOptions &);
    const MersenneShape &shape() const;
    PrpllPlan* prpll_plan() const;
    void add(MersenneView out, MersenneView a, MersenneView b, std::size_t batch);
    void subtract(MersenneView out, MersenneView a, MersenneView b, std::size_t batch);
    void multiply(MersenneView out, MersenneView a, MersenneView b, std::size_t batch);
    void multiply(MersenneView out, MersenneView a, const MersennePrepared &b, std::size_t batch);
    void square(MersenneView out, MersenneView a, std::size_t batch);
    void square_repeat(MersenneView out, MersenneView a, std::size_t batch, unsigned count);
    // Hybrid PRPLL defers its sticky device roundoff check between these
    // calls. Checking blocks until the guarded commands have completed.
    void begin_guard();
    void check_guard();
    bool multiply_group(std::initializer_list<MersenneProduct>,std::size_t batch);
    bool supports_prepared() const;
    MersennePrepared prepare(MersenneView source, std::size_t batch);
    bool fuses_product() const;
    bool fuses_edwards() const;
    bool groups_edwards_doubling() const;
    bool lifts_edwards() const;
    MersenneTileTables tile_tables() const;
    // Output order is E=2XY, G=X²+Y², H=X²-Y² and F=X²+Y²-2Z².
    bool edwards_double(const std::array<MersenneView,4> &out,
                        const std::array<MersenneView,3> &xyz,std::size_t batch);
    // Output complete doubled X/Y/Z and optionally the mixed-add T coordinate.
    bool edwards_point_double(const std::array<MersenneView,4> &out,
                              const std::array<MersenneView,3> &xyz,std::size_t batch,bool need_t,unsigned rounds=1);
};

} // namespace ecm_opencl::ntt
