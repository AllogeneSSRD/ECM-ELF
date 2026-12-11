// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include "mersenne.h"
#include "prpll_vendor.h"
#include <memory>

namespace ecm_opencl::ntt {

MersenneShape prpll_shape(const MersenneOptions&);
std::vector<MersenneShape> prpll_shapes(const MersenneOptions&);
struct PrpllState;
struct PrpllPrepared;
struct PrpllEdwardsScratch;
class PrpllPlan {
    std::shared_ptr<PrpllState> state_;
public:
    PrpllPlan(Runtime&, const MersenneOptions&, const MersenneShape&);
    ~PrpllPlan();
    PrpllPlan(const PrpllPlan&) = delete;
    PrpllPlan& operator=(const PrpllPlan&) = delete;
    void multiply(MersenneView out, MersenneView a, MersenneView b, std::size_t batch);
    void multiply(MersenneView out, MersenneView a, const PrpllPrepared& b, std::size_t batch);
    std::shared_ptr<PrpllPrepared> prepare(MersenneView source, std::size_t batch);
    void square(MersenneView out, MersenneView a, std::size_t batch);
    void square_repeat(MersenneView out, MersenneView a, std::size_t batch, unsigned count);
    void begin_guard();
    void check_guard();

    NativePrpllLayout word_layout() const;
    NativePrpllWordsHandle bind_words(const Buffer&);
    void pack_words(NativePrpllWords& out, MersenneView source);
    void unpack_words(MersenneView out, NativePrpllWords& source);
    void square_words(NativePrpllWords& out, NativePrpllWords& a);
    void multiply_words(NativePrpllWords& out, NativePrpllWords& a, NativePrpllWords& b);
    std::shared_ptr<PrpllPrepared> prepare_words(NativePrpllWords& source);
    void multiply_prepared_words(NativePrpllWords& out, NativePrpllWords& a, const PrpllPrepared& b);

    std::shared_ptr<PrpllEdwardsScratch> prepare_edwards_double();
    std::shared_ptr<PrpllEdwardsScratch> prepare_edwards_products();
    static bool batches_edwards_middle(const PrpllEdwardsScratch&);
    static bool batches_edwards_width(const PrpllEdwardsScratch&);
    static bool batches_edwards_tail(const PrpllEdwardsScratch&);
    static bool batches_edwards_carry(const PrpllEdwardsScratch&);
    void edwards_products(PrpllEdwardsScratch&, const NativePrpllCoordinates& outputs,
                          const NativePrpllCoordinates& terms);
    void edwards_quadratics(PrpllEdwardsScratch&, const NativePrpllCoordinates& outputs,
                             const std::array<NativePrpllWords*, 3>& coordinates);
    void edwards_double_words(PrpllEdwardsScratch& scratch, NativePrpllWords& x, NativePrpllWords& y,
                             NativePrpllWords& z, NativePrpllWords* t, unsigned rounds = 1);
};

} // namespace ecm_opencl::ntt
