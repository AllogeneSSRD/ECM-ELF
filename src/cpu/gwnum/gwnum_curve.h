#pragma once

#include "../stage1/montgomery/ecm_mont_cpu.h"
#include "ecm/stage1/task.h"
#include "../../common/stage1/edwards/initialize.h"
#include "ecm/stage1/gwnum_abi.h"
#include "../stage1/edwards/ecm_edwards_cpu.h"

// Immutable arithmetic plan input shared by all workers of a CPU batch.
struct GwnumTarget {
    unsigned exponent = 0;
    std::vector<uint32_t> modulus;
    GwnumTarget(mpz_srcptr n, const ecm_stage1::Stage1Identity& identity, bool enabled);
};

// Null on success. The optional DLL is loaded only on the first GWNUM request.
const char* mont_stage1_gwnum_load_error();
const char* edwards_stage1_gwnum_load_error();
bool gwnum_has_native_dictionary(unsigned exponent);

class GwnumEdwards final : public EdwardsNafEngine {
    const GwnumTarget& target;
    ecm_edwards::GwnumInitialization auxiliary;
    const ecm_gwnum_naf_api* api = nullptr;
    void* plan = nullptr;
    unsigned entries = 0;

public:
    GwnumEdwards(const GwnumTarget& input, mpz_srcptr n) : target(input), auxiliary(n, input.exponent) {}
    GwnumEdwards(const GwnumEdwards&) = delete;
    GwnumEdwards& operator=(const GwnumEdwards&) = delete;
    ~GwnumEdwards() override { if (plan) api->destroy(plan); }
    void prepare(ecm_edwards::CurveSeed& seed, mpz_srcptr n, uint64_t sigma) {
        seed.prepare(n, sigma, auxiliary);
    }
    Result multiply(mpz_ptr x, mpz_ptr y, mpz_ptr z, mpz_ptr factor, mpz_srcptr n,
                    const ecm_edwards::CurveSeed& seed, const EdwardsNafPlan& naf,
                    uint32_t chunk, const edwards_checkpoint_t* resume,
                    edwards_checkpoint_t& current, edwards_progress_fn progress, void* ctx) override;
};

// GWNUM implementation of the PARAM0 binary ladder. Checkpoints use the
// same plain-domain coordinates and bit offsets as mont_stage1_curve_bits_ex.
int mont_stage1_curve_gwnum_bits_ex(mpz_t factor, mpz_t Qx, mpz_t Qz, const mpz_t N,
                                   uint64_t sigma, const uint8_t* bits, size_t nbits,
                                   size_t start_bit, mont_ladder_state_t* st,
                                   mont_progress_fn cb, void* cb_ctx, size_t chunk_bits,
                                   const GwnumTarget& target);
