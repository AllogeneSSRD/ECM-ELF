#pragma once
#include "ecm/stage1/task.h"
#include <array>
#include <functional>
#include <optional>
#include <stdexcept>

struct CUstream_st;

namespace ecm_mersenne_ntt {

struct Plan {
    unsigned length, bpw, digits, tile, outer_max, window;
    unsigned tile_threads, tile_smem_bytes, inverse_tile_threads, inverse_tile_smem_bytes, outer_threads, passes;
    bool warp_tail;
    const char* source;
    bool weighted;
    std::string forward, inverse;
    unsigned dataflow = 0;
    unsigned long long coefficient_bound = 0, field_modulus = 0;
    unsigned carry_bits = 64;
    unsigned max_exp = 0;
    unsigned pm1_cached_powers = 0;
    unsigned pm1_type = 1;
    std::string prpll_fft;
    ecm_stage1::NttUses uses;
    unsigned edwards_crt_type = 0;
    std::string prpll_uses;
};

struct BudgetError : std::runtime_error { using std::runtime_error::runtime_error; };
struct DictionaryStopped : std::runtime_error { DictionaryStopped() : std::runtime_error("Edwards dictionary stopped") {} };
struct DeviceEdwardsSeeds {
    enum Field { EdwardsX, EdwardsY, D, A24, MontgomeryX, DoubleX, DoubleZ, FieldCount };
    // Canonical target residues in field / curve / word order.
    std::vector<uint32_t> values;
    // 0 is a usable seed, 1 is an exceptional map, 2 is a nonunit auxiliary Z.
    std::vector<unsigned char> status;
    double auxiliary_ms = 0, projective_ms = 0, inverse_ms = 0, inverse_device_ms = 0, normalize_ms = 0;
    unsigned inverse_device_curves = 0;
};
size_t memory_budget(size_t free_bytes, unsigned limit_mib);
enum class WeightedBound { Conservative, UnsignedProducts, Pm1 };
struct Packing {
    unsigned length = 0, bpw = 0, digits = 0;
    bool needs_unsigned_bound = false;
};
Packing resolve_packing(unsigned p, const ecm_stage1::Stage1NttOptions&, bool prefer_radix5 = true,
                        WeightedBound = WeightedBound::Conservative);

enum Dataflow : unsigned {
    FusedMultiplyAdd = 1, LooseDifference = 2, DirectRoute = 4, PackedForward = 8, CachedCarry = 16,
    SegmentedCarry = 32, DeferredPack = 64, PfaRadix5 = 128, CoalescedRadix5 = 256,
    InverseWarpInput = 512, ForwardTileInput = 1024, ForwardTileCompact = 2048,
    FusedWeightedCarry = 4096, ShortInverseTile = 8192, CachedFusedWeightedCarry = 16384,
    Edwards2XYFrequency = 32768, Edwards2XYInverseInput = 65536, TightCarrySpans = 131072,
    FixedWideInverse = 262144, FixedWideForward = 524288, WarpWeightedCarry = 1048576,
    PackedWeightedOuter = 2097152, FixedCarryOffsets = 4194304, DictionaryProductTile = 8388608,
    Radix5InverseLimbSums = 16777216, Radix5ForwardOuter = 33554432,
    BlockWeightedCarry = 67108864, Pm1WindowScale = 134217728, Pm1SquareTile = 268435456,
    Pm1CarryPack = 536870912, Pm1SquareInPlace = 1073741824,
    Edwards2XYSharedInverse = 1u << 31
};
inline constexpr unsigned experimental_dataflow_limit = (BlockWeightedCarry << 1) - 1;
inline constexpr unsigned radix5_limb_min_digit_bits = 12;

struct TuneBlock {
    unsigned steps, span, nonzero;
    // The full block uses the original scalar. Short NAF blocks own their selected digits.
    std::vector<int16_t> digits;
};

// Batch-scoped forward and inverse spectra shared by setup and scalar replay.
struct TransformWorkspace {
    TransformWorkspace() = default;
    TransformWorkspace(const TransformWorkspace&) = delete;
    TransformWorkspace& operator=(const TransformWorkspace&) = delete;
    ~TransformWorkspace();
    void reset();
    unsigned long long* acquire(size_t words);
    size_t size = 0;
private:
    unsigned long long* data = nullptr;
};

DeviceEdwardsSeeds edwards_gold_init(int device, unsigned p, const std::vector<uint64_t>& sigmas,
                                     mpz_srcptr modulus, const ecm_stage1::Stage1NttOptions&,
                                     TransformWorkspace* workspace = nullptr);
DeviceEdwardsSeeds edwards_prpll_init(int device, unsigned p, const std::vector<uint64_t>& sigmas, mpz_srcptr modulus,
                                      const ecm_stage1::Stage1NttOptions&);

struct Control {
    TransformWorkspace* workspace = nullptr;
    std::optional<size_t> device_budget;
    unsigned resume = 0;
    unsigned warmup_iterations = 0;
    std::function<void(const Plan&)> describe;
    std::function<void(size_t)> iterations_started;
    // Poll on the host with a completed cursor. Asynchronous CRT may still
    // have work queued; the checkpoint callback runs after both streams drain.
    struct Action { bool save = false, stop = false; };
    std::function<Action(unsigned)> poll;
    std::function<void(unsigned, const std::vector<uint32_t>&)> checkpoint;
    std::optional<unsigned> experimental_dataflow;
    bool modular_square_probe = false;
    bool describe_only = false;
    unsigned sample_target_ms = 0; // Tune only. Group repeated fixed-cursor blocks after a pilot.
    const std::vector<TuneBlock>* sample_blocks = nullptr; // Shortest pilot first, full block last.
};

// Initial slots (slot-major, then curve, then little-endian uint32 limbs):
// X(P), Z(P), X(2P), Z(2P), a24, affine x(P). All canonical mod 2^p-1.
// For resume the first four slots contain the saved ladder pair.
struct Run {
    std::vector<uint32_t> points;
    std::vector<double> device_ms, wall_ms;
    double setup_seconds = 0, readback_seconds = 0;
    double dictionary_gpu_ms = 0;
    double dictionary_inverse_ms = 0;
    double dictionary_root_check_ms = 0;
    bool dictionary_projective = false;
    double dictionary_host_ms = 0, dictionary_device_wall_ms = 0;
    bool dictionary_built_on_gpu = false;
    size_t dictionary_spectra_bytes = 0, dictionary_workspace_bytes = 0;
    size_t dictionary_fallback_host_bytes = 0;
    // Empty for the host dictionary. Otherwise 0=ready, 1=factor, 2=replay.
    std::vector<uint8_t> dictionary_status;
    std::vector<uint32_t> dictionary_factors;
    unsigned length = 0, digit_bits = 0, passes = 0, tile = 0, completed_bits = 0;
    unsigned dataflow = 0;
    unsigned blocks_per_sample = 1;
    unsigned sample_block_index = 0;
    bool stopped = false;
    size_t owned_bytes = 0, observed_bytes = 0, budget_bytes = 0;
};

// Scalar words are little-endian. Process the low bit_count bits from high
// to low, omitting the implicit leading 1.
Run ladder(int device, unsigned p, unsigned curves, const std::vector<uint32_t>& initial,
           const std::vector<uint32_t>& scalar, unsigned bit_count,
           const ecm_stage1::Stage1NttOptions&, const Control&, unsigned samples = 1);

// Edwards prototype. State is X/Y/Z in slot-major order. Digits are
// MSB-first. The table holds affine x, y, d*x*y, x+y per entry for host
// preparation or just the affine seed x, y, d for device preparation.
struct EdwardsNaf {
    unsigned window;
    const std::vector<int16_t>& digits;
    const std::vector<uint32_t>& dictionary;
    size_t dictionary_budget = 0;
    bool build_dictionary = false;
    // Convert the seed to a host table only if the automatic GPU builder's
    // temporary storage exceeds a limit. Keep the same lanes for checkpoints.
    std::function<std::vector<uint32_t>(Run&)> host_fallback;
    // Optional divisor of M_p for dictionary inverses and factor classification.
    mpz_srcptr check_modulus = nullptr;
    // Calibration can request canonical affine entries without a scalar replay.
    std::vector<uint32_t>* affine_output = nullptr;
    // The consumer may enqueue work on the producer's stream. The four
    // coordinate slots are valid until the next entry on that stream.
    std::function<void(unsigned, const uint32_t*, std::array<unsigned,4>, CUstream_st*)> device_affine_output;
    // Optional tail of the destination table, consumed in increasing entry
    // order on the producer stream. The caller owns this device storage.
    uint32_t* device_table = nullptr;
    size_t device_table_words = 0;
};
std::vector<uint32_t> auxiliary_points(int device, unsigned p, const std::vector<uint64_t>& sigmas,
                                       const ecm_stage1::Stage1NttOptions& options, TransformWorkspace* workspace = nullptr,
                                       size_t* owned_bytes = nullptr);
Run edwards_naf(int device, unsigned p, unsigned curves, const std::vector<uint32_t>& initial,
                const EdwardsNaf&, const ecm_stage1::Stage1NttOptions&, const Control&, unsigned samples = 1);
Run edwards_prpll_naf(int device, unsigned p, unsigned curves, const std::vector<uint32_t>& initial,
                      const EdwardsNaf&, const ecm_stage1::Stage1NttOptions&, const Control&, unsigned samples = 1);

// Standalone probe retains its byte-per-bit input and environment overrides.
Run ladder(int device, unsigned p, unsigned curves, const std::vector<uint32_t>& initial,
           const std::vector<uint8_t>& bits, unsigned window, unsigned samples, bool weighted = false);
} // namespace ecm_mersenne_ntt
