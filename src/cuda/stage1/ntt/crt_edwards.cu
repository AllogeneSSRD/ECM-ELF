#include "crt_edwards.h"
#include "crt32.cuh"
#include "../../../common/stage1/edwards/memory.h"
#include "../../../common/stage1/ntt/dictionary.h"
#include "tune.h"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <thread>
#include <type_traits>
#include <vector>

namespace ecm_mersenne_ntt {
namespace {

namespace kernels = crt32;
namespace layout = stage1_layout;
using Clock = std::chrono::steady_clock;
using ecm_stage1::NttUse;
using ecm_stage1::Stage1NttOptions;
using kernels::DoubleMode;
using kernels::U;
static_assert(Edwards2XYFrequency == ecm_stage1::crt_edwards_fusion_dataflow);

struct CrtPacking {
    layout::Shape shape;
    U bound, modulus;
    bool fused;
    bool three = false;

    unsigned fields() const { return three ? 3 : 4; }
    unsigned scratch_rows = 8;
    DoubleMode doubling = DoubleMode::Original;

    bool direct_f = false;

    bool lift() const {
        if (direct_f) return true;
        return doubling == DoubleMode::Parity ? bound > (modulus-1)/4 :
               doubling == DoubleMode::Shared && bound > (modulus-1)/2;
    }
};

CrtPacking packing(unsigned p, const Stage1NttOptions& options) {
    const auto type = options.edwards_crt_type();
    const auto plan = ecm_stage1::edwards_crt_packing(type,p,options.length,options.bpw);
    if (!plan)
        throw std::invalid_argument("no legal Edwards CRT NTT packing for the requested exponent, length and digit bound");
    using Fusion = Stage1NttOptions::CrtFusion;
    if (options.crt_fusion == Fusion::FourWay && !plan->fused)
        throw std::invalid_argument("Edwards CRT four-way fusion exceeds the coefficient bound");
    CrtPacking result{{p,(p+31)/32,0,plan->length,plan->bpw,plan->digits},
                       plan->bound,ecm_stage1::edwards_crt_modulus(type),plan->fused && options.crt_fusion != Fusion::Separate};
    const bool can_mix = type == 20 && p <= ecm_stage1::crt20_mixed_max_exp(plan->length,options.bpw);
    if (!can_mix && options.uses[NttUse::MixedThree] == 1)
        throw std::invalid_argument("Edwards CRT mixed addition exceeds Type20 two-product capacity");
    result.three = can_mix && options.uses.value_or(NttUse::MixedThree,1);
    // Type20 reuses dead input coordinates for the four products.
    // Mixed addition needs E,H,C,F,G or just E,F,G,H.
    if (type == 20) result.scratch_rows = result.three ? 5 : 4;
    if (options.uses[NttUse::CrtDoubleShared] == 1) {
        if (type != 20 || plan->fused || !ecm_stage1::edwards_crt_double_shared_eligible(p,plan->length,options.bpw))
            throw std::invalid_argument("Edwards CRT double sharing requires a Type20 packing outside four-way capacity");
        result.doubling = DoubleMode::Shared;
        // With 2U < Q only F=G-2C can cross Q. Its parity is determined
        // by X^2+Y^2, so we can recover F without materializing C.
        result.direct_f = can_mix && result.bound <= (result.modulus-1)/2;
        return result;
    }
    if (type == 20 && options.length && options.crt_fusion != Fusion::Separate) {
        if (const char* selected = std::getenv("ECM_EXPERIMENT_EDWARDS_CRT_FUSION")) {
            const std::string_view mode(selected);
            if (mode == "parity") {
                if (p > ecm_stage1::crt_weighted_continuous_exp(type,plan->length,2) ||
                    result.bound > (result.modulus-1)/2)
                    throw std::invalid_argument("Edwards CRT parity fusion exceeds the coefficient bound");
                result.doubling = DoubleMode::Parity;
            }
        }
    }
    return result;
}

// The device producer borrows the tail of the CRT table. Host imports
// use a bounded staging buffer even for the largest dictionaries.
constexpr unsigned upload_entries = 16;
struct Storage {
    size_t spectra_per_curve, upload_per_curve, fixed, other_per_curve;
    size_t per_curve() const { return spectra_per_curve + upload_per_curve + other_per_curve; }
};

Storage storage(const CrtPacking& plan, unsigned window, bool linear) {
    const auto shape = plan.shape;
    const size_t entries = size_t{1} << (window - 2);
    const size_t row = shape.length * sizeof(uint2);
    const size_t limbs = shape.words * sizeof(uint32_t);
    // Two weights, two 2L twiddle tables, digit and limb geometry, bias and its input.
    const unsigned output_words = linear ? (2 * shape.p + 33) / 32 : shape.words;
    const size_t fixed = 7 * row + size_t(shape.length) * sizeof(WeightedDigit) +
        output_words * sizeof(WeightedLimb) + limbs + (shape.length % 3 ? 0 : 2 * sizeof(uint2)) +
        (plan.lift() ? shape.length / 2 * sizeof(uint2) : 0);
    return {plan.fields() * entries * row, plan.fields() * std::min<size_t>(entries,upload_entries) * limbs,
            fixed, 4 * row + (5 + plan.scratch_rows) * limbs};
}

BatchMemory capacity(const Storage& sizes, unsigned naf_budget_mb, const Stage1NttOptions& options, size_t free) {
    const size_t budget = memory_budget(free,options.memory_mib);
    const size_t available = budget > sizes.fixed ? budget - sizes.fixed : 0;
    const auto by_device = available / sizes.per_curve();
    // Reserve enough streaming upload space for the host fallback.
    // The GPU producer checks its additional scratch against the remaining budget.
    const auto dictionary_limit = size_t(naf_budget_mb) * ecm_edwards_memory::mb;
    const auto by_dictionary = dictionary_limit ? dictionary_limit /
        (sizes.spectra_per_curve + sizes.upload_per_curve) : options.max_batch;
    return {sizes.per_curve(),budget,options.memory_mib,naf_budget_mb,
        unsigned(std::min({size_t(options.max_batch),by_device,by_dictionary}))};
}

void check(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

template<class T>
struct Buffer {
    T* data = nullptr;
    explicit Buffer(size_t count) {
        if (!count) return;
        const auto error = cudaMalloc(&data,count*sizeof(T));
        if (error == cudaErrorMemoryAllocation) throw BudgetError("Edwards CRT NTT device allocation failed");
        check(error);
    }
    explicit Buffer(const std::vector<T>& source) : Buffer(source.size()) {
        if (!source.empty()) check(cudaMemcpy(data,source.data(),source.size()*sizeof(T),cudaMemcpyHostToDevice));
    }
    ~Buffer() { if (data) cudaFree(data); }
    Buffer(const Buffer&) = delete;
};

struct Stream {
    cudaStream_t value;
    Stream() { check(cudaStreamCreateWithFlags(&value,cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(value); }
};

struct Event {
    cudaEvent_t value;
    explicit Event(unsigned flags = cudaEventBlockingSync) { check(cudaEventCreateWithFlags(&value,flags)); }
    ~Event() { cudaEventDestroy(value); }
};

struct Graph {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    ~Graph() {
        if (executable) cudaGraphExecDestroy(executable);
        if (graph) cudaGraphDestroy(graph);
    }
};

// Opt-in diagnostic. Both stream groups use disjoint slices of these same
// allocations, so reserve once for the union of their address ranges.
struct CrtL2Experiment {
    cudaAccessPolicyWindow window{};
    size_t previous_limit = 0;
    bool restore_limit = false;

    ~CrtL2Experiment() {
        if (restore_limit)
            (void)cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize,previous_limit);
    }

    void configure(int device, cudaStream_t main, cudaStream_t secondary,
                   void* spectrum, size_t spectrum_bytes, void* state, size_t state_bytes) {
        const char* configured = std::getenv("ECM_EXPERIMENT_CRT20_L2");
        const std::string_view mode = configured ? configured : "";
        if (mode.empty() || mode == "off") return;
        if (mode != "spectrum" && mode != "state")
            throw std::invalid_argument("ECM_EXPERIMENT_CRT20_L2 expects off, spectrum or state");

        int capacity = 0, max_window = 0;
        check(cudaDeviceGetAttribute(&capacity,cudaDevAttrMaxPersistingL2CacheSize,device));
        check(cudaDeviceGetAttribute(&max_window,cudaDevAttrMaxAccessPolicyWindowSize,device));
        if (!capacity || !max_window) {
            std::fprintf(stderr,"stage1_crt20_l2: mode=%s unavailable on this device\n",configured);
            return;
        }
        const bool frequencies = mode == "spectrum";
        window.base_ptr = frequencies ? spectrum : state;
        window.num_bytes = std::min(frequencies ? spectrum_bytes : state_bytes,size_t(max_window));
        check(cudaDeviceGetLimit(&previous_limit,cudaLimitPersistingL2CacheSize));
        const size_t requested = std::min(window.num_bytes,size_t(capacity));
        check(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize,requested));
        restore_limit = true;
        size_t actual = 0;
        check(cudaDeviceGetLimit(&actual,cudaLimitPersistingL2CacheSize));
        window.hitRatio = std::min(1.0f,float(actual) / float(window.num_bytes));
        window.hitProp = cudaAccessPropertyPersisting;
        window.missProp = cudaAccessPropertyNormal;

        // Signed columns are submitted directly; zero runs also get an explicit
        // kernel-node attribute before graph instantiation.
        cudaStreamAttrValue attribute{};
        attribute.accessPolicyWindow = window;
        check(cudaStreamSetAttribute(main,cudaStreamAttributeAccessPolicyWindow,&attribute));
        if (secondary)
            check(cudaStreamSetAttribute(secondary,cudaStreamAttributeAccessPolicyWindow,&attribute));
        std::fprintf(stderr,"stage1_crt20_l2: mode=%s window_bytes=%zu reserve_bytes=%zu hit_ratio=%.4f streams=%u\n",
                     configured,window.num_bytes,actual,double(window.hitRatio),secondary ? 2u : 1u);
    }

    void apply(cudaGraph_t graph) const {
        if (!window.num_bytes) return;
        size_t count = 0;
        check(cudaGraphGetNodes(graph,nullptr,&count));
        std::vector<cudaGraphNode_t> nodes(count);
        check(cudaGraphGetNodes(graph,nodes.data(),&count));
        cudaKernelNodeAttrValue attribute{};
        attribute.accessPolicyWindow = window;
        for (size_t i = 0; i < count; ++i) {
            cudaGraphNodeType type{};
            check(cudaGraphNodeGetType(nodes[i],&type));
            if (type == cudaGraphNodeTypeKernel)
                check(cudaGraphKernelNodeSetAttribute(nodes[i],cudaKernelNodeAttributeAccessPolicyWindow,&attribute));
        }
    }
};

struct CurveGroup {
    cudaStream_t stream;
    unsigned first, count;
    std::array<Graph,65> zeros;
    std::array<Graph,1u << (ecm_stage1::crt_signed_graph_max_window-1)> nonzero{};

    Graph& replay(unsigned count, int digit) {
        // Positive and negative digits bind the same affine entry with
        // different signs. A captured column also owns this group's offsets.
        return digit ? nonzero.at(unsigned(std::abs(digit))-1 + unsigned(digit<0)) : zeros[count];
    }
};

// Each stream tracks its own submitted and completed replay windows. A marker
// covers several windows to keep the event traffic small.
struct ReplayQueue {
    static constexpr unsigned windows_per_marker = 4;
    static constexpr unsigned marker_count = 4;
    static constexpr unsigned max_lead = windows_per_marker*marker_count;
    struct Marker {
        Event event{cudaEventDisableTiming};
        unsigned cursor = 0;
    };
    std::array<Marker,marker_count> markers;
    unsigned submitted = 0, completed = 0;
    unsigned head = 0, pending = 0;

    bool ready(unsigned limit) const { return submitted < limit && pending < markers.size(); }
    void advance() {
        while (pending) {
            const auto& marker = markers[head];
            const auto status = cudaEventQuery(marker.event.value);
            if (status == cudaErrorNotReady) break;
            check(status);
            completed = marker.cursor;
            head = (head+1)%markers.size();
            --pending;
        }
    }
    void record(cudaStream_t stream,unsigned cursor) {
        auto& marker = markers[(head+pending)%markers.size()];
        marker.cursor = cursor;
        check(cudaEventRecord(marker.event.value,stream));
        submitted = cursor;
        ++pending;
    }
    void reset(unsigned cursor) {
        submitted = completed = cursor;
        head = pending = 0;
    }
};

struct ReplayTiming {
    double device_ms = 0, wall_ms = 0;
    unsigned completed = 0;
    bool stopped = false;
};

// The positive odd-multiple table is shared by both signs. The two mixed
// addition formulas operate on canonical products from the selected domain.
__global__ void negative_factors(uint32_t* output, const uint32_t* state, const uint32_t* products,
                                 layout::Shape shape) {
    const auto row = [&](const uint32_t* base,unsigned slot) {
        return base + layout::limb(shape,slot,blockIdx.x,0);
    };
    const unsigned op = blockIdx.y;
    const auto* x = op == 0 || op == 3 ? row(products,1) : row(state,2);
    const auto* y = row(products,op == 0 || op == 3 ? 0 : 2);
    kernels::store_carry<false>(output,shape,[=](unsigned i,uint32_t mask) {
        return U(x[i]) + (y[i] ^ (op == 0 || op == 2 ? mask : 0));
    });
}

// A cyclic one-bit rotation doubles a residue modulo 2^p-1.
__device__ inline uint32_t twice_word(const uint32_t* a, unsigned i, uint32_t mask, layout::Shape shape) {
    const auto high = i ? a[i-1] >> 31 : a[shape.words-1] >> ((shape.p-1)%32);
    return ((a[i] << 1) | high) & mask;
}

// Add three p-bit vectors with one carry scan. Rotate the majority
// bits across the partial top limb to fold the carry modulo 2^p-1.
template<class Load>
__device__ inline void store_three(uint32_t* output, layout::Shape shape, Load load) {
    kernels::store_carry<false>(output,shape,[=](unsigned i,uint32_t mask) {
        const unsigned prev = i ? i-1 : shape.words-1;
        const auto majority = [](uint3 v) { return (v.x & v.y) | ((v.x ^ v.y) & v.z); };
        const auto v = load(i);
        const auto in = majority(load(prev)) >> (i ? 31 : (shape.p-1)%32);
        const auto carry = ((majority(v) << 1) | (in & 1)) & mask;
        return U((v.x ^ v.y ^ v.z) & mask) + carry;
    });
}

// P=Xx, Q=Yy, R=Tt, S=(Y±X)(y+x) with the dictionary sign
// handled by the row formulas. The only live input coordinate is Z.
__global__ void four_factors(uint32_t* factors, const uint32_t* state, layout::Shape shape, bool negative) {
    const size_t pitch = size_t(shape.curves)*shape.words;
    const auto* z = state + size_t(blockIdx.x)*shape.words;
    const auto* p = z + pitch;
    const auto* q = p + pitch;
    const auto* t = q + pitch;
    const auto* s = t + pitch;
    const auto op = blockIdx.y;
    if (op == 0) {
        // Positive E=S-P-Q, negative E=Q-P-S.
        store_three(factors,shape,[=](unsigned i) {
            return make_uint3(negative ? q[i] : s[i],~p[i],~(negative ? s[i] : q[i]));
        });
    } else {
        const auto* a = op == 3 ? q : z;
        const auto* b = op == 3 ? p : t;
        const bool subtract = negative ? op == 2 : op != 2;
        kernels::store_carry<false>(factors,shape,[=](unsigned i,uint32_t mask) {
            return U(a[i]) + (b[i] ^ (subtract ? mask : 0));
        });
    }
}

// Products A=X^2, B=Y^2, C=Z^2, D=XY are already reduced.
// One block owns a single output row. No intermediate sum crosses blocks.
__global__ void separate_factors(uint32_t* factors, const uint32_t* products, layout::Shape shape) {
    const size_t pitch = size_t(shape.curves)*shape.words;
    const auto* a = products + size_t(blockIdx.x)*shape.words;
    const auto* b = a + pitch;
    const auto* c = b + pitch;
    const auto* xy = c + pitch;
    const auto op = blockIdx.y;
    if (op == 0) {
        auto* out = factors + size_t(blockIdx.x)*shape.words;
        for (unsigned i=threadIdx.x; i<shape.words; i+=blockDim.x)
            out[i] = twice_word(xy,i,layout::limb_mask(shape,i),shape);
        return;
    }
    if (op == 1) {
        store_three(factors,shape,[=](unsigned i) {
            return make_uint3(a[i],b[i],~twice_word(c,i,~0u,shape));
        });
    } else {
        kernels::store_carry<false>(factors,shape,[=](unsigned i,uint32_t mask) {
            return U(a[i]) + (b[i] ^ (op == 3 ? mask : 0));
        });
    }
}

__global__ void shared_double_difference(uint32_t* output, const uint32_t* g, const uint32_t* z_squared,
                                         layout::Shape shape) {
    const size_t row = size_t(blockIdx.x) * shape.words;
    g += row;
    z_squared += row;
    // Doubling a canonical residue modulo 2^p - 1 is a cyclic one-bit shift.
    kernels::store_carry<false>(output,shape,[=](unsigned i,uint32_t mask) {
        return U(g[i]) + (twice_word(z_squared,i,mask,shape) ^ mask);
    });
}

template<class Field, bool Linear, bool Cubic, unsigned InverseThreads = kernels::threads, bool FixedRadix4 = true>
Run execute(int device, CrtPacking plan, const std::vector<uint32_t>& initial, const EdwardsNaf& naf,
            const Stage1NttOptions& options, const Control& control, const BatchMemory& memory, unsigned samples,
            unsigned forward_threads = kernels::threads) {
    using V = typename Field::value;
    constexpr unsigned threads = kernels::threads;
    const auto shape = plan.shape;
    using SupportsDualStream = std::is_same<Field,kernels::Dual>;
    const bool dual_stream = SupportsDualStream::value && shape.curves > 1 && options.uses[NttUse::CrtDualStream] == 1;
    const bool async_stream = dual_stream && options.uses[NttUse::CrtDualStreamAsync] == 1;
    const size_t stride = size_t(shape.curves) * shape.words;
    const size_t plane = size_t(shape.curves) * shape.length;
    const unsigned entries = 1u << (naf.window - 2);
    const unsigned columns = unsigned(naf.digits.size());
    const unsigned graph_limit = unsigned(options.window < 0 ? 16 : options.window);
    const int graph_mode = options.uses.value_or(NttUse::CrtSignedGraph,0);
    const bool signed_graph = graph_mode == 1;
    const bool split_graph = graph_mode == 2;
    if (graph_mode && (!SupportsDualStream::value ||
        !ecm_stage1::crt_signed_graph_available(naf.window,graph_limit,graph_mode)))
        throw std::invalid_argument("invalid Type20 signed column graph mode, graph length or NAF window");
    const unsigned slice = graph_limit ? graph_limit : 16;
    const auto width = Cubic ? shape.length / 3 : shape.length;
    unsigned log_width = 0;
    for (unsigned n = width; n > 1; n /= 2) ++log_width;
    const auto output_words = Linear ? (2*shape.p + 33) / 32 : shape.words;
    const size_t smem = shape.length * sizeof(V);
    const size_t inverse_smem = smem + output_words * sizeof(U);
    Run result;
    result.length = shape.length;
    result.digit_bits = shape.bpw;
    result.passes = 1;
    result.tile = log_width;
    result.completed_bits = control.resume;
    result.budget_bytes = memory.device_budget_bytes;
    const auto sizes = storage(plan,naf.window,Linear);
    result.owned_bytes = sizes.fixed + sizes.per_curve() * shape.curves;
    result.dictionary_spectra_bytes = sizes.spectra_per_curve * shape.curves;
    result.dictionary_workspace_bytes = sizes.upload_per_curve * shape.curves;
    const size_t persistent_bytes = result.owned_bytes - result.dictionary_workspace_bytes;
    Plan description{};
    description.length = shape.length;
    description.bpw = shape.bpw;
    description.digits = shape.digits;
    description.tile = log_width;
    description.window = graph_limit;
    description.tile_threads = forward_threads;
    description.inverse_tile_threads = InverseThreads;
    description.tile_smem_bytes = unsigned(smem);
    description.inverse_tile_smem_bytes = unsigned(inverse_smem);
    description.passes = 1;
    description.weighted = !Linear;
    description.source = "crt32";
    description.forward = description.inverse = (Cubic ? "3x" : "") + std::to_string(log_width);
    description.edwards_crt_type = options.edwards_crt_type();
    const auto bpw_limit = Linear ? shape.bpw : options.bpw;
    description.max_exp = ecm_stage1::edwards_crt_max_exp(description.edwards_crt_type,shape.length,bpw_limit,plan.fused);
    description.coefficient_bound = plan.bound * (plan.fused ? 4 : 1);
    description.field_modulus = plan.modulus;
    if (SupportsDualStream::value && options.uses[NttUse::CrtDualStream] != ecm_stage1::NttUses::automatic)
        description.uses[NttUse::CrtDualStream] = int(dual_stream);
    if (dual_stream) description.uses[NttUse::CrtDualStreamAsync] = options.uses[NttUse::CrtDualStreamAsync];
    if (plan.fused) description.dataflow = Edwards2XYFrequency;
    const bool lifted_path = plan.doubling != DoubleMode::Original;
    if (lifted_path) {
        const bool shared = plan.doubling == DoubleMode::Shared;
        const unsigned terms = shared ? 2 : 4;
        description.source = shared ? "crt32-shared" : "crt32-parity";
        const unsigned cap = ecm_stage1::crt_weighted_continuous_exp(20,shape.length,terms/2);
        description.max_exp = bpw_limit ? std::min(cap,bpw_limit * shape.length) : cap;
        description.coefficient_bound = (plan.direct_f ? 4 : terms) * plan.bound;
        if (shared) description.uses[NttUse::CrtDoubleShared] = 1;
        else description.dataflow = Edwards2XYFrequency;
    }
    if (description.edwards_crt_type == 20) {
        description.uses[NttUse::CrtSignedGraph] = options.uses[NttUse::CrtSignedGraph];
        const auto cap = ecm_stage1::crt20_mixed_max_exp(shape.length,bpw_limit);
        if (shape.p <= cap) description.uses[NttUse::MixedThree] = int(plan.three);
        if (plan.three) {
            description.max_exp = std::min(description.max_exp,cap);
            description.coefficient_bound = std::max(description.coefficient_bound,2 * plan.bound);
        }
    }
    result.dataflow = description.dataflow;
    if (control.describe) control.describe(description);

    if (control.describe_only) return result;

    const auto geometry = Linear ? kernels::linear_geometry(shape,output_words) : weighted_geometry(shape.p,shape.length);
    const auto begin_setup = Clock::now();
    size_t free_before, total;
    check(cudaMemGetInfo(&free_before,&total));
    std::vector<V> forward_weight, inverse_weight;
    if constexpr (Linear) {
        forward_weight.assign(shape.length,Field::encode(Field::encode(Field::literal(1))));
        inverse_weight.assign(shape.length,Field::reciprocal(Field::literal(shape.length)));
    } else {
        kernels::weighted_pair_weights<Field>(shape,geometry,forward_weight,inverse_weight);
    }
    const Buffer<V> fw(forward_weight), iw(inverse_weight);
    const Buffer<V> ft(kernels::twiddle<Field>(width,false,true)), it(kernels::twiddle<Field>(width,true,true));
    const Buffer<V> fc(kernels::cubic_table<Field>(width,Cubic,false)), ic(kernels::cubic_table<Field>(width,Cubic,true));
    const Buffer<WeightedDigit> digits(geometry.digits);
    const Buffer<WeightedLimb> limbs(geometry.limbs);
    std::vector<uint2> square_bits;
    if (plan.lift()) {
        square_bits.reserve(shape.length / 2);
        for (unsigned j = 0; j < shape.length; j += 2) {
            const unsigned bit = geometry.digits[j].bit;
            const unsigned first = geometry.digits[j/2].bit;
            const unsigned second = geometry.digits[j/2+shape.length/2].bit;
            square_bits.push_back({2*first == bit ? first+1 : 0,
                                   2*second == shape.p+bit ? second+1 : 0});
        }
    }
    const Buffer<uint2> diagonal(square_bits);
    const kernels::Tables<Field> tables{fw.data,iw.data,ft.data,it.data,fc.data,ic.data,digits.data,
        {nullptr,nullptr,digits.data,limbs.data,geometry.wraps},width,log_width};
    const unsigned fields = plan.fields();
    const bool need_bias = plan.fused || lifted_path || plan.three;
    Buffer<uint32_t> state(5*stride), scratch(plan.scratch_rows*stride);
    Buffer<V> spectrum(4*plane), dictionary(fields*entries*plane), bias(need_bias ? shape.length : 0);
    Stream stream;
    Event start, end;
    std::optional<Stream> side_stream;
    std::optional<Event> side_end;
    if (dual_stream) {
        side_stream.emplace();
        side_end.emplace();
    }
    const auto q = stream.value;
    const auto forward_plain = kernels::forward<Field,false,Cubic,true,Linear,false,FixedRadix4>;
    const auto forward_indexed = kernels::forward<Field,false,Cubic,true,Linear,true,FixedRadix4>;
    auto fused_inverse = kernels::inverse<Field,false,Cubic,true,true,Linear,false,Linear,
                                           InverseThreads,false,false,0,FixedRadix4>;
    [[maybe_unused]] auto lifted_inverse = fused_inverse;
    auto product_inverse = kernels::inverse<Field,false,Cubic,false,true,Linear,true,Linear,
                                             InverseThreads,false,false,0,FixedRadix4>;
    if constexpr (!Linear) {
        if (!plan.fused)
            product_inverse = kernels::inverse<Field,false,Cubic,false,true,false,true,false,
                                               InverseThreads,true,false,0,FixedRadix4>;
    }
    // Bind the production kernels once, before graph capture. Dictionary
    // exports always use the generic forward transform and natural ordering.
    auto grouped_forward = forward_indexed;
    bool grouped = dual_stream;
    using MixedKernel = void (*)(uint32_t*,const V*,const V*,layout::Shape,kernels::Tables<Field>,
                                 layout::Indices,layout::Indices,kernels::MixedInput);
    [[maybe_unused]] MixedKernel mixed_inverse = nullptr;
    if constexpr (SupportsDualStream::value) {
        lifted_inverse = kernels::inverse<Field,false,Cubic,true,true,false,false,false,InverseThreads,false,true>;
        grouped_forward = kernels::forward<Field,false,Cubic,true,false,true,FixedRadix4,true>;
        mixed_inverse = kernels::inverse<Field,false,Cubic,false,true,false,false,false,
                                         InverseThreads,false,false,0,FixedRadix4,true>;
        [[maybe_unused]] const auto bind = [&](auto length) {
            constexpr unsigned n = decltype(length)::value;
            if constexpr (n == 768 || n == 1024) {
                grouped = true;
                grouped_forward = kernels::forward<Field,false,Cubic,true,false,true,true,true,n,InverseThreads>;
            }
            product_inverse = kernels::inverse<Field,false,Cubic,false,true,false,true,false,InverseThreads,false,false,n>;
            fused_inverse = kernels::inverse<Field,false,Cubic,true,true,false,false,false,InverseThreads,false,false,n>;
            lifted_inverse = kernels::inverse<Field,false,Cubic,true,true,false,false,false,InverseThreads,false,true,n>;
            mixed_inverse = kernels::inverse<Field,false,Cubic,false,true,false,false,false,InverseThreads,false,false,n,true,true>;
        };
        if constexpr (Cubic && InverseThreads == 256) {
            if (shape.length == 768) bind(std::integral_constant<unsigned,768>{});
            if (shape.length == 1536) bind(std::integral_constant<unsigned,1536>{});
        } else if constexpr (!Cubic) {
            if (shape.length == 512) bind(std::integral_constant<unsigned,512>{});
            if constexpr (InverseThreads == 256) {
                if (shape.length == 1024) bind(std::integral_constant<unsigned,1024>{});
                if (shape.length == 2048) bind(std::integral_constant<unsigned,2048>{});
            }
        }
    }
    if (smem > 45056) {
        check(cudaFuncSetAttribute(forward_indexed,
            cudaFuncAttributeMaxDynamicSharedMemorySize,int(smem)));
        if (grouped) check(cudaFuncSetAttribute(grouped_forward,
            cudaFuncAttributeMaxDynamicSharedMemorySize,int(smem)));
        check(cudaFuncSetAttribute(forward_plain,
            cudaFuncAttributeMaxDynamicSharedMemorySize,int(smem)));
    }
    if (inverse_smem > 45056) {
        check(cudaFuncSetAttribute(product_inverse,cudaFuncAttributeMaxDynamicSharedMemorySize,int(inverse_smem)));
        if (plan.fused) check(cudaFuncSetAttribute(fused_inverse,
            cudaFuncAttributeMaxDynamicSharedMemorySize,int(inverse_smem)));
        if constexpr (std::is_same_v<Field,kernels::Dual>) {
            if (lifted_path) check(cudaFuncSetAttribute(
                lifted_inverse,
                cudaFuncAttributeMaxDynamicSharedMemorySize,int(inverse_smem)));
        }
    }

    check(cudaMemcpyAsync(state.data,initial.data(),initial.size()*sizeof(uint32_t),cudaMemcpyHostToDevice,q));
    // The dictionary packer can run on a separate nonblocking producer stream.
    check(cudaStreamSynchronize(nullptr));
    if (naf.build_dictionary) {
        const auto started = Clock::now();
        size_t free_before_producer;
        check(cudaMemGetInfo(&free_before_producer,&total));
        const auto prepare = [&] {
            if (naf.dictionary_budget && naf.dictionary_budget <= result.dictionary_spectra_bytes)
                throw BudgetError("Edwards CRT dictionary leaves no GPU builder workspace");
            const auto dictionary_budget = naf.dictionary_budget ? naf.dictionary_budget - result.dictionary_spectra_bytes : 0;
            const std::vector<int16_t> no_digits;
            EdwardsNaf producer{naf.window,no_digits,naf.dictionary,dictionary_budget,true};
            producer.check_modulus = naf.check_modulus;
            producer.device_table = reinterpret_cast<uint32_t*>(dictionary.data);
            producer.device_table_words = result.dictionary_spectra_bytes / sizeof(uint32_t);
            producer.device_affine_output = [&](unsigned entry,const uint32_t* input,std::array<unsigned,4> slots,
                                               cudaStream_t producer_stream) {
                forward_indexed<<<fields*shape.curves,forward_threads,smem,producer_stream>>>(
                    dictionary.data + fields*plane*entry,input,shape,tables,{{slots[0],slots[1],slots[2],slots[3]}});
                check(cudaGetLastError());
            };
            Stage1NttOptions gold;
            gold.convolution = ecm_stage1::NttConvolution::Weighted;
            Control setup;
            setup.device_budget = memory.device_budget_bytes - persistent_bytes;
            return edwards_naf(device,shape.p,shape.curves,initial,producer,gold,setup);
        };
        std::optional<Run> prepared;
        try {
            prepared = prepare();
        } catch (const BudgetError&) {
            if (!naf.host_fallback) throw;
        } catch (const std::runtime_error& error) {
            if (!naf.host_fallback || std::string_view(error.what()) != cudaGetErrorString(cudaErrorMemoryAllocation)) throw;
            cudaGetLastError();
        }
        if (prepared) {
            result.dictionary_built_on_gpu = true;
            result.dictionary_status = std::move(prepared->dictionary_status);
            result.dictionary_factors = std::move(prepared->dictionary_factors);
            result.dictionary_gpu_ms = prepared->dictionary_gpu_ms;
            result.dictionary_inverse_ms = prepared->dictionary_inverse_ms;
            result.dictionary_root_check_ms = prepared->dictionary_root_check_ms;
            result.dictionary_workspace_bytes = prepared->dictionary_spectra_bytes + prepared->dictionary_workspace_bytes;
            result.owned_bytes = persistent_bytes + prepared->owned_bytes;
            result.observed_bytes = (free_before > free_before_producer ? free_before - free_before_producer : 0) + prepared->observed_bytes;
            result.dictionary_device_wall_ms = 1000 * std::chrono::duration<double>(Clock::now()-started).count();
        }
    }
    if (!result.dictionary_built_on_gpu) {
        std::vector<uint32_t> host_table;
        if (naf.build_dictionary) {
            const auto started = Clock::now();
            host_table = naf.host_fallback(result);
            result.dictionary_host_ms = 1000 * std::chrono::duration<double>(Clock::now()-started).count();
            result.dictionary_fallback_host_bytes = host_table.size()*sizeof(uint32_t);
        }
        const auto dict_started = Clock::now();
        const auto& table = naf.build_dictionary ? host_table : naf.dictionary;
        const Buffer<uint32_t> uploaded(fields * std::min(entries,upload_entries) * stride);
        size_t free_after;
        check(cudaMemGetInfo(&free_after,&total));
        result.observed_bytes = free_before > free_after ? free_before - free_after : 0;
        check(cudaEventRecord(start.value,q));
        for (unsigned first=0; first<entries; first+=upload_entries) {
            const unsigned count = std::min(entries-first,upload_entries);
            // Host tables retain the four-coordinate ABI. Skip x+y on upload.
            const size_t packed = fields*stride*sizeof(uint32_t);
            check(cudaMemcpy2DAsync(uploaded.data,packed,table.data()+4ull*first*stride,
                                    4*stride*sizeof(uint32_t),packed,count,cudaMemcpyHostToDevice,q));
            forward_plain<<<fields*count*shape.curves,forward_threads,smem,q>>>(
                dictionary.data+fields*first*plane,uploaded.data,shape,tables,{});
            check(cudaGetLastError());
        }
        check(cudaEventRecord(end.value,q));
        check(cudaEventSynchronize(end.value));
        float ms;
        check(cudaEventElapsedTime(&ms,start.value,end.value));
        result.dictionary_gpu_ms = ms;
        result.dictionary_device_wall_ms = 1000 * std::chrono::duration<double>(Clock::now()-dict_started).count();
    }
    if (need_bias) {
        std::vector<uint32_t> all_max(shape.words,UINT32_MAX);
        all_max.back() >>= (32-shape.p%32)%32;
        const Buffer<uint32_t> uploaded(all_max.size());
        check(cudaMemcpyAsync(uploaded.data,all_max.data(),all_max.size()*sizeof(uint32_t),cudaMemcpyHostToDevice,q));
        forward_plain<<<1,forward_threads,smem,q>>>(bias.data,uploaded.data,shape,tables,{});
        kernels::square_bias<Field><<<1,threads,0,q>>>(bias.data,shape.length);
        check(cudaGetLastError());
        check(cudaStreamSynchronize(q));
    }

    CrtL2Experiment l2_experiment;
    if (options.edwards_crt_type() == 20)
        l2_experiment.configure(device,q,dual_stream ? side_stream->value : nullptr,
                                spectrum.data,4*plane*sizeof(V),state.data,5*stride*sizeof(uint32_t));
    const unsigned first_count = dual_stream ? (shape.curves+1)/2 : shape.curves;
    std::array<CurveGroup,2> groups{{{q,0,first_count,{}},
        {dual_stream ? side_stream->value : nullptr,first_count,shape.curves-first_count,{}}}};
    const unsigned group_count = dual_stream ? 2 : 1;
    // A group starts partway through every slot. The physical slot stride is
    // shared with dictionary preparation and checkpoint readback.
    const auto capture = [&](cudaStream_t queue,Graph& graph,const auto& run) {
        if (graph.executable) return;
        check(cudaStreamBeginCapture(queue,cudaStreamCaptureModeThreadLocal));
        run();
        check(cudaStreamEndCapture(queue,&graph.graph));
        l2_experiment.apply(graph.graph);
        check(cudaGraphInstantiateWithFlags(&graph.executable,graph.graph,0));
    };
    const auto step = [&](CurveGroup& group,int digit,bool prepare_parts = false) {
        const auto queue = group.stream;
        const size_t offset = size_t(group.first)*shape.words;
        auto* current = state.data+offset;
        auto* factors = scratch.data+offset;
        auto* product_rows = SupportsDualStream::value ? current : factors+4*stride;
        auto* frequencies = spectrum.data+size_t(group.first)*shape.length;
        const auto transform = [&](const uint32_t* input,unsigned count,layout::Indices indices) {
            if (grouped)
                grouped_forward<<<dim3(group.count,count),forward_threads,smem,queue>>>(frequencies,input,shape,tables,indices);
            else
                forward_indexed<<<count*group.count,forward_threads,smem,queue>>>(frequencies,input,shape,tables,indices);
        };
        const auto multiply = [&](uint32_t* dst,const V* rhs,unsigned count,layout::Indices a,layout::Indices b) {
            product_inverse<<<dim3(group.count,count),InverseThreads,inverse_smem,queue>>>(
                dst,frequencies,rhs,shape,tables,a,b,{});
        };
        const auto sums = [&](uint32_t* dst,const uint32_t* a,const uint32_t* b,unsigned count,
                              layout::Indices left,layout::Indices right,unsigned subtract = 0) {
            kernels::point_sums<<<dim3(group.count,count),threads,0,queue>>>(dst,a,b,shape,left,right,subtract);
        };
        const auto finish_point = [&](unsigned count) {
            transform(factors,4,{{0,1,2,3}});
            multiply(current,frequencies,count,{{0,2,1,0}},{{1,3,2,3}});
        };
        const auto double_lifted = [&] {
            if constexpr (SupportsDualStream::value) {
                lifted_inverse<<<dim3(group.count,4),InverseThreads,inverse_smem,queue>>>(factors,frequencies,bias.data,shape,tables,
                        {},{},{current,diagonal.data,plan.direct_f ? DoubleMode::Parity : plan.doubling});
                if (plan.doubling == DoubleMode::Shared && !plan.direct_f) {
                    shared_double_difference<<<group.count,threads,0,queue>>>(factors+stride,factors+2*stride,
                        current+4*stride,shape);
                }
            }
        };
        const auto double_fused = [&] {
            fused_inverse<<<dim3(group.count,4),InverseThreads,inverse_smem,queue>>>(factors,frequencies,bias.data,shape,tables,{},{},{});
        };
        const bool negative = digit < 0;
        // Only the product kernel needs the dictionary address. For mode 2
        // slots 0/1 cache prefixes (one for three spectra), 2/3 the tails.
        const auto emit = [&](unsigned slot,const auto& run) {
            if (!digit || !split_graph) return run();
            auto& part = group.nonzero[slot];
            if (prepare_parts) capture(queue,part,run);
            else check(cudaGraphLaunch(part.executable,queue));
        };
        emit(plan.three ? 0 : unsigned(negative),[&] {
            transform(current,3,{{0,1,2}});
            if (lifted_path) {
                double_lifted();
            } else if (plan.fused) {
                double_fused();
            } else {
                multiply(product_rows,frequencies,4,{{0,1,2,0}},{{0,1,2,1}});
                if constexpr (SupportsDualStream::value) {
                    separate_factors<<<dim3(group.count,4),threads,0,queue>>>(factors,product_rows,shape);
                } else {
                    sums(factors,product_rows,product_rows,4,{{3,0,0,0}},{{3,1,1,1}},8);
                    sums(current+4*stride,product_rows,product_rows,1,{{2}},{{2}});
                    sums(factors+stride,factors,current,1,{{1}},{{4}},1);
                }
            }
            if constexpr (SupportsDualStream::value) {
                if (digit && !plan.three) {
                    // Z,X,Y,T leaves four contiguous rows after Z for the
                    // products. The final multiplication restores X,Y,Z.
                    transform(factors,4,{{0,1,2,3}});
                    multiply(current,frequencies,4,{{1,0,2,0}},{{2,1,3,3}});
                    sums(current+4*stride,current,current,1,{{2}},{{1}},unsigned(negative));
                    transform(current,4,{{1,2,3,4}});
                    return;
                }
            }
            finish_point(digit ? 4 : 3);
            if (!digit) return;
            if (plan.three) {
                transform(current,3,{{0,1,3}});
            } else {
                sums(current+4*stride,current,current,1,{{1}},{{0}},unsigned(negative));
                transform(current,4,{{0,1,3,4}});
            }
        });
        if (!digit) return;
        if (!prepare_parts) {
            const unsigned index = unsigned(std::abs(digit)) / 2;
            const auto* affine = dictionary.data + fields*plane*index + size_t(group.first)*shape.length;
            if (plan.three) {
                mixed_inverse<<<dim3(group.count,3),InverseThreads,inverse_smem,queue>>>(
                    factors,frequencies,affine,shape,tables,{},{},{bias.data,negative});
            } else multiply(SupportsDualStream::value ? current+stride : product_rows,affine,4,{{0,1,2,3}},{{0,1,2,3}});
        }
        emit(2+unsigned(negative),[&] {
            if (plan.three) {
                // Slots E,H,C -> E,H,C,F,G. Both signs reuse the same entry.
                sums(factors+3*stride,current,factors,2,{{2,2}},{{2,2}},negative ? 2 : 1);
                transform(factors,4,{{0,3,4,1}});
                multiply(current,frequencies,3,{{0,2,1}},{{1,3,2}});
                return;
            }
            if constexpr (SupportsDualStream::value) {
                four_factors<<<dim3(group.count,4),threads,0,queue>>>(factors,current,shape,negative);
            } else if (negative) {
                negative_factors<<<dim3(group.count,4),threads,0,queue>>>(factors,current,product_rows,shape);
                sums(factors,factors,product_rows,1,{{0}},{{3}},1);
            } else {
                sums(current+4*stride,product_rows,product_rows,1,{{3}},{{0}},1);
                kernels::mixed_factors<<<dim3(group.count,4),threads,0,queue>>>(factors,current,product_rows,shape);
            }
            finish_point(3);
        });
    };

    // Share the replay plan between tune samples and production. A zero run
    // is keyed by length. Whole nonzero columns are keyed by signed digit.
    const auto prepare_graph = [&](unsigned count,int digit) {
        for (unsigned g = 0; g < group_count; ++g) {
            auto& group = groups[g];
            capture(group.stream,group.replay(count,digit),[&] {
                for (unsigned i = 0; i < count; ++i) step(group,digit);
            });
        }
    };
    const auto zero_end = [](const auto& digits, unsigned i, unsigned last) {
        auto next = i + 1;
        while (next < last && !digits[next]) ++next;
        return next;
    };
    const auto prepare = [&](const auto& digits, unsigned first, unsigned count, unsigned seam) {
        for (; graph_limit && first < count;) {
            const auto stop = seam ? std::min(count,first + seam - first % seam) : count;
            const auto last = first + std::min(stop - first,slice);
            for (unsigned i = first; i < last;) {
                const int digit = digits[i];
                const auto next = digit ? i+1 : zero_end(digits,i,last);
                if (digit && split_graph) {
                    for (unsigned g=0; g<group_count; ++g) step(groups[g],digit,true);
                } else if (!digit || signed_graph) prepare_graph(next-i,digit);
                i = next;
            }
            first = last;
        }
        if (graph_mode) {
            size_t available;
            check(cudaMemGetInfo(&available,&total));
            if (available < free_before)
                result.observed_bytes = std::max(result.observed_bytes,free_before-available);
        }
    };
    result.setup_seconds = std::chrono::duration<double>(Clock::now()-begin_setup).count();
    const auto read = [&] {
        const auto started = Clock::now();
        result.points.resize(3*stride);
        check(cudaMemcpy(result.points.data(),state.data,3*stride*sizeof(uint32_t),cudaMemcpyDeviceToHost));
        result.readback_seconds += std::chrono::duration<double>(Clock::now()-started).count();
    };
    const auto replay_slice = [&](const auto& digits,unsigned first,unsigned last,unsigned group_first,unsigned count) {
        for (unsigned i = first; i < last;) {
            const int digit = digits[i];
            if (!graph_limit || (digit && !signed_graph)) {
                for (unsigned g = group_first; g < group_first+count; ++g) step(groups[g],digit);
                ++i;
            } else {
                const auto next = digit ? i+1 : zero_end(digits,i,last);
                for (unsigned g = group_first; g < group_first+count; ++g) {
                    auto& group = groups[g];
                    check(cudaGraphLaunch(group.replay(next-i,digit).executable,group.stream));
                }
                i = next;
            }
        }
    };
    const auto begin_timing = [&] {
        check(cudaEventRecord(start.value,q));
        if (dual_stream) check(cudaStreamWaitEvent(groups[1].stream,start.value,0));
    };
    const auto finish_timing = [&](Clock::time_point wall_started) {
        check(cudaGetLastError());
        if (dual_stream) {
            check(cudaEventRecord(side_end->value,groups[1].stream));
            check(cudaStreamWaitEvent(q,side_end->value,0));
        }
        check(cudaEventRecord(end.value,q));
        check(cudaEventSynchronize(end.value));
        float ms;
        check(cudaEventElapsedTime(&ms,start.value,end.value));
        return std::pair{double(ms), 1000 * std::chrono::duration<double>(Clock::now()-wall_started).count()};
    };
    const auto timed = [&](const auto& replay) {
        const auto wall_started = Clock::now();
        begin_timing();
        replay();
        return finish_timing(wall_started);
    };
    const auto replay_async = [&](unsigned windows,const auto& submit,const auto& poll,const auto& save) {
        ReplayTiming timing;
        if (!windows) return timing;
        std::array<ReplayQueue,2> queues;
        auto wall_started = Clock::now();
        begin_timing();
        const auto drain = [&] {
            const auto [ms,wall_ms] = finish_timing(wall_started);
            timing.device_ms += ms;
            timing.wall_ms += wall_ms;
        };
        auto next_poll = Clock::time_point{};
        for (;;) {
            for (auto& queue : queues) queue.advance();
            if (const auto now = Clock::now(); now >= next_poll) {
                next_poll = now + std::chrono::milliseconds(1);
                const auto action = poll(std::min(queues[0].completed,queues[1].completed));
                if (action.save || action.stop) {
                    // Already submitted work cannot be rewound. Bring the
                    // trailing stream to the furthest submitted window.
                    const unsigned frontier = std::max(queues[0].submitted,queues[1].submitted);
                    for (unsigned g = 0; g < 2; ++g)
                        if (queues[g].submitted < frontier) submit(queues[g].submitted,frontier,g,1);
                    drain();
                    if (action.save) save(frontier);
                    timing.completed = frontier;
                    timing.stopped = action.stop;
                    if (action.stop || frontier == windows) return timing;
                    for (auto& queue : queues) queue.reset(frontier);
                    wall_started = Clock::now();
                    begin_timing();
                }
            }
            if (queues[0].submitted == windows && queues[1].submitted == windows) break;
            const bool together = queues[0].submitted == queues[1].submitted &&
                queues[0].ready(windows) && queues[1].ready(windows);
            bool submitted = false;
            for (unsigned g = 0; g < 2;) {
                const unsigned count = together ? 2 : 1;
                // Limit how far the faster stream can get ahead so a pause
                // only has a bounded amount of already queued work to drain.
                const unsigned other = queues[1-g].submitted;
                const unsigned limit = other + std::min(windows-other,ReplayQueue::max_lead);
                if (queues[g].ready(limit)) {
                    const unsigned first = queues[g].submitted;
                    const unsigned last = first + std::min(limit-first,ReplayQueue::windows_per_marker);
                    submit(first,last,g,count);
                    for (unsigned at = g; at < g+count; ++at) queues[at].record(groups[at].stream,last);
                    submitted = true;
                }
                g += count;
            }
            if (!submitted) std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        drain();
        timing.completed = windows;
        return timing;
    };
    if (control.sample_blocks) {
        const auto& blocks = *control.sample_blocks;
        const auto& target = control.sample_target_ms;
        const auto measure = [&](const TuneBlock& block, unsigned repeats) {
            const auto& digits = block.digits.empty() ? naf.digits : block.digits;
            check(cudaMemcpyAsync(state.data,initial.data(),initial.size()*sizeof(uint32_t),cudaMemcpyHostToDevice,q));
            if constexpr (SupportsDualStream::value) {
                std::vector<std::pair<unsigned,unsigned>> slices;
                for (unsigned first = 0; first < block.steps;) {
                    const auto stop = block.span ? std::min(block.steps,first + block.span - first % block.span) : block.steps;
                    const auto last = first + std::min(stop-first,slice);
                    slices.emplace_back(first,last);
                    first = last;
                }
                const unsigned windows = unsigned(slices.size())*repeats;
                const auto submit = [&](unsigned first,unsigned last,unsigned g,unsigned count) {
                    for (; first < last; ++first) {
                        const auto [begin,end] = slices[first%slices.size()];
                        replay_slice(digits,begin,end,g,count);
                    }
                };
                if (async_stream) {
                    const auto timing = replay_async(windows,submit,[](unsigned) { return Control::Action{}; },[](unsigned) {});
                    return std::pair{timing.device_ms,timing.wall_ms};
                }
                double device_ms = 0, wall_ms = 0;
                for (unsigned i = 0; i < windows; ++i) {
                    const auto [ms,wall] = timed([&] { submit(i,i+1,0,group_count); });
                    device_ms += ms;
                    wall_ms += wall;
                }
                return std::pair{device_ms,wall_ms};
            }
            return timed([&] {
                for (unsigned repeat = 0; repeat < repeats; ++repeat) {
                    for (unsigned first = 0; first < block.steps;) {
                        const auto stop = block.span ? std::min(block.steps,first + block.span - first % block.span) : block.steps;
                        const auto last = first + std::min(stop - first,slice);
                        replay_slice(digits,first,last,0,group_count);
                        first = last;
                    }
                }
            });
        };
        const auto warm = [&](const TuneBlock& block) {
            prepare(block.digits.empty() ? naf.digits : block.digits,0,block.steps,block.span);
            return measure(block,1).first;
        };
        const double pilot = warm(blocks.front());
        const double fit = target * double(blocks.front().steps) / std::max(0.001,pilot);
        while (result.sample_block_index + 1 < blocks.size() &&
               blocks[result.sample_block_index+1].steps <= fit)
            ++result.sample_block_index;
        const auto& block = blocks[result.sample_block_index];
        const auto block_ms = result.sample_block_index ? warm(block) : pilot;
        result.blocks_per_sample = unsigned(std::clamp(std::round(target / std::max(0.001,block_ms)),
            1., double(UINT32_MAX / block.steps)));
        read();
        auto endpoint = std::move(result.points);
        std::vector<uint32_t> group_endpoint;
        for (unsigned sample = 0; sample < samples; ++sample) {
            if (control.poll && control.poll(0).stop) {
                result.stopped = true;
                break;
            }
            const auto [ms,wall] = measure(block,result.blocks_per_sample);
            result.device_ms.push_back(ms);
            result.wall_ms.push_back(wall);
            read();
            if (!sample) group_endpoint = std::move(result.points);
            else if (result.points != group_endpoint)
                throw std::runtime_error("nondeterministic Edwards CRT NTT endpoint");
        }
        result.points = std::move(endpoint);
        result.completed_bits = block.steps;
        return result;
    }
    prepare(naf.digits,control.resume,columns,0);
    result.setup_seconds = std::chrono::duration<double>(Clock::now()-begin_setup).count();
    if (control.iterations_started) control.iterations_started(memory.device_budget_bytes - persistent_bytes);
    // A checkpoint can already be at the final column. In that case there
    // is no replay event ordering the initial upload before readback.
    if (control.resume == columns) check(cudaStreamSynchronize(q));
    if (async_stream) {
        const unsigned remaining = columns-control.resume;
        const unsigned windows = remaining/slice + (remaining%slice != 0);
        const auto cursor = [&](unsigned i) { return i == windows ? columns : control.resume+i*slice; };
        const auto submit = [&](unsigned first,unsigned last,unsigned g,unsigned count) {
            for (; first < last; ++first) replay_slice(naf.digits,cursor(first),cursor(first+1),g,count);
        };
        const auto timing = replay_async(windows,submit,[&](unsigned i) {
            auto action = control.poll ? control.poll(cursor(i)) : Control::Action{};
            action.save = action.save && bool(control.checkpoint);
            return action;
        },[&](unsigned i) {
            read();
            control.checkpoint(cursor(i),result.points);
        });
        result.completed_bits = cursor(timing.completed);
        result.stopped = timing.stopped;
        if (!result.stopped) read();
        result.device_ms.push_back(timing.device_ms);
        result.wall_ms.push_back(timing.wall_ms);
        return result;
    }
    double elapsed = 0, wall = 0;
    while (result.completed_bits < columns) {
        const unsigned first = result.completed_bits;
        const auto action = control.poll ? control.poll(first) : Control::Action{};
        if (action.save && control.checkpoint) {
            read();
            control.checkpoint(first,result.points);
        }
        if (action.stop) {
            result.stopped = true;
            break;
        }
        const auto last = first + std::min(columns - first,slice);
        const auto [ms,wall_ms] = timed([&] { replay_slice(naf.digits,first,last,0,group_count); });
        elapsed += ms;
        wall += wall_ms;
        result.completed_bits = last;
    }
    if (!result.stopped) read();
    result.device_ms.push_back(elapsed);
    result.wall_ms.push_back(wall);
    return result;
}

} // namespace

BatchMemory edwards_crt_capacity(int device, unsigned p, unsigned window, unsigned naf_budget_mb,
                                 const Stage1NttOptions& options) {
    if (!window) window = 6;
    if (window < 2 || window > 12) throw std::invalid_argument("invalid Edwards CRT NAF window");
    const auto plan = packing(p,options);
    check(cudaSetDevice(device));
    size_t free, total;
    check(cudaMemGetInfo(&free,&total));
    auto memory = capacity(storage(plan,window,options.edwards_crt_type() == 13),naf_budget_mb,options,free);
    const size_t entries = size_t{1} << (window - 2);
    const size_t words = plan.shape.words;
    const auto host = ecm_edwards_memory::ntt_host_budget() / (words * sizeof(uint32_t));
    const bool gpu = ecm_edwards::ntt::production_device_dictionary(p,memory.max_curves,window,options.naf_gpu_min_bits);
    const auto scratch = (gpu ? 1 : 8) * entries;
    const auto host_curves = host > scratch ? (host - scratch) / (gpu ? 11 : 4 * entries + 9) : 0;
    memory.max_curves = unsigned(std::min<size_t>(host_curves,memory.max_curves));
    return memory;
}

Run edwards_crt_naf(int device, unsigned p, unsigned curves, const std::vector<uint32_t>& initial,
                    const EdwardsNaf& naf, const Stage1NttOptions& options, const Control& control, unsigned samples) {
    auto plan = packing(p,options);
    plan.shape.curves = curves;
    const size_t stride = size_t(curves) * plan.shape.words;
    if (!curves || options.window < -1 || options.window > 64 ||
        naf.window < 2 || naf.window > 12 || naf.affine_output || naf.device_affine_output ||
        control.resume > naf.digits.size() || (!control.describe_only && initial.size() != 3*stride))
        throw std::invalid_argument("invalid Edwards CRT NAF state");
    const unsigned entries = 1u << (naf.window - 2);
    if (!control.describe_only && naf.dictionary.size() != (naf.build_dictionary ? 3 : 4*entries)*stride)
        throw std::invalid_argument("invalid Edwards CRT NAF dictionary size");
    for (int digit : naf.digits)
        if (digit && (!(digit & 1) || unsigned(std::abs(digit)) >= 2*entries))
            throw std::invalid_argument("invalid Edwards CRT NAF digit");
    const auto memory = edwards_crt_capacity(device,p,naf.window,
        unsigned(naf.dictionary_budget / ecm_edwards_memory::mb),options);
    if (curves > memory.max_curves) throw BudgetError("Edwards CRT NTT exceeds its batch memory budget");
    if (options.edwards_crt_type() == 13) {
        if (curves < 64 || plan.shape.length == 512)
            return execute<kernels::KoalaTeddy,true,false,kernels::threads,false>(device,plan,initial,naf,options,control,memory,samples);
        return execute<kernels::KoalaTeddy,true,false>(device,plan,initial,naf,options,control,memory,samples);
    }
    constexpr unsigned short_inverse_threads = 128;
    const auto length = plan.shape.length;
    const bool short_batch = length <= 512 && curves >= 128 &&
        plan.shape.words <= short_inverse_threads * ecm_stage1::crt_edwards_cyclic_limbs;
    // The 192-point first radix-3 layer has 64 butterflies even for a small batch.
    // The smaller inverse block trades limb parallelism for better block occupancy.
    unsigned forward_threads = kernels::threads;
    if (short_batch) forward_threads = length <= 256 ? 64 : 128;
    else if (length == 192) forward_threads = 64;
    const auto weighted = [&](auto field, auto cubic) {
        using Field = decltype(field);
        if (short_batch)
            return execute<Field,false,decltype(cubic)::value,short_inverse_threads>(
                device,plan,initial,naf,options,control,memory,samples,forward_threads);
        return execute<Field,false,decltype(cubic)::value>(
            device,plan,initial,naf,options,control,memory,samples,forward_threads);
    };
    const auto dispatch = [&](auto field) {
        if (length % 3 == 0) return weighted(field,std::true_type{});
        return weighted(field,std::false_type{});
    };
    if (options.edwards_crt_type() == 21) return dispatch(kernels::Dual21{});
    return dispatch(kernels::Dual{});
}

} // namespace ecm_mersenne_ntt
