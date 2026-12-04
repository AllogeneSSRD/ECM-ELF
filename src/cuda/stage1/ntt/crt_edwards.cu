#include "crt_edwards.h"
#include "crt32.cuh"
#include "tune.h"

#include <array>
#include <chrono>

namespace ecm_mersenne_ntt {
namespace {

namespace kernels = crt32;
namespace layout = stage1_layout;
using Clock = std::chrono::steady_clock;
using ecm_stage1::Stage1NttOptions;
using kernels::U;

struct CrtPacking {
    layout::Shape shape;
    U bound, modulus;
    bool fused;
};

CrtPacking packing(unsigned p, const Stage1NttOptions& options) {
    const auto type = options.edwards_crt_type();
    const auto plan = ecm_stage1::edwards_crt_packing(type,p,options.length,options.bpw);
    if (!plan)
        throw std::invalid_argument("no legal Edwards CRT NTT packing for the requested exponent, length and digit bound");
    return {{p,(p+31)/32,0,plan->length,plan->bpw,plan->digits},
            plan->bound,ecm_stage1::edwards_crt_modulus(type),plan->fused};
}

struct Storage {
    size_t spectra_per_curve, upload_per_curve, fixed, other_per_curve;
    size_t per_curve() const { return spectra_per_curve + upload_per_curve + other_per_curve; }
};

Storage storage(layout::Shape shape, unsigned window, bool linear) {
    const size_t entries = size_t{1} << (window - 2);
    const size_t row = shape.length * sizeof(uint2);
    const size_t limbs = shape.words * sizeof(uint32_t);
    // Two weights, two 2L twiddle tables, digit and limb geometry, bias and its input.
    const unsigned output_words = linear ? (2 * shape.p + 33) / 32 : shape.words;
    const size_t fixed = 7 * row + size_t(shape.length) * sizeof(WeightedDigit) +
        output_words * sizeof(WeightedLimb) + limbs + (shape.length % 3 ? 0 : 2 * sizeof(uint2));
    return {4 * entries * row, 4 * entries * limbs, fixed, 4 * row + 13 * limbs};
}

BatchMemory capacity(const Storage& sizes, unsigned naf_budget_mb, size_t dictionary_limit,
                     const Stage1NttOptions& options, size_t free) {
    const size_t budget = memory_budget(free,options.memory_mib);
    const size_t available = budget > sizes.fixed ? budget - sizes.fixed : 0;
    const auto by_device = available / sizes.per_curve();
    // The temporary upload buffer is counted during the dictionary build.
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
    Event() { check(cudaEventCreateWithFlags(&value,cudaEventBlockingSync)); }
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

template<class Field, bool Linear, bool Cubic>
Run execute(CrtPacking plan, const std::vector<uint32_t>& initial, const EdwardsNaf& naf,
            const Stage1NttOptions& options, const Control& control, const BatchMemory& memory) {
    using V = typename Field::value;
    constexpr unsigned threads = kernels::threads;
    const auto shape = plan.shape;
    const size_t stride = size_t(shape.curves) * shape.words;
    const size_t plane = size_t(shape.curves) * shape.length;
    const unsigned entries = 1u << (naf.window - 2);
    const unsigned columns = unsigned(naf.digits.size());
    const unsigned graph_limit = unsigned(options.window < 0 ? 16 : options.window);
    const unsigned slice = graph_limit ? graph_limit : 16;
    const auto width = Cubic ? shape.length / 3 : shape.length;
    unsigned log_width = 0;
    for (unsigned n = width; n > 1; n /= 2) ++log_width;
    const auto output_words = Linear ? (2*shape.p + 33) / 32 : shape.words;
    const size_t smem = shape.length * sizeof(V);
    const size_t inverse_smem = smem + output_words * sizeof(U);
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
    const kernels::Tables<Field> tables{fw.data,iw.data,ft.data,it.data,fc.data,ic.data,digits.data,
        {nullptr,nullptr,digits.data,limbs.data,geometry.wraps},width,log_width};
    Buffer<uint32_t> state(5*stride), products(4*stride), efg(4*stride);
    Buffer<V> spectrum(4*plane), dictionary(4*entries*plane), bias(plan.fused ? shape.length : 0);
    Stream stream;
    Event start, end;
    const auto q = stream.value;
    if (smem > 45056) {
        check(cudaFuncSetAttribute(kernels::forward<Field,false,Cubic,true,Linear,true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,int(smem)));
        check(cudaFuncSetAttribute(kernels::forward<Field,false,Cubic,true,Linear>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,int(smem)));
    }
    if (inverse_smem > 45056) {
        check(cudaFuncSetAttribute(kernels::inverse<Field,false,Cubic,false,true,Linear,true,Linear>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,int(inverse_smem)));
        if (plan.fused) check(cudaFuncSetAttribute(kernels::inverse<Field,false,Cubic,true,true,Linear,false,Linear>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,int(inverse_smem)));
    }

    Run result;
    result.length = shape.length;
    result.digit_bits = shape.bpw;
    result.passes = 1;
    result.tile = log_width;
    result.completed_bits = control.resume;
    result.budget_bytes = memory.device_budget_bytes;
    const auto sizes = storage(shape,naf.window,Linear);
    result.owned_bytes = sizes.fixed + sizes.per_curve() * shape.curves;
    result.dictionary_spectra_bytes = sizes.spectra_per_curve * shape.curves;
    result.dictionary_workspace_bytes = sizes.upload_per_curve * shape.curves;
    Plan description{};
    description.length = shape.length;
    description.bpw = shape.bpw;
    description.digits = shape.digits;
    description.tile = log_width;
    description.window = graph_limit;
    description.tile_threads = description.inverse_tile_threads = threads;
    description.tile_smem_bytes = unsigned(smem);
    description.inverse_tile_smem_bytes = unsigned(inverse_smem);
    description.passes = 1;
    description.weighted = !Linear;
    description.source = "crt32";
    description.forward = description.inverse = (Cubic ? "3x" : "") + std::to_string(log_width);
    description.edwards_crt_type = options.edwards_crt_type();
    description.max_exp = ecm_stage1::edwards_crt_max_exp(description.edwards_crt_type,shape.length,options.bpw);
    description.coefficient_bound = plan.bound * (plan.fused ? 4 : 1);
    description.field_modulus = plan.modulus;
    if (plan.fused) description.dataflow = Edwards2XYFrequency;
    if (control.describe) control.describe(description);

    check(cudaMemcpyAsync(state.data,initial.data(),initial.size()*sizeof(uint32_t),cudaMemcpyHostToDevice,q));
    const auto dict_started = Clock::now();
    {
        const Buffer<uint32_t> uploaded(naf.dictionary);
        size_t free_after;
        check(cudaMemGetInfo(&free_after,&total));
        result.observed_bytes = free_before > free_after ? free_before - free_after : 0;
        check(cudaEventRecord(start.value,q));
        kernels::forward<Field,false,Cubic,true,Linear><<<4*entries*shape.curves,threads,smem,q>>>(
            dictionary.data,uploaded.data,shape,tables);
        check(cudaGetLastError());
        check(cudaEventRecord(end.value,q));
        check(cudaEventSynchronize(end.value));
        float ms;
        check(cudaEventElapsedTime(&ms,start.value,end.value));
        result.dictionary_gpu_ms = ms;
    }
    result.dictionary_device_wall_ms = 1000 * std::chrono::duration<double>(Clock::now()-dict_started).count();
    if (plan.fused) {
        std::vector<uint32_t> all_max(shape.words,UINT32_MAX);
        all_max.back() >>= (32-shape.p%32)%32;
        const Buffer<uint32_t> uploaded(all_max);
        kernels::forward<Field,false,Cubic,true,Linear><<<1,threads,smem,q>>>(bias.data,uploaded.data,shape,tables);
        kernels::square_bias<Field><<<1,threads,0,q>>>(bias.data,shape.length);
        check(cudaGetLastError());
        check(cudaStreamSynchronize(q));
    }

    const auto transform = [&](const uint32_t* input, unsigned count, layout::Indices indices) {
        kernels::forward<Field,false,Cubic,true,Linear,true><<<count*shape.curves,threads,smem,q>>>(
            spectrum.data,input,shape,tables,indices);
    };
    const auto multiply = [&](uint32_t* dst,const V* rhs,unsigned count,layout::Indices a,layout::Indices b) {
        kernels::inverse<Field,false,Cubic,false,true,Linear,true,Linear><<<dim3(shape.curves,count),threads,inverse_smem,q>>>(
            dst,spectrum.data,rhs,shape,tables,a,b);
    };
    const auto sums = [&](uint32_t* dst,const uint32_t* a,const uint32_t* b,unsigned count,
                          layout::Indices left,layout::Indices right,unsigned subtract = 0) {
        kernels::point_sums<<<dim3(shape.curves,count),threads,0,q>>>(dst,a,b,shape,left,right,subtract);
    };
    const auto finish_point = [&](unsigned count) {
        transform(efg.data,4,{{0,1,2,3}});
        multiply(state.data,spectrum.data,count,{{0,2,1,0}},{{1,3,2,3}});
    };
    const auto step = [&](int digit) {
        transform(state.data,3,{{0,1,2}});
        if (plan.fused) {
            kernels::inverse<Field,false,Cubic,true,true,Linear,false,Linear><<<dim3(shape.curves,4),threads,inverse_smem,q>>>(
                efg.data,spectrum.data,bias.data,shape,tables);
        } else {
            multiply(products.data,spectrum.data,4,{{0,1,2,0}},{{0,1,2,1}});
            sums(efg.data,products.data,products.data,4,{{3,0,0,0}},{{3,1,1,1}},8);
            sums(state.data+4*stride,products.data,products.data,1,{{2}},{{2}});
            sums(efg.data+stride,efg.data,state.data,1,{{1}},{{4}},1);
        }
        finish_point(digit ? 4 : 3);
        if (!digit) return;

        const bool negative = digit < 0;
        sums(state.data+4*stride,state.data,state.data,1,{{1}},{{0}},unsigned(negative));
        transform(state.data,4,{{0,1,3,4}});
        const unsigned index = unsigned(std::abs(digit)) / 2;
        multiply(products.data,dictionary.data+4*plane*index,4,{{0,1,2,3}},{{0,1,2,3}});
        if (negative) {
            negative_factors<<<dim3(shape.curves,4),threads,0,q>>>(efg.data,state.data,products.data,shape);
            sums(efg.data,efg.data,products.data,1,{{0}},{{3}},1);
        } else {
            sums(state.data+4*stride,products.data,products.data,1,{{3}},{{0}},1);
            kernels::mixed_factors<<<dim3(shape.curves,4),threads,0,q>>>(efg.data,state.data,products.data,shape);
        }
        finish_point(3);
    };

    // Cache zero runs by their length. Nonzero columns bind an affine entry
    // directly, keeping graph ownership independent of the number of entries.
    std::array<Graph,65> zeros;
    const auto prepare_zero = [&](unsigned count) {
        auto& graph = zeros[count];
        if (!graph.executable) {
            check(cudaStreamBeginCapture(q,cudaStreamCaptureModeThreadLocal));
            for (unsigned i = 0; i < count; ++i) step(0);
            check(cudaStreamEndCapture(q,&graph.graph));
            check(cudaGraphInstantiate(&graph.executable,graph.graph,0));
        }
    };
    const auto zero_end = [&](unsigned i, unsigned last) {
        auto next = i + 1;
        while (next < last && !naf.digits[next]) ++next;
        return next;
    };
    for (unsigned first = control.resume; graph_limit && first < columns;) {
        const unsigned last = first + std::min(columns - first,slice);
        for (unsigned i = first; i < last;) {
            if (naf.digits[i]) ++i;
            else {
                const auto next = zero_end(i,last);
                prepare_zero(next-i);
                i = next;
            }
        }
        first = last;
    }
    result.setup_seconds = std::chrono::duration<double>(Clock::now()-begin_setup).count();
    const auto read = [&] {
        const auto started = Clock::now();
        result.points.resize(3*stride);
        check(cudaMemcpy(result.points.data(),state.data,3*stride*sizeof(uint32_t),cudaMemcpyDeviceToHost));
        result.readback_seconds += std::chrono::duration<double>(Clock::now()-started).count();
    };
    if (control.iterations_started) control.iterations_started(memory.device_budget_bytes - result.owned_bytes);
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
        const auto wall_started = Clock::now();
        check(cudaEventRecord(start.value,q));
        for (unsigned i = first; i < last;) {
            const int digit = naf.digits[i];
            if (digit || !graph_limit) {
                step(digit);
                ++i;
            } else {
                const auto next = zero_end(i,last);
                check(cudaGraphLaunch(zeros[next-i].executable,q));
                i = next;
            }
        }
        check(cudaGetLastError());
        check(cudaEventRecord(end.value,q));
        check(cudaEventSynchronize(end.value));
        wall += 1000 * std::chrono::duration<double>(Clock::now()-wall_started).count();
        float ms;
        check(cudaEventElapsedTime(&ms,start.value,end.value));
        elapsed += ms;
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
    return capacity(storage(plan.shape,window,options.edwards_crt_type() == 13),
        naf_budget_mb,size_t(naf_budget_mb) << 20,options,free);
}

Run edwards_crt_naf(int device, unsigned p, unsigned curves, const std::vector<uint32_t>& initial,
                    const EdwardsNaf& naf, const Stage1NttOptions& options, const Control& control) {
    auto plan = packing(p,options);
    plan.shape.curves = curves;
    const size_t stride = size_t(curves) * plan.shape.words;
    if (!curves || options.window < -1 || options.window > 64 ||
        naf.window < 2 || naf.window > 12 || naf.build_dictionary || naf.affine_output ||
        control.resume > naf.digits.size() || initial.size() != 3*stride)
        throw std::invalid_argument("invalid Edwards CRT NAF state");
    const unsigned entries = 1u << (naf.window - 2);
    if (naf.dictionary.size() != 4*entries*stride)
        throw std::invalid_argument("invalid Edwards CRT NAF dictionary size");
    for (int digit : naf.digits)
        if (digit && (!(digit & 1) || unsigned(std::abs(digit)) >= 2*entries))
            throw std::invalid_argument("invalid Edwards CRT NAF digit");
    const auto memory = edwards_crt_capacity(device,p,naf.window,unsigned(naf.dictionary_budget >> 20),options);
    if (curves > memory.max_curves) throw BudgetError("Edwards CRT NTT exceeds its batch memory budget");
    if (options.edwards_crt_type() == 13)
        return execute<kernels::KoalaTeddy,true,false>(plan,initial,naf,options,control,memory);
    if (plan.shape.length % 3 == 0)
        return execute<kernels::Dual,false,true>(plan,initial,naf,options,control,memory);
    return execute<kernels::Dual,false,false>(plan,initial,naf,options,control,memory);
}

} // namespace ecm_mersenne_ntt
