// SPDX-License-Identifier: GPL-3.0-only
// Shared CUDA Driver replay for PRPLL plans exported by the isolated build.
#pragma once
#include <cuda.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ecm_prpll {
namespace fs = std::filesystem;

inline void cuda(CUresult result, const char* operation) {
    if (result == CUDA_SUCCESS) return;
    const char* name = nullptr;
    cuGetErrorName(result, &name);
    throw std::runtime_error(std::string(operation) + ": " + (name ? name : "CUDA error"));
}

inline std::vector<uint8_t> readBytes(const fs::path& path, size_t size = 0) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    const auto length = input.tellg();
    if (length <= 0 || (size && length != static_cast<std::streamoff>(size))) {
        throw std::runtime_error("invalid file length: " + path.string());
    }
    std::vector<uint8_t> bytes(static_cast<size_t>(length));
    if (!input.seekg(0).read(reinterpret_cast<char*>(bytes.data()), length)) {
        throw std::runtime_error("cannot read " + path.string());
    }
    return bytes;
}

struct Geometry {
    unsigned p{}, n{}, sm{};

    unsigned width(uint64_t word) const {
        // Boundaries are ceil(word * p / n), including the wrap at p.
        return unsigned(((word + 1) * p + n - 1) / n - (word * p + n - 1) / n);
    }
    size_t bytes() const { return (p + 7) / 8; }
    unsigned topMask() const { return 255u >> ((8 - p % 8) % 8); }
    unsigned maxWordBits() const { return (p+n-1)/n; }
    unsigned coefficientBoundBits() const {
        // Allow two radix units per signed digit for deferred carry. The DWT
        // coefficient has at most n products, alignment contributes at most
        // two, and this probe can also multiply by three.
        unsigned lengthBits = 0;
        for (unsigned left=n-1; left; left >>= 1) ++lengthBits;
        return 2*maxWordBits()+lengthBits+5;
    }
};

inline std::vector<int64_t> expand(const Geometry& geometry, const std::vector<uint8_t>& bytes) {
    if ((bytes.back() & ~geometry.topMask()) || (bytes.back() == geometry.topMask() &&
        std::all_of(bytes.begin(), bytes.end() - 1, [](auto byte) { return byte == 255; }))) {
        throw std::runtime_error("input must be a canonical residue modulo 2^p-1");
    }
    std::vector<int64_t> words(geometry.n);
    uint64_t bucket = 0;
    unsigned available = 0;
    size_t next = 0;
    for (size_t i = 0; i < words.size(); ++i) {
        auto bits = geometry.width(i);
        while (available < bits) {
            // Add the next byte to preserve any carry into an empty bit bucket.
            bucket += uint64_t(bytes.at(next++)) << available;
            available += 8;
        }
        const uint64_t base = uint64_t{1} << bits;
        const auto digit = bucket & (base - 1);
        const bool carry = digit >= base / 2;
        words[i] = int64_t(digit) - (carry ? int64_t(base) : 0);
        bucket = (bucket >> bits) + carry;
        available -= bits;
    }
    words.front() += int64_t(bucket);
    return words;
}

inline std::vector<uint8_t> compact(const Geometry& geometry, std::vector<int64_t>& words) {
    int64_t carry = 0;
    do {
        for (size_t i = 0; i < words.size(); ++i) {
            const auto bits = geometry.width(i);
            const auto value = words[i] + carry;
            words[i] = value & ((int64_t{1} << bits) - 1);
            carry = value >> bits;
        }
    } while (carry);
    std::vector<uint8_t> bytes;
    bytes.reserve(geometry.bytes());
    uint64_t bucket = 0;
    unsigned available = 0;
    for (size_t i = 0; i < words.size(); ++i) {
        bucket |= uint64_t(words[i]) << available;
        available += geometry.width(i);
        while (available >= 8) {
            bytes.push_back(uint8_t(bucket));
            bucket >>= 8;
            available -= 8;
        }
    }
    if (available) bytes.push_back(uint8_t(bucket));
    if (bytes.back() == geometry.topMask() &&
        std::all_of(bytes.begin(), bytes.end() - 1, [](auto byte) { return byte == 255; })) {
        std::fill(bytes.begin(),bytes.end(),uint8_t{});
    }
    return bytes;
}

struct Buffer {
    CUdeviceptr address{};
    size_t bytes{};
};

struct Launch {
    CUDA_KERNEL_NODE_PARAMS params{};
    std::vector<uint64_t> args;
    uint32_t bufferArgs{};
    std::string symbol;
};

using Phase = std::vector<Launch>;

// A batch can share read-only device tables. FFT3161 modules carry no
// quotient guard state, so their functions can also be shared between streams.
struct PlanAssets {
    std::vector<Buffer> tables;
    std::vector<CUmodule> modules;

    ~PlanAssets() {
        for (auto module : modules) if (module) cuModuleUnload(module);
        for (auto table : tables) if (table.address) cuMemFree(table.address);
    }
};

// P-1 lanes may have different exponents even with the same FFT shape.
// Only compare initialized, read-only tables. Keep no device allocations
// alive after the last session using them has synchronized its stream.
struct ConstantTable {
    CUdeviceptr address{};
    std::vector<uint8_t> bytes;
    ~ConstantTable() { if (address) cuMemFree(address); }
};

inline std::shared_ptr<ConstantTable> shareConstant(CUcontext context, std::vector<uint8_t> bytes) {
    static std::mutex mutex;
    static std::vector<std::pair<CUcontext,std::weak_ptr<ConstantTable>>> pool;
    std::lock_guard<std::mutex> lock(mutex);
    for (auto it=pool.begin(); it!=pool.end();) {
        if (it->second.expired()) {
            it=pool.erase(it);
            continue;
        }
        if (it->first==context) {
            if (auto table=it->second.lock(); table && table->bytes==bytes) return table;
        }
        ++it;
    }
    auto table=std::make_shared<ConstantTable>();
    table->bytes=std::move(bytes);
    cuda(cuMemAlloc(&table->address,table->bytes.size()), "allocate shared PRPLL table");
    cuda(cuMemcpyHtoD(table->address,table->bytes.data(),table->bytes.size()), "load shared PRPLL table");
    pool.emplace_back(context,table);
    return table;
}

struct Graph {
    CUgraph graph{};
    CUgraphExec executable{};

    Graph() { cuda(cuGraphCreate(&graph, 0), "create graph"); }
    ~Graph() {
        if (executable) cuGraphExecDestroy(executable);
        cuGraphDestroy(graph);
    }
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;
};

struct DynamicStepGraph {
    struct PatchNode {
        CUgraphNode node{};
        unsigned step_idx = 0;
        const Launch* launch0 = nullptr;
        const Launch* launch1 = nullptr;
        uint8_t current_bit = 0;
    };
    Graph graph;
    unsigned width = 0;
    std::vector<PatchNode> patches;
};

struct Session {
    CUdevice device{};
    CUcontext ctx{};
    CUstream stream{};
    CUevent start{}, stop{};
    std::vector<Buffer> buffers;
    std::vector<CUmodule> modules;
    std::shared_ptr<PlanAssets> assets;
    std::vector<std::shared_ptr<ConstantTable>> constants;
    CUkernelNodeAttrValue l2{};

    void open(int ordinal, unsigned sm) {
        cuda(cuInit(0), "initialize CUDA");
        cuda(cuDeviceGet(&device, ordinal), "select CUDA device");
        if (attribute(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR) * 10 +
            attribute(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR) != sm) {
            throw std::runtime_error("plan does not match the CUDA device architecture");
        }
        cuda(cuDevicePrimaryCtxRetain(&ctx, device), "open CUDA context");
        cuda(cuCtxSetCurrent(ctx), "select CUDA context");
        cuda(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "create stream");
        cuda(cuEventCreate(&start, CU_EVENT_DEFAULT), "create start event");
        cuda(cuEventCreate(&stop, CU_EVENT_DEFAULT), "create stop event");
    }

    unsigned attribute(CUdevice_attribute key) const {
        int value{};
        cuda(cuDeviceGetAttribute(&value, key, device), "read CUDA device attribute");
        return unsigned(value);
    }

    void setPersistentL2(Buffer hot, unsigned lanes) {
        const auto maxCache = attribute(CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE);
        const auto maxWindow = attribute(CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE);
        if (!maxCache || !maxWindow) return;
        const size_t windowBytes = std::min<size_t>(hot.bytes, maxWindow);
        const size_t totalHot = windowBytes * std::max(1u, lanes);
        // Reserve at most 75% of persisting L2 when multiple lanes run concurrently so shared
        // trig/weight tables are not evicted into streaming accesses on 24-32 MiB L2 GPUs.
        const size_t targetLimit = lanes > 1
            ? std::min<size_t>(maxCache, std::min(totalHot, size_t(maxCache) * 3 / 4))
            : std::min<size_t>(maxCache, totalHot);
        cuda(cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, targetLimit), "reserve persisting L2");
        auto& window = l2.accessPolicyWindow;
        window.base_ptr = reinterpret_cast<void*>(hot.address);
        window.num_bytes = windowBytes;
        window.hitRatio = std::min(1.0f, float(targetLimit) / float(std::max<size_t>(1, totalHot)));
        window.hitProp = CU_ACCESS_PROPERTY_PERSISTING;
        window.missProp = CU_ACCESS_PROPERTY_STREAMING;
    }

    void prepare(Graph& graph, const std::vector<const Phase*>& phases,
                 const std::map<CUdeviceptr,CUdeviceptr>& bindings = {}) const {
        CUgraphNode previous{};
        for (auto phase : phases) {
            for (const auto& launch : *phase) {
                auto params = launch.params;
                auto values = launch.args;
                std::vector<void*> pointers;
                pointers.reserve(values.size());
                for (size_t i=0; i<values.size(); ++i) {
                    if (launch.bufferArgs & (uint32_t{1} << i)) {
                        const auto binding = bindings.find(values[i]);
                        if (binding!=bindings.end()) values[i] = binding->second;
                    }
                    pointers.push_back(&values[i]);
                }
                params.kernelParams = pointers.data();
                CUgraphNode node{};
                cuda(cuGraphAddKernelNode(&node, graph.graph, previous ? &previous : nullptr,
                                         previous ? 1 : 0, &params), "append kernel node");
                if (l2.accessPolicyWindow.num_bytes) {
                    cuda(cuGraphKernelNodeSetAttribute(node, CU_KERNEL_NODE_ATTRIBUTE_ACCESS_POLICY_WINDOW, &l2),
                         "set kernel L2 policy");
                }
                previous = node;
            }
        }
#if CUDA_VERSION >= 12000
        cuda(cuGraphInstantiate(&graph.executable, graph.graph, 0), "instantiate graph");
#else
        cuda(cuGraphInstantiate(&graph.executable, graph.graph, nullptr, nullptr, 0), "instantiate graph");
#endif
        cuda(cuGraphUpload(graph.executable, stream), "upload graph");
    }

    void run(const Graph& graph) const { cuda(cuGraphLaunch(graph.executable, stream), "launch graph"); }

    static bool launchesEqual(const Launch& a, const Launch& b) {
        return a.params.func == b.params.func &&
               a.params.gridDimX == b.params.gridDimX &&
               a.params.gridDimY == b.params.gridDimY &&
               a.params.gridDimZ == b.params.gridDimZ &&
               a.params.blockDimX == b.params.blockDimX &&
               a.params.blockDimY == b.params.blockDimY &&
               a.params.blockDimZ == b.params.blockDimZ &&
               a.params.sharedMemBytes == b.params.sharedMemBytes &&
               a.args == b.args;
    }

    bool prepareDynamic(DynamicStepGraph& dg, const Phase& step0, const Phase& step1, unsigned width) const {
        if (!width || width > 32 || step0.size() != step1.size()) return false;
        dg.width = width;
        dg.patches.clear();
        CUgraphNode previous{};
        for (unsigned s = 0; s < width; ++s) {
            for (size_t j = 0; j < step0.size(); ++j) {
                const auto& launch = step0[j];
                auto params = launch.params;
                auto values = launch.args;
                std::vector<void*> pointers;
                pointers.reserve(values.size());
                for (size_t i = 0; i < values.size(); ++i) pointers.push_back(&values[i]);
                params.kernelParams = pointers.data();
                CUgraphNode node{};
                cuda(cuGraphAddKernelNode(&node, dg.graph.graph, previous ? &previous : nullptr,
                                         previous ? 1 : 0, &params), "append dynamic kernel node");
                if (l2.accessPolicyWindow.num_bytes) {
                    cuda(cuGraphKernelNodeSetAttribute(node, CU_KERNEL_NODE_ATTRIBUTE_ACCESS_POLICY_WINDOW, &l2),
                         "set dynamic kernel L2 policy");
                }
                if (!launchesEqual(step0[j], step1[j])) {
                    dg.patches.push_back({node, s, &step0[j], &step1[j], 0});
                }
                previous = node;
            }
        }
#if CUDA_VERSION >= 12000
        cuda(cuGraphInstantiate(&dg.graph.executable, dg.graph.graph, 0), "instantiate dynamic graph");
#else
        cuda(cuGraphInstantiate(&dg.graph.executable, dg.graph.graph, nullptr, nullptr, 0), "instantiate dynamic graph");
#endif
        cuda(cuGraphUpload(dg.graph.executable, stream), "upload dynamic graph");
        return true;
    }

    void runDynamic(DynamicStepGraph& dg, uint32_t pattern) const {
        for (auto& patch : dg.patches) {
            const uint8_t bit = uint8_t((pattern >> (dg.width - 1 - patch.step_idx)) & 1u);
            if (bit == patch.current_bit) continue;
            const auto& launch = *(bit ? patch.launch1 : patch.launch0);
            auto params = launch.params;
            auto values = launch.args;
            std::array<void*, 32> pointers{};
            for (size_t i = 0; i < values.size(); ++i) pointers[i] = &values[i];
            params.kernelParams = pointers.data();
            cuda(cuGraphExecKernelNodeSetParams(dg.graph.executable, patch.node, &params),
                 "update dynamic PRPLL step node");
            patch.current_bit = bit;
        }
        cuda(cuGraphLaunch(dg.graph.executable, stream), "launch dynamic PRPLL graph");
    }

    void runDirect(const Phase& phase) const {
        for (const auto& launch : phase) {
            const auto& p = launch.params;
            auto values = launch.args;
            std::array<void*,32> arguments{};
            for (size_t i=0; i<values.size(); ++i) arguments[i] = &values[i];
            cuda(cuLaunchKernel(p.func,p.gridDimX,p.gridDimY,p.gridDimZ,p.blockDimX,p.blockDimY,p.blockDimZ,
                                p.sharedMemBytes,stream,arguments.data(),nullptr),"launch PRPLL kernel");
        }
    }

    ~Session() {
        if (stream) cuStreamSynchronize(stream);
        if (start) cuEventDestroy(start);
        if (stop) cuEventDestroy(stop);
        if (stream) cuStreamDestroy(stream);
        for (auto module : modules) if (module) cuModuleUnload(module);
        for (size_t i = 0; i < buffers.size(); ++i)
            if (buffers[i].address && (i>=constants.size() || !constants[i]) &&
                (!assets || i >= assets->tables.size() || !assets->tables[i].address))
                cuMemFree(buffers[i].address);
        constants.clear();
        assets.reset();
        if (ctx) cuDevicePrimaryCtxRelease(device);
    }
};

struct Header {
    Geometry geometry;
    unsigned type = 71;
    uint64_t guardedMaxExp{};
    size_t input{}, checksum{}, hot{}, current{}, right{}, buffers{}, modules{};

    bool fits(bool allowGuarded) const {
        return geometry.coefficientBoundBits()<=90 ||
               (allowGuarded && guardedMaxExp && geometry.p<=guardedMaxExp);
    }
};

inline Header readHeader(std::istream& in) {
    Header h;
    std::string version;
    if (!(in >> version) || version != "ECM_PRPLL_PLAN_V4") {
        throw std::runtime_error("missing or invalid PRPLL plan");
    }
    auto& g = h.geometry;
    in >> h.type >> g.p >> g.n >> g.sm >> h.guardedMaxExp;
    in >> h.input >> h.checksum >> h.hot >> h.current >> h.right;
    if (!(in >> h.buffers >> h.modules) || g.p>1000000000 || !g.n || g.p/g.n<1 || g.p/g.n>54 ||
        (h.type!=71 && h.type!=74) || h.buffers>64 || h.modules>64 ||
        (h.type == 71 && h.guardedMaxExp) ||
        (h.type == 74 && (h.guardedMaxExp < g.p || h.guardedMaxExp > uint64_t{54} * g.n))) {
        throw std::runtime_error("invalid PRPLL plan header");
    }
    return h;
}

struct HybridRejected : std::runtime_error {
    HybridRejected() : std::runtime_error("PRPLL FP32 quotient or roundoff exceeded the guarded range") {}
};

struct Plan {
    Geometry geometry;
    unsigned type{};
    Buffer input, checksum, hot, current, right;
    std::map<std::string, Phase> phases;
    std::vector<CUdeviceptr> hybridFlags;

    Plan(Session& gpu, const fs::path& directory, int ordinal, bool checkCrtBound, bool allowGuarded = false,
         bool persistL2 = true, const std::shared_ptr<PlanAssets>& assets = {}, unsigned lanes = 1,
         bool shareTables = false) {
        std::ifstream manifest(directory / "plan.txt");
        const auto header = readHeader(manifest);
        geometry = header.geometry;
        type = header.type;
        // 2^90 is strictly below half of (2^31-1)*(2^61-1).
        if (checkCrtBound && !header.fits(allowGuarded)) {
            throw std::runtime_error("PRPLL plan exceeds the conservative centered CRT bound");
        }
        gpu.open(ordinal, geometry.sm);
        gpu.assets = assets;
        if (assets && assets->tables.empty()) assets->tables.resize(header.buffers);
        gpu.buffers.resize(header.buffers);
        for (size_t index = 0; index < header.buffers; ++index) {
            auto& buffer = gpu.buffers[index];
            bool initialized{};
            if (!(manifest >> buffer.bytes >> initialized) || !buffer.bytes) {
                throw std::runtime_error("invalid 3161 buffer size");
            }
            if (initialized && assets && assets->tables[index].address) {
                buffer = assets->tables[index];
                continue;
            }
            if (initialized && shareTables && !assets && lanes>1 && buffer.bytes>=32768) {
                if (gpu.constants.empty()) gpu.constants.resize(header.buffers);
                auto bytes = readBytes(directory / ("buffer-" + std::to_string(index) + ".bin"), buffer.bytes);
                gpu.constants[index] = shareConstant(gpu.ctx,std::move(bytes));
                buffer.address = gpu.constants[index]->address;
                continue;
            }
            cuda(cuMemAlloc(&buffer.address, buffer.bytes), "allocate plan buffer");
            if (initialized && assets) assets->tables[index] = buffer;
            if (initialized) {
                const auto bytes = readBytes(directory / ("buffer-" + std::to_string(index) + ".bin"), buffer.bytes);
                cuda(cuMemcpyHtoDAsync(buffer.address, bytes.data(), bytes.size(), gpu.stream), "load constant table");
            } else {
                cuda(cuMemsetD8Async(buffer.address, 0, buffer.bytes, gpu.stream), "clear plan buffer");
            }
        }
        cuda(cuStreamSynchronize(gpu.stream), "finish buffer initialization");
        input = gpu.buffers.at(header.input);
        checksum = gpu.buffers.at(header.checksum);
        hot = gpu.buffers.at(header.hot);
        if (input.bytes != size_t(geometry.n) * sizeof(int64_t) || checksum.bytes != sizeof(uint64_t)) {
            throw std::runtime_error("invalid 3161 residue buffer bindings");
        }
        current = gpu.buffers.at(header.current);
        right = gpu.buffers.at(header.right);
        if (current.bytes!=input.bytes || right.bytes!=input.bytes || current.address==right.address) {
            throw std::runtime_error("invalid PRPLL multiply buffer bindings");
        }
        if (persistL2) gpu.setPersistentL2(gpu.buffers.at(header.hot), lanes);
        auto& modules = assets && !header.guardedMaxExp ? assets->modules : gpu.modules;
        if (modules.empty()) {
            modules.resize(header.modules);
            for (size_t index = 0; index < header.modules; ++index) {
                auto image = readBytes(directory / ("image-" + std::to_string(index) + ".bin"));
                cuda(cuModuleLoadData(&modules[index], image.data()), "load PRPLL kernel image");
            }
        }
        std::string kind, phase;
        size_t count{};
        while (manifest >> kind) {
            if (kind != "phase" || !(manifest >> phase >> count) || count == 0 || count > 64 || phases.find(phase)!=phases.end()) {
                throw std::runtime_error("invalid 3161 phase");
            }
            auto& launches = phases[phase];
            launches.resize(count);
            bool checksQuotient = false;
            for (auto& launch : launches) {
                auto& params = launch.params;
                size_t module{}, arity{};
                auto& symbol = launch.symbol;
                if (!(manifest >> module >> symbol >> params.gridDimX >> params.gridDimY >>
                      params.blockDimX >> params.blockDimY >> arity) || arity > 32) {
                    throw std::runtime_error("invalid 3161 launch");
                }
                params.gridDimZ = params.blockDimZ = 1;
                cuda(cuModuleGetFunction(&params.func, modules.at(module), symbol.c_str()), "find PRPLL kernel");
                if (header.guardedMaxExp && (symbol=="carry" || symbol=="carryFused")) {
                    CUdeviceptr flag{};
                    size_t bytes{};
                    cuda(cuModuleGetGlobal(&flag,&bytes,modules.at(module),"ecm_prpll_hybrid_error"),
                         "find PRPLL quotient guard");
                    if (bytes!=sizeof(uint32_t)) throw std::runtime_error("invalid PRPLL quotient guard size");
                    if (std::find(hybridFlags.begin(),hybridFlags.end(),flag)==hybridFlags.end())
                        hybridFlags.push_back(flag);
                    checksQuotient = true;
                }
                launch.args.resize(arity);
                for (size_t i=0; i<arity; ++i) {
                    char binding{};
                    uint64_t value{};
                    if (!(manifest >> binding >> value) || (binding != 'b' && binding != 'v')) {
                        throw std::runtime_error("invalid 3161 kernel argument");
                    }
                    if (binding == 'b') {
                        launch.bufferArgs |= uint32_t{1} << i;
                        launch.args[i] = gpu.buffers.at(value).address;
                    } else launch.args[i] = value;
                }
            }
            if (header.guardedMaxExp && phase!="load" && phase!="decode" && phase!="windowForward" && !checksQuotient)
                throw std::runtime_error("unguarded arithmetic phase in FFT323161 plan");
        }
        if (header.guardedMaxExp && hybridFlags.empty())
            throw std::runtime_error("missing FFT323161 quotient guards");
    }

    // The caller has synchronized the work stream. Flags are sticky for the life of the plan.
    void checkHybrid() const {
        for (const auto flag : hybridFlags) {
            uint32_t error{};
            cuda(cuMemcpyDtoH(&error,flag,sizeof(error)),"read PRPLL quotient guard");
            if (error) throw HybridRejected();
        }
    }
};

} // namespace ecm_prpll
