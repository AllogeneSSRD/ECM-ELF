#include "prpll_cache.h"
#include "pm1_prpll.h"
#include "prpll_plan_runtime.h"
#include "prpll_builtin.h"
#include "ecm/stage1/ntt_options.h"
#include "ecm/stage1/prpll_length.h"
#include "ecm/stage1/prpll_uses.h"
#include "io/files.h"
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <cuda_runtime_api.h>

namespace ecm_mersenne_ntt {
namespace {
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

fs::path env_path(const char* name) {
#ifdef _WIN32
    const std::string key(name);
    const auto* value = _wgetenv(std::wstring(key.begin(), key.end()).c_str());
#else
    const auto* value = std::getenv(name);
#endif
    return value && *value ? fs::absolute(fs::path(value)) : fs::path{};
}

fs::path create_build_dir(const fs::path& root, const std::string& key) {
    const auto stamp = Clock::now().time_since_epoch().count();
    for (unsigned i = 0;; ++i) {
        auto path = root / (key.substr(0, 12) + "-" + std::to_string(stamp) + "-" + std::to_string(i));
        if (fs::create_directory(path)) return path;
    }
}

struct PlanBuildDirectory {
    fs::path root, path;

    ~PlanBuildDirectory() {
        std::error_code error;
        const auto directory = fs::weakly_canonical(path, error);
        if (!error && directory.parent_path() == fs::weakly_canonical(root, error) && !error)
            fs::remove_all(directory, error);
    }
};

std::string compile_uses(const std::string& uses) {
    const char* layout = prpll_use_value(uses, "INPLACE") ? "" : "INPLACE=1,";
    auto flags = ecm_stage1::normalize_prpll_uses(std::string(layout) +
        "GRAPHS=0,MULTI_Q=0,L2_STRIPING=0,PDL=0,STATS=0," + uses);
    flags.erase(std::remove(flags.begin(), flags.end(), ' '), flags.end());
    return flags;
}
} // namespace

unsigned prpll_recipe_length(std::string_view fft) {
    std::array<unsigned, 5> parts{};
    for (size_t i = 0; i < parts.size(); ++i) {
        const auto colon = fft.find(':');
        if ((i + 1 == parts.size()) != (colon == fft.npos)) return 0;
        const auto token = fft.substr(0, colon);
        if (token.empty()) return 0;
        const auto [end, error] = std::from_chars(token.data(), token.data() + token.size(), parts[i]);
        if (error != std::errc{} || end != token.data() + token.size()) return 0;
        if (colon != fft.npos) fft.remove_prefix(colon + 1);
    }
    const auto [type, width, middle, height, variant] = parts;
    if ((type != 1 && type != 4) || width < 256 || height < 256 || width > 4096 || height > 2048 ||
        !ecm_stage1::stage1_ntt_power_of_two(width) || !ecm_stage1::stage1_ntt_power_of_two(height) ||
        !middle || middle > 16 || (variant != 101 && variant != 202)) return 0;
    const auto length = 2 * width * middle * height;
    return ecm_stage1::pm1_prpll_supported_length(length) ? length : 0;
}

bool prpll_recipe_accepts(unsigned type, unsigned p, const std::string& fft, unsigned bpw) {
    const auto length = prpll_recipe_length(fft);
    if (!length || !is_pm1_prpll(type) || fft.front() != (type == pm1_prpll_3161 ? '1' : '4') ||
        p > ecm_stage1::pm1_ntt_max_exponent)
        return false;
    if (type == pm1_prpll_3161 && !ecm_stage1::prpll_3161_bounds(length, bpw).contains(p)) return false;
    const auto minimum = ecm_stage1::prpll_3161_bounds(length).min;
    return p >= minimum && (!bpw || (p + length - 1) / length <= bpw) && p <= prpll_shape_max_exponent(fft);
}

std::vector<PrpllRecipe> prpll_recipes(unsigned type, unsigned p, unsigned fixed_length, unsigned bpw) {
    std::vector<PrpllRecipe> result;
    const std::string uses = "INPLACE=1";
    for (unsigned middle : {1, 2, 3, 4, 6, 7, 8}) {
        const unsigned length = ecm_stage1::prpll_min_length * middle;
        if (fixed_length && length != fixed_length) continue;
        const auto add = [&](unsigned width, unsigned m, unsigned height, unsigned variant) {
            auto fft = (type == pm1_prpll_3161 ? "1:" : "4:") + std::to_string(width) + ":" +
                std::to_string(m) + ":" + std::to_string(height) + ":" + std::to_string(variant);
            if (prpll_recipe_accepts(type, p, fft, bpw)) result.push_back({std::move(fft), uses});
        };
        add(256, middle, 256, 202);
        if (middle >= 2 && middle % 2 == 0) {
            add(512, middle / 2, 256, 202);
            add(256, middle / 2, 512, 202);
        } else if (middle > 1) {
            add(256, middle, 256, 101);
        }
    }
    return result;
}

std::vector<PrpllUseAxis> prpll_use_axes(unsigned type, std::string_view fft, bool fused_carry) {
    const bool hybrid = type == pm1_prpll_323161;
    std::vector<PrpllUseAxis> axes{
        {"LOADS", "load", 1, {0, 1, 2, 3, 4, 5}},
        {"STORES", "store", 1, {0, 1, 2, 3}}
    };
    if (fused_carry) axes.push_back({"LOADS", "carry_load_store", 10, {0, 1, 4}, "STORES", {0, 1, 2}});
    axes.insert(axes.end(), {
        {"LOADS", "trig_frequent_load", 100, {0, 5}},
        {"LOADS", "trig_reuse_load", 1000, {0, 1, 2, 3, 4, 5}},
        {"LOADS", "trig_once_load", 10000, {0, 1, 2, 3, 4, 5}},
        {"FAST_BARRIER", "FAST_BARRIER", 0, {0, 1}},
        {"TAIL_TRIGS31", "TAIL_TRIGS31", 0, {0, 1}},
        {"TAIL_TRIGS61", "TAIL_TRIGS61", 0, {0, 1}},
        {"TABMUL_CHAIN31", "TABMUL_CHAIN31", 0, {0, 1}},
        {"CMUL61WHERE", "cmul61_tab", 1, {0, 1}},
        {"CMUL61WHERE", "cmul61_mid", 10, {0, 1}},
        {"CMUL61WHERE", "cmul61_mid2", 100, {0, 1}}
    });
    const auto add = [&](const char* key, std::vector<int> values) {
        axes.push_back({key, key, 0, std::move(values)});
    };
    if (hybrid) {
        add("TAIL_TRIGS32", {0, 1, 2});
        add("TABMUL_CHAIN32", {0, 1});
    }
    add("MODM31", {0, 1, 2, 3});
    add("UNROLL_W", {0, 1});
    add("UNROLL_H", {0, 1});
    if (fft.substr(2, 4) == "256:") add("256RADIX8_W", {0, 1});
    const auto height_end = fft.rfind(':');
    if (fft.substr(fft.rfind(':', height_end - 1) + 1, 4) == "256:") add("256RADIX8_H", {0, 1});
    add("ZEROHACK_W", {0, 1});
    add("ZEROHACK_H", {0, 1});
    add("L1CUDA", {0, 1, 3});
    add("INPLACE", {1, 2, 3});
    add("TILE64", {8, 16});
    add("TILE32", {8, 16});
    if (fused_carry) {
        add("NTT_WEIGHT_TABLE", {0, 1, 2, 3});
        add("WMUL", {1, 2, 4});
    }
    add("TAIL_KERNELS", {0, 1, 2, 3});
    return axes;
}

std::optional<int> prpll_use_value(std::string_view uses, std::string_view key) {
    // Recipe strings have already been normalized before entering the scan.
    while (!uses.empty()) {
        const auto comma = uses.find(',');
        const auto option = uses.substr(0, comma);
        const auto first = option.find_first_not_of(' ');
        const auto equals = option.find('=');
        if (first < equals && option.substr(first, equals - first) == key) {
            const auto value = option.substr(equals + 1);
            int number = 0;
            const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), number);
            if (error != std::errc{} || end != value.data() + value.size())
                throw std::invalid_argument("invalid numeric PRPLL -use setting: " + std::string(key));
            return number;
        }
        if (comma == uses.npos) break;
        uses.remove_prefix(comma + 1);
    }
    return {};
}

std::string prpll_set_use(std::string_view uses, std::string_view key, int value) {
    const auto normalized = ecm_stage1::normalize_prpll_uses(uses);
    std::istringstream settings(normalized);
    std::string recipe, item;
    while (std::getline(settings, item, ',')) {
        const auto first = item.find_first_not_of(' ');
        const auto option = std::string_view(item).substr(first);
        if (option.substr(0, option.find('=')) != key) recipe += item + ',';
    }
    recipe += std::string(key) + '=' + std::to_string(value);
    return ecm_stage1::normalize_prpll_uses(recipe);
}

unsigned prpll_lds_swizzle_axes(int device, const PrpllRecipe& recipe) {
    return prpll_lds_swizzle_mask(device, recipe.fft, compile_uses(recipe.uses));
}

std::vector<PrpllUseAxis> prpll_register_axes(int device, unsigned p,
    const ecm_stage1::Stage1NttOptions& options, bool fused_carry, PrpllPlanKind kind) {
    const auto path = cache_prpll_recipe(device, p, {options.prpll_fft, options.prpll_uses}, options, kind);
    ecm_prpll::Session gpu;
    ecm_prpll::Plan plan(gpu, path, device, true, true, false);
    constexpr int max_launch_bounds = 20;
    const int registers_per_sm = int(gpu.attribute(CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR));
    const int registers_per_block = int(gpu.attribute(CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK));
    const int max_threads = int(gpu.attribute(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR));
    const int max_blocks = int(gpu.attribute(CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR));
    const int shared_per_sm = int(gpu.attribute(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR));
    const int reserved_shared = int(gpu.attribute(CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK));
    const auto& single = plan.phases.at("single1");
    const std::pair<const char*, const char*> keys[]{
        {"REGMI31", "fftMiddleInGF31"}, {"REGMI61", "fftMiddleInGF61"}, {"REGMI32", "fftMiddleIn"},
        {"REGTS31", "tailSquareGF31"}, {"REGTS61", "tailSquareGF61"}, {"REGTS32", "tailSquare"},
        {"REGMO31", "fftMiddleOutGF31"}, {"REGMO61", "fftMiddleOutGF61"}, {"REGMO32", "fftMiddleOut"},
        {options.type_pm1 == pm1_prpll_3161 ? "REGCF3161" : "REGCF323161", "carryFused"}
    };
    std::vector<PrpllUseAxis> axes;
    const auto edwards_kernel = [&](std::string_view symbol) -> const ecm_prpll::Launch* {
        const auto find = [&](const char* phase) -> const ecm_prpll::Launch* {
            const auto it = plan.phases.find(phase);
            return it == plan.phases.end() ? nullptr : &it->second.front();
        };
        if (symbol == "tailSquareGF31") {
            if (const auto* quad = find("edwardsQuad31")) return quad;
            return find("edwardsTail31");
        }
        if (symbol == "tailSquareGF61") {
            if (const auto* late = find("edwardsQuadLate61")) return late;
            if (const auto* quad = find("edwardsQuad61")) return quad;
            return find("edwardsTail61");
        }
        return symbol == "carryFused" ? find("edwardsCarry") : nullptr;
    };
    for (const auto& [key, symbol] : keys) {
        const bool carry = std::string_view(symbol) == "carryFused";
        if (carry && !fused_carry) continue;
        const auto& phase = carry ? plan.phases.at("first1") : single;
        const auto regular = std::find_if(phase.begin(), phase.end(), [&](const auto& launch) { return launch.symbol == symbol; });
        const auto* node = kind == PrpllPlanKind::Edwards ? edwards_kernel(symbol) : nullptr;
        if (!node && regular != phase.end()) node = &*regular;
        if (!node) continue;
        const auto& params = node->params;
        const int threads = int(params.blockDimX * params.blockDimY * params.blockDimZ);
        const int warps = (threads + 31) / 32;
        int active = 0, static_shared = 0;
        ecm_prpll::cuda(cuOccupancyMaxActiveBlocksPerMultiprocessor(&active, params.func, threads, params.sharedMemBytes),
                       "query PRPLL kernel occupancy");
        ecm_prpll::cuda(cuFuncGetAttribute(&static_shared, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, params.func),
                       "query PRPLL kernel shared memory");
        if (!active) continue;
        const int shared = static_shared + int(params.sharedMemBytes);
        const int shared_limit = shared ? shared_per_sm / (shared + reserved_shared) : max_blocks;
        const int limit = std::min({max_launch_bounds, max_blocks, max_threads / threads, shared_limit});
        const auto regs_for = [&](int blocks) {
            return std::min({255, registers_per_block / threads, registers_per_sm / (blocks * warps * 256) * 8});
        };
        std::vector<int> values{-1};
        for (const int blocks : {active - 1, active, active + 1, active + 2}) {
            if (blocks >= 1 && (blocks >= 2 || blocks == active) && blocks <= limit && regs_for(blocks) >= 24)
                values.push_back(blocks);
        }
        const int cap = regs_for(active);
        if (cap > max_launch_bounds) values.push_back(cap);
        if (values.size() > 1 || prpll_use_value(options.prpll_uses, key).value_or(0) > 0)
            axes.push_back({key, key, 0, std::move(values)});
    }
    return axes;
}

fs::path cache_prpll_recipe(int device, unsigned p, const PrpllRecipe& recipe,
    const ecm_stage1::Stage1NttOptions& options, PrpllPlanKind kind) {
    const auto length = prpll_recipe_length(recipe.fft);
    if ((options.length && options.length != length) || !prpll_recipe_accepts(options.type_pm1, p, recipe.fft, options.bpw))
        throw std::invalid_argument("PRPLL shape is outside its configured arithmetic bounds");
    cudaDeviceProp gpu{};
    if (cudaGetDeviceProperties(&gpu, device) != cudaSuccess)
        throw std::runtime_error("cannot identify CUDA device for PRPLL recipe");
    const auto uses = ecm_stage1::normalize_prpll_uses(recipe.uses);
    const std::string uuid(gpu.uuid.bytes, sizeof(gpu.uuid.bytes));
    const bool edwards = kind == PrpllPlanKind::Edwards;
    const auto identity = std::string(edwards ? "ECM PRPLL native Edwards replay v1\n" : "ECM PRPLL native replay v4\n") +
        std::to_string(gpu.major*10+gpu.minor) + "\n" +
        uuid + "\n" + std::to_string(p) + "\n" + recipe.fft + "\n" + uses;
    std::ostringstream digest;
    digest << std::hex << std::setfill('0') << std::setw(16) << ecm_io::fingerprint(identity);
    const auto key = digest.str();
    auto kernel = env_path("ECM_PRPLL_KERNEL_CACHE_DIR");
    if (kernel.empty()) kernel = fs::absolute(options.prpll_cache_dir.empty() ? fs::path("cache/kernel") :
                                               fs::u8path(options.prpll_cache_dir));
    const auto root = kernel / "prpll-plans";
    const auto plan = root / key;
    const auto present = [&] {
        if (!fs::is_regular_file(plan / "plan.txt")) return false;
        if (ecm_io::read_file(plan / "recipe.dat") != identity)
            throw std::runtime_error("PRPLL cache recipe mismatch for " + key);
        return true;
    };
    if (present()) return plan;

    const auto builds = root / "build";
    fs::create_directories(builds);
    const PlanBuildDirectory build{builds, create_build_dir(builds, key)};
    const auto payload = build.path / "plan";
    build_prpll_plan(device, p, recipe.fft, compile_uses(uses), kernel, payload, edwards);
    std::ifstream manifest(payload / "plan.txt");
    if (!manifest)
        throw std::runtime_error("PRPLL planner did not produce a native plan in " + build.path.u8string());
    const auto header = ecm_prpll::readHeader(manifest);
    if (header.type != options.type_pm1 || header.geometry.p != p || !header.fits(true) ||
        header.geometry.sm != unsigned(gpu.major * 10 + gpu.minor) ||
        header.geometry.n != length)
        throw std::runtime_error("PRPLL plan does not match its recipe");
    manifest.close();
    ecm_io::write_atomic(payload / "fft.txt", recipe.fft + '\n');
    ecm_io::write_atomic(payload / "uses.txt", uses + '\n');
    ecm_io::write_atomic(payload / "recipe.dat", identity);
    {
        ecm_io::FileLock lock((root / (key + ".publish")).u8string());
        if (!present()) fs::rename(payload, plan);
    }
    return plan;
}
} // namespace ecm_mersenne_ntt
