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

std::vector<PrpllUseAxis> prpll_use_axes(unsigned type, bool edwards) {
    std::vector<PrpllUseAxis> axes{
        {"LOADS", "load", 1, {0, 1, 2, 3, 4, 5}},
        {"STORES", "store", 1, {0, 1, 2, 3}},
        {"LOADS", "trig_frequent_load", 100, {0, 5}},
        {"LOADS", "trig_reuse_load", 1000, {0, 1, 2, 3, 4, 5}},
        {"LOADS", "trig_once_load", 10000, {0, 1, 2, 3, 4, 5}},
        {"TAIL_TRIGS31", "TAIL_TRIGS31", 0, {0, 1}},
        {"TAIL_TRIGS61", "TAIL_TRIGS61", 0, {0, 1}}
    };
    const auto add = [&](const char* key, std::vector<int> values) {
        axes.push_back({key, key, 0, std::move(values)});
    };
    if (!edwards) {
        axes.push_back({"LOADS", "carry_load", 10, {0, 1, 4}});
        axes.push_back({"STORES", "carry_store", 10, {0, 1, 2}});
        if (type == pm1_prpll_323161) add("TAIL_TRIGS32", {0, 1, 2});
        add("NTT_WEIGHT_TABLE", {0, 1, 2, 3});
        add(type == pm1_prpll_3161 ? "REGCF3161" : "REGCF323161", {-1, 8});
    }
    add("REGTS31", {-1, 72});
    add("REGTS61", {-1, 72});
    if (type == pm1_prpll_323161) add("REGTS32", {-1, 72});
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
    const auto flags = ecm_stage1::normalize_prpll_uses(
        "INPLACE=1,GRAPHS=0,MULTI_Q=0,L2_STRIPING=0,PDL=0,STATS=0," + uses);
    std::string command_uses;
    std::copy_if(flags.begin(), flags.end(), std::back_inserter(command_uses), [](char c) { return c != ' '; });
    build_prpll_plan(device, p, recipe.fft, command_uses, kernel, payload, edwards);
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
