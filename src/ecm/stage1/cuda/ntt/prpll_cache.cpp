#include "prpll_cache.h"
#include "prpll_plan_runtime.h"
#include "ecm/platform/stop.h"
#include "ecm/stage1/ntt_options.h"
#include "ecm/stage1/prpll_length.h"
#include "ecm/stage1/prpll_uses.h"
#include "io/files.h"
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <thread>
#include <cuda_runtime_api.h>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <csignal>
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#endif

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

fs::path exporter() {
    return env_path("ECM_PRPLL_EXPORTER");
}

using Environment = std::vector<std::pair<std::string, fs::path>>;

#ifdef _WIN32
struct Handle {
    HANDLE value = nullptr;
    ~Handle() { if (value && value != INVALID_HANDLE_VALUE) CloseHandle(value); }
};

std::wstring quote(const std::wstring& value) {
    std::wstring out = L"\"";
    size_t slashes = 0;
    for (const auto c : value) {
        if (c == L'\\') { ++slashes; continue; }
        out.append(slashes * (c == L'"' ? 2 : 1), L'\\');
        slashes = 0;
        if (c == L'"') out += L'\\';
        out += c;
    }
    out.append(2 * slashes, L'\\');
    return out + L'"';
}

bool run_exporter(const fs::path& exe, const fs::path& cwd,
                  const std::vector<std::string>& args, const Environment& settings) {
    const auto compare = [](const auto& a, const auto& b) {
        return _wcsicmp(a.c_str(), b.c_str()) < 0;
    };
    std::map<std::wstring,std::wstring,decltype(compare)> vars(compare);
    auto* inherited = GetEnvironmentStringsW();
    if (!inherited) throw std::runtime_error("cannot read environment for PRPLL exporter");
    for (const wchar_t* at = inherited; *at; at += std::wcslen(at) + 1) {
        std::wstring item(at);
        const auto eq = item.find(L'=', 1);
        if (eq != item.npos) vars.emplace(item.substr(0, eq), item.substr(eq + 1));
    }
    FreeEnvironmentStringsW(inherited);
    for (const auto& [key, value] : settings)
        vars[std::wstring(key.begin(), key.end())] = value.wstring();
    std::wstring env, command = quote(exe.wstring());
    for (const auto& [key, value] : vars) env += key + L'=' + value + L'\0';
    env += L'\0';
    for (const auto& arg : args) command += L" " + quote(fs::u8path(arg).wstring());

    STARTUPINFOW start{};
    start.cb = sizeof(start);
    PROCESS_INFORMATION child{};
    if (!CreateProcessW(exe.c_str(), command.data(), nullptr, nullptr, FALSE,
                        CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT, env.data(), cwd.c_str(), &start, &child))
        throw std::runtime_error("cannot start PRPLL exporter (Windows error " + std::to_string(GetLastError()) + ")");
    Handle process{child.hProcess}, thread{child.hThread};
    const auto deadline = Clock::now() + std::chrono::minutes(3);
    DWORD done = WAIT_TIMEOUT;
    while (done == WAIT_TIMEOUT && Clock::now() < deadline && !ecm_stage1_stop_requested())
        done = WaitForSingleObject(process.value, 100);
    if (done != WAIT_OBJECT_0) {
        TerminateProcess(process.value, 1);
        WaitForSingleObject(process.value, 1000);
        return false;
    }
    DWORD code = 1;
    return GetExitCodeProcess(process.value, &code) && code == 0;
}
#else
bool run_exporter(const fs::path& exe, const fs::path& cwd,
                  const std::vector<std::string>& args, const Environment& settings) {
    std::map<std::string,std::string> vars;
    for (auto entry = environ; *entry; ++entry) {
        const std::string item(*entry);
        const auto eq = item.find('=');
        if (eq != item.npos) vars.emplace(item.substr(0,eq), item.substr(eq+1));
    }
    for (const auto& [key, value] : settings) vars[key] = value.string();
    std::vector<std::string> command{exe.string()}, environment;
    command.insert(command.end(), args.begin(), args.end());
    for (const auto& [key, value] : vars) environment.push_back(key+"="+value);
    const auto argv = [](auto& strings) {
        std::vector<char*> pointers;
        for (auto& str : strings) pointers.push_back(str.data());
        pointers.push_back(nullptr);
        return pointers;
    };
    auto words = argv(command), env = argv(environment);
    const auto child = fork();
    if (child < 0) throw std::runtime_error("cannot start PRPLL exporter");
    if (child == 0) {
        if (chdir(cwd.c_str())) _exit(127);
        const int input = open("/dev/null", O_RDONLY), output = open("export.log", O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (input < 0 || output < 0) _exit(127);
        dup2(input, STDIN_FILENO);
        dup2(output, STDOUT_FILENO);
        dup2(output, STDERR_FILENO);
        close(input);
        close(output);
        execve(exe.c_str(), words.data(), env.data());
        _exit(127);
    }
    const auto deadline = Clock::now() + std::chrono::minutes(3);
    for (;;) {
        int status = 0;
        const auto done = waitpid(child, &status, WNOHANG);
        if (done == child) return WIFEXITED(status) && WEXITSTATUS(status) == 0;
        if (done < 0 && errno != EINTR) return false;
        if (Clock::now() >= deadline || ecm_stage1_stop_requested()) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    kill(child, SIGKILL);
    while (waitpid(child, nullptr, 0) < 0 && errno == EINTR) {}
    return false;
}
#endif

fs::path create_build_dir(const fs::path& root, const std::string& key) {
    const auto stamp = Clock::now().time_since_epoch().count();
    for (unsigned i = 0;; ++i) {
        auto path = root / (key.substr(0, 12) + "-" + std::to_string(stamp) + "-" + std::to_string(i));
        if (fs::create_directory(path)) return path;
    }
}
} // namespace

bool prpll_exporter_available() {
    const auto exe = exporter();
    return !exe.empty() && fs::is_regular_file(exe);
}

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
    if (type != 1 || width < 256 || height < 256 || width > 4096 || height > 2048 ||
        !ecm_stage1::stage1_ntt_power_of_two(width) || !ecm_stage1::stage1_ntt_power_of_two(height) ||
        !middle || middle > 16 || (variant != 101 && variant != 202)) return 0;
    const auto length = 2 * width * middle * height;
    return ecm_stage1::pm1_prpll_supported_length(length) ? length : 0;
}

std::vector<PrpllRecipe> prpll_recipes(unsigned p, unsigned fixed_length) {
    std::vector<PrpllRecipe> result;
    const std::string uses = "INPLACE=1";
    for (unsigned middle : {1, 2, 3, 4, 6, 7, 8}) {
        const unsigned length = ecm_stage1::prpll_min_length * middle;
        const auto short_carry = std::max(10., .5 * std::log2(double(length)) + .5);
        const unsigned coefficient = 2 * ((p + length - 1) / length) +
            ecm_stage1::stage1_ntt_length_log(length - 1) + 6;
        if ((fixed_length && length != fixed_length) || double(p) / length < short_carry || coefficient > 90)
            continue;
        const auto add = [&](unsigned width, unsigned m, unsigned height, unsigned variant) {
            result.push_back({"1:" + std::to_string(width) + ":" + std::to_string(m) + ":" +
                              std::to_string(height) + ":" + std::to_string(variant), uses});
        };
        add(256, middle, 256, 202);
        if (middle >= 4 && middle % 2 == 0) {
            add(512, middle / 2, 256, 202);
            add(256, middle / 2, 512, 202);
        }
    }
    return result;
}

fs::path cache_prpll_recipe(int device, unsigned p, const PrpllRecipe& recipe,
    const ecm_stage1::Stage1NttOptions& options, const fs::path& import) {
    if (!prpll_recipe_length(recipe.fft)) throw std::invalid_argument("invalid Edwards PRPLL FFT3161 recipe");
    cudaDeviceProp gpu{};
    if (cudaGetDeviceProperties(&gpu, device) != cudaSuccess)
        throw std::runtime_error("cannot identify CUDA device for PRPLL recipe");
    const auto uses = ecm_stage1::normalize_prpll_uses(recipe.uses);
    const std::string uuid(gpu.uuid.bytes, sizeof(gpu.uuid.bytes));
    const auto identity = "ECM PRPLL replay v1\n" + std::to_string(gpu.major*10+gpu.minor) + "\n" +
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

    const auto exe = exporter();
    if (import.empty() && (exe.empty() || !fs::is_regular_file(exe)))
        throw std::runtime_error("PRPLL plan cache miss; set ECM_PRPLL_EXPORTER to a native-plan exporter");
    const auto builds = root / "build";
    fs::create_directories(builds);
    const auto build = create_build_dir(builds, key);
    const auto payload = build / "plan";
    if (!import.empty()) {
        fs::copy(import, payload, fs::copy_options::recursive);
    } else {
        const auto flags = ecm_stage1::normalize_prpll_uses(
            "INPLACE=1,GRAPHS=0,MULTI_Q=0,L2_STRIPING=0,PDL=0,STATS=0," + uses);
        std::string command_uses;
        std::copy_if(flags.begin(), flags.end(), std::back_inserter(command_uses), [](char c) { return c != ' '; });
        const Environment environment{{"ECM_PRPLL_PROBE_INPUT","plan-export"},
            {"ECM_PRPLL_PROBE_OUTPUT","plan-export"}, {"ECM_PRPLL_PROBE_EXPONENT", std::to_string(p)},
            {"ECM_PRPLL_PROBE_STEPS","1"}, {"ECM_PRPLL_PROBE_SCALE","1"}, {"ECM_PRPLL_PROBE_BATCH","1"},
            {"ECM_PRPLL_NATIVE_PLAN",payload}, {"ECM_PRPLL_KERNEL_CACHE_DIR",kernel}};
        if (!run_exporter(exe, build, {"-d",std::to_string(device),"-workers","1","-fft",recipe.fft,
                                     "-use",command_uses,"-cache"}, environment))
            throw std::runtime_error("PRPLL exporter failed for " + recipe.fft + " in " + build.u8string());
    }
    std::ifstream manifest(payload / "plan.txt");
    if (!manifest)
        throw std::runtime_error("PRPLL exporter did not produce a native plan in " + build.u8string());
    const auto header = ecm_prpll::readHeader(manifest);
    if (!header.production || header.type != 71 || header.geometry.p != p || !header.fits(false) ||
        header.geometry.sm != unsigned(gpu.major * 10 + gpu.minor) ||
        header.geometry.n != prpll_recipe_length(recipe.fft))
        throw std::runtime_error("exported PRPLL plan does not match its recipe");
    manifest.close();
    ecm_io::write_atomic(payload / "fft.txt", recipe.fft + '\n');
    ecm_io::write_atomic(payload / "uses.txt", uses + '\n');
    ecm_io::write_atomic(payload / "recipe.dat", identity);
    {
        ecm_io::FileLock lock((root / (key + ".publish")).u8string());
        if (!present()) fs::rename(payload, plan);
    }
    // Only this invocation owns its unique, freshly created staging directory.
    std::error_code cleanup;
    const auto resolved = fs::weakly_canonical(build, cleanup);
    if (!cleanup && resolved.parent_path() == fs::weakly_canonical(builds, cleanup) && !cleanup)
        fs::remove_all(build, cleanup);
    return plan;
}
} // namespace ecm_mersenne_ntt
