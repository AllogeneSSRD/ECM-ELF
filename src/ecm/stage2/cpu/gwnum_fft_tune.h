#pragma once

#include "ecm/gwnum_fft_abi.h"
#include "io/files.h"
#include "io/json.h"
#include "thread_layout.h"
#include "../planning/cpu_tune_section.h"
#include "../planning/tune_matrix_text.h"

#include <charconv>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <locale>
#include <map>
#include <sstream>
#include <tuple>

namespace ecm_gw_fft_tune {
namespace fs = std::filesystem;
namespace json = ecm_results::json;
using ecm_stage2::tune::gwnum_fft_section;
using ecm_stage2::tune::has_tune_header;
using ecm_stage2::tune::is_tune_section;

inline bool is_command(std::string_view spec) {
    return spec == "gwnum" || spec.substr(0, 6) == "gwnum,";
}

inline constexpr size_t profile_limit = 64 * 1024 * 1024;
inline constexpr const char* columns[] = {"library", "cpu", "logical_cpus", "p_threads", "e_threads", "p_smt", "e_smt",
    "fft_length", "exponent", "implementation", "type", "arch", "pass1", "pass2", "clm", "mode", "threads", "samples",
    "sample_seconds", "transforms_per_second", "max_roundoff"};

struct Row {
    std::string build, cpu;
    ecm_cpu_tune::ThreadLayout layout;
    ecm_gw_fft_sample result{};
    uint64_t exponent = 0;
    bool concurrent = false;
    unsigned threads = 0, repeats = 0;
    double seconds = 0;
};

inline uint64_t integer(std::string_view text, uint64_t maximum) {
    uint64_t value = 0;
    const auto end = text.data() + text.size();
    const auto parsed = std::from_chars(text.data(), end, value);
    if (parsed.ec != std::errc() || parsed.ptr != end || value > maximum)
        throw std::runtime_error("Invalid GWNUM tune integer: " + std::string(text));
    return value;
}

inline double real(const std::string& text) {
    size_t end = 0;
    const auto value = std::stod(text, &end);
    if (end != text.size() || !std::isfinite(value)) throw std::runtime_error("Invalid GWNUM tune number");
    return value;
}

inline std::vector<std::string> fields(std::string_view text, char separator) {
    std::vector<std::string> result;
    for (;;) {
        const auto split = text.find(separator);
        if (text.substr(0, split).empty()) throw std::runtime_error("Empty GWNUM tune field");
        result.emplace_back(text.substr(0, split));
        if (split == text.npos) return result;
        text.remove_prefix(split + 1);
    }
}

struct Config {
    std::vector<uint64_t> lengths{1152 * 1024};
    std::vector<unsigned> threads{1, 2, 4, 8};
    uint64_t exponent = 0;
    unsigned repeats = 2;
    double seconds = 0.25;
};

inline Config parse(std::string_view spec) {
    Config config;
    std::map<std::string, std::string> options;
    const auto arguments = fields(spec, ',');
    for (size_t i = 1; i < arguments.size(); ++i) {
        const auto setting = fields(arguments[i], '=');
        if (setting.size() != 2 || !options.emplace(setting[0], setting[1]).second)
            throw std::runtime_error("Expected unique GWNUM tune key=value");
    }
    for (const auto& [key, value] : options) {
        if (key == "length") {
            config.lengths.clear();
            for (auto text : fields(value, ':')) {
                uint64_t scale = 1;
                if (text.back() == 'k' || text.back() == 'K') { text.pop_back(); scale = 1024; }
                if (text.empty()) throw std::runtime_error("Missing GWNUM FFT length");
                const auto length = integer(text, (UINT32_MAX - 1) / (17 * scale)) * scale;
                if (length < 64) throw std::runtime_error("GWNUM FFT length must be at least 64");
                config.lengths.push_back(length);
            }
        } else if (key == "threads") {
            config.threads.clear();
            for (const auto& count : fields(value, ':')) {
                const auto number = static_cast<unsigned>(integer(count, 1024));
                if (!number) throw std::runtime_error("GWNUM tune thread count must be positive");
                config.threads.push_back(number);
            }
        } else if (key == "exp") {
            config.exponent = integer(value, UINT32_MAX);
            if (config.exponent < 64) throw std::runtime_error("GWNUM tune exponent must be at least 64");
        } else if (key == "repeat") {
            config.repeats = static_cast<unsigned>(integer(value, 20));
            if (!config.repeats) throw std::runtime_error("GWNUM tune repeat must be positive");
        } else if (key == "time") {
            config.seconds = real(value);
            if (config.seconds <= 0 || config.seconds > 60) throw std::runtime_error("GWNUM tune time must be in (0,60] seconds");
        } else throw std::runtime_error("Unknown GWNUM tune parameter: " + key);
    }
    std::sort(config.threads.begin(), config.threads.end());
    config.threads.erase(std::unique(config.threads.begin(), config.threads.end()), config.threads.end());
    std::sort(config.lengths.begin(), config.lengths.end());
    config.lengths.erase(std::unique(config.lengths.begin(), config.lengths.end()), config.lengths.end());
    if (config.exponent && config.lengths.size() != 1) throw std::runtime_error("GWNUM tune exp requires one FFT length");
    return config;
}

inline auto decision_key(const Row& row) {
    return std::tie(row.result.layout.length, row.build, row.cpu, row.layout.threads, row.layout.smt_extra,
                    row.exponent, row.result.layout.ordinal, row.concurrent, row.threads);
}

inline bool usable(const Row& row) {
    const auto& layout = row.result.layout;
    return layout.length && layout.ordinal && layout.ordinal <= 256 && row.repeats &&
           row.result.max_roundoff >= 0 && row.result.max_roundoff <= 0.40 &&
           std::isfinite(row.result.transforms_per_second) && row.result.transforms_per_second > 0;
}

struct Profile {
    std::string bytes;
    std::vector<Row> rows;
    size_t begin = std::string::npos, end = 0;
};

inline Profile read(const fs::path& path) {
    Profile profile;
    if (!fs::exists(path)) return profile;
    if (fs::file_size(path) > profile_limit) throw std::runtime_error("Tune file exceeds 64 MiB");
    profile.bytes = ecm_io::read_file(path);
    const auto& bytes = profile.bytes;
    bool active = false, matrix = false, header = false, format = false;
    for (size_t at = bytes.compare(0, 3, "\xef\xbb\xbf") == 0 ? 3 : 0; at < bytes.size();) {
        const auto newline = bytes.find('\n', at);
        const auto end = newline == bytes.npos ? bytes.size() : newline + 1;
        auto line = bytes.substr(at, end - at);
        line = ecm_config::trim(line.substr(0, ecm_config::toml_comment_offset(line)));
        if (is_tune_section(line)) {
            if (active) { profile.end = at; break; }
            active = has_tune_header(line, gwnum_fft_section);
            if (active) profile.begin = at;
        } else if (active) {
            if (line == "format = 1") format = true;
            else if (line == "matrix = [") {
                if (!format || header) throw std::runtime_error("Unsupported GWNUM FFT tune format");
                matrix = true;
            }
            else if (line == "]") matrix = false;
            else if (matrix && !line.empty()) {
                if (line.back() == ',') line.pop_back();
                const auto values = json::parse(line);
                if (values.type != 'a' || values.items.size() != std::size(columns))
                    throw std::runtime_error("Invalid GWNUM FFT tune matrix row");
                size_t i = 0;
                const auto s = [&](char type) -> const std::string& {
                    const auto& cell = values.items[i++];
                    if (cell.type != type) throw std::runtime_error("Invalid GWNUM FFT tune cell");
                    return cell.scalar;
                };
                if (!header) {
                    for (auto column : columns) if (s('s') != column)
                        throw std::runtime_error("Unsupported GWNUM FFT tune columns");
                    header = true;
                } else {
                    Row row;
                    const auto u = [&] { return static_cast<unsigned>(integer(s('d'), UINT32_MAX)); };
                    row.build = s('s'); row.cpu = s('s'); row.layout.logical_cpus = s('s');
                    row.layout.threads = {u(), u()}; row.layout.smt_extra = {u(), u()};
                    auto& layout = row.result.layout;
                    layout.length = u(); row.exponent = u(); layout.ordinal = u();
                    layout.type = u(); layout.arch = u(); layout.pass1 = u(); layout.pass2 = u(); layout.clm = u();
                    const auto& mode = s('s');
                    if (mode != "single" && mode != "coefficients") throw std::runtime_error("Invalid GWNUM FFT tune mode");
                    row.concurrent = mode == "coefficients"; row.threads = u(); row.repeats = u();
                    row.seconds = real(s('d')); row.result.transforms_per_second = real(s('d'));
                    row.result.max_roundoff = real(s('d'));
                    profile.rows.push_back(std::move(row));
                }
            }
        }
        at = end;
    }
    if (matrix) throw std::runtime_error("Incomplete GWNUM FFT tune matrix");
    if (active && !profile.end) profile.end = bytes.size();
    return profile;
}

inline std::string numeric(double value) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(10) << value;
    return out.str();
}

inline void persist(const fs::path& path, const std::vector<Row>& measured) {
    if (measured.empty()) return;
    if (path.has_parent_path()) fs::create_directories(path.parent_path());
    ecm_io::FileLock lock(path.u8string());
    auto profile = read(path);
    auto& rows = profile.rows;
    rows.insert(rows.end(), measured.begin(), measured.end());
    // Stable ordering keeps the stored observation on a throughput tie.
    std::stable_sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) {
        const auto a_key = decision_key(a), b_key = decision_key(b);
        if (a_key != b_key) return a_key < b_key;
        const bool a_usable = usable(a), b_usable = usable(b);
        if (a_usable != b_usable) return a_usable;
        return a_usable && a.result.transforms_per_second > b.result.transforms_per_second;
    });
    rows.erase(std::unique(rows.begin(), rows.end(), [](const Row& a, const Row& b) {
        return decision_key(a) == decision_key(b);
    }), rows.end());
    std::vector<std::vector<std::string>> matrix(1);
    for (auto column : columns) matrix.front().push_back(json::quote(column));
    for (const auto& row : profile.rows) {
        using std::to_string;
        const auto& l = row.result.layout;
        matrix.push_back({json::quote(row.build), json::quote(row.cpu), json::quote(row.layout.logical_cpus),
            to_string(row.layout.threads[0]), to_string(row.layout.threads[1]), to_string(row.layout.smt_extra[0]),
            to_string(row.layout.smt_extra[1]), to_string(l.length), to_string(row.exponent), to_string(l.ordinal),
            to_string(l.type), to_string(l.arch), to_string(l.pass1), to_string(l.pass2), to_string(l.clm),
            json::quote(row.concurrent ? "coefficients" : "single"), to_string(row.threads), to_string(row.repeats),
            numeric(row.seconds), numeric(row.result.transforms_per_second), numeric(row.result.max_roundoff)});
    }
    std::ostringstream out;
    out << gwnum_fft_section << "\nformat = 1\n";
    ecm_stage2::tune::write_aligned_matrix(out, matrix);
    auto& bytes = profile.bytes;
    if (profile.begin == bytes.npos) {
        if (!bytes.empty()) bytes += "\n\n";
        bytes += out.str();
    } else bytes.replace(profile.begin, profile.end - profile.begin, out.str() + '\n');
    if (bytes.size() > profile_limit) throw std::runtime_error("Tune file exceeds 64 MiB");
    ecm_io::write_atomic(path, bytes);
}

inline std::vector<ecm_gw_fft_layout> select(const fs::path& path, const ecm_gw_fft_api& api,
        const ecm_cpu_tune::ThreadLayout& affinity, unsigned threads) {
    std::map<uint64_t, Row> winners;
    for (const auto& row : read(path).rows) {
        const auto& layout = row.result.layout;
        if (!row.concurrent || row.build != api.build || row.cpu != api.cpu || row.threads != threads ||
            row.layout.threads != affinity.threads || row.layout.smt_extra != affinity.smt_extra ||
            !usable(row)) continue;
        const auto current = winners.find(layout.length);
        if (current == winners.end() || current->second.result.transforms_per_second < row.result.transforms_per_second)
            winners.insert_or_assign(layout.length, row);
    }
    std::vector<ecm_gw_fft_layout> result;
    for (const auto& [length, row] : winners) result.push_back(row.result.layout);
    return result;
}

#ifdef _WIN32
class AffinityRestore {
    HANDLE process_ = GetCurrentProcess();
    DWORD_PTR mask_ = 0;
    std::vector<ULONG> cpu_sets_;
public:
    AffinityRestore() {
        if (GetActiveProcessorGroupCount() == 1) {
            DWORD_PTR active = 0;
            if (!GetProcessAffinityMask(process_, &mask_, &active)) throw std::runtime_error("Cannot read benchmark process affinity");
        } else {
            ULONG count = 0;
            GetProcessDefaultCpuSets(process_, nullptr, 0, &count);
            cpu_sets_.resize(count);
            if (count && !GetProcessDefaultCpuSets(process_, cpu_sets_.data(), count, &count))
                throw std::runtime_error("Cannot read benchmark process CPU sets");
        }
    }
    bool restore() const {
        return mask_ ? SetProcessAffinityMask(process_, mask_) != 0 :
            SetProcessDefaultCpuSets(process_, cpu_sets_.data(), static_cast<ULONG>(cpu_sets_.size())) != 0;
    }
    ~AffinityRestore() { restore(); }
};

inline const ecm_gw_fft_api* plugin_api(HMODULE module) {
    const auto getter = reinterpret_cast<ecm_gw_fft_get_api_fn>(GetProcAddress(module, "ecm_gw_fft_get_api"));
    const auto api = getter ? getter(1) : nullptr;
    return api && api->abi == 1 && api->size >= sizeof(*api) && api->build && api->cpu && api->measure ? api : nullptr;
}
#endif

inline int run(const std::string& spec, const fs::path& directory, const fs::path& path, const std::string& affinity) {
#ifdef _WIN32
    try {
        const auto config = parse(spec);
        if (path.empty()) throw std::runtime_error("GWNUM tuning requires a tune file");
        if (ecm_config::trim(affinity) == "none")
            throw std::runtime_error("GWNUM FFT tuning requires a bound CPU pool. Use auto or an explicit CPU list");
        const auto dll = fs::absolute(directory / L"gwnum.dll");
        const auto module = LoadLibraryExW(dll.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!module) throw std::runtime_error("Cannot load adjacent gwnum.dll, Windows error " + std::to_string(GetLastError()));
        struct Module { HMODULE handle; ~Module() { FreeLibrary(handle); } } loaded{module};
        const auto api = plugin_api(module);
        if (!api) throw std::runtime_error("Adjacent gwnum.dll lacks the GWNUM FFT benchmark API");
        AffinityRestore restore;
        const auto call = [&](const ecm_gw_fft_request& request, ecm_gw_fft_sample& sample) {
            char error[512]{};
            const auto status = api->measure(&request, &sample, error, sizeof(error));
            if (status < 0) throw std::runtime_error(error);
            return status != 0;
        };
        bool saved = false;
        for (const auto length : config.lengths) {
            const auto exponent = config.exponent ? config.exponent : 17 * length + 1;
            std::vector<ecm_gw_fft_layout> layouts;
            for (unsigned ordinal = 1; ordinal <= 256; ++ordinal) {
                ecm_gw_fft_sample sample{};
                if (!call({length, exponent, ordinal, 1, 0, 0, nullptr}, sample)) break;
                layouts.push_back(sample.layout);
            }
            if (layouts.empty()) throw std::runtime_error("No native GWNUM FFT implementations at exact length " + std::to_string(length));
            std::cout << "GWNUM FFT " << length << " exponent " << exponent << " layouts " << layouts.size() << '\n';
            for (const auto threads : config.threads) {
                if (!restore.restore()) throw std::runtime_error("Cannot restore benchmark CPU pool");
                uint64_t actual = threads;
                const auto bound = ecm_cpu_tune::bind_worker(affinity, actual);
                if (!bound) throw std::runtime_error("Cannot bind GWNUM FFT benchmark threads");
                if (actual != threads) continue;
                for (const bool concurrent : {false, true}) {
                    const auto mode = concurrent ? "coefficients" : "single";
                    std::vector<Row> measured;
                    for (const auto& layout : layouts) {
                        ecm_gw_fft_sample sample{};
                        double total = 0, roundoff = 0;
                        for (unsigned repeat = 0; repeat < config.repeats; ++repeat) {
                            if (!call({length, exponent, layout.ordinal, threads, concurrent, config.seconds, nullptr}, sample))
                                throw std::runtime_error("Enumerated GWNUM implementation became unavailable");
                            total += sample.transforms_per_second;
                            roundoff = std::max(roundoff, sample.max_roundoff);
                        }
                        sample.transforms_per_second = total / config.repeats;
                        sample.max_roundoff = roundoff;
                        measured.push_back({api->build, api->cpu, *bound, sample, exponent, concurrent, threads,
                                            config.repeats, config.seconds});
                        std::cout << "gwnum_fft: length=" << length << " mode=" << mode << " threads=" << threads
                                  << " implementation=" << layout.ordinal << " pass1=" << layout.pass1 << " pass2=" << layout.pass2
                                  << " clm=" << layout.clm << " transforms/s=" << sample.transforms_per_second << '\n';
                    }
                    persist(path, measured);
                    saved = true;
                }
            }
        }
        if (!saved) throw std::runtime_error("No requested GWNUM FFT thread count fits the CPU pool");
        std::cout << "GWNUM FFT tune saved to " << path.u8string() << '\n';
        return 0;
    } catch (const std::exception& failure) {
        std::cerr << "GWNUM FFT tune: " << failure.what() << '\n';
        return 1;
    }
#else
    (void)spec; (void)directory; (void)path; (void)affinity;
    std::cerr << "GWNUM FFT tune requires the Windows x64 GWNUM DLL\n";
    return 1;
#endif
}
} // namespace ecm_gw_fft_tune
