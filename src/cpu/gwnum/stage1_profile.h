#pragma once
#ifdef _WIN64
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "common/tune/table_text.h"
#include "gwnum_fft_tune.h"
#include "stage1_layout.h"
#include "ecm/platform/program_version.h"
#include "ecm/stage1/gwnum_abi.h"
#include <set>

namespace ecm_cpu_loop {
namespace fft = ecm_gw_fft_tune;
namespace json = ecm_results::json;
namespace fs = std::filesystem;
using ecm_tune::cpu_stage1_section;
using fft::numeric;
using std::to_string;

inline const ecm_gw_fft_api* device() {
    // The production loader has already checked the adjacent arithmetic DLL.
    static const auto api = [] {
        const auto module = GetModuleHandleW(ECM_GWNUM_PLUGIN_FILENAME);
        return module && GetProcAddress(module, "ecm_gwnum_loop_info") ? fft::plugin_api(module) : nullptr;
    }();
    return api;
}

inline std::string loop_build() {
    using Build = const char* (*)();
    const auto module = GetModuleHandleW(ECM_GWNUM_PLUGIN_FILENAME);
    const auto fn = module ? reinterpret_cast<Build>(GetProcAddress(module, "ecm_gwnum_loop_build")) : nullptr;
    if (!fn) throw std::runtime_error("missing Stage1 loop fingerprint");
    return fn();
}

inline std::string cpu_list(std::vector<unsigned> ids) {
    std::sort(ids.begin(), ids.end());
    std::string text;
    for (auto id : ids) text += (text.empty() ? "" : ",") + to_string(id);
    return text;
}

inline constexpr const char* columns[] = {
    "version", "library", "loop_build", "cpu", "logical_cpus", "curve", "reference_bits", "length", "b1",
    "threads", "p_threads", "e_threads", "p_smt", "e_smt", "naf_window", "entries", "total_iters", "warmup", "iterations", "nonzero",
    "repeats", "seconds", "iter_per_s", "us_per_iter", "worker_us_per_iter", "max_roundoff",
    "mode", "time_ms", "sum_iters", "min_iters", "max_iters", "mad_pct", "phase", "run",
    "fft_impl", "fft_type", "fft_arch", "pass1", "pass2", "clm", "fft_per_s", "fft_ms", "segments",
    "formula", "extra_bits", "worker_bytes"
};
inline constexpr size_t v1_columns = 26, v2_columns = 42, v3_columns = 43;

struct Row {
    std::string version, library, cpu, cpus, curve;
    unsigned exponent{}, length{}, b1{}, threads{}, window{}, total{}, warmup{}, iterations{}, nonzero{}, repeats{};
    std::string build;
    ecm_cpu_tune::ThreadCounts cores{}, smt{};
    double seconds{}, worker_us{}, error{};
    unsigned duration_ms{}, min_iters{}, max_iters{}, fft_ms{};
    uint64_t sum_iters{}, run{};
    double mad{}, fft_rate{};
    unsigned segments = 1;
    std::string phase = "scan";
    ecm_gw_fft_layout layout{};
    std::string formula = "unknown";
    double extra_bits = 0;
    uint64_t worker_bytes = 0;

    unsigned entries() const { return window ? 1u << (window - 2) : 0; }
    double rate() const { return double(sum_iters) / seconds; }
    double us() const { return threads * 1e6 / rate(); }
    double score() const { return rate() / total; }
    auto key() const {
        return std::tie(version, library, build, cpu, cpus, curve, exponent, b1, threads, window, warmup, iterations,
                        duration_ms, phase, length, layout.ordinal, segments);
    }
    std::vector<std::string> cells() const {
        return {json::quote(version), json::quote(library), json::quote(build), json::quote(cpu), json::quote(cpus), json::quote(curve),
                to_string(exponent), to_string(length), to_string(b1), to_string(threads),
                to_string(cores[0]), to_string(cores[1]), to_string(smt[0]), to_string(smt[1]), to_string(window),
                to_string(entries()), to_string(total), to_string(warmup), to_string(iterations), to_string(nonzero),
                to_string(repeats), numeric(seconds), numeric(rate()), numeric(us()), numeric(worker_us), numeric(error),
                json::quote(duration_ms ? "steady" : "sync"), to_string(duration_ms), to_string(sum_iters),
                to_string(min_iters), to_string(max_iters), numeric(mad), json::quote(phase), to_string(run),
                to_string(layout.ordinal), to_string(layout.type), to_string(layout.arch), to_string(layout.pass1),
                to_string(layout.pass2), to_string(layout.clm), numeric(fft_rate), to_string(fft_ms), to_string(segments),
                json::quote(formula), numeric(extra_bits), to_string(worker_bytes)};
    }
};

inline Row decode(const json::Value& a) {
    size_t i = 0;
    const auto cell = [&](char type) -> const std::string& {
        const auto& item = a.items.at(i++);
        if (item.type != type) throw std::runtime_error("invalid cpu_stage1 cell");
        return item.scalar;
    };
    const auto u = [&] { return unsigned(fft::integer(cell('d'), UINT32_MAX)); };
    Row r;
    r.version = cell('s'); r.library = cell('s'); r.build = cell('s'); r.cpu = cell('s'); r.cpus = cell('s'); r.curve = cell('s');
    r.exponent = u(); r.length = u(); r.b1 = u(); r.threads = u();
    r.cores = {u(),u()}; r.smt = {u(),u()}; r.window = u();
    const auto entries = u();
    r.total = u(); r.warmup = u(); r.iterations = u(); r.nonzero = u(); r.repeats = u();
    r.seconds = fft::real(cell('d'));
    const auto rate = fft::real(cell('d')), us = fft::real(cell('d'));
    r.worker_us = fft::real(cell('d'));
    r.error = fft::real(cell('d'));
    if (a.items.size() == v1_columns) {
        r.sum_iters = uint64_t(r.iterations)*r.threads;
        r.min_iters = r.max_iters = r.iterations;
    } else {
        const auto mode = cell('s');
        r.duration_ms = u();
        r.sum_iters = fft::integer(cell('d'), INT64_MAX);
        r.min_iters = u(); r.max_iters = u(); r.mad = fft::real(cell('d')); r.phase = cell('s');
        r.run = fft::integer(cell('d'), INT64_MAX);
        r.layout = {r.length, u(), u(), u(), u(), u(), u()};
        r.fft_rate = fft::real(cell('d')); r.fft_ms = u();
        if (a.items.size() > v2_columns) r.segments = u();
        if (a.items.size() > v3_columns) {
            r.formula = cell('s');
            r.extra_bits = fft::real(cell('d'));
            r.worker_bytes = fft::integer(cell('d'), INT64_MAX);
            if (!std::isfinite(r.extra_bits) || r.extra_bits < 0)
                throw std::runtime_error("invalid cpu_stage1 FFT headroom");
        }
        if (mode != (r.duration_ms ? "steady" : "sync") || (r.phase != "scan" && r.phase != "fine") ||
            r.layout.ordinal > 256 || r.mad < 0 || r.fft_rate < 0 ||
            (r.layout.ordinal && (!r.fft_ms || !r.fft_rate || !r.layout.pass1)) ||
            (!r.layout.ordinal && (r.fft_ms || r.fft_rate)))
            throw std::runtime_error("invalid cpu_stage1 sampling mode or layout");
    }
    if (!(r.curve == "e" ? r.window >= 3 && r.window <= 12 : r.curve == "m0" && !r.window) ||
        !r.segments || r.segments > 64 || (r.segments > 1 && (r.duration_ms || r.segments > r.iterations)) ||
        !r.length || !r.exponent || !r.b1 || !r.threads || entries != r.entries() || !r.min_iters ||
        !r.sum_iters || uint64_t(r.min_iters)*r.threads > r.sum_iters || uint64_t(r.max_iters)*r.threads < r.sum_iters ||
        (r.duration_ms ? r.iterations != 0 || r.warmup >= r.total || r.seconds*1000.001 < r.duration_ms :
                         r.min_iters != r.iterations || r.max_iters != r.iterations) ||
        r.nonzero > r.iterations || uint64_t(r.iterations) + r.warmup > r.total || !r.repeats ||
        uint64_t(r.cores[0])+r.cores[1] != r.threads || r.smt[0] > r.cores[0] || r.smt[1] > r.cores[1] ||
        r.worker_us <= 0 || r.worker_us > us * 1.000001 || r.seconds <= 0 || r.error < 0 || r.error > 0.4 || !std::isfinite(r.rate()) || !std::isfinite(r.us()) ||
        std::abs(rate / r.rate() - 1) > 1e-6 || std::abs(us / r.us() - 1) > 1e-6)
        throw std::runtime_error("invalid cpu_stage1 measurement");
    return r;
}

struct Profile {
    std::vector<Row> rows;
    size_t begin = std::string::npos, end = 0;
};

// Only replace the owned section. Preserve foreign sections byte for byte.
inline Profile parse_profile(const std::string& bytes) {
    Profile p;
    size_t width = std::size(columns);
    enum { outside, format, matrix, header, rows, done } state = outside;
    for (size_t at = bytes.compare(0, 3, "\xef\xbb\xbf") == 0 ? 3 : 0; at < bytes.size();) {
        const auto next = bytes.find('\n', at);
        const auto end = next == bytes.npos ? bytes.size() : next + 1;
        auto line = bytes.substr(at, end - at);
        line = ecm_config::trim(line.substr(0, ecm_config::toml_comment_offset(line)));
        if (fft::has_tune_header(line, cpu_stage1_section)) {
            if (p.begin != bytes.npos) throw std::runtime_error("duplicate cpu_stage1 table");
            p.begin = at;
            state = format;
        } else if (state != outside && !line.empty()) {
            if (state == format && (line == "format = 1" || line == "format = 2" || line == "format = 3" || line == "format = 4")) {
                if (line == "format = 1") width = v1_columns;
                if (line == "format = 2") width = v2_columns;
                if (line == "format = 3") width = v3_columns;
                state = matrix;
            }
            else if (state == matrix && line == "matrix = [") state = header;
            else if (state == rows && line == "]") { state = done; p.end = end; }
            else if (state == done && fft::is_tune_section(line)) state = outside;
            else if (state == header || state == rows) {
                if (line.back() == ',') line.pop_back();
                const auto a = json::parse(line);
                if (a.type != 'a' || a.items.size() != width)
                    throw std::runtime_error("bad cpu_stage1 matrix width");
                if (state == header) {
                    for (size_t i=0; i<a.items.size(); ++i)
                        if (a.items[i].type != 's' || a.items[i].scalar != columns[i])
                            throw std::runtime_error("unsupported cpu_stage1 columns");
                    state = rows;
                } else p.rows.push_back(decode(a));
            } else throw std::runtime_error("unsupported cpu_stage1 table");
        }
        at = end;
    }
    if (state != done && state != outside) throw std::runtime_error("truncated cpu_stage1 table");
    return p;
}

inline void persist(const fs::path& path, const std::vector<Row>& measured) {
    ecm_io::TuneFileWriter writer(path);
    auto bytes = writer.read().value_or("");
    auto p = parse_profile(bytes);
    for (const auto& row : measured) {
        auto it = std::find_if(p.rows.begin(), p.rows.end(), [&](const auto& old) { return old.key() == row.key(); });
        if (it == p.rows.end()) p.rows.push_back(row);
        else *it = row; // Replace the old observation, never cherry-pick the fastest run.
    }
    std::sort(p.rows.begin(), p.rows.end(), [](const auto& a, const auto& b) { return a.key() < b.key(); });
    std::vector<std::vector<std::string>> table(1);
    for (auto name : columns) table[0].push_back(json::quote(name));
    for (const auto& row : p.rows) table.push_back(row.cells());
    std::ostringstream out;
    out << cpu_stage1_section << "\nformat = 4\n";
    ecm_tune::write_aligned_matrix(out, table);
    if (p.begin == bytes.npos) bytes += (bytes.empty() ? "" : "\n\n") + out.str();
    else bytes.replace(p.begin, p.end - p.begin, out.str());
    writer.write(bytes);
}

struct Decision {
    unsigned window = 0;
    ecm_gw_fft_layout layout{};
    explicit operator bool() const { return window || layout.ordinal; }
};

inline Decision select_plan(const std::string& path, unsigned exponent, uint64_t b1,
                              unsigned threads, std::vector<unsigned> ids, unsigned stock) {
    if (path.empty() || !exponent || b1 < 50000 || !threads) return {};
    try {
        const auto bytes = ecm_io::read_tune_file(fs::u8path(path));
        if (!bytes || bytes->find(cpu_stage1_section) == bytes->npos) return {};
        if (ids.empty()) {
            DWORD_PTR mask = 0, active = 0;
            if (GetActiveProcessorGroupCount() != 1 ||
                !GetProcessAffinityMask(GetCurrentProcess(), &mask, &active)) return {};
            for (unsigned i = 0; mask; ++i, mask >>= 1) if (mask & 1) ids.push_back(i);
            if (ids.size() != threads) return {};
        }
        if (ids.size() < threads) return {};
        ids.resize(threads);
        const auto pool = cpu_list(ids);
        const auto api = device();
        if (!api) return {};
        const auto build = loop_build();
        const auto p = parse_profile(*bytes);
        // Never mix separate invocations, phases, or measurement modes.
        using Group = std::tuple<bool, bool, unsigned, unsigned, uint64_t, unsigned>;
        std::map<Group, std::vector<const Row*>> groups;
        for (const auto& r : p.rows) {
            if (r.curve != (stock ? "e" : "m0") || r.version != ecm_program::version || r.cpu != api->cpu ||
                r.library != api->build || r.build != build || r.exponent != exponent || r.b1 != b1 ||
                r.threads != threads || r.cpus != pool || r.min_iters < 1024 || r.repeats < 3 || r.warmup < 64)
                continue;
            groups[{r.phase == "fine", r.duration_ms != 0, r.duration_ms ? r.duration_ms : r.iterations,
                    r.warmup, r.run, r.segments}].push_back(&r);
        }
        for (auto it = groups.rbegin(); it != groups.rend(); ++it) {
            const auto& group = it->second;
            std::map<unsigned, const Row*> defaults;
            for (auto* r : group) if (!r->layout.ordinal) defaults[r->window] = r;
            if (defaults.empty()) continue;
            const Row* best = nullptr;
            for (auto* r : group) {
                if (!defaults.count(r->window)) continue;
                const auto* control = defaults.at(r->window);
                if (control->length != defaults.begin()->second->length || r->total != control->total) continue;
                if (r->layout.ordinal) {
                    // The DLL independently enumerates the admissible lengths.
                    if (r->length != control->length && (!gwnum_medium_exponent(exponent) ||
                        r->length < control->length || 2ull*r->length > 3ull*control->length)) continue;
                    // An FFT-only win never promotes a plan. Require a complete
                    // point-loop advantage over the same window without forcing.
                    if (r->repeats < 5 || control->repeats < 5 ||
                        r->score() <= control->score() * (1 + std::max(3., r->mad+control->mad)/100))
                        continue;
                }
                if (!best || r->score() > best->score()) best = r;
            }
            if (!best) continue;
            if (defaults.size() < 2) {
                if (best->window != stock || group.size() < 2) continue;
                // A fine pass rejecting all forced layouts supersedes the scan.
                if (!best->layout.ordinal) return {};
            }
            if (defaults.count(stock)) {
                const auto* base = defaults.at(stock);
                if (best->score() <= base->score() * (1 + std::max(2., best->mad+base->mad)/100))
                    best = base;
            }
            if (!stock && !best->layout.ordinal) return {};
            return {best->window, best->layout};
        }
    } catch (const std::exception& e) {
        std::cerr << "Ignoring cpu_stage1 tune: " << e.what() << '\n';
    }
    return {};
}
} // namespace ecm_cpu_loop
#endif
