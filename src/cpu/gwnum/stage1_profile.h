#pragma once
#ifdef _WIN64
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "gwnum_fft_tune.h"
#include "ecm/platform/program_version.h"
#include "ecm/stage1/gwnum_abi.h"
#include <set>

namespace ecm_cpu_loop {
namespace fft = ecm_gw_fft_tune;
namespace json = ecm_results::json;
namespace fs = std::filesystem;
using ecm_stage2::tune::cpu_stage1_section;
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
    "repeats", "seconds", "iter_per_s", "us_per_iter", "worker_us_per_iter", "max_roundoff"
};

struct Row {
    std::string version, library, cpu, cpus, curve;
    unsigned exponent{}, length{}, b1{}, threads{}, window{}, total{}, warmup{}, iterations{}, nonzero{}, repeats{};
    std::string build;
    ecm_cpu_tune::ThreadCounts cores{}, smt{};
    double seconds{}, worker_us{}, error{};

    unsigned entries() const { return window ? 1u << (window - 2) : 0; }
    double rate() const { return double(iterations) * threads / seconds; }
    double us() const { return seconds * 1e6 / iterations; }
    double score() const { return rate() / total; }
    auto key() const {
        return std::tie(version, library, build, cpu, cpus, curve, exponent, b1, threads, window, warmup, iterations);
    }
    std::vector<std::string> cells() const {
        return {json::quote(version), json::quote(library), json::quote(build), json::quote(cpu), json::quote(cpus), json::quote(curve),
                to_string(exponent), to_string(length), to_string(b1), to_string(threads),
                to_string(cores[0]), to_string(cores[1]), to_string(smt[0]), to_string(smt[1]), to_string(window),
                to_string(entries()), to_string(total), to_string(warmup), to_string(iterations), to_string(nonzero),
                to_string(repeats), numeric(seconds), numeric(rate()), numeric(us()), numeric(worker_us), numeric(error)};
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
    if (!(r.curve == "e" ? r.window >= 3 && r.window <= 12 : r.curve == "m0" && !r.window) ||
        !r.length || !r.exponent || !r.b1 || !r.threads || entries != r.entries() || !r.iterations ||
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
            if (state == format && line == "format = 1") state = matrix;
            else if (state == matrix && line == "matrix = [") state = header;
            else if (state == rows && line == "]") { state = done; p.end = end; }
            else if (state == done && fft::is_tune_section(line)) state = outside;
            else if (state == header || state == rows) {
                if (line.back() == ',') line.pop_back();
                const auto a = json::parse(line);
                if (a.type != 'a' || a.items.size() != std::size(columns))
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
    out << cpu_stage1_section << "\nformat = 1\n";
    ecm_stage2::tune::write_aligned_matrix(out, table);
    if (p.begin == bytes.npos) bytes += (bytes.empty() ? "" : "\n\n") + out.str();
    else bytes.replace(p.begin, p.end - p.begin, out.str());
    writer.write(bytes);
}

inline unsigned select_window(const std::string& path, unsigned exponent, uint64_t b1,
                              unsigned threads, std::vector<unsigned> ids) {
    if (path.empty() || !exponent || b1 < 50000 || !threads) return 0;
    try {
        const auto bytes = ecm_io::read_tune_file(fs::u8path(path));
        if (!bytes || bytes->find(cpu_stage1_section) == bytes->npos) return 0;
        if (ids.empty()) {
            DWORD_PTR mask = 0, active = 0;
            if (GetActiveProcessorGroupCount() != 1 ||
                !GetProcessAffinityMask(GetCurrentProcess(), &mask, &active)) return 0;
            for (unsigned i = 0; mask; ++i, mask >>= 1) if (mask & 1) ids.push_back(i);
            if (ids.size() != threads) return 0;
        }
        if (ids.size() < threads) return 0;
        ids.resize(threads);
        const auto pool = cpu_list(ids);
        const auto api = device();
        if (!api) return 0;
        const auto build = loop_build();
        const auto p = parse_profile(*bytes);
        // Compare only equal-length workloads (same warmup and column count).
        // Prefer longer samples with at least two candidate windows.
        std::map<std::pair<unsigned, unsigned>, std::map<unsigned, const Row*>> groups;
        for (const auto& r : p.rows)
            if (r.curve == "e" && r.version == ecm_program::version && r.cpu == api->cpu &&
                r.library == api->build && r.build == build && r.exponent == exponent && r.b1 == b1 && r.threads == threads &&
                r.cpus == pool && r.iterations >= 1024 && r.repeats >= 3 && r.warmup >= 64)
                groups[{r.iterations, r.warmup}][r.window] = &r;
        for (auto it = groups.rbegin(); it != groups.rend(); ++it) {
            if (it->second.size() < 2) continue;
            const Row* best = nullptr;
            for (const auto& [w, row] : it->second) {
                if (best && best->length != row->length) return 0;
                if (!best || row->score() > best->score()) best = row;
            }
            return best->window;
        }
    } catch (const std::exception& e) {
        std::cerr << "Ignoring cpu_stage1 tune: " << e.what() << '\n';
    }
    return 0;
}
} // namespace ecm_cpu_loop
#endif
