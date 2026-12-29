#pragma once

#include "sections.h"
#include "tune_matrix_text.h"
#include "io/json.h"
#include "io/tune_file.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace ecm_cpu_stage1_runtime {

namespace fs = std::filesystem;
namespace json = ecm_results::json;
using ecm_stage2::tune::cpu_stage1_runtime_host_prefix;
using ecm_stage2::tune::cpu_stage1_runtime_section;
using ecm_stage2::tune::has_tune_header;
using ecm_stage2::tune::is_cpu_stage1_runtime_host_section;
using ecm_stage2::tune::is_cpu_stage1_runtime_section;
using ecm_stage2::tune::is_tune_section;

inline constexpr unsigned kFormatV1 = 1;
inline constexpr unsigned kFormatV2 = 2;

inline constexpr const char* kColumnsV1[] = {
    "cpu", "impl", "curve", "reference_bits", "arithmetic_bits",
    "b1", "threads", "lanes", "seconds_per_curve", "curves", "updated_at"
};

// Column order aligned with [ntt]:
//   1. supported exponent range: min_exp, max_exp
//   2. FFT and implementation:   fft_length, fft_shape, impl, isa, curve
//   3. performance (ranking):    steps_per_sec, mean_seconds, best_seconds, stddev_seconds
//   4. topology:                 threads, lanes
//   5. metadata:                 last_b1, curves, tested_min, tested_max, updated_at
inline constexpr const char* kColumns[] = {
    "min_exp", "max_exp",
    "fft_length", "fft_shape", "impl", "isa", "curve",
    "steps_per_sec", "mean_seconds", "best_seconds", "stddev_seconds",
    "threads", "lanes",
    "last_b1", "curves", "tested_min", "tested_max", "updated_at"
};

struct Row {
    std::string cpu;
    uint64_t min_exp = 0;
    uint64_t max_exp = 0;
    uint64_t fft_length = 0;
    std::string fft_shape;
    std::string impl;
    std::string isa;
    std::string curve;
    double steps_per_sec = 0;
    double mean_seconds = 0;
    double best_seconds = 0;
    double stddev_seconds = 0;
    uint32_t threads = 0;
    uint32_t lanes = 0;
    uint64_t last_b1 = 0;
    uint64_t curves = 0;
    uint64_t tested_min = 0;
    uint64_t tested_max = 0;
    std::string updated_at;

    // Convenience fields accepted by callers recording fresh observations
    // (normalized into min_exp/max_exp, tested_min/tested_max, last_b1, steps_per_sec).
    uint64_t reference_bits = 0;
    uint64_t arithmetic_bits = 0;
    uint64_t b1 = 0;
    double seconds_per_curve = 0;

    // Primary merge key (independent of B1 so all B1 values share one row per FFT/width bucket).
    auto key() const {
        const uint64_t bucket_min = fft_length ? 0 : min_exp;
        const uint64_t bucket_max = fft_length ? 0 : max_exp;
        return std::tie(cpu, impl, isa, curve, fft_length, fft_shape, bucket_min, bucket_max, threads, lanes);
    }

    auto sort_key() const {
        return std::tie(cpu, min_exp, max_exp, fft_length, fft_shape, impl, isa, curve, threads, lanes);
    }
};

struct Estimate {
    double seconds = 0;
    std::string impl;
    uint64_t source_bits = 0;
    uint64_t source_b1 = 0;
    uint64_t curves = 0;
    uint32_t threads = 1;
    bool exact = false;
};

namespace detail {

inline std::string_view trim_view(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n'))
        s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n'))
        s.remove_suffix(1);
    return s;
}

inline std::string trim_string(std::string_view s) {
    return std::string(trim_view(s));
}

inline std::string_view strip_comment(std::string_view line) {
    bool quoted = false;
    bool escaped = false;
    for (size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
        if (quoted) {
            if (escaped) escaped = false;
            else if (c == '\\') escaped = true;
            else if (c == '"') quoted = false;
        } else if (c == '"') {
            quoted = true;
        } else if (c == '#') {
            return line.substr(0, i);
        }
    }
    return line;
}

inline uint64_t parse_u64(std::string_view text, uint64_t limit = UINT64_MAX) {
    uint64_t value = 0;
    const auto* first = text.data();
    const auto* last = text.data() + text.size();
    const auto [ptr, ec] = std::from_chars(first, last, value);
    if (ec != std::errc{} || ptr != last || value > limit)
        throw std::runtime_error("invalid cpu_stage1_runtime integer");
    return value;
}

inline double parse_double(std::string_view text) {
    double value = 0;
    const auto* first = text.data();
    const auto* last = text.data() + text.size();
    const auto [ptr, ec] = std::from_chars(first, last, value);
    if (ec != std::errc{} || ptr != last || !std::isfinite(value))
        throw std::runtime_error("invalid cpu_stage1_runtime number");
    return value;
}

inline std::string format_number(double value) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(9) << value;
    return out.str();
}

inline std::string utc_now() {
    const std::time_t now = std::time(nullptr);
    std::tm utc{};
#ifdef _WIN32
    if (gmtime_s(&utc, &now) != 0) return {};
#else
    if (!gmtime_r(&now, &utc)) return {};
#endif
    char buf[32]{};
    if (std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &utc) == 0) return {};
    return std::string(buf);
}

inline double edwards_scalar_steps(uint64_t b1) {
    const double mult_bits = std::log2(48.0);
    if (b1 > 20000) return double(b1) / std::log(2.0) + mult_bits;
    double bits = mult_bits;
    std::vector<bool> composite(size_t(b1) + 1, false);
    for (uint64_t p = 2; p <= b1; ++p) {
        if (composite[size_t(p)]) continue;
        if (p <= b1 / p) {
            for (uint64_t m = p * p; m <= b1; m += p) composite[size_t(m)] = true;
        }
        for (uint64_t pw = p; pw <= b1;) {
            bits += std::log2(double(p));
            if (pw > b1 / p) break;
            pw *= p;
        }
    }
    return std::max(1.0, std::floor(bits + 1e-10));
}

inline bool is_fft_impl(std::string_view impl) {
    return impl == "simd_ibdwt" || impl == "gwnum";
}

inline void normalize_observation(Row& r) {
    r.cpu = trim_string(r.cpu);
    r.impl = trim_string(r.impl);
    r.isa = trim_string(r.isa);
    r.curve = trim_string(r.curve);
    r.fft_shape = trim_string(r.fft_shape);
    if (!r.last_b1 && r.b1) r.last_b1 = r.b1;
    const uint64_t width = is_fft_impl(r.impl)
        ? (r.arithmetic_bits ? r.arithmetic_bits : r.reference_bits)
        : (r.reference_bits ? r.reference_bits : r.arithmetic_bits);
    if (!r.tested_min && width) r.tested_min = width;
    if (!r.tested_max && width) r.tested_max = width;
    if (r.tested_min && r.tested_max && r.tested_min > r.tested_max)
        std::swap(r.tested_min, r.tested_max);
    if (!r.min_exp || !r.max_exp) {
        if (!is_fft_impl(r.impl) && width >= 2) {
            const uint64_t limbs = (width + 63) / 64;
            r.min_exp = (limbs - 1) * 64 + 1;
            r.max_exp = limbs * 64;
        } else if (r.tested_min && r.tested_max) {
            r.min_exp = r.tested_min;
            r.max_exp = r.tested_max;
        }
    }
    if (r.min_exp && r.max_exp && r.min_exp > r.max_exp)
        std::swap(r.min_exp, r.max_exp);
    if (r.seconds_per_curve > 0 && std::isfinite(r.seconds_per_curve)) {
        if (!(r.mean_seconds > 0)) r.mean_seconds = r.seconds_per_curve;
        if (!(r.best_seconds > 0)) r.best_seconds = r.seconds_per_curve;
        if (!(r.steps_per_sec > 0) && r.last_b1 >= 2)
            r.steps_per_sec = edwards_scalar_steps(r.last_b1) / r.seconds_per_curve;
    } else if (r.steps_per_sec > 0 && r.last_b1 >= 2 && !(r.mean_seconds > 0)) {
        r.mean_seconds = edwards_scalar_steps(r.last_b1) / r.steps_per_sec;
        if (!(r.best_seconds > 0)) r.best_seconds = r.mean_seconds;
    }
    if (!(r.stddev_seconds >= 0) || !std::isfinite(r.stddev_seconds)) r.stddev_seconds = 0;
}

inline bool valid_row(const Row& r) {
    return !r.impl.empty() && !r.curve.empty() &&
           r.min_exp >= 2 && r.max_exp >= r.min_exp &&
           r.last_b1 >= 2 && r.threads >= 1 && r.lanes >= 1 &&
           r.steps_per_sec > 0 && std::isfinite(r.steps_per_sec) &&
           r.mean_seconds > 0 && std::isfinite(r.mean_seconds) &&
           r.best_seconds > 0 && std::isfinite(r.best_seconds) &&
           r.stddev_seconds >= 0 && std::isfinite(r.stddev_seconds) &&
           r.curves >= 1;
}

inline Row decode_row_v1(const json::Value& a) {
    if (a.type != 'a' || a.items.size() != std::size(kColumnsV1))
        throw std::runtime_error("bad cpu_stage1_runtime v1 matrix width");
    size_t i = 0;
    const auto str = [&]() -> const std::string& {
        const auto& item = a.items.at(i++);
        if (item.type != 's') throw std::runtime_error("invalid cpu_stage1_runtime string cell");
        return item.scalar;
    };
    const auto num = [&]() -> const std::string& {
        const auto& item = a.items.at(i++);
        if (item.type != 'd') throw std::runtime_error("invalid cpu_stage1_runtime numeric cell");
        return item.scalar;
    };
    Row r;
    r.cpu = trim_string(str());
    r.impl = str();
    r.curve = str();
    r.reference_bits = parse_u64(num());
    r.arithmetic_bits = parse_u64(num());
    r.last_b1 = r.b1 = parse_u64(num());
    r.threads = uint32_t(parse_u64(num(), UINT32_MAX));
    r.lanes = uint32_t(parse_u64(num(), UINT32_MAX));
    r.seconds_per_curve = parse_double(num());
    r.curves = parse_u64(num());
    r.updated_at = str();
    normalize_observation(r);
    if (!valid_row(r)) throw std::runtime_error("invalid cpu_stage1_runtime v1 row");
    return r;
}

inline Row decode_row_v2(const json::Value& a, std::string_view section_cpu) {
    if (a.type != 'a' || a.items.size() != std::size(kColumns))
        throw std::runtime_error("bad cpu_stage1_runtime v2 matrix width");
    size_t i = 0;
    const auto str = [&]() -> const std::string& {
        const auto& item = a.items.at(i++);
        if (item.type != 's') throw std::runtime_error("invalid cpu_stage1_runtime string cell");
        return item.scalar;
    };
    const auto num = [&]() -> const std::string& {
        const auto& item = a.items.at(i++);
        if (item.type != 'd') throw std::runtime_error("invalid cpu_stage1_runtime numeric cell");
        return item.scalar;
    };
    Row r;
    r.cpu = trim_string(section_cpu);
    r.min_exp = parse_u64(num());
    r.max_exp = parse_u64(num());
    r.fft_length = parse_u64(num());
    r.fft_shape = str();
    r.impl = str();
    r.isa = str();
    r.curve = str();
    r.steps_per_sec = parse_double(num());
    r.mean_seconds = parse_double(num());
    r.best_seconds = parse_double(num());
    r.stddev_seconds = parse_double(num());
    r.threads = uint32_t(parse_u64(num(), UINT32_MAX));
    r.lanes = uint32_t(parse_u64(num(), UINT32_MAX));
    r.last_b1 = r.b1 = parse_u64(num());
    r.curves = parse_u64(num());
    r.tested_min = parse_u64(num());
    r.tested_max = parse_u64(num());
    r.updated_at = str();
    r.seconds_per_curve = r.mean_seconds;
    if (!valid_row(r)) throw std::runtime_error("invalid cpu_stage1_runtime v2 row");
    return r;
}

inline std::vector<std::string> encode_row(const Row& r) {
    return {
        std::to_string(r.min_exp), std::to_string(r.max_exp),
        std::to_string(r.fft_length), json::quote(r.fft_shape),
        json::quote(r.impl), json::quote(r.isa), json::quote(r.curve),
        format_number(r.steps_per_sec), format_number(r.mean_seconds),
        format_number(r.best_seconds), format_number(r.stddev_seconds),
        std::to_string(r.threads), std::to_string(r.lanes),
        std::to_string(r.last_b1), std::to_string(r.curves),
        std::to_string(r.tested_min), std::to_string(r.tested_max),
        json::quote(r.updated_at)
    };
}

} // namespace detail

struct Profile {
    struct Range { size_t begin = 0, end = 0; };
    std::vector<Range> sections;
    std::vector<Row> rows;
    unsigned source_format = 0;
};

inline Profile parse_profile(std::string_view bytes) {
    Profile p;
    bool in_section = false, root_section = false, in_matrix = false, saw_header = false, closed = false;
    unsigned fmt = 0;
    std::string section_cpu;
    size_t at = bytes.size() >= 3 && bytes.substr(0, 3) == "\xef\xbb\xbf" ? 3 : 0;
    while (at < bytes.size()) {
        const auto next = bytes.find('\n', at);
        const auto end = next == bytes.npos ? bytes.size() : next + 1;
        auto line = detail::trim_view(detail::strip_comment(bytes.substr(at, end - at)));
        if (is_tune_section(line)) {
            if (in_section && (!in_matrix || !saw_header || !closed))
                throw std::runtime_error("truncated cpu_stage1_runtime table");
            root_section = has_tune_header(line, cpu_stage1_runtime_section);
            in_section = root_section || is_cpu_stage1_runtime_host_section(line);
            if (in_section) p.sections.push_back({at, end});
            in_matrix = saw_header = closed = false;
            section_cpu.clear();
        } else if (in_section && !line.empty()) {
            p.sections.back().end = end;
            if (!closed) {
                if (!in_matrix) {
                    const auto eq = line.find('=');
                    const auto key = eq == line.npos ? std::string_view{} : detail::trim_view(line.substr(0, eq));
                    const auto val = eq == line.npos ? std::string_view{} : detail::trim_view(line.substr(eq + 1));
                    if (root_section && key == "format") {
                        const auto parsed = json::parse(std::string(val));
                        fmt = static_cast<unsigned>(detail::parse_u64(parsed.scalar, 100));
                        if (fmt != kFormatV1 && fmt != kFormatV2)
                            throw std::runtime_error("unsupported cpu_stage1_runtime format");
                        p.source_format = fmt;
                    } else if (key == "cpu") {
                        const auto parsed = json::parse(std::string(val));
                        if (parsed.type != 's') throw std::runtime_error("invalid cpu_stage1_runtime cpu");
                        section_cpu = detail::trim_string(parsed.scalar);
                    } else if (key == "matrix" && val == "[") {
                        if (!fmt) throw std::runtime_error("missing cpu_stage1_runtime format");
                        in_matrix = true;
                    } else {
                        throw std::runtime_error("unsupported cpu_stage1_runtime entry");
                    }
                } else if (line == "]") {
                    closed = true;
                } else {
                    if (!line.empty() && line.back() == ',') line.remove_suffix(1);
                    const auto a = json::parse(std::string(line));
                    if (a.type != 'a') throw std::runtime_error("invalid cpu_stage1_runtime array");
                    if (!saw_header) {
                        const auto* expected = fmt == kFormatV1 ? kColumnsV1 : kColumns;
                        const size_t n = fmt == kFormatV1 ? std::size(kColumnsV1) : std::size(kColumns);
                        if (a.items.size() != n)
                            throw std::runtime_error("bad cpu_stage1_runtime matrix width");
                        for (size_t i = 0; i < n; ++i) {
                            if (a.items[i].type != 's' || a.items[i].scalar != expected[i])
                                throw std::runtime_error("unsupported cpu_stage1_runtime columns");
                        }
                        saw_header = true;
                    } else {
                        p.rows.push_back(fmt == kFormatV1
                            ? detail::decode_row_v1(a)
                            : detail::decode_row_v2(a, section_cpu));
                    }
                }
            }
        }
        at = end;
    }
    if (in_section && (!in_matrix || !saw_header || !closed))
        throw std::runtime_error("truncated cpu_stage1_runtime table");
    return p;
}

inline void merge_observation(Row& dst, const Row& obs) {
    const double obs_steps_per_sec = obs.steps_per_sec;
    const uint64_t total_curves = dst.curves + obs.curves;
    const double old_rate = dst.steps_per_sec;

    // For early observations accumulate curve-weighted mean; after 32 curves
    // switch to outlier-clamped EMA (alpha=0.2) to track production load drift.
    double new_rate = old_rate;
    if (dst.curves < 32) {
        new_rate = (old_rate * double(dst.curves) + obs_steps_per_sec * double(obs.curves)) /
                   double(total_curves);
    } else {
        const double clamped = std::clamp(obs_steps_per_sec, old_rate * 0.4, old_rate * 2.5);
        constexpr double alpha = 0.2;
        new_rate = (1.0 - alpha) * old_rate + alpha * clamped;
    }

    const double ref_steps = detail::edwards_scalar_steps(obs.last_b1);
    const double obs_sec = ref_steps / obs_steps_per_sec;
    const double prev_sec_at_b1 = ref_steps / old_rate;
    const double new_sec_at_b1 = ref_steps / new_rate;
    const double prev_var = dst.stddev_seconds * dst.stddev_seconds;
    const double diff = obs_sec - prev_sec_at_b1;
    const double new_var = dst.curves < 32
        ? (prev_var * double(dst.curves) + diff * (obs_sec - new_sec_at_b1)) / double(total_curves)
        : 0.8 * prev_var + 0.2 * diff * diff;

    dst.steps_per_sec = new_rate;
    dst.mean_seconds = new_sec_at_b1;
    const double scaled_best = dst.last_b1 == obs.last_b1
        ? dst.best_seconds
        : dst.best_seconds * (ref_steps / detail::edwards_scalar_steps(dst.last_b1));
    dst.best_seconds = std::min(scaled_best, obs.best_seconds > 0 ? obs.best_seconds : obs_sec);
    dst.stddev_seconds = std::sqrt(std::max(0.0, new_var));
    dst.curves = total_curves;
    dst.last_b1 = obs.last_b1;
    if (obs.min_exp && (!dst.min_exp || obs.min_exp < dst.min_exp)) dst.min_exp = obs.min_exp;
    if (obs.max_exp && obs.max_exp > dst.max_exp) dst.max_exp = obs.max_exp;
    if (obs.tested_min && (!dst.tested_min || obs.tested_min < dst.tested_min)) dst.tested_min = obs.tested_min;
    if (obs.tested_max && obs.tested_max > dst.tested_max) dst.tested_max = obs.tested_max;
    if (!obs.updated_at.empty()) dst.updated_at = obs.updated_at;
}

inline void record(const fs::path& path, Row observation) {
    if (path.empty()) return;
    detail::normalize_observation(observation);
    if (!detail::valid_row(observation)) return;
    if (observation.updated_at.empty()) observation.updated_at = detail::utc_now();

    ecm_io::TuneFileWriter writer(path);
    auto bytes = writer.read().value_or("");
    auto p = parse_profile(bytes);
    auto it = std::find_if(p.rows.begin(), p.rows.end(),
                           [&](const Row& old) { return old.key() == observation.key(); });
    if (it == p.rows.end()) {
        p.rows.push_back(std::move(observation));
    } else {
        merge_observation(*it, observation);
    }
    std::sort(p.rows.begin(), p.rows.end(), [](const Row& a, const Row& b) { return a.sort_key() < b.sort_key(); });

    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << cpu_stage1_runtime_section << "\nformat = " << kFormatV2 << '\n';
    size_t host = 0;
    for (auto first = p.rows.begin(); first != p.rows.end();) {
        const auto last = std::find_if(first, p.rows.end(), [&](const Row& r) { return r.cpu != first->cpu; });
        if (host) out << '\n' << cpu_stage1_runtime_host_prefix << host << "]\n";
        out << "cpu = " << json::quote(first->cpu) << '\n';
        std::vector<std::vector<std::string>> table(1);
        table.reserve(static_cast<size_t>(last - first) + 1);
        for (const char* name : kColumns) table[0].push_back(json::quote(name));
        for (auto cur = first; cur != last; ++cur) table.push_back(detail::encode_row(*cur));
        ecm_stage2::tune::write_aligned_matrix(out, table);
        first = last;
        ++host;
    }

    const size_t insertion = p.sections.empty() ? bytes.size() : p.sections.front().begin;
    for (auto rit = p.sections.rbegin(); rit != p.sections.rend(); ++rit)
        bytes.erase(rit->begin, rit->end - rit->begin);
    std::string rendered = out.str();
    if (insertion && !(insertion == 3 && bytes.compare(0, 3, "\xef\xbb\xbf") == 0)) {
        if (bytes[insertion - 1] != '\n') rendered.insert(rendered.begin(), '\n');
        if (insertion < 2 || bytes[insertion - 2] != '\n') rendered.insert(rendered.begin(), '\n');
    }
    bytes.insert(insertion, rendered);
    writer.write(bytes);
}

inline Estimate estimate_seconds(std::string_view bytes, std::string_view cpu,
                                 std::string_view curve, uint64_t target_bits,
                                 uint64_t exponent, uint64_t b1,
                                 uint64_t target_fft_length = 0) {
    if (bytes.empty() || bytes.find(cpu_stage1_runtime_section) == std::string_view::npos ||
        target_bits < 2 || b1 < 2)
        return {};
    const auto profile = parse_profile(bytes);
    const std::string want_cpu = detail::trim_string(cpu);
    const double target_steps = detail::edwards_scalar_steps(b1);
    const uint64_t target_arith = exponent ? exponent : target_bits;

    Estimate best;
    int best_quality = -1;
    double best_distance = 1e30;

    for (const auto& row : profile.rows) {
        if (row.curve != curve || !(row.steps_per_sec > 0) || !row.curves) continue;
        if (!want_cpu.empty() && !row.cpu.empty() && row.cpu != want_cpu) continue;

        const bool fft = detail::is_fft_impl(row.impl);
        if (fft && !exponent) continue; // FFT/IBDWT measurement only applies to Mersenne/cofactor targets.

        const uint64_t goal_width = fft ? target_arith : target_bits;
        const bool exact_fft = fft && target_fft_length > 0 && row.fft_length > 0 &&
                               row.fft_length == target_fft_length;
        const bool in_range = goal_width >= row.min_exp && goal_width <= row.max_exp;
        const bool exact_bucket = exact_fft || in_range;
        const bool exact_b1 = row.last_b1 == b1;

        double width_scale = 1.0;
        double rel_dist = 0.0;
        uint64_t ref_width = (row.tested_min && row.tested_max)
            ? (row.tested_min + row.tested_max) / 2
            : (row.min_exp + row.max_exp) / 2;
        if (!exact_bucket) {
            if (fft && target_fft_length > 0 && row.fft_length > 0) {
                const uint64_t hi = std::max(row.fft_length, target_fft_length);
                const uint64_t lo = std::min(row.fft_length, target_fft_length);
                rel_dist = double(hi - lo) / double(target_fft_length);
                if (rel_dist > 0.50) continue;
                width_scale = (double(target_fft_length) / double(row.fft_length)) *
                              (std::log2(double(target_fft_length)) / std::log2(double(row.fft_length)));
            } else {
                const uint64_t edge = goal_width < row.min_exp ? row.min_exp : row.max_exp;
                const uint64_t hi = std::max(edge, goal_width);
                const uint64_t lo = std::min(edge, goal_width);
                rel_dist = double(hi - lo) / double(goal_width);
                if (rel_dist > 0.25) continue;
                if (fft) {
                    width_scale = (double(goal_width) / double(ref_width)) *
                                  (std::log2(double(goal_width)) / std::log2(double(ref_width)));
                } else {
                    const double ratio = double(goal_width) / double(ref_width);
                    width_scale = ratio * ratio;
                }
            }
        }

        // steps_per_sec already normalizes across B1 using exact scalar step count.
        const double projected = (target_steps / row.steps_per_sec) * width_scale;
        if (!(projected > 0) || !std::isfinite(projected)) continue;

        const double b1_dist = exact_b1 ? 0.0 : std::abs(std::log(double(b1) / double(row.last_b1)));
        const double distance = rel_dist * 4.0 + b1_dist * 0.05;
        const int quality = exact_fft ? 4
                          : (in_range && row.fft_length > 0) ? 3
                          : (in_range && exact_b1) ? 3
                          : in_range ? 2
                          : (fft && target_fft_length > 0 && row.fft_length > 0) ? 1
                          : 0;

        if (quality > best_quality ||
            (quality == best_quality &&
             (distance + 1e-9 < best_distance ||
              (std::abs(distance - best_distance) <= 1e-9 && row.curves > best.curves)))) {
            best = {projected, row.impl, ref_width, row.last_b1, row.curves, row.threads, exact_bucket && exact_b1};
            best_quality = quality;
            best_distance = distance;
        }
    }
    return best;
}

} // namespace ecm_cpu_stage1_runtime
