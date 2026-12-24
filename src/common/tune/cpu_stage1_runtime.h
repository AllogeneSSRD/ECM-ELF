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
using ecm_stage2::tune::cpu_stage1_runtime_section;
using ecm_stage2::tune::has_tune_header;
using ecm_stage2::tune::is_tune_section;

inline constexpr const char* kColumns[] = {
    "cpu", "impl", "curve", "reference_bits", "arithmetic_bits",
    "b1", "threads", "lanes", "seconds_per_curve", "curves", "updated_at"
};

struct Row {
    std::string cpu;
    std::string impl;
    std::string curve;
    uint64_t reference_bits = 0;
    uint64_t arithmetic_bits = 0;
    uint64_t b1 = 0;
    uint32_t threads = 0;
    uint32_t lanes = 0;
    double seconds_per_curve = 0;
    uint64_t curves = 0;
    std::string updated_at;

    auto key() const {
        return std::tie(cpu, impl, curve, reference_bits, arithmetic_bits, b1, threads, lanes);
    }
};

struct Estimate {
    double seconds = 0;
    std::string impl;
    uint64_t source_bits = 0;
    uint64_t source_b1 = 0;
    uint64_t curves = 0;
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

inline Row decode_row(const json::Value& a) {
    if (a.type != 'a' || a.items.size() != std::size(kColumns))
        throw std::runtime_error("bad cpu_stage1_runtime matrix width");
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
    r.cpu = str();
    r.impl = str();
    r.curve = str();
    r.reference_bits = parse_u64(num());
    r.arithmetic_bits = parse_u64(num());
    r.b1 = parse_u64(num());
    r.threads = uint32_t(parse_u64(num(), UINT32_MAX));
    r.lanes = uint32_t(parse_u64(num(), UINT32_MAX));
    r.seconds_per_curve = parse_double(num());
    r.curves = parse_u64(num());
    r.updated_at = str();
    if (r.impl.empty() || r.curve.empty() || r.reference_bits < 2 || r.arithmetic_bits < 2 ||
        r.b1 < 2 || !r.threads || !r.lanes || !(r.seconds_per_curve > 0) || !r.curves)
        throw std::runtime_error("invalid cpu_stage1_runtime row");
    return r;
}

inline std::vector<std::string> encode_row(const Row& r) {
    return {
        json::quote(r.cpu), json::quote(r.impl), json::quote(r.curve),
        std::to_string(r.reference_bits), std::to_string(r.arithmetic_bits),
        std::to_string(r.b1), std::to_string(r.threads), std::to_string(r.lanes),
        format_number(r.seconds_per_curve), std::to_string(r.curves),
        json::quote(r.updated_at)
    };
}

} // namespace detail

struct Profile {
    std::vector<Row> rows;
    size_t begin = std::string::npos;
    size_t end = 0;
};

inline Profile parse_profile(std::string_view bytes) {
    Profile p;
    enum { outside, format, matrix, header, rows, done } state = outside;
    size_t at = bytes.size() >= 3 && bytes.substr(0, 3) == "\xef\xbb\xbf" ? 3 : 0;
    while (at < bytes.size()) {
        const auto next = bytes.find('\n', at);
        const auto end = next == bytes.npos ? bytes.size() : next + 1;
        auto line = detail::trim_view(detail::strip_comment(bytes.substr(at, end - at)));
        if (has_tune_header(line, cpu_stage1_runtime_section)) {
            if (p.begin != std::string::npos)
                throw std::runtime_error("duplicate cpu_stage1_runtime table");
            p.begin = at;
            state = format;
        } else if (state != outside && !line.empty()) {
            if (state == format && line == "format = 1") {
                state = matrix;
            } else if (state == matrix && line == "matrix = [") {
                state = header;
            } else if (state == rows && line == "]") {
                state = done;
                p.end = end;
            } else if (state == done && is_tune_section(line)) {
                state = outside;
            } else if (state == header || state == rows) {
                if (!line.empty() && line.back() == ',') line.remove_suffix(1);
                const auto a = json::parse(std::string(line));
                if (a.type != 'a' || a.items.size() != std::size(kColumns))
                    throw std::runtime_error("bad cpu_stage1_runtime matrix width");
                if (state == header) {
                    for (size_t i = 0; i < std::size(kColumns); ++i) {
                        if (a.items[i].type != 's' || a.items[i].scalar != kColumns[i])
                            throw std::runtime_error("unsupported cpu_stage1_runtime columns");
                    }
                    state = rows;
                } else {
                    p.rows.push_back(detail::decode_row(a));
                }
            } else {
                throw std::runtime_error("unsupported cpu_stage1_runtime table");
            }
        }
        at = end;
    }
    if (state != done && state != outside)
        throw std::runtime_error("truncated cpu_stage1_runtime table");
    return p;
}

inline void record(const fs::path& path, Row observation) {
    if (path.empty() || observation.impl.empty() || observation.curve.empty() ||
        observation.reference_bits < 2 || observation.arithmetic_bits < 2 ||
        observation.b1 < 2 || !observation.threads || !observation.lanes ||
        !(observation.seconds_per_curve > 0) || !std::isfinite(observation.seconds_per_curve) ||
        !observation.curves)
        return;
    if (observation.updated_at.empty()) observation.updated_at = detail::utc_now();

    ecm_io::TuneFileWriter writer(path);
    auto bytes = writer.read().value_or("");
    auto p = parse_profile(bytes);
    auto it = std::find_if(p.rows.begin(), p.rows.end(),
                           [&](const Row& old) { return old.key() == observation.key(); });
    if (it == p.rows.end()) {
        p.rows.push_back(std::move(observation));
    } else {
        const uint64_t total = it->curves + observation.curves;
        it->seconds_per_curve = (it->seconds_per_curve * double(it->curves) +
                                 observation.seconds_per_curve * double(observation.curves)) /
                                double(total);
        it->curves = total;
        if (!observation.updated_at.empty()) it->updated_at = observation.updated_at;
    }
    std::sort(p.rows.begin(), p.rows.end(), [](const Row& a, const Row& b) { return a.key() < b.key(); });

    std::vector<std::vector<std::string>> table(1);
    for (const char* name : kColumns) table[0].push_back(json::quote(name));
    for (const auto& row : p.rows) table.push_back(detail::encode_row(row));

    std::ostringstream out;
    out << cpu_stage1_runtime_section << "\nformat = 1\n";
    ecm_stage2::tune::write_aligned_matrix(out, table);
    if (p.begin == std::string::npos) bytes += (bytes.empty() ? "" : "\n\n") + out.str();
    else bytes.replace(p.begin, p.end - p.begin, out.str());
    writer.write(bytes);
}

inline Estimate estimate_seconds(std::string_view bytes, std::string_view cpu,
                                 std::string_view curve, uint64_t target_bits,
                                 uint64_t exponent, uint64_t b1) {
    if (bytes.empty() || bytes.find(cpu_stage1_runtime_section) == std::string_view::npos ||
        target_bits < 2 || b1 < 2)
        return {};
    const auto profile = parse_profile(bytes);
    const double target_steps = detail::edwards_scalar_steps(b1);
    const uint64_t target_arith = exponent ? exponent : target_bits;

    Estimate best;
    int best_quality = -1;
    double best_distance = 1e30;

    for (const auto& row : profile.rows) {
        if (row.curve != curve || !(row.seconds_per_curve > 0) || !row.curves) continue;
        if (!cpu.empty() && !row.cpu.empty() && row.cpu != cpu) continue;

        const bool fft = detail::is_fft_impl(row.impl);
        if (fft && !exponent) continue; // FFT/IBDWT measurement only applies to Mersenne/cofactor targets.

        const uint64_t row_width = fft ? row.arithmetic_bits : row.reference_bits;
        const uint64_t goal_width = fft ? target_arith : target_bits;
        const bool exact_width = (row_width == goal_width) ||
                                 (row.reference_bits == target_bits && (!exponent || row.arithmetic_bits == exponent));
        const bool exact_b1 = row.b1 == b1;

        double width_scale = 1.0;
        double rel_dist = 0.0;
        if (!exact_width) {
            const uint64_t hi = std::max(row_width, goal_width);
            const uint64_t lo = std::min(row_width, goal_width);
            rel_dist = double(hi - lo) / double(goal_width);
            if (rel_dist > 0.25) continue;
            if (fft) {
                width_scale = (double(goal_width) / double(row_width)) *
                              (std::log2(double(goal_width)) / std::log2(double(row_width)));
            } else {
                const double ratio = double(goal_width) / double(row_width);
                width_scale = ratio * ratio;
            }
        }

        const double step_scale = exact_b1 ? 1.0 : target_steps / detail::edwards_scalar_steps(row.b1);
        const double projected = row.seconds_per_curve * width_scale * step_scale;
        if (!(projected > 0) || !std::isfinite(projected)) continue;

        const double b1_dist = exact_b1 ? 0.0 : std::abs(std::log(double(b1) / double(row.b1)));
        const double distance = rel_dist * 4.0 + b1_dist * 0.1;
        const int quality = (exact_width && exact_b1) ? 3
                          : exact_width ? 2
                          : exact_b1 ? 1 : 0;

        if (quality > best_quality ||
            (quality == best_quality &&
             (distance + 1e-9 < best_distance ||
              (std::abs(distance - best_distance) <= 1e-9 && projected < best.seconds)))) {
            best = {projected, row.impl, row_width, row.b1, row.curves, exact_width && exact_b1};
            best_quality = quality;
            best_distance = distance;
        }
    }
    return best;
}

} // namespace ecm_cpu_stage1_runtime
