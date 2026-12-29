#pragma once

#include "ecm/stage1/ntt_options.h"
#include "ecm/stage1/prpll_length.h"

#include <charconv>
#include <cmath>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ecm_stage1 {

inline void parse_ntt_tune_spec(std::string spec, NttTuneGrid& grid) {
    if (spec == "pm1" || spec.rfind("pm1,", 0) == 0) {
        grid.pm1 = true;
        spec.erase(0, 4);
    }
    if (!grid.pm1 && spec == "ntt,reselect") {
        grid.reselect = true;
        return;
    }
    if (spec.empty() || spec == "ntt") return;
    if (spec.rfind("ntt,", 0) == 0) spec.erase(0, 4);
    else if (spec.front() == ',') spec.erase(0, 1);
    std::set<std::string> keys;
    size_t pos = 0;
    do {
        const auto end = spec.find(',', pos);
        const auto field = spec.substr(pos, end - pos);
        const auto eq = field.find('=');
        const auto key = field.substr(0, eq);
        if (grid.pm1 && key == "naf") throw std::invalid_argument("naf is not a P-1 tuning parameter");
        if ((eq == field.npos && key != "force") || !keys.insert(key).second)
            throw std::invalid_argument("expected unique key=value in tune");
        const auto value = eq == field.npos ? "1" : field.substr(eq + 1);
        const auto number = [&](std::string_view s, unsigned lo, unsigned hi) {
            const bool scaled_length = key == "length" && !s.empty() && (s.back() == 'k' || s.back() == 'K');
            if (scaled_length) s.remove_suffix(1);
            const unsigned scale = scaled_length ? 1024 : 1;
            unsigned n = 0;
            const auto end = s.data() + s.size();
            const auto parsed = std::from_chars(s.data(), end, n);
            if (parsed.ec == std::errc::invalid_argument || parsed.ptr != end) {
                if (key == "length")
                    throw std::invalid_argument("invalid tune length. Use 393216 points or 384K (K/k = 1024)");
                throw std::invalid_argument("invalid tune " + key);
            }
            if (parsed.ec == std::errc::result_out_of_range || n > hi / scale || n * scale < lo)
                throw std::invalid_argument("out of range: " + key + " (" + std::to_string(lo) + ".." + std::to_string(hi) + ")");
            return n * scale;
        };
        auto range = [&](unsigned lo, unsigned hi) {
            const auto dash = value.find('-');
            const unsigned first = number(value.substr(0, dash), lo, hi);
            const unsigned last = dash == value.npos ? first : number(value.substr(dash + 1), lo, hi);
            if (first > last) throw std::invalid_argument("reversed tune range: " + key);
            return TuneRange{first, last};
        };
        if (key == "type") {
            for (size_t start = 0;;) {
                const auto separator = value.find(':', start);
                const auto type = number(value.substr(start, separator - start), 0, 74);
                if (grid.pm1) {
                    if (type != 0 && type != 1 && type != 12 && type != 20 && type != 21 && !is_prpll_type(type))
                        throw std::invalid_argument("P-1 tune types are 0, 1, 12, 20, 21, 71 and 74");
                } else {
                    if (type != 0 && type != 1 && type != 13 && type != 20 && type != 21 && !is_prpll_type(type))
                        throw std::invalid_argument("ECM tune types are 0, 1, 13, 20, 21, 71 and 74");
                }
                if (!grid.types.empty() && grid.accepts_type(type))
                    throw std::invalid_argument(grid.pm1 ? "duplicate P-1 tune type" : "duplicate ECM tune type");
                grid.types.push_back(type);
                if (separator == value.npos) break;
                start = separator + 1;
            }
            if (grid.pm1 && grid.types.size() == 1 && is_prpll_type(grid.types.front()))
                grid.prpll_type = grid.types.front();
        } else if (key == "find") grid.find_percent = number(value, 1, 99);
        else if (key == "policy") {
            if (!NttBatchPolicy::parse(value)) throw std::invalid_argument("invalid tune policy");
            grid.batch_policy = value;
        } else if (key == "penalty" || key == "latency") {
            size_t used = 0;
            double n = 0;
            try { n = std::stod(value, &used); }
            catch (const std::exception&) { throw std::invalid_argument("invalid tune " + key); }
            if (value.find_first_not_of("0123456789.eE+-") != value.npos ||
                used != value.size() || !std::isfinite(n) || n < 0 ||
                (key == "penalty" ? n > 1 : n != 0 && n < 1))
                throw std::invalid_argument("invalid tune " + key);
            if (key == "penalty") grid.penalty = n;
            else grid.latency = n;
        } else if (key == "force") grid.force = number(value, 0, 1) != 0;
        else if (value.empty()) {
            if (key != "exp" && key != "length" && key != "naf" && key != "batch" && key != "time" && key != "repeat")
                throw std::invalid_argument("unknown tune field: " + key);
        } else if (key == "exp")
            grid.exp = range(stage1_ntt_min_exponent, prpll_max_exponent);
        else if (key == "length") grid.length = range(2, prpll_max_length);
        else if (key == "naf") grid.naf = value == "0" ? TuneRange{} : range(2, 12);
        else if (key == "batch") {
            grid.batch = range(1, stage1_ntt_max_curves);
            grid.batch_explicit = true;
        }
        else if (key == "repeat") {
            const auto colon = value.find(':');
            if (colon == value.npos) throw std::invalid_argument("expected repeat=coarse:fine");
            grid.coarse_repeats = number(value.substr(0, colon), 1, ntt_max_repeats);
            grid.fine_repeats = number(value.substr(colon + 1), 1, ntt_max_repeats);
        } else if (key == "time") {
            size_t used = 0;
            const double ms = std::round(100 * std::stod(value, &used));
            if (value.find_first_not_of("0123456789.") != value.npos || used != value.size() ||
                !std::isfinite(ms) || ms < 1 || ms > UINT32_MAX)
                throw std::invalid_argument("time must give a positive representable duration in ms");
            grid.group_ms = unsigned(ms);
        } else throw std::invalid_argument("unknown tune field: " + key);
        if (end == spec.npos) break;
        pos = end + 1;
    } while (true);
    if (!grid.types.empty() && !grid.accepts_type(prpll_3161) && !grid.accepts_type(prpll_323161) &&
        (grid.exp.last > pm1_ntt_max_exponent || grid.length.last > pm1_ntt_max_length))
        throw std::invalid_argument("large Mersenne tune ranges require type 71 or 74");
    if (grid.penalty >= 0) {
        if (grid.batch_policy.empty()) grid.batch_policy = "balanced";
        if (grid.batch_policy != "balanced") throw std::invalid_argument("penalty requires policy=balanced");
    }
    if (keys.count("exp") && keys.count("length")) throw std::invalid_argument("tune conflict: exp and length");
}

} // namespace ecm_stage1
