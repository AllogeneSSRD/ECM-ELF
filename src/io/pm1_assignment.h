#pragma once

// Prime95 worktodo fields shared by the generator and the local P-1 reader.
// Keep spelling and offsets so editing bounds never rewrites the assignment ID,
// FFT hint, trial-factoring depth or quoted known factors by accident.
#include "io/worktodo_selection.h"
#include "ecm/stage1/bounds.h"
#include "ecm/stage1/prpll_length.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace ecm_pm1 {
struct Row {
    bool pfactor = false;
    std::string aid, fft, k, b, n, c, b1, b2, depth, saved, start;
    std::vector<std::string> factors;
    size_t b1_field = 0, b2_begin = 0;
};

inline bool is_assignment(const std::string& line) {
    const auto key = ecm_config::lower(ecm_queue::task_text(line).substr(0, 8));
    return key == "pminus1=" || key == "pfactor=";
}

inline Row parse(const std::string& text) {
    using ecm_config::trim;
    Row row;
    row.pfactor = ecm_config::lower(text.substr(0, 8)) == "pfactor=";
    if ((!row.pfactor && ecm_config::lower(text.substr(0, 8)) != "pminus1=") ||
        text.find_first_of("\r\n") != text.npos)
        throw std::runtime_error("expected a single Pminus1= or Pfactor= assignment");
    const auto digits = [](const std::string& v) {
        return !v.empty() && v.find_first_not_of("0123456789") == v.npos;
    };
    const auto decimal = [](const std::string& v, const char* label) {
        size_t used = 0;
        double value = 0;
        try { value = std::stod(v, &used); }
        catch (const std::exception&) { throw std::runtime_error(label); }
        if (used != v.size() || !std::isfinite(value) || value < 0)
            throw std::runtime_error(label);
    };
    size_t end = text.size();
    const auto quote = text.find('"');
    if (quote != text.npos) {
        const auto comma = text.find_last_not_of(" \t", quote - 1);
        if (row.pfactor || comma == text.npos || text[comma] != ',' || quote + 1 >= end ||
            text.find('"', quote + 1) != end - 1)
            throw std::runtime_error("expected a final quoted Pminus1 known-factor list");
        end = comma;
        if (quote + 2 < text.size()) {
            for (size_t at = quote + 1;;) {
                const auto stop = text.find_first_of(",\"", at);
                auto f = trim(text.substr(at, stop - at));
                const auto first = f.find_first_not_of('0');
                if (!digits(f) || first == f.npos || f.substr(first) == "1")
                    throw std::runtime_error("invalid Pminus1 known factor: " + f);
                row.factors.push_back(std::move(f));
                if (text[stop] == '"') break;
                at = stop + 1;
            }
        }
    }
    std::vector<std::string> fields;
    std::vector<size_t> offsets;
    for (size_t at = 8;;) {
        const auto stop = (std::min)(end, text.find(',', at));
        offsets.push_back(text.find_first_not_of(" \t", at));
        fields.push_back(trim(text.substr(at, stop - at)));
        if (stop == end) break;
        at = stop + 1;
    }
    size_t i = 0;
    const auto& first = fields.front();
    if (first.empty() || ecm_config::lower(first) == "n/a" ||
        ecm_queue::hex_aid(first))
        row.aid = fields[i++];
    if (i < fields.size() && ecm_queue::fft_field(fields[i])) {
        row.fft = fields[i++];
        if (!ecm_queue::valid_fft_field(row.fft)) throw std::runtime_error("empty FFT field");
    }
    if (fields.size() < i + 6 || fields.size() > i + (row.pfactor ? 6 : 8))
        throw std::runtime_error(row.pfactor ? "expected Pfactor k,b,n,c,depth,tests_saved"
                                             : "expected Pminus1 k,b,n,c,B1,B2[,depth][,B2_start]");
    row.k = fields[i]; row.b = fields[i + 1]; row.n = fields[i + 2]; row.c = fields[i + 3];
    if (!digits(row.k) || !digits(row.b) || !digits(row.n) ||
        !digits(row.c.substr(row.c.find_first_of("+-") == 0 ? 1 : 0)))
        throw std::runtime_error("invalid P-1 k,b,n,c fields");
    if (row.pfactor) {
        row.depth = fields[i + 4];
        row.saved = fields[i + 5];
        decimal(row.saved, "invalid Pfactor tests_saved");
    } else {
        row.b1_field = i + 4;
        row.b1 = fields[i + 4]; row.b2 = fields[i + 5]; row.b2_begin = offsets[i + 5];
        ecm_config::bounded_integer(row.b1, "Pminus1 B1", 2, ecm_stage1::max_b1);
        ecm_config::unsigned_integer(row.b2, "Pminus1 B2");
        if (fields.size() > i + 6) row.depth = fields[i + 6];
        if (fields.size() > i + 7) row.start = fields[i + 7];
        if (!row.start.empty()) ecm_config::unsigned_integer(row.start, "Pminus1 B2_start");
    }
    if (row.pfactor || !row.depth.empty())
        decimal(row.depth, "invalid P-1 trial-factoring depth");
    return row;
}

// The generator can preview external work that the local queue cannot run.
inline uint32_t local_exponent(const Row& row) {
    if (row.pfactor || row.k != "1" || row.b != "2" || row.c != "-1")
        throw std::runtime_error("local Pminus1 requires 1,2,p,-1");
    const auto p = static_cast<uint32_t>(ecm_config::bounded_integer(row.n, "Pminus1 exponent",
        ecm_stage1::stage1_ntt_min_exponent, ecm_stage1::prpll_max_exponent));
    for (uint32_t d = 2; d <= p / d; ++d)
        if (p % d == 0)
            throw std::runtime_error("Pminus1 requires a prime Mersenne exponent");
    return p;
}
} // namespace ecm_pm1
