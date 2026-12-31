#include "io/worktodo.h"
#include "io/prp_assignment.h"
#include "io/pm1_assignment.h"
#include "io/files.h"
#include "stage2_bounds.h"
#include "ecm/stage1/prpll_length.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <dirent.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

void trim(std::string& s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) {
        s.pop_back();
    }
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) {
        s.erase(s.begin());
    }
}

void strip_bom(std::string& s) {
    if (s.size() >= 3 && static_cast<unsigned char>(s[0]) == 0xEF &&
        static_cast<unsigned char>(s[1]) == 0xBB && static_cast<unsigned char>(s[2]) == 0xBF) {
        s.erase(0, 3);
    }
}

bool is_int_like(const std::string& s) {
    std::string t = s;
    trim(t);
    if (t.empty()) {
        return false;
    }
    if (t[0] == '-' || t[0] == '+') {
        t.erase(t.begin());
    }
    if (t.empty()) {
        return false;
    }
    for (char c : t) {
        if (!std::isdigit(static_cast<unsigned char>(c))) {
            return false;
        }
    }
    return true;
}

bool starts_with(const std::string& s, const std::string& prefix) {
    return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

bool assignment_id(const std::string& value) {
    return ecm_queue::hex_aid(value);
}

bool no_assignment_id(const std::string& value) {
    return value.empty() || value == "N/A" || value == "n/a";
}

// Split a CSV row, honouring double quotes and "" escapes. Each field is trimmed.
std::vector<std::string> split_csv(const std::string& s, std::vector<bool>* quotes = nullptr) {
    std::vector<std::string> out;
    std::string cur;
    bool in_quotes = false, had_quote = false;
    for (std::size_t i = 0; i < s.size(); ++i) {
        const char ch = s[i];
        if (in_quotes) {
            if (ch == '"') {
                if (i + 1 < s.size() && s[i + 1] == '"') {
                    cur.push_back('"');
                    ++i;
                } else {
                    in_quotes = false;
                }
            } else {
                cur.push_back(ch);
            }
        } else {
            if (ch == '"') {
                in_quotes = had_quote = true;
            } else if (ch == ',') {
                out.push_back(cur);
                cur.clear();
                if (quotes)
                    quotes->push_back(had_quote);
                had_quote = false;
            } else {
                cur.push_back(ch);
            }
        }
    }
    out.push_back(cur);
    if (quotes)
        quotes->push_back(had_quote);
    for (std::string& f : out) {
        trim(f);
    }
    return out;
}

bool csv_quotes_valid(const std::string& s) {
    bool quoted = false;
    for (size_t i = 0; i < s.size(); ++i)
        if (s[i] == '"') {
            if (quoted && i + 1 < s.size() && s[i + 1] == '"') {
                ++i;
                continue;
            }
            quoted = !quoted;
        }
    return !quoted;
}

#ifdef _WIN32
std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) {
        return std::wstring();
    }
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (n <= 0) {
        return std::wstring();
    }
    std::wstring w(static_cast<std::size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, &w[0], n);
    if (!w.empty() && w.back() == L'\0') {
        w.pop_back();
    }
    return w;
}

long long filetime_to_epoch(const FILETIME& ft) {
    ULARGE_INTEGER ull;
    ull.LowPart = ft.dwLowDateTime;
    ull.HighPart = ft.dwHighDateTime;
    return static_cast<long long>(ull.QuadPart / 10000000ULL - 11644473600ULL);
}
#endif

} // namespace

static size_t save_column(const std::vector<std::string>& cols, const std::vector<bool>& quotes,
                          bool modulus_from_save) {
    const auto& first = cols.front();
    if (modulus_from_save) {
        // Quote a filename that would otherwise be read as an AID.
        return !quotes.front() && (no_assignment_id(first) || assignment_id(first)) ? 1 : 0;
    }
    size_t start = (!is_int_like(first) || assignment_id(first)) && !ecm_queue::fft_field(first) ? 1 : 0;
    if (start < cols.size() && ecm_queue::fft_field(cols[start])) ++start;
    return start + 4;
}

bool ecm_rewrite_stage2_save(const std::string& line, const std::string& save,
                             std::string& rewritten, std::string& err) {
    const bool stage1 = line.compare(0, 10, "ECMSTAGE1=") == 0;
    EcmStage2Task task;
    if (!(stage1 ? ecm_parse_stage1_line(line, task, err) : ecm_parse_stage2_line(line, task, err)))
        return false;
    const auto begin = line.find('=') + 1;
    std::vector<bool> quotes;
    const auto fields = split_csv(line.substr(begin), &quotes);
    const size_t wanted = save_column(fields, quotes, task.modulus_from_save);
    size_t column = 0, start = begin;
    bool quoted = false;
    for (size_t i = begin; i <= line.size(); ++i) {
        if (i < line.size() && line[i] == '"') {
            if (quoted && i + 1 < line.size() && line[i + 1] == '"') {
                ++i;
                continue;
            }
            quoted = !quoted;
            continue;
        }
        if (i != line.size() && (quoted || line[i] != ','))
            continue;
        if (column == wanted) {
            std::string replacement = "\"";
            for (const auto c : save) {
                replacement += c;
                if (c == '"')
                    replacement += '"';
            }
            replacement += '"';
            size_t left = start, right = i;
            while (left < right && std::isspace(static_cast<unsigned char>(line[left])))
                ++left;
            while (right > left && std::isspace(static_cast<unsigned char>(line[right - 1])))
                --right;
            rewritten = line.substr(0, left) + replacement + line.substr(right);
            EcmStage2Task check;
            if ((stage1 ? ecm_parse_stage1_line(rewritten, check, err)
                        : ecm_parse_stage2_line(rewritten, check, err)) &&
                check.save_name == save)
                return true;
            err = "cannot rewrite save name";
            return false;
        }
        ++column;
        start = i + 1;
    }
    err = "missing save-name field";
    return false;
}

static bool parse_save_line(const std::string& line, std::string_view prefix, EcmStage2Task& task,
                            std::string& err) {
    std::string s = line;
    strip_bom(s);
    trim(s);
    task = EcmStage2Task{};
    task.raw_line = s;
    const bool stage1 = prefix == "ECMSTAGE1=";
    task.modulus_from_save = prefix == ecm_queue::stage2_n_prefix;

    if (!csv_quotes_valid(s)) {
        err = "key=CSV value='" + s +
              "'; expected a closing double quote (escape quotes as two double quotes)";
        return false;
    }

    if (s.size() <= prefix.size() || s.compare(0, prefix.size(), prefix) != 0) {
        err = "line does not start with " + std::string(prefix);
        return false;
    }

    std::vector<bool> quotes;
    const auto cols = split_csv(s.substr(prefix.size()), &quotes);
    const auto save = save_column(cols, quotes, task.modulus_from_save);
    const auto core = task.modulus_from_save ? size_t(0) : size_t(4);
    if (save != core && !no_assignment_id(cols.front()) && !ecm_queue::fft_field(cols.front()))
        task.aid = cols.front();
    if (!task.modulus_from_save && save > core && ecm_queue::fft_field(cols[save - core - 1])) {
        task.fft_hint = cols[save - core - 1];
        if (!ecm_queue::valid_fft_field(task.fft_hint)) { err = "empty FFT field"; return false; }
    }
    if (save >= cols.size() || cols[save].empty()) {
        err = task.modulus_from_save ? "ECMSTAGE2N needs a save filename" :
                                      "worktodo needs k,b,n,c and a save filename";
        return false;
    }
    task.save_name = cols[save];
    size_t tail = save + 1;
    size_t end = cols.size();
    if (end > tail && quotes.back() && (!stage1 || end == tail + 4)) {
        for (const auto& factor : split_csv(cols[--end]))
            if (!factor.empty()) {
                if (task.modulus_from_save) {
                    const auto first = factor.find_first_not_of('0');
                    if (factor.find_first_not_of("0123456789") != factor.npos ||
                        first == factor.npos || (first == factor.size() - 1 && factor[first] == '1')) {
                        err = "known factors must be decimal integers greater than 1";
                        return false;
                    }
                }
                task.factors.push_back(factor);
            }
    }
    if (!stage1 && end > tail && !quotes[end - 1] && cols[end - 1] == "project=cofactor") {
        --end;
        task.project_cofactor = true;
        if (task.modulus_from_save || task.factors.empty()) {
            err = "cofactor projection requires a modulus expression and known factors";
            return false;
        }
    }
    if (!stage1 && end > tail && !quotes[end - 1] && cols[end - 1].compare(0, 6, "group=") == 0) {
        task.handoff_group = cols[--end].substr(6);
        if (task.handoff_group.size() != 32 ||
            task.handoff_group.find_first_not_of("0123456789abcdef") != std::string::npos) {
            err = "invalid Stage2 handoff group";
            return false;
        }
    }
    if (end > tail + 3 || (stage1 && end != tail + 3)) {
        err = "expected B2, skip_curves, num_curves and an optional quoted known-factors field";
        return false;
    }
    if (!stage1 && std::any_of(quotes.begin() + tail, quotes.begin() + end, [](bool quoted) {
            return quoted;
        })) {
        err = "known factors must be the final quoted field";
        return false;
    }
    try {
        if (!task.modulus_from_save) {
            const auto idx = save - 4;
            task.k = cols[idx];
            task.b = cols[idx + 1];
            task.c = cols[idx + 3];
            const auto n = ecm_config::unsigned_integer(cols[idx + 2], "exponent n");
            if (!is_int_like(cols[idx + 2]) || n > ULONG_MAX)
                throw std::runtime_error("invalid exponent n: " + cols[idx + 2]);
            task.n = static_cast<unsigned long>(n);
        }
        if (tail < end && !cols[tail].empty()) {
            task.b2_text = cols[tail];
            task.has_b2 = true;
            if (stage1)
                (void)ecm_config::unsigned_integer(task.b2_text, "B2");
            else
                (void)ecm_stage2::parse_bounds(task.b2_text, "B2");
        }
        if (tail + 1 < end && !cols[tail + 1].empty()) {
            task.has_skip = true;
            task.skip_curves = ecm_config::unsigned_integer(cols[tail + 1], "skip_curves");
        }
        const auto count = tail + 2 < end && !cols[tail + 2].empty() ?
            ecm_config::unsigned_integer(cols[tail + 2], "curves_to_run") : 0;
        if (count > UINT32_MAX || (stage1 && !count) ||
            (stage1 && !is_int_like(cols[tail + 2])))
            throw std::runtime_error("key=curves_to_run value='" + cols[tail + 2] +
                                     "'; expected integer " + (stage1 ? "[1,4294967295]" : "[0,4294967295]"));
        task.curves_to_run = static_cast<uint32_t>(count);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }

    return true;
}

bool ecm_parse_stage1_line(const std::string& line, EcmStage2Task& task, std::string& err) {
    return parse_save_line(line, "ECMSTAGE1=", task, err);
}

bool ecm_parse_stage2_line(const std::string& line, EcmStage2Task& task, std::string& err) {
    const auto text = ecm_queue::task_text(line);
    const bool partial = text.compare(0, ecm_queue::stage2_part_prefix.size(), ecm_queue::stage2_part_prefix) == 0;
    const auto prefix = partial ? ecm_queue::stage2_part_prefix : ecm_queue::stage2_from_save(text)
        ? ecm_queue::stage2_n_prefix : ecm_queue::stage2_prefix;
    if (!parse_save_line(line, prefix, task, err)) return false;
    if (partial && (!task.has_skip || !task.curves_to_run)) {
        err = "ECMSTAGE2PART requires an explicit nonempty curve range";
        return false;
    }
    task.partial = partial;
    return true;
}

std::string ecm_stage2_cofactor_line(const EcmStage2Task& task, const std::string& save,
                                    uint64_t skip, uint32_t curves, const std::vector<std::string>& factors) {
    std::string line = task.modulus_from_save ? "ECMSTAGE2N=" : "ECMSTAGE2=";
    if (!task.aid.empty()) line += task.aid + ',';
    if (!task.fft_hint.empty()) line += task.fft_hint + ',';
    if (!task.modulus_from_save)
        line += task.k + ',' + task.b + ',' + std::to_string(task.n) + ',' + task.c + ',';
    line += '"';
    for (const auto ch : save) {
        line += ch;
        if (ch == '"') line += ch;
    }
    line += "\"," + task.b2_text + ',' + std::to_string(skip) + ',' + std::to_string(curves) + ",project=cofactor";
    std::string known;
    for (const auto* group : {&task.factors, &factors})
        for (const auto& factor : *group) {
            if (!known.empty()) known += ',';
            known += factor;
        }
    if (!known.empty()) line += ",\"" + known + '"';
    return line;
}

std::string ecm_stage2_part_line(const std::string& line) {
    EcmStage2Task assignment;
    std::string error;
    if (!ecm_parse_stage2_line(line, assignment, error)) throw std::runtime_error(error);
    if (assignment.partial || !assignment.handoff_group.empty() || assignment.modulus_from_save ||
        !assignment.has_skip || !assignment.curves_to_run)
        throw std::runtime_error("invalid source assignment for Stage2 handoff");
    auto out = assignment.raw_line;
    out.replace(0, ecm_queue::stage2_prefix.size(), ecm_queue::stage2_part_prefix);
    return out;
}

bool ecm_rewrite_stage2_range(const std::string& line, uint64_t skip, uint32_t count,
                              std::string& rewritten, std::string& err) {
    EcmStage2Task task;
    const bool stage1 = line.compare(0, 10, "ECMSTAGE1=") == 0;
    if (!(stage1 ? ecm_parse_stage1_line(line, task, err) : ecm_parse_stage2_line(line, task, err)))
        return false;
    const auto begin = line.find('=') + 1;
    std::vector<bool> quotes;
    const auto fields = split_csv(line.substr(begin), &quotes);
    const size_t save = save_column(fields, quotes, task.modulus_from_save);
    // Preserve every unmodified CSV token, including quoting and whitespace.
    std::vector<std::pair<size_t, size_t>> spans;
    size_t start = begin;
    bool quoted = false;
    for (size_t i = begin; i <= line.size(); ++i) {
        if (i < line.size() && line[i] == '"') {
            if (quoted && i + 1 < line.size() && line[i + 1] == '"') {
                ++i;
                continue;
            }
            quoted = !quoted;
            continue;
        }
        if (i != line.size() && (quoted || line[i] != ','))
            continue;
        spans.push_back({start, i});
        start = i + 1;
    }
    const bool factors = spans.size() > save + 1 && quotes.back() &&
                         (!stage1 || spans.size() == save + 5);
    const auto end = spans.size() - size_t(factors) - size_t(!task.handoff_group.empty()) - size_t(task.project_cofactor);
    if (end <= save + 3) {
        const auto suffix = end < spans.size() ? spans[end].first - 1 : line.size();
        const bool has_b2_field = end > save + 1;
        rewritten = line.substr(0, spans[save + size_t(has_b2_field)].second);
        if (!has_b2_field)
            rewritten += ',';
        rewritten += ',' + std::to_string(skip) + ',' + std::to_string(count) + line.substr(suffix);
        return true;
    }
    const auto s = spans[save + 2], c = spans[save + 3];
    rewritten = line.substr(0, s.first) + std::to_string(skip) +
                line.substr(s.second, c.first - s.second) + std::to_string(count) +
                line.substr(c.second);
    return true;
}

bool ecm_parse_ecm2_line(const std::string& line, Ecm2Task& task, std::string& err) {
    std::string s = line;
    strip_bom(s);
    trim(s);
    task = Ecm2Task{};
    task.raw_line = s;
    if (!csv_quotes_valid(s)) {
        err = "key=CSV value='" + s + "'; expected a closing double quote";
        return false;
    }

    // Prime95 将 ECM= 与 ECM2= 视为等价 (commonc.c:2934)。
    // 格式:
    // [<AID>,|N/A,|<nul>][FFT2=<fftl>,|<nul>]<k>,<b>,<n>,<c>,<B1>[,<B2>][,<curves>][,<sigma>][,"factors"]
    std::string body;
    if (s.size() > 5 && s.compare(0, 5, "ECM2=") == 0) {
        body = s.substr(5);
    } else if (s.size() > 4 && s.compare(0, 4, "ECM=") == 0) {
        body = s.substr(4);
    } else {
        err = "line does not start with ECM= or ECM2=";
        return false;
    }

    // 分离 quoted known-factors 尾字段 (ECM= 里唯一带引号的字段)。
    std::string unquoted = body;
    std::string factors_raw;
    {
        const std::size_t q0 = body.find('"');
        if (q0 != std::string::npos) {
            unquoted = body.substr(0, q0);
            const std::size_t q1 = body.rfind('"');
            if (q1 != std::string::npos && q1 > q0) {
                factors_raw = body.substr(q0 + 1, q1 - q0 - 1);
                if (!ecm_config::trim(body.substr(q1 + 1)).empty()) {
                    err = "key=known-factors; expected end of task after closing quote";
                    return false;
                }
            }
        }
    }

    const std::vector<std::string> cols = split_csv(unquoted);
    if (cols.empty() || (cols.size() == 1 && cols[0].empty())) {
        err = "no fields after ECM=/ECM2=";
        return false;
    }

    std::size_t idx = 0;

    // A 32-digit assignment ID is distinct from k. An FFT hint is never an ID.
    if ((!is_int_like(cols[idx]) || assignment_id(cols[idx])) && !ecm_queue::fft_field(cols[idx])) {
        if (!no_assignment_id(cols[idx]))
            task.aid = cols[idx];
        ++idx;
    }
    if (idx < cols.size() && ecm_queue::fft_field(cols[idx])) {
        task.fft_hint = cols[idx];
        if (!ecm_queue::valid_fft_field(task.fft_hint)) { err = "empty FFT field"; return false; }
        task.fft2 = task.fft_hint.substr(task.fft_hint.find('=') + 1);
        ++idx;
    }

    // Required: k, b, n, c, B1.
    if (cols.size() < idx + 5) {
        err = "not enough fields (need k,b,n,c,B1)";
        return false;
    }
    task.k = cols[idx];
    task.b = cols[idx + 1];
    task.c = cols[idx + 3];

    { // n (exponent)
        const std::string& nstr = cols[idx + 2];
        if (!is_int_like(nstr) || nstr.empty() || nstr[0] == '-') {
            err = "invalid exponent n: '" + nstr + "'";
            return false;
        }
        char* end = nullptr;
        errno = 0;
        const unsigned long v = std::strtoul(nstr.c_str(), &end, 10);
        if (errno == ERANGE || end == nstr.c_str() || *end != '\0') {
            err = "invalid exponent n: '" + nstr + "'";
            return false;
        }
        task.n = v;
    }
    { // B1 (required)
        const std::string& b1str = cols[idx + 4];
        char* end = nullptr;
        const double v = std::strtod(b1str.c_str(), &end);
        if (end == b1str.c_str() || *end != '\0' || !std::isfinite(v) || !(v > 0.0)) {
            err = "key=B1 value='" + b1str + "'; expected finite positive bound";
            return false;
        }
        task.B1 = v;
    }

    // Optional positional fields (匹配 Prime95): B2 (默认 0), curves_to_run (默认 100), sigma,
    // factors。
    std::size_t p = idx + 5;
    task.B2 = 0.0;
    if (cols.size() > p) {
        const std::string& b2str = cols[p];
        if (!b2str.empty()) {
            char* end = nullptr;
            const double v = std::strtod(b2str.c_str(), &end);
            if (end != b2str.c_str() && *end == '\0' && std::isfinite(v) && v >= 0.0) {
                task.B2 = v;
                task.has_b2 = true;
                task.b2_text = b2str;
            } else {
                err = "key=B2 value='" + b2str + "'; expected finite nonnegative bound";
                return false;
            }
        }
        ++p;
    }
    // Omitted fields remain absent; io/normalize supplies Prime95's defaults.
    if (cols.size() > p) {
        const std::string& cstr = cols[p];
        if (!cstr.empty()) {
            char* end = nullptr;
            errno = 0;
            const unsigned long v = std::strtoul(cstr.c_str(), &end, 10);
            if (is_int_like(cstr) && cstr[0] != '-' && errno != ERANGE && end != cstr.c_str() &&
                *end == '\0' && v > 0 && v <= 0xFFFFFFFFul) {
                task.curves_to_run = static_cast<uint32_t>(v);
                task.has_curves = true;
            } else {
                err = "key=curves_to_run value='" + cstr + "'; expected integer [1,4294967295]";
                return false;
            }
        }
        ++p;
    }
    if (cols.size() > p) {
        const std::string& sstr = cols[p];
        if (!sstr.empty()) {
            char* end = nullptr;
            errno = 0;
            const unsigned long long v = std::strtoull(sstr.c_str(), &end, 10);
            if (is_int_like(sstr) && sstr[0] != '-' && errno != ERANGE && end != sstr.c_str() &&
                *end == '\0') {
                task.has_sigma = v > 0;
                task.has_sigma_field = true;
                task.sigma = v;
            } else {
                err = "key=sigma value='" + sstr +
                      "'; expected integer [0,18446744073709551615], 0=unspecified";
                return false;
            }
        }
        ++p;
    }
    // known factors (来自 quoted 尾字段)
    for (size_t i = p; i < cols.size(); ++i)
        if (!cols[i].empty()) {
            err = "key=CSV value='" + cols[i] +
                  "'; unexpected field; expected quoted known factors or end of task";
            return false;
        }
    if (!factors_raw.empty()) {
        const std::vector<std::string> facs = split_csv(factors_raw);
        for (const std::string& f : facs) {
            if (!f.empty()) {
                task.factors.push_back(f);
            }
        }
    }
    return true;
}

bool ecm_extract_b1_from_save_name(const std::string& save_name, double* b1_out, std::string& err) {
    const std::string suffix = ".save";
    if (save_name.size() <= suffix.size() ||
        save_name.compare(save_name.size() - suffix.size(), suffix.size(), suffix) != 0) {
        err = "save_name does not end with .save: '" + save_name + "'";
        return false;
    }
    const std::string stem = save_name.substr(0, save_name.size() - suffix.size());
    const std::size_t us = stem.rfind('_');
    if (us == std::string::npos || us + 1 >= stem.size()) {
        err = "save_name has no '_<B1>' token: '" + save_name + "'";
        return false;
    }
    const std::string token = ecm_queue::save_b1_token(stem, us);
    char* end = nullptr;
    const double b1 = std::strtod(token.c_str(), &end);
    if (end == token.c_str() || *end != '\0' || !std::isfinite(b1) || b1 <= 0.0) {
        err = "cannot parse B1 from save_name token '" + token + "'";
        return false;
    }
    *b1_out = b1;
    return true;
}

// Shared N computation: N = (k*b^n + c) / (f1*f2*...), exact integer arithmetic.
static bool compute_n_from_fields(const std::string& k_str, const std::string& b_str,
                                  unsigned long n, const std::string& c_str,
                                  const std::vector<std::string>& factors, mpz_t N,
                                  std::string& err) {
    mpz_t k, b, c;
    mpz_init(k);
    mpz_init(b);
    mpz_init(c);

    bool ok = true;
    if (mpz_set_str(k, k_str.c_str(), 10) != 0) {
        err = "invalid k: '" + k_str + "'";
        ok = false;
    } else if (mpz_set_str(b, b_str.c_str(), 10) != 0) {
        err = "invalid b: '" + b_str + "'";
        ok = false;
    } else if (mpz_set_str(c, c_str.c_str(), 10) != 0) {
        err = "invalid c: '" + c_str + "'";
        ok = false;
    }

    mpz_t bn;
    mpz_init(bn);
    if (ok) {
        mpz_pow_ui(bn, b, n); // b^n
        mpz_mul(N, k, bn);    // k*b^n
        mpz_add(N, N, c);     // k*b^n + c
        if (mpz_sgn(N) <= 0) {
            err = "computed N is not positive";
            ok = false;
        }
    }

    if (ok) {
        mpz_t f;
        mpz_init(f);
        for (const std::string& fs : factors) {
            if (mpz_set_str(f, fs.c_str(), 10) != 0) {
                err = "invalid known factor: '" + fs + "'";
                ok = false;
                break;
            }
            if (mpz_sgn(f) <= 0) {
                err = "non-positive known factor: '" + fs + "'";
                ok = false;
                break;
            }
            if (!mpz_divisible_p(N, f)) {
                err = "known factor " + fs + " does not divide (k*b^n+c) exactly";
                ok = false;
                break;
            }
            mpz_divexact(N, N, f);
        }
        mpz_clear(f);
    }

    mpz_clear(bn);
    mpz_clear(k);
    mpz_clear(b);
    mpz_clear(c);
    return ok;
}

bool ecm_compute_stage2_n(const EcmStage2Task& task, mpz_t N, std::string& err) {
    if (task.modulus_from_save) {
        err = "ECMSTAGE2N reads N from the selected save records";
        return false;
    }
    return compute_n_from_fields(task.k, task.b, task.n, task.c, task.factors, N, err);
}

bool ecm_compute_ecm2_n(const Ecm2Task& task, mpz_t N, std::string& err) {
    return compute_n_from_fields(task.k, task.b, task.n, task.c, task.factors, N, err);
}

bool ecm_is_pm1_line(const std::string& line) {
    const auto s = ecm_queue::task_text(line);
    return ecm_config::lower(s.substr(0, 8)) == "pminus1=";
}

bool ecm_compute_pm1_target(const Pm1Task& task, mpz_t target, std::string& err) {
    if (!compute_n_from_fields("1", "2", task.p, "-1", task.factors, target, err))
        return false;
    if (mpz_cmp_ui(target, 1) <= 0) {
        err = "Pminus1 known factors leave no cofactor";
        return false;
    }
    return true;
}

bool ecm_queue_prpcf(const std::string& path, const std::string& finished, int worker,
                     uint64_t p, const std::vector<std::string>& known,
                     const std::vector<std::string>& found, std::string& error) {
    if (found.empty() || p<3 || !(p&1) || p>ecm_stage1::prpll_max_exponent) return true;
    for (unsigned i=3; i<=p/i; i+=2) if (p%i==0) return true;
    struct Number {
        mpz_t v;
        Number() { mpz_init(v); }
        ~Number() { mpz_clear(v); }
    } remaining, divisor;
    mpz_setbit(remaining.v, static_cast<unsigned>(p));
    mpz_sub_ui(remaining.v, remaining.v, 1);
    std::string list;
    auto consume = [&](const std::string& factor) {
        if (factor.empty() || factor.front()=='0' || factor.find_first_not_of("0123456789")!=factor.npos ||
            mpz_set_str(divisor.v, factor.c_str(), 10) || mpz_cmp_ui(divisor.v,1)<=0 ||
            !mpz_divisible_p(remaining.v, divisor.v)) return false;
        mpz_divexact(remaining.v, remaining.v, divisor.v);
        if (!list.empty()) list+=',';
        list+=factor;
        return true;
    };
    for (const auto& f : known) if (!consume(f)) return true;
    bool added=false;
    for (const auto& f : found) if (consume(f)) added=true;
    if (!added || mpz_cmp_ui(remaining.v,1)<=0) return true;
    const auto row = "PRP=N/A,1,2," + std::to_string(p) + ",-1,99,0,3,5,\"" + list + "\"";
    return ecm_worktodo_append_unique(path,finished,worker,row,error);
}

bool ecm_parse_pm1_line(const std::string& line, Pm1Task& task, std::string& err) {
    task = {};
    err.clear();
    try {
        task.raw_line = ecm_queue::task_text(line);
        if (!ecm_is_pm1_line(task.raw_line) || task.raw_line.find_first_of("\r\n") != line.npos)
            throw std::runtime_error("expected a single Pminus1= assignment");
        auto row = ecm_pm1::parse(task.raw_line);
        task.p = ecm_pm1::local_exponent(row);
        if (assignment_id(row.aid)) task.aid = row.aid;
        task.factors = std::move(row.factors);
        task.b1 = ecm_config::unsigned_integer(row.b1, "Pminus1 B1");
        task.b2 = ecm_config::unsigned_integer(row.b2, "Pminus1 B2");
        task.b2_start = row.start.empty() ? 0 : ecm_config::unsigned_integer(row.start, "Pminus1 B2_start");
        task.b2_begin = row.b2_begin;
        task.b2_end = row.b2_begin + row.b2.size();
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

uint64_t pm1_effective_b2(const Pm1Task& task, uint64_t ratio) {
    if (task.b2 || !ratio) return task.b2;
    if (task.b1 > UINT64_MAX / ratio)
        throw std::overflow_error("Pminus1 B1 times b2_ratio exceeds uint64 range");
    return task.b1 * ratio;
}

std::string pm1_handoff_line(const Pm1Task& task, uint64_t resolved_b2) {
    if (task.b2 == resolved_b2) return task.raw_line;
    auto line = task.raw_line;
    line.replace(task.b2_begin, task.b2_end - task.b2_begin, std::to_string(resolved_b2));
    return line;
}

int ecm_worktodo_parse_worker_header(const std::string& line, bool* is_bracket_line) {
    return ecm_config::worker_header(line, is_bracket_line);
}

namespace {

using ecm_queue::classify_line;
using ecm_queue::LineKind;
using ecm_queue::worker_matches;

// Preserve the legacy bool-returning queue interface; the platform gate is
// shared with GUI editing, including the complete read-modify-write lifetime.
struct QueueEditLock {
    std::unique_ptr<ecm_io::FileLock> lock;
    std::string error;
    explicit QueueEditLock(const std::string& path) {
        try {
            lock = std::make_unique<ecm_io::FileLock>(path, ecm_io::FileLockDomain::QueueEdit);
        } catch (const std::exception& failure) {
            error = failure.what();
            std::fprintf(stderr, "ERROR: %s\n", error.c_str());
        }
    }
    bool valid() const { return bool(lock); }
};

} // namespace

bool ecm_worktodo_first_line(const std::string& path, std::string& line) {
    return ecm_worktodo_first_line(path, 1, line);
}

bool ecm_worktodo_first_line(const std::string& path, int worker, std::string& line) {
    std::string err;
    return ecm_worktodo_read_first_line(path, worker, line, err) == WorktodoReadResult::Task;
}

WorktodoStage ecm_worktodo_stage(const std::string& line) {
    return ecm_queue::task_stage(ecm_queue::task_text(line));
}

WorktodoReadResult ecm_worktodo_read_next_line(const std::string& path, int worker,
                                               WorktodoSelection selection, WorktodoStage consumer,
                                               std::string& line, std::string& err,
                                               size_t* source_line,
                                               bool allow_pm1_stage2) {
    line.clear();
    err.clear();
    std::ifstream in(std::filesystem::u8path(path));
    if (!in.is_open()) {
        err = "cannot read worktodo: " + path;
        return WorktodoReadResult::Error;
    }
    const auto result = ecm_queue::read_next_task(in, worker, selection, consumer, line, source_line, allow_pm1_stage2);
    if (result == WorktodoReadResult::Error)
        err = "worktodo read failed: " + path;
    return result;
}

WorktodoReadResult ecm_worktodo_read_first_line(const std::string& path, int worker,
                                                std::string& line, std::string& err) {
    return ecm_worktodo_read_next_line(path, worker, {}, WorktodoStage::Any, line, err);
}

bool ecm_worktodo_stage1_lines(const std::string& path, int worker, std::vector<std::string>& lines,
                               std::string& err) {
    std::ifstream in(std::filesystem::u8path(path));
    if (!in) {
        err = "cannot read worktodo: " + path;
        return false;
    }
    lines.clear();
    std::string raw;
    int section = 1;
    while (std::getline(in, raw))
        if (classify_line(raw, &section, nullptr) == LineKind::Task &&
            worker_matches(section, worker)) {
            strip_bom(raw);
            trim(raw);
            if (starts_with(raw, "ECMSTAGE1="))
                lines.push_back(raw);
        }
    if (in.bad()) {
        err = "incomplete worktodo read: " + path;
        return false;
    }
    return true;
}

bool ecm_worktodo_advance(const std::string& path, const std::string& first_line,
                          WorktodoAction action) {
    return ecm_worktodo_advance(path, 1, first_line, action);
}

static void append_to_worker(std::vector<std::string>& lines, int worker, const std::string& line) {
    // The unlabelled prefix belongs to worker 1. Insert before the separator
    // of the last matching section, including an empty section.
    int section = 1;
    size_t insertion = worker == 1 ? 0 : std::string::npos;
    bool labelled = false, after_header = false;
    std::vector<std::string> ordered;
    ordered.reserve(lines.size() + 3);
    const bool bom = !lines.empty() && lines.front().compare(0, 3, "\xef\xbb\xbf") == 0;
    if (bom) lines.front().erase(0, 3);
    for (auto& raw : lines) {
        const bool blank = raw.find_first_not_of(" \t\r") == std::string::npos;
        if (after_header && blank) continue;
        const auto kind = classify_line(raw, &section, nullptr);
        after_header = kind == LineKind::Header;
        if (after_header && labelled) {
            while (!ordered.empty() && ordered.back().find_first_not_of(" \t\r") == std::string::npos)
                ordered.pop_back();
            ordered.emplace_back();
        }
        labelled |= after_header || kind == LineKind::Task;
        ordered.push_back(std::move(raw));
        if (section == worker && !blank) insertion = ordered.size();
    }
    if (insertion == std::string::npos) {
        while (!ordered.empty() && ordered.back().find_first_not_of(" \t\r") == std::string::npos)
            ordered.pop_back();
        if (!ordered.empty()) ordered.emplace_back();
        ordered.push_back("[Worker #" + std::to_string(worker) + "]");
        insertion = ordered.size();
    }
    if (insertion < ordered.size() &&
        classify_line(ordered[insertion], nullptr, nullptr) == LineKind::Header)
        ordered.insert(ordered.begin() + insertion, "");
    ordered.insert(ordered.begin() + insertion, line);
    if (bom) ordered.front().insert(0, "\xef\xbb\xbf");
    lines.swap(ordered);
}

bool ecm_worktodo_move_stage2_locked(const std::string& path, const std::string& snapshot,
                                    int from, int to, const std::string& task) {
    if (from == to || from < 1 || to < 1 || ecm_queue::task_stage(task) != WorktodoStage::Stage2)
        return false;
    const auto file = std::filesystem::u8path(path);
    const std::string nl = snapshot.find("\r\n") == std::string::npos ? "\n" : "\r\n";
    const size_t start = snapshot.compare(0, 3, "\xef\xbb\xbf") == 0 ? 3 : 0;
    size_t first = std::string::npos, last = 0, insert = start, count = 0;
    bool found = to == 1;
    int section = 1;
    std::string row;
    for (size_t pos = start; pos < snapshot.size();) {
        const auto end = snapshot.find('\n', pos);
        const auto next = end == std::string::npos ? snapshot.size() : end + 1;
        auto raw = snapshot.substr(pos, end - pos);
        if (!raw.empty() && raw.back() == '\r') raw.pop_back();
        const auto kind = classify_line(raw, &section, nullptr);
        const auto text = ecm_queue::task_text(raw);
        if (section == to && !text.empty()) {
            found = true;
            insert = next;
        }
        if (kind == LineKind::Task && ecm_queue::task_stage(text) == WorktodoStage::Stage2) {
            if (section == to) return false;
            if (section == from) ++count;
            if (text == task) {
                if (section != from || first != std::string::npos) return false;
                first = pos;
                last = next;
                row = std::move(raw);
            }
        }
        pos = next;
    }
    if (first == std::string::npos || count < 2) return false;
    auto after = snapshot;
    after.erase(first, last - first);
    if (insert >= last) insert -= last - first;
    if (!found) {
        if (!after.empty() && after.back() != '\n') after += nl;
        if (after.size() < 2 * nl.size() || after.substr(after.size() - 2 * nl.size()) != nl + nl)
            after += nl;
        after += "[Worker #" + std::to_string(to) + "]" + nl;
        insert = after.size();
    }
    if (insert > start && after[insert - 1] != '\n') row = nl + row;
    row += nl;
    if (insert < after.size() && after[insert] != '\n' && after[insert] != '\r') row += nl;
    after.insert(insert, row);
    if (ecm_io::read_file(file) != snapshot) return false;
    ecm_io::write_atomic(file, after);
    return true;
}

static bool advance_locked(const std::string& path, int worker, const std::string& first_line,
                          WorktodoAction action, const std::string& replacement,
                          const std::string& receipt, const std::string& receipt_payload) {
    if ((action == WorktodoAction::Replace || action == WorktodoAction::AppendToWorker) &&
        (replacement.empty() || replacement.find_first_of("\r\n") != std::string::npos))
        return false;
    std::string before;
    try {
        before = ecm_io::read_file(std::filesystem::u8path(path));
    } catch (...) {
        return false;
    }
    std::istringstream in(before);
    std::vector<std::string> lines;
    std::string l;
    while (std::getline(in, l)) {
        if (!l.empty() && l.back() == '\r')
            l.pop_back();
        lines.push_back(l);
    }
    int section = 1;
    bool found = false;
    for (std::size_t i = 0; i < lines.size(); ++i) {
        const LineKind kind = classify_line(lines[i], &section, nullptr);
        if (kind != LineKind::Task) {
            continue; // headers/comments stay untouched
        }
        if (!worker_matches(section, worker)) {
            continue; // another worker's line
        }
        // The selected task can follow another stage when queue priority is set.
        // Match its exact line in this worker section before changing it.
        std::string current = lines[i], expected = first_line;
        strip_bom(current);
        strip_bom(expected);
        trim(current);
        trim(expected);
        if (current != expected)
            continue;
        if (action == WorktodoAction::Remove || action == WorktodoAction::AppendToWorker) {
            lines.erase(lines.begin() + static_cast<std::vector<std::string>::difference_type>(i));
            if (action == WorktodoAction::AppendToWorker)
                append_to_worker(lines, section, replacement);
        } else if (action == WorktodoAction::MarkError) {
            std::string t = lines[i];
            strip_bom(t);
            trim(t);
            lines[i] = "# ERROR " + t;
        } else {
            lines[i] = replacement;
        }
        found = true;
        break;
    }
    if (!found) {
        return false;
    }

    std::string after;
    const auto eol = before.find("\r\n") == before.npos ? "\n" : "\r\n";
    for (const auto& ln : lines)
        after += ln + eol;
    if (action == WorktodoAction::AppendToWorker && receipt.empty() && after == before)
        return true;
    try {
        if (!receipt.empty())
            ecm_io::write_atomic(std::filesystem::u8path(receipt),
                                 receipt_payload + "\nECM-ADVANCE\n" +
                                     std::to_string(ecm_io::fingerprint(before)) + " " +
                                     std::to_string(ecm_io::fingerprint(after)) + "\n");
        ecm_io::write_atomic(std::filesystem::u8path(path), after);
        return true;
    } catch (...) {
        return false;
    }
}

bool ecm_worktodo_advance(const std::string& path, int worker, const std::string& ticket,
                          WorktodoAction action, const std::string& replacement,
                          const std::string& receipt, const std::string& payload) {
    QueueEditLock lock(path);
    return lock.valid() && advance_locked(path, worker, ticket, action, replacement, receipt, payload);
}

bool ecm_worktodo_list_workers(const std::string& path, std::vector<uint32_t>& workers,
                               std::string& err) {
    err.clear();
    workers.clear();
    std::ifstream in(std::filesystem::u8path(path));
    if (!in.is_open()) {
        err = "cannot open " + path;
        return false;
    }
    int section = 1;
    std::vector<uint32_t> seen;
    std::string l;
    while (std::getline(in, l)) {
        const LineKind kind = classify_line(l, &section, nullptr);
        if (kind != LineKind::Task) {
            continue;
        }
        const uint32_t w = static_cast<uint32_t>(section);
        if (std::find(seen.begin(), seen.end(), w) == seen.end()) {
            seen.push_back(w);
        }
    }
    if (in.bad()) {
        err = "worktodo read failed: " + path;
        return false;
    }
    std::sort(seen.begin(), seen.end());
    workers = seen;
    return true;
}

bool ecm_worktodo_worker_loads(const std::string& path, std::map<int, size_t>& loads,
                               std::string& err) {
    loads.clear();
    err.clear();
    std::error_code ec;
    if (!std::filesystem::exists(std::filesystem::u8path(path), ec)) {
        if (ec)
            err = "cannot inspect destination queue: " + ec.message();
        return !ec;
    }
    std::ifstream in(std::filesystem::u8path(path), std::ios::binary);
    if (!in) {
        err = "cannot read destination queue: " + path;
        return false;
    }
    std::string raw;
    int section = 1;
    while (std::getline(in, raw)) {
        const auto kind = classify_line(raw, &section, nullptr);
        if (kind == LineKind::Header)
            loads.emplace(section, 0);
        else if (kind == LineKind::Task && ecm_worktodo_stage(raw) != WorktodoStage::Any)
            ++loads[section];
    }
    if (in.bad()) {
        err = "cannot finish reading destination queue: " + path;
        return false;
    }
    return true;
}

bool ecm_append_text_line(const std::string& path, const std::string& line) {
    std::ofstream out(std::filesystem::u8path(path), std::ios::out | std::ios::app);
    if (!out.is_open()) {
        return false;
    }
    out << line << "\n";
    return !out.fail();
}

bool ecm_worktodo_append_unique(const std::string& path, const std::string& finished, int worker,
                                const std::string& line, std::string& err) {
    err.clear();
    if (worker < 1 || worker > 1000000 || line.empty() ||
        line.find_first_of("\r\n") != std::string::npos) {
        err = "invalid Stage2 transfer worker or line";
        return false;
    }
    std::error_code ec;
    const auto file = std::filesystem::u8path(path);
    const auto parent = file.parent_path();
    if (!parent.empty())
        std::filesystem::create_directories(parent, ec);
    if (ec) {
        err = "cannot create Stage2 queue directory: " + ec.message();
        return false;
    }
    QueueEditLock lock(path);
    if (!lock.valid()) {
        err = lock.error;
        return false;
    }

    bool crlf = false;
    auto read_lines = [&](const std::filesystem::path& name, std::vector<std::string>& lines) -> bool {
        ec.clear();
        const bool exists = std::filesystem::exists(name, ec);
        if (ec)
            return false;
        if (!exists)
            return true;
        std::ifstream in(name, std::ios::binary);
        if (!in)
            return false;
        std::string raw;
        while (std::getline(in, raw)) {
            if (!raw.empty() && raw.back() == '\r') {
                if (name == file && lines.empty()) crlf = true;
                raw.pop_back();
            }
            lines.push_back(raw);
        }
        return !in.bad();
    };
    std::vector<std::string> lines, done;
    if (!read_lines(file, lines)) {
        err = "cannot read Stage2 queue";
        return false;
    }
    try {
        if (!finished.empty()) {
            const auto finished_path = std::filesystem::u8path(finished);
            if (ecm_io::same_file_resource(file, finished_path)) {
                err = "Stage2 queue and finished record must use distinct paths";
                return false;
            }
            if (finished_path.has_parent_path())
                std::filesystem::create_directories(finished_path.parent_path());
            const ecm_io::FileLock finished_lock(finished, ecm_io::FileLockDomain::QueueEdit);
            if (!read_lines(finished_path, done)) {
                err = "cannot read Stage2 finished record";
                return false;
            }
        }
    } catch (const std::exception& failure) {
        err = failure.what();
        return false;
    }
    auto same = [&](const std::string& raw) {
        std::string value = raw;
        strip_bom(value);
        trim(value);
        return value == line;
    };
    auto same_done = [&](const std::string& raw) {
        if (same(raw))
            return true;
        std::string value = raw;
        strip_bom(value);
        trim(value);
        if (ecm_prpcf::is_assignment(line) && value.rfind(line+" # PRP ",0)==0) return true;
        return value == "# " + line; // Stage2 invalid-input receipt
    };
    if (std::any_of(lines.begin(), lines.end(), same) ||
        std::any_of(done.begin(), done.end(), same_done))
        return true;

    // Repeated headers without a worker transition do not start a new queue.
    // Preserve explicit boundaries around foreign bracket lines and all tasks,
    // comments and blanks; only redundant worker labels are removed.
    std::vector<std::string> compact;
    compact.reserve(lines.size());
    int section = 1;
    bool explicit_header = false;
    for (auto& raw : lines) {
        const int previous = section;
        const auto kind = classify_line(raw, &section, nullptr);
        if (kind == LineKind::Header) {
            if (explicit_header && section == previous)
                continue;
            explicit_header = true;
        } else if (kind == LineKind::ForeignBracket) {
            explicit_header = false;
        }
        compact.push_back(std::move(raw));
    }
    lines = std::move(compact);

    append_to_worker(lines, worker, line);
    std::string bytes;
    for (const auto& raw : lines)
        bytes += raw + (crlf ? "\r\n" : "\n");
    try {
        ecm_io::write_atomic(file, bytes, ".transfer.tmp");
    } catch (const std::exception& failure) {
        err = failure.what();
        return false;
    }
    return true;
}

// Caller holds the writer lock for this file.
static void append_unique_locked(const std::filesystem::path& file, const std::string& line) {
    auto bytes = std::filesystem::exists(file) ? ecm_io::read_file(file) : std::string{};
    std::istringstream in(bytes);
    std::string old;
    while (std::getline(in, old)) {
        if (!old.empty() && old.back() == '\r')
            old.pop_back();
        if (old == line)
            return;
    }
    if (!bytes.empty() && bytes.back() != '\n')
        bytes += '\n';
    ecm_io::write_atomic(file, bytes + line + "\n");
}

bool ecm_append_text_line_unique(const std::string& path, const std::string& line) {
    try {
        const auto file = std::filesystem::u8path(path);
        if (!file.parent_path().empty())
            std::filesystem::create_directories(file.parent_path());
        QueueEditLock lock(path);
        if (!lock.valid())
            return false;
        append_unique_locked(file, line);
        return true;
    } catch (...) {
        return false;
    }
}

static bool valid_prp_delivery(const CompletedWorktodo& c) {
    return ecm_prpcf::is_assignment(c.ticket) && !c.prp_submission.empty() &&
           std::filesystem::u8path(c.prp_submission).is_absolute() &&
           !c.prp_json.empty() && c.prp_json.front() == '{' && c.prp_json.back() == '}' &&
           c.prp_json.find_first_of("\r\n") == std::string::npos &&
           c.pm1_add_file.empty() && c.replacement.empty() && c.checkpoint.empty() && !c.append_replacement;
}

bool ecm_worktodo_store_completion(const std::string& receipt, const CompletedWorktodo& c,
                                   std::string& err) {
    try {
        std::ostringstream out;
        const bool pm1 = !c.pm1_add_file.empty();
        if (pm1 != !c.pm1_line.empty() || pm1 != !c.pm1_save_path.empty() ||
            (pm1 && (!ecm_is_pm1_line(c.pm1_line) ||
            c.pm1_line.find_first_of("\r\n") != std::string::npos || !c.replacement.empty())))
            throw std::runtime_error("invalid Pminus1 delivery in Stage1 completion");
        const bool prp = !c.prp_submission.empty() || !c.prp_json.empty();
        if (prp && !valid_prp_delivery(c))
            throw std::runtime_error("invalid PRP delivery in Stage1 completion");
        out << (prp ? "ECM-STAGE1-COMPLETED 4\n" : pm1 ? "ECM-STAGE1-COMPLETED 3\n" :
                c.append_replacement ? "ECM-STAGE1-COMPLETED 2\n" : "ECM-STAGE1-COMPLETED 1\n")
            << std::quoted(c.ticket) << '\n'
            << std::quoted(c.record) << '\n'
            << std::quoted(c.replacement) << '\n'
            << std::quoted(c.finished) << '\n'
            << std::quoted(c.checkpoint) << '\n';
        if (prp)
            out << std::quoted(c.prp_submission) << '\n' << std::quoted(c.prp_json) << '\n';
        if (pm1)
            out << std::quoted(std::filesystem::absolute(std::filesystem::u8path(c.pm1_add_file)).u8string())
                << '\n' << std::quoted(c.pm1_line) << '\n'
                << std::quoted(std::filesystem::absolute(std::filesystem::u8path(c.pm1_save_path)).u8string())
                << '\n' << c.pm1_save_hash << '\n';
        if (std::filesystem::exists(std::filesystem::u8path(receipt)))
            throw std::runtime_error("previous Stage1 completion has not been acknowledged");
        ecm_io::write_atomic(std::filesystem::u8path(receipt), out.str());
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

static constexpr std::string_view pm1_legacy_prepared = "\nPM1-PREPARED\n";
static constexpr std::string_view pm1_published = "\nPM1-PUBLISHED\n";

// Legacy receipts used a per-task staging file. A prepared receipt whose
// staging file is absent was already delivered by the old rename protocol.
static std::filesystem::path pm1_legacy_staging_path(const CompletedWorktodo& c,
                                                    const std::string& receipt) {
    auto staged = std::filesystem::u8path(c.pm1_add_file);
    staged += ".pm1-" + std::to_string(ecm_io::fingerprint(
        ecm_io::file_identity(std::filesystem::u8path(receipt)))) + ".ready";
    return staged;
}

static void publish_pm1_completion(const CompletedWorktodo& c, const std::string& receipt,
                                   std::string& payload, const std::filesystem::path& legacy) {
    if (!legacy.empty() && !std::filesystem::exists(legacy))
        return;
    const auto target = std::filesystem::u8path(c.pm1_add_file);
    if (payload.find(pm1_published) == payload.npos) {
        std::filesystem::create_directories(target.parent_path());
        ecm_io::FileLock writer(target.u8string());
        // Publish only while the verified Stage1 endpoint is still installed.
        ecm_io::FileLock save_writer(c.pm1_save_path);
        const auto save = std::filesystem::u8path(c.pm1_save_path);
        // A native DONE endpoint may carry Prime95's optional JSON trailer.
        constexpr uint64_t max_bytes = (ecm_stage1::prpll_max_exponent + 7) / 8 + (1u << 20) + 128;
        if (!std::filesystem::is_regular_file(save) || std::filesystem::file_size(save) > max_bytes ||
            ecm_io::fingerprint(ecm_io::read_file(save)) != c.pm1_save_hash)
            throw std::runtime_error("Pminus1 Stage1 save missing or changed before delivery: " +
                                     c.pm1_save_path);
        append_unique_locked(target, c.pm1_line);
        payload += pm1_published;
        ecm_io::write_atomic(std::filesystem::u8path(receipt), payload);
    }
    if (!legacy.empty()) std::filesystem::remove(legacy);
}

// An unchanged ticket in its original section still consumes exactly one row.
// For edits, search the shared queue under the same lock used for advancement.
struct Pm1Match {
    int worker = 0;
    size_t line = 0;
    Pm1Task task;
    std::string location() const {
        return "Worker #" + std::to_string(worker) + " line " + std::to_string(line);
    }
};

static Pm1Match find_pm1_ticket(const std::string& queue, int worker, const Pm1Task& old) {
    std::istringstream input(ecm_io::read_file(std::filesystem::u8path(queue)));
    const auto exponent = std::to_string(old.p);
    std::string raw, conflict;
    int section = 1, best = 0;
    size_t number = 0;
    Pm1Match match;
    while (std::getline(input, raw)) {
        ++number;
        if (classify_line(raw, &section, nullptr) != LineKind::Task ||
            raw.find(exponent) == raw.npos || !ecm_is_pm1_line(raw)) continue;
        const auto line = ecm_queue::task_text(raw);
        if (line == old.raw_line && worker_matches(section, worker)) return {section, number, old};
        Pm1Match candidate{section, number, {}};
        std::string error;
        if (!ecm_parse_pm1_line(line, candidate.task, error)) {
            // A malformed edit of this exponent is not a deletion. Ignore unrelated bad rows.
            const auto fields = split_csv(line.substr(8));
            for (size_t i = 0; i <= 2 && i + 2 < fields.size(); ++i) {
                const auto& n = fields[i+2];
                const auto first = n.find_first_not_of('0');
                if (fields[i] == "1" && fields[i+1] == "2" && first != n.npos &&
                    n.compare(first, n.npos, exponent) == 0) {
                    if (best < 3) conflict = candidate.location() + ": " + error;
                    break;
                }
            }
            continue;
        }
        const auto& task = candidate.task;
        if (task.p != old.p) continue;
        const int rank = line == old.raw_line ? 3 :
            !old.aid.empty() && ecm_config::lower(task.aid) == ecm_config::lower(old.aid) ? 2 : 1;
        if (rank < best) continue;
        if (rank == best) {
            conflict = "ambiguous assignments at " + match.location() + " and " + candidate.location() +
                       "; keep one matching row";
            continue;
        }
        if (rank > 1) conflict.clear();
        best = rank;
        match = std::move(candidate);
    }
    if (input.bad()) throw std::runtime_error("cannot read worktodo: " + queue);
    if (!conflict.empty()) throw std::runtime_error(conflict);
    return match;
}

static constexpr std::string_view pm1_binding = "\nPM1-QUEUE\n";
static constexpr std::string_view pm1_removed = "\nPM1-REMOVED\n";

// Preserve the original finished record and save destination. Only the live
// ticket and unpublished handoff follow an edit. Freeze both with the receipt
// so a retry after publication can never send a second variant.
static void reconcile_pm1(CompletedWorktodo& c, Pm1Task& old, const std::string& queue, int& worker,
                          uint64_t ratio, bool published, bool advancing, std::string& payload) {
    std::string error;
    const auto binding = payload.rfind(pm1_binding);
    if (binding != payload.npos) {
        const auto exponent = old.p;
        const auto b1 = old.b1;
        std::istringstream saved(payload.substr(binding + pm1_binding.size()));
        if ((!published && !advancing) ||
            !(saved >> worker >> std::quoted(c.ticket) >> std::quoted(c.pm1_line)) || worker <= 0 ||
            !ecm_parse_pm1_line(c.ticket, old, error) || old.p != exponent || old.b1 != b1)
            throw std::runtime_error("invalid Pminus1 queue binding");
    }
    if (advancing) return; // The before/after fingerprints already selected the exact edit.
    const auto prefix = "P-1 M" + std::to_string(old.p) + " Worker #" + std::to_string(worker);
    if (payload.find(pm1_removed) != payload.npos) {
        c.pm1_removed = true;
        return;
    }
    const auto match = find_pm1_ticket(queue, worker, old);
    if (!match.worker) {
        c.pm1_removed = true;
        c.pm1_notice = prefix + ": removed from worktodo; finished record and save retained, " +
                       (published ? "already delivered" : "no handoff");
        return;
    }
    const auto& task = match.task;
    if (task.raw_line == c.ticket && match.worker == worker) return;
    auto notice = match.location();
    if (old.b2 != task.b2)
        notice += " B2=" + std::to_string(old.b2) + " -> " + std::to_string(task.b2);
    if (old.aid != task.aid) notice += " AID changed";
    if (published && task.raw_line != c.ticket)
        throw std::runtime_error(notice + ": handoff already published; restore the delivered row before retrying");
    if (old.factors != task.factors) {
        mpz_t target;
        mpz_init(target);
        const bool valid = ecm_compute_pm1_target(task, target, error);
        mpz_clear(target);
        if (!valid) throw std::runtime_error(notice + ": invalid known factors: " + error);
        notice += " known factors verified";
    }
    if (task.b1 != old.b1) {
        if (task.b1 < old.b1)
            throw std::runtime_error(notice + ": B1 decreased from " + std::to_string(old.b1) + " to " +
                                     std::to_string(task.b1) + "; saved endpoint cannot be shortened");
        c.pm1_superseded = true;
        c.pm1_notice = prefix + " -> " + notice + ": B1 increased in worktodo; saved endpoint ready for extension";
        return;
    }
    if (task.b2 != old.b2 && task.b2 && task.b2 <= task.b1)
        throw std::runtime_error(notice + ": expected B2=0 or B2 greater than B1=" + std::to_string(task.b1));
    if (!c.pm1_line.empty() && !published) {
        uint64_t bound = pm1_effective_b2(task, ratio);
        if (!old.b2 && !task.b2) {
            Pm1Task delivery;
            if (!ecm_parse_pm1_line(c.pm1_line, delivery, error))
                throw std::runtime_error(notice + ": invalid stored handoff: " + error);
            bound = delivery.b2;
        }
        c.pm1_line = pm1_handoff_line(task, bound);
    }
    worker = match.worker;
    c.ticket = task.raw_line;
    c.pm1_notice = prefix + " -> " + notice + ": matched edited assignment";
    std::ostringstream binding_data;
    binding_data << pm1_binding << worker << ' ' << std::quoted(c.ticket) << ' ' << std::quoted(c.pm1_line) << '\n';
    payload += binding_data.str();
}

static constexpr std::string_view advance_marker = "\nECM-ADVANCE\n";

// Receipt markers and the header must use the same newline convention, even
// after a Windows text editor has saved a receipt with CRLF line endings.
static std::string read_completion(const std::string& receipt) {
    auto bytes = ecm_io::read_file(std::filesystem::u8path(receipt));
    if (bytes.find("\r\n") != bytes.npos) {
        size_t dst = 0;
        for (size_t i = 0; i < bytes.size(); ++i) {
            if (bytes[i] == '\r' && i + 1 < bytes.size() && bytes[i+1] == '\n') continue;
            bytes[dst++] = bytes[i];
        }
        bytes.resize(dst);
    }
    return bytes;
}

bool ecm_worktodo_receipt_has_advance(const std::string& receipt) {
    return read_completion(receipt).find(advance_marker) != std::string::npos;
}

bool ecm_worktodo_commit_completion(const std::string& receipt, const std::string& queue,
                                    int worker, CompletedWorktodo& c, std::string& err,
                                    bool record_only, uint64_t pm1_ratio) {
    std::string context;
    try {
        err.clear();
        const auto bytes = read_completion(receipt);
        std::istringstream in(bytes);
        std::string magic;
        std::getline(in, magic);
        c = CompletedWorktodo{};
        c.append_replacement = magic == "ECM-STAGE1-COMPLETED 2";
        const bool pm1 = magic == "ECM-STAGE1-COMPLETED 3";
        const bool prp = magic == "ECM-STAGE1-COMPLETED 4";
        if ((magic != "ECM-STAGE1-COMPLETED 1" && !c.append_replacement && !pm1 && !prp) ||
            !(in >> std::quoted(c.ticket) >> std::quoted(c.record) >> std::quoted(c.replacement) >>
              std::quoted(c.finished) >> std::quoted(c.checkpoint)))
            throw std::runtime_error("invalid Stage1 completion receipt: " + receipt);
        if (prp) {
            if (!(in >> std::quoted(c.prp_submission) >> std::quoted(c.prp_json)) || !valid_prp_delivery(c))
                throw std::runtime_error("invalid PRP completion receipt: " + receipt);
            for (const auto& path : {queue, receipt, c.finished})
                if (ecm_io::same_file_resource(std::filesystem::u8path(path), std::filesystem::u8path(c.prp_submission)))
                    throw std::runtime_error("conflicting PRP submission path: " + c.prp_submission);
        }
        if (pm1 && (!(in >> std::quoted(c.pm1_add_file) >> std::quoted(c.pm1_line) >>
                      std::quoted(c.pm1_save_path) >> c.pm1_save_hash) ||
                    c.pm1_add_file.empty() || c.pm1_save_path.empty() || !ecm_is_pm1_line(c.pm1_line) ||
                    c.pm1_line.find_first_of("\r\n") != std::string::npos ||
                    ecm_io::same_file_resource(std::filesystem::u8path(queue), std::filesystem::u8path(c.pm1_add_file))))
            throw std::runtime_error("invalid Pminus1 worktodo destination in receipt: " + receipt);
        Pm1Task original;
        if (pm1 || ecm_is_pm1_line(c.ticket)) {
            std::string reason;
            context = "Worker #" + std::to_string(worker) + " Pminus1: ";
            if (!ecm_parse_pm1_line(c.ticket, original, reason))
                throw std::runtime_error("invalid completion ticket: " + reason);
            context += "M" + std::to_string(original.p) + " ";
        }
        QueueEditLock lock(queue);
        if (!lock.valid()) throw std::runtime_error(lock.error);
        const auto evidence = bytes.find(advance_marker);
        if (evidence != bytes.npos) {
            c.queue_advance_started = true;
            if (record_only)
                return true;
            std::istringstream versions(bytes.substr(evidence + advance_marker.size()));
            uint64_t before = 0, after = 0;
            if (!(versions >> before >> after))
                throw std::runtime_error("invalid queue commit evidence: " + receipt);
            const auto current =
                ecm_io::fingerprint(ecm_io::read_file(std::filesystem::u8path(queue)));
            if (current == after)
                return true;
            if (current != before)
                throw std::runtime_error("queue changed across an interrupted completion; receipt "
                                         "retained for inspection: " +
                                         receipt);
        }
        auto payload = evidence == bytes.npos ? bytes : bytes.substr(0, evidence);
        const bool cancelled = bytes.find("\nPM1-SUPERSEDED\n") != bytes.npos;
        const auto legacy = pm1 && bytes.find(pm1_legacy_prepared) != bytes.npos
            ? pm1_legacy_staging_path(c, receipt) : std::filesystem::path{};
        const bool published = pm1 && (bytes.find(pm1_published) != bytes.npos ||
            (!legacy.empty() && !std::filesystem::exists(legacy)));
        if (!cancelled && original.p)
            reconcile_pm1(c, original, queue, worker, pm1_ratio, published, evidence != bytes.npos, payload);
        if (cancelled || c.pm1_superseded) {
            if (!legacy.empty()) {
                // Preserve the cancellation before removing the old staging file.
                if (!cancelled)
                    ecm_io::write_atomic(std::filesystem::u8path(receipt), payload + "\nPM1-SUPERSEDED\n");
                std::filesystem::remove(legacy);
            }
            c.pm1_superseded = true;
            return true;
        }
        if (prp) {
            // The same publication lock as ECM. Replay the frozen row on restart
            // so a failed finished-file write cannot duplicate a timestamped result.
            const auto file = std::filesystem::u8path(c.prp_submission);
            std::filesystem::create_directories(file.parent_path());
            ecm_io::FileLock writer(c.prp_submission);
            append_unique_locked(file, c.prp_json);
        }
        if (!ecm_append_text_line_unique(c.finished, c.record))
            throw std::runtime_error("cannot publish finished record: " + c.finished);
        if (record_only)
            return true;
        if (c.pm1_removed) {
            if (payload.find(pm1_removed) == payload.npos) {
                payload += pm1_removed;
                ecm_io::write_atomic(std::filesystem::u8path(receipt), payload);
            }
            if (!legacy.empty()) std::filesystem::remove(legacy);
            return true;
        }
        if (pm1)
            publish_pm1_completion(c, receipt, payload, legacy);
        const auto action = c.replacement.empty() ? WorktodoAction::Remove :
                            c.append_replacement ? WorktodoAction::AppendToWorker : WorktodoAction::Replace;
        c.queue_advance_started = true;
        if (!advance_locked(queue, worker, c.ticket, action, c.replacement, receipt, payload))
            throw std::runtime_error(
                "cannot match/advance completed task; result and completion receipt retained: " +
                queue);
        return true;
    } catch (const std::exception& e) {
        err = context.empty() ? e.what() : context + e.what() +
            "; completion retained: " + receipt + "; check " + queue;
        return false;
    }
}
