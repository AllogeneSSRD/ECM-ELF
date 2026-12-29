#include "worktodo_gen.h"
#include "../../io/generated/ecm_config_generated.h"
#include "../../io/prp_assignment.h"
#include "../../io/pm1_assignment.h"
#include "../../io/files.h"
#include "../../io/worktodo_selection.h"
#include <memory>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <sstream>

namespace ecmgui {
namespace {

std::string trim(const std::string &s) {
    std::size_t b = 0, e = s.size();
    while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

// Keep the original order, header spelling, comments and task text, including
// repeated headers. Only the last section for a worker receives new lines.
struct QueueSection {
    int worker = 0;
    std::vector<std::string> lines;
};

static std::vector<QueueSection> split_sections(const std::string& bytes) {
    std::vector<QueueSection> sections(1);
    std::istringstream in(bytes);
    for (std::string line; std::getline(in, line);) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const int worker = ecm_config::worker_header(trim(line));
        if (worker > 0) sections.push_back({worker, {}});
        sections.back().lines.push_back(std::move(line));
    }
    return sections;
}

static std::string merge_queue(const std::string& existing, const std::string& batch) {
    const bool bom = existing.compare(0, 3, "\xef\xbb\xbf") == 0;
    auto sections = split_sections(existing.substr(bom ? 3 : 0));
    const auto additions = split_sections(batch);
    if (additions.size() == 1 || !additions.front().lines.empty()) {
        if (sections.size() != 1 || additions.size() != 1)
            throw std::runtime_error("the target has worker sections, but the preview has no worker header");
        const bool separate = !existing.empty() && existing.back() != '\n' && existing.back() != '\r';
        return existing + (separate ? "\r\n" : "") + batch;
    }

    auto& prefix = sections.front();
    // read_next_task treats rows before the first label as Worker 1.
    if (std::any_of(prefix.lines.begin(), prefix.lines.end(), [](const auto& line) {
            return ecm_queue::classify_line(line, nullptr, nullptr) == ecm_queue::LineKind::Task;
        })) {
        prefix.worker = 1;
        prefix.lines.insert(prefix.lines.begin(), "[Worker #1]");
    }
    std::map<int, size_t> last;
    for (size_t i = 0; i < sections.size(); ++i) {
        auto& section = sections[i];
        last[section.worker] = i;
        if (section.worker && !section.lines.empty()) {
            const auto first = section.lines.begin() + 1;
            section.lines.erase(first, std::find_if(first, section.lines.end(),
                [](const auto& line) { return !trim(line).empty(); }));
        }
        while (!section.lines.empty() && trim(section.lines.back()).empty()) section.lines.pop_back();
    }
    for (const auto& group : additions) {
        if (!group.worker) continue;
        const auto slot = last.emplace(group.worker, sections.size());
        if (slot.second)
            sections.push_back({group.worker, {"[Worker #" + std::to_string(group.worker) + "]"}});
        auto& lines = sections[slot.first->second].lines;
        for (size_t i = 1; i < group.lines.size(); ++i)
            if (!trim(group.lines[i]).empty()) lines.push_back(group.lines[i]);
    }
    const auto lf = existing.find('\n');
    const char* eol = lf != existing.npos && (!lf || existing[lf - 1] != '\r') ? "\n" : "\r\n";
    std::string merged = bom ? "\xef\xbb\xbf" : "";
    for (const auto& section : sections) {
        for (const auto& line : section.lines) {
            merged += line;
            merged += eol;
        }
        if (section.worker) merged += eol;
    }
    return merged;
}

bool is_int_like(const std::string &raw) {
    // Same rule as ecm.py's is_int_like(): optional sign, then digits only.
    const std::string s = trim(raw);
    if (s.empty()) return false;
    std::size_t i = (s[0] == '+' || s[0] == '-') ? 1 : 0;
    if (i >= s.size()) return false;
    for (; i < s.size(); ++i) {
        if (!std::isdigit(static_cast<unsigned char>(s[i]))) return false;
    }
    return true;
}

// ecm.py's _NUM_RE: optional sign, digits with an optional decimal part, optional exponent.
bool is_number_like(const std::string &raw) {
    const std::string s = trim(raw);
    if (s.empty()) return false;
    std::size_t i = (s[0] == '+' || s[0] == '-') ? 1 : 0;
    bool digits = false, dot = false;
    for (; i < s.size(); ++i) {
        const char c = s[i];
        if (std::isdigit(static_cast<unsigned char>(c))) { digits = true; continue; }
        if (c == '.' && !dot) { dot = true; continue; }
        if ((c == 'e' || c == 'E') && digits) {
            ++i;
            if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
            if (i >= s.size()) return false;
            for (; i < s.size(); ++i) {
                if (!std::isdigit(static_cast<unsigned char>(s[i]))) return false;
            }
            return true;
        }
        return false;
    }
    return digits;
}

bool strtod_value(const std::string &raw, double &out) {
    if (!is_number_like(raw)) return false;
    out = std::strtod(trim(raw).c_str(), nullptr);
    return true;
}

// Splits on ','; the only quoted field (the known-factor list) is stripped BEFORE the
// split, exactly like ecm.py and our C++ driver parser.
std::vector<std::string> split_csv(const std::string &text) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : text) {
        if (c == ',') { out.push_back(trim(cur)); cur.clear(); continue; }
        cur += c;
    }
    out.push_back(trim(cur));
    return out;
}

std::string csv_quote(const std::string &value) {
    std::string out = "\"";
    for (char c : value) {
        if (c == '"') out += "\"\"";
        else out += c;
    }
    out += '"';
    return out;
}

std::string to_string_ll(long long v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%lld", v);
    return std::string(buf);
}

// bits of a positive integer given as a decimal string: floor((L-1)*log2(10) + log2(d))+1.
int decimal_bits(const std::string &digits) {
    std::string d = trim(digits);
    while (d.size() > 1 && d[0] == '0') d.erase(d.begin());
    if (d.empty() || !is_int_like(d)) return 0;
    const double lead = static_cast<double>(d[0] - '0');
    if (lead <= 0.0) return 0;
    const double log2v = static_cast<double>(d.size() - 1) * 3.321928094887362 + std::log2(lead);
    return static_cast<int>(std::floor(log2v)) + 1;
}

long long int_or(const std::string &s, long long fallback) {
    try {
        return std::stoll(trim(s));
    } catch (...) {
        return fallback;
    }
}

// ecm.py's Task::number_key(): numerical identity of k*b^n+c.
struct NumberKey {
    long long k = 0, b = 0, n = 0, c = 0;
    bool operator<(const NumberKey &o) const {
        if (k != o.k) return k < o.k;
        if (b != o.b) return b < o.b;
        if (n != o.n) return n < o.n;
        return c < o.c;
    }
};

NumberKey number_key(const GenTask &t) {
    NumberKey key;
    key.k = int_or(t.k, 0);
    key.b = int_or(t.b, 0);
    key.n = t.n;
    key.c = int_or(t.c, 0);
    return key;
}

double b1_value(const GenTask &t) {
    double v = 0.0;
    return strtod_value(t.b1, v) ? v : 0.0;
}
double b2_value(const GenTask &t) {
    double v = 0.0;
    return strtod_value(t.b2, v) ? v : 0.0;
}
bool has_real_aid(const GenTask &t) {
    if (t.aid.empty()) return false;
    std::string up = t.aid;
    for (char &c : up) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return up != "N/A";
}

// ── emitting (mirrors ecm.py's emit_ecmstage2) ───────────────────────────────────────

std::string emit_stage2(const GenTask &t, const std::string &save, long long skip_curves,
                        long long curves) {
    std::vector<std::string> parts;
    if (!t.aid.empty()) parts.push_back(t.aid);
    if (!t.fft_hint.empty()) parts.push_back(t.fft_hint);
    parts.push_back(t.k);
    parts.push_back(t.b);
    parts.push_back(to_string_ll(t.n));
    parts.push_back(t.c);
    parts.push_back(csv_quote(save));
    parts.push_back(t.b2);
    parts.push_back(to_string_ll(skip_curves));
    parts.push_back(to_string_ll(curves));
    if (!t.factors.empty()) {
        std::string joined;
        for (std::size_t i = 0; i < t.factors.size(); ++i) {
            if (i) joined += ",";
            joined += t.factors[i];
        }
        parts.push_back(csv_quote(joined));
    }
    std::string out = "ECMSTAGE1=";
    for (std::size_t i = 0; i < parts.size(); ++i) {
        if (i) out += ",";
        out += parts[i];
    }
    return out;
}

std::string prefixed_save_name(const std::string &name,const std::string &curve) {
    const auto slash=name.find_last_of("/\\");
    const auto begin=slash==std::string::npos?0:slash+1;
    std::string leaf=name.substr(begin);
    if(leaf.compare(0,curve.size()+1,curve+"_")==0)return name;
    std::string lower=leaf;
    for(char &c:lower)c=static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    for(const char *old:{"ed_","e_","m0_","m2_","m3_"}) {
        const auto length=std::strlen(old);
        if(lower.compare(0,length,old)==0){leaf.erase(0,length);break;}
    }
    return name.substr(0,begin)+curve+"_"+leaf;
}

} // namespace

// ── GpuProfile ───────────────────────────────────────────────────────────────────────

const GpuTier *GpuProfile::pick(int bits) const {
    for (const GpuTier &t : tiers) {
        if (t.bits >= bits + carry_bits) return &t;
    }
    return nullptr;
}

bool parse_gpu_info(const std::string &text, GpuProfile &out, std::string &err) {
    out = GpuProfile();
    std::istringstream in(text);
    std::string line;
    bool saw_header = false;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (trim(line).empty()) continue;

        if (line.compare(0, 5, "tier ") == 0 || line.compare(0, 5, "tier\t") == 0) {
            GpuTier tier;
            std::istringstream ls(line);
            std::string tok;
            while (ls >> tok) {
                const std::size_t eq = tok.find('=');
                if (eq == std::string::npos) continue;      // the leading `tier` token
                const std::string key = tok.substr(0, eq);
                const long long v = int_or(tok.substr(eq + 1), 0);
                if (key == "bits") tier.bits = static_cast<int>(v);
                else if (key == "tpb") tier.tpb = static_cast<int>(v);
                else if (key == "tpi") tier.tpi = static_cast<int>(v);
                else if (key == "ipb") tier.ipb = static_cast<int>(v);
                else if (key == "blocks_per_sm") tier.blocks_per_sm = static_cast<int>(v);
                else if (key == "blocks_min") tier.blocks_min = static_cast<int>(v);
                else if (key == "curves_min") tier.curves_min = v;
                else if (key == "blocks_wave") tier.blocks_wave = static_cast<int>(v);
                else if (key == "curves_wave") tier.curves_wave = v;
            }
            if (tier.bits > 0) out.tiers.push_back(tier);
            continue;
        }

        // "key=value" (or "key=\"value\""): the shape --gpu-info prints for the rest.
        const std::size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        const std::string key = trim(line.substr(0, eq));
        std::string val = trim(line.substr(eq + 1));
        if (val.size() >= 2 && val.front() == '"' && val.back() == '"') {
            val = val.substr(1, val.size() - 2);
        }
        if (key == "gpu_info") {
            if (val == "not_applicable") {
                out.not_applicable = true;
                out.error = "the linked backend does not support --gpu-info";
                continue;
            }
            saw_header = (val == "1");
        } else if (key == "device") out.device = static_cast<int>(int_or(val, 0));
        else if (key == "name") out.name = val;
        else if (key == "sm_count") out.sm_count = static_cast<int>(int_or(val, 0));
        else if (key == "carry_bits") out.carry_bits = static_cast<int>(int_or(val, 6));
        else if (key == "gpu_param") out.gpu_param = static_cast<int>(int_or(val, 3));
        else if (key == "curve_model") out.curve_model = val;
        else if (key == "fold") out.fold = static_cast<int>(int_or(val, 0));
        else if (key == "reason" && out.not_applicable) out.error = val;
    }

    if (out.not_applicable) {
        err = out.error;
        return false;
    }
    if (!saw_header) {
        out.error = "no gpu_info=1 line (is this the output of `--gpu-info`?)";
        err = out.error;
        return false;
    }
    if (out.sm_count <= 0 || out.tiers.empty()) {
        out.error = "the report has no SM count or no kernel tiers";
        err = out.error;
        return false;
    }
    std::stable_sort(out.tiers.begin(), out.tiers.end(),
                     [](const GpuTier &a, const GpuTier &b) { return a.bits < b.bits; });
    out.valid = true;
    err.clear();
    return true;
}

// ── parsing ─────────────────────────────────────────────────────────────────────────

bool effective_bits(const std::string &k, const std::string &b, long long n,
                    const std::string &c, const std::vector<std::string> &factors,
                    int &bits_out, std::string &err) {
    const long long ki = int_or(trim(k), 0);
    const long long bi = int_or(trim(b), 0);
    if (ki <= 0 || bi < 2 || n < 0) {
        err = "k*b^n+c needs k > 0, b >= 2 and n >= 0 to size the kernel tier";
        return false;
    }
    // log2(k) + n*log2(b), then round up: an integer v > 0 has floor(log2 v)+1 bits.
    const double log2v = std::log2(static_cast<double>(ki)) +
                         static_cast<double>(n) * std::log2(static_cast<double>(bi));
    double int_part = 0.0;
    const double frac = std::modf(log2v, &int_part);
    long long bits = static_cast<long long>(std::floor(log2v + 1.0e-9)) + 1;

    // k*b^n + c with a negative c: when k*b^n is an EXACT power of two (k=1, b a power of
    // two -- the Mersenne case, and the common one), subtracting |c| clears the top bit, so
    // 2^521-1 has 521 bits and not 522. Without this correction every Mersenne task would be
    // reported one bit too large and could land a tier up.
    double c_value = 0.0;
    const bool have_c = strtod_value(trim(c), c_value);
    if (have_c && c_value < 0.0 && std::fabs(frac) < 1.0e-9) {
        bits -= 1;
    }
    if (bits < 1) bits = 1;

    for (const std::string &f : factors) {
        const std::string digits = trim(f);
        if (!is_int_like(digits)) {
            err = "known factor '" + f + "' is not a plain integer";
            return false;
        }
        const int fb = decimal_bits(digits);
        if (fb <= 0) {
            err = "known factor '" + f + "' is not usable";
            return false;
        }
        bits -= fb;
        // Subtracting the divisor's bit count is a LOWER bound for the quotient's bit count
        // (the true value can need one bit more), so with known factors the estimate may be
        // one bit low. That is the safe direction for a recommendation: a smaller tier means
        // a larger `ipb`, i.e. slightly MORE curves than strictly needed.
        if (bits < 1) bits = 1;
    }
    bits_out = static_cast<int>(bits);
    err.clear();
    return true;
}

bool parse_assignment(const std::string &line, int idx, GenTask &out, std::string &err) {
    out = {};
    const std::string s = trim(line);
    std::string body;
    if (s.compare(0, 5, "ECM2=") == 0) { body = s.substr(5); out.keyword = "ECM2"; }
    else if (s.compare(0, 4, "ECM=") == 0) { body = s.substr(4); out.keyword = "ECM"; }
    else {
        err = "line does not start with ECM= or ECM2=";
        return false;
    }

    std::string factors_raw;
    std::string unquoted = body;
    const std::size_t q0 = body.find('"');
    if (q0 != std::string::npos) {
        unquoted = body.substr(0, q0);
        const std::size_t q1 = body.rfind('"');
        if (q1 > q0) factors_raw = body.substr(q0 + 1, q1 - q0 - 1);
    }

    const std::vector<std::string> cols = split_csv(unquoted);
    if (cols.empty() || (cols.size() == 1 && cols[0].empty())) {
        err = "no fields after ECM=/ECM2=";
        return false;
    }

    std::size_t i = 0;
    if ((!is_int_like(cols[i]) || ecm_queue::hex_aid(cols[i])) && !ecm_queue::fft_field(cols[i])) {
        out.aid = cols[i];
        i++;
    }
    if (i < cols.size() && ecm_queue::fft_field(cols[i])) {
        out.fft_hint = cols[i];
        if (!ecm_queue::valid_fft_field(out.fft_hint)) { err = "empty FFT field"; return false; }
        out.fft2 = out.fft_hint.substr(out.fft_hint.find('=') + 1);
        i++;
    }
    if (cols.size() < i + 5) {
        err = "not enough fields (need k,b,n,c,B1)";
        return false;
    }

    out.k = cols[i];
    out.b = cols[i + 1];
    const std::string n_raw = cols[i + 2];
    out.c = cols[i + 3];
    out.b1 = cols[i + 4];

    if (!is_int_like(n_raw) || (!n_raw.empty() && n_raw[0] == '-')) {
        err = "invalid exponent n: '" + n_raw + "'";
        return false;
    }
    out.n = int_or(n_raw, 0);
    if (out.n < 0) {
        err = "invalid exponent n: '" + n_raw + "'";
        return false;
    }
    double b1v = 0.0;
    if (!strtod_value(out.b1, b1v) || b1v <= 0.0) {
        err = "invalid B1: '" + out.b1 + "'";
        return false;
    }

    std::size_t p = i + 5;
    out.b2 = "0";
    if (cols.size() > p) {
        if (!cols[p].empty()) {
            double v = 0.0;
            if (!strtod_value(cols[p], v) || v < 0.0) {
                err = "invalid B2: '" + cols[p] + "'";
                return false;
            }
            out.b2 = cols[p];
        }
        p++;
    }

    out.curves = 100;
    if (cols.size() > p) {
        if (!cols[p].empty() && is_int_like(cols[p])) {
            const long long v = int_or(cols[p], 0);
            if (v > 0 && v <= 0xFFFFFFFFll) out.curves = v;
        }
        p++;
    }

    out.sigma.clear();
    if (cols.size() > p) {
        if (!cols[p].empty() && is_int_like(cols[p]) && int_or(cols[p], 0) > 0) out.sigma = cols[p];
        p++;
    }

    if (!factors_raw.empty()) {
        for (const std::string &f : split_csv(factors_raw)) {
            if (!f.empty()) out.factors.push_back(f);
        }
    }
    out.idx = idx;
    err.clear();
    return true;
}

GenInput inspect_input(const std::string& input) {
    GenInput info;
    std::istringstream lines(input);
    for (std::string raw; std::getline(lines, raw);) {
        if (ecm_queue::classify_line(raw, nullptr, nullptr) != ecm_queue::LineKind::Task) continue;
        const auto line = ecm_queue::task_text(raw);
        GenFamily family;
        std::string error;
        if (ecm_pm1::is_assignment(line)) {
            family = GenFamily::Pm1;
            info.pfactor |= ecm_config::lower(line.substr(0, 8)) == "pfactor=";
            try { ecm_pm1::parse(line); ++info.tasks; }
            catch (const std::exception&) {} // Report the line-specific error at preview.
        } else if (ecm_prpcf::is_assignment(line)) {
            family = GenFamily::Prp;
            ecm_prpcf::Assignment a;
            if (ecm_prpcf::parse_assignment(line, a, error)) ++info.tasks;
        } else if (line.rfind("ECM=", 0) == 0 || line.rfind("ECM2=", 0) == 0) {
            family = GenFamily::Ecm;
            GenTask t;
            if (parse_assignment(line, info.tasks, t, error)) ++info.tasks;
        } else continue;
        if (info.family == GenFamily::Empty) info.family = family;
        else if (info.family != family) info.family = GenFamily::Mixed;
    }
    return info;
}

int count_assignments(const std::string& input) { return inspect_input(input).tasks; }

std::string section_text(const GenSegment& section) {
    std::string text;
    if (section.worker > 0) text = "[Worker #" + std::to_string(section.worker) + "]\r\n";
    for (const auto& line : section.lines) text += line + "\r\n";
    if (section.worker > 0) text += "\r\n";
    return text;
}

// Distribute only the final rows, so removed duplicates and filters never
// consume a turn. ECM uses the same index to pick the receiving GPU's profile.
static void distribute(GenResult& result, std::vector<std::string>& lines, const std::vector<int>& workers) {
    if (lines.empty()) {
        result.error = "No tasks to generate.";
        return;
    }
    if (workers.empty() || workers.front() < 0 || (workers.front() == 0 && workers.size() > 1) ||
        !std::is_sorted(workers.begin(),workers.end()) ||
        std::adjacent_find(workers.begin(),workers.end()) != workers.end()) {
        result.error = "Select valid target workers.";
        return;
    }
    for (size_t i = 0; i < lines.size(); ++i) {
        const auto slot = i % workers.size();
        if (i < workers.size()) result.segments.push_back({workers[slot], {}});
        result.segments[slot].lines.push_back(std::move(lines[i]));
    }
    for (const auto& section : result.segments) result.text += section_text(section);
    result.ok = true;
}

GenResult preview_prp(const std::string& input, const std::vector<int>& workers) {
    GenResult result;
    std::vector<std::string> rows;
    std::set<std::string> seen;
    std::istringstream lines(input);
    int index = 0;
    for (std::string raw; std::getline(lines, raw);) {
        ++index;
        if (ecm_queue::classify_line(raw,nullptr,nullptr) != ecm_queue::LineKind::Task) continue;
        auto line = ecm_queue::task_text(raw);
        ecm_prpcf::Assignment a;
        std::string error;
        if (!ecm_prpcf::parse_assignment(line,a,error)) {
            result.error = "PRP line " + std::to_string(index) + ": " + error;
            return result;
        }
        if (line.back() == '\\') line = ecm_queue::task_text(line.substr(0,line.size()-1));
        ++result.read;
        if (seen.insert(line).second) rows.push_back(std::move(line));
        else ++result.duplicates;
    }
    if (!workers.empty() && workers.front() == 0) result.error = "Select a target worker.";
    else distribute(result, rows, workers);
    return result;
}

static void apply_aid(std::string& aid, AidMode mode) {
    if (mode == AidMode::Keep) return;
    aid = mode == AidMode::ReplaceNA ? "N/A" : "";
}

static std::string render_pm1(const ecm_pm1::Row& row) {
    std::string line = "Pminus1=";
    if (!row.aid.empty()) line += row.aid + ",";
    if (!row.fft.empty()) line += row.fft + ",";
    line += row.k + "," + row.b + "," + row.n + "," + row.c + "," + row.b1 + "," + row.b2;
    if (!row.depth.empty() || !row.start.empty()) line += "," + row.depth;
    if (!row.start.empty()) line += "," + row.start;
    if (!row.factors.empty()) {
        line += ",\"";
        for (size_t i = 0; i < row.factors.size(); ++i) {
            if (i) line += ',';
            line += row.factors[i];
        }
        line += '"';
    }
    return line;
}

// Only GUI v2 overrides are canonicalized. Keep-mode and legacy CLI imports retain spelling.
static uint64_t override_b2(const B2Override& setting, const std::string& final_b1, bool ecm) {
    if (setting.mode == B2Mode::Zero) return 0;
    const auto b1 = ecm_config::unsigned_integer(final_b1, "B1");
    const auto limit = ecm ? static_cast<uint64_t>(INT64_MAX) - 8192 : UINT64_MAX;
    uint64_t b2;
    if (setting.mode == B2Mode::Ratio) {
        const auto ratio = ecm_config::bounded_integer(setting.ratio, "B2/B1", 0,
                                                      ecm_config::limits::stage2_b2_ratio_maximum);
        if (!ratio) throw std::runtime_error("B2/B1 must be positive. Select Set to 0 for B2=0.");
        if (b1 > limit / ratio) throw std::overflow_error("B1 times B2/B1 exceeds the B2 range.");
        b2 = b1 * ratio;
    } else {
        b2 = ecm_config::bounded_integer(setting.absolute, "B2", 0, limit);
        if (!b2) return 0;
    }
    if (!b1 || b2 <= b1) throw std::runtime_error("Expected B2 > B1 > 0 or B2 = 0.");
    return b2;
}

GenResult preview_pm1(const std::string& input, const std::vector<int>& workers, const Pm1Options& opt) {
    GenResult result;
    const auto b1 = trim(opt.b1);
    std::vector<std::string> rows;
    std::set<std::string> seen;
    std::istringstream lines(input);
    int index = 0;
    try {
        for (std::string raw; std::getline(lines, raw);) {
            ++index;
            if (ecm_queue::classify_line(raw, nullptr, nullptr) != ecm_queue::LineKind::Task) continue;
            auto line = ecm_queue::task_text(raw);
            auto row = ecm_pm1::parse(line);
            ++result.read;
            uint64_t value = 0;
            const bool rewrite = opt.b2.active() && (!row.pfactor || opt.convert);
            if (row.pfactor && !opt.convert) {
                result.copy_only = "Pfactor";
            } else {
                const bool converting = row.pfactor;
                if (converting && b1.empty()) throw std::runtime_error("Pfactor requires a B1 override.");
                if (!b1.empty()) {
                    ecm_config::bounded_integer(b1, "Pminus1 B1", 2, ecm_stage1::max_b1);
                    row.b1 = b1;
                }
                if (rewrite) {
                    value = override_b2(opt.b2, row.b1, false);
                    row.b2 = std::to_string(value);
                    if (opt.drop_depth) row.depth.clear();
                } else if (converting) row.b2 = "0";
                row.pfactor = false; // tests_saved is not a Pminus1 field.
                if (converting || !b1.empty() || rewrite) {
                    apply_aid(row.aid, opt.aid);
                    line = render_pm1(row);
                } else if (opt.aid != AidMode::Keep) {
                    // Before k,b,n,c there may be an FFT hint and/or an AID field.
                    // An explicit empty field consumes a comma. An omitted field consumes nothing.
                    const bool has_field = row.b1_field > (row.fft.empty() ? 4u : 5u);
                    const auto start = line.find('=') + 1;
                    const auto length = has_field ? line.find(',', start) + 1 - start : 0;
                    apply_aid(row.aid, opt.aid);
                    line.replace(start, length, row.aid.empty() ? "" : row.aid + ",");
                }
                try { ecm_pm1::local_exponent(row); }
                catch (const std::exception& e) {
                    if (result.copy_only.empty())
                        result.copy_only = "Line " + std::to_string(index) + ": " + e.what();
                }
                if (converting) ++result.converted;
            }
            if (seen.insert(line).second) {
                rows.push_back(std::move(line));
                if (rewrite) result.record_b2(value);
            } else ++result.duplicates;
        }
    } catch (const std::exception& e) {
        result.error = "P-1 line " + std::to_string(index) + ": " + e.what();
        return result;
    }
    if (!workers.empty() && workers.front() == 0) result.error = "Select a target worker.";
    else distribute(result, rows, workers);
    return result;
}

// ── save names ──────────────────────────────────────────────────────────────────────

std::string render_save_name(const std::string &pattern, const GenTask &t,
                             const std::string &curve_type) {
    std::string out = pattern;
    const bool mersenne=t.k=="1" && int_or(t.b,0)==2 && int_or(t.c,0)==-1;
    const std::string target=mersenne?"m"+to_string_ll(t.n):"bit"+std::to_string(t.bits);
    const std::pair<const char *, std::string> subs[] = {
        {"{k}", t.k}, {"{b}", t.b}, {"{c}", t.c},
        {"{n}", to_string_ll(t.n)}, {"{b1}", t.b1}, {"{b2}", t.b2},
        {"{curve}", curve_type}, {"{target}", target},
    };
    for (const auto &s : subs) {
        std::string key = s.first;
        std::size_t pos = 0;
        while ((pos = out.find(key, pos)) != std::string::npos) {
            out.replace(pos, key.size(), s.second);
            pos += s.second.size();
        }
    }
    return out;
}

const char *check_save_name(const std::string &name) {
    static thread_local std::string why;
    if (name.size() < 6 || name.compare(name.size() - 5, 5, ".save") != 0) {
        why = "save name does not match <...>_<B1>.save: '" + name + "'";
        return why.c_str();
    }
    const std::string stem = name.substr(0, name.size() - 5);
    const std::size_t us = stem.rfind('_');
    if (us == std::string::npos || us + 1 >= stem.size()) {
        why = "save name does not match <...>_<B1>.save: '" + name + "'";
        return why.c_str();
    }
    const std::string token = ecm_queue::save_b1_token(stem, us);
    double v = 0.0;
    if (!strtod_value(token, v) || v <= 0.0) {
        why = "cannot parse B1 from save-name token '" + token + "' (in '" + name + "')";
        return why.c_str();
    }
    return nullptr;
}

// ── pipeline ────────────────────────────────────────────────────────────────────────

GenResult generate(const std::string &input, const GpuProfile &gpu, const GenOptions &opt,
                   const std::map<int, GpuProfile>& profiles) {
    GenResult r;
    if (!opt.valid) {
        r.error = opt.error.empty() ? "the generator options are invalid" : opt.error;
        return r;
    }
    if (!opt.convert_to_pm1 &&
        opt.curve_type!="e" && opt.curve_type!="m0" && opt.curve_type!="m2" && opt.curve_type!="m3") {
        r.error="unsupported curve type: "+opt.curve_type;
        return r;
    }
    if (!opt.set_b2.empty()) {
        double b2 = 0.0;
        if (!strtod_value(opt.set_b2, b2) || !std::isfinite(b2) || b2 < 0.0) {
            r.error = "invalid B2 override: '" + opt.set_b2 + "'";
            return r;
        }
    }
    std::vector<GenTask> tasks;
    std::istringstream in(input);
    std::string line;
    int idx = 0, source_line = 0;
    while (std::getline(in, line)) {
        ++source_line;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const std::string s = ecm_queue::task_text(line);
        if (s.empty() || s[0] == '#') { r.skipped_comment++; continue; }
        if (s.compare(0, 5, "ECM2=") != 0 && s.compare(0, 4, "ECM=") != 0) {
            // ecm.py's split: ECMSTAGE1=/ECMSTAGE2= are output formats (the generator only takes
            // assignments), everything else is an unknown line.
            if (s.compare(0, 10, "ECMSTAGE1=") == 0 ||
                ecm_queue::task_stage(s) == WorktodoStage::Stage2) r.skipped_other++;
            else r.skipped_unknown++;
            continue;
        }
        GenTask t;
        std::string err;
        if (!parse_assignment(s, idx, t, err)) {
            // ecm.py aborts here; the GUI reports the line and generates the rest, so one
            // typo in a paste does not throw away the other 200 assignments.
            r.skipped_unknown++;
            if (opt.b2.active()) {
                r.error = "ECM line " + std::to_string(source_line) + ": " + err;
                return r;
            }
            r.parse_errors.push_back(err + " -- " + s);
            continue;
        }
        r.read++;
        t.source_line = source_line;
        tasks.push_back(t);
        idx++;
    }

    // ---- filters (ecm.py's apply_filters) ----
    {
        std::vector<GenTask> kept;
        for (const GenTask &t : tasks) {
            if (opt.min_n >= 0 && t.n < opt.min_n) { r.filtered++; continue; }
            if (opt.max_n >= 0 && t.n > opt.max_n) { r.filtered++; continue; }
            if (opt.min_curves >= 0 && t.curves < opt.min_curves) { r.filtered++; continue; }
            if (opt.max_curves >= 0 && t.curves > opt.max_curves) { r.filtered++; continue; }
            kept.push_back(t);
        }
        tasks.swap(kept);
    }

    // ---- dedup (winner: B1, curves, real AID, first seen; factors are merged) ----
    if (opt.dedup) {
        std::map<NumberKey, std::vector<std::size_t>> groups;
        std::vector<NumberKey> order;
        for (std::size_t i = 0; i < tasks.size(); ++i) {
            const NumberKey key = number_key(tasks[i]);
            if (groups.find(key) == groups.end()) order.push_back(key);
            groups[key].push_back(i);
        }
        std::vector<GenTask> out;
        for (const NumberKey &key : order) {
            const std::vector<std::size_t> &rows = groups[key];
            if (rows.size() == 1) { out.push_back(tasks[rows[0]]); continue; }
            r.duplicates += static_cast<int>(rows.size() - 1);
            std::size_t best = rows[0];
            for (std::size_t k = 1; k < rows.size(); ++k) {
                const GenTask &a = tasks[rows[k]];
                const GenTask &b = tasks[best];
                const double ab1 = b1_value(a), bb1 = b1_value(b);
                bool better = false;
                if (ab1 != bb1) better = ab1 > bb1;
                else if (a.curves != b.curves) better = a.curves > b.curves;
                else if (has_real_aid(a) != has_real_aid(b)) better = has_real_aid(a);
                else better = a.idx < b.idx;
                if (better) best = rows[k];
            }
            GenTask winner = tasks[best];
            std::vector<std::string> merged;
            for (std::size_t i : rows) {
                for (const std::string &f : tasks[i].factors) {
                    if (std::find(merged.begin(), merged.end(), f) == merged.end()) merged.push_back(f);
                }
            }
            winner.factors = merged;
            out.push_back(winner);
        }
        tasks.swap(out);
    } else {
        for (GenTask &t : tasks) {
            std::vector<std::string> seen;
            for (const std::string &f : t.factors) {
                if (std::find(seen.begin(), seen.end(), f) == seen.end()) seen.push_back(f);
            }
            t.factors = seen;
        }
    }

    // ---- rewrites ----
    for (GenTask &t : tasks) {
        if (!opt.set_b1.empty()) t.b1 = opt.set_b1;
        if (opt.b2.active()) {
            try {
                const auto value = override_b2(opt.b2, t.b1, !opt.convert_to_pm1);
                t.b2 = std::to_string(value);
                r.record_b2(value);
            } catch (const std::exception& e) {
                r.error = "ECM line " + std::to_string(t.source_line) + ": " + e.what();
                return r;
            }
        } else if (!opt.set_b2.empty()) t.b2 = opt.set_b2;
        if (opt.set_has_na && t.aid.empty()) t.aid = "N/A";
        if (opt.sort_factors) {
            std::stable_sort(t.factors.begin(), t.factors.end(),
                             [](const std::string &a, const std::string &b) {
                                 return int_or(a, 0) < int_or(b, 0);
                             });
        }
    }

    // ---- sort (ecm.py's _SORT_KEYS, stable with idx as the final tie-break) ----
    if (!trim(opt.sort_by).empty()) {
        std::vector<std::string> keys;
        std::stringstream ss(opt.sort_by);
        std::string k;
        while (std::getline(ss, k, ',')) {
            const std::string kk = trim(k);
            if (kk.empty()) continue;
            if (kk != "n" && kk != "k" && kk != "b" && kk != "c" && kk != "b1" && kk != "b2" &&
                kk != "curves" && kk != "aid") {
                r.error = "unsupported sort field: '" + kk + "' (n,k,b,c,b1,b2,curves,aid)";
                return r;
            }
            keys.push_back(kk);
        }
        std::stable_sort(tasks.begin(), tasks.end(), [&](const GenTask &a, const GenTask &b) {
            for (const std::string &key : keys) {
                int cmp = 0;
                if (key == "n") cmp = (a.n < b.n) ? -1 : (a.n > b.n ? 1 : 0);
                else if (key == "k") cmp = (int_or(a.k, 0) < int_or(b.k, 0)) ? -1 : (int_or(a.k, 0) > int_or(b.k, 0) ? 1 : 0);
                else if (key == "b") cmp = (int_or(a.b, 0) < int_or(b.b, 0)) ? -1 : (int_or(a.b, 0) > int_or(b.b, 0) ? 1 : 0);
                else if (key == "c") cmp = (int_or(a.c, 0) < int_or(b.c, 0)) ? -1 : (int_or(a.c, 0) > int_or(b.c, 0) ? 1 : 0);
                else if (key == "b1") { const double x = b1_value(a), y = b1_value(b); cmp = (x < y) ? -1 : (x > y ? 1 : 0); }
                else if (key == "b2") { const double x = b2_value(a), y = b2_value(b); cmp = (x < y) ? -1 : (x > y ? 1 : 0); }
                else if (key == "curves") cmp = (a.curves < b.curves) ? -1 : (a.curves > b.curves ? 1 : 0);
                else if (key == "aid") cmp = a.aid.compare(b.aid);
                if (cmp != 0) return opt.sort_desc ? (cmp > 0) : (cmp < 0);
            }
            return opt.sort_desc ? (a.idx > b.idx) : (a.idx < b.idx);
        });
    }

    // ---- per-line tier + curves, save name, emit ----
    std::vector<std::string> emitted;
    auto target_workers = opt.targets;
    if (target_workers.empty()) {
        for (const auto &wd : opt.worker_devices)
            if (wd.second == opt.target_device) target_workers.push_back(wd.first);
        std::sort(target_workers.begin(),target_workers.end());
        if (target_workers.empty()) target_workers.push_back(0); // Legacy sectionless output.
    }
    bool warned_target_estimate=false;
    for (GenTask &t : tasks) {
        if (opt.convert_to_pm1) {
            try {
                ecm_config::bounded_integer(t.b1, "Pminus1 B1", 2, ecm_stage1::max_b1);
                ecm_config::unsigned_integer(t.b2, "Pminus1 B2");
                ecm_pm1::Row row;
                row.pfactor = false;
                apply_aid(t.aid, opt.aid);
                row.aid = t.aid;
                row.fft = t.fft_hint;
                row.k = t.k;
                row.b = t.b;
                row.n = to_string_ll(t.n);
                row.c = t.c;
                row.b1 = t.b1;
                row.b2 = t.b2;
                for (const std::string& raw_factor : t.factors) {
                    const std::string f = trim(raw_factor);
                    const auto first = f.find_first_not_of('0');
                    if (f.empty() || f.find_first_not_of("0123456789") != f.npos ||
                        first == f.npos || f.substr(first) == "1") {
                        throw std::runtime_error("invalid Pminus1 known factor: " + f);
                    }
                    row.factors.push_back(f);
                }
                try { ecm_pm1::local_exponent(row); }
                catch (const std::exception& e) {
                    if (r.copy_only.empty())
                        r.copy_only = "Line " + std::to_string(t.source_line) + ": " + e.what();
                }
                emitted.push_back(render_pm1(row));
                ++r.converted;
            } catch (const std::exception& e) {
                r.error = "ECM line " + std::to_string(t.source_line) + ": " + e.what();
                return r;
            }
            continue;
        }
        std::string err;
        if (!effective_bits(t.k, t.b, t.n, t.c, t.factors, t.bits, err)) {
            r.error = "n=" + to_string_ll(t.n) + ": " + err;
            return r;
        }
        long long curves = t.curves;
        if (opt.curves_fixed >= 0) {
            curves = opt.curves_fixed;
        } else if (opt.use_recommended) {
            const auto worker = target_workers[emitted.size() % target_workers.size()];
            const auto it = profiles.find(worker);
            const auto& profile = it == profiles.end() ? gpu : it->second;
            if (!profile.valid) {
                r.error = "GPU profile unavailable: " + profile.error;
                return r;
            }
            if (profile.curve_model != (opt.curve_type == "e" ? "ed" : "mont") ||
                (opt.curve_type != "e" && profile.gpu_param != opt.curve_type[1] - '0')) {
                r.error = "GPU tier report does not match the selected curve construction";
                return r;
            }
            const GpuTier *tier = profile.pick(t.bits);
            if (tier == nullptr) {
                r.warnings.push_back("n=" + to_string_ll(t.n) + ": GPU tier recommendation unavailable for " +
                    std::to_string(t.bits) + " bits; keeping assignment curve count " + to_string_ll(curves) + ".");
            } else {
                const int per_sm = (opt.blocks_per_sm > 0) ? opt.blocks_per_sm : 1;
                curves = static_cast<long long>(per_sm) * profile.sm_count * tier->ipb;
                if (curves < tier->curves_min) curves = tier->curves_min;
            }
        }
        t.curves_out = curves;

        std::string save = render_save_name(opt.save_pattern, t, opt.curve_type);
        if(save.find('{')!=std::string::npos || save.find('}')!=std::string::npos) {
            r.error="unknown save-name pattern token: "+opt.save_pattern;
            return r;
        }
        if(opt.normalize_curve_prefix)save=prefixed_save_name(save,opt.curve_type);
        if(!warned_target_estimate && opt.save_pattern.find("{target}")!=std::string::npos &&
           !(t.k=="1" && int_or(t.b,0)==2 && int_or(t.c,0)==-1)) {
            r.warnings.push_back("Non-Mersenne bit target uses an estimated effective size; verify filenames near tier boundaries or with known factors.");
            warned_target_estimate=true;
        }
        if (const char *why = check_save_name(save)) {
            r.error = std::string(why) +
                      " (the driver takes B1 from the save name; change the save pattern)";
            return r;
        }

        apply_aid(t.aid, opt.aid);
        emitted.push_back(emit_stage2(t, save, opt.skip_curves, curves));
    }
    r.tasks = std::move(tasks);
    distribute(r, emitted, target_workers);
    return r;
}

// ── applying ────────────────────────────────────────────────────────────────────────

bool apply_batches(const std::vector<QueueBatch>& batches, std::string& err, size_t* appended) {
    err.clear();
    if (appended) *appended = 0;
    size_t completed = 0;
    try {
        if (batches.empty()) throw std::runtime_error("nothing to append (generate a preview first)");
        std::map<std::string, const QueueBatch*, decltype(&ecm_io::file_identity_less)>
            ordered(&ecm_io::file_identity_less);
        for (const auto& batch : batches) {
            if (batch.path.empty() || batch.text.empty()) throw std::runtime_error("nothing to append");
            if (!ordered.emplace(ecm_io::file_identity(std::filesystem::u8path(batch.path)), &batch).second)
                throw std::runtime_error("duplicate target queue: " + batch.path);
        }
        std::vector<std::unique_ptr<ecm_io::FileLock>> locks;
        std::vector<std::string> merged;
        const auto verify = [](const QueueBatch& batch) {
            FileStamp now;
            if (!stamp_file(batch.path, now) && now.exists)
                throw std::runtime_error("cannot read target queue " + batch.path);
            const auto& before = batch.stamp;
            if (now.exists != before.exists || now.size != before.size ||
                now.mtime != before.mtime || now.hash != before.hash)
                throw std::runtime_error("the target changed since the preview was generated (" +
                                         batch.path + "); generate the preview again");
        };
        // Preflight all destinations before changing any file. Lock aliases in
        // stable order and retain the locks through all publications.
        for (const auto& [key, item] : ordered) {
            const auto& batch = *item;
            locks.push_back(std::make_unique<ecm_io::FileLock>(batch.path, ecm_io::FileLockDomain::QueueEdit, 0));
            verify(batch);
            const auto bytes = batch.stamp.exists ? ecm_io::read_file(std::filesystem::u8path(batch.path))
                                                  : std::string{};
            if (batch.stamp.exists && (static_cast<long long>(bytes.size()) != batch.stamp.size ||
                stamp_hash_bytes(14695981039346656037ull, bytes.data(), bytes.size()) != batch.stamp.hash))
                throw std::runtime_error("the target changed while it was being read: " + batch.path);
            merged.push_back(merge_queue(bytes, batch.text));
        }
        for (const auto& [key, item] : ordered) verify(*item);
        for (const auto& [key, item] : ordered) {
            ecm_io::write_atomic(std::filesystem::u8path(item->path), merged[completed], ".gui.tmp");
            if (appended) *appended += item->text.size();
            ++completed;
        }
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        if (completed) err += " (" + std::to_string(completed) +
                              " queue files already updated; check them before retrying)";
        return false;
    }
}

bool apply_append(const std::string& path, const std::string& text, const FileStamp& expected,
                  std::string& err, size_t* appended) {
    return apply_batches({{path, text, expected}}, err, appended);
}

} // namespace ecmgui
