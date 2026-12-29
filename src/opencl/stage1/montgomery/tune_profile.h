#pragma once
#include "common/tune/sections.h"
#include "common/tune/tune_matrix_text.h"
#include "ecm/stage1/bounds.h"
#include "io/tune_file.h"

#include "engine.h"
#include <charconv>
#include <map>
#include <sstream>
#include <tuple>

namespace ecm_opencl_stage1::param3::profile {
using namespace ecm_stage2::tune;
using std::string;
using std::to_string;
using Cells = std::vector<string>;

inline uint64_t number(std::string_view s, uint64_t lo, uint64_t hi) {
    uint64_t n = 0;
    const auto end = s.data() + s.size();
    const auto r = std::from_chars(s.data(), end, n);
    if (r.ec != std::errc{} || r.ptr != end || n < lo || n > hi ||
        (s.size() > 1 && s.front() == '0'))
        throw std::invalid_argument("invalid PARAM3 number: " + string(s));
    return n;
}

struct Row {
    string device, driver, kernel;
    unsigned width, bits, batch;
    uint64_t b1, scalar_bits;
    string mul, sqr;
    unsigned wg, wide, repeats;
    uint64_t loop_ns; // Wall time of the median active-time run, including final readback.
    unsigned multiplier = 1;
    uint64_t active_ns = 0, spread_ns = 0; // Zero active_ns identifies a migrated format-1 row.

    auto key() const {
        return std::make_tuple(device, driver, width, batch, b1, bits, mul, sqr, wg, wide, multiplier);
    }
    Cells cells() const {
        std::ostringstream ips;
        ips.imbue(std::locale::classic());
        ips << std::fixed << std::setprecision(3) << iterations_per_second(batch,scalar_bits-1,active_ns);
        return {to_string(width), to_string(width-ECM_STAGE1_MONT_CARRY_BITS), ips.str(), to_string(batch),
            '"'+mul+'"', '"'+sqr+'"', to_string(wg), to_string(wide), to_string(bits), to_string(b1),
            to_string(multiplier), to_string(scalar_bits), to_string(repeats), to_string(active_ns),
            to_string(spread_ns), to_string(loop_ns), '"'+device+'"', '"'+driver+'"', '"'+kernel+'"'};
    }
};
using Rows = std::map<decltype(Row{}.key()), Row>;
inline const Cells header = {
    "\"length\"", "\"max_exp\"", "\"iter/s\"", "\"batch\"", "\"mul\"", "\"sqr\"",
    "\"work_group\"", "\"wide_inputs\"", "\"reference_bits\"", "\"b1\"", "\"scalar_multiplier\"",
    "\"scalar_bits\"", "\"repeats\"", "\"active_ns\"", "\"spread_ns\"", "\"loop_ns\"",
    "\"device_key\"", "\"driver_key\"", "\"kernel_key\""
};
inline const Cells previous = {
    "\"device_key\"", "\"driver_key\"", "\"kernel_key\"", "\"container_bits\"", "\"reference_bits\"",
    "\"batch\"", "\"b1\"", "\"scalar_bits\"", "\"mul\"", "\"sqr\"", "\"work_group\"",
    "\"wide_inputs\"", "\"repeats\"", "\"loop_ns\"", "\"scalar_multiplier\"", "\"active_ns\"", "\"spread_ns\""
};

inline Row parse(const Cells& cells, unsigned format) {
    const bool legacy = format == 1;
    if (cells.size() != (format == 3 ? header.size() : previous.size() - (legacy ? 3 : 0)))
        throw std::runtime_error("invalid PARAM3 matrix row width");
    // Decode old layouts once. All timing and compatibility checks use the same fields.
    const auto& c = cells;
    const auto id = [](const string& v) {
        if (v.size() < 3 || v.size() > 66 || v.front() != '"' || v.back() != '"' ||
            v.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_", 1) != v.size()-1)
            throw std::runtime_error("invalid PARAM3 identifier");
        return v.substr(1, v.size()-2);
    };
    const auto u = [&](int i, unsigned lo, unsigned hi) { return unsigned(number(c[i],lo,hi)); };
    Row r{};
    if (format == 3) {
        r = {id(c[16]),id(c[17]),id(c[18]),u(0,128,1024),u(8,32,1018),u(3,1,UINT32_MAX),
             number(c[9],2,ecm_stage1::max_b1),number(c[11],2,INT64_MAX),id(c[4]),id(c[5]),
             u(6,0,1024),u(7,0,1),u(12,1,21),number(c[15],1,INT64_MAX),u(10,1,12),
             number(c[13],0,INT64_MAX),number(c[14],0,INT64_MAX)};
        const auto derived = r.cells();
        if (c[1] != derived[1] || c[2] != derived[2]) throw std::runtime_error("invalid PARAM3 max_exp or iter/s");
    } else {
        r = {id(c[0]),id(c[1]),id(c[2]),u(3,192,1024),u(4,32,1018),u(5,1,UINT32_MAX),
             number(c[6],2,ecm_stage1::max_b1),number(c[7],2,INT64_MAX),id(c[8]),id(c[9]),
             u(10,0,1024),u(11,0,1),u(12,1,21),number(c[13],1,INT64_MAX)};
        if (!legacy) {
            r.multiplier = u(14,1,12);
            r.active_ns = number(c[15],0,r.loop_ns);
            r.spread_ns = number(c[16],0,INT64_MAX);
        }
    }
    if (r.active_ns > r.loop_ns || (r.multiplier != 1 && r.multiplier != 12) ||
        (!r.active_ns && (r.multiplier != 1 || r.spread_ns)) || (r.repeats == 1 && r.spread_ns))
        throw std::runtime_error("invalid PARAM3 timing");
    if (r.bits + ECM_STAGE1_MONT_CARRY_BITS > r.width || !(r.repeats & 1))
        throw std::runtime_error("invalid PARAM3 matrix bounds");
    return r;
}

struct Section {
    Rows rows;
    string other;
};

inline Section read(const string& bytes, bool keep_other) {
    Section result;
    enum class State { Other, Format, Matrix, Header, Data, Done };
    State state = State::Other;
    bool seen = false;
    unsigned format = 0;
    std::istringstream in(bytes);
    for (string line; std::getline(in,line);) {
        std::string_view s(line);
        if (s.substr(0,3) == "\xef\xbb\xbf") s.remove_prefix(3);
        s.remove_prefix(std::min(s.size(), s.find_first_not_of(" \t\r")));
        s = s.substr(0, s.find_last_not_of(" \t\r")+1);
        if (is_tune_section(s)) {
            if (state != State::Other && state != State::Done)
                throw std::runtime_error("incomplete PARAM3 matrix");
            if (has_tune_header(s,opencl_param3_section)) {
                if (seen) throw std::runtime_error("duplicate [param3.opencl]");
                seen = true;
                state = State::Format;
                continue;
            }
            state = State::Other;
        }
        if (state == State::Other) {
            if (keep_other) result.other += line + '\n';
            continue;
        }
        if (s.empty() || s.front() == '#') continue;
        if (state == State::Format && (s == "format = 1" || s == "format = 2" || s == "format = 3")) {
            format = unsigned(s.back()-'0');
            state = State::Matrix;
        }
        else if (state == State::Matrix && s == "matrix = [") state = State::Header;
        else if (state == State::Data && s == "]") state = State::Done;
        else if (state == State::Header || state == State::Data) {
            if (s.back() == ',') s.remove_suffix(1);
            const auto cells = read_matrix_row(s);
            if (state == State::Header) {
                if (format == 1 ? cells != Cells(previous.begin(),previous.end()-3) :
                    cells != (format == 2 ? previous : header)) throw std::runtime_error("invalid PARAM3 matrix header");
                state = State::Data;
            } else {
                const auto r = parse(cells,format);
                if (!result.rows.emplace(r.key(),r).second) throw std::runtime_error("duplicate PARAM3 row");
            }
        } else throw std::runtime_error("unexpected [param3.opencl] content");
    }
    if (state != State::Other && state != State::Done) throw std::runtime_error("incomplete PARAM3 matrix");
    return result;
}

inline Rows load(const string& path) {
    const auto bytes = ecm_io::read_tune_file(std::filesystem::u8path(path));
    if (!bytes || bytes->find(opencl_param3_section) == string::npos) return {};
    return read(*bytes,false).rows;
}

// Reload while holding the shared writer lock. GPU work never holds the lock.
inline void publish(const string& path, const Rows& measured, bool force) {
    if (measured.empty()) return;
    ecm_io::TuneFileWriter writer(std::filesystem::u8path(path));
    auto section = read(writer.read().value_or(""),true);
    for (const auto& [key,row] : measured) {
        auto it = section.rows.find(key);
        if (!force && it != section.rows.end() && it->second.kernel == row.kernel &&
            it->second.active_ns && it->second.repeats > row.repeats) continue;
        section.rows[key] = row;
    }
    std::vector<Cells> matrix{header};
    for (const auto& entry : section.rows) matrix.push_back(entry.second.cells());
    std::ostringstream out;
    out << section.other << opencl_param3_section << "\nformat = 3\n";
    write_aligned_matrix(out, matrix);
    writer.write(out.str());
}
} // namespace ecm_opencl_stage1::param3::profile
