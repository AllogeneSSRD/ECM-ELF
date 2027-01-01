// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include "worktodo_fields.h"
#include <charconv>
#include <string>
#include <string_view>
#include <vector>

// Shared with the GUI. Keep arbitrary-precision factors as decimal strings.
namespace ecm_prpcf {
struct Assignment {
    unsigned p = 0, base = 3, residue_type = 0;
    bool dc = false;
    std::string aid, sieve_depth, tests_saved, b1, b2, fft_hint;
    std::vector<std::string> factors;
};
inline std::string_view trim(std::string_view s) {
    const auto start = s.find_first_not_of(" \r\n\t");
    if (start == s.npos) return {};
    return s.substr(start, s.find_last_not_of(" \r\n\t") - start + 1);
}
inline std::string upper(std::string_view s) {
    std::string r(s);
    for (auto& c : r) if (c >= 'a' && c <= 'z') c -= 'a' - 'A';
    return r;
}
inline bool is_assignment(std::string_view line) {
    line = trim(line);
    if (line.substr(0,3) == "\xef\xbb\xbf") line = trim(line.substr(3));
    const auto head = upper(line.substr(0,3));
    if (head == "PRP") return true;
    const auto sep = line.find(';');
    return (head == "B1=" || head == "B2=") && sep != line.npos &&
        upper(trim(line.substr(sep+1)).substr(0,3)) == "PRP";
}
inline bool decimal(std::string_view s) {
    return !s.empty() && s.find_first_not_of("0123456789") == s.npos;
}
inline bool split_factors(std::string_view s, std::vector<std::string>& factors) {
    for (;;) {
        const auto i = s.find(',');
        auto f = trim(s.substr(0,i));
        if (!decimal(f) || f.front() == '0' || f == "1") return false;
        factors.emplace_back(f);
        if (i == s.npos) return true;
        s.remove_prefix(i+1);
    }
}
inline bool parse_assignment(std::string_view line, Assignment& a, std::string& error) {
    a = {};
    error = "invalid PRP assignment";
    line = trim(line);
    if (line.substr(0,3) == "\xef\xbb\xbf") line = trim(line.substr(3));
    if (!line.empty() && line.back() == '\\') line = trim(line.substr(0,line.size()-1));
    if (const auto end = line.find(';'); end != line.npos) {
        const auto bounds = upper(trim(line.substr(0,end)));
        line = trim(line.substr(end+1));
        auto rest = std::string_view(bounds);
        if (rest.substr(0,3) == "B1=") {
            auto comma = rest.find(',');
            a.b1 = rest.substr(3,comma-3);
            if (!decimal(a.b1)) return false;
            rest = comma == rest.npos ? std::string_view{} : rest.substr(comma+1);
            if (comma != rest.npos && rest.empty()) return false;
        }
        if (!rest.empty()) {
            if (rest.substr(0,3) != "B2=") return false;
            a.b2 = rest.substr(3);
            if (!decimal(a.b2)) return false;
        }
        if (a.b1.empty() && a.b2.empty()) return false;
    }
    const auto eq = line.find('=');
    if (eq == line.npos) return false;
    const auto name = upper(trim(line.substr(0,eq)));
    a.dc = name == "PRPDC";
    if (!a.dc && name != "PRP") return false;
    line = trim(line.substr(eq+1));
    if (auto q = line.find('"'); q != line.npos) {
        auto before = trim(line.substr(0,q));
        if (before.empty() || before.back()!=',' || line.back()!='"' || q+1>=line.size() ||
            !split_factors(line.substr(q+1,line.size()-q-2),a.factors)) return false;
        line = before.substr(0,before.size()-1);
    }
    std::vector<std::string_view> fields;
    for (;;) {
        auto end = line.find(',');
        auto value = trim(line.substr(0,end));
        if ((value.empty() && !fields.empty()) || fields.size() >= 10) return false;
        fields.push_back(value);
        if (end == line.npos) break;
        line.remove_prefix(end+1);
    }
    const auto id = upper(fields.front());
    if (id.empty() || id == "N/A" || id == "0" || ecm_queue::hex_aid(id)) {
        if (id.size() == 32) a.aid = id;
        fields.erase(fields.begin());
    }
    if (!fields.empty() && ecm_queue::fft_field(fields.front())) {
        if (!ecm_queue::valid_fft_field(fields.front())) return false;
        a.fft_hint = fields.front();
        fields.erase(fields.begin());
    }
    if (fields.size()!=4 && fields.size()!=6 && fields.size()!=8) return false;
    auto number = [](std::string_view s,unsigned& n) {
        auto r = std::from_chars(s.data(),s.data()+s.size(),n);
        return r.ec == std::errc{} && r.ptr == s.data()+s.size();
    };
    if (fields[0]!="1" || fields[1]!="2" || fields[3]!="-1" || !number(fields[2],a.p) || a.p<3) {
        error = "expected a Mersenne PRP assignment (1,2,p,-1)";
        return false;
    }
    if (fields.size() >= 6) {
        for (auto i : {4,5}) {
            const auto s = fields[i];
            auto dot = s.find('.');
            if (s=="." || s.find_first_not_of("0123456789.")!=s.npos ||
                (dot!=s.npos && s.find('.',dot+1)!=s.npos)) return false;
        }
        a.sieve_depth = fields[4];
        a.tests_saved = fields[5];
    }
    const unsigned expected = a.factors.empty() ? 1 : 5;
    a.residue_type = expected;
    if (fields.size()==8 && (!number(fields[6],a.base) || !number(fields[7],a.residue_type) ||
        a.base!=3 || a.residue_type!=expected)) {
        error = "supported PRP base is 3, residue type 5 with factors or 1 without";
        return false;
    }
    error.clear();
    return true;
}
}
