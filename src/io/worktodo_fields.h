#pragma once
#include <cctype>
#include <string>
#include <string_view>

namespace ecm_queue {
inline std::string trim_field(std::string_view s) {
    size_t b = 0, e = s.size();
    while (b < e && std::isspace(static_cast<unsigned char>(s[b])))
        ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1])))
        --e;
    return std::string(s.substr(b, e - b));
}

// Prime95 commonc.c reads FFT= or FFT2= after the optional assignment ID.
// Treat this as one opaque CSV field, never as a local transform selection.
inline bool fft_field(std::string_view value) {
    return value.size() >= 4 && (value[0] == 'F' || value[0] == 'f') &&
           (value[1] == 'F' || value[1] == 'f') && (value[2] == 'T' || value[2] == 't') &&
           (value[3] == '=' || value.substr(3, 2) == "2=");
}

inline bool valid_fft_field(std::string_view value) {
    return fft_field(value) && value.find_first_not_of(" \t", value.find('=') + 1) != value.npos &&
           value.find_first_of(",\"\r\n") == value.npos;
}

inline bool hex_aid(std::string_view value) {
    return value.size() == 32 && value.find_first_not_of("0123456789abcdefABCDEF") == value.npos;
}
} // namespace ecm_queue
