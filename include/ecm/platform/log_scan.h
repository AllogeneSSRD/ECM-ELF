// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include <charconv>
#include <cmath>
#include <cstdint>
#include <string_view>
#include <type_traits>

namespace ecm_log {
using View = std::string_view;

// Only the caller can remove a protocol-specific suffix (s, %, etc.).
template<class T>
bool number(View text, T& out) {
    if (text.empty() || text.size() > 128) return false;
    T value{};
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end) return false;
    if constexpr (std::is_floating_point_v<T>)
        if (!std::isfinite(value)) return false;
    out = value;
    return true;
}

template<class T>
bool pair(View text, T& first, T& second, char separator = '/') {
    const auto pos = text.find(separator);
    T a{}, b{};
    if (pos == View::npos || !number(text.substr(0, pos), a) || !number(text.substr(pos + 1), b))
        return false;
    first = a;
    second = b;
    return true;
}

inline bool single_line(View& line) {
    if (!line.empty() && line.back() == '\n') line.remove_suffix(1);
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    return line.find_first_of("\r\n\0", 0, 3) == View::npos;
}

inline View token(View text) { return text.substr(0, text.find_first_of(" \t\r\n")); }

// A cursor over one log row. Optional fields are optional only if absent.
// Callers check empty() at the end of each supported format.
class Row {
    View rest;
    void skip_space() {
        while (!rest.empty() && (rest.front() == ' ' || rest.front() == '\t')) rest.remove_prefix(1);
    }
public:
    explicit Row(View line) : rest(line) {
        if (!single_line(rest)) rest = {};
        skip_space();
    }
    bool empty() const { return rest.empty(); }
    View peek() const { return token(rest); }
    View take() {
        const auto word = peek();
        rest.remove_prefix(word.size());
        skip_space();
        return word;
    }
    bool has(View key) const {
        return rest.size() > key.size() && rest[key.size()] == '=' && rest.substr(0, key.size()) == key;
    }
    View value(View key) {
        return has(key) ? take().substr(key.size() + 1) : View{};
    }
    template<class T> bool read(View key, T& out) { return number(value(key), out); }
    template<class T> bool optional(View key, T& out) { return !has(key) || read(key, out); }
};

inline bool valid_eta(double seconds) {
    return seconds == -1 || (seconds >= 0 && seconds <= INT32_MAX);
}
}
