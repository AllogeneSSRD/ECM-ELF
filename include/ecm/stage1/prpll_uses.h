#pragma once

#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace ecm_stage1 {

inline constexpr std::string_view prpll_use_keys[] = {
#define ECM_PRPLL_USE(key) #key,
#include "prpll_use_order.def"
#undef ECM_PRPLL_USE
};

inline auto prpll_use_order(std::string_view key) {
    unsigned order=0;
    for (const auto known : prpll_use_keys) {
        if (key==known) break;
        ++order;
    }
    return std::pair{order,key};
}

inline std::string normalize_prpll_uses(std::string_view input) {
    const auto trim = [](std::string_view value) {
        constexpr std::string_view whitespace = " \t\r\n\f\v";
        const auto begin = value.find_first_not_of(whitespace);
        if (begin==value.npos) return std::string_view{};
        return value.substr(begin,value.find_last_not_of(whitespace)-begin+1);
    };
    std::map<std::string_view,std::string_view> settings;
    while (!input.empty()) {
        const auto comma = input.find(',');
        const auto item = trim(input.substr(0,comma));
        input = comma==input.npos ? std::string_view{} : input.substr(comma+1);
        if (item.empty()) continue;
        const auto equals = item.find('=');
        const auto key = trim(item.substr(0,equals));
        const auto value = equals==item.npos ? std::string_view{} : trim(item.substr(equals+1));
        if (key.empty() || key.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")!=key.npos || value.empty())
            throw std::runtime_error("invalid PRPLL -use setting");
        for (const auto ch : value)
            if (ch<'!' || ch>'~') throw std::runtime_error("invalid PRPLL -use value");
        const auto [entry,inserted] = settings.emplace(key,value);
        if (!inserted && entry->second!=value) throw std::runtime_error("conflicting PRPLL -use key: "+std::string(key));
    }
    std::string result;
    const auto append = [&](std::string_view key,std::string_view value) {
        if (!result.empty()) result+=", ";
        result.append(key);
        result+='=';
        result.append(value);
    };
    for (const auto key : prpll_use_keys) {
        const auto option=settings.find(key);
        if (option==settings.end()) continue;
        append(key,option->second);
        settings.erase(option);
    }
    for (const auto& [key,value] : settings) append(key,value);
    return result;
}

} // namespace ecm_stage1
