#pragma once
#include "io/json.h"
#include <string>

namespace ecmgui {
// Presentation only: preserve the full proof metadata in the analysis result.
inline std::string order_factorization(const ecm_results::json::Value& result, bool point) {
    std::string value;
    for (const auto& factor : result.get(point ? "point_factors" : "group_factors").items) {
        if (!value.empty()) value += " × ";
        value += factor.get("prime").text();
        const auto exponent = factor.get("exponent").text();
        if (exponent != "1") value += "^" + exponent;
    }
    const auto cofactor = result.get("cofactor").text();
    if (!point && !cofactor.empty() && cofactor != "1") {
        if (!value.empty()) value += " × ";
        value += "[" + cofactor + "]";
    }
    if (value.empty() && result.get(point ? "point_order" : "group_order").text() == "1") value = "1";
    return value;
}

inline bool order_succeeded(const ecm_results::json::Value& result, const std::string& error) {
    return error.empty() && result.get("status").text() == "complete";
}

inline std::string order_input_factorization(const ecm_results::json::Value& result) {
    ecm_results::json::Value input;
    input.type = 'o';
    input.set("group_factors", result.get("input_factors"));
    input.set("cofactor", result.get("input_cofactor"));
    return order_factorization(input, false);
}

inline bool order_native_limited(const ecm_results::json::Value& result) {
    const auto backend = result.get("backend").text();
    const bool local = backend == "native" || backend == "pari" || backend == "elkies" || backend == "gmp";
    if (local && result.get("status").text() == "resource_limit") return true;
    for (const auto& component : result.get("components").items)
        if (order_native_limited(component)) return true;
    return local && result.has("input_cofactor") && result.get("input_cofactor").text() != "1";
}
} // namespace ecmgui
