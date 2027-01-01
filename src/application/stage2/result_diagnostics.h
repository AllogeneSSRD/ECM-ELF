#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "common/group_order/backends.h"
#include "io/json.h"
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace s2prod {
// Optional diagnostics consume the same verified values as the primary submission.
// The task keeps its original result even if the diagnostic session fails.
inline std::string factor_details(const std::vector<std::string>& factors, const mpz_t modulus,
                                  const std::filesystem::path& gp, unsigned timeout_seconds,
                                  const std::filesystem::path& directory) {
    using ecm_group_order::Integer;
    using ecm_group_order::name;
    using ecm_group_order::Primality;
    using ecm_group_order::Status;
    ecm_diagnostics::Settings settings;
    settings.gp = gp.u8string();
    settings.gp_timeout_ms = uint64_t(timeout_seconds) * 1000;
    ecm_diagnostics::Session session(settings);
    std::set<std::string> unique_primes;
    bool complete = true;
    std::string details = "[";
    size_t ordinal = 0;
    for (const auto& raw : factors) {
        Integer n(raw);
        if (mpz_cmp_ui(n.v, 1) <= 0 || mpz_cmp(n.v, modulus) >= 0 || !mpz_divisible_p(modulus, n.v))
            throw std::runtime_error("engine reported an invalid factor");
        auto result = session.factor(n);
        const auto& value = result.value;
        const bool proven_complete = value.status == Status::Complete && value.all_proven;
        complete = complete && proven_complete;
        std::string status = proven_complete         ? "complete"
                             : value.factors.empty() ? "unresolved"
                                                     : "partial";
        std::string reason = value.reason;
        if (reason.empty() && !proven_complete)
            reason = "primality_unproven";
        // Diagnostic logging is best effort, never admission for publishing raw hits.
        std::string log;
        if (!result.gp_output.empty())
            try {
                std::filesystem::create_directories(directory);
                const auto path = directory / (std::to_string(GetCurrentProcessId()) + "_" +
                                               std::to_string(GetTickCount64()) + "_" +
                                               std::to_string(ordinal) + ".log");
                std::ofstream file(path, std::ios::binary);
                file << result.gp_output;
                if (file)
                    log = path.string();
            } catch (const std::exception&) {
            }
        if (ordinal++)
            details += ',';
        details += "{\"raw\":" + ecm_results::json::quote(raw) +
                   ",\"log\":" + ecm_results::json::quote(log) +
                   ",\"backend\":" + ecm_results::json::quote(result.backend) +
                   ",\"pari_failure\":" + ecm_results::json::quote(result.pari_failure) +
                   ",\"status\":" + ecm_results::json::quote(status) +
                   ",\"reason\":" + ecm_results::json::quote(reason) +
                   ",\"gp_failure\":" + ecm_results::json::quote(result.gp_failure) +
                   ",\"remaining_cofactor\":" + ecm_results::json::quote(value.cofactor.str()) +
                   ",\"prime_powers\":[";
        for (size_t i = 0; i < value.factors.size(); ++i) {
            const auto& part = value.factors[i];
            if (i)
                details += ',';
            const bool proven = part.primality == Primality::Proven;
            if (proven)
                unique_primes.insert(part.prime.str());
            details += "{\"factor\":" + ecm_results::json::quote(part.prime.str()) +
                       ",\"multiplicity\":" + std::to_string(part.exponent) +
                       ",\"proven\":" + (proven ? "true" : "false") +
                       ",\"primality\":" + ecm_results::json::quote(name(part.primality)) + "}";
        }
        details += "]}";
    }
    details += ']';
    std::string primes = "[";
    for (const auto& p : unique_primes) {
        if (primes.size() > 1)
            primes += ',';
        primes += ecm_results::json::quote(p);
    }
    primes += ']';
    return "\"factorization_complete\":" + std::string(complete ? "true" : "false") +
           ",\"prime_factors\":" + primes + ",\"factor_analysis\":" + details;
}
} // namespace s2prod
