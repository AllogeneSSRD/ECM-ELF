#pragma once
#include "io/toml_file.h"
#include "io/files.h"
#include "io/json.h"
#include <string_view>

namespace primenet {
inline constexpr std::string_view identity_characters =
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-@+,./:()<>=! ";

inline std::filesystem::path state_dir(const std::string &path, bool live) {
    auto dir = std::filesystem::weakly_canonical(std::filesystem::absolute(std::filesystem::u8path(path)));
    dir += live ? ".primenet" : ".primenet-sim";
    return dir;
}
inline void validate_online_names(const std::string &user, const std::string &computer) {
    for (const auto *s : {&user, &computer}) {
        if (s->empty() || s->size() > 20 ||
            s->find_first_not_of(identity_characters) != s->npos)
            throw std::runtime_error(
                "PrimeNet requires 1 to 20 permitted ASCII characters for the login ID and computer");
    }
}
inline std::string account_fingerprint(const ecm_results::json::Value &state, const std::string &login) {
    // Local consistency check. Do not duplicate the login ID in the journal.
    return std::to_string(ecm_io::fingerprint(state.get("guid").text() + "\n" + ecm_config::lower(login)));
}

inline void check_identity(const ecm_results::json::Value &state, const std::string &user,
                           const std::string &computer, const std::string &login) {
    // Until the first successful registration, allow the login and computer
    // name to be corrected without losing the machine GUID or history cutoff.
    const auto previous = state.get("user").text();
    if (!state.has("application") && !state.has("account_fingerprint") &&
        !state.has("registration_profile") && state.get("registered").text("0") == "0" &&
        state.get("jobs").members.empty() && state.get("outbox").members.empty() && previous == user)
        return;

    // Legacy confirmed journals used [shared].user for the login.
    const bool matches = state.has("account_fingerprint")
                             ? state.get("account_fingerprint").text() == account_fingerprint(state, login)
                             : ecm_config::lower(previous) == ecm_config::lower(login);
    if (!matches || state.get("computer").text() != computer)
        throw std::runtime_error(
            "PrimeNet identity changed. Use a separate configuration for a new registration.");
}

inline void check_registration(const ecm_config::TomlFile &draft) {
    const bool live = draft.get("primenet", "transport") == "https";
    const auto user = draft.get("shared", "user");
    const auto computer = draft.get("shared", "computer");
    auto login = draft.get("primenet", "user_id");
    if (login.empty())
        login = user;
    if (live)
        validate_online_names(login, computer);
    auto dir = state_dir(draft.path(), live);
    const auto state = dir / "state.json";
    if (std::filesystem::exists(state))
        check_identity(ecm_results::json::parse(ecm_io::read_file(state)), user, computer, login);
}
} // namespace primenet
