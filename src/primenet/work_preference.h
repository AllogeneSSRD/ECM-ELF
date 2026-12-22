#pragma once
#include <stdexcept>
#include <string_view>

namespace primenet {
// po.w selects a preference. ga.w identifies only the family. The kf and
// dc fields determine which variant the server actually allocated.
enum class WorkFamily { Ecm, Prp };

struct AssignmentKind {
    WorkFamily family;
    bool cofactor;
    bool double_check;

    constexpr const char *name() const {
        if (family == WorkFamily::Ecm)
            return cofactor ? "ECM-CF" : "ECM";
        if (cofactor)
            return double_check ? "PRPCF-DC" : "PRPCF";
        return double_check ? "PRPDC" : "PRP";
    }
};

struct WorkPreference {
    int code;
    AssignmentKind assignment;
    bool requires_stage2;
    bool allow_manual_cold_fetch;

    constexpr bool accepts(AssignmentKind actual, std::string_view guard) const {
        if (guard == "off")
            return true;
        if (assignment.family != actual.family)
            return false;
        if (guard == "normal")
            return true;
        return guard == "strict" && assignment.cofactor == actual.cofactor &&
               assignment.double_check == actual.double_check;
    }
};

inline constexpr WorkPreference work_preferences[] = {
    {5,   {WorkFamily::Ecm, false, false}, true,  false},
    {8,   {WorkFamily::Ecm, true,  false}, true,  false},
    {150, {WorkFamily::Prp, false, false}, false, true},
    {151, {WorkFamily::Prp, false, true},  false, true},
    {160, {WorkFamily::Prp, true,  false}, false, true},
    {161, {WorkFamily::Prp, true,  true},  false, true},
};

inline constexpr const WorkPreference &work_preference(int code) {
    for (const auto &entry : work_preferences)
        if (entry.code == code)
            return entry;
    throw std::invalid_argument("unsupported PrimeNet work_preference");
}
} // namespace primenet
