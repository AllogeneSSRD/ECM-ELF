#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ecm_cpu_tune {
using ThreadCounts = std::array<unsigned, 2>;

struct ThreadLayout {
    ThreadCounts threads{}, smt_extra{};
    std::string logical_cpus;
};

struct CpuIdentity {
    std::string name, supported;
};

CpuIdentity cpu_identity(std::string_view description);

struct Key {
    CpuIdentity cpu;
    std::string gw_version;
    ThreadLayout layout;
    bool mersenne = false;
    uint64_t width = 0, b1 = 0, b2 = 0;
};

enum class Backend { gwpoly, eds_gw };

struct Candidate {
    uint64_t d = 0, poly_size = 0, fft_length = 0, fft_exponent = 0, max_exponent = 0;
    unsigned f_tree_splits = 0;
    double planned_mib = 0;
    std::string fft_layout, isa;
    uint64_t actual_b2 = 0; // Runtime candidate only; persisted in Key::b2.
    Backend backend = Backend::gwpoly;
    uint64_t eds_length = 0;
    unsigned eds_lanes = 0, eds_cache = 0;
    unsigned eds_lane_plan = 0; // 1 when lane count and cache are confirmed by execution.
};

inline std::string_view fft_identity(std::string_view layout) {
    constexpr std::string_view marker=", tune_impl=";
    const auto at=layout.find(marker);
    return at==layout.npos ? std::string_view{} : layout.substr(at+marker.size());
}

// Candidates are already admitted for this modulus and budget. The static
// planner's winner comes first and breaks ties in exploration and selection.
std::optional<std::size_t> select(const std::filesystem::path&, const Key&, const std::vector<Candidate>&,
                                  uint64_t min_repeats, bool explore, double* measured_seconds = nullptr);
struct TimingAnchor {
    Candidate plan;
    double seconds=0, distance=0;
};
struct MeasuredTiming {
    Candidate plan;
    double seconds = 0, standard_error = 0;
    uint64_t repeats = 0;
    bool operator==(const MeasuredTiming&) const;
};
struct AutoTimings {
    double exact=0;
    std::optional<MeasuredTiming> stable_exact;
    std::array<std::optional<TimingAnchor>,2> nearby;
};
// Exact timings, nearby EDS-GW anchors, and measured endpoints share a snapshot.
struct AutoTimingProfile {
    std::function<AutoTimings(const Key&,const Candidate&,double budget_mib)> lookup;
    std::function<std::vector<MeasuredTiming>(const Key&,Backend,double budget_mib,
                                          uint64_t minimum,uint64_t maximum)> endpoints;
};
AutoTimingProfile auto_timings(const std::filesystem::path&,uint64_t min_repeats,double tolerance);
AutoTimingProfile parse_auto_timings(const std::string&,uint64_t min_repeats,double tolerance);

void observe(const std::filesystem::path&, const Key&, const Candidate&, double seconds,
             uint64_t sample_limit);
} // namespace ecm_cpu_tune
