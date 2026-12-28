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
    unsigned curve_workers = 1;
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
};

inline std::string_view fft_identity(std::string_view layout) {
    constexpr std::string_view marker=", tune_impl=";
    const auto at=layout.find(marker);
    return at==layout.npos ? std::string_view{} : layout.substr(at+marker.size());
}

// Candidates are already admitted for this modulus and budget. The static
// planner's winner comes first and breaks ties in exploration and selection.
struct SamplingPolicy {
    uint64_t repeat_min = 3, repeat_max = 10;
    double time_gap = .10;
    bool close(double a,double b)const;
};
std::optional<std::size_t> select(const std::filesystem::path&, const Key&, const std::vector<Candidate>&,
                                  const SamplingPolicy&, bool explore, double* measured_seconds = nullptr);
struct TimingAnchor {
    Candidate plan;
    double seconds=0, distance=0;
};
struct MeasuredTiming {
    Candidate plan;
    double seconds = 0;
    uint64_t repeats = 0;
    bool operator==(const MeasuredTiming&) const;
};
struct AutoTimings {
    double exact=0;
    uint64_t repeats=0;
    // Sorted by distance. The closest historical entry may fail revalidation.
    std::array<std::vector<TimingAnchor>,2> nearby;
};
// Exact timings, nearby EDS-GW anchors, and measured endpoints share a snapshot.
struct AutoTimingProfile {
    std::function<AutoTimings(const Key&,const Candidate&,double budget_mib)> lookup;
    // Raw candidates only. Reconstruct each plan under the current budget before use.
    std::function<std::vector<MeasuredTiming>(const Key&,Backend,uint64_t minimum,uint64_t maximum)> endpoints;
};
AutoTimingProfile auto_timings(const std::filesystem::path&,uint64_t repeat_min);
AutoTimingProfile parse_auto_timings(const std::string&,uint64_t repeat_min);

void observe(const std::filesystem::path&, const Key&, const Candidate&, double seconds,
             uint64_t sample_limit, double slot_seconds = 0);

struct TopologyQuery {
    unsigned curve_workers = 1;
    Candidate plan;
    double budget_mib = 0;
};
struct TopologyTiming {
    unsigned curve_workers = 1;
    double best_seconds = 0;
    double slot_seconds = 0;
    uint64_t repeats = 0;
    uint64_t any_repeats = 0; // Highest repeat count of any budget-fitting plan for this topology.
};
std::vector<TopologyTiming> query_topologies(const std::filesystem::path&, const Key&,
                                             const std::vector<TopologyQuery>&,
                                             uint64_t repeat_min, bool exact_plan_only);

struct RefreshResult {
    std::size_t scanned = 0, merged = 0, verified = 0, updated = 0, memory_updated = 0;
    std::size_t missing_inputs = 0, unmatched_plans = 0;
};
RefreshResult refresh(const std::filesystem::path&, uint64_t memory_mib, int (*stop)() = nullptr);
} // namespace ecm_cpu_tune
