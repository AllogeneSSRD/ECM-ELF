#pragma once
#include "probability_model.h"
#include "probability_presets.h"
#include "worker_controller.h"
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ecmgui::probability_ui {

struct AnyFactorPoint {
    double bits = 0;
    double probability = 0;
    double approximation = 0;
};

struct AnyFactorEstimate {
    enum class Status { Unavailable, Available, Zero };
    enum class Method { None, TrialRange, EcmIntegral };
    Status status = Status::Unavailable;
    Method method = Method::None;
    const char* reason = nullptr;
    double lower_bits = 0, upper_bits = 0;
    double effective_lower_bits = 0;
    double reference_bits = 0, marker_bits = 0;
    double expected_count = 0;
    double at_least_one = 0, exact_one = 0, two_or_more = 0;
    bool cofactor_capped = false;
    bool lower_clamped_by_p = false;
    bool tf_unknown_used_ecm = false;
    bool composite_note = false;
    bool already_sufficient = false;
    bool has_marker = false;
    std::vector<AnyFactorPoint> curve;
};

struct ProbabilityPlan {
    enum class Mode { Batch, Target, Increase } mode = Mode::Batch;
    enum class History { None, Level, Batches } history = History::None;
    enum class Trial { Unknown, None, Known } trial = Trial::Unknown;
    enum class Goal { Level, Trial } goal = Goal::Level;
    std::string exponent, factors;
    static constexpr double default_tf_depth = 68;
    double tf_depth = default_tf_depth, tf_target = 0, tf_increase = 0, level_increase = 5;
    TLevelSolve solve = TLevelSolve::Curves;

    static double display_level(double bits, bool digits, bool increase = false);
    static double input_level(double value, bool digits, bool increase = false);
};

struct ProbabilityOutput {
    Result probability_result;
    TLevelResult t_level_result;
    bool probability_ready = false, t_level_ready = false;
    std::string error;
    std::optional<double> planned_tf;
    std::optional<double> specified_total;
    AnyFactorEstimate any_factor;
};

struct ProbabilityTask {
    int worker = 0, profile = 0;
    size_t line = 0;
    unsigned exponent = 0, curves = 0;
    double b1 = 0, b2 = 0;
    std::string factors;
};

bool valid_factors(std::string_view list);
const char* validate_context(const ProbabilityPlan& plan);
bool read_batch(const std::string& row, ProbabilityTask& task);
std::vector<ProbabilityTask> read_probability_tasks(const std::vector<WorkerView>& workers, bool& incomplete);
void calculate_snapshot(const ProbabilityPlan& plan, Request factor, TLevelRequest level, ProbabilityOutput& out);

enum class Pm1Solve { Forward, B1, B2 };

struct Pm1Request {
    std::string exponent = "19402879";
    std::string factors;
    int64_t k = 1;
    int base = 2;
    int64_t c = -1;
    double b1 = 2000000.0;
    double b2 = 2582099520.0;
    double b2_ratio = 1291.0498;
    bool stage2 = true;
    bool ratio_mode = false;
    bool use_tf = true;
    double tf_bits = 68.0;
    bool use_ecm_t_level = false;
    double ecm_t_level_bits = 0.0;
    Pm1Solve solve = Pm1Solve::Forward;
    double target_probability = 0.15;
};

struct Pm1SizePoint {
    double bits = 0;
    double stage1 = 0;
    double combined = 0;
    double weighted_combined = 0;
};

struct Pm1SweepPoint {
    double x = 0;
    double stage1 = 0;
    double combined = 0;
};

struct Pm1Result {
    Pm1Request request;
    double resolved_b1 = 0;
    double resolved_b2 = 0;
    double take_away_bits = 0;
    double lower_bits = 0;
    double effective_lower_bits = 0;
    double upper_bits = 0;
    double expected_count_s1 = 0;
    double expected_count = 0;
    double prob_stage1 = 0;
    double prob_combined = 0;
    double prob_stage2_gain = 0;
    double prob_stage2_conditional = 0;
    double exact_one = 0;
    double two_or_more = 0;
    double solved_value = 0;
    double residual = 0;
    bool lower_bound_sufficient = false;
    bool cofactor_capped = false;
    bool lower_clamped_by_p = false;
    std::string error;
    std::vector<Pm1SizePoint> by_size;
    std::vector<Pm1SweepPoint> sweep;
    std::string csv;
};

struct Pm1Task {
    int worker = 0;
    size_t line = 0;
    bool pfactor = false;
    int64_t k = 1, c = -1;
    int base = 2;
    uint64_t exponent = 0;
    double b1 = 0, b2 = 0, tf_bits = 0;
    std::string factors;
};

std::vector<Pm1Task> read_pm1_tasks(const std::vector<WorkerView>& workers, bool& incomplete);
Pm1Result calculate_pm1(const Pm1Request& request);

} // namespace ecmgui::probability_ui
