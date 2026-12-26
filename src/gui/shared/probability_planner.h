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

} // namespace ecmgui::probability_ui
