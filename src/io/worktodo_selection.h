#pragma once

#include "io/config_format.h"
#include "io/prp_assignment.h"

#include <charconv>
#include <cstddef>
#include <istream>
#include <string>
#include <string_view>

enum class WorktodoReadResult { Task, Empty, Error };
enum class WorktodoStage { Any = 0, Stage1 = 1, Stage2 = 2 };

struct WorktodoSelection {
    ecm_config::QueueOrder priority{};
    int skip = 0;     // 0=none, 1=Stage1, 2=Stage2
};

namespace ecm_queue {
// Slots use canonical decimal numbers. A decimal mantissa (1.5e6) stays intact.
inline unsigned checkpoint_slot(std::string_view text) {
    if (text.empty() || text.front() == '0') return 0;
    unsigned slot = 0;
    const auto end = text.data() + text.size();
    const auto r = std::from_chars(text.data(), end, slot);
    return r.ec == std::errc{} && r.ptr == end && slot >= 2 ? slot : 0;
}

inline std::string save_b1_token(const std::string& stem, size_t underscore) {
    auto token = stem.substr(underscore + 1);
    const auto dot = token.rfind('.');
    if (dot == token.npos || !checkpoint_slot(std::string_view(token).substr(dot + 1))) return token;
    const auto base = token.substr(0, dot);
    const auto target = underscore ? stem.rfind('_', underscore - 1) : stem.npos;
    // Integer B1 followed by .N is ambiguous with legacy decimal bounds.
    // Reserve this spelling for the standard m<exponent>/bit<width> names.
    if (base.find_first_of("eE.") != base.npos || (target != stem.npos &&
        (stem.compare(target+1, 1, "m") == 0 || stem.compare(target+1, 3, "bit") == 0)))
        return base;
    return token;
}

enum class LineKind { Task, Comment, Header, ForeignBracket };

inline std::string task_text(const std::string& raw) {
    const std::size_t offset = raw.compare(0, 3, "\xef\xbb\xbf") == 0 ? 3 : 0;
    return ecm_config::trim(raw.substr(offset));
}

// A foreign bracket line leaves the preceding worker section in effect.
inline LineKind classify_line(const std::string& raw, int* section, int* header) {
    const auto text = task_text(raw);
    bool bracket = false;
    const int worker = ecm_config::worker_header(text, &bracket);
    if (worker > 0) {
        if (header)
            *header = worker;
        if (section)
            *section = worker;
        return LineKind::Header;
    }
    if (bracket)
        return LineKind::ForeignBracket;
    return text.empty() || text.front() == '#' ? LineKind::Comment : LineKind::Task;
}

inline bool worker_matches(int section, int worker) {
    return worker <= 0 || section == worker;
}

inline constexpr std::string_view stage2_prefix = "ECMSTAGE2=";
inline constexpr std::string_view stage2_n_prefix = "ECMSTAGE2N=";
inline constexpr std::string_view stage2_part_prefix = "ECMSTAGE2PART=";

inline bool stage2_from_save(std::string_view text) {
    return text.substr(0, stage2_n_prefix.size()) == stage2_n_prefix;
}

inline WorktodoStage task_stage(std::string_view text) {
    // Prime95 and unknown rows go to Stage1 for parsing and diagnostics.
    return text.substr(0, stage2_prefix.size()) == stage2_prefix || stage2_from_save(text) ||
           text.substr(0, stage2_part_prefix.size()) == stage2_part_prefix
               ? WorktodoStage::Stage2 : WorktodoStage::Stage1;
}

inline ecm_config::QueueKind task_kind(std::string_view text) {
    using Kind = ecm_config::QueueKind;
    if (task_stage(text) == WorktodoStage::Stage2) return Kind::Stage2;
    if (ecm_prpcf::is_assignment(text)) {
        const auto sep = text.find(';');
        if (sep != text.npos) text = ecm_prpcf::trim(text.substr(sep + 1));
        return ecm_prpcf::upper(text.substr(0, 5)) == "PRPDC" ? Kind::PrpDC : Kind::Prp;
    }
    if (ecm_prpcf::upper(text.substr(0, 8)) == "PMINUS1=") return Kind::Pminus1;
    if (text.substr(0, 4) == "ECM=" || text.substr(0, 5) == "ECM2=" || text.substr(0, 10) == "ECMSTAGE1=")
        return Kind::Stage1;
    return Kind::Other;
}

inline WorktodoReadResult read_next_task(std::istream& input, int worker, WorktodoSelection selection,
                                         WorktodoStage consumer, std::string& line,
                                         std::size_t* source_line = nullptr,
                                         bool allow_pm1_stage2 = false) {
    line.clear();
    int section = 1;
    std::string selected, raw;
    std::size_t number = 0, selected_number = 0;
    unsigned best = ecm_config::QueueOrder::last + 1;
    while (std::getline(input, raw)) {
        ++number;
        if (best == 0 || classify_line(raw, &section, nullptr) != LineKind::Task || !worker_matches(section, worker))
            continue;
        auto task = task_text(raw);
        const auto kind = task_kind(task);
        const auto effective_stage = (allow_pm1_stage2 && kind == ecm_config::QueueKind::Pminus1)
                                         ? WorktodoStage::Stage2
                                         : task_stage(task);
        if (selection.skip == static_cast<int>(effective_stage))
            continue;
        const auto rank = selection.priority.rank(kind);
        if (rank < best) {
            selected = std::move(task);
            selected_number = number;
            best = rank;
        }
    }
    if (input.bad())
        return WorktodoReadResult::Error;
    if (selected.empty())
        return WorktodoReadResult::Empty;
    const auto selected_stage = (allow_pm1_stage2 && task_kind(selected) == ecm_config::QueueKind::Pminus1)
                                    ? WorktodoStage::Stage2
                                    : task_stage(selected);
    if (consumer != WorktodoStage::Any && selected_stage != consumer)
        return WorktodoReadResult::Empty;
    line = selected;
    if (source_line)
        *source_line = selected_number;
    return WorktodoReadResult::Task;
}
} // namespace ecm_queue
