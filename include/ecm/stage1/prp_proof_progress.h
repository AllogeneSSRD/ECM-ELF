// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include <cmath>
#include "ecm/platform/log_scan.h"
#include <cstdint>
#include <string>
#include <utility>

namespace ecm_prpcf {
// Reading X_p, exact division and opening the device are fixed costs for a
// given plan. The base-3 power consumes the bits following the leading one.
struct PreparationCost {
    double fixed = 0, power = 0;
    double seconds(unsigned bits, uint64_t sample_bits, double scale) const {
        if (bits<2 || sample_bits<2 || power<=0 || fixed<0) return (fixed+power)*scale;
        return fixed + power * scale * (bits-1)/(sample_bits-1);
    }
};

inline double prp_cost(double p) { return p * std::log2(p) * std::log2(std::log2(p)); }

// The GUI can display an immediate event. Only complete, timestamped samples
// are eligible to drive the scheduler across process restarts.
struct ProofSample {
    unsigned done = 0, total = 0, p = 0, power = 0, batch = 0, factor_bits = 0;
    unsigned resumed = 0, level = 0, level_done = 0, level_total = 0;
    double fold_eta = -1;
    double elapsed = 0, eta = -1, prep = 0, fold = 0, test = 0, prep_eta = -1;
    uint64_t at = 0;
    int ran_chain = -1; // Older logs do not distinguish a cached endpoint.
    std::string phase, backend;

    bool parse(std::string_view line) {
        ProofSample sample;
        if (!sample.read(line)) {
            *this = ProofSample{};
            return false;
        }
        *this = std::move(sample);
        return true;
    }

private:
    bool read(std::string_view line) {
        ecm_log::Row row(line);
        if (row.take() != "prp_proof:") return false;
        const auto stage = row.value("phase");
        if (stage != "prepare" && stage != "fold" && stage != "verify" && stage != "complete") return false;
        phase = stage;
        if (!ecm_log::pair(row.value("done"), done, total) || !total || done > total ||
            !row.read("p", p) || p < 3 || p > INT32_MAX ||
            !row.read("power", power) || !power || power > 10 ||
            !row.read("batch", batch) || !batch || batch > 512 ||
            !row.read("elapsed", elapsed) || elapsed < 0 ||
            !row.read("ETA", eta) || !ecm_log::valid_eta(eta)) return false;

        // Older writers ended the row between groups. Never accept a partial group.
        if (row.empty()) return true;
        const auto device = row.value("backend");
        if (device != "cpu" && device != "cuda" && device != "opencl" &&
            !(device == "pending" && stage == "prepare")) return false;
        backend = device;
        if (row.empty()) return true;
        if (!row.read("prep", prep) || prep < 0 || !row.read("fold", fold) || fold < 0 ||
            !row.read("at", at)) return false;
        if (row.empty()) return true;
        if (!row.read("factor_bits", factor_bits) || factor_bits > p ||
            !row.read("test", test) || test < 0 || test > prep) return false;
        if (row.empty()) return true;
        if (!row.read("prep_eta", prep_eta) || !ecm_log::valid_eta(prep_eta)) return false;
        if (row.empty()) return true;
        if (!row.read("chain", ran_chain) || ran_chain < 0 || ran_chain > 1) return false;
        if (row.empty()) return true;

        unsigned target = 0;
        if (!row.read("resumed", resumed) || resumed > power ||
            !ecm_log::pair(row.value("level"), level, target) || target != power || level > power ||
            !ecm_log::pair(row.value("level_done"), level_done, level_total) || level_done > level_total ||
            !row.read("fold_eta", fold_eta) || !ecm_log::valid_eta(fold_eta) || !row.empty()) return false;
        if (phase != "fold") return !level && !level_total && !level_done;
        if (!level) return false;
        const bool imported = total == 2 * power;
        const unsigned end = imported ? 2 * level : (1u << level) - 1 + level;
        return total == (imported ? 2 * power : (1u << power) - 1 + power) &&
               level_total == (imported ? 2 : (1u << (level - 1)) + 1) &&
               done == end - level_total + level_done;
    }
};
}
