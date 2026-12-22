#pragma once
#include "io/stage2_handoff.h"
#include "io/json.h"
#include "ecm/io/results.h"

namespace ecm_handoff {

// SHARED1 has no transaction checksum. Validate its embedded reports before
// the first writer (including Stage1) replaces the original text snapshot.
inline void validate_legacy_reports(const Ledger& ledger) {
    if (!ledger.is_legacy()) return;
    const auto require = [](bool ok) {
        if (!ok) throw std::runtime_error("invalid legacy Stage2 checkpoint report");
    };
    const auto checked = [&](const std::string& report) {
        using namespace ecm_results;
        auto row = json::parse(report);
        const auto status = row.get("status").text();
        require((status == "NF" || status == "F") && row.get("worktype").text() == "ECM" &&
                (status == "F") == !row.get("factors").items.empty() &&
                row.get("checksum").dump() == json::parse(with_result_checksum(report)).get("checksum").dump());
        return row;
    };
    for (const auto& target : ledger.curves) {
        for (const auto& [index, curve] : target.second) {
            const auto row = checked(curve.report);
            const bool hit = row.get("status").text() == "F";
            const bool early = hit && row.get("stage").text() == "1";
            require(row.get("curves").text() == "1" &&
                    row.get(!early && row.has("b2-min") ? "b2-min" : "b1").text() == std::to_string(curve.b2_min) &&
                    row.get(early ? "b1" : "b2").text() == std::to_string(curve.b2));
            if (hit) require(ledger.publications.count("F|" + ecm_results::factor_identity(curve.report)));
        }
    }
    for (const auto& id : ledger.pending) {
        const auto& batch = ledger.publications.at(id).report;
        require(!batch.empty() && batch.back() == '\n');
        std::istringstream stream(batch);
        std::string line;
        while (std::getline(stream, line)) {
            const auto row = checked(line);
            if (row.get("status").text() == "F")
                require(id == "F|" + ecm_results::factor_identity(line) && row.get("curves").text() == "1");
            else
                require(id.compare(0, 3, "NF|") == 0 && row.get("curves").type == 'd' &&
                        row.get("curves").text() != "0");
        }
    }
}
} // namespace ecm_handoff
