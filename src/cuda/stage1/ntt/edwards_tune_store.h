#pragma once

#include "../../../common/stage2/planning/tune_portable.h"
#include "io/tune_file.h"
#include <algorithm>
#include <map>
#include "ecm/platform/logging.h"
#include <filesystem>
#include <sstream>
#include <set>
#include <tuple>

// Pure publication and local history for CUDA Edwards. A production
// reader never needs the cache, even for files shared by several GPUs.
namespace ecm_mersenne_ntt::edwards_store {
namespace pt = ecm_stage2::tune::portable;
namespace fs = std::filesystem;
using ecm_stage2::tune::Fields;
using ecm_stage2::tune::uint;
using ecm_stage2::tune::real;

inline fs::path cache(const fs::path& path) {
    return path.parent_path() / "cache" / "tune" / path.filename();
}
inline fs::path history_path(const fs::path& path) {
    auto file=cache(path);
    if (file.extension()==".toml") file.replace_extension();
    file += ".history.toml";
    return file;
}

inline bool managed(const Fields& row) {
    return pt::is_stratified_naf(row) && !pt::stage1_paired(row) &&
           (row.count("quality") || (row.count("sample_target_ms") && row.count("reference_bits")));
}

inline Fields remap(Fields row, const pt::Profile& from, pt::Profile& to) {
    const auto& fields=from.conditions.at(uint(row,"condition"));
    row["condition"]=std::to_string(to.condition(fields));
    row["min_exp"]=std::to_string(pt::stage1_min_exp(row));
    return row;
}

// The scope stores crt/type/p/B1/naf/length/bpw/graph/... . A measured
// graph size by itself does not indicate that the user locked the graph.
inline std::string origin(const Fields& row) {
    if (!row.count("batch_scope")) return "probe";
    if (!pt::edwards_crt_type(row)) return pt::stage1_auto_graph(row) ? "search" : "fixed";
    std::istringstream fields(pt::text(row,"batch_scope"));
    std::string field;
    for (unsigned i=0;i<8;++i)
        if (!std::getline(fields,field,'/')) return "fixed";
    return field=="-1" ? "search" : "fixed";
}

inline void retire(Fields& row) {
    row.erase("batch_search");
    row.erase("batch_roles");
    row.erase("capacity_iter_per_s");
    row["history_candidate"]="1";
}

inline Fields summary(Fields row) {
    if (row.count("quality")) return row;
    const bool fine=row.count("sample_phase") ? uint(row,"sample_phase")==2 : pt::tested_fine(row);
    row["quality"]=pt::quoted(fine ? "fine" : "coarse");
    row["origin"]=pt::quoted(origin(row));
    for (const char* name : {"sample_target_ms","sample_phase","repeats","median_ms","total_device_ms",
            "stddev_seconds","timed_steps","block_steps","sample_pool_steps","sample_nonzero",
            "segments","uniform_digits","carry_bits","budget_bytes","batch_scope","batch_search",
            "batch_roles","capacity_iter_per_s","tested_groups","explicit_batch"})
        row.erase(name);
    pt::validate_stage1_ntt(row);
    return row;
}

inline unsigned spectra(const Fields& row) {
    return row.count("uses") && ecm_stage1::parse_ntt_uses(pt::text(row,"uses"))[
        ecm_stage1::NttUse::MixedThree]==1 ? 3 : 4;
}

// Compare recipes at the same p. Absolute memory measurements include
// p-dependent limb arrays and cannot be compared across reference points.
// The runtime still admits each plan against its exact scratch and fixed costs.
inline bool covers(const Fields& winner,const Fields& other) {
    if (!pt::edwards_crt_type(winner)) {
        // Resume probes compare lengths on the same short tail. A search
        // at another exponent cannot replace just one side of that comparison.
        if (pt::text(other,"origin")=="probe" && pt::text(winner,"origin")!="probe" &&
            uint(winner,"reference_bits")!=uint(other,"reference_bits")) return false;
        // Goldilocks admissions use both measured footprints. A lower-memory
        // recipe remains useful even if a larger plan won on this GPU.
        if (uint(winner,"ntt_memory_bytes")>uint(other,"ntt_memory_bytes") ||
            winner.count("naf_memory_bytes")!=other.count("naf_memory_bytes") ||
            pt::optional_uint(winner,"naf_memory_bytes")>pt::optional_uint(other,"naf_memory_bytes")) return false;
        if (pt::text(other,"origin")=="fixed")
            for (const char* field:{"tile","max_radix_bits","warp_tail","graph_bits"})
                if (uint(winner,field)!=uint(other,field)) return false;
        return true;
    }
    // A runtime probe fills missing fusion variants on a warm start.
    // Keep that evidence until a full search replaces the short probes.
    if (pt::text(winner,"origin")=="probe" && pt::text(other,"origin")=="probe" &&
        uint(winner,"dataflow")!=uint(other,"dataflow")) return false;
    return spectra(winner)<=spectra(other) &&
        (pt::text(other,"origin")!="fixed" || uint(winner,"graph_bits")==uint(other,"graph_bits"));
}

using Key=std::tuple<std::string,std::string,unsigned,unsigned,unsigned,unsigned,unsigned>;
inline Key decision_key(const Fields& row) {
    const auto type=pt::text(row,"ntt_type");
    const unsigned bpw=type==pt::linear_ntt_type ? unsigned(pt::recorded_ntt_bpw(row)) : 0;
    // Never compare different Goldilocks coefficient tiers, even if an old
    // profile recorded a broad packing limit.
    const unsigned tier=type==pt::weighted_ntt_type ? pt::stage1_min_exp(row) : 0;
    return {row.at("condition"),type,unsigned(uint(row,"length")),unsigned(uint(row,"batch")),
            unsigned(uint(row,"naf_window")),bpw,tier};
}

inline std::vector<Fields> select(std::vector<Fields> rows) {
    std::map<Key,std::vector<Fields>> groups;
    for (auto& row:rows) groups[decision_key(row)].push_back(std::move(row));
    std::vector<Fields> result;
    for (auto& [key,group]:groups) {
        const auto rank=[](const Fields& r) {
            return std::make_tuple(pt::text(r,"quality")=="fine",real(r,"iter_per_s"),
                pt::text(r,"origin")=="fixed",uint(r,"max_exp"),4-spectra(r));
        };
        std::sort(group.begin(),group.end(),[&](const Fields& a,const Fields& b) {
            const auto left=rank(a),right=rank(b);
            return left!=right ? left>right : a<b;
        });
        const auto first=result.size();
        for (auto& row:group) {
            // A broad interval can be redundant against the union of several
            // faster intervals. Never bridge a gap or expand a measured cap.
            auto next=uint(row,"min_exp");
            const auto last=uint(row,"max_exp");
            while (next<=last) {
                auto end=next;
                for (size_t i=first;i<result.size();++i) {
                    const auto& best=result[i];
                    if (uint(best,"min_exp")<=next && covers(best,row))
                        end=std::max(end,uint(best,"max_exp")+1);
                }
                if (end==next) break;
                next=end;
            }
            if (next<=last) result.push_back(std::move(row));
        }
    }
    return result;
}

inline pt::Profile history(const fs::path& path) {
    const auto file=history_path(path);
    const auto bytes=ecm_io::read_tune_file(file);
    if (!bytes) return {};
    auto db=pt::Profile::parse(*bytes,false,file);
    if (db.stage1_ntt.empty() || !std::all_of(db.stage1_ntt.begin(),db.stage1_ntt.end(),
            [](const Fields& row){return managed(row) && !row.count("quality") && row.count("sample_target_ms");}))
        throw std::runtime_error("invalid Edwards NTT tune history: "+file.u8string());
    return db;
}

// Caller holds the production writer lock throughout read, merge and
// publication. Replaying a migration after an interrupted write is idempotent.
inline bool import_legacy(pt::Profile& db,pt::Profile& production) {
    // Older writers labelled a fast pilot as fine when they merged the
    // coverage of a slower fine run. Correct only exact, locally provable
    // matches before merging new timings. Leave unrelated copied rows alone.
    std::set<Fields> pilots;
    for (const auto& row:db.stage1_ntt) {
        if (pt::optional_uint(row,"sample_phase")!=1 || !pt::tested_fine(row)) continue;
        auto prior=summary(remap(row,db,production));
        prior["quality"]=pt::quoted("fine");
        pilots.insert(std::move(prior));
    }
    if (!pilots.empty())
        for (auto& row:production.stage1_ntt)
            if (pilots.count(row)) row["quality"]=pt::quoted("coarse");
    bool imported=false;
    for (const auto& row:production.stage1_ntt) {
        if (!managed(row) || row.count("quality")) continue;
        db.update_stage1_ntt(remap(row,production,db));
        imported=true;
    }
    return imported;
}

inline void backup_legacy(const fs::path& path,const ecm_io::TuneFileWriter& writer) {
    auto backup=cache(path);
    backup+=".legacy";
    if (!fs::exists(backup)) {
        auto bytes=writer.read();
        if (!bytes && path.filename()=="tune.toml")
            bytes=ecm_io::read_tune_file(path.parent_path()/"stage2_ecm_tune.toml");
        if (bytes) ecm_io::TuneFileWriter(backup).write(*bytes);
    }
}

inline void publish(const fs::path& path, const ecm_io::TuneFileWriter& writer, pt::Profile& production,
                    pt::Profile& db, bool imported, bool reselect=false) {
    if (db.stage1_ntt.empty()) {
        if (reselect) {
            if (production.samples.empty() && production.ntt.empty() && production.parallel.empty() &&
                production.stage1_ntt.empty() && production.pm1_stage1.empty() &&
                production.edwards_prpll.empty() && production.stage1_probes.empty())
                throw std::runtime_error("no GPU tune records to compact or reselect");
            backup_legacy(path,writer);
            writer.write(production.production_bytes(false));
            ecm_ts_fprintf(stdout,"gpu_tune_compact: stage2_samples=%zu stage2_ntt=%zu parallel=%zu\n",
                production.samples.size(),production.ntt.size(),production.parallel.size());
        }
        return;
    }
    std::vector<Fields> choices;
    for (auto& row:db.stage1_ntt) {
        row["min_exp"]=std::to_string(pt::stage1_min_exp(row));
        if (!row.count("history_candidate")) choices.push_back(summary(remap(row,db,production)));
    }
    auto& rows=production.stage1_ntt;
    // Ordinary updates preserve a copied profile even when local history
    // is incomplete. Explicit reselect rebuilds groups with local evidence.
    std::set<Key> rebuild;
    if (reselect && !imported)
        for (const auto& row:choices) rebuild.insert(decision_key(row));
    for (const auto& row:rows)
        if (managed(row) && row.count("quality") && !rebuild.count(decision_key(row)))
            choices.push_back(row);
    const auto before=std::count_if(rows.begin(),rows.end(),managed);
    rows.erase(std::remove_if(rows.begin(),rows.end(),managed),rows.end());
    auto selected=select(std::move(choices));
    if (selected.empty()) throw std::runtime_error("no publishable Edwards NTT results");
    rows.insert(rows.end(),selected.begin(),selected.end());
    const auto output=production.production_bytes(false);
    const auto file=history_path(path);
    if (imported) backup_legacy(path,writer);
    if (!reselect || imported) ecm_io::TuneFileWriter(file).write(db.serialize(false));
    writer.write(output);
    if (reselect || imported)
        ecm_ts_fprintf(stdout,"stage1_ntt_publish: edwards_rows=%zu->%zu history_rows=%zu history=%s\n",
            size_t(before),selected.size(),db.stage1_ntt.size(),file.u8string().c_str());
}
} // namespace ecm_mersenne_ntt::edwards_store
