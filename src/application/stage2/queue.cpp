#include "io/files.h"
#include "sync/handoff_balance.h"
#include "sync/stage2.h"
#include "io/exclusive_lease.h"
#include "io/config.h"
#include "io/stage2_migration.h"
// Backend-independent worktodo ownership, checkpoint recovery and publication.
#include "task.h"
#include "gpu_backend.h"
#include "common/stage2/input.h"
#include "process.h"
#include "platform/compute_log.h"
#include "common/stage2/modulus.h"
#include "ecm/io/stage2_checkpoint.h"
#include "ecm/platform/fingerprint.h"
#include "ecm/platform/log_file.h"
#include "ecm/platform/logging.h"
#include "ecm/platform/program_version.h"
#include "ecm/io/results.h"
#include "io/json.h"
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <sstream>
#include <string_view>
#ifndef _WIN32
#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif
namespace s2prod {
namespace {
fs::path fatal_log;
int fatal_log_worker=1;
uint64_t fatal_log_max_kb=0;

// The journal is append-only once opened. Reserve disjoint high offsets
// for transient execution locks; no lock bytes are written to the file.
class ExecutionLocks {
    static constexpr uint64_t base = UINT64_C(1) << 62;
#ifdef _WIN32
    Handle file_;
#else
    int file_ = -1;
#endif
public:
    explicit ExecutionLocks(const fs::path& path) {
#ifdef _WIN32
        file_.value=CreateFileW(path.c_str(),GENERIC_READ|GENERIC_WRITE,FILE_SHARE_READ|FILE_SHARE_WRITE,
                                nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
        if(file_.value==INVALID_HANDLE_VALUE)
#else
        file_=::open(path.c_str(),O_RDWR|O_CLOEXEC);
        if(file_<0)
#endif
            throw std::runtime_error("cannot open Stage2 checkpoint for locking: "+path.u8string());
    }
    ExecutionLocks(const ExecutionLocks&) = delete;
    ExecutionLocks& operator=(const ExecutionLocks&) = delete;
    ~ExecutionLocks() {
#ifndef _WIN32
        close(file_);
#endif
    }
    bool claim(uint64_t record) {
        if(!record || record>=base/2)throw std::runtime_error("Stage2 record outside lock range");
        return acquire(base+record);
    }
    bool direct(const std::string& id) {
        return acquire(base+base/2+(ecm_io::fingerprint(id)%(base/2-1)));
    }
private:
    bool acquire(uint64_t offset) {
#ifdef _WIN32
        OVERLAPPED range{};
        range.Offset=static_cast<DWORD>(offset);
        range.OffsetHigh=static_cast<DWORD>(offset>>32);
        if(LockFileEx(file_.value,LOCKFILE_EXCLUSIVE_LOCK|LOCKFILE_FAIL_IMMEDIATELY,0,1,0,&range))return true;
        if(GetLastError()==ERROR_LOCK_VIOLATION)return false;
#elif defined(F_OFD_SETLK)
        struct flock range{};
        range.l_type=F_WRLCK;
        range.l_whence=SEEK_SET;
        range.l_start=static_cast<off_t>(offset);
        range.l_len=1;
        if(fcntl(file_,F_OFD_SETLK,&range)==0)return true;
        if(errno==EACCES || errno==EAGAIN)return false;
#else
        // Traditional process locks disappear on unrelated descriptor closes.
        // Serialize this save on systems without open-file-description locks.
        (void)offset;
        if(flock(file_,LOCK_EX|LOCK_NB)==0)return true;
        if(errno==EWOULDBLOCK || errno==EAGAIN)return false;
#endif
        throw std::runtime_error("cannot lock Stage2 checkpoint range");
    }
};

class QueueStopHandler {
#ifndef _WIN32
    struct sigaction old_int_{}, old_term_{};
#endif
public:
    QueueStopHandler() {
#ifdef _WIN32
        if(!SetConsoleCtrlHandler(console_control, TRUE))
            throw std::runtime_error("cannot install console stop handler");
#else
        struct sigaction action{};
        action.sa_handler = console_control;
        sigemptyset(&action.sa_mask);
        sigaddset(&action.sa_mask, SIGINT);
        sigaddset(&action.sa_mask, SIGTERM);
        if(sigaction(SIGINT, &action, &old_int_) != 0)
            throw std::runtime_error("cannot install Stage2 SIGINT handler");
        if(sigaction(SIGTERM, &action, &old_term_) != 0) {
            sigaction(SIGINT, &old_int_, nullptr);
            throw std::runtime_error("cannot install Stage2 SIGTERM handler");
        }
#endif
    }
    ~QueueStopHandler() {
#ifdef _WIN32
        SetConsoleCtrlHandler(console_control, FALSE);
#else
        sigaction(SIGTERM, &old_term_, nullptr);
        sigaction(SIGINT, &old_int_, nullptr);
#endif
    }
};

void append_log(const fs::path &path,const std::string &message,int worker,uint64_t max_kb) {
    if(max_kb)ecm_append_worker_log(path,worker,max_kb,message.empty()?"\n":message);
    else append(path,ecm_format_worker_log_lines(message,worker));
}

void append_finished(const fs::path &path,const std::string &marker,
                     const std::string &task,const std::string &run={}) {
    // Stage1 uses this same domain for its finished file replacement. Keep
    // the Stage2 marker check and append within one lock for both stages.
    if(path.has_parent_path())fs::create_directories(path.parent_path());
    ecm_io::FileLock lock(path.u8string(),ecm_io::FileLockDomain::QueueEdit);
    if(run.empty() || !stage2_queue::finished_written(path,run,task))
        ecm_io::append_durable_line(path,marker+'\n'+task);
}
}

void append_fatal_log(const std::string& message) {
    if(!fatal_log.empty())append_log(fatal_log,message,fatal_log_worker,fatal_log_max_kb);
}
namespace {
std::string checkpoint_nf_key(const Record& r, const std::string& b2) {
    return ecm_stage2::sha256_text(r.n+"|"+std::to_string(r.sigma)+"|"+
        std::to_string(r.b1)+"|"+b2+(r.edwards?"|ed":r.param==3?"|mont3":"|mont0"));
}

void publish_outcomes(stage2_queue::State& state, const fs::path& progress, bool final = false) {
    const auto save = [&] { state.save(progress); };
    const auto path = fs::u8path(state.submission_path);
    while (state.published_factors < state.factors.size()) {
        const auto& factor = state.factors[state.published_factors];
        const auto key = ecm_results::factor_identity(factor);
        const bool duplicate = std::any_of(state.factors.begin(),
            state.factors.begin() + state.published_factors, [&](const auto& previous) {
                return ecm_results::factor_identity(previous) == key;
            });
        const auto acknowledge = [&] {
            ++state.published_factors;
            save();
        };
        if (duplicate && !state.append.pending)
            acknowledge();
        else
            ecm_results::append_checkpointed(path, factor + '\n', state.append, save,
                                             acknowledge, state.adopt_v5);
    }
    if (!final || state.nf_keys.empty() || state.nf_published)
        return;
    if (state.final_nf.empty()) {
        state.final_nf = ecm_results::aggregate_nf(state.latest_nf, state.nf_keys.size());
        save();
    }
    ecm_results::append_checkpointed(path, state.final_nf + '\n', state.append, save, [&] {
        state.nf_published = true;
        save();
    }, state.adopt_v5);
}

void publish_one(ecm_handoff::Ledger& ledger,const fs::path& progress,const std::string& id) {
    if(!ledger.pending.count(id))return;
    auto& item=ledger.publications.at(id);
    // Never wait for an output writer while holding the journal gate.
    // Replay under the destination lock before using a possibly stale cursor.
    const auto save=[&] {
        const ecm_io::FileLock lock(progress.u8string());
        ledger.refresh(progress);
        ledger.commit_publication(progress,id);
    };
    ecm_results::append_checkpointed(fs::u8path(item.path),item.report,item.append,save,[&] {
        item.published=true;
        item.report.clear();
        save();
    },false,[&] {
        const ecm_io::FileLock lock(progress.u8string());
        ledger.refresh(progress);
        return ledger.pending.count(id)!=0;
    });
}

void publish_direct(ecm_handoff::Ledger& ledger,const fs::path& progress,const std::string& scope) {
    // The append callbacks erase the acknowledged item. Copy the key first.
    auto it=ledger.pending.lower_bound(scope);
    while(it!=ledger.pending.end() && it->compare(0,scope.size(),scope)==0) {
        const auto id=*it++;
        publish_one(ledger,progress,id);
    }
}

void store_shared_curve(ecm_handoff::Ledger& ledger,const fs::path& progress,const std::string& scope,
                        const std::string& submission,const Record& record,const std::string& outcome) {
    const auto message=ecm_results::json::parse(outcome);
    const auto body=message.get("report");
    const auto status=body.get("status").text();
    if((status!="NF" && status!="F") || body.get("curves").text()!="1")
        throw std::runtime_error("invalid Stage2 curve result");
    const bool stage1_factor=status=="F" && body.get("stage").text()=="1";
    const auto lower=!stage1_factor && body.has("b2-min")?u64(body.get("b2-min").text(),"B2min"):record.b1;
    const auto upper=stage1_factor?record.b1:u64(body.get("b2").text(),"B2");
    const auto report=body.dump();
    const auto target=scope+record.n;
    const auto key=scope.empty()?std::string{}:message.get("key").text();
    const auto publication=status=="F"?scope+"F|"+ecm_results::factor_identity(report):std::string{};
    {
        const ecm_io::FileLock lock(progress.u8string());
        ledger.refresh(progress);
        if(!ledger.curves[target].emplace(record.index,ecm_handoff::CurveResult{record.hash,lower,upper,report,key}).second)
            throw std::runtime_error("duplicate committed Stage2 curve "+std::to_string(record.index));
        const bool added=!publication.empty() &&
            ledger.publications.try_emplace(publication,ecm_handoff::Publication{submission,report+'\n'}).second;
        ledger.commit_curve(progress,target,record.index,added?publication:std::string{});
    }
    if(!publication.empty())publish_one(ledger,progress,publication);
}

// Reconstruct the direct engine's prefix and any out-of-order completions
// from verified absolute records. Keep its mathematical NF de-duplication.
void restore_direct(const ecm_handoff::Ledger& ledger,const std::string& scope,
                    const std::vector<Record>& plan,stage2_queue::State& state) {
    size_t remaining=0;
    for(auto it=ledger.curves.lower_bound(scope);it!=ledger.curves.end() &&
        it->first.compare(0,scope.size(),scope)==0;++it)remaining+=it->second.size();
    for(size_t i=0;i<plan.size();++i) {
        const auto& record=plan[i];
        const auto target=ledger.curves.find(scope+record.n);
        if(target==ledger.curves.end())continue;
        const auto row=target->second.find(record.index);
        if(row==target->second.end())continue;
        if(row->second.point_key!=record.hash)
            throw std::runtime_error("completed Stage2 record changed: "+std::to_string(record.index));
        --remaining;
        state.record_outcome(i,row->second.report,row->second.outcome_key);
        while(state.reserved.size()<=i)state.reserved.push_back({state.reserved.size()});
        state.reserved[i].completed=true;
    }
    if(remaining)throw std::runtime_error("completed direct Stage2 records missing from input");
    state.advance_completed();
}

std::string shared_nf(const ecm_handoff::Ledger& ledger,const std::vector<Record>& plan,
                      const EcmStage2Task& task) {
    using ecm_results::json::Value;
    struct Aggregate {
        uint64_t lower,upper,b1,count;
        bool scalar;
        Value latest;
    };
    std::vector<Aggregate> aggregates;
    for(const auto& record:plan) {
        if(ledger.cancelled(record.n,record.index))continue;
        const auto& result=ledger.curves.at(record.n).at(record.index);
        auto row=ecm_results::json::parse(result.report);
        if(row.get("status").text()!="NF")continue;
        const bool scalar=!row.has("b2-min");
        const auto compatible=[&](const Aggregate& a) {
            return (std::max)(a.lower,result.b2_min)<(std::min)(a.upper,result.b2);
        };
        auto same=std::find_if(aggregates.begin(),aggregates.end(),compatible);
        if(same==aggregates.end())
            aggregates.push_back({result.b2_min,result.b2,record.b1,1,scalar,std::move(row)});
        else {
            same->lower=(std::max)(same->lower,result.b2_min);
            same->upper=(std::min)(same->upper,result.b2);
            ++same->count;
            same->scalar=same->scalar && scalar;
            same->latest=std::move(row);
        }
    }
    std::string reports;
    for(auto& batch:aggregates) {
        // Scalar tasks report the last NF curve's B2 in save order.
        // Explicit intervals still report only the common coverage.
        if(!batch.scalar) {
            batch.latest.set("b2",Value::number(std::to_string(batch.upper)));
            if(batch.lower!=batch.b1 || batch.latest.has("b2-min"))
                batch.latest.set("b2-min",Value::number(std::to_string(batch.lower)));
        }
        if(!task.aid.empty())batch.latest.set("aid",Value::string(task.aid));
        reports+=ecm_results::aggregate_nf(batch.latest.dump(),batch.count)+'\n';
    }
    return reports;
}

} // namespace

void CurveQueue::commit(uint64_t position,const std::string &outcome) const {
    if(progress.empty()) {
        if(position!=state.done || commit_shared || !outcome.empty())
            throw std::runtime_error("invalid comparison curve completion");
        ++state.done;
        return;
    }
    auto& entry=state.reserved.at(position-state.done);
    if(commit_shared) {
        if(entry.completed)throw std::runtime_error("duplicate Stage2 checkpoint outcome");
        commit_shared(plan.at(position),outcome);
        if(!state.identity.empty())state.complete(entry,outcome);
        else {
            entry.completed=true;
            state.advance_completed();
        }
        return;
    }
    state.complete(entry,outcome);
    state.save(progress);
    publish_outcomes(state,progress);
}

std::string checkpoint_outcome(const Record &record,uint64_t b2,const std::string &report,uint64_t b2_min) {
    const auto bound=(b2_min?std::to_string(b2_min)+"-":std::string{})+std::to_string(b2);
    return "{\"key\":"+ecm_results::json::quote(checkpoint_nf_key(record,bound))+
           ",\"report\":"+ecm_results::json::parse(report).dump()+"}";
}

void persist_time_adjustment(const fs::path& config,int worker,double ratio,const QueueReport& report) {
    const auto path=config.u8string();
    try {
        const ecm_io::FileLock lock(path,ecm_io::FileLockDomain::QueueEdit);
        auto source=fs::exists(config)?ecm_io::read_file(config):
            "config_version = "+std::to_string(ecm_config::business_config_version)+"\n";
        std::istringstream input(source);
        std::vector<ecm_config::TomlLine> lines;
        if(!ecm_config::read_toml(input,path,lines,ecm_config::TomlReadMode::Stage2,nullptr,nullptr,worker))
            throw std::runtime_error("cannot read active Stage2 configuration");
        if(!ecm_config::read_stage2(ecm_config::cli_entries(lines,worker)).adjust_enabled)return;

        const auto table="worker."+std::to_string(worker);
        const ecm_config::TomlLine* header=nullptr;
        const ecm_config::TomlLine* key=nullptr;
        for(const auto& line:lines) {
            if(line.source_section!=table)continue;
            if(line.kind==ecm_config::TomlLine::Kind::Section)header=&line;
            if(line.kind==ecm_config::TomlLine::Kind::KeyValue && line.key=="stage2_ratio_adjust")key=&line;
        }

        std::ostringstream formatted;
        formatted.imbue(std::locale::classic());
        formatted<<std::setprecision(std::numeric_limits<double>::max_digits10)<<ratio;
        const auto value=formatted.str();
        const auto first_newline=source.find('\n');
        const std::string newline=first_newline!=source.npos && first_newline>0 &&
            source[first_newline-1]=='\r'?"\r\n":"\n";
        const auto offset=[&](size_t line) {
            size_t start=0;
            for(size_t i=1;i<line;++i)start=source.find('\n',start)+1;
            return start;
        };
        if(key) {
            if(ecm_config::positive(key->value,"stage2_ratio_adjust")==ratio)return;
            const auto assignment=ecm_config::toml_assignment_offset(key->raw);
            const auto start=key->raw.find_first_not_of(" \t",assignment+1);
            const auto comment=ecm_config::toml_comment_offset(key->raw);
            const auto end=key->raw.find_last_not_of(" \t",comment==source.npos?comment:comment-1);
            source.replace(offset(key->line_number)+start,end-start+1,value);
        } else {
            const auto entry="ecm_stage2_adjust_ratio = "+value+newline;
            const auto end=header?source.find('\n',offset(header->line_number)):source.npos;
            if(end!=source.npos)source.insert(end+1,entry);
            else {
                if(source.back()!='\n')source+=newline;
                if(!header)source+=newline+"["+table+"]"+newline;
                source+=entry;
            }
        }
        ecm_io::write_atomic(config,source,".edit.tmp");
    } catch(const std::exception& error) {
        report("WARNING: cannot persist Stage2 adjustment to "+path+": "+error.what(),true);
        return;
    }
    report("stage2_time_adjust_saved: worker="+std::to_string(worker)+" ratio="+std::to_string(ratio),false);
}

namespace {
// The live marker distinguishes a cooperating consumer from an old binary.
// Hash collisions only cause a conservative skip. No record or stale PID to
// clean up on crash. Use a separate byte range per section and per row.
constexpr const char* balance_active = ".stage2-active.lock";
bool reserve_row(ecm_queue::OwnerLease& lease, const std::string& queue, int worker,
                 const std::string& task) {
    const auto suffix = ".worker" + std::to_string(worker) + ".stage2-rows.lock";
    return lease.try_acquire(queue, 1 + static_cast<int>(ecm_io::fingerprint(task) % 1000000),
                             suffix.c_str());
}

bool pending_delivery(const fs::path& queue, int target, const std::string& task) {
    // Do not take outbox locks while holding QueueEdit. A flush takes these
    // locks in reverse order. Outboxes are published by atomic replacement.
    const auto prefix = queue.filename().u8string();
    const auto receipt = prefix + ".stage1_completed_worker";
    const auto pending = prefix + ".stage2_pending_worker";
    for (const auto& entry : fs::directory_iterator(queue.parent_path())) {
        const auto& file = entry.path();
        const auto name = file.filename().u8string();
        // Interrupted Stage1 commits compare a fingerprint of the whole file.
        // Include lane receipts and producers no longer present in the TOML.
        if (name.compare(0, receipt.size(), receipt) == 0 && entry.is_regular_file() &&
            ecm_worktodo_receipt_has_advance(file.u8string())) return true;
        if (name.compare(0, pending.size(), pending) != 0 || name.size() == pending.size() ||
            name.find_first_not_of("0123456789", pending.size()) != name.npos) continue;
        std::istringstream rows(ecm_io::read_file(file));
        std::string raw;
        while (std::getline(rows, raw)) {
            Stage2Pending item;
            if (!item.decode(raw)) return true;
            if ((item.worker == target || item.line == task) && fs::equivalent(fs::u8path(item.worktodo), queue))
                return true;
        }
    }
    return false;
}
}

bool pull_idle_task(const TaskPaths& paths, int worker, int skip, const std::vector<ecm_config::TomlLine>& lines,
                    unsigned limit, const std::function<void(const Record&,uint64_t,uint64_t)>& validate,
                    const QueueReport& report) {
    if (skip == 2 || worker < 1 || !ecm_balance::configured(lines)) return false;
    try {
        const auto path = paths.worktodo.u8string();
        const auto before = ecm_io::read_file(paths.worktodo);
        std::istringstream in(before);
        const ecm_balance::Snapshot snapshot(in, worker, skip);
        if (snapshot.occupied) return false;
        const auto plan = ecm_balance::plan(lines, paths.ini, paths.worktodo, snapshot.workers);
        if (!plan.saves.count(worker)) return false;
        struct Donor {
            int id;
            size_t count;
            std::vector<std::string> candidates;
        };
        std::vector<Donor> donors;
        std::map<fs::path, uint64_t> ready_prefix;
        for (const auto& [from, rows] : snapshot.tasks) {
            if (rows.size() < 2 || !plan.permits(from, worker)) continue;
            Donor donor{from, 0, {}};
            for (auto it = rows.rbegin(); it != rows.rend(); ++it) {
                try {
                    const auto row = queue_fields(*it, 0);
                    const auto save = absolute_from(plan.saves.at(from), row.task.save_name);
                    if (!fs::exists(save) || row.count > UINT64_MAX - row.skip) continue;
                    // A PART still waiting for the producer is not spare work.
                    if (row.task.partial) {
                        auto& ready = ready_prefix[save];
                        if (ready < row.skip + row.count) {
                            if (records(save, row.skip + row.count - 1, 1, 0,
                                        EdwardsPreparation::ValidateOnly).empty()) continue;
                            ready = row.skip + row.count;
                        }
                    }
                    ++donor.count;
                    if (snapshot.copies.at(*it) == 1) donor.candidates.push_back(*it);
                } catch (const std::runtime_error&) {
                    // Invalid or inaccessible input cannot count as a second task.
                }
            }
            if (donor.count >= 2 && !donor.candidates.empty()) donors.push_back(std::move(donor));
        }
        std::stable_sort(donors.begin(), donors.end(), [](const Donor& a, const Donor& b) {
            return a.count != b.count ? a.count > b.count : a.candidates.size() > b.candidates.size();
        });
        for (const auto& donor : donors) for (const auto& task : donor.candidates) {
            if (stop_requests) return false;
            const int from = donor.id;
            try {
                const auto q = queue_fields(task, limit);
                if (!q.task.handoff_group.empty() || q.count > UINT64_MAX - q.skip) continue;
                const auto save = absolute_from(paths.tmp, q.task.save_name);
                if (!fs::exists(save) ||
                    !ecm_io::same_file_resource(save, absolute_from(plan.saves.at(from), q.task.save_name))) continue;
                const auto expected = q.task.modulus_from_save ? std::string{} : queue_modulus(q.task, nullptr);
                const auto projection = q.task.project_cofactor ? expected : std::string{};
                const auto records_in_save = records(save, q.skip, 1, limit, EdwardsPreparation::ValidateOnly, projection);
                if (records_in_save.empty()) continue;
                const auto& first = records_in_save.front();
                if (!expected.empty() && expected != first.n) continue;
                Big n;
                if (mpz_set_str(n.z, first.n.c_str(), 16) ||
                    !plan.permits(from, worker, mpz_sizeinbase(n.z, 2))) continue;
                if (!q.task.partial && q.count > 1 && records(save, q.skip + q.count - 1, 1, limit,
                                           EdwardsPreparation::ValidateOnly, projection).empty()) continue;
                const auto ledger = ecm_handoff::Ledger::read(ecm_handoff::checkpoint_path(save));
                // A paused consumer has released its live lease. Leave a range
                // with committed progress in its original section as well.
                const auto prior = ledger.curves.find(first.n);
                if (prior != ledger.curves.end()) {
                    const auto next = prior->second.upper_bound(q.skip);
                    if (next != prior->second.end() && (!q.count || next->first - q.skip <= q.count)) continue;
                }
                if (!q.task.partial) {
                    bool open = false;
                    for (const auto& entry : ledger.producers) {
                        const auto& p = entry.second;
                        if (p.status == ecm_handoff::Status::Open && p.modulus == first.n &&
                            q.skip < p.saved_start + p.saved_count && (!q.count || q.skip + q.count > p.saved_start))
                            open = true;
                    }
                    if (open) continue;
                }
                if (validate) validate(first, q.task.n, q.b2);
            } catch (const std::runtime_error&) {
                // Missing/incomplete saves and unsupported inputs stay with their owner.
                continue;
            }
            {
                ecm_io::FileLock edit(path, ecm_io::FileLockDomain::QueueEdit);
                ecm_queue::OwnerLease idle, active, pin;
                if (!idle.try_acquire(path, from) && active.try_acquire(path, from, balance_active)) continue;
                if (!reserve_row(pin, path, from, task)) continue;
                poll_inherited_stop();
                if (stop_requests) return false;
                if (pending_delivery(paths.worktodo, worker, task)) continue;
                if (!ecm_worktodo_move_stage2_locked(path, before, from, worker, task)) {
                    // Another receiver may have taken only one of several spare
                    // rows. Re-enter normal queue selection with a fresh view.
                    return ecm_io::read_file(paths.worktodo) != before;
                }
            }
            report("handoff_rebalance: from=" + std::to_string(from) + " to=" + std::to_string(worker) +
                   " source_remaining=" + std::to_string(donor.count - 1), false);
            return true;
        }
    } catch (const std::exception& e) {
        report(std::string("WARNING: handoff_rebalance: ") + e.what(), true);
    }
    return false;
}

int run_task_queue(const TaskEngine &engine,Options worker_options,const TaskPaths &paths,const QueuePolicy &cfg,const TaskDefaults &defaults) {
    const auto &startup=worker_options;
    const auto &[cwd,ini,worktodo,finished,tmp,results,log,legacy_progress,progress_dir,explicit_results]=paths;
    const int device=startup.device;const uint64_t d=startup.d;
    const bool queue = startup.save.empty();
    if (queue && engine.direct_comparison) throw std::runtime_error("Stage2 comparison requires --save");
    ecm_queue::OwnerLease owner;
    if (queue) owner.acquire(worktodo.u8string(), startup.worker);
    if (queue && startup.selection) throw std::runtime_error("queue curve selection comes from the Stage2 save; use --save for overrides");
    // OwnerLease already excludes every other consumer of this section,
    // including Stage1. Shared edits still have their own short writer lock.
    if (queue && !fs::exists(worktodo))
        throw std::runtime_error("worktodo not found: " + worktodo.string());
    auto same_path=[](const fs::path &a,const fs::path &b) {
        if(a.empty()||b.empty())return false;
        std::error_code error;
        if(fs::equivalent(a,b,error)&&!error)return true;
#ifdef _WIN32
        return upper(a.lexically_normal().string())==upper(b.lexically_normal().string());
#else
        return a.lexically_normal()==b.lexically_normal();
#endif
    };
    // A common TOML may share device/save defaults, never writable queue state.
    std::vector<fs::path> writable={worktodo,finished,results,log,legacy_progress,fs::u8path(startup.debug_file),fs::u8path(startup.submission)};
    if(startup.parallel!=ParallelMode::serial && startup.debug_log)for(const char *suffix:{".slot1",".slot2"})
        writable.emplace_back(fs::u8path(startup.debug_file+suffix));
    for(size_t i=0;i<writable.size();++i) {
        if(!startup.tune_profile.empty() && same_path(writable[i],fs::path(startup.tune_profile)))throw std::runtime_error("output path conflicts with measured tune profile");
        if(!startup.stage1_tune_file.empty() && same_path(writable[i],fs::path(startup.stage1_tune_file)))throw std::runtime_error("output path conflicts with Stage1 tune profile");
        if(same_path(writable[i],ini)||same_path(writable[i],executable()))throw std::runtime_error("output path conflicts with configuration or executable");
        for(size_t j=0;j<i;++j)if(same_path(writable[i],writable[j]))throw std::runtime_error("queue, finished, progress, result and log paths must be distinct");
    }

    if(queue && !cfg.shared_finished && same_path(finished,absolute_from(executable().parent_path(),cfg.finished)))
        throw std::runtime_error("Stage1 and Stage2 finished records must use distinct paths");
    auto report=[&](const std::string &message,bool error=false) {
        (error?std::cerr:std::cout)<<message<<std::endl;
        if(!startup.dry&&!startup.plan_only&&!log.empty())
            append_log(log,message,startup.worker,startup.log_max_kb);
    };
    report(std::string(ecm_program::name)+" "+ecm_program::version+" ("+engine.name+")");
    QueueStopHandler control_guard;
    bool began=false;
    const bool balance = queue && cfg.config && ecm_balance::configured(*cfg.config) &&
                         !startup.dry && !startup.plan_only && !engine.direct_comparison;
    uint64_t completed=0,failed_tasks=0;
    std::string last_planned_task;
    std::set<std::string> waiting_handoffs;
    // Re-selecting a queue row after a commit only needs the new frames.
    // A sealed final row can need several small fallback windows. Retain
    // its validated input only between adjacent windows of the same row.
    using SaveStamp=std::pair<uintmax_t,fs::file_time_type>;
    const auto stamp=[](const fs::path& path)->std::optional<SaveStamp> {
        std::error_code ec;
        const auto time=fs::last_write_time(path,ec);
        if(ec)return {};
        const auto size=fs::file_size(path,ec);
        if(ec)return {};
        return SaveStamp{size,time};
    };
    std::optional<SaveStamp> cached_stamp;
    std::string cached_row;
    std::vector<Record> cached_records;
    fs::path cached_progress;
    ecm_handoff::Ledger ledger;
    for (;;) {
        poll_inherited_stop();
        fatal_log.clear();
        if(stop_requests)break;
        // Freeze this task's inherited options before applying its worktodo row.
        // Only runtime tuning feedback is carried from the preceding task.
        Options o=startup;
        fs::path save;
        std::string task_line,expected_n;
        ecm_queue::OwnerLease row_claim, active;
        QueueSelection fields;
        std::vector<Record> plan;
        std::optional<SaveStamp> input_stamp;
        bool reused_input=false;
        stage2_queue::State state;
        fs::path progress;
        const bool persist=!o.dry&&!o.plan_only&&!engine.direct_comparison;
        bool close_only=false, may_cancel=false, legacy_direct=false;
        std::string scope, source_id;
        uint64_t part_end=UINT64_MAX;
        const auto finish_row = [&](const std::string& run) {
            append_finished(finished,"# stage2_task_id="+run,task_line,run);
            if(!ecm_worktodo_advance(worktodo.string(),o.worker,task_line,WorktodoAction::Remove))
                throw std::runtime_error("task completed but queue could not be advanced; progress retained");
        };
        uint64_t skip=o.skip,count=o.curves,b2=o.b2?o.b2:defaults.b2;
        std::size_t selected_records=0;
        std::vector<uint64_t> skipped;
        uint64_t first_record_key=0;
        std::string_view b2_source=o.b2?"cli":defaults.b2?"config":o.auto_b2?"auto":"unset";
        if(queue) {
            std::string read_error;
            const auto read = [&] {
                std::optional<ecm_io::FileLock> edit;
                if (balance) edit.emplace(worktodo.u8string(), ecm_io::FileLockDomain::QueueEdit);
                const auto result = ecm_worktodo_read_next_line(worktodo.string(), o.worker,
                    {cfg.worktodo_priority, cfg.worktodo_skip}, WorktodoStage::Stage2, task_line, read_error,
                    nullptr, bool(engine.run_pm1));
                if (balance && result == WorktodoReadResult::Task) {
                    if (!reserve_row(row_claim, worktodo.u8string(), o.worker, task_line))
                        throw std::runtime_error("Stage2 queue row already claimed");
                    active.acquire(worktodo.u8string(), o.worker, balance_active);
                }
                return result;
            }();
            if(read == WorktodoReadResult::Error)throw std::runtime_error(read_error);
            if(startup.dispatch_row &&
               (read != WorktodoReadResult::Task || fingerprint(task_line)!=*startup.dispatch_row))
                return DispatchChanged;
            if(read == WorktodoReadResult::Empty) {
                if (balance && pull_idle_task(paths, o.worker, cfg.worktodo_skip, *cfg.config, engine.input_max_bits,
                    [&](const Record& r, uint64_t, uint64_t bound) {
                        if (engine.validate) engine.validate(r, o.b2 ? o.b2 : bound ? bound : defaults.b2);
                    }, report)) continue;
                break;
            }
        }
        const auto defer = [&](const char* reason) {
            report("stage2_handoff_wait: skip="+std::to_string(skip)+" count="+std::to_string(count)+" reason="+reason);
            return waiting_handoffs.insert(task_line).second &&
                ecm_worktodo_advance(worktodo.string(),o.worker,task_line,WorktodoAction::AppendToWorker,task_line);
        };
        try {
            if (queue && engine.run_pm1 && ecm_is_pm1_line(task_line)) {
                if (persist) { fatal_log = log; fatal_log_worker = o.worker; fatal_log_max_kb = o.log_max_kb; }
                if(o.gui_events)std::cout<<"START: "<<task_line<<std::endl;
                const int pm1_rc = engine.run_pm1(task_line, paths, o.worker, report);
                if (pm1_rc == 0) {
                    if(o.gui_events && !startup.dry && !startup.plan_only)
                        std::cout<<"pm1_stage2_task_done:"<<std::endl;
                    if (startup.dispatch_row) return DispatchAdvanced;
                    if (o.once) break;
                    continue;
                }
                if (pm1_rc == 1) {
                    if (startup.dispatch_row) return 0;
                    break;
                }
                if (pm1_rc == 3) {
                    ++failed_tasks;
                    if (persist) ecm_worktodo_advance(worktodo.string(), o.worker, task_line, WorktodoAction::MarkError);
                    if (startup.dispatch_row) return DispatchInvalid;
                    if (o.once) break;
                    continue;
                }
                ++failed_tasks;
                if (startup.dispatch_row) return DispatchDeferred;
                break;
            }
            if(queue) {
                fields=queue_fields(task_line,engine.input_max_bits);
                skip=fields.skip;count=fields.count;
                if(!o.b2&&fields.b2) {
                    b2=fields.b2;
                    o.b2_min=fields.b2_min;
                    b2_source="worktodo";
                }
                if(!fields.task.modulus_from_save)expected_n=queue_modulus(fields.task,nullptr);
                save=absolute_from(tmp,fields.task.save_name);
                o.submission_exponent=fields.task.k=="1" && fields.task.b=="2" && fields.task.c=="-1"?fields.task.n:0;
                o.submission_known=fields.task.factors;o.submission_aid=fields.task.aid;
                const unsigned carrier_limit=engine.input_max_bits?engine.input_max_bits:ecm_stage2::max_calibration_bits;
                o.inferred_carrier=o.auto_carrier && fields.task.k=="1" && fields.task.b=="2" && fields.task.c=="-1" &&
                    fields.task.n>=2 && fields.task.n<=carrier_limit?unsigned(fields.task.n):0;
            } else save=absolute_from(cwd,o.save);
            if((!o.tune_profile.empty() && same_path(save,fs::path(o.tune_profile))) ||
               (!o.stage1_tune_file.empty() && same_path(save,fs::path(o.stage1_tune_file))))
                throw TaskInputError("save path conflicts with a tune file");
            for(const auto &path:writable)if(same_path(save,path))throw std::runtime_error("save path conflicts with writable queue/log/result state");
            if(persist){fatal_log=log;fatal_log_worker=o.worker;fatal_log_max_kb=o.log_max_kb;}
            if(queue) {
                progress=ecm_handoff::checkpoint_path(save);
                if(progress!=cached_progress) {
                    ledger={};
                    cached_progress=progress;
                }
                if(count>UINT64_MAX-skip)throw TaskInputError("Stage2 range overflow");
                for(const auto& path:writable)if(same_path(progress,path))
                    throw std::runtime_error("shared Stage2 checkpoint conflicts with output state");
                if(same_path(progress,ini)||same_path(progress,executable())||
                   (!o.tune_profile.empty()&&same_path(progress,fs::path(o.tune_profile)))||
                   (!o.stage1_tune_file.empty()&&same_path(progress,fs::path(o.stage1_tune_file))))
                    throw std::runtime_error("shared Stage2 checkpoint conflicts with input");
            }
            if(fields.task.partial && persist && !fs::exists(save)) {
                const bool rotated=defer("save_missing");
                if(startup.dispatch_row)return rotated?DispatchDeferred:0;
                if(rotated && !o.once)continue;
                break;
            }
            const auto projection=fields.task.project_cofactor?expected_n:std::string{};
            if(queue && persist && !fields.task.partial)input_stamp=stamp(save);
            reused_input=input_stamp && input_stamp==cached_stamp && task_line==cached_row;
            if(reused_input)plan=std::move(cached_records);
            cached_stamp.reset();
            cached_records.clear();
            // Only old group closures used zero as an empty range.
            if(!reused_input && (fields.task.handoff_group.empty() || count))
                plan=records(save,skip,count,engine.input_max_bits,engine.edwards_preparation,projection);
            if(queue && fields.task.modulus_from_save)
                expected_n=queue_modulus(fields.task,plan.empty()?nullptr:&plan.front());
            if(queue && !fields.task.partial) {
                if(persist) {
                    const ecm_io::FileLock lock(progress.u8string());
                    ledger.refresh(progress);
                } else if(fs::exists(progress)) {
                    ledger=ecm_handoff::Ledger::decode(ecm_io::read_file(progress));
                }
                const auto& legacy=fields.task.handoff_group;
                for(const auto& [id,p]:ledger.producers) {
                    if(!legacy.empty() && id!=legacy)continue;
                    if(p.modulus!=expected_n || !p.saved_count)continue;
                    if(legacy.empty() && (skip>=p.saved_start+p.saved_count ||
                       (count && skip<p.saved_start && count<=p.saved_start-skip)))continue;
                    if(p.status==ecm_handoff::Status::Open && legacy.empty()) {
                        source_id=id;
                        break;
                    }
                    if(!source_id.empty() || p.status==ecm_handoff::Status::Open ||
                       skip!=p.saved_start || (count || !legacy.empty() ? count : plan.size())!=(legacy.empty()?p.saved_count:p.prefix_count))
                        throw TaskInputError("final Stage2 range differs from the Stage1 handoff");
                    source_id=id;
                    part_end=p.part_end;
                    close_only=p.status==ecm_handoff::Status::Factored;
                }
                if(!legacy.empty() && source_id.empty())
                    throw TaskInputError("missing Stage1 handoff for legacy final row");
                if(!source_id.empty() && ledger.producers.at(source_id).status==ecm_handoff::Status::Open) {
                    if(!persist)throw TaskInputError("Stage1 handoff is still open");
                    const bool rotated=defer("producer_open");
                    if(startup.dispatch_row)return rotated?DispatchDeferred:0;
                    if(rotated && !o.once)continue;
                    break;
                }
            }
            if((fields.task.partial || (!source_id.empty() && count)) && plan.size()!=count) {
                if(!persist)throw TaskInputError("PART range exceeds available save records");
                const bool rotated=defer("range_not_ready");
                if(startup.dispatch_row)return rotated?DispatchDeferred:0;
                if(rotated && !o.once)continue;
                break;
            }
            if(!queue && plan.empty())
                throw TaskInputError("skip exceeds saved curve count or save contains no curves");
            selected_records=plan.size();
            if(!plan.empty())first_record_key=plan.front().hash;
            if(!b2 && cfg.b2_ratio && !plan.empty()) {
                if(plan.front().b1 > (static_cast<uint64_t>(INT64_MAX)-8192)/cfg.b2_ratio)
                    throw std::runtime_error("b2_ratio multiplication exceeds Stage2 B2 range");
                b2=plan.front().b1*cfg.b2_ratio;
                b2_source="b2_ratio";
            }
            if(!close_only && std::any_of(plan.begin(),plan.end(),[](const Record& r){ return !r.skip_stage2; })) {
                if(o.auto_b2 && !b2 && (o.tune_profile.empty() || o.stage1_tune_file.empty()))
                    throw std::runtime_error("Auto B2 requires Stage1 and Stage2 TOML tune paths");
            }
            for(const auto &r:plan) {
                if(!expected_n.empty()&&r.n!=expected_n)
                    throw TaskInputError(fields.task.modulus_from_save ?
                        "ECMSTAGE2N selected save records must have the same N" : "worktodo N differs from save N");
                if(queue&&r.b1!=plan.front().b1)throw TaskInputError("queue saves must have the same B1");
                if(r.param!=plan.front().param)
                    throw TaskInputError("select a separate save range for Montgomery PARAM3");
                if(close_only || r.skip_stage2)continue;
                if(r.param==3 && !b2)
                    throw std::runtime_error("Montgomery PARAM3 Stage2 requires an explicit B2");
                if(engine.validate)engine.validate(r,b2);
                if(!b2 && engine.resolve_b2) {
                    b2=engine.resolve_b2(o,r,report);
                    b2_source="auto";
                    poll_inherited_stop();
                    if(stop_requests)break;
                }
                if(o.b2_min && (o.b2_min<r.b1 || b2<=o.b2_min)) {
                    const std::string message="Stage2 interval requires saved B1 <= B2min < B2";
                    if(b2_source=="worktodo")throw TaskInputError(message);
                    throw std::runtime_error(message);
                }
                if(r.edwards && o.auto_b2 && !b2)throw std::runtime_error("Edwards Stage2 currently requires an explicit B2");
                if((!(o.auto_b2&&!b2)&&b2<=r.b1)||b2>static_cast<uint64_t>(INT64_MAX)-8192) {
                    auto message=std::string("B2 must exceed every saved B1 and fit the engine's signed index range")+
                        " (source="+std::string(b2_source)+')';
                    if(b2_source=="worktodo")throw TaskInputError(message);
                    if(b2_source=="unset" && stage2_backend::opencl)
                        message+="; OpenCL Stage2 requires a nonzero B2 from --b2, worktodo, [stage2].b2 or b2_ratio";
                    throw std::runtime_error(message);
                }
                if(r.x=="0")throw TaskInputError("saved X=0 gives no usable Stage1 point");
                if(o.carrier_exponent) {
                    ecm_stage2::ModulusContext modulus;std::string error;
                    // An invalid command option must not mark a valid queue row as erroneous.
                    if(!modulus.configure(r.n.c_str(),16,o.carrier_exponent,error))throw std::runtime_error(error);
                }
            }
            if(stop_requests)break;
            if(persist && queue)
                for(const auto& record:plan)if(record.skip_stage2)skipped.push_back(record.index);
            plan.erase(std::remove_if(plan.begin(), plan.end(),
                [](const Record& record) { return record.skip_stage2; }), plan.end());
        } catch(const TaskInputError &e) {
            if(!queue || o.dry || o.plan_only)throw;
            // Record the reason durably before commenting out the original row.
            report("ERROR: task input: "+std::string(e.what())+" | task="+task_line,true);
            append_finished(finished,"# ERROR reason="+std::string(e.what()),"# "+task_line);
            if(!ecm_worktodo_advance(worktodo.string(),o.worker,task_line,WorktodoAction::MarkError))
                throw std::runtime_error("cannot mark invalid task; queue changed or rewrite failed");
            ++failed_tasks;
            if(startup.dispatch_row)return stop_requests?1:DispatchInvalid;
            if(o.once)break;
            continue;
        }
        if(count && selected_records<count)
            report("WARNING: requested="+std::to_string(count)+" available="+std::to_string(selected_records)+
                   " after skip="+std::to_string(skip)+"; running available curves only.",true);
        if(plan.empty())report("WARNING: no available curves after skip; task will finish with zero curves.",true);
        const auto task_total=plan.size();
        const auto curve_results = queue && persist && !explicit_results ? fs::path{} : results;
        const auto report_plan = [&](uint64_t done) {
            if(!stage2_log::enabled(stage2_log::curve) && !o.gui_events && !o.dry)return;
            if(o.gui_events && !task_line.empty())std::cout<<"START: "<<task_line<<std::endl;
            std::ostringstream message;
            message << "stage2_plan: save=" << save.string() << " requested=" << (count?std::to_string(count):"all")
                    << " available=" << task_total << " completed=" << done << " remaining=" << (task_total>done?task_total-done:0)
                    << " B2=" << b2 << " D=" << o.d << " device=" << device << " worker=" << o.worker
                    << " B2_source=" << b2_source << " log=" << log.string() << " results=" << curve_results.string();
            if(o.b2_min)message<<" B2min="<<o.b2_min;
            if(persist)message<<" checkpoint="<<progress.string();
            report(message.str());
            last_planned_task=task_line;
        };
        ecm_io::ExclusiveLease progress_lock;
        std::unique_ptr<ExecutionLocks> claims;
        uint64_t finished_curves=0;
        std::vector<uint64_t> task_ordinals;
        if(persist && queue) {
            const auto range_key=ecm_io::file_identity(save)+"|"+expected_n+"|"+fields.task.aid+"|"+
                std::to_string(skip)+"|"+std::to_string(selected_records)+"|";
            const auto row_key=ecm_stage2::sha256_text(range_key);
            bool active=false;
            std::set<std::string> to_publish;
            std::vector<Record> pending;
            {
                const ecm_io::FileLock lock(progress.u8string());
                ledger.refresh(progress);
                if(!fields.task.partial && source_id.empty()) {
                    // A producer may have registered this range since the
                    // input snapshot. Re-select it with its actual boundary.
                    const bool registered=std::any_of(ledger.producers.begin(),ledger.producers.end(),[&](const auto& entry) {
                        const auto& p=entry.second;
                        return p.modulus==expected_n && p.saved_count && skip<p.saved_start+p.saved_count &&
                               (!count || skip>=p.saved_start || count>p.saved_start-skip);
                    });
                    if(registered)continue;
                }
                if(const auto target=ledger.curves.find(expected_n);target!=ledger.curves.end())
                    for(auto index:skipped)if(target->second.count(index))
                        throw std::runtime_error("completed Stage2 record changed: "+std::to_string(index));
                ecm_handoff::validate_legacy_reports(ledger);
                ledger.initialize(progress);
                const auto submission=ecm_io::file_identity(fs::u8path(o.submission));
                const auto verify_destination=[&](const std::string& id) {
                    const auto previous=ledger.publications.find(id);
                    // A different worker may have a different default. Only a
                    // deliberate override conflicts with the frozen destination.
                    if(o.portable_cli.count("--submission") && previous!=ledger.publications.end() &&
                       !ecm_io::same_file_resource(fs::u8path(previous->second.path),fs::u8path(submission)))
                        throw std::runtime_error("Stage2 checkpoint belongs to a different submission path");
                };
                // Legacy group suffixes identified a producer, not a second
                // publication. Honor an old receipt even on a group-free retry.
                auto nf_id="NF|"+row_key;
                if(!fields.task.partial) {
                    if(!source_id.empty() && source_id.compare(0,7,"source/")!=0) {
                        const auto prior="NF|"+ecm_stage2::sha256_text(range_key+source_id);
                        if(ledger.publications.count(prior)) {
                            if(ledger.publications.count(nf_id))
                                throw std::runtime_error("ambiguous Stage2 publication receipts for the same range");
                            nf_id=prior;
                        }
                    }
                    verify_destination(nf_id);
                }
                const auto first_factor=ledger.pending.lower_bound("F|");
                const bool check_factors=o.portable_cli.count("--submission") ||
                    (first_factor!=ledger.pending.end() && first_factor->compare(0,2,"F|")==0);
                std::set<uint64_t> factors_verified;
                const auto verify_hit=[&](const ecm_handoff::Producer& source) {
                    if(source.factor_record==UINT64_MAX || !factors_verified.insert(source.factor_record).second)return;
                    const auto factor=records(save,source.factor_record,1,0,EdwardsPreparation::ValidateOnly);
                    if(factor.size()!=1 || !factor.front().factor || !factor.front().skip_stage2 ||
                       factor.front().n!=source.modulus)
                        throw std::runtime_error("saved factor differs from the Stage1 handoff");
                };
                if(close_only)verify_hit(ledger.producers.at(source_id));
                std::vector<size_t> part_candidates;
                bool retain_input=false;
                const auto claim_pending=[&](size_t i) {
                    auto& record=plan[i];
                    if(!claims)claims=std::make_unique<ExecutionLocks>(progress);
                    if(!claims->claim(record.index)) {
                        active=true;
                        return;
                    }
                    if(!may_cancel)may_cancel=std::any_of(ledger.producers.begin(),ledger.producers.end(),[&](const auto& entry) {
                        const auto& producer=entry.second;
                        return producer.status==ecm_handoff::Status::Open && producer.modulus==record.n &&
                            record.index>producer.saved_start && record.index-producer.saved_start<=producer.saved_count;
                    });
                    if(retain_input)pending.push_back(record);
                    else pending.push_back(std::move(record));
                    task_ordinals.push_back(i+1);
                };
                for(size_t i=0;i<plan.size();++i) {
                    auto& record=plan[i];
                    const auto& previous=ledger.curves[record.n];
                    const auto ready=previous.find(record.index);
                    if(ready!=previous.end()) {
                        if(ready->second.point_key!=record.hash)
                            throw std::runtime_error("completed Stage2 record changed: "+std::to_string(record.index));
                        if(check_factors && ecm_results::json::parse(ready->second.report).get("status").text()=="F") {
                            const auto id="F|"+ecm_results::factor_identity(ready->second.report);
                            verify_destination(id);
                            if(ledger.pending.count(id))to_publish.insert(id);
                        }
                        ++finished_curves;
                        continue;
                    }
                    if(const auto* cancelled=ledger.cancelled(record.n,record.index)) {
                        verify_hit(*cancelled);
                        if(fields.task.partial)continue;
                        // The final task waits for any old-modulus computation already in flight.
                        if(!claims)claims=std::make_unique<ExecutionLocks>(progress);
                        if(!claims->claim(record.index))active=true;
                        continue;
                    }
                    if(close_only)continue;
                    if(part_end!=UINT64_MAX && !close_only && record.index<=part_end) {
                        part_candidates.push_back(i);
                        continue;
                    }
                    claim_pending(i);
                }
                if(pending.empty()) {
                    // Fill abandoned PART ranges without blocking a late PART worker on the whole range.
                    constexpr size_t fallback_window=8;
                    retain_input=part_candidates.size()>fallback_window && skipped.empty() &&
                                 input_stamp && stamp(save)==input_stamp;
                    for(const auto i:part_candidates) {
                        claim_pending(i);
                        if(pending.size()==fallback_window)break;
                    }
                }
                if(retain_input && !pending.empty()) {
                    cached_stamp=input_stamp;
                    cached_row=task_line;
                    cached_records=std::move(plan);
                }
                // If a peer finished the rest while this worker ran, still
                // re-read the save before freezing a final report.
                if(reused_input && pending.empty() && !active)continue;
                if(pending.empty() && !active && !fields.task.partial && !close_only) {
                    if(!ledger.publications.count(nf_id)) {
                        auto batch=shared_nf(ledger,plan,fields.task);
                        if(!batch.empty()) {
                            ledger.publications.emplace(nf_id,ecm_handoff::Publication{submission,std::move(batch)});
                            ledger.commit_publication(progress,nf_id);
                        }
                    }
                    if(ledger.pending.count(nf_id))to_publish.insert(nf_id);
                }
            }
            if(reused_input && stage2_log::enabled(stage2_log::curve))
                report("stage2_handoff_reuse: records="+std::to_string(selected_records));
            for(const auto& id:to_publish)publish_one(ledger,progress,id);
            if(pending.empty()) {
                if(active) {
                    const bool rotated=defer("curve_claimed");
                    if(startup.dispatch_row)return rotated?DispatchDeferred:0;
                    if(rotated && !o.once)continue;
                    break;
                }
                waiting_handoffs.erase(task_line);
                finish_row(fields.task.handoff_group.empty()?row_key:
                           ecm_stage2::sha256_text(range_key+fields.task.handoff_group));
                if(last_planned_task!=task_line)report_plan(finished_curves);
                last_planned_task.clear();
                report(std::string(fields.task.partial?"stage2_part_done: ":"task_done: ")+
                       "requested="+(count?std::to_string(count):"all")+" available="+
                       std::to_string(task_total)+" completed="+std::to_string(finished_curves));
                if(startup.dispatch_row)return DispatchAdvanced;
                if(o.once || stop_requests)break;
                continue;
            }
            plan=std::move(pending);
            state.total=plan.size();
        } else if(persist) {
            const auto save_identity = "save-position-v1|" + ecm_io::file_identity(save) + "|" +
                                       std::to_string(first_record_key);
            stage2_queue::Task task;
            task.aid=o.submission_aid;
            task.skip=skip;
            task.total=plan.size();
            task.b2=b2;
            task.b2_min=o.b2_min;
            task.auto_b2=o.auto_b2&&!b2;
            auto identity=save_identity+"|"+std::to_string(selected_records)+"|"+
                std::to_string(b2)+"|"+std::to_string(task.auto_b2)+"|"+
                ecm_io::file_identity(fs::u8path(o.submission))+"|"+std::to_string(o.submission_exponent);
            for(const auto &known:o.submission_known)identity+="|"+known;
            task.save_sha256=ecm_stage2::sha256_text(identity);
            const auto old=progress_dir/(".ecm_ckpt_stage2_direct_"+task.id()+".dat");
            legacy_direct=fs::exists(old);
            progress=legacy_direct?old:ecm_handoff::checkpoint_path(save);
            for(const auto &path:writable)if(same_path(progress,path))
                throw std::runtime_error("direct Stage2 checkpoint conflicts with output state");
            if(same_path(progress,save)||same_path(progress,ini)||same_path(progress,executable())||
               (!o.tune_profile.empty()&&same_path(progress,fs::path(o.tune_profile)))||
                   (!o.stage1_tune_file.empty()&&same_path(progress,fs::path(o.stage1_tune_file))))
                throw std::runtime_error("direct Stage2 checkpoint conflicts with input");
            if(legacy_direct) {
                if(!progress_lock.try_checkpoint(progress))
                    throw std::runtime_error("another process owns this direct Stage2 checkpoint");
                state.load(progress);
                state.reconfigure(task);
            } else {
                state.reconfigure(task);
                scope="D|"+task.id()+"|";
                {
                    const ecm_io::FileLock lock(progress.u8string());
                    ledger.refresh(progress);
                    ecm_handoff::validate_legacy_reports(ledger);
                    ledger.initialize(progress);
                    claims=std::make_unique<ExecutionLocks>(progress);
                    if(!claims->direct(scope))
                        throw std::runtime_error("another process owns this direct Stage2 checkpoint");
                    restore_direct(ledger,scope,plan,state);
                }
                publish_direct(ledger,progress,scope);
            }
        }
        if(legacy_direct) {
            const auto submission=ecm_io::file_identity(fs::u8path(o.submission));
            if(!state.submission_path.empty() && state.submission_path!=submission)
                throw std::runtime_error("Stage2 checkpoint belongs to a different submission path");
            if(state.submission_path.empty())state.submission_path=submission;
            state.save(progress);
            publish_outcomes(state,progress,!state.final_nf.empty());
            if(state.adopt_v5) {
                state.adopt_v5=false;
                state.save(progress);
            }
        } else if(engine.direct_comparison) {
            state.total=plan.size();
        }
        if(!began && state.done<plan.size()) {
            if(engine.begin)engine.begin();
            began=true;
        }
        if(engine.prepare && state.done<plan.size())engine.prepare(o,plan[state.done]);
        report_plan(finished_curves+state.done);
        bool task_completed=true;
        std::function<bool()> cancelled;
        if(may_cancel)cancelled=[&] {
            const ecm_io::FileLock lock(progress.u8string());
            ledger.refresh(progress);
            return std::any_of(plan.begin(),plan.end(),[&](const auto& record) {
                return ledger.cancelled(record.n,record.index)!=nullptr;
            });
        };
        if(!o.dry && !o.plan_only) {
            const QueueReport queue_report=report;
            std::function<void(const Record&,const std::string&)> commit_shared;
            if(persist && !legacy_direct) {
                const auto submission=ecm_io::file_identity(fs::u8path(o.submission));
                commit_shared=[&,submission](const Record& record,const std::string& outcome) {
                    if (queue && cfg.prp_cf_auto && o.submission_exponent) {
                        const auto body=ecm_results::json::parse(outcome).get("report");
                        if (body.get("status").text()=="F") {
                            std::vector<std::string> found;
                            for (const auto& f : body.get("factors").items) found.push_back(f.text());
                            std::string error;
                            if (!ecm_queue_prpcf(worktodo.u8string(),finished.u8string(),o.worker,
                                                  o.submission_exponent,o.submission_known,found,error))
                                throw std::runtime_error("PRP-CF queue: "+error);
                        }
                    }
                    store_shared_curve(ledger,progress,scope,submission,record,outcome);
                };
            }
            const CurveQueue curve_queue{plan,task_ordinals,task_total,finished_curves,
                                         save,curve_results,log,progress,defaults,state,completed,
                                         queue_report,cancelled,commit_shared};
            if(state.done<plan.size())task_completed=engine.run(curve_queue,o,b2,d);
        } else for(size_t i=static_cast<size_t>(state.done);i<plan.size();++i) {
            poll_inherited_stop();
            if(stop_requests){task_completed=false;break;}
            const auto &r=plan[i];
            o.runtime_remaining=plan.size()-i;
            if(stage2_log::enabled(stage2_log::curve)||o.dry)
                report("curve_start: "+std::to_string(i+1)+"/"+std::to_string(plan.size())+" record="+std::to_string(r.index)+
                       " sigma="+std::to_string(r.sigma)+" B1="+std::to_string(r.b1)+" checksum="+(r.checksum?"verified":"absent")+
                       " curve_model="+(r.edwards?std::string("ed"):std::string("mont"))+(r.edwards?"":" param="+std::to_string(r.param)));
            if(o.dry)continue;
            if(o.plan_only) {
                engine.plan(o,r,b2,d);
            }
        }
        if(!queue && o.dry && task_completed)
            report("validated "+std::to_string(plan.size())+" curves; B2="+std::to_string(b2));
        if(task_completed && persist && !queue && state.done==state.total) {
            if(legacy_direct)publish_outcomes(state,progress,true);
            else if(!state.nf_keys.empty()) {
                {
                    const ecm_io::FileLock lock(progress.u8string());
                    ledger.refresh(progress);
                    const auto id=scope+"NF";
                    if(!ledger.publications.count(id)) {
                        const auto batch=ecm_results::aggregate_nf(state.latest_nf,state.nf_keys.size())+'\n';
                        ledger.publications.emplace(id,ecm_handoff::Publication{
                            ecm_io::file_identity(fs::u8path(o.submission)),batch});
                        ledger.commit_publication(progress,id);
                    }
                }
                publish_direct(ledger,progress,scope);
            }
        }
        if(!queue||o.dry||o.plan_only)break;
        if(!task_completed && !(cancelled && cancelled()))break;
        worker_options.runtime_prepare_hints=std::move(o.runtime_prepare_hints);
        worker_options.runtime_route_hints=std::move(o.runtime_route_hints);
    }
    if(stage2_log::enabled(stage2_log::curve)||startup.dry)
        report(std::string(startup.plan_only?"plan_complete":startup.dry?"dry_run_complete":stop_requests?"stage2_stopped":"stage2_complete")+
               ": curves_this_run="+std::to_string(completed)+" invalid_tasks="+std::to_string(failed_tasks));
    return failed_tasks?1:!queue&&stop_requests?130:0;
}
}
