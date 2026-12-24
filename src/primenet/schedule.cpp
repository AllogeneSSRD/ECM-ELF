#include "client.h"
#include "ecm/integer.h"
#include "io/stage2_handoff.h"
#include "io/stage1_binary.h"
#include "sync/stage2.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <tuple>

namespace primenet {
namespace {
// Use the bit length of the actual Type 5 exponent. Adding the individual
// lengths overcounts multi-factor assignments.
unsigned factor_bits(const std::vector<std::string> &factors, uint64_t exponent) {
    if (factors.empty())
        return 0;
    ecm_edwards::Integer product, factor;
    mpz_set_ui(product.v, 1);
    for (const auto &s : factors) {
        if (s.size() > exponent || mpz_set_str(factor.v, s.c_str(), 10) || mpz_cmp_ui(factor.v, 2) < 0)
            return 0;
        mpz_mul(product.v, product.v, factor.v);
        if (mpz_sizeinbase(product.v, 2) > exponent) return 0;
    }
    mpz_sub_ui(product.v, product.v, 1);
    return unsigned(mpz_sizeinbase(product.v, 2));
}

// For a Mersenne queue row the known factors determine the handoff width
// without constructing the modulus. Generic rows keep all possible routes.
template<class Task> size_t handoff_width(const Task &task) {
    if (task.k != "1" || task.b != "2" || task.c != "-1") return 0;
    if (task.factors.empty()) return task.n;
    const auto bits = factor_bits(task.factors, task.n);
    return bits && bits <= task.n ? size_t(task.n) - bits + 1 : 0;
}

uint64_t rounded_seconds(double seconds) {
    return seconds >= double(INT64_MAX) ? uint64_t(INT64_MAX) : uint64_t(std::ceil(seconds));
}

struct Load {
    uint64_t first = 0, second = 0, open = 0, incoming = 0;
    double s1 = 0, s2 = 0, peak = 0;
    bool busy = false, blocked = false, pending_result = false;
    PrpLoad prp;
    double queued() const { return double(second) * s2; }
    double cache() const { return double(first) * s1 + double(prp.seconds); }
    uint64_t local() const { return rounded_seconds(cache() + queued()); }
    bool unknown() const { return (first && !s1) || (second && !s2); }
};

// All configured routes, including those used by work queued before a
// preference or exponent-range change.
std::set<int> receivers(const Config &c, const Worker &w) {
    std::set<int> ids;
    auto spec = trim(w.s1.auto_stage2_workers);
    if (spec.empty())
        ids.insert(w.number);
    else if (spec == "auto") {
        for (const auto &receiver : c.workers)
            if (receiver.queue == w.receiver_queue && receiver.s2.worktodo_skip != 2)
                ids.insert(receiver.number);
    } else if (stage2_worker_slices(spec)) {
        std::vector<Stage2WorkerRule> rules;
        if (!parse_stage2_worker_slices(spec, rules))
            return {};
        for (auto &rule : rules)
            ids.insert(rule.workers.begin(), rule.workers.end());
    } else {
        std::vector<int> list;
        if (!parse_stage2_worker_ids(spec, list))
            return {};
        ids.insert(list.begin(), list.end());
    }
    for (int i : ids)
        if (i < 1 || size_t(i) > c.workers.size() || c.worker(i).s2.worktodo_skip == 2 ||
            c.worker(i).queue != w.receiver_queue)
            return {};
    return ids;
}
bool has_route(const Worker &w, const std::set<int> &destinations) {
    return w.s1.handoff_mode == "ecm-elf" && !destinations.empty();
}

// Before ga, a cofactor may be smaller than min_exponent. It cannot be
// wider than max_exponent. Only a guaranteed full-number request has a floor.
std::set<int> fetch_routes(const Worker &w, const std::set<int> &all,
                           const std::vector<Stage2WorkerRule> &rules) {
    if (all.empty() || rules.empty()) return all;
    const auto &o = w.options;
    const size_t low = o.assignment_guard == "strict" && !work_preference(o.work_preference).assignment.cofactor
        ? std::max<size_t>(1, o.min_exponent) : 1;
    std::set<int> result;
    for (const auto &rule : rules)
        if ((!o.max_exponent || rule.first_bit <= size_t(o.max_exponent)) &&
            (!rule.end_bit || *rule.end_bit > low))
            result.insert(rule.workers.begin(), rule.workers.end());
    return result;
}

struct Handoff {
    int source;
    size_t position, bits;
    uint64_t curves;
    double at = 0;
};

// Model one delivery per queue row. Producers run concurrently. Within one
// producer, use queue order and assume immediate delivery if timing is missing.
void forecast(std::vector<Handoff> &events, std::map<int, Load> &loads,
              const std::map<int, std::set<int>> &routes,
              const std::map<int, std::vector<Stage2WorkerRule>> &slices,
              std::map<int, size_t> rows) {
    std::stable_sort(events.begin(), events.end(), [](const auto &a, const auto &b) {
        return std::tie(a.source, a.position) < std::tie(b.source, b.position);
    });
    std::map<int, double> produced, available;
    for (auto &event : events) {
        auto &source = loads.at(event.source);
        event.at = (produced[event.source] += double(event.curves) * source.s1);
    }
    std::stable_sort(events.begin(), events.end(), [](const auto &a, const auto &b) { return a.at < b.at; });
    for (auto &[n, x] : loads)
        available[n] = x.peak = x.queued();
    for (const auto &event : events) {
        const auto &rules = slices.at(event.source);
        const auto &all = routes.at(event.source);
        if (all.empty()) continue;
        int to = 0;
        auto consider = [&](int n) {
            if (!to || std::tie(rows[n], n) < std::tie(rows[to], to)) to = n;
        };
        if (event.bits && !rules.empty()) {
            for (int n : stage2_workers_for_bits(rules, event.bits)) consider(n);
        } else {
            for (int n : all) consider(n);
        }
        if (!to) {
            loads.at(event.source).blocked = true;
            continue;
        }
        ++rows[to];
        auto &x = loads.at(to);
        x.incoming += event.curves;
        // A single worker cannot drain its Stage2 queue while producing Stage1.
        const double service_time = std::max(0., event.at - produced[to]);
        auto &finish = available[to];
        finish = std::max(finish, service_time) + double(event.curves) * x.s2;
        x.peak = std::max(x.peak, finish - service_time);
    }
}

std::string backlog_reason(const Config &c, const std::set<int> &candidates, bool strict,
                           const std::map<int, Load> &loads, const Json &scheduler, Json &details) {
    std::string reason;
    for (int n : candidates) {
        const auto &x = loads.at(n);
        const auto &latch = scheduler.get(std::to_string(n));
        const auto limit = uint64_t(c.worker(n).options.stage2_backlog_hours) * 3600;
        std::string cause;
        if (x.blocked || x.busy) cause = "stage2_review";
        else if (!x.s2 && (x.second || (strict && x.incoming))) cause = "stage2_sampling";
        else if (count(latch, strict ? "forecast_full" : "queued_full"))
            cause = strict && !count(latch, "queued_full") ? "stage2_forecast" : "stage2_backlog";
        else {
            // Only one of the interchangeable receivers has to accept the handoff.
            details = array();
            return {};
        }
        if (reason.empty()) reason = cause;
        auto row = object();
        row.set("worker", num(n));
        row.set("reason", str(cause));
        if (x.s2 || !x.second) row.set("queued", num(rounded_seconds(x.queued())));
        if (x.s2 || !x.incoming) row.set("incoming", num(rounded_seconds(double(x.incoming) * x.s2)));
        if (x.s2 || (!x.second && !x.incoming)) row.set("peak", num(rounded_seconds(x.peak)));
        row.set("limit", num(limit));
        row.set("resume", num(limit / 2));
        details.items.push_back(std::move(row));
    }
    return reason;
}

struct Segment {
    uint64_t lo, hi;
    int worker;
    bool done, partial;
    std::string group;
    bool projected = false;
    bool cancelled = false;
};
// Use half-open intervals to union duplicate PART and final records, even for
// an assignment whose curve count is too large to allocate one bit per curve.
struct Ranges {
    std::string aid;
    fs::path save;
    std::vector<Segment> parts;
    void measure(TaskProgress &p) {
        auto ledger = ecm_handoff::Ledger::read(ecm_handoff::checkpoint_path(save));
        std::set<uint64_t> cuts, completed;
        for (auto &r : parts) {
            auto producer = ledger.producers.find(r.group);
            if (r.group.empty() && !r.projected) {
                producer = std::find_if(ledger.producers.begin(), ledger.producers.end(), [&](const auto& entry) {
                    const auto& source = entry.second;
                    return r.lo >= source.saved_start && r.hi <= source.saved_start + source.saved_count &&
                           source.status == ecm_handoff::Status::Factored;
                });
            }
            // A Stage1 hit seals any previously issued PART ranges. The
            // closure may be empty and must never count as a completed NF.
            r.cancelled = r.lo == r.hi || (producer != ledger.producers.end() &&
                                           producer->second.status == ecm_handoff::Status::Factored);
            if (r.cancelled) {
                p.cancelled_prefix = true;
                if (r.done && !r.partial)
                    p.source_done = true;
            } else if (r.done && !r.partial)
                p.finished = true;
            cuts.insert(r.lo);
            cuts.insert(r.hi);
        }
        for (auto &group : ledger.curves) {
            if (group.first.compare(0, 2, "D|") == 0) continue; // Direct runs are private to their request.
            for (auto &curve : group.second)
                // An old target's completed position is not a receipt for
                // the projected task at the same absolute save position.
                if (curve.first && !ledger.cancelled(group.first, curve.first)) {
                    const auto record = curve.first - 1;
                    auto &proof = curve.second;
                    if (!aid.empty()) {
                        auto row = parse(proof.report);
                        if (row.has("aid") && row.get("aid").text() != aid)
                            continue;
                    }
                    completed.insert(record);
                }
        }
        for (auto i = cuts.begin(); i != cuts.end() && std::next(i) != cuts.end(); ++i) {
            auto lo = *i, hi = *std::next(i);
            const Segment *best = nullptr;
            for (auto &part : parts)
                if (part.lo <= lo && part.hi >= hi &&
                    (!best || (best->cancelled && !part.cancelled) ||
                     (best->cancelled == part.cancelled && (part.done || (!best->done && part.partial)))))
                    best = &part;
            if (!best)
                continue;
            uint64_t done = best->done && !best->cancelled
                                ? hi - lo
                                : std::distance(completed.lower_bound(lo), completed.lower_bound(hi));
            p.first += hi - lo;
            p.second += done;
            if (!best->cancelled && hi - lo > done)
                p.assigned[best->worker] += hi - lo - done;
        }
    }
};
} // namespace

bool Config::has_ecm_route(const Worker &w) const {
    return has_route(w, receivers(*this, w));
}

Schedule::Schedule(const Config &c, Json &state, uint64_t now) {
    std::map<int, Load> load;
    std::map<int, std::vector<PrpLane>> prps;
    std::map<int, size_t> positions;
    std::map<int, std::set<int>> routes;
    std::map<int, std::vector<Stage2WorkerRule>> slices;
    std::vector<Handoff> incoming;
    std::map<std::string, std::pair<size_t, size_t>> sources;
    std::map<std::pair<std::string, fs::path>, Ranges> spans;
    auto mock = c.dir / "mock.json";
    const auto scenario = !c.live() && fs::exists(mock) ? parse(ecm_io::read_file(mock)) : object();
    auto &scheduler = field(state, "scheduler");
    auto &jobs = field(state, "jobs");
    const AssignmentIndex assignments(jobs);
    auto available = id(scenario.get("assignments").dump() + state.get("preferences").text());
    const bool changed = scheduler.get("available").text() != available;
    scheduler.set("available", str(available));
    for (auto &w : c.workers) {
        const int n = w.number;
        auto &x = load[n];
        auto &timing = scenario.get("timings").get(std::to_string(n));
        if (changed)
            field(scheduler, std::to_string(n)).set("retry", num(0));
        const auto &observed = scheduler.get(std::to_string(n));
        x.s1 = double(count(timing.has("stage1_seconds") ? timing : observed, "stage1_seconds"));
        x.s2 = double(count(timing.has("stage2_seconds") ? timing : observed, "stage2_seconds"));
        require(x.s1 <= 31536000 && x.s2 <= 31536000, "invalid simulated curve time");
        routes[n] = receivers(c, w);
        auto &rules = slices[n];
        if (!routes[n].empty() && stage2_worker_slices(w.s1.auto_stage2_workers))
            parse_stage2_worker_slices(w.s1.auto_stage2_workers, rules);
    }
    // Read each shared file once per snapshot. Only route a live section to
    // a worker configured for this path. Finished files can span many workers.
    std::set<std::string> queues, finished;
    auto scan = [&](const Worker &owner, bool done) {
        const auto &path = done ? owner.finished : owner.queue;
        if (!(done ? finished : queues).insert(path).second || !fs::exists(fs::u8path(path)))
            return;
        std::istringstream in(ecm_io::read_file(fs::u8path(path)));
        std::string line;
        int worker = 1;
        while (std::getline(in, line)) {
            line = ecm_queue::task_text(line);
            if (line.empty() || line.front() == '#' || line.front() == ';')
                continue;
            bool bracket = false;
            if (int index = ecm_worktodo_parse_worker_header(line, &bracket)) {
                worker = index;
                continue;
            }
            if (bracket)
                continue;
            if (!done && (worker < 1 || size_t(worker) > c.workers.size() || c.worker(worker).queue != path)) {
                // A leftover copy in an obsolete section is not a successful move.
                // It must not contribute load or be mistaken for a second free assignment.
                Ecm2Task ecm;
                EcmStage2Task stage1;
                ecm_prpcf::Assignment prp;
                std::string error, aid;
                if (ecm_parse_ecm2_line(line, ecm, error))
                    aid = ecm.aid;
                else if (ecm_parse_stage1_line(line, stage1, error))
                    aid = stage1.aid;
                else if (ecm_prpcf::is_assignment(line) && ecm_prpcf::parse_assignment(line, prp, error))
                    aid = prp.aid;
                if (const auto *entry = assignments.find(jobs, aid))
                    progress[entry->first].blocked = true;
                continue;
            }
            const auto &w = done ? owner : c.worker(worker);
            if (!done)
                ++positions[worker];
            EcmStage2Task s;
            Ecm2Task e;
            std::string err;
            if (ecm_prpcf::is_assignment(line)) {
                ecm_prpcf::Assignment a;
                const bool parsed = ecm_prpcf::parse_assignment(line.substr(0, line.find(" # PRP ")), a, err);
                const bool eligible = parsed && a.b1.empty() && a.b2.empty();
                const auto *entry = parsed ? assignments.find(jobs, a.aid) : nullptr;
                if (entry)
                    a.aid = entry->first;
                if (!done && eligible) {
                    const auto rank = w.s1.worktodo_priority.rank(a.dc ? ecm_config::QueueKind::PrpDC
                                                                       : ecm_config::QueueKind::Prp);
                    prps[worker].push_back({entry ? a.aid : std::string{}, unsigned(a.p), int(rank),
                                            positions[worker], factor_bits(a.factors, a.p)});
                }
                if (!entry) {
                    if (!done) {
                        if (!eligible)
                            load[worker].busy = true;
                        if (eligible && !a.aid.empty())
                            local_prp[worker].push_back(line);
                    }
                    continue;
                }
                const auto &job = entry->second;
                if (job.get("phase").text() == "accepted")
                    continue;
                auto &p = progress[a.aid];
                const AssignmentKind actual{WorkFamily::Prp, !a.factors.empty(), a.dc};
                if (a.p != count(job, "exponent") || job.get("prp").text() != actual.name() ||
                    a.factors.size() != job.get("known").items.size() ||
                    !std::equal(a.factors.begin(), a.factors.end(), job.get("known").items.begin(),
                                [](const auto &value, const auto &item) { return value == item.text(); }))
                    p.blocked = true;
                if (done)
                    p.finished = p.source_done = true;
                else {
                    if (p.active || !eligible) {
                        p.blocked = true;
                        load[worker].blocked = true;
                        if (p.queue_worker)
                            load[p.queue_worker].blocked = true;
                    }
                    p.queue_worker = worker;
                    p.active = p.source_present = true;
                }
                continue;
            }
            if (ecm_parse_stage2_line(line, s, err)) {
                const auto *entry = assignments.find(jobs, s.aid);
                if (entry)
                    s.aid = entry->first;
                const bool tracked = entry && entry->second.get("phase").text() != "accepted";
                if (tracked && (is_prp(entry->second) || (!s.modulus_from_save &&
                    (s.k != "1" || s.b != "2" || s.c != "-1" || s.n != count(entry->second, "exponent"))))) {
                    progress[s.aid].blocked = true;
                    if (!done)
                        load[worker].blocked = true;
                    continue;
                }
                if (!tracked && done)
                    continue;
                const bool closure = !s.partial && !s.handoff_group.empty();
                if ((!s.curves_to_run && !closure) || s.skip_curves > UINT64_MAX - s.curves_to_run) {
                    if (!done)
                        load[worker].blocked = true;
                    if (tracked)
                        progress[s.aid].blocked = true;
                    continue;
                }
                auto file = (c.path.parent_path() / fs::u8path(s.save_name)).lexically_normal();
                auto &spansForSave = spans[{s.aid, file}];
                spansForSave.aid = s.aid;
                spansForSave.save = file;
                spansForSave.parts.push_back({s.skip_curves, s.skip_curves + s.curves_to_run, worker, done,
                                              s.partial, s.handoff_group, s.project_cofactor});
                if (tracked && !done)
                    progress[s.aid].active = true;
                if (tracked && s.project_cofactor)
                    progress[s.aid].cofactor = true;
                continue;
            }
            bool initial = ecm_parse_ecm2_line(line, e, err);
            if (initial || ecm_parse_stage1_line(line, s, err)) {
                const auto bits = done || slices[worker].empty() ? 0 :
                                  initial ? handoff_width(e) : handoff_width(s);
                const auto *entry = assignments.find(jobs, initial ? e.aid : s.aid);
                if (entry && entry->second.get("phase").text() != "accepted") {
                    auto &p = progress[entry->first];
                    const auto &job = entry->second;
                    const bool wrong_target = initial
                        ? e.k != "1" || e.b != "2" || e.c != "-1" || e.n != count(job, "exponent")
                        : s.k != "1" || s.b != "2" || s.c != "-1" || s.n != count(job, "exponent");
                    // A live Stage1 source identifies the local owner. PART and final
                    // Stage2 rows may legitimately be distributed across other workers.
                    bool conflict = is_prp(job) || wrong_target ||
                        (initial && (e.B1 != count(job, "b1") || e.curves_to_run != count(job, "curves")));
                    if (!done && (worker != count(job, "worker") || w.queue != job.get("queue").text() ||
                                  w.finished != job.get("finished").text())) {
                        Ecm2Task planned;
                        double b1 = 0;
                        conflict |= !ecm_parse_ecm2_line(job.get("line").text(), planned, err) ||
                                    planned.factors != (initial ? e.factors : s.factors) ||
                                    (!initial && (!ecm_extract_b1_from_save_name(s.save_name, &b1, err) ||
                                                  b1 != count(job, "b1") || s.curves_to_run > count(job, "curves")));
                    }
                    if (conflict || (!done && p.source_present)) {
                        p.blocked = true;
                        if (!done)
                            load[worker].blocked = true;
                        if (p.queue_worker)
                            load[p.queue_worker].blocked = true;
                    }
                    if (done) {
                        p.source_done = true;
                        p.first = count(job, "curves");
                    } else {
                        p.queue_worker = worker;
                        p.active = true;
                        p.source_present = true;
                        sources[entry->first] = {positions[worker], bits};
                    }
                } else if (!done) {
                    uint64_t curves = initial ? (e.has_curves ? e.curves_to_run : 100) : s.curves_to_run;
                    load[worker].first += curves;
                    if (curves && w.s1.handoff_mode == "ecm-elf")
                        incoming.push_back({worker, positions[worker], bits, curves});
                }
            } else if (!done)
                load[worker].busy = true;
        }
    };
    for (auto &w : c.workers) {
        scan(w, false);
        scan(w, true);
        for (const auto &line :
             ecm_stage2_pending_lines(w.queue + ".stage2_pending_worker" + std::to_string(w.number))) {
            EcmStage2Task handoff;
            std::string error;
            if (!ecm_parse_stage2_line(line, handoff, error)) {
                load[w.number].blocked = true;
                continue;
            }
            if (const auto *entry = assignments.find(jobs, handoff.aid)) {
                auto &p = progress[entry->first];
                p.active = p.handoff_pending = true;
                p.cofactor |= handoff.project_cofactor;
                if (!p.source_present) sources[entry->first] = {0, handoff_width(handoff)};
            } else
                load[w.number].busy = true;
        }
    }
    for (auto &entry : spans) {
        auto &span = entry.second;
        TaskProgress manual;
        if (assignments.find(jobs, span.aid))
            span.measure(progress[span.aid]);
        else {
            span.measure(manual);
            for (auto &[n, amount] : manual.assigned)
                load[n].second += amount;
        }
    }
    for (auto &[key, job] : jobs.members) {
        if (job.get("phase").text() == "accepted")
            continue;
        auto &p = progress[key];
        const int owner = int(count(job, "worker"));
        if (job.get("phase").text() == "factored") {
            if (!p.active)
                continue;
            job.set("phase", str("queued"));
        }
        if (p.queue_worker && p.queue_worker != owner) {
            // Until PrimeNet confirms the transfer, neither queue may refill
            // on the assumption that the other worker owns this assignment.
            if (auto old = load.find(owner); old != load.end())
                old->second.blocked = true;
            load[p.queue_worker].blocked = true;
            if (job.get("phase").text() != "queued" || p.finished || p.source_done)
                p.blocked = true;
        }
        // Never create a scheduling lane for a deleted worker. A surviving
        // receiver still owns its actual Stage2 ranges, not the missing Stage1.
        const int n = p.queue_worker ? p.queue_worker : owner;
        const auto lane = load.find(n);
        if (lane != load.end())
            ++lane->second.open;
        if (is_prp(job)) {
            if (lane == load.end())
                continue;
            if (!p.active && !p.finished && job.get("phase").text() == "new") {
                const auto type = job.get("prp").text();
                const auto rank = c.worker(n).s1.worktodo_priority.rank(
                    type == "PRPCF-DC" || type == "PRPDC" ? ecm_config::QueueKind::PrpDC
                                                          : ecm_config::QueueKind::Prp);
                prps[n].push_back({key, unsigned(count(job, "exponent")), int(rank), positions[n] + 2});
            }
            if (p.blocked || (!p.active && !p.finished))
                lane->second.blocked = true;
            continue;
        }
        const auto total = count(job, "curves");
        p.first = std::min(total, p.first);
        p.second = std::min(total, p.second);
        if (total && p.second == total)
            p.finished = true;
        // Only actual remaining ranges count after a final receipt. A
        // cofactor handoff can have fewer usable endpoints than the request.
        uint64_t left = total - p.second;
        for (auto &[k, v] : p.assigned) {
            auto part = std::min(left, v);
            load.at(k).second += part;
            left -= part;
        }
        if (lane == load.end())
            continue;
        auto &x = lane->second;
        if (!total || job.get("phase").text() != "queued" || p.blocked)
            x.blocked = true;
        x.pending_result |= p.finished;
        x.first += total - p.first;
        if (left && !p.finished && !(p.source_done && (p.cofactor || p.cancelled_prefix) && !p.handoff_pending)) {
            const auto [position, bits] = sources[key];
            incoming.push_back({n, position, bits, left});
        }
        if (!p.active && !p.finished)
            x.blocked = true;
        if (total) {
            const auto a = x.s1;
            double b = 0;
            for (int k : routes[n])
                b = std::max(b, load[k].s2);
            p.percent =
                (a && b) ? 100. * (p.first * a + p.second * b) / total / (a + b) : 100. * p.second / total;
        }
    }
    for (auto &w : c.workers) {
        auto &x = load[w.number];
        auto &slot = field(scheduler, std::to_string(w.number));
        x.prp = measure_prp(c, w, prps[w.number], jobs, slot, progress, now);
        x.blocked |= x.prp.damaged;
    }
    // A complete transition on an unshared route supplies a conservative
    // seconds/curve observation. Never infer a rate from an instant replay.
    for (auto &[aid, job] : jobs.members) {
        if (job.get("phase").text() != "queued")
            continue;
        int source = int(count(job, "worker"));
        auto &p = progress[aid];
        uint64_t total = count(job, "curves");
        if (!total || p.blocked || (p.queue_worker && p.queue_worker != source) ||
            !routes.count(source) || load.at(source).open != 1 || routes.at(source).size() != 1)
            continue;
        auto record = [&](int worker, const char *stage, uint64_t since) {
            if (!since || now <= since || now - since > total * 86400)
                return;
            field(scheduler, std::to_string(worker)).set(stage, num((now - since + total - 1) / total));
        };
        if (p.first == total && p.second < total && !job.has("handoff_at")) {
            record(source, "stage1_seconds", count(job, "queued_at"));
            job.set("handoff_at", num(now));
        }
        if (p.second == total && !job.has("finished_at")) {
            const int receiver = *routes[source].begin();
            if (!load[receiver].second)
                record(receiver, "stage2_seconds", count(job, "handoff_at"));
            job.set("finished_at", num(now));
        }
    }
    // Keep the existing conservative completion-date bound for PrimeNet.
    // These are alternative worst cases, never queue entries or refill inputs.
    std::map<int, double> pending_by_source, deadline_work;
    for (const auto &event : incoming)
        pending_by_source[event.source] += double(event.curves);
    for (const auto &[source, curves] : pending_by_source)
        for (int k : routes[source])
            deadline_work[k] += curves * load[k].s2;
    auto deadline = [&](int n) {
        return rounded_seconds(double(load[n].local()) + deadline_work[n]);
    };
    for (auto &[key, p] : progress) {
        const auto *entry = assignments.find(jobs, key);
        if (!entry || is_prp(entry->second) || entry->second.get("phase").text() == "factored")
            continue;
        const int n = p.queue_worker ? p.queue_worker : int(count(entry->second, "worker"));
        if (!routes.count(n))
            continue;
        p.eta = deadline(n);
        uint64_t downstream = 0;
        for (int k : routes[n])
            if (k != n)
                downstream = std::max(downstream, deadline(k));
        p.eta += downstream;
    }
    for (auto &[key, v] : state.get("outbox").members) {
        if (v.get("state").text() == "accepted")
            continue;
        if (const auto *entry = assignments.find(jobs, v.get("aid").text())) {
            const auto owner = load.find(int(count(entry->second, "worker")));
            if (owner != load.end())
                owner->second.blocked = true;
        }
    }
    for (auto &w : c.workers) {
        auto &x = load[w.number];
        // Live rates describe this worker's local load. Apply them after computing
        // assignment progress so rate fluctuations cannot move a reported percentage
        // backwards or turn a partial queue estimate into a server deadline.
        if (x.first || x.second || !incoming.empty()) {
            const auto sample = c.curve_timing(w);
            const auto &timing = scenario.get("timings").get(std::to_string(w.number));
            if (sample.stage1 && !timing.has("stage1_seconds")) x.s1 = sample.stage1;
            if (sample.stage2 && !timing.has("stage2_seconds")) x.s2 = sample.stage2;
        }
    }
    forecast(incoming, load, routes, slices, positions);
    for (auto &w : c.workers) {
        const auto &x = load.at(w.number);
        auto &latch = field(scheduler, std::to_string(w.number));
        const double cap = w.options.stage2_backlog_hours * 3600.;
        // Separate high/low watermarks for sources sharing a receiver.
        // Ignore legacy "full", which included duplicated reservations.
        auto update = [&](const char *key, double seconds) {
            if (seconds <= cap / 2) latch.set(key, num(0));
            else if (seconds >= cap) latch.set(key, num(1));
        };
        update("queued_full", x.queued());
        update("forecast_full", x.peak);
    }
    // Older journals only stored the comma-separated, fully acknowledged list.
    std::istringstream previous(state.get("preferences").text());
    const auto retry_from = count(state, "preference_retry_from");
    for (auto &w : c.workers) {
        int n = w.number;
        const auto &o = w.options;
        const auto &preference = work_preference(o.work_preference);
        auto &x = load[n];
        auto &latch = field(scheduler, std::to_string(n));
        auto target = uint64_t(o.work_cache_hours) * 3600;
        if (!target || x.cache() <= target / 2)
            latch.set("refill", num(1));
        else if (x.cache() >= target)
            latch.set("refill", num(0));
        std::string why;
        const auto candidates = fetch_routes(w, routes[n], slices[n]);
        auto receivers_info = array();
        if (count(state, "preference_mismatch"))
            why = "review";
        else if (!o.auto_fetch)
            why = "paused";
        else if (w.s1.worktodo_skip == 1)
            why = "stage2_only";
        else if (preference.requires_stage2 && !has_route(w, candidates))
            why = "route";
        else if (x.blocked)
            why = "review";
        else if (x.open + local_prp[n].size() >= uint64_t(o.max_assignments))
            why = "assignment_limit";
        else if (x.prp.sampling && target)
            why = "prp_sampling";
        else if (x.busy || (x.first && !x.s1) ||
                 (x.pending_result && !x.first && !x.second && !x.prp.tasks && routes[n].count(n)))
            why = "unknown_duration";
        else if (!count(latch, "refill"))
            why = "cache";
        else if (count(latch, "retry") > now)
            why = "no_work";
        else if (preference.requires_stage2 && o.stage2_backlog_guard != "off")
            why = backlog_reason(c, candidates, o.stage2_backlog_guard == "strict", load, scheduler, receivers_info);
        if (why.empty()) {
            why = "ready";
            ready.push_back(n);
        }
        auto row = object();
        row.set("worker", num(n));
        std::string legacy;
        std::getline(previous, legacy, ',');
        const bool unverified = count(latch, "preference_unverified") != 0;
        const auto prior = latch.get("last_preference").text(unverified ? "" : legacy);
        row.set("work_preference", num(o.work_preference));
        row.set("assignment_guard", str(o.assignment_guard));
        row.set("stage2_backlog_guard", str(o.stage2_backlog_guard));
        if (!receivers_info.items.empty()) row.set("backlog_receivers", std::move(receivers_info));
        if (!prior.empty())
            row.set("last_preference", num(integer(prior, "last_preference")));
        const auto last_sent = unverified ? latch.get("sent_preference").text() : prior;
        const bool sent = count(state, "registered") && (!retry_from || uint64_t(n) < retry_from) &&
                          last_sent == std::to_string(o.work_preference);
        row.set("preference_status", str(!sent ? "pending" : unverified ? "sent" : "synced"));
        // positions advances once per queue row, never for finished work,
        // pending handoffs or projected Stage2 load on candidate receivers.
        row.set("worktodo_tasks", num(positions[n]));
        row.set("open", num(x.open));
        row.set("stage1", num(x.first));
        row.set("stage2", num(x.second));
        row.set("stage2_incoming", num(x.incoming));
        const auto seconds = x.local();
        row.set("seconds", num(seconds));
        row.set("prp_seconds", num(x.prp.seconds));
        row.set("prp_tasks", num(x.prp.tasks));
        // A fetch policy (e.g. paused) can mask a missing rate. Describe duration independently.
        const bool incomplete = x.busy || x.unknown() || x.prp.sampling || why == "unknown_duration" ||
                                (!seconds && (positions[n] || x.blocked || x.open));
        row.set("duration_state", str(incomplete ? (seconds ? "partial" : "unknown")
                                                : (seconds ? "estimated" : "empty")));
        if (x.busy || x.unknown() || why == "unknown_duration") {
            const auto detail = x.busy              ? "other_work"
                                : x.first && !x.s1  ? "stage1_rate"
                                : x.second && !x.s2 ? "stage2_rate"
                                                    : "pending_result";
            row.set("timing_wait", str(detail));
        }
        row.set("status", str(why));
        view.items.push_back(row);
    }
    std::stable_sort(ready.begin(), ready.end(), [&](int a, int b) {
        auto priority = [&](int n) {
            return std::make_pair(load[n].cache(), count(scheduler.get(std::to_string(n)), "turn"));
        };
        return priority(a) < priority(b);
    });
}
} // namespace primenet
