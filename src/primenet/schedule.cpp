#include "client.h"
#include "ecm/integer.h"
#include "io/stage2_handoff.h"
#include "io/stage1_binary.h"
#include "sync/stage2.h"
#include <algorithm>
#include <numeric>

namespace primenet {
namespace {
// Use the bit length of the actual Type 5 exponent. Adding the individual
// lengths overcounts multi-factor assignments.
unsigned factor_bits(const ecm_prpcf::Assignment &task) {
    ecm_edwards::Integer product, factor;
    mpz_set_ui(product.v, 1);
    for (const auto &s : task.factors) {
        if (s.size() > task.p || mpz_set_str(factor.v, s.c_str(), 10) || mpz_cmp_ui(factor.v, 2) < 0)
            return 0;
        mpz_mul(product.v, product.v, factor.v);
        if (mpz_sizeinbase(product.v, 2) > task.p) return 0;
    }
    mpz_sub_ui(product.v, product.v, 1);
    return unsigned(mpz_sizeinbase(product.v, 2));
}

struct Load {
    uint64_t first = 0, second = 0, open = 0, s1 = 0, s2 = 0;
    bool busy = false, blocked = false;
    PrpLoad prp;
    uint64_t local() const { return first * s1 + second * s2 + prp.seconds; }
    bool unknown() const { return (first && !s1) || (second && !s2); }
};

// The modulus is not known before ga. Reserve space on every possible slice.
// For interchangeable destinations this is deliberately conservative.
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
struct Segment {
    uint64_t lo, hi;
    int worker;
    bool done, partial;
    std::string group;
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
            const auto producer = ledger.producers.find(r.group);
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
        for (auto &group : ledger.curves)
            for (auto &curve : group.second)
                if (curve.first) {
                    const auto record = curve.first - 1;
                    auto &proof = curve.second;
                    if (!aid.empty()) {
                        auto row = parse(proof.report);
                        if (row.has("aid") && row.get("aid").text() != aid)
                            continue;
                    }
                    completed.insert(record);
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
            if (!best->cancelled)
                p.assigned[best->worker] += hi - lo - done;
        }
    }
};
} // namespace

Schedule::Schedule(const Config &c, Json &state, uint64_t now) {
    std::map<int, Load> load;
    std::map<int, std::vector<PrpLane>> prps;
    std::map<int, size_t> positions;
    std::map<int, std::set<int>> routes;
    std::map<std::pair<std::string, fs::path>, Ranges> spans;
    auto mock = c.dir / "mock.json";
    const auto scenario = !c.live() && fs::exists(mock) ? parse(ecm_io::read_file(mock)) : object();
    auto &scheduler = field(state, "scheduler");
    auto &jobs = field(state, "jobs");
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
        x.s1 = timing.has("stage1_seconds") ? count(timing, "stage1_seconds")
                                            : count(observed, "stage1_seconds");
        x.s2 = timing.has("stage2_seconds") ? count(timing, "stage2_seconds")
                                            : count(observed, "stage2_seconds");
        require(x.s1 <= 31536000 && x.s2 <= 31536000, "invalid simulated curve time");
        routes[n] = receivers(c, w);
    }
    std::set<std::string> finished;
    auto scan = [&](const Worker &w, bool done) {
        const auto &path = done ? w.finished : w.queue;
        if ((done && !finished.insert(path).second) || !fs::exists(fs::u8path(path)))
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
            if (bracket || (!done && worker != w.number))
                continue;
            if (!done)
                ++positions[worker];
            EcmStage2Task s;
            Ecm2Task e;
            std::string err;
            if (ecm_prpcf::is_assignment(line)) {
                ecm_prpcf::Assignment a;
                const bool parsed = ecm_prpcf::parse_assignment(line.substr(0, line.find(" # PRP ")), a, err);
                const bool eligible = parsed && !a.factors.empty() && a.b1.empty() && a.b2.empty();
                if (!done && eligible) {
                    const auto rank = w.s1.worktodo_priority.rank(a.dc ? ecm_config::QueueKind::PrpDC
                                                                       : ecm_config::QueueKind::Prp);
                    prps[worker].push_back({jobs.has(a.aid) ? a.aid : std::string{}, unsigned(a.p), int(rank),
                                            positions[worker], factor_bits(a)});
                }
                if (!parsed || !jobs.has(a.aid)) {
                    if (!done) {
                        if (!eligible)
                            load[worker].busy = true;
                        if (eligible && !a.aid.empty())
                            local_prp[worker].push_back(line);
                    }
                    continue;
                }
                const auto &job = jobs.get(a.aid);
                if (job.get("phase").text() == "accepted")
                    continue;
                auto &p = progress[a.aid];
                if (a.p != count(job, "exponent") || job.get("prp").text() != (a.dc ? "PRPCF-DC" : "PRPCF") ||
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
                const bool tracked = jobs.has(s.aid) && jobs.get(s.aid).get("phase").text() != "accepted";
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
                                              s.partial, s.handoff_group});
                if (tracked && !done)
                    progress[s.aid].active = true;
                if (tracked && s.project_cofactor)
                    progress[s.aid].cofactor = true;
                continue;
            }
            bool initial = ecm_parse_ecm2_line(line, e, err);
            if (initial || ecm_parse_stage1_line(line, s, err)) {
                const auto &aid = initial ? e.aid : s.aid;
                if (jobs.has(aid) && jobs.get(aid).get("phase").text() != "accepted") {
                    auto &p = progress[aid];
                    auto &job = jobs.get(aid);
                    if (!done && (worker != count(job, "worker") ||
                                  (initial && (e.n != count(job, "exponent") || e.B1 != count(job, "b1") ||
                                               e.curves_to_run != count(job, "curves")))))
                        p.blocked = true;
                    if (done) {
                        p.source_done = true;
                        p.first = count(jobs.get(aid), "curves");
                    } else {
                        p.active = true;
                        p.source_present = true;
                    }
                } else if (!done) {
                    uint64_t curves = initial ? (e.has_curves ? e.curves_to_run : 100) : s.curves_to_run;
                    load[worker].first += curves;
                    if (w.s1.handoff_mode == "ecm-elf")
                        for (int k : routes[worker])
                            load[k].second += curves;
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
            if (jobs.has(handoff.aid)) {
                auto &p = progress[handoff.aid];
                p.active = p.handoff_pending = true;
                p.cofactor |= handoff.project_cofactor;
            } else
                load[w.number].busy = true;
        }
    }
    for (auto &entry : spans) {
        auto &span = entry.second;
        TaskProgress manual;
        if (jobs.has(span.aid))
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
        int n = int(count(job, "worker"));
        auto &x = load[n];
        if (job.get("phase").text() == "factored") {
            if (!p.active)
                continue;
            job.set("phase", str("queued"));
        }
        if (is_prp(job) && p.queue_worker && p.queue_worker != n) {
            // Until PrimeNet confirms the transfer, neither queue may refill
            // on the assumption that the other worker owns this assignment.
            x.blocked = load[p.queue_worker].blocked = true;
            if (job.get("phase").text() != "queued" || p.finished)
                p.blocked = true;
        }
        ++x.open;
        if (is_prp(job)) {
            if (!p.active && !p.finished && job.get("phase").text() == "new") {
                const auto rank = c.worker(n).s1.worktodo_priority.rank(job.get("prp").text() == "PRPCF-DC"
                                                                            ? ecm_config::QueueKind::PrpDC
                                                                            : ecm_config::QueueKind::Prp);
                prps[n].push_back({key, unsigned(count(job, "exponent")), int(rank), positions[n] + 2});
            }
            if (p.blocked || (!p.active && !p.finished))
                x.blocked = true;
            continue;
        }
        const auto total = count(job, "curves");
        if (!total || job.get("phase").text() != "queued" || p.blocked)
            x.blocked = true;
        p.first = std::min(total, p.first);
        p.second = std::min(total, p.second);
        if (total && p.second == total)
            p.finished = true;
        x.first += total - p.first;
        // Only actual remaining ranges count after a final receipt. A
        // cofactor handoff can have fewer usable endpoints than the request.
        uint64_t left = total - p.second;
        for (auto &[k, v] : p.assigned) {
            auto part = std::min(left, v);
            load[k].second += part;
            left -= part;
        }
        if (!p.finished && !(p.source_done && (p.cofactor || p.cancelled_prefix) && !p.handoff_pending))
            for (int k : routes[n])
                load[k].second += left;
        if (!p.active && !p.finished)
            x.blocked = true;
        if (total) {
            const auto a = x.s1;
            uint64_t b = 0;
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
        if (!total || p.blocked || load[source].open != 1 || routes[source].size() != 1)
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
    for (auto &[key, p] : progress) {
        int n = int(count(jobs.get(key), "worker"));
        if (is_prp(jobs.get(key)) || jobs.get(key).get("phase").text() == "factored")
            continue;
        p.eta = load[n].local();
        uint64_t downstream = 0;
        for (int k : routes[n])
            if (k != n)
                downstream = std::max(downstream, load[k].local());
        p.eta += downstream;
    }
    for (auto &[key, v] : state.get("outbox").members) {
        const auto aid = v.get("aid").text();
        if (jobs.has(aid) && v.get("state").text() != "accepted")
            load[int(count(jobs.get(aid), "worker"))].blocked = true;
    }
    for (auto &w : c.workers) {
        auto &x = load[w.number];
        auto &latch = field(scheduler, std::to_string(w.number));
        auto cap = uint64_t(w.options.stage2_backlog_hours) * 3600;
        if (!cap || x.second * x.s2 <= cap / 2)
            latch.set("full", num(0));
        else if (x.second * x.s2 >= cap)
            latch.set("full", num(1));
    }
    // Older journals only stored the comma-separated, fully acknowledged list.
    std::istringstream previous(state.get("preferences").text());
    const auto retry_from = count(state, "preference_retry_from");
    for (auto &w : c.workers) {
        int n = w.number;
        const auto &o = w.options;
        auto &x = load[n];
        auto &latch = field(scheduler, std::to_string(n));
        auto target = uint64_t(o.work_cache_hours) * 3600;
        if (!target || x.local() <= target / 2)
            latch.set("refill", num(1));
        else if (x.local() >= target)
            latch.set("refill", num(0));
        std::string why;
        if (count(state, "preference_mismatch"))
            why = "review";
        else if (!o.auto_fetch)
            why = "paused";
        else if (w.s1.worktodo_skip == 1)
            why = "stage2_only";
        else if (!prp_preference(o.work_preference) && (w.s1.handoff_mode != "ecm-elf" || routes[n].empty()))
            why = "route";
        else if (x.blocked)
            why = "review";
        else if (x.open + local_prp[n].size() >= uint64_t(o.max_assignments))
            why = "assignment_limit";
        else if (x.prp.sampling && target)
            why = "prp_sampling";
        else if (x.busy || x.unknown() ||
                 (x.open && !x.first && !x.second && !x.prp.tasks && routes[n].count(n)))
            why = "unknown_duration";
        else if (!count(latch, "refill"))
            why = "cache";
        else if (count(latch, "retry") > now)
            why = "no_work";
        else if (!prp_preference(o.work_preference))
            for (int k : routes[n]) {
                auto &receiver = load[k];
                if (receiver.blocked || receiver.busy || (receiver.second && !receiver.s2) ||
                    count(scheduler.get(std::to_string(k)), "full")) {
                    why = "stage2_backlog";
                    break;
                }
            }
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
        row.set("seconds", num(x.local()));
        row.set("prp_seconds", num(x.prp.seconds));
        row.set("prp_tasks", num(x.prp.tasks));
        if (why == "unknown_duration") {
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
            return std::make_pair(load[n].local(), count(scheduler.get(std::to_string(n)), "turn"));
        };
        return priority(a) < priority(b);
    });
}
} // namespace primenet
