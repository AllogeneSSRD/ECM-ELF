#include "ecm/platform/calendar_time.h"
#include "client.h"
#include "registration.h"
#include "ecm/platform/program_version.h"
#include <charconv>
#include <fstream>
#include <iomanip>
#include <random>
#include <ctime>

namespace primenet {
namespace {
std::string timestamp() { return utc(ecm_results::utc_timestamp()); }

// cycle.lock serializes both CLI and GUI clients for this profile. The log
// is diagnostic only: a failed write must never change a submission receipt.
// Build messages from a closed vocabulary and numeric fields. Raw exchanges,
// exception text, paths and proof URLs may all contain credentials.
template <class Format> void log_line(const Config &c, Format format) noexcept {
    try {
        auto path = c.dir / "primenet.log";
        std::string line = "[" + timestamp() + (c.live() ? "] https " : "] simulation ");
        format(line);
        const auto status = fs::symlink_status(path);
        if (fs::exists(status)) {
            if (!fs::is_regular_file(status))
                return;
            constexpr uintmax_t limit = 2000000;
            if (fs::file_size(path) > limit - line.size() - 2)
                fs::rename(path, c.dir / "primenet.log.1");
        }
        ecm_io::append_durable_line(path, line);
    } catch (const std::exception &) {
        // In particular, do not retry a successful ar on a disk error here.
    }
}

unsigned log_number(std::string_view value) noexcept {
    unsigned number = 0;
    if (value.empty())
        return 0;
    auto end = value.data() + value.size();
    auto result = std::from_chars(value.data(), end, number);
    return result.ec == std::errc{} && result.ptr == end ? number : 0;
}

struct Exchange {
    const char *type = nullptr;
    const char *message = nullptr;
    unsigned worker = 0, exponent = 0;

    Exchange(const Fields &params, const Json *job) {
        const auto &t = params.at("t");
        if (t == "uc") {
            type = "uc";
            message = "Computer information acknowledged";
        } else if (t == "po") {
            type = "po";
            message = "Worker options acknowledged";
        } else if (t == "ga") {
            type = "ga";
            message = params.count("a") ? "Assignment list queried" : "Assignment received";
        } else if (t == "ap") {
            type = "ap";
            message = "Progress acknowledged";
        } else if (t == "ar") {
            type = "ar";
            message = "Result acknowledged";
            exponent = log_number(params.at("n"));
        }
        // Only po, ga and ap encode the zero-based worker in c.
        if (t == "po" || t == "ga" || t == "ap")
            worker = log_number(params.at("c")) + 1;
        if (job) {
            if (!worker)
                worker = log_number(job->get("worker").text());
            if (!exponent)
                exponent = log_number(job->get("exponent").text());
        }
    }
    void record(const Config &c, const Fields *reply, int code = 0) const noexcept {
        if (!type)
            return;
        log_line(c, [&](std::string &line) {
            const bool empty = code == 40 && std::string_view(type) == "ga";
            line += reply ? "OK " : empty ? "WARN " : "ERROR ";
            line += type;
            if (worker)
                line += " worker=" + std::to_string(worker);
            unsigned n = reply && std::string_view(type) == "ga" && reply->count("n")
                             ? log_number(reply->at("n")) : exponent;
            if (n)
                line += " exponent=" + std::to_string(n);
            if (code > 0)
                line += " code=" + std::to_string(code);
            line += " | ";
            line += reply ? message : empty ? "No assignments available"
                                            : code ? "Request rejected" : "Response not confirmed";
        });
    }
};

const char *command_name(Operation operation) {
    switch (operation) {
    case Operation::background: return "background";
    case Operation::communicate: return "communicate";
    case Operation::sync: return "sync";
    case Operation::recover: return "recover";
    case Operation::registration: return "register";
    case Operation::fetch: return "fetch";
    case Operation::progress: return "progress";
    case Operation::adopt_prp: return "adopt_prp";
    case Operation::assignments: return "assignments";
    case Operation::proofs: return "proofs";
    case Operation::retry_prp: return "retry_prp";
    }
    return "sync";
}

std::string guid() {
    std::random_device random;
    std::ostringstream out;
    for (int i = 0; i < 4; i++)
        out << std::hex << std::setw(8) << std::setfill('0') << uint32_t(random());
    return out.str();
}

struct Scan {
    unsigned invalid = 0, excluded = 0;
    std::vector<Result> rows;
    explicit Scan(const Config &c) {
        std::set<std::string> unique;
        for (auto &path : c.files) {
            if (!fs::exists(fs::u8path(path)))
                continue;
            std::ifstream file(fs::u8path(path), std::ios::binary);
            require(bool(file), "cannot read submission file " + path);
            std::string line;
            while (std::getline(file, line)) {
                // A publisher may still be appending the final line.
                if (file.eof())
                    break;
                if (line.rfind("\xef\xbb\xbf", 0) == 0)
                    line.erase(0, 3);
                line = trim(line);
                if (line.empty())
                    continue;
                try {
                    auto row = decode(line);
                    row.submission = path;
                    if (!unique.insert(row.key).second)
                        continue;
                    if (!c.types.count(row.kind))
                        ++excluded;
                    rows.push_back(std::move(row));
                } catch (const std::exception &) {
                    ++invalid;
                }
            }
            require(file.eof() && !file.bad(), "submission read interrupted");
        }
        std::stable_sort(rows.begin(), rows.end(), [](auto &a, auto &b) { return a.time < b.time; });
    }
};

Json read_state(const Config &c) {
    auto path = c.dir / "state.json";
    auto state = fs::exists(path) ? parse(ecm_io::read_file(path)) : object();
    if (fs::exists(path)) {
        require(count(state, "version") == 1 && hex(state.get("guid").text(), 32) &&
                    state.get("baseline").type == 'a' && state.get("jobs").type == 'o' &&
                    state.get("outbox").type == 'o',
                "invalid PrimeNet state");
        require(state.get("transport").text("simulation") == c.options.transport,
                "PrimeNet transport and journal do not match");
        check_identity(state, c.user, c.computer, c.login_id());
    }
    if (c.live() && !c.options.computer_guid.empty()) {
        require(state.has("application") &&
                    ecm_config::lower(state.get("guid").text()) == ecm_config::lower(c.options.computer_guid),
                "PrimeNet computer_guid does not match the local registration. Restore the matching state "
                "directory.");
    }
    return state;
}

class Cycle {
    Config &c;
    Json state;
    AssignmentIndex job_index{state.get("jobs")};
    Server server;
    uint64_t now = std::time(nullptr);
    const std::string started = timestamp();
    bool exchanged = false;
    uint64_t requests = 0;
    const char *command = "history";
    int selected_worker = 0;
    Json summary = object();
    uint64_t uploads_before = 0;
    // Allocate this child before iterating jobs/outbox. Growing the root object
    // during a request would invalidate references into those collections.
    Json &activity() { return field(state, "activity"); }
    void add(const std::string &key, uint64_t n = 1) { summary.set(key, num(count(summary, key) + n)); }
    bool computer_due() {
        const auto last = activity().get("last_computer_update_utc").text();
        if (last.empty() || last > started)
            return true;
        std::time_t cutoff = now - 3600ull * c.options.computer_update_hours;
        std::tm tm{};
        if (!ecm_platform::utc_time(cutoff, tm)) return true;
        std::ostringstream out;
        out << std::put_time(&tm, "%Y-%m-%dT%H:%M:%SZ");
        return utc(last) <= out.str();
    }
    std::map<std::string, std::string> by_identity;
    // The ordered JSON object is append-only during a cycle. Keep positions,
    // not references, so growth cannot invalidate the index.
    std::map<std::string, size_t> receipt_index;
    std::set<std::string> pending_aids(bool unknown_only) {
        std::set<std::string> aids;
        for (const auto &[_, item] : outbox().members) {
            const auto tag = item.get("state").text();
            if (unknown_only ? tag == "unknown" : tag != "accepted") {
                const auto aid = item.get("aid").text();
                if (!aid.empty())
                    aids.insert(aid);
            }
        }
        return aids;
    }
    Json &jobs() { return field(state, "jobs"); }
    Json &outbox() { return field(state, "outbox"); }
    void persist() { save(c.dir / "state.json", state); }
    void check_active() const {
        if (c.stop_requested && c.stop_requested())
            throw Failure("PrimeNet synchronization stopped");
        // GUI and CLI can change the policy while the previous request is in flight.
        // Record the receipt first, then reload the configuration before sending more.
        std::error_code error;
        const auto stamp = fs::last_write_time(c.path, error);
        if (error || stamp != c.loaded_at)
            throw Failure("PrimeNet settings changed during synchronization");
    }
    Fields request(Fields p) {
        check_active();
        p["g"] = state.get("guid").text();
        const auto *item = p.count("k") ? job_index.find(jobs(), p.at("k")) : nullptr;
        const Exchange event(p, item ? &item->second : nullptr);
        ++requests;
        exchanged = true;
        try {
            auto reply = server.send(std::move(p));
            event.record(c, &reply);
            activity().set("last_contact_utc", str(timestamp()));
            return reply;
        } catch (const Denied &e) {
            event.record(c, nullptr, e.code);
            activity().set("last_contact_utc", str(timestamp()));
            if (e.registration_expired()) {
                state.set("registered", num(0));
                persist();
            }
            throw;
        } catch (const std::exception &) {
            event.record(c, nullptr);
            throw;
        }
    }
    void start(const Scan &results) {
        if (!state.has("version")) {
            state.set("version", num(1));
            state.set("transport", str(c.options.transport));
            state.set("guid", str(guid()));
            state.set("user", str(c.user));
            state.set("computer", str(c.computer));
            state.set("activation", str(started));
            state.set("scheduler", object());
            state.set("jobs", object());
            state.set("outbox", object());
            auto before = array();
            for (auto &r : results.rows)
                for (auto &identity : r.identities)
                    before.items.push_back(str(identity));
            state.set("baseline", std::move(before));
        }
        uploads_before = count(activity(), "proof_uploads");
        // A crash between the intent write and a durable acknowledgement
        // must never cause a speculative replay of an ar transaction.
        for (auto &[_, item] : outbox().members)
            if (item.get("state").text() == "sending")
                item.set("state", str("unknown"));
    }
    void register_client(bool force = false, bool routine = true, bool force_preferences = false) {
        // Retain installation IDs before the first exchange. A lost uc reply
        // must not create a second computer on the next synchronization.
        Fields info = c.live() ? registration(c, state)
                               : Fields{{"t", "uc"},
                                        {"u", c.login_id()},
                                        {"cn", c.computer},
                                        {"a", std::string(ecm_program::name) + "/" + ecm_program::version}};
        auto version = info.at("a");
        // A change in the current clock speed alone is not a hardware change.
        auto stable = info;
        stable.erase("s");
        const auto profile = id(encode(stable));
        const bool registering = !count(state, "registered");
        const bool changed = c.live() && state.get("registration_profile").text() != profile;
        if (registering || changed || force || (routine && computer_due())) {
            persist();
            auto answer = request(std::move(info));
            // A successful uc alone does not prove that this machine belongs
            // to the requested account. Never print the returned identifiers.
            require(answer.count("g") && hex(answer.at("g"), 32), "missing or invalid registration GUID");
            require(answer.count("u") && !answer.at("u").empty(), "missing PrimeNet account ID");
            const auto owner = ecm_config::lower(answer.at("u"));
            const auto requested = ecm_config::lower(c.login_id());
            if (owner != requested) {
                // Invalidate even a previously successful registration. No cached
                // identity may be used for a later ar, proof retry or routine sync.
                state.set("registered", num(0));
                persist();
                if (owner == "anonymous" || owner == "admin_user_anon")
                    throw AccountMismatch("PrimeNet account mismatch: server returned an anonymous owner");
                if (answer.count("un") && ecm_config::lower(answer.at("un")) == requested)
                    throw AccountMismatch(
                        "PrimeNet account mismatch: public name supplied instead of login ID");
                throw AccountMismatch("PrimeNet account mismatch: check the configured login ID");
            }
            require(answer.count("cn") && !answer.at("cn").empty(), "missing PrimeNet computer name");
            if ((state.has("application") || !jobs().members.empty()) &&
                ecm_config::lower(answer.at("g")) != ecm_config::lower(state.get("guid").text())) {
                state.set("registered", num(0));
                persist();
                throw AccountMismatch("registered computer GUID changed");
            }
            if (c.live()) {
                require(answer.count("od") != 0, "missing PrimeNet options counter");
                const auto counter = integer(answer.at("od"), "options counter", true);
                if (counter != count(state, "options_counter"))
                    state.set("preference_retry_from", num(1));
                state.set("options_counter", num(counter));
            }
            state.set("guid", str(answer.at("g")));
            state.set("computer", str(c.computer));
            state.set("account_fingerprint", str(account_fingerprint(state, c.login_id())));
            state.set("server_computer", str(answer.at("cn")));
            state.set("application", str(version));
            if (c.live())
                state.set("registration_profile", str(profile));
            state.set("registered", num(1));
            if (registering)
                state.set("preference_retry_from", num(1));
            activity().set("last_computer_update_utc", str(timestamp()));
            add("computer");
            persist();
        }
        // Publish the server-confirmed ID before po, even if preferences fail.
        // A lost uc response must leave the provisional ID in the journal only.
        if (c.live() && c.options.computer_guid.empty()) {
            check_active();
            c.toml.set("primenet", "computer_guid", state.get("guid").text());
            std::string error;
            if (!c.toml.save(error))
                throw Failure(error);
            c.loaded_at = fs::last_write_time(c.path);
            c.options.computer_guid = state.get("guid").text();
        }
        if (routine || force_preferences)
            sync_preferences(force_preferences);
    }
    void sync_preferences(bool force) {
        std::string prefs;
        for (const auto &w : c.workers)
            prefs += std::to_string(w.options.work_preference) + ",";
        const bool verify = c.live() && c.workers.size() > 1;
        // Upgrade split-write journals once, even when the local list is unchanged.
        const bool complete = !verify || count(state, "combined_worker_options");
        if (!force && complete && !count(state, "preference_retry_from") &&
            state.get("preferences").text() == prefs)
            return;
        // Older journals treated a missing field as a conflict. Recheck those once.
        std::set<std::string> conflicts;
        if (state.get("attempted_preferences").text() == prefs) {
            for (const auto &item : state.get("preference_conflicts").items)
                conflicts.insert(item.text());
            const auto legacy = state.get("preference_conflict").text();
            if (!legacy.empty())
                conflicts.insert(legacy);
        }
        if (!force && !conflicts.empty() && now < count(state, "preference_retry_at"))
            return;

        const auto size = std::to_string(c.workers.size());
        auto mismatch = [&](const std::string &key, const std::string &detail, bool retrying = false) {
            conflicts.insert(key);
            auto list = array();
            for (const auto &conflict : conflicts)
                list.items.push_back(str(conflict));
            state.set("preference_conflicts", std::move(list));
            state.set("preference_mismatch", num(1));
            state.set("preference_conflict", str(key));
            state.set("preference_error", str(detail));
            state.set("attempted_preferences", str(prefs));
            state.set("preference_retry_at", num(now + 3600));
            state.set("preference_retry_from", num(1));
            state.set("verified_preferences", str(""));
            state.set("sent_preferences", str(""));
            if (!retrying)
                add("unconfirmed_preferences");
            persist();
        };
        // Keep the last complete list for change detection. A failed forced resend
        // must remain pending even if that list already matches the local settings.
        state.set("preference_retry_from", num(1));
        state.set("worker_count_unconfirmed", num(0));
        persist();
        bool all_confirmed = true;
        auto record = [&](const Worker &w, bool confirmed) {
            auto &slot = field(field(state, "scheduler"), std::to_string(w.number));
            if (confirmed)
                slot.set("last_preference", num(w.options.work_preference));
            slot.set("sent_preference", num(w.options.work_preference));
            slot.set("preference_unverified", num(!confirmed));
            all_confirmed &= confirmed;
            state.set("preference_retry_from", num(w.number + 1));
            add(confirmed ? "preferences" : "preferences_sent");
            persist();
        };
        // Omitting nw on a subsequent po can collapse the web listing back to
        // one worker. Send the count on every write, including retries. A
        // settings-free po can also advance od, so never use it as a readback.
        bool count_confirmed = false;
        for (const auto &w : c.workers) {
            const auto index = std::to_string(w.number);
            const auto cpu = std::to_string(w.number - 1);
            const auto expected = std::to_string(w.options.work_preference);
            const Fields params{{"t", "po"}, {"c", cpu}, {"nw", size}, {"w", expected}};
            Fields echoed;
            for (int attempt = 0; ; ++attempt) {
                const auto reply = request(params);
                if (reply.count("od"))
                    state.set("options_counter", num(integer(reply.at("od"), "options counter", true)));
                if (reply.count("c")) {
                    if (reply.at("c") != cpu)
                        return mismatch("c" + index, "PrimeNet returned another worker for Worker " + index);
                    conflicts.erase("c" + index);
                }
                // Retain each contradiction independently, including across an
                // interrupted correction. A counter alone resolves none of them.
                for (const auto key : {"nw", "w"})
                    if (reply.count(key))
                        echoed[key] = reply.at(key);
                const bool bad_count = echoed.count("nw") && echoed.at("nw") != size;
                const bool bad_pref = echoed.count("w") && echoed.at("w") != expected;
                if (echoed.count("nw") && !bad_count)
                    conflicts.erase("nw");
                if (echoed.count("w") && !bad_pref)
                    conflicts.erase(index);
                if (!bad_count && !bad_pref)
                    break;
                if (bad_pref)
                    conflicts.insert(index);
                const bool retrying = verify && attempt == 0;
                if (bad_count)
                    mismatch("nw", "PrimeNet worker count: expected " + size +
                                       ", received " + echoed.at("nw"), retrying);
                else
                    mismatch(index, "PrimeNet Worker " + index + ": expected " + expected +
                                        ", received " + echoed.at("w"), retrying);
                if (!retrying)
                    return;
            }
            count_confirmed |= echoed.count("nw") != 0;
            const bool confirmed = !verify || echoed.count("w") != 0;
            if (conflicts.count("c" + index))
                return mismatch("c" + index, "PrimeNet did not confirm the worker number for Worker " + index);
            if (conflicts.count(index))
                return mismatch(index, "PrimeNet did not confirm the correction for Worker " + index);
            record(w, confirmed);
        }
        if (conflicts.count("nw"))
            return mismatch("nw", "PrimeNet worker count: expected " + size + ", received no nw");
        if (verify && !count_confirmed) {
            state.set("worker_count_unconfirmed", num(1));
            all_confirmed = false;
        }
        state.set("combined_worker_options", num(1));
        state.set("preference_mismatch", num(0));
        state.set("preference_conflict", str(""));
        state.set("preference_conflicts", array());
        state.set("preference_error", str(""));
        state.set("verified_preferences", str(all_confirmed ? prefs : ""));
        state.set("sent_preferences", str(all_confirmed ? "" : prefs));
        state.set("preferences", str(prefs));
        state.set("preference_retry_from", num(0));
        activity().set("last_preferences_utc", str(timestamp()));
        persist();
    }
    void remember(const Worker &w, const Fields &a, const std::string &key,
                  const WorkPreference *requested = nullptr) {
        std::string raw;
        Json v;
        const auto *existing = job_index.find(jobs(), key);
        // Only an identical allocation blocked by a local policy or route
        // can be reconsidered. Never reclassify work already in the queue.
        const bool retry = existing && (existing->second.has("unexpected_preference") ||
                                        existing->second.has("missing_route"));
        const char *blocked_by = nullptr;
        try {
            const auto kind = assignment_kind(a);
            raw = assignment_line(a, key, kind);
            if (existing) {
                const auto &known = existing->second;
                bool same = known.get("original").text() == raw;
                if (!same && is_prp(known)) {
                    // A web assignment may omit the default PRP base and residue type.
                    ecm_prpcf::Assignment first, second;
                    std::string error;
                    same = ecm_prpcf::parse_assignment(known.get("original").text(), first, error) &&
                           ecm_prpcf::parse_assignment(raw, second, error) && first.p == second.p &&
                           first.dc == second.dc && first.factors == second.factors;
                }
                require(count(known, "worker") == w.number && same, "conflicting duplicate AID");
                if (requested || !retry)
                    return;
                requested = &work_preference(w.options.work_preference);
            }
            // A preference change never invalidates an existing assignment.
            if (requested && !requested->accepts(kind, w.options.assignment_guard)) {
                blocked_by = "unexpected_preference";
                throw Failure(std::string("PrimeNet ") + kind.name() + " does not match work_preference " +
                              std::to_string(requested->code) + " (" + w.options.assignment_guard + ")");
            }
            v = assignment_plan(w, raw);
            // A PRP worker can request work without an ECM handoff. A
            // cross-family reply still needs a valid Stage2 destination.
            if (requested && kind.family == WorkFamily::Ecm && !c.has_ecm_route(w)) {
                blocked_by = "missing_route";
                throw Failure("PrimeNet ECM assignment requires a Stage2 handoff route");
            }
            v.set("phase", str("new"));
        } catch (const std::exception &e) {
            if (existing) {
                const auto &known = existing->second;
                if (blocked_by) {
                    if (known.has(blocked_by))
                        return; // Keep the original request and diagnostic on repeated reconciliation.
                } else if (known.get("phase").text() == "blocked" && count(known, "worker") == w.number && !retry)
                    return;
                else
                    throw;
            }
            // The server has already allocated the key. Keep it visible,
            // stop refilling its worker and never append unvalidated input.
            v = object();
            v.set("phase", str("blocked"));
            if (blocked_by) {
                v.set(blocked_by, num(requested->code));
                v.set("received_type", str(assignment_kind(a).name()));
                v.set("exponent", num(integer(a.at("n"), "assignment exponent")));
            }
            v.set("error", str(e.what()));
            auto fields = object();
            for (const auto &[name, value] : a)
                if (name != "pnErrorDetail")
                    fields.set(name, str(value));
            v.set("response", std::move(fields));
        }
        v.set("original", str(raw));
        v.set("worker", num(w.number));
        v.set("queue", str(w.queue));
        v.set("finished", str(w.finished));
        if (existing)
            jobs().set(key, std::move(v));
        else {
            job_index.add(key);
            jobs().members.emplace_back(key, std::move(v));
        }
        persist();
    }
    Json enumerate(const Worker &w, bool restore, const std::string &verify_aid = {}) {
        auto remote = array();
        auto cpu = std::to_string(w.number - 1);
        auto list = [&](size_t index) {
            return request({{"t", "ga"}, {"c", cpu}, {"a", std::to_string(index)}});
        };
        auto total = integer(list(0).at("a"), "assignment count", true);
        require(total <= 100000, "unexpected assignment count");
        // If ga timed out, newly discovered AIDs may be the reply we lost.
        // Apply the originating preference to them, never to existing jobs or
        // an ordinary user-requested reconciliation of older assignments.
        const auto &slot = state.get("scheduler").get(std::to_string(w.number));
        const WorkPreference *pending = nullptr;
        if (restore && count(slot, "pending"))
            pending = &work_preference(slot.has("requested_preference") ?
                int(count(slot, "requested_preference")) : w.options.work_preference);
        std::set<std::string> found;
        for (size_t i = 1; i <= total; ++i) {
            auto reply = list(i);
            require(reply.count("k") && hex(reply.at("k"), 32) && reply.count("w"),
                    "invalid assignment list entry");
            const auto key = job_index.resolve(jobs(), assignment_key(reply));
            require(found.insert(key).second, "duplicate entry in assignment recovery");
            if (restore || key == verify_aid) {
                const bool known = jobs().has(key);
                remember(w, reply, key, known ? nullptr : pending);
                if (restore)
                    add(jobs().get(key).get("phase").text() == "blocked" ? "blocked" :
                        known ? "matched" : "recovered");
            } else {
                auto item = object();
                item.set("aid", str(key));
                item.set("worktype", str(reply.at("w")));
                if (reply.count("n"))
                    item.set("exponent", num(integer(reply.at("n"), "exponent")));
                item.set("tracked", num(jobs().has(key)));
                remote.items.push_back(std::move(item));
            }
        }
        require(verify_aid.empty() || found.count(verify_aid),
                "PRPCF assignment is no longer listed for this worker");
        if (!restore)
            return remote;
        // A missing entry alone is never permission to remove work or replay a result.
        for (auto &[aid, v] : jobs().members)
            if (count(v, "worker") == w.number && v.get("phase").text() != "accepted" &&
                v.get("phase").text() != "factored" && !found.count(aid))
                throw Failure("incomplete assignment list for worker " + std::to_string(w.number));
        field(field(state, "scheduler"), std::to_string(w.number)).set("pending", num(0));
        persist();
        return remote;
    }
    // A newly acquired job still needs its first ap before it can be queued.
    // A previously queued job that disappears during a file edit is different:
    // do not overwrite the last progress report with a fabricated zero.
    static bool missing_local(const Json &job, const TaskProgress &p) {
        return job.get("phase").text() == "queued" && !p.active && !p.finished &&
               !p.source_done && !p.handoff_pending && !p.first && !p.second;
    }
    void progress(const std::string &aid, Json &job, const TaskProgress &p, bool force = false, int transfer = 0) {
        const int index = transfer ? transfer : int(count(job, "worker"));
        const auto phase = job.get("phase").text();
        if (phase == "blocked" || phase == "accepted" || phase == "factored" || missing_local(job, p) ||
            index < 1 || size_t(index) > c.workers.size())
            return;
        if (p.blocked && phase != "queued") {
            job.set("phase", str("blocked"));
            job.set("error", str("assignment conflicts with existing work"));
            persist();
            return;
        }
        // Queue edits can be corrected in place. Never report a conflicting
        // assignment, including periodic ECM updates from the former owner.
        if (phase == "queued" && (p.blocked || (p.queue_worker && p.queue_worker != index)))
            return;
        const auto &w = c.worker(index);
        if (!transfer && (w.queue != job.get("queue").text() || w.finished != job.get("finished").text())) {
            // Only rebind paths for an existing, validated local assignment. Never
            // append an undelivered assignment into a different queue by accident.
            if (phase != "queued" || !p.active || (!p.source_present && p.assigned.empty()) || !p.error.empty()) {
                add("skipped");
                return;
            }
            job.set("queue", str(w.queue));
            job.set("finished", str(w.finished));
        }
        uint64_t interval = 3600ull * w.options.checkin_hours;
        const bool prp = is_prp(job);
        if (prp && !p.error.empty()) {
            if (force)
                throw Failure(p.error);
            return;
        }
        const auto checked = count(job, "checked");
        const bool proof_advanced = !p.proof_phase.empty() &&
            (p.proof_phase != job.get("reported_proof_phase").text() ||
             p.proof_done > count(job, "reported_proof_done"));
        const bool advanced = prp && (p.iterations > count(job, "reported_iterations") || proof_advanced);
        const auto cadence = std::min<uint64_t>(interval, 60ull * w.options.prp_checkin_minutes);
        const bool acquired = prp && p.eta && !count(job, "reported_eta");
        const bool update = (advanced && now >= checked + cadence) || (acquired && now >= checked + 300);
        const auto promised = count(job, "report_interval");
        if (phase == "new" || force || update ||
            now >= checked + (promised ? std::min(interval, promised) : interval)) {
            if (is_prp(job) && phase == "queued" && !p.active)
                return;
            if (is_prp(job) && p.active) {
                require(!p.blocked, "ambiguous PRP assignment in the local queue");
                require(p.iterations >= count(job, "reported_iterations"), "PRP progress regressed");
            }
            double percent = phase == "new" && !p.active ? 0. : std::min(99.9999, p.percent);
            const auto next = prp && (advanced || !checked) ? cadence : interval;
            const auto estimate = (!prp && phase == "new") || !p.eta ? 7ull * 86400 : p.eta;
            request({{"t", "ap"},
                     {"k", aid},
                     {"c", std::to_string(index - 1)},
                     {"d", std::to_string(next)},
                     {"e", std::to_string(estimate)},
                     {"p", std::to_string(percent)}});
            activity().set("last_progress_utc", str(timestamp()));
            add("progress");
            job.set("checked", num(now));
            job.set("reported_percent", Json::number(std::to_string(percent)));
            if (prp) {
                job.set("reported_iterations", num(phase == "new" && !p.active ? 0 : p.iterations));
                job.set("reported_proof_phase", str(p.proof_phase));
                job.set("reported_proof_done", num(p.proof_done));
                job.set("reported_eta", num(p.eta));
                job.set("report_interval", num(next));
            }
            if (phase == "new")
                job.set("phase", str("confirmed"));
            persist();
        }
        if (job.get("phase").text() == "confirmed") {
            std::string err;
            if (!p.active && !p.finished && !p.first &&
                !ecm_worktodo_append_unique(w.queue, w.finished, index, job.get("line").text(), err))
                throw Failure(err);
            job.set("phase", str("queued"));
            job.set("queued_at", num(now));
            persist();
        }
    }
    // A queue edit changes the reporting worker, never the AID or test type.
    // ap may succeed without moving the assignment. Check the target's indexed
    // list and, while still configured, the source list before changing the owner.
    std::set<std::string> transfer_assignments(int selected, bool force) {
        std::set<std::string> moved;
        if (std::none_of(jobs().members.begin(), jobs().members.end(), [&](const auto &entry) {
                return entry.second.get("phase").text() == "queued" &&
                       (c.workers.size() > 1 || count(entry.second, "worker") != 1);
            }))
            return moved;
        Schedule schedule(c, state, now);
        const auto pending = pending_aids(false);
        std::map<int, std::vector<std::string>> targets;
        for (auto &[aid, job] : jobs().members) {
            if (job.get("phase").text() != "queued")
                continue;
            const auto &p = schedule.progress[aid];
            const int dest = p.queue_worker;
            if (!dest || (selected && selected != dest) || dest == int(count(job, "worker")) ||
                !p.active || p.finished || p.blocked || !p.error.empty())
                continue;
            if (pending.count(aid))
                continue;
            if (!force && count(job, "move_target") == uint64_t(dest) && now < count(job, "move_retry"))
                continue;
            targets[dest].push_back(aid);
        }
        for (const auto &[dest, aids] : targets) {
            for (const auto &aid : aids) {
                auto &job = field(jobs(), aid);
                job.set("move_target", num(dest));
                job.set("move_retry", num(now + 3600));
                progress(aid, job, schedule.progress.at(aid), true, dest);
            }
        }
        std::map<int, Json> lists;
        auto remote = [&](int worker) -> const Json & {
            auto [it, fresh] = lists.try_emplace(worker);
            if (fresh)
                it->second = enumerate(c.worker(worker), false);
            return it->second;
        };
        for (const auto &[dest, aids] : targets) {
            const auto &w = c.worker(dest);
            const auto &list = remote(dest);
            for (const auto &aid : aids) {
                auto &job = field(jobs(), aid);
                const auto type = is_prp(job) ? "150" : "5";
                const bool confirmed = std::any_of(list.items.begin(), list.items.end(), [&](const Json &item) {
                    return item.get("aid").text() == aid && item.get("worktype").text() == type &&
                           count(item, "exponent") == count(job, "exponent");
                });
                const auto still_on_source = [&] {
                    const auto source = count(job, "worker");
                    if (!source || source > c.workers.size())
                        return false;
                    const auto &old = remote(int(source));
                    return std::any_of(old.items.begin(), old.items.end(), [&](const Json &item) {
                        return item.get("aid").text() == aid;
                    });
                };
                if (!confirmed || still_on_source()) {
                    add("unconfirmed_moves");
                    continue;
                }
                job.set("move_target", num(0));
                job.set("move_retry", num(0));
                job.set("worker", num(dest));
                job.set("queue", str(w.queue));
                job.set("finished", str(w.finished));
                moved.insert(aid);
                add("moved");
                persist();
            }
        }
        return moved;
    }
    void refill(int selected = 0) {
        Schedule current(c, state, now);
        const auto order = selected ? std::vector<int>{selected} : current.ready;
        bool refresh = false;
        for (int n : order) {
            // Refresh after network I/O. Workers can change shared queues while
            // ga/ap is in flight, even if the server returned no work.
            if (refresh) {
                current = Schedule(c, state, now);
                refresh = false;
            }
            auto &w = c.worker(n);
            if (selected) {
                const auto &row = current.view.items.at(n - 1);
                auto reason = row.get("status").text();
                // Explicit single fetch can admit one PRP job despite a cold
                // ETA. Count assigned work already present in the queue too.
                require(count(row, "open") + current.local_prp[n].size() <
                            uint64_t(w.options.max_assignments),
                        "worker assignment limit reached");
                const bool sampling = reason == "unknown_duration" || reason == "prp_sampling";
                require(reason == "ready" ||
                            (sampling && work_preference(w.options.work_preference).allow_manual_cold_fetch),
                        "worker cannot fetch: " + reason);
                require(now >= count(state.get("scheduler").get(std::to_string(n)), "retry"),
                        "worker waiting after no work");
            } else if (std::find(current.ready.begin(), current.ready.end(), n) == current.ready.end())
                continue;
            refresh = true;
            Fields p = {{"t", "ga"}, {"c", std::to_string(n - 1)}};
            if (w.options.min_exponent)
                p["min"] = std::to_string(w.options.min_exponent);
            if (w.options.max_exponent)
                p["max"] = std::to_string(w.options.max_exponent);
            auto &scheduler = field(state, "scheduler");
            const auto turn = count(scheduler, "sequence") + 1;
            scheduler.set("sequence", num(turn));
            auto &slot = field(scheduler, std::to_string(n));
            slot.set("pending", num(1));
            slot.set("requested_preference", num(w.options.work_preference));
            slot.set("turn", num(turn));
            persist();
            Fields answer;
            try {
                answer = request(std::move(p));
            } catch (const Denied &e) {
                slot.set("pending", num(0));
                if (e.code != 40) {
                    persist();
                    throw;
                }
                slot.set("retry", num(now + 300));
                persist();
                continue;
            }
            const auto key = job_index.resolve(jobs(), assignment_key(answer));
            remember(w, answer, key, &work_preference(w.options.work_preference));
            add(jobs().get(key).get("phase").text() == "blocked" ? "blocked" : "fetched");
            slot.set("pending", num(0));
            persist();
            auto actual = Schedule(c, state, now);
            progress(key, field(jobs(), key), actual.progress[key]);
        }
    }
    // This opt-in path is the only way a manually assigned PRP enters the
    // journal. Reporting progress can transfer the AID within a PrimeNet account.
    void adopt_prp(const Worker &w, const std::vector<std::string> &lines) {
        std::map<std::string, Json> candidates;
        auto probe = state;
        for (const auto &line : lines) {
            // --include-existing prpcf authorizes only cofactor assignments.
            ecm_prpcf::Assignment parsed;
            std::string error;
            if (ecm_prpcf::parse_assignment(line, parsed, error) && parsed.factors.empty())
                continue;
            auto job = assignment_plan(w, line);
            const auto key = job.get("aid").text();
            require(is_prp(job) && hex(key, 32) && !jobs().has(key) && !candidates.count(key),
                    "duplicate or invalid existing PRPCF assignment");
            job.set("original", str(line));
            job.set("worker", num(w.number));
            job.set("queue", str(w.queue));
            job.set("finished", str(w.finished));
            job.set("phase", str("queued"));
            job.set("origin", str("worktodo"));
            field(probe, "jobs").set(key, job);
            candidates.emplace(key, std::move(job));
        }
        if (candidates.empty())
            return;
        auto checked = Schedule(c, probe, now);
        for (auto &[key, job] : candidates) {
            auto &p = checked.progress[key];
            require(p.active && !p.finished && !p.blocked,
                    "existing PRPCF assignment changed or conflicts with local work");
            progress(key, job, p, true);
            job_index.add(key);
            jobs().members.emplace_back(key, std::move(job));
            persist();
        }
    }
    void stage(const Result &r, bool manual, const std::set<std::string> &baseline = {}) {
        if (receipt_index.count(r.key))
            return;
        const auto aid = job_index.resolve(jobs(), r.aid);
        auto selected = array();
        for (auto &identity : r.identities) {
            if (baseline.count(identity))
                continue;
            const auto [it, inserted] = by_identity.emplace(identity, r.key);
            if (inserted)
                selected.items.push_back(str(identity));
            else if (it->second != r.key && r.kind == "F" && jobs().has(aid) &&
                     matches(jobs().get(aid), r)) {
                auto &original = outbox().members.at(receipt_index.at(it->second)).second;
                if (original.get("aid").text() != aid)
                    field(original, "also_found").set(aid, num(1));
            }
        }
        if (selected.items.empty())
            return;
        auto v = object();
        v.set("kind", str(r.kind));
        v.set("exponent", num(integer(r.params.at("n"), "result exponent")));
        v.set("identities", std::move(selected));
        v.set("aid", str(aid));
        v.set("payload", str(r.raw));
        v.set("state", str("ready"));
        if (manual)
            v.set("manual", num(1));
        else
            queue_proof(c, jobs(), v, r);
        auto &rows = outbox().members;
        receipt_index.emplace(r.key, rows.size());
        rows.emplace_back(r.key, std::move(v));
    }
    // Only the simulator has a direct receipt ledger. Explicit recovery can
    // adopt a positive receipt, but absence never authorizes resubmission.
    void recover_receipts() {
        for (auto &[key, v] : outbox().members) {
            if (v.get("state").text() != "unknown" || !server.received(v.get("receipt_key").text(key)))
                continue;
            const auto aid = v.get("aid").text();
            v.set("state", str("accepted"));
            v.set("when", str(timestamp()));
            if (count(v, "done") && jobs().has(aid))
                field(jobs(), aid).set("phase", str("accepted"));
        }
        persist();
    }
    static bool matches(const Json &job, const Result &r) {
        if (is_prp(job) != (r.kind == "PRP") || r.params.at("n") != job.get("exponent").text() ||
            r.params.at("A") != "1" || r.params.at("b") != "2" || r.params.at("c") != "-1")
            return false;
        if (!is_prp(job))
            return r.params.at("B1") == job.get("b1").text() &&
                   integer(r.params.at("CR"), "curves") <= count(job, "curves");
        auto sorted = [](const Json &factors) {
            std::vector<std::string> values;
            for (auto &f : factors.items)
                values.push_back(f.text());
            std::sort(values.begin(), values.end());
            return values;
        };
        auto row = parse(r.raw);
        const auto residue = job.get("known").items.empty() ? 1u : 5u;
        return r.params.at("base") == "3" &&
               (!row.has("residue-type") || count(row, "residue-type") == residue) &&
               sorted(row.get("known-factors")) == sorted(job.get("known"));
    }

    void send_one(Result &r, bool close) {
        auto &record = outbox().members.at(receipt_index.at(r.key)).second;
        if (record.has("recovered_fft_length")) {
            auto message = parse(r.raw);
            const auto length = count(record, "recovered_fft_length");
            require(length && length <= INT32_MAX && r.kind == "PRP" && !message.has("fft-length") &&
                        !message.has("checksum"),
                    "invalid PRP length recovery");
            message.set("fft-length", num(length));
            r.params["m"] = message.dump();
            r.params["fftlen"] = std::to_string(length);
        }
        r.params["d"] = close ? "1" : "0";
        record.set("state", str("sending"));
        record.set("done", num(close));
        record.set("receipt_key", str(id(r.params.at("m"))));
        persist();
        try {
            request(r.params);
        } catch (const Denied &e) {
            record.set("state", str(e.retryable() || e.stop() ? "ready" : "denied"));
            if (!e.retryable() && !e.stop()) {
                record.set("error", num(e.code));
                record.set("detail", str(e.what()));
            }
            persist();
            throw;
        } catch (const Uncertain &) {
            record.set("state", str("unknown"));
            persist();
            throw;
        } catch (const Failure &) {
            record.set("state", str("ready"));
            persist();
            throw;
        }
        record.set("state", str("accepted"));
        record.set("when", str(timestamp()));
        activity().set("last_result_utc", record.get("when"));
        add("results");
        if (close && jobs().has(r.aid))
            field(jobs(), r.aid).set("phase", str("accepted"));
        persist();
    }

    // Only an explicit request may retry a confirmed parameter rejection.
    // Never reclassify an unknown, accepted, historical or unrelated record.
    void retry_prp(const Worker &w, unsigned exponent, unsigned fft_length, const Scan &scan) {
        require(c.options.auto_upload && c.types.count("PRP"), "enable automatic PRP submissions first");
        const Result *selected = nullptr;
        for (const auto &r : scan.rows) {
            if (r.kind != "PRP" || r.aid.empty() || r.params.at("n") != std::to_string(exponent))
                continue;
            const auto &v = outbox().get(r.key);
            const auto &job = jobs().get(r.aid);
            if (v.get("state").text() != "denied" || v.get("error").text() != "7" || v.has("manual") ||
                count(job, "worker") != w.number)
                continue;
            require(!selected && v.get("aid").text() == r.aid && v.get("payload").text() == r.raw &&
                        count(v, "done") == 1 && job.get("phase").text() == "queued" && matches(job, r) &&
                        r.submission == w.submission,
                    "ambiguous or mismatched rejected PRPCF result");
            selected = &r;
        }
        require(selected, "no matching PRPCF parameter rejection");
        auto result = *selected;
        require(std::count_if(outbox().members.begin(), outbox().members.end(), [&](const auto &entry) {
                    return entry.second.get("kind").text() == "PRP" &&
                           entry.second.get("aid").text() == result.aid;
                }) == 1, "multiple PRP results for one AID");
        auto schedule = Schedule(c, state, now);
        const auto &progress = schedule.progress[result.aid];
        require(progress.finished && !progress.active && !progress.blocked,
                "PRPCF has no unambiguous local completion");
        enumerate(w, false, result.aid);
        auto &receipt = field(outbox(), result.key);
        if (fft_length) {
            require(!result.params.count("fftlen") && fft_length <= INT32_MAX &&
                        (!receipt.has("recovered_fft_length") ||
                         count(receipt, "recovered_fft_length") == fft_length),
                    "cannot override an existing FFT length");
            receipt.set("recovered_fft_length", num(fft_length));
        }
        if (!receipt.has("proof"))
            queue_proof(c, jobs(), receipt, result);
        auto &fields = receipt.members;
        fields.erase(std::remove_if(fields.begin(), fields.end(),
                                    [](const auto &f) { return f.first == "error" || f.first == "detail"; }),
                     fields.end());
        send_one(result, true);
    }

    void send_results(const std::set<std::string> *selection = nullptr) {
        std::map<std::string, std::vector<Result>> groups;
        std::set<std::string> hold;
        std::vector<Result> hits;
        // Unlike ECM batches a PRP assignment has exactly one final result.
        // Check across scan cycles and manual ranges, including prior receipts.
        std::map<std::string, size_t> prp_results;
        for (const auto &[_, item] : outbox().members)
            if (item.get("kind").text() == "PRP" && !item.get("aid").text().empty())
                ++prp_results[item.get("aid").text()];
        for (auto &[key, v] : outbox().members) {
            const auto tag = v.get("state").text(), aid = v.get("aid").text();
            if (tag == "accepted")
                continue;
            if (tag != "ready" || !c.types.count(v.get("kind").text()) ||
                (selection ? !selection->count(key) : v.has("manual"))) {
                if (!aid.empty() && tag != "ready")
                    hold.insert(aid);
                continue;
            }
            auto r = decode(v.get("payload").text());
            require(r.key == key && job_index.resolve(jobs(), r.aid) == aid &&
                        v.get("kind").text() == r.kind, "outbox identity mismatch");
            r.aid = aid;
            if (!aid.empty() && r.kind != "F")
                r.params["k"] = aid;
            if (r.kind == "PRP" && !aid.empty() && prp_results.at(aid) > 1) {
                v.set("state", str("review"));
                v.set("error", str("multiple PRP results for one AID"));
                v.set("reason", str("multiple_prp_results"));
                hold.insert(aid);
                continue;
            }
            if (const auto *entry = job_index.find(jobs(), aid)) {
                const auto &job = entry->second;
                const auto phase = job.get("phase").text();
                if (phase == "new" || phase == "confirmed")
                    continue;
                if (phase == "blocked" || (phase == "accepted" && r.kind != "F") || !matches(job, r)) {
                    v.set("state", str("review"));
                    v.set("error", str("assignment/result mismatch"));
                    v.set("reason", str("assignment_mismatch"));
                    hold.insert(aid);
                    continue;
                }
            }
            if (r.kind == "F") {
                try {
                    r.select_factors(v.get("identities"));
                } catch (const std::exception &error) {
                    v.set("state", str("review"));
                    v.set("error", str(error.what()));
                    if (!aid.empty())
                        hold.insert(aid);
                    continue;
                }
                hits.push_back(std::move(r));
            } else
                groups[aid].push_back(std::move(r));
        }
        // A discovery is independent of any completion or progress report.
        // In particular a cofactor handoff must not delay a Stage1 hit.
        for (auto &r : hits)
            send_one(r, false);
        std::optional<Schedule> schedule;
        auto progress_for = [&](const std::string &aid) -> const TaskProgress & {
            if (!schedule)
                schedule.emplace(c, state, now);
            return schedule->progress[aid];
        };
        for (auto &[aid, rows] : groups) {
            if (hold.count(aid))
                continue;
            const bool managed = job_index.find(jobs(), aid) != nullptr;
            const auto &p = progress_for(aid);
            std::stable_partition(rows.begin(), rows.end(), [](const auto &r) { return r.kind == "S1-NF"; });
            for (auto &r : rows) {
                const bool final = r.kind != "S1-NF";
                if (managed && final && (p.active || p.blocked || (r.kind == "NF" && !p.finished)))
                    continue;
                send_one(r, final && (aid.empty() || &r == &rows.back()));
            }
        }
        // A local factor-only finish frees the worker but neither closes nor
        // returns the AID. A later real Stage2 NF can still close it.
        std::set<std::string> reported, pending;
        for (const auto &[key, item] : outbox().members) {
            const auto record = [&](const std::string &aid) {
                if (aid.empty())
                    return;
                if (item.get("state").text() != "accepted")
                    pending.insert(aid);
                else if (item.get("kind").text() == "F")
                    reported.insert(aid);
            };
            record(item.get("aid").text());
            for (const auto &other : item.get("also_found").members)
                record(other.first);
        }
        for (auto &[aid, job] : jobs().members) {
            if (job.get("phase").text() != "queued" || !reported.count(aid) || pending.count(aid))
                continue;
            const auto &p = progress_for(aid);
            if (!p.active && !p.blocked && (p.finished || p.source_done))
                job.set("phase", str("factored"));
        }
        persist();
    }
    Json view(const Scan &scan, const std::string &error = {}) {
        Schedule schedule(c, state, now);
        auto result = object();
        result.set("mode", str(c.options.transport));
        if (state.has("server_computer"))
            result.set("computer", state.get("server_computer"));
        result.set("time", str(timestamp()));
        result.set("last_sync_utc", state.get("last_sync_utc"));
        add("proofs", count(activity(), "proof_uploads") - uploads_before);
        summary.set("contacted", num(exchanged));
        summary.set("time", str(timestamp()));
        if (!error.empty())
            summary.set("error", str(error));
        if (exchanged || !error.empty()) {
            activity().set("latest", summary);
            persist();
        }
        result.set("activity", activity());
        result.set("registered", num(count(state, "registered")));
        result.set("communication_mode", str(c.options.communication_mode));
        if (count(state, "preference_mismatch"))
            result.set("preference_error", state.get("preference_error"));
        if (count(state, "worker_count_unconfirmed"))
            result.set("worker_count_unconfirmed", num(1));
        result.set("summary", summary);
        result.set("workers", schedule.view);
        result.set("invalid", num(scan.invalid));
        result.set("excluded", num(scan.excluded));
        if (!error.empty())
            result.set("error", str(error));
        auto assignments = array(), counts = object(), issues = array();
        for (auto &[aid, v] : jobs().members) {
            if (v.get("phase").text() == "accepted")
                continue;
            auto info = object();
            info.set("aid", str(aid));
            for (auto key : {"worker", "phase", "exponent", "curves", "b1", "error", "checked", "prp",
                             "reported_percent", "reported_iterations", "reported_eta", "report_interval"})
                if (v.has(key))
                    info.set(key, v.get(key));
            auto &p = schedule.progress[aid];
            if (p.queue_worker && !p.blocked && p.queue_worker != int(count(v, "worker")))
                info.set("queue_worker", num(p.queue_worker));
            if (v.has("unexpected_preference") || v.has("missing_route")) {
                const auto *reason = v.has("missing_route") ? "missing_route" : "unexpected_preference";
                info.set("reason", str(reason));
                info.set("requested_preference", v.get(reason));
                if (v.has("received_type"))
                    info.set("received_type", v.get("received_type"));
            }
            if (!p.queue_worker && count(v, "worker") > c.workers.size() && !p.finished &&
                v.get("phase").text() != "factored" && !v.has("error"))
                info.set("error", str("Original worker removed. No unique local source for progress reporting."));
            if (missing_local(v, p))
                info.set("reason", str("missing_local"));
            if (p.blocked) {
                info.set("reason", str("queue_conflict"));
                info.set("error", str(is_prp(v) ? "Duplicate AID or conflicting PRP assignment in local queues"
                                                : "Duplicate AID or conflicting ECM assignment in local queues"));
            }
            info.set("in_queue", num(p.source_present && !p.blocked));
            info.set("stage1", num(p.first));
            info.set("stage2", num(p.second));
            info.set("eta", num(p.eta));
            if (is_prp(v)) {
                info.set("iterations", num(p.iterations));
                info.set("percent", Json::number(std::to_string(p.percent)));
                info.set("iter_per_s", Json::number(std::to_string(p.rate)));
                info.set("rate_source", str(p.rate_source));
                info.set("remaining", num(p.remaining));
                info.set("proof_seconds", num(p.proof_seconds));
                info.set("factor_bits", num(p.factor_bits));
                info.set("prepare_ms", num(p.prepare_ms));
                if (!p.proof_phase.empty()) {
                    info.set("proof_phase", str(p.proof_phase));
                    info.set("proof_done", num(p.proof_done));
                    info.set("proof_total", num(p.proof_total));
                    if (p.proof_level) {
                        info.set("proof_level", num(p.proof_level));
                        info.set("proof_power", num(p.proof_power));
                        info.set("level_done", num(p.level_done));
                        info.set("level_total", num(p.level_total));
                        info.set("resumed_levels", num(p.resumed_levels));
                    }
                }
                if (!p.error.empty())
                    info.set("error", str(p.error));
            }
            assignments.items.push_back(std::move(info));
        }
        for (auto &[id, v] : outbox().members) {
            auto tag = v.get("state").text();
            counts.set(tag, num(count(counts, tag) + 1));
            if (tag != "accepted" && tag != "ready") {
                auto issue = object();
                issue.set("id", str(id));
                issue.set("aid", v.get("aid"));
                issue.set("state", str(tag));
                for (auto key : {"kind", "exponent", "reason", "error", "detail"})
                    if (v.has(key))
                        issue.set(key, v.get(key));
                issues.items.push_back(std::move(issue));
            }
        }
        result.set("jobs", std::move(assignments));
        result.set("outbox", std::move(counts));
        result.set("issues", std::move(issues));
        result.set("proofs", proof_status(state));
        save(c.dir / "status.json", result);
        // Do not turn idle daemon polls or manual-mode local scans into
        // recurring log entries. Explicit commands still get a receipt.
        if (exchanged || !error.empty() || std::string_view(command) != "background")
            log_line(c, [&](std::string &line) {
                const bool warning = summary.has("unconfirmed_preferences") ||
                                     summary.has("unconfirmed_moves") || summary.has("blocked");
                line += !error.empty() ? "ERROR " : warning ? "WARN " : "OK ";
                line += command;
                if (selected_worker)
                    line += " worker=" + std::to_string(selected_worker);
                line += " contacted=" + std::to_string(exchanged) + " requests=" + std::to_string(requests);
                line += !error.empty() ? " | Command failed" : warning ? " | Completed with warnings"
                                                                       : " | Command completed";
            });
        return result;
    }

  public:
    explicit Cycle(Config &config) : c(config), state(read_state(config)), server(config) {
        if (!state.has("version"))
            return;
        for (auto &[key, item] : outbox().members) {
            receipt_index.emplace(key, receipt_index.size());
            const auto aid = item.get("aid").text();
            const auto canonical = job_index.resolve(jobs(), aid);
            if (aid != canonical)
                item.set("aid", str(canonical));
            // Migrate saved simulation journals without replaying accepted or uncertain requests.
            if (item.get("kind").text() == "S1-F")
                item.set("kind", str("F"));
            if (!item.has("identities")) {
                auto list = array();
                if (item.get("kind").text() == "F") {
                    const auto r = decode(item.get("payload").text());
                    for (auto &identity : r.identities)
                        list.items.push_back(str(identity));
                } else
                    list.items.push_back(str(key));
                item.set("identities", std::move(list));
            }
            for (const auto &identity : item.get("identities").items)
                by_identity.emplace(identity.text(), key);
            if (item.get("state").text() == "review" && item.get("kind").text() == "NF" &&
                item.get("error").text() == "B2 exceeds per-curve coverage") {
                item.set("state", str("ready"));
                auto &fields = item.members;
                fields.erase(
                    std::remove_if(fields.begin(), fields.end(), [](auto &f) { return f.first == "error"; }),
                    fields.end());
            }
        }
    }
    Json run(Operation operation, int worker, unsigned exponent, unsigned fft_length,
             Communication actions) {
        command = command_name(operation);
        selected_worker = worker;
        const bool background = operation == Operation::background;
        const bool local = background && c.options.communication_mode == "manual";
        const bool recover = operation == Operation::recover || actions.reconcile;
        const bool routine = background || operation == Operation::sync || operation == Operation::recover ||
                             actions.routine;
        Scan scan(c);
        start(scan);
        if (routine && c.options.auto_upload) {
            std::set<std::string> excluded;
            for (auto &key : state.get("baseline").items)
                excluded.insert(key.text());
            for (auto &row : scan.rows)
                if (c.types.count(row.kind) && !excluded.count(row.key) &&
                    row.time >= state.get("activation").text())
                    stage(row, false, excluded);
        }
        persist();
        try {
            if (local)
                return view(scan);
            if (server.offline())
                throw Failure("simulated offline");
            if (operation == Operation::proofs || operation == Operation::retry_prp)
                require(count(state, "registered") != 0, "register before retrying submissions");
            else {
                // Inspecting assignments and reporting progress do not publish
                // pending preference changes on an already registered computer.
                const bool initial_cli = operation == Operation::adopt_prp && !count(state, "registered");
                const bool maintain = routine || operation == Operation::registration ||
                                      operation == Operation::fetch || initial_cli;
                register_client(actions.computer || actions.progress, maintain, actions.preferences);
            }
            Json remote;
            if (operation == Operation::retry_prp) {
                retry_prp(c.worker(worker), exponent, fft_length, scan);
            } else if (operation == Operation::assignments) {
                remote = enumerate(c.worker(worker), false);
            } else if (operation == Operation::fetch) {
                // After a lost ga or ap response finish the previous request first.
                const auto &w = c.worker(worker);
                bool resumed = count(state.get("scheduler").get(std::to_string(worker)), "pending") != 0;
                if (resumed)
                    enumerate(w, true);
                auto schedule = Schedule(c, state, now);
                for (auto &[aid, job] : jobs().members) {
                    const auto phase = job.get("phase").text();
                    if (count(job, "worker") == worker && (phase == "new" || phase == "confirmed")) {
                        progress(aid, job, schedule.progress[aid]);
                        resumed = true;
                    }
                }
                if (!resumed)
                    refill(worker);
            } else if (routine || recover || actions.progress || operation == Operation::progress ||
                       operation == Operation::adopt_prp) {
                if (recover && !c.live())
                    recover_receipts();
                const auto moved = transfer_assignments(routine || recover || actions.progress ? 0 : worker,
                                                        !background);
                if (routine || recover) {
                    for (auto &w : c.workers)
                        if (recover || count(state.get("scheduler").get(std::to_string(w.number)), "pending"))
                            enumerate(w, true);
                    if (recover) {
                        activity().set("last_reconcile_utc", str(timestamp()));
                        persist();
                    }
                    if (routine && c.options.auto_upload)
                        send_results();
                }
                auto schedule = Schedule(c, state, now);
                const auto unknown = pending_aids(true);
                for (auto &[aid, job] : jobs().members) {
                    const auto phase = job.get("phase").text();
                    if (phase == "accepted" || phase == "factored" || moved.count(aid))
                        continue;
                    if (!routine && !actions.progress) {
                        // Reconciliation alone only confirms newly restored assignments.
                        if (recover ? (phase != "new" && phase != "confirmed")
                                    : (count(job, "worker") != worker || phase != "queued"))
                            continue;
                    }
                    auto &current = schedule.progress[aid];
                    const auto owner = count(job, "worker");
                    if (!owner || owner > c.workers.size() || unknown.count(aid) ||
                        (actions.progress && (phase == "blocked" || !current.error.empty() ||
                                              current.blocked || missing_local(job, current)))) {
                        if (actions.progress)
                            add("skipped");
                        continue;
                    }
                    progress(aid, job, current, actions.progress);
                }
                if (operation == Operation::adopt_prp)
                    adopt_prp(c.worker(worker), schedule.local_prp[worker]);
                if (routine)
                    refill();
            }
            if (routine || operation == Operation::proofs)
                exchanged |= upload_proofs(
                    c, state, now, operation == Operation::proofs, [&] { check_active(); },
                    [&] { persist(); });
            if (exchanged)
                state.set("last_sync_utc", str(timestamp()));
            persist();
            auto last = state.get("last_sync_utc").text();
            if (!last.empty() && c.options.last_sync_utc != last) {
                check_active();
                c.toml.set("primenet", "last_sync_utc", last);
                std::string err;
                if (!c.toml.save(err))
                    throw Failure(err);
            }
            auto result = view(scan);
            if (remote.type == 'a')
                result.set("remote", std::move(remote));
            return result;
        } catch (const std::exception &e) {
            view(scan, e.what());
            throw;
        }
    }
    Json manual(const Range &range) {
        auto from = utc(range.from), to = utc(range.to);
        require(from <= to, "history range is reversed");
        Scan scan(c);
        auto result = object(), rows = array();
        auto fingerprint = c.path.u8string() + "\n" + c.options.transport + "\n" + c.login_id() + "\n" +
                           c.user + "\n" + c.computer + "\n" + from + to + c.options.upload_types;
        std::set<std::string> selected;
        auto listed = by_identity;
        for (auto &r : scan.rows) {
            const auto prior = receipt_index.find(r.key);
            if (!c.types.count(r.kind) || r.time < from || r.time > to ||
                (prior != receipt_index.end() &&
                 outbox().members.at(prior->second).second.get("state").text() != "ready"))
                continue;
            bool include = false;
            for (auto &identity : r.identities)
                if (listed.emplace(identity, r.key).first->second == r.key) {
                    include = true;
                    fingerprint += "|" + identity;
                }
            if (!include)
                continue;
            auto row = object();
            row.set("time", str(r.time));
            row.set("kind", str(r.kind));
            row.set("aid", str(r.aid));
            row.set("exponent", str(r.params.at("n")));
            rows.items.push_back(std::move(row));
            fingerprint += "\n" + r.key;
            selected.insert(r.key);
        }
        result.set("count", num(rows.items.size()));
        result.set("rows", std::move(rows));
        result.set("token", str(id(fingerprint)));
        if (range.confirmation.empty())
            return result;
        require(!selected.empty() && range.confirmation == id(fingerprint),
                "selection changed or no results: preview the range again");
        start(scan);
        for (auto &r : scan.rows)
            if (selected.count(r.key))
                stage(r, true);
        persist();
        try {
            register_client(false, false);
            send_results(&selected);
        } catch (const std::exception &e) {
            view(scan, e.what());
            throw;
        }
        return view(scan);
    }
};
ecm_io::FileLock lock_cycle(const Config &c) {
    c.check_enabled();
    fs::create_directories(c.dir);
    return ecm_io::FileLock((c.dir / "cycle").u8string(), ecm_io::FileLockDomain::Publication, 120000);
}
} // namespace
void log_proof(const Config &c, const Json &proof, bool uploaded) noexcept {
    log_line(c, [&](std::string &line) {
        line += uploaded ? "OK proof" : "WARN proof";
        if (const auto worker = log_number(proof.get("worker").text()))
            line += " worker=" + std::to_string(worker);
        if (const auto exponent = log_number(proof.get("exponent").text()))
            line += " exponent=" + std::to_string(exponent);
        line += uploaded ? " | Proof upload confirmed" : " | Proof upload awaiting retry";
    });
}

static void refresh_after_lock(Config &c) {
    // A preceding cycle may have stored its receipt in TOML while we waited.
    // Never start a queued command against an outdated transport or identity.
    if (fs::last_write_time(c.path) != c.loaded_at) {
        Config latest(c.path, c.program_directory);
        latest.check_enabled();
        require(latest.dir == c.dir && latest.login_id() == c.login_id() && latest.user == c.user &&
                    latest.computer == c.computer && latest.options.transport == c.options.transport,
                "PrimeNet profile changed while waiting");
        latest.stop_requested = c.stop_requested;
        c = std::move(latest);
    }
}
Json synchronize(Config &c, Operation operation, int worker, unsigned exponent, unsigned fft_length,
                 Communication actions) {
    auto lock = lock_cycle(c);
    refresh_after_lock(c);
    return Cycle(c).run(operation, worker, exponent, fft_length, actions);
}
Json history(Config &c, const Range &range) {
    auto lock = lock_cycle(c);
    refresh_after_lock(c);
    return Cycle(c).manual(range);
}
Json status(const Config &c) {
    auto path = c.dir / "status.json";
    return fs::exists(path) ? parse(ecm_io::read_file(path)) : object();
}
} // namespace primenet
