#pragma once
#include "work_preference.h"
#include "io/toml_file.h"
#include "ecm/io/results.h"
#include "io/files.h"
#include "io/worktodo.h"
#include "io/prp_assignment.h"
#include <chrono>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <sstream>

namespace ecm_platform { struct CpuInventory; }

namespace primenet {
namespace fs = std::filesystem;
using Json = ecm_results::json::Value;
using ecm_config::trim;
using ecm_results::json::joined;
using ecm_results::json::parse;
using Options = ecm_config::PrimeNetValues;
using Fields = std::map<std::string, std::string>;
inline Json str(std::string value) { return Json::string(std::move(value)); }
inline Json num(uint64_t value) { return Json::number(std::to_string(value)); }
inline Json object() {
    Json v;
    v.type = 'o';
    return v;
}
inline Json array() {
    Json v;
    v.type = 'a';
    return v;
}
inline Json &field(Json &v, const std::string &key) {
    if (v.type != 'o')
        throw std::runtime_error("invalid PrimeNet state object");
    for (auto &p : v.members)
        if (p.first == key)
            return p.second;
    v.set(key, object());
    return v.members.back().second;
}
inline void require(bool ok, const std::string &why) {
    if (!ok)
        throw std::runtime_error(why);
}
uint64_t integer(const std::string &value, const std::string &key, bool zero = false);
inline uint64_t count(const Json &v, const std::string &key) {
    return integer(v.get(key).text("0"), key, true);
}
inline std::string id(const std::string &bytes) { return std::to_string(ecm_io::fingerprint(bytes)); }
inline void save(const fs::path &path, const Json &v) { ecm_io::write_atomic(path, v.dump() + "\n"); }
std::string utc(std::string s);
bool hex(const std::string &, size_t);
// AID spelling can differ between a v5 response, a copied queue line and
// result JSON. Keep the first journal spelling for persistence and requests.
// Store offsets so later appends cannot invalidate previously indexed jobs.
class AssignmentIndex {
    std::map<std::string, size_t> offsets;
  public:
    explicit AssignmentIndex(const Json &jobs) {
        for (const auto &entry : jobs.members)
            add(entry.first);
    }
    void add(const std::string &aid) {
        require(offsets.emplace(ecm_prpcf::upper(aid), offsets.size()).second,
                "duplicate PrimeNet assignment ID in journal");
    }
    const auto *find(const Json &jobs, const std::string &aid) const {
        const auto it = offsets.find(ecm_prpcf::upper(aid));
        return it == offsets.end() ? nullptr : &jobs.members.at(it->second);
    }
    std::string resolve(const Json &jobs, const std::string &aid) const {
        const auto *item = find(jobs, aid);
        return item ? item->first : aid;
    }
};

struct Worker {
    int number = 1;
    Options options;
    ecm_config::Stage1Values s1;
    ecm_config::Stage2Values s2;
    std::string queue, finished, receiver_queue;
    fs::path prp_cache, prp_output, log;
    std::string submission;
    std::vector<uint64_t> levels;
};
struct PrpReading {
    uint64_t iteration = 0, sample_age = 0;
    double rate = 0;
    unsigned batch = 1;
    std::string source, error;
};
struct CurveTiming {
    double stage1 = 0, stage2 = 0;
};
struct Config {
    ecm_config::TomlFile toml;
    fs::path path, dir, program_directory;
    fs::file_time_type loaded_at;
    std::function<bool()> stop_requested;
    std::string user, computer;
    std::set<std::string> types, files;
    std::vector<Worker> workers;
    // A sync cycle can re-evaluate the queue several times. Read large checkpoints only once.
    mutable std::map<std::pair<int, unsigned>, PrpReading> readings;
    mutable std::map<fs::path, std::string> log_tails;
    mutable std::map<fs::path, std::map<int, CurveTiming>> curve_timings;
    const std::string &log_tail(const Worker &) const;
    CurveTiming curve_timing(const Worker &) const;
    Options options;
    explicit Config(const fs::path &, const fs::path &program_dir = {});
    bool live() const { return options.transport == "https"; }
    const std::string &login_id() const { return options.user_id.empty() ? user : options.user_id; }
    void check_enabled() const;
    const Worker &worker(int n) const;
    bool has_ecm_route(const Worker &) const;
};
struct Plan {
    Ecm2Task original;
    uint64_t scaled = 0, b1 = 0;
    unsigned curves = 0;
    std::string source, line;
    Json json() const;
};
Plan plan(const Worker &, const std::string &);
AssignmentKind assignment_kind(const Fields &);
std::string assignment_key(const Fields &);
std::string assignment_line(const Fields &, const std::string &key, AssignmentKind);
inline bool is_prp(const Json &job) { return job.has("prp"); }
Json assignment_plan(const Worker &, const std::string &);
Json preview(const Config &, const Worker &, std::istream &, bool queue = false);

struct Result {
    std::string kind, time, aid, key, raw, submission;
    // One key per discovery for ECM factors. All other rows have one content key.
    std::vector<std::string> identities;
    void select_factors(const Json &selected);
    Fields params;
};
Result decode(const std::string &);
std::string encode(const Fields &);
Fields response(const std::string &, const std::string &transaction = {}, const Fields &request = {});
struct Failure : std::runtime_error {
    using std::runtime_error::runtime_error;
};
// Owner mismatch requires operator action, even if the uc itself succeeded.
struct AccountMismatch : Failure {
    using Failure::Failure;
};
struct Uncertain : Failure {
    using Failure::Failure;
};
struct Denied : Failure {
    int code;
    bool configuration_error;
    explicit Denied(int c, const std::string &transaction = {}, const std::string &detail = {});
    bool registration_expired() const { return code == 30 || code == 32 || code == 34; }
    bool retryable() const { return code == 3 || registration_expired(); }
    bool stop() const {
        return configuration_error || code == 4 || code == 5 || code == 9 || code == 21 || code == 31 ||
               code == 33;
    }
};
// Deterministic file-backed PrimeNet service for offline workflows.
class Simulator {
    const Config &config;
    Json remote, scenario;
    Fields handle(const Fields &);

  public:
    explicit Simulator(const Config &);
    Fields send(Fields);
    bool offline() const { return scenario.get("offline").dump() == "true"; }
    bool received(const std::string &key) const { return remote.get("received").has(key); }
};

// The test executable links file-backed replacements for HTTPS or WinHTTP.
// The production target has no test endpoint or runtime transport override.
struct HttpReply {
    unsigned status;
    std::string body;
};
inline constexpr size_t response_limit = 65536;
struct HttpRequest {
    std::string host, path, content_type, body;
};
HttpReply https_request(const HttpRequest &);
HttpReply https_get(const std::string &path);
void queue_proof(const Config &, const Json &jobs, Json &receipt, const Result &);
bool upload_proofs(const Config &, Json &state, uint64_t now, bool retry, const std::function<void()> &check,
                   const std::function<void()> &persist);
Json proof_status(const Json &state);
void log_proof(const Config &, const Json &proof, bool uploaded) noexcept;
Fields computer_fields(const ecm_platform::CpuInventory &);
Fields registration(const Config &, Json &state);

class Server {
    std::optional<Simulator> simulator;

  public:
    explicit Server(const Config &c) {
        if (!c.live())
            simulator.emplace(c);
    }
    bool offline() const { return simulator && simulator->offline(); }
    bool received(const std::string &key) const { return simulator && simulator->received(key); }
    Fields send(Fields);
};

struct TaskProgress {
    int queue_worker = 0;
    uint64_t first = 0, second = 0, eta = 0, iterations = 0;
    double percent = 0, rate = 0;
    uint64_t remaining = 0;
    std::string rate_source, error, proof_phase;
    unsigned proof_done = 0, proof_total = 0;
    unsigned proof_level = 0, proof_power = 0, level_done = 0, level_total = 0, resumed_levels = 0;
    uint64_t proof_seconds = 0, prepare_ms = 0;
    unsigned factor_bits = 0;
    bool active = false, finished = false, source_present = false, blocked = false;
    bool source_done = false, cofactor = false, handoff_pending = false, cancelled_prefix = false;
    std::map<int, uint64_t> assigned;
};
struct PrpLane {
    std::string aid;
    unsigned exponent;
    int rank;
    size_t position;
    unsigned factor_bits;
};
struct PrpLoad {
    uint64_t seconds = 0, tasks = 0;
    bool sampling = false, damaged = false;
};
PrpLoad measure_prp(const Config &, const Worker &, std::vector<PrpLane> &, const Json &jobs, Json &latch,
                    std::map<std::string, TaskProgress> &, uint64_t now);
struct Schedule {
    Json view = array();
    std::vector<int> ready;
    std::map<int, std::vector<std::string>> local_prp;
    std::map<std::string, TaskProgress> progress;
    Schedule(const Config &, Json &state, uint64_t now);
};
struct Range {
    std::string from, to, confirmation;
};
Json history(Config &, const Range &);
struct Communication {
    bool routine = false, computer = false, preferences = false, progress = false, reconcile = false;
};
enum class Operation {
    background,
    communicate,
    sync,
    recover,
    registration,
    fetch,
    progress,
    adopt_prp,
    assignments,
    proofs,
    retry_prp
};
Json synchronize(Config &, Operation = Operation::sync, int worker = 0, unsigned exponent = 0,
                 unsigned fft_length = 0, Communication actions = {});
Json status(const Config &);
} // namespace primenet
