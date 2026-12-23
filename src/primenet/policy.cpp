#include "client.h"
#include "registration.h"
#include "io/pm1_assignment.h"
#include "common/stage2/planning/standard_b1.h"
#include <charconv>
#include <cmath>

namespace primenet {
static_assert([] {
    constexpr auto codes = ecm_config::limits::primenet_work_preference_values;
    if (codes.size() != std::size(work_preferences))
        return false;
    for (size_t i = 0; i < codes.size(); ++i)
        if (codes[i] != work_preferences[i].code || (i && codes[i - 1] >= codes[i]))
            return false;
    return true;
}(), "work_preference registry must match the configuration schema");

uint64_t integer(const std::string &value, const std::string &key, bool zero) {
    uint64_t out = 0;
    const auto last = value.data() + value.size();
    const auto result = std::from_chars(value.data(), last, out);
    require(result.ec == std::errc{} && result.ptr == last && (zero || out), "invalid " + key);
    return out;
}
bool hex(const std::string &text, size_t n) {
    return text.size() == n && text.find_first_not_of("0123456789abcdefABCDEF") == std::string::npos;
}

static unsigned fixed(double value) {
    const double n = std::round(value * 1000);
    require(n > 0 && n <= 1000000 && std::abs(n - value * 1000) < 1e-7,
            "PrimeNet ratios require positive values with at most 3 decimals");
    return static_cast<unsigned>(n);
}

static void apply_options(Options &options, const ecm_config::TomlFile &file, int worker) {
    const auto section = worker ? "workers." + std::to_string(worker) + ".primenet" : "primenet";
    ecm_config::Entries entries;
    for (const auto &l : file.lines()) {
        if (l.kind != ecm_config::TomlLine::Kind::KeyValue || l.section != section)
            continue;
        const auto *meta = ecm_config::toml_option(section, l.key);
        require(meta && l.recognized, "unknown PrimeNet key: " + l.key);
        entries.emplace_back(l.key, ecm_config::toml_binding_value(l, *meta));
    }
    options.has_map = options.has_levels = false;
    ecm_config::apply(options, entries, ecm_config::primenet_bindings);
    if (options.has_levels && !options.has_map)
        options.ecm_b1_map = options.ecm_b1_levels == "[]" ? "builtin" : "custom";
    require(!options.max_exponent || !options.min_exponent || options.min_exponent < options.max_exponent,
            "invalid min_exponent/max_exponent");
    require(!options.ecm_max_curves || options.ecm_min_curves <= options.ecm_max_curves,
            "invalid ecm_min_curves/ecm_max_curves");
    fixed(options.ecm_bounds_multiplier);
    fixed(options.ecm_b1_min_ratio);
    fixed(options.ecm_b1_max_ratio);
}

Config::Config(const fs::path &in, const fs::path &program_dir)
    : path(fs::weakly_canonical(fs::absolute(in))), dir(path), program_directory(program_dir) {
    std::string err;
    std::error_code stamp_error;
    loaded_at = fs::last_write_time(path, stamp_error);
    if (!toml.load(path.u8string(), err))
        throw std::runtime_error(err);
    user = toml.get("shared", "user");
    computer = toml.get("shared", "computer");
    apply_options(options, toml, 0);
    dir = state_dir(path.u8string(), live());
    for (const auto &v : parse(options.upload_types).items) {
        static const std::set<std::string> allowed = {"F", "NF", "PRP", "S1-NF"};
        require(allowed.count(v.text()) && types.insert(v.text()).second,
                "invalid or duplicate upload_types entry");
    }
    if (!options.last_sync_utc.empty())
        utc(options.last_sync_utc);
    const auto base = path.parent_path();
    auto resolve = [&](const std::string &name) {
        require(!name.empty(), "empty workflow path");
        return (base / fs::u8path(name)).lexically_normal().u8string();
    };
    const int total =
        std::max(1, ecm_config::configured_workflow_worker_count(toml.lines(), path.u8string()));
    require(total >= 1 && total <= 64, "invalid worker_count");
    for (int index = 1; index <= total; ++index) {
        Worker w;
        w.number = index;
        w.options = options;
        apply_options(w.options, toml, index);
        for (const auto &n : parse(w.options.ecm_b1_levels).items) {
            auto level = integer(n.text(), "ecm_b1_levels");
            require(level <= 9007199254740991ull && (w.levels.empty() || level > w.levels.back()),
                    "ecm_b1_levels must increase strictly and fit an exact worktodo integer");
            w.levels.push_back(level);
        }
        require(w.options.ecm_b1_map != "custom" || !w.levels.empty(), "custom requires ecm_b1_levels");
        auto entries = ecm_config::selected_entries(toml.lines(), index,
                                                    {"worktodo",
                                                     "shared_finished_file",
                                                     "auto_stage2_worktodo",
                                                     "auto_stage2_workers",
                                                     "handoff_mode",
                                                     "skip",
                                                     "stage2_after_factored",
                                                     "stage1_submission_file",
                                                     "stage2_submission_file",
                                                     "prp_cf_cache",
                                                     "prp_cf_output",
                                                     "prp_cf_power",
                                                     "prp_cf_proof",
                                                     "priority",
                                                     "shared_log_file",
                                                     "ntt_max_batch_pm1",
                                                     "ntt_max_batch",
                                                     "target",
                                                     "stage1_backend",
                                                     "device"},
                                                    path.u8string());
        w.s1 = ecm_config::read_stage1(entries);
        w.s2 = ecm_config::read_stage2(entries);
        const bool explicit_cache = std::any_of(entries.begin(), entries.end(),
                                                [](const auto &e) { return e.first == "prp_cf_cache"; });
        const auto &cache = explicit_cache ? w.s1.prp_cf_cache : w.s1.prp_cf_output;
        w.prp_cache = (cache == "prpcf" && !program_dir.empty() ? program_dir : base) / fs::u8path(cache);
        w.prp_output = ((w.s1.prp_cf_output == "prpcf" && !program_dir.empty() ? program_dir : base) /
                        fs::u8path(w.s1.prp_cf_output))
                           .lexically_normal();
        if (!w.s1.shared_log_file.empty())
            w.log = fs::u8path(resolve(w.s1.shared_log_file));
        if (!w.s1.submission.empty())
            w.submission = resolve(w.s1.has_submission ? w.s1.submission
                                                       : ecm_config::worker_file(w.s1.submission, index));
        w.queue = resolve(w.s1.worktodo);
        w.finished = resolve(w.s1.shared_finished_file);
        w.receiver_queue = w.s1.auto_stage2_worktodo.empty() ? w.queue : resolve(w.s1.auto_stage2_worktodo);
        auto add = [&](const auto &s) {
            if (s.submission.empty())
                return;
            files.insert(
                resolve(s.has_submission ? s.submission : ecm_config::worker_file(s.submission, index)));
        };
        add(w.s1);
        add(w.s2);
        workers.push_back(std::move(w));
    }
    for (const auto &w : workers) {
        require(w.queue != w.finished && !files.count(w.queue) && !files.count(w.finished) &&
                    path.u8string() != w.queue && path.u8string() != w.finished &&
                    !files.count(path.u8string()),
                "configuration, submissions, queue and finished file require separate paths");
    }
}
void Config::check_enabled() const {
    require(options.enabled, "PrimeNet is disabled: run primenet setup first");
    if (live()) {
        validate_online_names(login_id(), computer);
        require(options.computer_guid.empty() || hex(options.computer_guid, 32),
                "invalid PrimeNet computer_guid");
    }
    require(!trim(user).empty() && !trim(computer).empty(), "[shared] user and computer are required");
}
const Worker &Config::worker(int n) const {
    require(n >= 1 && size_t(n) <= workers.size(), "worker outside [shared] worker_count");
    return workers[n - 1];
}

static std::string render(const Ecm2Task &t, uint64_t b1, unsigned curves) {
    std::ostringstream out;
    out << "ECM2=";
    if (!t.aid.empty())
        out << t.aid << ',';
    if (!t.fft_hint.empty()) out << t.fft_hint << ',';
    out << t.k << ',' << t.b << ',' << t.n << ',' << t.c << ',' << b1 << ",0," << curves;
    if (t.has_sigma)
        out << ',' << t.sigma;
    if (!t.factors.empty()) {
        out << ",\"";
        bool first = true;
        for (const auto &f : t.factors) {
            if (!first)
                out << ',';
            out << f;
            first = false;
        }
        out << '"';
    }
    return out.str();
}
Plan plan(const Worker &worker, const std::string &line) {
    Plan p;
    auto &t = p.original;
    const auto &o = worker.options;
    std::string err;
    if (!ecm_parse_ecm2_line(trim(line), t, err))
        throw std::runtime_error(err);
    require(t.aid.empty() || hex(t.aid, 32), "invalid ECM AID");
    require(t.k == "1" && t.b == "2" && t.c == "-1" && t.n > 1 && t.n <= 2147483647,
            "expected a Mersenne ECM assignment");
    require(t.n >= unsigned(o.min_exponent) && (!o.max_exponent || t.n <= unsigned(o.max_exponent)),
            "exponent outside configured range");
    require(t.B1 >= 1 && t.B1 <= 9007199254740991. && std::floor(t.B1) == t.B1, "inexact or out-of-range B1");
    const uint64_t original = static_cast<uint64_t>(t.B1), mult = fixed(o.ecm_bounds_multiplier);
    // Quotient/remainder avoids overflowing the intermediate on MSVC.
    p.scaled = original / 1000 * mult + (original % 1000 * mult + 999) / 1000;
    require(p.scaled <= 9007199254740991ull, "scaled B1 exceeds worktodo precision");
    p.b1 = p.scaled;
    p.source = "keep";
    const bool custom = o.ecm_b1_map == "custom";
    auto choose = [&](const auto &levels, const char *source) {
        uint64_t distance = UINT64_MAX;
        for (uint64_t candidate : levels) {
            auto compare = [&](uint64_t ratio, bool lower) {
                uint64_t limit =
                    p.scaled / 1000 * ratio + (p.scaled % 1000 * ratio + (lower ? 999 : 0)) / 1000;
                return lower ? candidate >= limit : candidate <= limit;
            };
            if (custom &&
                (!compare(fixed(o.ecm_b1_min_ratio), true) || !compare(fixed(o.ecm_b1_max_ratio), false)))
                continue;
            const auto diff = candidate > p.scaled ? candidate - p.scaled : p.scaled - candidate;
            if (diff <= distance) {
                distance = diff;
                p.b1 = candidate;
                p.source = source;
            }
        }
    };
    if (custom)
        choose(worker.levels, "custom");
    if ((o.ecm_b1_map == "builtin" || (custom && p.source == "keep" && o.ecm_b1_fallback == "builtin")) &&
        p.scaled >= ecm_standard_b1[0] && p.scaled <= *std::rbegin(ecm_standard_b1))
        choose(ecm_standard_b1, "builtin");
    p.curves = std::max(t.has_curves ? t.curves_to_run : 100u, o.ecm_min_curves);
    if (o.ecm_max_curves)
        p.curves = std::min(p.curves, o.ecm_max_curves);
    p.line = render(t, p.b1, p.curves);
    Ecm2Task check;
    require(ecm_parse_ecm2_line(p.line, check, err) && check.aid == t.aid && check.n == t.n &&
                check.B1 == p.b1 && check.B2 == 0 && check.curves_to_run == p.curves &&
                check.factors == t.factors,
            "cannot round-trip ECM2 plan");
    return p;
}
Json Plan::json() const {
    auto v = object();
    v.set("aid", str(original.aid));
    v.set("exponent", num(original.n));
    v.set("original_b1", num(uint64_t(original.B1)));
    v.set("original_b2", str(original.b2_text));
    v.set("original_curves", num(original.has_curves ? original.curves_to_run : 100));
    auto ratio = [](uint64_t a, uint64_t b) { return Json::number(std::to_string(double(a) / b)); };
    v.set("mapping_ratio", ratio(b1, scaled));
    v.set("total_ratio", ratio(b1, uint64_t(original.B1)));
    v.set("scaled", num(scaled));
    v.set("b1", num(b1));
    v.set("b2", num(0));
    v.set("curves", num(curves));
    v.set("source", str(source));
    v.set("line", str(line));
    return v;
}
Json assignment_plan(const Worker &w, const std::string &line) {
    if (!ecm_prpcf::is_assignment(line)) {
        auto v = plan(w, line).json();
        v.set("stage2_after_factored", num(w.s2.after_factored));
        return v;
    }
    ecm_prpcf::Assignment a;
    std::string error;
    if (!ecm_prpcf::parse_assignment(line, a, error))
        throw std::runtime_error(error);
    require(a.b1.empty() && a.b2.empty(), "unexpected bounds on a PrimeNet PRP assignment");
    const auto &o = w.options;
    require(a.p >= unsigned(o.min_exponent) && (!o.max_exponent || a.p <= unsigned(o.max_exponent)),
            "exponent outside configured range");
    auto v = object(), known = array();
    for (auto &f : a.factors)
        known.items.push_back(str(f));
    v.set("prp", str(AssignmentKind{WorkFamily::Prp, !a.factors.empty(), a.dc}.name()));
    v.set("known", std::move(known));
    v.set("aid", str(a.aid));
    v.set("exponent", num(a.p));
    v.set("line", str(line));
    return v;
}

// Local worktodo rows are for inspection only. They never enter assignment_plan
// through this path and cannot extend the set of supported server replies.
static Json preview_row(const Worker &w, const std::string &line) {
    auto v = object();
    auto target = [&](const std::string &k, const std::string &b, const std::string &n, const std::string &c) {
        require(!k.empty() && !b.empty() && !n.empty() && !c.empty(), "incomplete k,b,n,c fields");
        v.set("exponent", str(n));
        v.set("target", str(k == "1" && b == "2" && c == "-1" ? "M" + n :
                            k + "*" + b + "^" + n + (c.front() == '-' || c.front() == '+' ? "" : "+") + c));
    };
    if (ecm_pm1::is_assignment(line)) {
        const auto r = ecm_pm1::parse(line);
        v.set("kind", str(r.pfactor ? "Pfactor" : "Pminus1"));
        target(r.k, r.b, r.n, r.c);
        v.set("aid", str(r.aid));
        if (r.pfactor) {
            v.set("depth", str(r.depth));
            v.set("tests_saved", str(r.saved));
        } else {
            v.set("b1", str(r.b1));
            v.set("b2", str(r.b2));
        }
    } else if (line.compare(0, 8, "ECMSTAGE") == 0) {
        EcmStage2Task r;
        std::string error;
        const bool first = line.compare(0, 10, "ECMSTAGE1=") == 0;
        if (!(first ? ecm_parse_stage1_line(line, r, error) : ecm_parse_stage2_line(line, r, error)))
            throw std::runtime_error(error);
        v.set("kind", str(line.substr(0, line.find('='))));
        if (!r.modulus_from_save) target(r.k, r.b, std::to_string(r.n), r.c);
        v.set("aid", str(r.aid));
        v.set("save", str(r.save_name));
        v.set("b2", str(r.b2_text));
        v.set("skip", num(r.skip_curves));
        v.set("curves", num(r.curves_to_run));
    } else {
        v = assignment_plan(w, line);
        v.set("kind", str(v.get("prp").text("ECM2")));
        v.set("target", str("M" + v.get("exponent").text()));
        return v;
    }
    v.set("line", str(line));
    return v;
}

Json preview(const Config &c, const Worker &w, std::istream &in, bool queue) {
    auto result = array();
    std::string line;
    int worker = queue ? 1 : w.number;
    uint64_t index = 0;
    while (std::getline(in, line)) {
        ++index;
        line = ecm_queue::task_text(line);
        if (line.empty() || line.front() == '#' || line.front() == ';')
            continue;
        bool bracket = false;
        if (const int section = ecm_worktodo_parse_worker_header(line, &bracket)) {
            worker = section;
            continue;
        }
        if (bracket) worker = 0;
        if (queue && worker != w.number) continue;
        auto v = object();
        try {
            require(worker > 0 && size_t(worker) <= c.workers.size(), "invalid worktodo worker section");
            v = preview_row(c.worker(worker), line);
        } catch (const std::exception &e) {
            v.set("error", str(e.what()));
        }
        v.set("row", num(index));
        v.set("worker", num(worker));
        result.items.push_back(std::move(v));
    }
    require(!in.bad(), "cannot read preview input");
    return result;
}
} // namespace primenet
