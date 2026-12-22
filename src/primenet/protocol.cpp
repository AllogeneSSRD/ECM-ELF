#include "client.h"
#include "ecm/platform/program_version.h"
#include <iomanip>

namespace primenet {
std::string utc(std::string s) {
    if (s.size() == 20 && s[19] == 'Z')
        s.pop_back();
    if (s.size() == 19 && s[10] == 'T')
        s[10] = ' ';
    std::tm tm{};
    std::istringstream in(s);
    in >> std::get_time(&tm, "%Y-%m-%d %H:%M:%S");
    require(s.size() == 19 && !in.fail() && tm.tm_year >= 70, "invalid UTC timestamp");
    const int month = tm.tm_mon + 1, y = tm.tm_year + 1900;
    const int days[] = {
        0, 31, 28 + (y % 4 == 0 && (y % 100 != 0 || y % 400 == 0)), 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    std::ostringstream canonical;
    canonical << std::put_time(&tm, "%Y-%m-%d %H:%M:%S");
    require(month >= 1 && month <= 12 && tm.tm_mday >= 1 && tm.tm_mday <= days[month] && canonical.str() == s,
            "invalid UTC timestamp");
    s[10] = 'T';
    return s + "Z";
}

static void decimals(const Json &list) {
    require(list.type == 'a', "expected an array of decimal factors");
    for (auto &item : list.items) {
        auto s = item.text();
        require(!s.empty() && s.front() != '0' && s != "1" && s.find_first_not_of("0123456789") == s.npos,
                "invalid decimal factor");
    }
}
Result decode(const std::string &line) {
    require(line.size() < 2000, "result exceeds JSON message capacity");
    const auto row = parse(line);
    const auto work = row.get("worktype").text(), status = row.get("status").text();
    require(!row.has("queue_receipt") && !row.has("tune_observation") && !row.has("stage1-engine") &&
                !row.has("stage2-engine") && !row.has("squarings") &&
                !row.get("program").get("name").text().empty() &&
                !row.get("program").get("version").text().empty(),
            "expected a submission JSON object");
    Result r;
    r.raw = row.dump();
    r.time = utc(row.get("timestamp").text());
    r.aid = row.get("aid").text();
    require(!row.has("aid") || hex(r.aid, 32), "invalid result AID");
    auto &p = r.params;
    p = {{"t", "ar"}, {"m", r.raw}, {"k", r.aid.empty() ? "0" : r.aid}, {"d", "1"}};
    if (row.has("exponent")) {
        p["A"] = "1";
        p["b"] = "2";
        p["n"] = row.get("exponent").text();
        p["c"] = "-1";
    } else {
        p["A"] = row.get("k").text();
        p["b"] = row.get("b").text();
        p["n"] = row.get("n").text();
        p["c"] = row.get("c").text();
        integer(p["A"], "k");
        require(integer(p["b"], "b") >= 2, "invalid base");
        auto c = p["c"];
        if (c.size() && c[0] == '-')
            c.erase(0, 1);
        integer(c, "c", true);
    }
    require(integer(p["n"], "exponent") <= UINT32_MAX, "exponent out of range");
    if (row.has("known-factors"))
        decimals(row.get("known-factors"));
    if (row.has("fft-length"))
        p["fftlen"] = std::to_string(integer(row.get("fft-length").text(), "fft-length", true));
    if (work == "ECM") {
        require(status == "F" || status == "NF", "invalid ECM status");
        auto b1 = integer(row.get("b1").text(), "b1"), b2 = count(row, "b2");
        const auto n = integer(row.get("curves").text(), "curves");
        require(n <= UINT32_MAX, "invalid curve count");
        p["CR"] = std::to_string(n);
        p["B1"] = std::to_string(b1);
        if (b2)
            p["B2"] = std::to_string(b2);
        if (row.has("b2-min"))
            require(count(row, "b2-min") < b2, "invalid B2 interval");
        bool first = false;
        if (status == "F") {
            const auto stage = count(row, "stage");
            require(stage == 1 || (stage == 2 && b2 > b1), "invalid factor stage or B2");
            first = stage == 1;
            decimals(row.get("factors"));
            require(!row.get("factors").items.empty(), "empty factors");
            p["stage"] = std::to_string(stage);
            p["f"] = joined(row.get("factors"));
            p["r"] = "3";
        } else {
            require(b2 >= b1 && !row.has("factors"), "invalid NF bounds or factors");
            first = b2 == b1;
            require(!row.has("stage") || count(row, "stage") == unsigned(first ? 1 : 2),
                    "inconsistent NF stage");
            p["r"] = "6";
        }
        if (row.has("checksum") && row.has("exponent") &&
            row.get("program").get("name").text() == ecm_program::name) {
            const auto expected = parse(ecm_results::with_result_checksum(r.raw)).get("checksum");
            require(row.get("checksum").get("version").text() == "1" &&
                        row.get("checksum").get("checksum").text() == expected.get("checksum").text(),
                    "checksum mismatch");
        }
        r.kind = (first && status == "NF") ? "S1-NF" : status;
    } else {
        require(work.rfind("PRP-", 0) == 0 && (status == "C" || status == "P"),
                "unsupported worktype/status");
        r.kind = "PRP";
        if (!r.aid.empty())
            p["k"] = r.aid = ecm_prpcf::upper(r.aid);
        p["r"] = status == "C" ? "150" : "151";
        p["base"] = work.substr(4);
        // Native PRP-3 chains use Gerbicz block verification. Don't claim
        // verification for results produced by other programs.
        if (p["base"] == "3" && row.get("program").get("name").text() == ecm_program::name)
            p["gbz"] = "1";
        require(integer(p["base"], "PRP base") >= 2, "invalid PRP base");
        if (status == "C") {
            p["rd"] = row.get("res64").text();
            p["rt"] = row.get("residue-type").text();
            require(hex(p["rd"], 16) && integer(p["rt"], "residue type"), "invalid PRP residue");
        }
        p["ec"] = row.get("error-code").text("00000000");
        require(hex(p["ec"], 8), "invalid PRP error code");
        if (row.has("shift-count"))
            p["sc"] = row.get("shift-count").text();
        if (row.has("known-factors"))
            p["nkf"] = std::to_string(row.get("known-factors").items.size());
        const auto &proof = row.get("proof");
        require(!row.has("proof") || proof.type == 'o', "invalid PRP proof metadata");
        if (count(proof, "power")) {
            p["pp"] = proof.get("power").text();
            p["ph"] = proof.get("md5").text();
            require(hex(p["ph"], 32), "invalid PRP proof metadata");
        }
    }
    r.key = id(r.raw);
    if (r.kind != "F")
        r.identities.push_back(r.key);
    else {
        // One discovery can appear in an early publication, the sealed
        // batch and a cofactor handoff, with differing timestamps or sigmas.
        const auto target = "F|" + p["A"] + "|" + p["b"] + "|" + p["n"] + "|" + p["c"] + "|";
        for (const auto &factor : row.get("factors").items)
            r.identities.push_back(id(target + factor.text()));
        // Keep the original JSON and AID in the local journal only.
        auto message = row;
        auto &fields = message.members;
        fields.erase(
            std::remove_if(fields.begin(), fields.end(), [](auto &item) { return item.first == "aid"; }),
            fields.end());
        p["k"] = "0";
        p["d"] = "0";
        p["m"] = message.dump();
    }
    return r;
}

void Result::select_factors(const Json &selected) {
    if (kind != "F")
        return;
    auto message = parse(params.at("m"));
    auto factors = array();
    std::set<std::string> remaining;
    for (auto &item : selected.items)
        remaining.insert(item.text());
    for (size_t i = 0; i < identities.size(); ++i)
        if (remaining.erase(identities[i]))
            factors.items.push_back(message.get("factors").items[i]);
    require(!factors.items.empty() && remaining.empty(), "invalid pending factor selection");
    if (factors.items.size() == identities.size())
        return;

    // A later aggregate can contain an already reported factor and a new one.
    // Preserve the full local source and adjust both wire representations together.
    params["f"] = joined(factors);
    message.set("factors", std::move(factors));
    if (message.has("checksum")) {
        require(message.has("exponent") && message.get("program").get("name").text() == ecm_program::name,
                "cannot update a third-party checksum for overlapping factors");
        params["m"] = ecm_results::with_result_checksum(message.dump());
    } else
        params["m"] = message.dump();
}

std::string encode(const Fields &params) {
    std::string result;
    static constexpr char digits[] = "0123456789ABCDEF";
    for (const auto &[k, v] : params) {
        if (!result.empty())
            result += '&';
        result += k + "=";
        for (unsigned char ch : v) {
            if ((ch >= '0' && ch <= '9') || (ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') ||
                ch == '-' || ch == '_' || ch == '.' || ch == '~')
                result += char(ch);
            else {
                result += '%';
                result += digits[ch >> 4];
                result += digits[ch & 15];
            }
        }
    }
    return result;
}
namespace {
std::string denial(int code) {
    const char *why = "server rejected request";
    switch (code) {
    case 3:
        why = "server busy";
        break;
    case 4:
        why = "unsupported API version";
        break;
    case 5:
        why = "invalid transaction";
        break;
    case 7:
        why = "invalid parameter";
        break;
    case 9:
        why = "access denied, automatic synchronization stopped";
        break;
    case 21:
        why = "unknown user";
        break;
    case 30:
        why = "not registered";
        break;
    case 31:
        why = "obsolete client";
        break;
    case 32:
        why = "stale computer information";
        break;
    case 33:
        why = "computer identity mismatch";
        break;
    case 34:
        why = "computer configuration mismatch";
        break;
    case 40:
        why = "no assignment";
        break;
    case 43:
        why = "invalid assignment key";
        break;
    case 45:
        why = "invalid result type";
        break;
    case 46:
        why = "invalid work type";
        break;
    case 47:
        why = "work no longer needed";
        break;
    }
    return "PrimeNet " + std::to_string(code) + ": " + why;
}

// The server can echo parts of a query in an error diagnostic. Only retain
// short, printable diagnostics and redact identifiers and result data.
std::string parameter_detail(const std::string &transaction, const Fields &request, std::string text) {
    if (transaction.empty() || text.size() > 256 || text.find_first_of("&?{}%<>") != text.npos ||
        std::any_of(text.begin(), text.end(), [](unsigned char ch) { return ch < 32 || ch >= 127; }))
        return {};
    auto sensitive = request;
    if (transaction == "ar" && request.count("m")) {
        const auto row = parse(request.at("m"));
        for (auto name : {"user", "computer", "aid", "res64", "res2048"})
            sensitive[name] = row.get(name).text();
    }
    for (auto key : {"g", "hg", "wg", "u", "cn", "k", "user", "computer", "aid", "res64", "res2048", "ph"}) {
        auto it = sensitive.find(key);
        if (it == sensitive.end() || it->second.empty() || it->second == "0")
            continue;
        size_t pos = 0;
        const auto value = ecm_config::lower(it->second);
        while ((pos = ecm_config::lower(text).find(value, pos)) != text.npos) {
            text.replace(pos, value.size(), "[redacted]");
            pos += 10;
        }
    }
    return text;
}
} // namespace
Denied::Denied(int c, const std::string &transaction, const std::string &detail)
    : Failure(denial(c) + (transaction.empty() ? "" : " (" + transaction + ")") +
              (detail.empty() ? "" : " - " + detail)),
      code(c), configuration_error(c == 7 && (transaction == "uc" || transaction == "po")) {}

Fields response(const std::string &data, const std::string &transaction, const Fields &request) {
    if (data.size() > response_limit || data.find('\0') != data.npos)
        throw Uncertain("invalid v5 response size or content");
    std::istringstream in(data);
    std::string line;
    Fields out;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        if (line == "==END==" || line == "=END=") {
            if (!out.count("pnErrorDetail") || !out.count("pnErrorResult"))
                break;
            while (std::getline(in, line))
                if (!trim(line).empty())
                    throw Uncertain("unexpected data after v5 response");
            auto &value = out.at("pnErrorResult");
            if (value.empty() || value.size() > 6 || value.find_first_not_of("0123456789") != value.npos)
                throw Uncertain("invalid PrimeNet result code");
            if (const auto code = std::stoi(value))
                throw Denied(code, transaction,
                             (code == 7 || code == 9)
                                 ? parameter_detail(transaction, request, out.at("pnErrorDetail"))
                                 : std::string{});
            return out;
        }
        const auto eq = line.find('=');
        if (eq == line.npos || !eq)
            break;
        const auto key = line.substr(0, eq);
        auto value = line.substr(eq + 1);
        if (key.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-") !=
            key.npos)
            break;
        // v5 uses embedded carriage returns for multiline notices.
        if (key == "pnErrorDetail")
            std::replace(value.begin(), value.end(), '\r', '\n');
        else if (value.find('\r') != value.npos)
            break;
        if (!out.emplace(key, std::move(value)).second)
            break;
    }
    throw Uncertain("incomplete or ambiguous v5 response");
}

HttpReply https_get(const std::string &path) {
    require(path.rfind("/v5server/?", 0) == 0, "invalid PrimeNet transaction path");
    return https_request({"v5.mersenne.org", path, {}, {}});
}

Fields Server::send(Fields p) {
    if (simulator)
        return simulator->send(std::move(p));
    const auto type = p.at("t");
    require(type == "uc" || type == "po" || type == "ga" || type == "ap" || type == "ar",
            "unsupported PrimeNet transaction");
    p.erase("t");
    // Public, unsigned client format used by AutoPrimeNet (non-Prime95)
    // and Mlucas. These fixed placeholders must be last. They are not a
    // signature. Always identify as ECM-ELF and stop on access denial.
    constexpr char open_client_fields[] = "&ss=19191919&sh=ABCDABCDABCDABCDABCDABCDABCDABCD";
    // Match Prime95's g,c,... ordering for worker-scoped transactions.
    auto query = p;
    std::string identity;
    if (type == "po" || type == "ap" || type == "ga") {
        identity = encode({{"g", query.at("g")}});
        query.erase("g");
        if (!query.empty())
            identity += "&";
    }
    auto path = "/v5server/?px=GIMPS&v=0.95&t=" + type + "&" + identity + encode(query) + open_client_fields;
    if (path.size() > 8192)
        throw Failure("PrimeNet request exceeds 8192 bytes");
    const auto reply = https_get(path);
    // An intervening gateway can fail after a successful submission. Only
    // the service's complete v5 response can acknowledge or reject an ar.
    if (reply.status != 200)
        throw Uncertain("PrimeNet HTTP " + std::to_string(reply.status) + ", response unconfirmed");
    auto fields = response(reply.body, type, p);
    if (type != "uc" && fields.count("g") &&
        ecm_config::lower(fields.at("g")) != ecm_config::lower(p.at("g")))
        throw Uncertain("PrimeNet reply refers to another computer");
    return fields;
}

Simulator::Simulator(const Config &c) : config(c) {
    auto read = [&](const char *name) {
        auto file = c.dir / name;
        return fs::exists(file) ? parse(ecm_io::read_file(file)) : object();
    };
    scenario = read("mock.json");
    remote = read("server.json");
    require(remote.type == 'o' && scenario.type == 'o', "invalid simulation state");
}

std::string assignment_key(const Fields &a) {
    require(a.count("k") && hex(a.at("k"), 32), "PrimeNet returned a missing or invalid AID");
    return a.count("w") && a.at("w") == "150" ? ecm_prpcf::upper(a.at("k")) : a.at("k");
}

AssignmentKind assignment_kind(const Fields &a) {
    require(a.count("w") != 0, "assignment missing field w");
    const bool cofactor = a.count("kf") && !a.at("kf").empty();
    if (a.at("w") == "5")
        return {WorkFamily::Ecm, cofactor, false};
    require(a.at("w") == "150", "unsupported PrimeNet work type");
    if (!a.count("dc") || a.at("dc") == "0")
        return {WorkFamily::Prp, cofactor, false};
    require(a.at("dc").empty() || a.at("dc") == "1", "invalid PRP double-check flag");
    return {WorkFamily::Prp, cofactor, true};
}

std::string assignment_line(const Fields &a, const std::string &key, AssignmentKind kind) {
    const auto get = [&](const std::string &name, std::string fallback = {}) {
        auto it = a.find(name);
        if (it != a.end())
            return it->second;
        require(!fallback.empty(), "assignment missing field " + name);
        return fallback;
    };
    require(get("A") == "1" && get("b") == "2" && get("c") == "-1", "invalid Mersenne assignment");
    auto n = get("n");
    require(integer(n, "assignment exponent") <= 2147483647, "invalid assignment exponent");
    auto target = key + ",1,2," + n + ",-1,";
    std::string known;
    if (a.count("kf") && !a.at("kf").empty()) {
        auto &factors = a.at("kf");
        require(factors.find_first_not_of("0123456789,") == factors.npos && factors.front() != ',' &&
                    factors.back() != ',' && factors.find(",,") == factors.npos,
                "invalid assignment factors");
        known = ",\"" + factors + "\"";
    }
    if (kind.family == WorkFamily::Prp) {
        auto sf = get("sf", "0"), saved = get("saved", "0");
        for (auto &value : {sf, saved})
            require(!value.empty() && value.find_first_not_of("0123456789.") == value.npos,
                    "invalid PRP sieve parameters");
        const std::string residue = kind.cofactor ? "5" : "1";
        require(get("base", "3") == "3" && get("rt", residue) == residue,
                "unsupported PRP base or residue type");
        return (kind.double_check ? "PRPDC=" : "PRP=") + target + sf + "," + saved + ",3," + residue + known;
    }
    require(kind.family == WorkFamily::Ecm, "unsupported PrimeNet assignment format");
    auto b1 = get("B1"), b2 = get("B2", "0"), curves = get("CR");
    integer(b1, "B1");
    integer(b2, "B2", true);
    require(integer(curves, "CR") <= UINT32_MAX, "invalid ECM curves");
    return "ECM2=" + target + b1 + "," + b2 + "," + curves + known;
}

static Fields assignment(const std::string &line) {
    if (ecm_prpcf::is_assignment(line)) {
        ecm_prpcf::Assignment a;
        std::string error;
        if (!ecm_prpcf::parse_assignment(line, a, error))
            throw std::runtime_error("mock assignment: " + error);
        require(hex(a.aid, 32) && a.b1.empty() && a.b2.empty(),
                "PRP requires an AID without a local P-1 prefix");
        Fields f = {{"w", "150"},
                    {"k", a.aid},
                    {"A", "1"},
                    {"b", "2"},
                    {"n", std::to_string(a.p)},
                    {"c", "-1"},
                    {"sf", a.sieve_depth.empty() ? "0" : a.sieve_depth},
                    {"saved", a.tests_saved.empty() ? "0" : a.tests_saved},
                    {"base", std::to_string(a.base)},
                    {"rt", std::to_string(a.residue_type)}};
        if (a.dc)
            f["dc"] = "1";
        for (const auto &factor : a.factors) {
            if (!f["kf"].empty())
                f["kf"] += ',';
            f["kf"] += factor;
        }
        return f;
    }
    Ecm2Task t;
    std::string err;
    if (!ecm_parse_ecm2_line(line, t, err))
        throw std::runtime_error("mock assignment: " + err);
    require(hex(t.aid, 32) && t.has_curves && t.B1 >= 1 && t.B1 <= 9007199254740991. &&
                std::floor(t.B1) == t.B1,
            "mock assignment requires AID, integral B1 and CR");
    Fields f = {{"w", "5"},
                {"k", t.aid},
                {"A", t.k},
                {"b", t.b},
                {"c", t.c},
                {"n", std::to_string(t.n)},
                {"CR", std::to_string(t.curves_to_run)},
                {"B1", std::to_string(uint64_t(t.B1))},
                {"B2", t.b2_text}};
    for (auto &factor : t.factors) {
        if (!f["kf"].empty())
            f["kf"] += ',';
        f["kf"] += factor;
    }
    return f;
}

Fields Simulator::handle(const Fields &p) {
    const auto &type = p.at("t");
    if (type == "uc")
        return {{"g", p.at("g")}, {"u", p.at("u")}, {"cn", p.at("cn")}};
    if (type == "po") {
        if (!p.count("c") || !p.count("nw") || !p.count("w"))
            throw Denied(7);
        remote.set("worker_count", str(p.at("nw")));
        field(remote, "preferences").set(p.at("c"), str(p.at("w")));
        return {};
    }
    if (type == "ps")
        return {};
    if (type == "ga") {
        auto &issued = field(remote, "issued");
        if (p.count("a")) {
            size_t i = 0;
            for (const auto &[key, v] : issued.members)
                if (!v.has("closed") && v.get("cpu").text() == p.at("c") && std::to_string(++i) == p.at("a"))
                    return assignment(v.get("line").text());
            if (p.at("a") == "0")
                return {{"a", std::to_string(i)}};
            throw Denied(40);
        }
        const auto &preference = work_preference(std::stoi(remote.get("preferences").get(p.at("c")).text(
            std::to_string(Options{}.work_preference))));
        // Model a server that favours an exact match but can return a
        // fallback. The client applies its guard after the AID is issued.
        int best = 0;
        Fields selected;
        std::string selected_line;
        for (auto &item : scenario.get("assignments").items) {
            if (item.has("worker") && count(item, "worker") != 1 + std::stoul(p.at("c")))
                continue;
            auto line = item.text(item.get("line").text());
            auto f = assignment(line);
            if (issued.has(f["k"]))
                continue;
            auto n = std::stoul(f["n"]);
            if ((p.count("min") && n < std::stoul(p.at("min"))) ||
                (p.count("max") && n > std::stoul(p.at("max"))))
                continue;
            const auto kind = assignment_kind(f);
            const int score = preference.accepts(kind, "strict") ? 3 : preference.accepts(kind, "normal") ? 2 : 1;
            if (score > best) {
                selected = std::move(f);
                selected_line = std::move(line);
                best = score;
                if (best == 3)
                    break;
            }
        }
        if (!best)
            throw Denied(40);
        auto v = object();
        v.set("cpu", str(p.at("c")));
        v.set("line", str(selected_line));
        issued.set(selected.at("k"), std::move(v));
        return selected;
    }
    if (type == "ar" || type == "au" || type == "ap") {
        const auto &key = p.at("k");
        auto &issued = field(remote, "issued");
        if (type == "ar" && remote.get("received").has(id(p.at("m"))))
            throw Denied(47);
        if (issued.has(key)) {
            if (issued.get(key).has("closed"))
                throw Denied(43);
            if (type == "ap")
                field(issued, key).set("cpu", str(p.at("c")));
            if (type == "au" || (type == "ar" && p.at("d") == "1"))
                field(issued, key).set("closed", num(1));
        } else if (type != "ar")
            throw Denied(43);
        if (type == "ar")
            field(remote, "received").set(id(p.at("m")), num(1));
        return {};
    }
    throw Denied(5);
}

Fields Simulator::send(Fields p) {
    if (offline())
        throw Failure("simulated offline");
    p["px"] = "GIMPS";
    p["v"] = "0.95";
    auto type = p.at("t");
    Json trace = object();
    for (const auto &[k, v] : p)
        trace.set(k, str(v));
    trace.set("query", str(encode(p)));
    ecm_io::append_durable_line(config.dir / "requests.jsonl", trace.dump());
    auto code = count(scenario.get("errors"), type);
    Fields reply;
    if (!code)
        try {
            reply = handle(p);
        } catch (const Denied &e) {
            code = e.code;
        }
    save(config.dir / "server.json", remote);
    if (scenario.get("drop_after").text() == type)
        throw Uncertain("simulated reply lost after " + type);
    auto data =
        "pnErrorResult=" + std::to_string(code) + "\npnErrorDetail=" + (code ? "ERROR" : "SUCCESS") + "\n";
    for (const auto &[k, v] : reply)
        data += k + "=" + v + "\n";
    return response(data + "==END==\n");
}
} // namespace primenet
