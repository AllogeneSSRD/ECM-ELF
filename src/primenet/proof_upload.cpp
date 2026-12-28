#include "client.h"
#include "../../third_party/prpll/src/MD5.h"
#include <algorithm>
#include <fstream>

namespace primenet {
namespace {
struct ProofError : Failure {
    std::string state;
    explicit ProofError(const char *message, const char *status = "retry")
        : Failure(message), state(status) {}
};
struct Verified {
    fs::path path;
    fs::file_time_type stamp;
    std::ifstream stream;
    uint64_t size;
    int worker;
    bool unchanged() const {
        std::error_code ec;
        return fs::file_size(path, ec) == size && !ec && fs::last_write_time(path, ec) == stamp && !ec;
    }
};

// Derive both the location and expected header locally. No path from the
// result, proof header, or server is ever interpreted as a file to open.
Verified verify(const Config &c, const Json &record, const std::function<void()> &check) {
    const auto &proof = record.get("proof");
    const auto row = parse(record.get("payload").text());
    const auto &meta = row.get("proof");
    const auto p = count(row, "exponent"), power = count(meta, "power");
    const auto id = "M" + std::to_string(p);
    if (p < 3 || p > INT32_MAX || !power || power > 10 || meta.get("version").text("2") != "2" ||
        meta.get("hashsize").text("64") != "64")
        throw ProofError("unsupported proof metadata", "review");
    auto header = "PRP PROOF\nVERSION=2\nHASHSIZE=64\nPOWER=" + std::to_string(power) + "\nNUMBER=" + id;
    for (const auto &f : row.get("known-factors").items)
        header += "/" + f.text();
    header += "\n";
    const uint64_t size = header.size() + (power + 1) * ((p + 7) / 8);
    bool found = false;
    std::set<fs::path> seen;
    // A PRP may have moved and finished while offline. The journal's worker
    // is a hint, but the submission file and the full proof must both match.
    const auto source = proof.get("source").text();
    const auto preferred = count(proof, "worker");
    std::vector<const Worker *> candidates;
    for (const auto &w : c.workers) {
        if (w.submission != source)
            continue;
        if (w.number == preferred)
            candidates.insert(candidates.begin(), &w);
        else
            candidates.push_back(&w);
    }
    for (const auto *candidate : candidates) {
        const auto &w = *candidate;
        const auto path = w.prp_output / (id + "-3") / (id + ".proof");
        if (!seen.insert(path).second)
            continue;
        std::error_code ec;
        if (!fs::is_regular_file(path, ec) || ec)
            continue;
        found = true;
        if (fs::is_symlink(path, ec) || ec || fs::is_symlink(path.parent_path(), ec) || ec ||
            fs::file_size(path, ec) != size || ec)
            continue;
        Verified file{path, fs::last_write_time(path, ec), std::ifstream(path, std::ios::binary), size,
                      w.number};
        if (ec || !file.stream)
            continue;
        MD5Hash md5;
        std::string buf(1024 * 1024, '\0');
        uint64_t pos = 0;
        while (pos < size) {
            check();
            const auto n = unsigned(std::min<uint64_t>(size - pos, buf.size()));
            if (!file.stream.read(buf.data(), n) || (!pos && buf.compare(0, header.size(), header)))
                break;
            md5.update(buf.data(), n);
            pos += n;
        }
        if (pos == size && std::move(md5).finish() == proof.get("md5").text() && file.unchanged())
            return file;
    }
    if (found)
        throw ProofError("proof header, size or MD5 mismatch", "review");
    throw ProofError("proof file unavailable in configured PRPCF output", "missing");
}

HttpRequest endpoint(const std::string &url) {
    // Some upload tickets still advertise HTTP. Always connect using TLS,
    // only to the service domain, and never follow redirects.
    const auto off = url.rfind("https://", 0) == 0 ? 8u : url.rfind("http://", 0) == 0 ? 7u : 0u;
    const auto slash = url.find('/', off);
    const auto host = ecm_config::lower(url.substr(off, slash - off));
    const std::string suffix = ".mersenne.org";
    if (!off || slash == url.npos || host.empty() || host.size() > 253 || url.size() > 8192 ||
        host.front() == '.' || host.find("..") != host.npos ||
        host.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789.-") != host.npos ||
        (host != "mersenne.org" && (host.size() <= suffix.size() ||
                                    host.compare(host.size() - suffix.size(), suffix.size(), suffix))) ||
        std::any_of(url.begin(), url.end(),
                    [](unsigned char ch) { return ch <= 32 || ch >= 127 || ch == '#' || ch == '\\'; }))
        throw ProofError("invalid proof upload URL");
    auto path = url.substr(slash);
    path += path.find('?') == path.npos ? "?" : "&";
    return {host, path, {}, {}};
}
struct Need {
    uint64_t start, end, received;
};
Need needed(const Json &v, uint64_t size, uint64_t floor) {
    const auto &need = v.get("need");
    if (need.type != 'o' || need.members.empty())
        throw ProofError("missing proof ranges");
    std::map<uint64_t, uint64_t> ranges;
    try {
        for (const auto &[key, value] : need.members) {
            const auto first = integer(key, "proof start", true),
                       last = integer(value.text(), "proof end", true);
            if (first > last || last >= size || !ranges.emplace(first, last).second)
                throw ProofError("invalid proof range");
        }
    } catch (const std::exception &) {
        throw ProofError("invalid proof range");
    }
    uint64_t have = size;
    for (auto [first, last] : ranges) {
        if (first < floor)
            throw ProofError("overlapping or stalled proof ranges");
        have -= last - first + 1;
        floor = last + 1;
    }
    return {ranges.begin()->first, ranges.begin()->second, have};
}

Json exchange(const HttpRequest &request, bool init) {
    HttpReply reply{};
    try {
        reply = https_request(request);
    } catch (const std::exception &) {
        throw ProofError("proof transfer interrupted");
    }
    if (reply.status != 200 && !(init && reply.status == 409))
        throw ProofError("proof HTTP request failed");
    Json result;
    try {
        result = parse(reply.body);
    } catch (const std::exception &) {
        throw ProofError("invalid proof response");
    }
    if (result.type != 'o')
        throw ProofError("invalid proof response");
    if (init && result.get("error_status").text() == "409" && !result.has("need"))
        return {}; // already uploaded, as confirmed by the file-specific handshake
    if (reply.status != 200 || result.has("error_status"))
        throw ProofError("proof service rejected request");
    if (result.has("FileUploaded")) {
        const auto &done = result.get("FileUploaded");
        const auto value = ecm_config::lower(trim(done.text()));
        if (result.has("need") ||
            (done.dump() != "true" && value != "1" && value != "true"))
            throw ProofError("ambiguous proof receipt");
        return {};
    }
    return result;
}

HttpRequest chunk(const HttpRequest &target, Verified &file, const std::string &digest, uint64_t offset,
                  unsigned n) {
    std::string data(n, '\0');
    file.stream.seekg(std::streamoff(offset));
    if (!file.stream.read(data.data(), n) || !file.unchanged())
        throw ProofError("proof changed during transfer", "review");
    const auto hash = MD5::hash(data);
    HttpRequest request = target;
    request.path += encode({{"FileMD5", digest},
                            {"DataOffset", std::to_string(offset)},
                            {"DataSize", std::to_string(n)},
                            {"DataMD5", hash}});
    const auto boundary = "ECM-ELF-" + hash;
    request.content_type = "multipart/form-data; boundary=" + boundary;
    request.body = "--" + boundary + "\r\nContent-Disposition: form-data; name=\"Data\"\r\n\r\n";
    request.body += data;
    request.body += "\r\n--" + boundary + "--\r\n";
    return request;
}

bool enabled(const Config &c) {
    return c.options.auto_upload && c.options.auto_upload_proofs && c.types.count("PRP");
}
} // namespace

void queue_proof(const Config &c, const Json &jobs, Json &receipt, const Result &r) {
    if (!enabled(c) || r.kind != "PRP" || !r.params.count("ph") || r.params.at("base") != "3" ||
        !parse(r.raw).has("exponent"))
        return;
    auto proof = object();
    proof.set("state", str("queued"));
    proof.set("exponent", num(integer(r.params.at("n"), "proof exponent")));
    proof.set("md5", str(ecm_config::lower(r.params.at("ph"))));
    proof.set("source", str(r.submission));
    if (jobs.has(r.aid))
        proof.set("worker", jobs.get(r.aid).get("worker"));
    receipt.set("proof", std::move(proof));
}

Json proof_status(const Json &state) {
    auto rows = array();
    for (const auto &[key, r] : state.get("outbox").members) {
        if (r.get("state").text() != "accepted" || !r.has("proof"))
            continue;
        const auto &p = r.get("proof");
        auto info = object();
        for (auto name :
             {"exponent", "worker", "state", "bytes", "received", "attempts", "retry_at", "error", "when"})
            if (p.has(name))
                info.set(name, p.get(name));
        rows.items.push_back(std::move(info));
    }
    return rows;
}

bool upload_proofs(const Config &c, Json &state, uint64_t now, bool retry, const std::function<void()> &check,
                   const std::function<void()> &persist) {
    if (!enabled(c)) {
        if (retry)
            throw Failure("proof upload requires auto_upload, auto_upload_proofs and PRP");
        return false;
    }
    // End a busy sync between chunks so the next ap/ga is never starved.
    unsigned budget = 8;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(45);
    bool exchanged = false;
    std::set<std::string> completed, attempted;
    auto &activity = field(state, "activity");
    auto &outbox = field(state, "outbox");
    auto identity = [](const Json &p) { return p.get("exponent").text() + "/" + p.get("md5").text(); };
    for (const auto &[key, r] : outbox.members)
        if (r.get("state").text() == "accepted" && r.get("proof").get("state").text() == "uploaded")
            completed.insert(identity(r.get("proof")));
    for (auto &[key, r] : outbox.members) {
        if (!budget || std::chrono::steady_clock::now() >= deadline)
            break;
        if (r.get("state").text() != "accepted" || !r.has("proof"))
            continue;
        auto &p = field(r, "proof");
        if (p.get("state").text() == "uploaded" || (!retry && now < count(p, "retry_at")))
            continue;
        const auto id = identity(p);
        if (!completed.count(id) && !attempted.insert(id).second)
            continue;
        try {
            check();
            if (!completed.count(id)) {
                auto file = verify(c, r, check);
                p.set("worker", num(file.worker));
                p.set("bytes", num(file.size));
                if (c.live()) {
                    const auto hash = p.get("md5").text();
                    const auto path = "/proof_upload/?" + encode({{"UserID", c.login_id()},
                                                                  {"Exponent", p.get("exponent").text()},
                                                                  {"FileSize", std::to_string(file.size)},
                                                                  {"FileMD5", hash}});
                    check();
                    auto response = exchange({"www.mersenne.org", path, {}, {}}, true);
                    activity.set("last_contact_utc", str(utc(ecm_results::utc_timestamp())));
                    exchanged = true;
                    if (response.type == 'o') {
                        auto target = endpoint(response.get("URLToUse").text());
                        uint64_t floor = 0;
                        while (response.type == 'o') {
                            const auto range = needed(response, file.size, floor);
                            if (range.received > count(p, "received"))
                                p.set("attempts", num(0));
                            p.set("received", num(range.received));
                            p.set("state", str("queued"));
                            p.set("error", str(""));
                            p.set("retry_at", num(0));
                            persist();
                            if (!budget || (floor && std::chrono::steady_clock::now() >= deadline))
                                return exchanged;
                            const auto n = unsigned(std::min<uint64_t>(
                                range.end - range.start + 1, c.options.proof_chunk_mib * 1048576ull));
                            auto request = chunk(target, file, hash, range.start, n);
                            check();
                            --budget;
                            response = exchange(request, false);
                            activity.set("last_contact_utc", str(utc(ecm_results::utc_timestamp())));
                            floor = range.start + n;
                        }
                    }
                } else
                    exchanged = true; // file-checked, offline simulator receipt
                activity.set("last_proof_upload_utc", str(utc(ecm_results::utc_timestamp())));
                activity.set("proof_uploads", num(count(activity, "proof_uploads") + 1));
                completed.insert(id);
                log_proof(c, p, true);
            }
            p.set("received", num(count(p, "bytes")));
            p.set("state", str("uploaded"));
            p.set("when", num(now));
            p.set("error", str(""));
            p.set("retry_at", num(0));
        } catch (const ProofError &e) {
            const auto attempts = count(p, "attempts") + 1;
            p.set("attempts", num(attempts));
            p.set("state", str(e.state));
            p.set("error", str(e.what()));
            p.set("retry_at",
                  num(now + std::min<uint64_t>(3600, 60ull << std::min<uint64_t>(6, attempts - 1))));
            log_proof(c, p, false);
        }
        persist();
    }
    return exchanged;
}
} // namespace primenet
