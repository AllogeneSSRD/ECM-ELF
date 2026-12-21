// SPDX-License-Identifier: GPL-3.0-only
#include "prpcf.h"
#include "cache.h"
#include "ecm/platform/logging.h"
#include "ecm/stage1/ntt_length.h"
#include "io/json.h"
#include "../../../third_party/prpll/src/MD5.h"
#include <charconv>
#include <iostream>
#include <set>

namespace ecm_prpcf {
namespace {
unsigned index_number(std::string_view value) {
    unsigned index = 0;
    const auto end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, index);
    return parsed.ec == std::errc{} && parsed.ptr == end ? index : 0;
}

struct Cleanup {
    uint64_t files = 0, bytes = 0, errors = 0;
};

enum class Mode { Preview, Apply, Delivered, Standalone };

bool task_directory(const fs::path& path) {
    return fs::is_directory(fs::symlink_status(path)) &&
           fs::canonical(path) == fs::canonical(path.parent_path()) / path.filename();
}

// The writer holds the chain lease until publication. Receipt replay and
// explicit maintenance acquire it again and check the current result.
void prune(const fs::path& dir, const fs::path& out, unsigned p, Mode mode, Cleanup& stats,
           const ecm_results::json::Value* delivery = nullptr) {
    const auto id = "M" + std::to_string(p);
    const auto result = out / (id + ".json");
    if (!task_directory(dir) || (mode != Mode::Standalone && !task_directory(out)) ||
        !fs::is_regular_file(fs::symlink_status(result)))
        return;
    ecm_queue::OwnerLease chain, output;
    if (mode == Mode::Apply || mode == Mode::Delivered) {
        chain.acquire((dir / "chain").u8string(), 0);
        if (!fs::equivalent(dir, out)) output.acquire((out / "chain").u8string(), 0);
    }
    if (fs::file_size(result) > 1024 * 1024) return;
    const auto published = fs::last_write_time(result);
    const auto row = ecm_results::json::parse(ecm_io::read_file(result));
    if (row.get("worktype").text() != "PRP-3" || row.get("exponent").text() != std::to_string(p) ||
        (row.get("status").text() != "C" && row.get("status").text() != "P") || !row.has("squarings") ||
        !row.has("cache-hit") || row.get("known-factors").type != 'a')
        return;
    const auto& proof = row.get("proof");
    const auto power = row.has("proof") ? index_number(proof.get("power").text()) : 0;
    if (row.has("proof") && (!power || power > 10 || proof.get("imported").scalar != "false")) return;
    if (delivery && (delivery->get("proof").get("md5").text() != proof.get("md5").text() ||
                     delivery->get("status").text() != row.get("status").text() ||
                     delivery->get("aid").text() != row.get("aid").text() ||
                     ecm_results::json::joined(delivery->get("known-factors")) !=
                         ecm_results::json::joined(row.get("known-factors"))))
        return;
    // An interrupted task with a different power can share this directory.
    // It needs its prefix and potentially the very same input points.
    for (const auto& entry : fs::directory_iterator(dir)) {
        const auto name = entry.path().filename().u8string();
        if (name.rfind("fold-", 0) == 0 && name.find(".level-") != name.npos) return;
        if ((name == "resume" || name == "backup" || name.rfind("X-", 0) == 0) &&
            fs::is_regular_file(entry.symlink_status()) && entry.last_write_time() > published)
            return;
    }
    const size_t n = (p + 7) / 8;
    if (!fs::is_regular_file(fs::symlink_status(dir / point_name(p)))) return;
    const auto endpoint = read_record(dir, p, point_name(p), n);
    if (endpoint.empty()) return;
    if (power) {
        const auto key = "fold-" + std::to_string(power);
        if (!fs::is_regular_file(fs::symlink_status(dir / key))) return;
        const auto data = read_record(dir, p, key, (power + 3) * n);
        const auto file = out / (id + ".proof");
        const size_t body = (power + 1) * n;
        if (data.compare(0, n, endpoint) != 0 || !fs::is_regular_file(fs::symlink_status(file)) ||
            fs::file_size(file) < body || fs::file_size(file) > body + 1024 * 1024)
            return;
        const auto contents = ecm_io::read_file(file);
        if (contents.size() < body || contents.compare(contents.size() - body, body, data, 0, body) != 0 ||
            MD5::hash(contents) != proof.get("md5").text())
            return;
    }
    // Only exact, owned record names. Never remove a whole directory,
    // the final X_p, a proof, a Cert, a lock or a file from another power.
    const auto drop = [&](const std::string& name, size_t payload) {
        const auto file = dir / name;
        if (!fs::is_regular_file(fs::symlink_status(file))) return;
        const auto prefix = cache_header(p, name);
        const auto size = fs::file_size(file);
        if (size != prefix.size() + payload + 4) return;
        if (mode == Mode::Preview || mode == Mode::Apply) {
            if (read_record(dir, p, name, payload).empty()) return;
        } else {
            // A fresh completion already checked the chain. Avoid sweeping
            // hundreds of MiB a second time just to discard those points.
            std::ifstream input(file, std::ios::binary);
            std::string actual(prefix.size(), '\0');
            if (!input.read(actual.data(), std::streamsize(actual.size())) || actual != prefix) return;
        }
        if (mode != Mode::Preview) {
            std::error_code error;
            if (!fs::remove(file, error)) {
                if (error) {
                    ++stats.errors;
                    ecm_ts_fprintf(stderr, "PRP cleanup M%u: %s: %s\n", p, name.c_str(), error.message().c_str());
                }
                return;
            }
        }
        ++stats.files;
        stats.bytes += size;
    };
    for (const auto i : points(p, power))
        if (i != p) drop(point_name(i), n);
    drop("resume", n + 8);
    drop("backup", n + 8);
}

void cleanup_result(const fs::path& dir, const fs::path& out, unsigned p,
                    const ecm_results::json::Value* delivery = nullptr) noexcept try {
    Cleanup stats;
    prune(dir, out, p, delivery ? Mode::Delivered : Mode::Standalone, stats, delivery);
    if (stats.files)
        ecm_ts_fprintf(stderr, "prp_cleanup: p=%u files=%llu bytes=%llu\n", p,
                       static_cast<unsigned long long>(stats.files), static_cast<unsigned long long>(stats.bytes));
} catch (const std::exception& e) {
    ecm_ts_fprintf(stderr, "PRP cleanup M%u skipped: %s\n", p, e.what());
}

} // namespace

void cleanup_standalone(const Options& job, const fs::path& dir) noexcept {
    if (!job.keep_points && job.import_proof.empty()) cleanup_result(dir, job.out, job.p);
}

void cleanup_delivered(const fs::path& cache, const fs::path& output, const std::string& submission) noexcept try {
    if (cache.empty() || output.empty()) return;
    const auto row = ecm_results::json::parse(submission);
    const auto p = index_number(row.get("exponent").text());
    if (p < 3 || p > ecm_stage1::pm1_ntt_max_exponent) return;
    const auto dir = cache / directory(p);
    cleanup_result(dir, output / directory(p), p, &row);
} catch (const std::exception& e) {
    ecm_ts_fprintf(stderr, "PRP cleanup skipped: %s\n", e.what());
}

int cleanup_command(int argc, char** argv, const fs::path& default_root) {
    fs::path cache, output;
    std::set<std::string> selected;
    bool apply = false;
    for (int i = 0; i < argc; ++i) {
        const std::string arg(argv[i]);
        if (arg == "--apply" && !apply) {
            apply = true;
            continue;
        }
        if (arg == "--exponent") {
            const auto p = ++i == argc ? 0 : index_number(argv[i]);
            if (p < 3 || p > ecm_stage1::pm1_ntt_max_exponent || std::to_string(p) != argv[i] ||
                !selected.insert(directory(p)).second)
                throw std::invalid_argument("expected a unique decimal exponent after --exponent");
            continue;
        }
        if ((arg != "--cache" && arg != "--out") || ++i == argc || !*argv[i] ||
            std::string_view(argv[i]).substr(0, 2) == "--")
            throw std::invalid_argument("invalid --cleanup option");
        auto& root = arg == "--cache" ? cache : output;
        if (!root.empty()) throw std::invalid_argument("duplicate --cleanup path");
        root = fs::u8path(argv[i]);
    }
    if (cache.empty()) cache = output.empty() ? default_root : output;
    if (output.empty()) output = cache;
    if (!fs::is_directory(cache) || !fs::is_directory(output))
        throw std::invalid_argument("expected an existing PRP cache and output root");
    Cleanup totals;
    for (const auto& entry : fs::directory_iterator(cache)) {
        const auto name = entry.path().filename().u8string();
        if (!selected.empty() && !selected.count(name)) continue;
        if (name.size() < 4 || name.front() != 'M' || name.substr(name.size() - 2) != "-3" ||
            !fs::is_directory(entry.symlink_status()))
            continue;
        const auto p = index_number(std::string_view(name).substr(1, name.size() - 3));
        if (p < 3 || p > ecm_stage1::pm1_ntt_max_exponent || name != directory(p)) continue;
        try {
            const auto before = totals;
            prune(entry.path(), output / name, p, apply ? Mode::Apply : Mode::Preview, totals);
            if (totals.files != before.files)
                std::cout << name << " files=" << totals.files - before.files
                          << " bytes=" << totals.bytes - before.bytes << '\n';
        } catch (const std::exception& e) {
            ++totals.errors;
            std::cerr << "Skipping " << name << ": " << e.what() << '\n';
        }
    }
    std::cout << (apply ? "Removed" : "Preview") << " files=" << totals.files << " bytes=" << totals.bytes
              << " errors=" << totals.errors << '\n';
    return totals.errors ? 1 : 0;
}

} // namespace ecm_prpcf
