#include "stage1_checkpoint.h"
#include "io/files.h"
#include "io/exclusive_lease.h"
#include "binary.h"
#include "common/stage1/sigma.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <atomic>
#include <csignal>
#include <filesystem>
#include <mutex>
#include <system_error>
#include <unordered_set>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <iterator>
#include <iostream>
#include <utility>
#include <memory>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

// One immutable task header and a sequence of atomic sets of curve replacements.
// Only a physically incomplete final append may be ignored. A complete frame
// with a bad checksum or commit marker invalidates the entire candidate.
namespace ecm_stage1_checkpoint::journal {
using namespace ecm_io::binary;
constexpr std::string_view transaction = "TXN3", commit = "END3";
constexpr size_t header_bytes = 28, trailer_bytes = 12, record_bytes = 24;

struct Image {
    std::string identity;
    std::vector<std::string> records;
    std::vector<uint64_t> sigmas;
    uint64_t seed = 0;
    uint32_t generator = 0;
    bool binary = false, torn_tail = false;
    uint64_t revision = 0;
};

inline void header(std::string& out, std::string_view identity, uint32_t count,
                   uint32_t generator, uint64_t seed) {
    out.append(journal_magic);
    u32(out, 3);
    u32(out, count);
    u64(out, identity.size());
    u32(out, generator);
    u64(out, seed);
    out.append(identity);
    u32(out, crc32c(out));
}

inline void frame(std::string& out, uint64_t revision, const std::vector<uint64_t>& sigmas,
                  const std::vector<std::string>& records, const std::vector<uint32_t>* changes) {
    const auto count = uint32_t(changes ? changes->size() : records.size());
    const auto index = [&](uint32_t j) { return changes ? (*changes)[j] : j; };
    uint64_t size = record_bytes * uint64_t(count);
    for (uint32_t j = 0; j < count; ++j) size += records[index(j)].size();
    if (size > out.max_size() - out.size() - header_bytes - trailer_bytes)
        throw std::length_error("Stage1 transaction too large");
    out.reserve(out.size() + header_bytes + size + trailer_bytes);
    const auto from = out.size();
    out.append(transaction);
    u64(out, revision);
    u32(out, count);
    u64(out, size);
    u32(out, crc32c(std::string_view(out).substr(from)));
    for (uint32_t j = 0; j < count; ++j) {
        const auto i = index(j);
        const auto at = out.size();
        u32(out, i);
        u64(out, sigmas[i]);
        u64(out, records[i].size());
        out += records[i];
        u32(out, crc32c(std::string_view(out).substr(at)));
    }
    u64(out, revision);
    out.append(commit);
}

inline bool decode(std::string_view bytes, Image& image) {
    Reader in(bytes);
    if (in.take(8) != journal_magic || in.u32() != 3) return false;
    const auto count = in.u32();
    const auto length = in.u64();
    image.generator = in.u32();
    image.seed = in.u64();
    image.identity = in.take(length);
    const auto checksum = crc32c(bytes.substr(0, in.at));
    if (in.u32() != checksum || !count || count > in.left() / record_bytes ||
        image.generator > 4 || (image.generator == 0) != (image.seed == 0)) return false;
    image.binary = true;
    image.records.resize(count);
    image.sigmas.resize(count);
    while (in.left()) {
        const auto start = in.at;
        const auto tag = bytes.substr(start, transaction.size());
        if (tag != transaction.substr(0, tag.size())) return false;
        if (in.left() < header_bytes) {
            image.torn_tail = true;
            break;
        }
        in.take(4);
        const auto revision = in.u64();
        const auto n = in.u32();
        const auto size = in.u64();
        if (in.u32() != crc32c(bytes.substr(start, header_bytes - 4)) ||
            revision != image.revision + 1 || !n || n > count ||
            (revision == 1 && n != count) || size < uint64_t(n) * record_bytes) return false;
        if (in.left() < trailer_bytes || size > in.left() - trailer_bytes) {
            image.torn_tail = true;
            break;
        }
        Reader data(in.take(size));
        if (in.u64() != revision || in.take(4) != commit) return false;
        uint32_t previous = 0;
        for (uint32_t j = 0; j < n; ++j) {
            const auto at = data.at;
            const auto i = data.u32();
            const auto sigma = data.u64();
            const auto payload = data.take(data.u64());
            const auto sum = crc32c(data.data.substr(at, data.at - at));
            if (data.u32() != sum || i >= count || (j && previous >= i) ||
                (image.sigmas[i] && image.sigmas[i] != sigma)) return false;
            image.records[i] = payload;
            image.sigmas[i] = sigma;
            previous = i;
        }
        if (data.left()) return false;
        image.revision = revision;
    }
    const uint32_t offset = image.generator >= 3 ? 1 : 0;
    const auto mode = image.generator - 2 * offset;
    if (count <= offset || (mode == 1 && image.seed > UINT64_MAX - (count - offset - 1))) return false;
    if (mode == 2 && (image.seed < 6 || image.seed >= (uint64_t{1} << 53))) return false;
    for (uint32_t i = offset; i < count && mode; ++i) {
        const auto expected = mode == 1 ? image.seed + (i - offset) :
            ecm_stage1::edwards_curve_sigma(image.seed, i - offset);
        if ((offset || image.sigmas[i]) && image.sigmas[i] != expected) return false;
    }
    if (offset) {
        // Present the established task codec to its offline validator.
        // The disk representation stores every allocated lane separately.
        Reader descriptor(image.records.front());
        if (image.sigmas[0] || descriptor.take(10) != (mode == 2 ? "NTT-TASK-3" : "NTT-TASK-2") ||
            descriptor.u64() != image.seed) return false;
        descriptor.u32();
        const auto active = descriptor.u32();
        descriptor.u32();
        const auto completed = descriptor.u32();
        const auto native_size = descriptor.u64();
        if (uint64_t(completed) + active >= count || native_size != descriptor.left()) return false;
        for (uint32_t i = 1; i < count; ++i) {
            if (image.records[i].empty() != (i > completed)) return false;
            image.records.front() += image.records[i];
        }
        image.records.resize(1);
        image.sigmas.resize(1);
    }
    return image.revision != 0;
}
} // namespace ecm_stage1_checkpoint::journal

namespace {
constexpr char record_prefix[] = "ecm-batch-record:";

using DecodedBatch = ecm_stage1_checkpoint::journal::Image;
enum class Decode { Valid, Corrupt, Incompatible };

bool sync_checkpoint_file(const std::filesystem::path& path) {
#ifdef _WIN32
    const auto file = CreateFileW(path.c_str(), GENERIC_WRITE,
                                  FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                  nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE)
        return false;
    const bool synced = FlushFileBuffers(file) != 0;
    CloseHandle(file);
#else
    const int file = ::open(path.c_str(), O_RDWR);
    if (file < 0)
        return false;
    const bool synced = ::fsync(file) == 0;
    ::close(file);
#endif
    return synced;
}

Decode decode_batch(const std::string& bytes, const std::string& identity, uint32_t curves,
                    const std::vector<std::string>& compatible_identities, DecodedBatch& decoded,
                    const std::function<bool(std::string_view)>& compatible = {}, bool extend_curves = false) {
    const auto identity_matches = [&](const std::string& saved) {
        return saved == identity || std::find(compatible_identities.begin(), compatible_identities.end(),
                                              saved) != compatible_identities.end() ||
               (compatible && compatible(saved));
    };
    if (std::string_view(bytes).substr(0, 8) == ecm_stage1_checkpoint::journal_magic) {
        try {
            if (!ecm_stage1_checkpoint::journal::decode(bytes, decoded)) return Decode::Corrupt;
        } catch (const std::runtime_error&) { return Decode::Corrupt; }
        if (!identity_matches(decoded.identity)) return Decode::Incompatible;
        if (decoded.records.size() != curves) {
            if (!extend_curves || !curves || !decoded.generator)
                return Decode::Incompatible;
            // CPU lanes are seeded up front and may finish out of order. Only
            // the empty suffix after the last native record is unstarted work.
            size_t retained = decoded.records.size();
            while (retained > curves && decoded.records[retained - 1].empty())
                --retained;
            const auto effective = std::max<size_t>(curves, retained);
            if (decoded.generator == 1 && decoded.seed > UINT64_MAX - (effective - 1))
                return Decode::Incompatible;
            decoded.records.resize(effective);
            decoded.sigmas.resize(effective);
        }
        return Decode::Valid;
    }
    if (ecm_stage1_checkpoint::is_batch_v2(bytes)) {
        using namespace ecm_io::binary;
        std::vector<std::string> records;
        std::vector<uint64_t> sigmas;
        std::string saved_identity;
        uint32_t count = 0;
        try {
            if (bytes.size() < 28)
                return Decode::Corrupt;
            Reader footer(std::string_view(bytes).substr(bytes.size() - 4));
            if (footer.u32() != crc32c(std::string_view(bytes).substr(0, bytes.size() - 4)))
                return Decode::Corrupt;
            Reader in(std::string_view(bytes).substr(0, bytes.size() - 4));
            in.take(8);
            if (in.u32() != 2)
                return Decode::Corrupt;
            count = in.u32();
            saved_identity = std::string(in.take(in.u64()));
            if (count > in.left() / 24)
                return Decode::Corrupt;
            records.resize(count);
            sigmas.resize(count);
            for (uint32_t i = 0; i < count; ++i) {
                sigmas[i] = in.u64();
                const auto length = in.u64();
                const auto sum = in.u32();
                if (in.u32() != 0)
                    throw std::runtime_error("unsupported checkpoint record flags");
                auto payload = in.take(length);
                if (crc32c(payload) != sum)
                    throw std::runtime_error("checkpoint record CRC32C mismatch");
                records[i] = std::string(payload);
            }
            if (in.left())
                return Decode::Corrupt;
        } catch (const std::runtime_error&) {
            return Decode::Corrupt;
        }

        if (count != curves || !identity_matches(saved_identity))
            return Decode::Incompatible;
        decoded.identity = std::move(saved_identity);
        decoded.records = std::move(records);
        decoded.sigmas = std::move(sigmas);
        decoded.binary = true;
        return Decode::Valid;
    }
    const auto at = bytes.rfind("CHECKSUM ");
    if (at == bytes.npos)
        return Decode::Corrupt;
    const auto body = bytes.substr(0, at);
    std::istringstream footer(bytes.substr(at + 9));
    uint64_t sum;
    std::string extra;
    if (!(footer >> sum) || (footer >> extra) ||
        sum != ecm_stage1_checksum(ECM_STAGE1_CHECKSUM_SEED, body.data(), body.size()))
        return Decode::Corrupt;
    std::istringstream in(body);
    std::string tag, saved_identity;
    uint64_t count;
    if (!std::getline(in, tag) || tag != "ECM_STAGE1_BATCH_V1" ||
        !std::getline(in, saved_identity) || !(in >> count))
        return Decode::Corrupt;
    if (count != curves || !identity_matches(saved_identity))
        return Decode::Incompatible;
    std::vector<std::string> records(curves);
    std::vector<uint64_t> sigmas(curves);
    bool valid = true;
    for (uint32_t i = 0; i < curves; ++i) {
        uint64_t size;
        if (!(in >> sigmas[i] >> size) || size > body.size() || in.get() != '\n') {
            valid = false;
            break;
        }
        records[i].resize(static_cast<size_t>(size));
        in.read(records[i].data(), static_cast<std::streamsize>(size));
        if (!in || in.get() != '\n') {
            valid = false;
            break;
        }
    }
    if (!valid || in.peek() != std::char_traits<char>::eof())
        return Decode::Corrupt;

    decoded.identity = std::move(saved_identity);
    decoded.records = std::move(records);
    decoded.sigmas = std::move(sigmas);
    decoded.binary = false;
    return Decode::Valid;
}
} // namespace

std::string ecm_stage1_backup_path(const std::string& path, unsigned generation) {
    const auto slash = path.find_last_of("/\\");
    const auto dot = path.find_last_of('.');
    const auto at =
        dot != std::string::npos && (slash == std::string::npos || dot > slash) ? dot : path.size();
    return path.substr(0, at) + ".bak" + (generation == 1 ? "" : std::to_string(generation)) +
           path.substr(at);
}

std::string ecm_stage1_checkpoint_temp_path(const std::string& path) {
    return path + ".new";
}

uint64_t ecm_stage1_checksum(uint64_t sum, const void* data, size_t size) {
    const auto* p = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < size; ++i) {
        sum ^= p[i];
        sum *= 1099511628211ull;
    }
    return sum;
}

bool ecm_stage1_is_curve_record(const std::string& path) {
    return path.rfind(record_prefix, 0) == 0;
}

std::string ecm_stage1_curve_record(uint32_t curve) {
    return std::string(record_prefix) + std::to_string(curve);
}

namespace ecm_stage1_checkpoint {
std::vector<std::string> find_identity_aliases(
    const std::string& path, uint32_t curves, unsigned backups,
    const std::function<bool(std::string_view)>& compatible) {
    std::vector<std::string> aliases;
    if (path.empty() || !compatible) return aliases;
    for (unsigned generation = 0; generation <= std::min(backups, ECM_STAGE1_MAX_BACKUPS); ++generation) {
        const auto candidate = generation ? ecm_stage1_backup_path(path, generation) : path;
        std::ifstream file(candidate, std::ios::binary);
        if (!file) continue;
        const std::string bytes((std::istreambuf_iterator<char>(file)), {});
        if (file.bad()) continue;
        DecodedBatch decoded;
        if (decode_batch(bytes, "", curves, {}, decoded, compatible) == Decode::Valid &&
            std::find(aliases.begin(), aliases.end(), decoded.identity) == aliases.end())
            aliases.push_back(std::move(decoded.identity));
    }
    return aliases;
}

bool matches(const std::string& path, const std::string& identity, uint32_t curves,
             unsigned backups, const std::vector<std::string>& compatible_identities) {
    if (path.empty()) return false;
    for (unsigned generation = 0; generation <= std::min(backups, ECM_STAGE1_MAX_BACKUPS); ++generation) {
        const auto candidate = generation ? ecm_stage1_backup_path(path, generation) : path;
        std::ifstream file(candidate, std::ios::binary);
        if (!file) continue;
        const std::string bytes((std::istreambuf_iterator<char>(file)), {});
        if (file.bad()) continue;
        DecodedBatch decoded;
        const auto status = decode_batch(bytes, identity, curves, compatible_identities, decoded);
        if (status != Decode::Corrupt) return status == Decode::Valid;
    }
    return false;
}

struct Context::State {
    bool active = false;
    std::atomic<unsigned> backup_count{3};
    std::mutex bad_primary_mutex, batch_mutex;
    // Submissions can queue during a disk sync. Each submitting thread waits
    // on batch_mutex until its own transaction has either synced or rolled back.
    struct Submission {
        uint32_t index;
        std::string bytes;
        bool done = false, ok = false;
    };
    std::mutex queue_mutex;
    std::vector<Submission*> queued;
    uint64_t seed = 0, revision = 0, base_bytes = 0, file_bytes = 0;
    uint32_t generator = 0;
    bool seed_snapshot = false;
    uint32_t group_completed = 0;
    std::chrono::steady_clock::time_point snapshot_at{};
    bool write_curve(uint32_t index, const std::string& bytes);
    std::unordered_set<std::string> bad_primaries;
    std::string batch_path, batch_identity;
    std::vector<std::string> batch_compatible_identities;
    std::vector<std::string> batch_records;
    std::vector<uint64_t> batch_sigmas;
    std::unique_ptr<DecodedBatch> pending_batch;
    std::string pending_path;
    std::vector<std::string> pending_older;
    std::function<bool(const std::string&)> nested_writer;
    bool batch_fixed = false;
    uint64_t batch_requested_sigma = 0;
    bool payload_validation_pending = false;
    ecm_io::ExclusiveLease batch_lock;
    const ecm_io::ExclusiveLease* queue_owner = nullptr;
    void set_backup_limit(unsigned count);
    unsigned backup_limit();
    std::vector<std::string> candidates(const std::string& path);
    void mark_bad_primary(const std::string& path);
    bool commit(const std::string& path, const std::string& temp);
    void remove(const std::string& path);
    void set_path(const std::string& path);
    const std::string& path();
    void begin(const std::string& identity, uint32_t curves, bool fixed, uint64_t first_sigma,
               bool defer_payload_validation, const std::vector<std::string>& compatible_identities,
               bool extend_curves = false);
    bool pending();
    void validate_pending(const EcmStage1PayloadValidator& validate);
    bool saved_sigma(uint32_t curve, uint64_t& sigma);
    uint64_t sigma(uint32_t curve, uint64_t proposed);
    BlobRead read_checkpoint_blob(const std::string& path, std::string& bytes);
    bool read_blob(const std::string& path, std::string& bytes);
    bool write_blob(const std::string& path, const std::string& bytes);
    bool import_payload(const std::string& bytes, uint64_t first_sigma);
    bool import_payload(const std::string& bytes, const std::vector<uint64_t>& sigmas);
    void close(bool completed, const std::function<void()>& after_cleanup = {});
    bool flush_batch(const std::vector<uint32_t>* changes = nullptr);
    size_t record_index(const std::string& path);
    bool sigma_matches(const std::vector<uint64_t>& sigmas);
    void accept_batch(DecodedBatch& decoded, const std::string& path);
};

void Context::State::set_backup_limit(unsigned count) {
    backup_count.store(count <= ECM_STAGE1_MAX_BACKUPS ? count : ECM_STAGE1_MAX_BACKUPS,
                       std::memory_order_relaxed);
}

unsigned Context::State::backup_limit() {
    return backup_count.load(std::memory_order_relaxed);
}

std::vector<std::string> Context::State::candidates(const std::string& path) {
    std::vector<std::string> result{path};
    if (ecm_stage1_is_curve_record(path))
        return result;
    for (unsigned i = 1; i <= this->backup_limit(); ++i)
        result.push_back(ecm_stage1_backup_path(path, i));
    return result;
}

void Context::State::mark_bad_primary(const std::string& path) {
    std::lock_guard<std::mutex> lock(bad_primary_mutex);
    bad_primaries.insert(path);
}

bool Context::State::commit(const std::string& path, const std::string& temp) {
    namespace fs = std::filesystem;
    if (!sync_checkpoint_file(temp))
        return false;
    std::error_code ec;
    const unsigned limit = this->backup_limit();
    bool bad_primary = false;
    {
        std::lock_guard<std::mutex> lock(bad_primary_mutex);
        bad_primary = bad_primaries.count(path) != 0;
    }
    if (limit && !bad_primary) {
        const bool has_primary = fs::exists(path, ec);
        if (ec)
            return false;
        const auto backup = ecm_stage1_backup_path(path, 1);
        const auto backup_temp = ecm_stage1_checkpoint_temp_path(backup);
        if (has_primary) {
            // Stage the copy before moving any existing generation.
            fs::copy_file(path, backup_temp, fs::copy_options::overwrite_existing, ec);
            if (ec || !sync_checkpoint_file(backup_temp))
                return false;
        }
        for (unsigned i = limit; i > 1; --i) {
            const auto from = ecm_stage1_backup_path(path, i - 1);
            if (fs::exists(from, ec) && !ecm_replace_file(from, ecm_stage1_backup_path(path, i)))
                return false;
            if (ec)
                return false;
        }
        if (has_primary && !ecm_replace_file(backup_temp, backup))
            return false;
    }
    if (!ecm_replace_file(temp, path))
        return false;
    ecm_io::sync_publication_directory(path);
    {
        std::lock_guard<std::mutex> lock(bad_primary_mutex);
        bad_primaries.erase(path);
    }
    // A reduced limit takes effect only after the new primary is safely installed.
    for (unsigned i = limit + 1; i <= ECM_STAGE1_MAX_BACKUPS; ++i)
        fs::remove(ecm_stage1_backup_path(path, i), ec);
    return true;
}

void Context::State::remove(const std::string& path) {
    // The completed text save AND both result streams must publish first.
    if (ecm_stage1_is_curve_record(path) || (!batch_path.empty() && path == batch_path))
        return;
    {
        std::lock_guard<std::mutex> lock(bad_primary_mutex);
        bad_primaries.erase(path);
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
    std::filesystem::remove(ecm_stage1_checkpoint_temp_path(path), ec);
    std::filesystem::remove(ecm_stage1_checkpoint_temp_path(ecm_stage1_backup_path(path, 1)), ec);
    for (unsigned i = 1; i <= ECM_STAGE1_MAX_BACKUPS; ++i)
        std::filesystem::remove(ecm_stage1_backup_path(path, i), ec);
}

void Context::State::set_path(const std::string& path) {
    if (active)
        throw std::logic_error("cannot retarget an active checkpoint Context");
    batch_path = path;
}

const std::string& Context::State::path() {
    return batch_path;
}

void Context::State::begin(const std::string& identity, uint32_t curves, bool fixed,
                           uint64_t first_sigma, bool defer_payload_validation,
                           const std::vector<std::string>& compatible_identities, bool extend_curves) {
    std::lock_guard<std::mutex> lock(batch_mutex);
    if (active)
        throw std::logic_error("checkpoint Context already active");
    active = true;
    pending_batch.reset();
    pending_path.clear();
    pending_older.clear();
    payload_validation_pending = false;
    seed = fixed ? first_sigma : 0;
    generator = seed ? 1 : 0;
    revision = base_bytes = file_bytes = 0;
    seed_snapshot = false;
    group_completed = 0;
    batch_fixed = fixed;
    batch_requested_sigma = first_sigma;
    if (fixed && curves && first_sigma > UINT64_MAX - (curves - 1ull))
        throw ecm_stage1_checkpoint::Error(ecm_stage1_checkpoint::RestoreState::Incompatible,
                                           "batch sigma range overflow");
    batch_identity = identity;
    batch_compatible_identities = compatible_identities;
    batch_records.assign(curves, {});
    batch_sigmas.assign(curves, 0);
    if (batch_path.empty())
        return;
    if (queue_owner ? queue_owner->checkpoint() != batch_path : !batch_lock.try_checkpoint(std::filesystem::path(batch_path)))
        throw std::runtime_error(
            "another worker owns this batch checkpoint; use a separate checkpoint directory");
    using namespace ecm_stage1_checkpoint;
    bool existing = false, io_failure = false;
    const auto candidates = this->candidates(batch_path);
    for (size_t index = 0; index < candidates.size(); ++index) {
        const auto& candidate = candidates[index];
        std::string bytes;
        const auto read = this->read_checkpoint_blob(candidate, bytes);
        if (read == BlobRead::Missing)
            continue;
        existing = true;
        if (read == BlobRead::IoFailure) {
            io_failure = true;
            continue;
        }
        auto decoded = std::make_unique<DecodedBatch>();
        const auto result = decode_batch(bytes, identity, curves, batch_compatible_identities, *decoded, {}, extend_curves);
        if (result == Decode::Corrupt)
            continue;
        if (result == Decode::Incompatible)
            throw Error(RestoreState::Incompatible,
                        "batch checkpoint belongs to different target/parameters/curve count/CPU "
                        "algorithm; select another checkpoint directory");
        if (extend_curves && decoded->records.size() > curves) {
            batch_records.resize(decoded->records.size());
            batch_sigmas.resize(decoded->records.size());
        }
        if ((fixed && decoded->generator && (decoded->generator != 1 || decoded->seed != first_sigma)) ||
            !sigma_matches(decoded->sigmas))
            throw Error(RestoreState::Incompatible,
                        "batch checkpoint sigma differs from requested sigma");
        if (defer_payload_validation) {
            pending_batch = std::move(decoded);
            pending_path = candidate;
            payload_validation_pending = true;
            pending_older.assign(candidates.begin() + index + 1, candidates.end());
            std::cout << "Stage1 batch candidate: path=" << candidate << " curves=" << curves
                      << "; payload validation pending\n";
        } else
            accept_batch(*decoded, candidate);
        return;
    }
    if (existing)
        throw Error(io_failure ? RestoreState::IoFailure : RestoreState::Corrupt,
                    "no valid batch checkpoint generation; preserve damaged evidence and select "
                    "another checkpoint directory");
    std::cout << "Stage1 batch checkpoint: path=" << batch_path << " curves=" << curves << '\n';
}

bool Context::State::pending() {
    std::lock_guard<std::mutex> lock(batch_mutex);
    return payload_validation_pending;
}

void Context::State::validate_pending(const EcmStage1PayloadValidator& validate) {
    using namespace ecm_stage1_checkpoint;
    std::lock_guard<std::mutex> lock(batch_mutex);
    if (!payload_validation_pending)
        return;
    if (!pending_batch)
        throw Error(RestoreState::Corrupt, "checkpoint selection already failed");
    if (!validate)
        throw Error(RestoreState::Incompatible, "missing native checkpoint validator");
    // At most one outer payload generation is retained while candidates are tried.
    auto current = std::move(pending_batch);
    auto path = std::move(pending_path);
    auto older = std::move(pending_older);
    bool io_failure = false;
    for (size_t index = 0;; ++index) {
        if (current) {
            auto sigmas = current->sigmas;
            if (validate(current->records, sigmas)) {
                if (!sigma_matches(sigmas))
                    throw Error(RestoreState::Incompatible,
                                "batch checkpoint payload sigma differs from requested sigma");
                current->sigmas.swap(sigmas);
                accept_batch(*current, path);
                payload_validation_pending = false;
                return;
            }
            std::cout << "Stage1 checkpoint payload rejected: path=" << path
                      << "; trying older generation\n";
            current.reset();
        }
        if (index >= older.size())
            break;
        path = older[index];
        std::string bytes;
        const auto read = this->read_checkpoint_blob(path, bytes);
        if (read == BlobRead::IoFailure) {
            io_failure = true;
            continue;
        }
        if (read == BlobRead::Missing)
            continue;
        auto next = std::make_unique<DecodedBatch>();
        const auto parsed =
            decode_batch(bytes, batch_identity, uint32_t(batch_records.size()), batch_compatible_identities, *next);
        // Older unrelated generations cannot become another task's resume state.
        if (parsed != Decode::Valid || !sigma_matches(next->sigmas))
            continue;
        current = std::move(next);
    }
    throw Error(io_failure ? RestoreState::IoFailure : RestoreState::Corrupt,
                "no valid mathematical batch checkpoint generation");
}

bool Context::State::saved_sigma(uint32_t curve, uint64_t& sigma) {
    std::lock_guard<std::mutex> lock(batch_mutex);
    if (payload_validation_pending || curve >= batch_sigmas.size() || !batch_sigmas[curve])
        return false;
    sigma = batch_sigmas[curve];
    return true;
}

uint64_t Context::State::sigma(uint32_t curve, uint64_t proposed) {
    std::lock_guard<std::mutex> lock(batch_mutex);
    if (payload_validation_pending || batch_path.empty() || curve >= batch_sigmas.size())
        return proposed;
    if (batch_sigmas[curve])
        return batch_sigmas[curve];
    if (generator == 1) proposed = seed + curve;
    if (generator == 2) proposed = ecm_stage1::edwards_curve_sigma(seed, curve);
    batch_sigmas[curve] = proposed;
    // Every lane is seeded before arithmetic. Persist once at the end of that
    // pass; CPU codecs may additionally persist seed/state records along it.
    if (curve + 1 == batch_sigmas.size()) {
        try {
            if (!flush_batch())
                throw ecm_stage1_checkpoint::Error(ecm_stage1_checkpoint::RestoreState::IoFailure,
                                                   "cannot persist batch checkpoint sigma");
        } catch (...) {
            batch_sigmas[curve] = 0;
            throw;
        }
    }
    return proposed;
}

BlobRead Context::State::read_checkpoint_blob(const std::string& path, std::string& bytes) {
    using namespace ecm_stage1_checkpoint;
    if (ecm_stage1_is_curve_record(path)) {
        std::lock_guard<std::mutex> lock(batch_mutex);
        if (payload_validation_pending)
            throw Error(RestoreState::Incompatible, "native payload read before validation");
        bytes = batch_records.at(record_index(path));
        return bytes.empty() ? BlobRead::Missing : BlobRead::Read;
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::error_code error;
        const bool exists = std::filesystem::exists(path, error);
        bytes.clear();
        return exists || error ? BlobRead::IoFailure : BlobRead::Missing;
    }
    bytes.assign(std::istreambuf_iterator<char>(in), {});
    if (in.bad()) {
        bytes.clear();
        return BlobRead::IoFailure;
    }
    return BlobRead::Read;
}

bool Context::State::read_blob(const std::string& path, std::string& bytes) {
    return this->read_checkpoint_blob(path, bytes) == ecm_stage1_checkpoint::BlobRead::Read;
}

bool Context::State::write_curve(uint32_t index, const std::string& bytes) {
    Submission request{index, bytes};
    {
        std::lock_guard<std::mutex> lock(queue_mutex);
        queued.push_back(&request);
    }
    std::lock_guard<std::mutex> lock(batch_mutex);
    if (request.done) return request.ok;
    std::vector<Submission*> group;
    {
        std::lock_guard<std::mutex> qlock(queue_mutex);
        group.swap(queued);
    }
    for (auto* entry : group) entry->done = true;
    if (payload_validation_pending || batch_path.empty()) return false;
    std::vector<uint32_t> changed;
    changed.reserve(group.size());
    for (auto* entry : group) {
        if (entry->index >= batch_records.size()) return false;
        changed.push_back(entry->index);
    }
    std::sort(changed.begin(), changed.end());
    changed.erase(std::unique(changed.begin(), changed.end()), changed.end());
    for (auto* entry : group) entry->bytes.swap(batch_records[entry->index]);
    bool ok = false;
    try {
        ok = flush_batch(&changed);
    } catch (...) {
        for (auto it = group.rbegin(); it != group.rend(); ++it)
            (*it)->bytes.swap(batch_records[(*it)->index]);
        throw;
    }
    if (!ok) {
        for (auto it = group.rbegin(); it != group.rend(); ++it)
            (*it)->bytes.swap(batch_records[(*it)->index]);
    }
    for (auto* entry : group) entry->ok = ok;
    return ok;
}

bool Context::State::write_blob(const std::string& path, const std::string& bytes) {
    if (ecm_stage1_is_curve_record(path))
        return write_curve(uint32_t(record_index(path)), bytes);
    const auto temp = ecm_stage1_checkpoint_temp_path(path);
    std::ofstream out(temp, std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    out.close();
    return bool(out) && this->commit(path, temp);
}

bool Context::State::import_payload(const std::string& bytes, uint64_t first_sigma) {
    if (first_sigma > UINT64_MAX - (batch_sigmas.empty() ? 0 : batch_sigmas.size() - 1))
        throw std::runtime_error("legacy checkpoint sigma range overflow");
    std::vector<uint64_t> sigmas(batch_sigmas.size());
    for (size_t i = 0; i < sigmas.size(); ++i)
        sigmas[i] = first_sigma + i;
    return this->import_payload(bytes, sigmas);
}

bool Context::State::import_payload(const std::string& bytes, const std::vector<uint64_t>& sigmas) {
    std::lock_guard<std::mutex> lock(batch_mutex);
    if (payload_validation_pending || batch_path.empty() || batch_records.empty() ||
        bytes.empty() || sigmas.size() != batch_sigmas.size())
        return false;
    for (const auto& record : batch_records)
        if (!record.empty())
            return false;
    auto staged_sigmas = sigmas;
    std::string staged(bytes);
    batch_sigmas.swap(staged_sigmas);
    batch_records[0].swap(staged);
    try {
        if (!flush_batch())
            throw ecm_stage1_checkpoint::Error(ecm_stage1_checkpoint::RestoreState::IoFailure,
                                               "cannot import legacy GPU checkpoint");
    } catch (...) {
        batch_sigmas.swap(staged_sigmas);
        batch_records[0].swap(staged);
        throw;
    }
    return true;
}

void Context::State::close(bool completed, const std::function<void()>& after_cleanup) {
    active = false;
    pending_batch.reset();
    pending_path.clear();
    pending_older.clear();
    payload_validation_pending = false;
    const auto path = std::move(batch_path);
    batch_path.clear();
    batch_identity.clear();
    batch_compatible_identities.clear();
    batch_records.clear();
    batch_sigmas.clear();
    if (completed && !path.empty() && !nested_writer)
        this->remove(path);
    if (completed && after_cleanup)
        after_cleanup();
    nested_writer = {};
    queue_owner = nullptr;
    batch_lock.release();
}

bool Context::State::flush_batch(const std::vector<uint32_t>* changes) {
    if (nested_writer) return nested_writer(batch_records.front());
    const auto now = std::chrono::steady_clock::now();
    // A physical backup is a complete previous generation, not a delta.
    // Compact after a doubling of the journal, a minute of activity, or
    // when replacing at least half the batch. Keep one early seed backup.
    const bool append = changes && revision && changes->size() * 2 < batch_records.size() &&
        !seed_snapshot &&
        file_bytes - base_bytes < (std::max)(base_bytes, uint64_t{1} << 20) &&
        now - snapshot_at < std::chrono::minutes(1);
    std::string body;
    if (append) {
        journal::frame(body, revision + 1, batch_sigmas, batch_records, changes);
        std::error_code ec;
        if (std::filesystem::file_size(batch_path, ec) != file_bytes || ec) return false;
        std::ofstream file(batch_path, std::ios::binary | std::ios::app);
        if (!file) return false;
        file.write(body.data(), static_cast<std::streamsize>(body.size()));
        file.close();
        if (!file || !sync_checkpoint_file(batch_path)) {
            std::filesystem::resize_file(batch_path, file_bytes, ec);
            if (ec || !sync_checkpoint_file(batch_path)) {
                revision = 0;
                mark_bad_primary(batch_path);
            }
            return false;
        }
        ++revision;
        file_bytes += body.size();
        return true;
    }
    journal::header(body, batch_identity, uint32_t(batch_records.size()), generator, seed);
    journal::frame(body, 1, batch_sigmas, batch_records, nullptr);
    const auto temp = ecm_stage1_checkpoint_temp_path(batch_path);
    std::ofstream file(temp, std::ios::binary | std::ios::trunc);
    file.write(body.data(), static_cast<std::streamsize>(body.size()));
    file.close();
    if (!file || !commit(batch_path, temp)) return false;
    revision = 1;
    base_bytes = file_bytes = body.size();
    snapshot_at = now;
    seed_snapshot = !changes && backup_limit();
    return true;
}

size_t Context::State::record_index(const std::string& path) {
    const auto text = path.substr(sizeof(record_prefix) - 1);
    size_t used = 0;
    const auto index = std::stoull(text, &used);
    if (used != text.size() || index >= batch_records.size())
        throw std::runtime_error("invalid batch checkpoint curve index");
    return static_cast<size_t>(index);
}

bool Context::State::sigma_matches(const std::vector<uint64_t>& sigmas) {
    if (sigmas.size() != batch_records.size())
        return false;
    for (size_t i = 0; i < sigmas.size(); ++i)
        if (batch_fixed && sigmas[i] && sigmas[i] != batch_requested_sigma + i)
            return false;
    return true;
}

void Context::State::accept_batch(DecodedBatch& decoded, const std::string& path) {
    if (decoded.revision) {
        seed = decoded.seed;
        generator = decoded.generator;
        if (decoded.torn_tail) {
            std::cout << "Stage1 checkpoint: ignored incomplete trailing transaction\n";
            mark_bad_primary(path);
        }
    }
    // First post-resume commit creates a fresh snapshot. Never append behind
    // an ignored tail, a foreign identity alias or a rejected generation.
    batch_records.swap(decoded.records);
    batch_sigmas.swap(decoded.sigmas);
    if (nested_writer) return;
    if (path != batch_path)
        this->mark_bad_primary(batch_path);
    std::cout << "Stage1 batch resume: path=" << path << " curves=" << batch_records.size()
              << (decoded.revision ? " format=binary-v3" : decoded.binary ? " format=binary-v2" : "") << '\n';
}

Context::Context() : state_(std::make_unique<State>()) {
}

Context::~Context() {
    state_->close(false);
}

void Context::set_backup_limit(unsigned count) {
    state_->set_backup_limit(count);
}

unsigned Context::backup_limit() {
    return state_->backup_limit();
}

std::vector<std::string> Context::candidates(const std::string& path) {
    return state_->candidates(path);
}

void Context::mark_bad_primary(const std::string& path) {
    state_->mark_bad_primary(path);
}

bool Context::commit(const std::string& path, const std::string& temp) {
    return state_->commit(path, temp);
}

void Context::remove(const std::string& path) {
    state_->remove(path);
}

void Context::set_path(const std::string& path, const ecm_io::ExclusiveLease* owner) {
    state_->set_path(path);
    state_->queue_owner = owner;
}

const std::string& Context::path() {
    return state_->path();
}

uint32_t Context::begin(const std::string& identity, uint32_t curves, bool fixed, uint64_t first_sigma,
                    bool defer_payload_validation, const std::vector<std::string>& compatible_identities,
                    bool extend_curves) {
    state_->begin(identity, curves, fixed, first_sigma, defer_payload_validation, compatible_identities, extend_curves);
    return static_cast<uint32_t>(state_->batch_records.size());
}

void Context::begin_nested(const std::string& parent_path, std::vector<uint64_t> sigmas,
                           const std::string& snapshot, std::function<bool(const std::string&)> writer) {
    const auto curves = static_cast<uint32_t>(sigmas.size());
    state_->begin({}, curves, false, 0, false, {});
    state_->batch_sigmas = std::move(sigmas);
    if (parent_path.empty()) return;
    state_->batch_path = parent_path;
    state_->nested_writer = std::move(writer);
    if (snapshot.empty()) return;
    auto candidate = std::make_unique<DecodedBatch>();
    candidate->records.resize(curves);
    candidate->records[0] = snapshot;
    candidate->sigmas = state_->batch_sigmas;
    state_->pending_batch = std::move(candidate);
    state_->pending_path = parent_path;
    state_->payload_validation_pending = true;
}

bool Context::pending() {
    return state_->pending();
}

void Context::validate_pending(const EcmStage1PayloadValidator& validate) {
    state_->validate_pending(validate);
}

void Context::set_seed(uint32_t generator, uint64_t seed) {
    if (!seed || generator < 1 || generator > 2) throw std::invalid_argument("invalid checkpoint seed");
    if (state_->nested_writer || state_->batch_path.empty()) return;
    if (state_->payload_validation_pending || state_->revision ||
        (state_->seed && (state_->seed != seed || state_->generator != generator)))
        throw Error(RestoreState::Incompatible, "checkpoint seed mismatch");
    state_->seed = seed;
    state_->generator = generator;
}

uint64_t Context::seed(uint32_t generator) const {
    return !state_->payload_validation_pending && state_->generator == generator ? state_->seed : 0;
}

bool Context::write_curve(uint32_t index, const std::string& bytes) {
    return state_->write_curve(index, bytes);
}

bool Context::write_group(uint64_t seed, bool permuted, uint32_t count,
                          std::vector<std::string>& rows, uint32_t completed) {
    auto& s = *state_;
    std::lock_guard<std::mutex> lock(s.batch_mutex);
    if (s.payload_validation_pending || s.batch_path.empty() || !seed || !count ||
        count == UINT32_MAX || completed > count || rows.size() < size_t(completed) + 1 ||
        completed < s.group_completed || seed > UINT64_MAX - (count - 1) ||
        (permuted && (seed < 6 || seed >= (uint64_t{1} << 53)))) return false;
    const uint32_t mode = permuted ? 4 : 3;
    const bool reset = !s.revision || s.batch_sigmas.size() != size_t(count) + 1;
    if (s.revision && (s.seed != seed || s.generator != mode)) return false;
    rows.resize(size_t(count) + 1);
    if (reset) {
        s.revision = 0;
        s.seed = seed;
        s.generator = mode;
        s.batch_sigmas.resize(rows.size());
        s.batch_sigmas[0] = 0;
        for (uint32_t i = 0; i < count; ++i)
            s.batch_sigmas[i+1] = permuted ? ecm_stage1::edwards_curve_sigma(seed, i) : seed + i;
    }
    std::vector<uint32_t> changes{0};
    for (uint32_t i = s.group_completed; i < completed; ++i) changes.push_back(i + 1);
    // Borrow the immutable completed rows for this synchronous commit.
    s.batch_records.swap(rows);
    bool ok;
    try { ok = s.flush_batch(&changes); }
    catch (...) { s.batch_records.swap(rows); throw; }
    s.batch_records.swap(rows);
    if (ok) s.group_completed = completed;
    return ok;
}

bool Context::saved_sigma(uint32_t curve, uint64_t& sigma) {
    return state_->saved_sigma(curve, sigma);
}

uint64_t Context::sigma(uint32_t curve, uint64_t proposed) {
    return state_->sigma(curve, proposed);
}

BlobRead Context::read_checkpoint_blob(const std::string& path, std::string& bytes) {
    return state_->read_checkpoint_blob(path, bytes);
}

bool Context::read_blob(const std::string& path, std::string& bytes) {
    return state_->read_blob(path, bytes);
}

bool Context::write_blob(const std::string& path, const std::string& bytes) {
    return state_->write_blob(path, bytes);
}

bool Context::import_payload(const std::string& bytes, uint64_t first_sigma) {
    return state_->import_payload(bytes, first_sigma);
}

bool Context::import_payload(const std::string& bytes, const std::vector<uint64_t>& sigmas) {
    return state_->import_payload(bytes, sigmas);
}

void Context::close(bool completed, const std::function<void()>& after_cleanup) {
    state_->close(completed, after_cleanup);
}
} // namespace ecm_stage1_checkpoint
