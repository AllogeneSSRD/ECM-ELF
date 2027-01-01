#pragma once

#include "exclusive_lease.h"
#include "ecm/platform/stop.h"
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ecm_stage1_checkpoint {
inline constexpr std::string_view batch_magic("ECMS1B2\0", 8);
inline constexpr std::string_view journal_magic("ECMS1B3\0", 8);

inline bool is_batch_v2(std::string_view bytes) {
    return bytes.substr(0, batch_magic.size()) == batch_magic;
}

inline bool is_batch(std::string_view bytes) {
    return is_batch_v2(bytes) || bytes.substr(0, journal_magic.size()) == journal_magic;
}

enum class RestoreState { Missing, Resumed, AlreadyComputed, Incompatible, Corrupt, IoFailure };

struct RestoreResult {
    RestoreState state = RestoreState::Missing;
    std::string error;

    bool restored() const noexcept {
        return state == RestoreState::Resumed || state == RestoreState::AlreadyComputed;
    }
};

class Error : public std::runtime_error {
public:
    RestoreState state;

    Error(RestoreState kind, const std::string& message)
        : std::runtime_error(message), state(kind) {
    }
};
enum class BlobRead { Missing, Read, IoFailure };
bool matches(const std::string& path, const std::string& identity, uint32_t curves,
             unsigned backups, const std::vector<std::string>& compatible_identities = {});

// Read-only discovery of explicitly approved legacy identities. Envelope and
// record checksums/counts are checked here; Context still validates the payload.
std::vector<std::string> find_identity_aliases(
    const std::string& path, uint32_t curves, unsigned backups,
    const std::function<bool(std::string_view)>& compatible);
} // namespace ecm_stage1_checkpoint

constexpr unsigned ECM_STAGE1_MAX_BACKUPS = 16;
constexpr uint64_t ECM_STAGE1_CHECKSUM_SEED = 1469598103934665603ull;
uint64_t ecm_stage1_checksum(uint64_t sum, const void* data, size_t size);
std::string ecm_stage1_backup_path(const std::string&, unsigned generation);
std::string ecm_stage1_checkpoint_temp_path(const std::string&);
bool ecm_stage1_is_curve_record(const std::string&);
std::string ecm_stage1_curve_record(uint32_t);
// Offline validation may inspect decoded seeds, never reenter this Context's I/O.
using EcmStage1PayloadValidator =
    std::function<bool(const std::vector<std::string>&, std::vector<uint64_t>&)>;

namespace ecm_stage1_checkpoint {
class Context {
    struct State;
    std::unique_ptr<State> state_;

public:
    Context();
    ~Context();
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;
    void set_backup_limit(unsigned count);
    unsigned backup_limit();
    std::vector<std::string> candidates(const std::string& path);
    void mark_bad_primary(const std::string& path);
    bool commit(const std::string& path, const std::string& temp);
    void remove(const std::string& path);
    void set_path(const std::string& path, const ecm_io::ExclusiveLease* owner = nullptr);
    const std::string& path();
    // Returns the effective count, including any retained CPU lane records.
    uint32_t begin(const std::string& identity, uint32_t curves, bool fixed, uint64_t first_sigma,
               bool defer_payload_validation = false,
               const std::vector<std::string>& compatible_identities = {},
               bool extend_curves = false);
    // A child batch has no physical file or lock of its own. Snapshots are
    // committed together with the task's completed prefix by the parent.
    void begin_nested(const std::string& parent_path, std::vector<uint64_t> sigmas,
                      const std::string& snapshot, std::function<bool(const std::string&)> writer);
    bool pending();
    void validate_pending(const EcmStage1PayloadValidator& validate);
    // 0: explicit list, 1: consecutive, 2: Edwards permutation v1.
    void set_seed(uint32_t generator, uint64_t seed);
    uint64_t seed(uint32_t generator) const;
    bool write_curve(uint32_t index, const std::string& bytes);
    // Split jobs have a shared active snapshot and a growing completed
    // prefix. Rows[0] is the descriptor and rows[i+1] belongs to curve i.
    bool write_group(uint64_t seed, bool permuted, uint32_t count,
                     std::vector<std::string>& rows, uint32_t completed);
    bool saved_sigma(uint32_t curve, uint64_t& sigma);
    uint64_t sigma(uint32_t curve, uint64_t proposed);
    BlobRead read_checkpoint_blob(const std::string& path, std::string& bytes);
    bool read_blob(const std::string& path, std::string& bytes);
    bool write_blob(const std::string& path, const std::string& bytes);
    bool import_payload(const std::string& bytes, uint64_t first_sigma);
    bool import_payload(const std::string& bytes, const std::vector<uint64_t>& sigmas);
    void close(bool completed, const std::function<void()>& after_cleanup = {});
};
} // namespace ecm_stage1_checkpoint
