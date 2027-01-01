#pragma once

#include "ecm/io/publication.h"
#include "io/files.h"
#include "io/binary.h"
#include <chrono>
#include <random>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
#include <tuple>
#include <vector>

// Shared Stage2 journal. The first transaction is a full snapshot. A valid
// length checksum is required before accepting a short payload as a torn tail.
namespace ecm_handoff::journal {
using ecm_io::binary::crc32c;
using ecm_io::binary::u32;
using ecm_io::binary::u64;
constexpr std::string_view magic = "ECMS2J02";
constexpr size_t header_size = 20, frame_header = 24, trailer = 16;

inline void require(bool valid) {
    if (!valid) throw std::runtime_error("invalid Stage2 checkpoint transaction");
}

struct Reader : ecm_io::binary::Reader {
    using ecm_io::binary::Reader::Reader;
    std::string_view take(uint64_t size) {
        require(size <= left());
        return ecm_io::binary::Reader::take(size);
    }
    uint32_t u32() {
        require(left() >= 4);
        return ecm_io::binary::Reader::u32();
    }
    uint64_t u64() {
        require(left() >= 8);
        return ecm_io::binary::Reader::u64();
    }
    std::string text() {
        return std::string(take(u64()));
    }
    bool flag() {
        const auto bit = u32();
        require(bit <= 1);
        return bit != 0;
    }
};

inline void text(std::string& dst, std::string_view value) {
    u64(dst, value.size());
    dst += value;
}

inline std::string header() {
    std::string out(magic);
    const auto clock = std::chrono::system_clock::now().time_since_epoch().count();
    u64(out, uint64_t(clock) ^ (uint64_t(std::random_device{}()) << 32));
    u32(out, crc32c(out));
    return out;
}

inline std::string frame(uint64_t sequence, const std::string& edits) {
    std::string out("TXS2");
    u64(out, sequence);
    u64(out, edits.size());
    u32(out, crc32c(out));
    out += edits;
    u32(out, crc32c(edits));
    u64(out, sequence);
    out += "ENDS";
    return out;
}

template<class Apply>
size_t replay(std::string_view bytes, uint64_t& sequence, Apply apply) {
    Reader input(bytes);
    while (input.left()) {
        const auto start = input.at;
        const auto tag = bytes.substr(start, 4);
        require(tag == std::string_view("TXS2").substr(0, tag.size()));
        if (input.left() < frame_header) return start;
        input.take(4);
        const auto next = input.u64();
        const auto size = input.u64();
        require(next && next == sequence + 1 &&
                input.u32() == crc32c(bytes.substr(start, frame_header - 4)));
        if (size > input.left() || input.left() - size < trailer) return start;
        const auto edits = input.take(size);
        require(input.u32() == crc32c(edits) && input.u64() == next && input.take(4) == "ENDS");
        apply(edits);
        sequence = next;
    }
    return input.at;
}
} // namespace ecm_handoff::journal

namespace ecm_handoff {

enum class Status : unsigned { Open, Sealed, Factored };

// Producer recovery and late factors are scoped to a save range.
// Stage2 PART ranges do not depend on producer batch boundaries.
struct Producer {
    Status status = Status::Open;
    std::string modulus;
    uint32_t published_curves = 0, saved_count = 0, prefix_count = 0, pending_count = 0;
    uint64_t saved_start = 0, pending_skip = 0, factor_record = UINT64_MAX;
    uint64_t part_end = UINT64_MAX; // Exclusive, zero-based. Unknown on legacy producers.

    bool operator==(const Producer& other) const {
        const auto fields = [](const Producer& p) {
            return std::tie(p.status, p.modulus, p.published_curves, p.saved_count, p.prefix_count,
                            p.pending_count, p.saved_start, p.pending_skip, p.factor_record, p.part_end);
        };
        return fields(*this) == fields(other);
    }
};

struct CurveResult {
    uint64_t point_key = 0, b2_min = 0, b2 = 0;
    std::string report, outcome_key;
};

struct Publication {
    std::string path, report;
    ecm_results::AppendCheckpoint append;
    bool published = false;
};

struct Ledger {
    std::map<std::string, Producer> producers;
    std::map<std::string, std::map<uint64_t, CurveResult>> curves;
    std::map<std::string, Publication> publications;

    const Producer* cancelled(const std::string& modulus, uint64_t record) const {
        for (const auto& entry : producers) {
            const auto& producer = entry.second;
            if (producer.status == Status::Factored && producer.modulus == modulus &&
                record > producer.saved_start && record - producer.saved_start <= producer.saved_count)
                return &producer;
        }
        return nullptr;
    }

    using Path = std::filesystem::path;
    std::set<std::string> pending;

    // Readers without a writer gate take a short snapshot. Writers call
    // refresh under the same gate and keep it through durable commit.
    static Ledger read(const Path& path) {
        if (!std::filesystem::exists(path)) return {};
        const ecm_io::FileLock lock(path.u8string());
        Ledger result;
        result.refresh(path);
        return result;
    }

    static Ledger decode(const std::string& bytes) {
        if (bytes.compare(0, journal::magic.size(), journal::magic) != 0)
            return legacy(bytes);
        Ledger ledger;
        journal::Reader in(bytes);
        ledger.header = in.take(journal::header_size);
        journal::Reader head(ledger.header);
        head.take(journal::header_size-4);
        journal::require(head.u32() == journal::crc32c(std::string_view(ledger.header).substr(0, journal::header_size-4)));
        ledger.valid = journal::header_size;
        ledger.replay(in.take(in.left()));
        journal::require(ledger.sequence > 0);
        return ledger;
    }

    void refresh(const Path& path) {
        // An interrupted append or failed replay can leave partial in-memory
        // changes. Never use those to decide what to truncate or publish.
        if (reload_required || header.empty()) {
            if (std::filesystem::exists(path)) {
                reload_required = true;
                *this = decode(ecm_io::read_file(path));
            } else if (reload_required || legacy_size) {
                throw std::runtime_error("Stage2 checkpoint removed: " + path.u8string());
            }
            return;
        }
        reload_required = true;
        std::ifstream input(path, std::ios::binary);
        std::string current(header.size(), '\0');
        if (!input.read(current.data(), current.size()) || current != header)
            throw std::runtime_error("Stage2 checkpoint removed or replaced: " + path.u8string());
        input.seekg(0, std::ios::end);
        const auto end = input.tellg();
        if (end < 0 || uint64_t(end) < valid)
            throw std::runtime_error("Stage2 checkpoint shortened: " + path.u8string());
        if (uint64_t(end) == valid) { inspected = valid; reload_required = false; return; }
        input.seekg(valid);
        std::string tail(uint64_t(end)-valid, '\0');
        if (!input.read(tail.data(), tail.size()))
            throw std::runtime_error("cannot refresh Stage2 checkpoint: " + path.u8string());
        replay(tail);
        reload_required = false;
    }

    bool is_legacy() const { return legacy_size != 0; }

    // Install an empty or legacy snapshot BEFORE taking any execution locks.
    // From this point on the file object remains stable across all updates.
    void initialize(const Path& path) {
        journal::require(!reload_required);
        if (!header.empty()) return;
        reload_required = true;
        if (legacy_size ? std::filesystem::file_size(path) != legacy_size : std::filesystem::exists(path))
            throw std::runtime_error("Stage2 checkpoint changed before initialization");
        std::string edits;
        for (const auto& [id, producer] : producers) encode_producer(edits, id, producer);
        for (const auto& [target, rows] : curves)
            for (const auto& [record, result] : rows) encode_curve(edits, target, record, result);
        for (const auto& [id, pub] : publications) encode_publication(edits, id, pub);
        header = journal::header();
        const auto snapshot = header + journal::frame(1, edits);
        ecm_io::write_atomic(path, snapshot);
        inspected = valid = snapshot.size();
        sequence = 1;
        legacy_size = 0;
        reload_required = false;
    }

    void commit_producer(const Path& path, const std::string& id) {
        if (header.empty()) return initialize(path);
        std::string edits;
        encode_producer(edits, id, producers.at(id));
        append(path, edits);
    }

    void commit_curve(const Path& path, const std::string& target, uint64_t record,
                      const std::string& publication) {
        if (!publication.empty()) pending.insert(publication);
        if (header.empty()) return initialize(path);
        std::string edits;
        encode_curve(edits, target, record, curves.at(target).at(record));
        if (!publication.empty()) encode_publication(edits, publication, publications.at(publication));
        append(path, edits);
    }

    void commit_publication(const Path& path, const std::string& id) {
        const auto& pub = publications.at(id);
        if (pub.published) pending.erase(id);
        else pending.insert(id);
        if (header.empty()) return initialize(path);
        std::string edits;
        if (pub.published) {
            edits += 'K';
            journal::text(edits, id);
        } else if (pub.append.pending) {
            edits += 'A';
            journal::text(edits, id);
            journal::u64(edits, pub.append.offset);
            journal::text(edits, pub.append.anchor);
        } else {
            encode_publication(edits, id, pub);
        }
        append(path, edits);
    }

  private:
    bool reload_required = false;
    size_t legacy_size = 0;
    std::string header;
    uint64_t sequence = 0, valid = 0, inspected = 0;
    std::map<std::string, uint64_t> ids;
    std::vector<std::string> targets;

    void append(const Path& path, const std::string& edits) {
        journal::require(!reload_required);
        reload_required = true;
        const auto frame = journal::frame(sequence+1, edits);
        // Only an incomplete suffix previously inspected by replay may be
        // discarded. The caller holds the writer gate throughout.
        const auto size = std::filesystem::file_size(path);
        if (size != inspected) throw std::runtime_error("Stage2 checkpoint changed before commit");
        if (size != valid) std::filesystem::resize_file(path, valid);
        ecm_io::append_durable(path, frame);
        valid += frame.size();
        inspected = valid;
        ++sequence;
        reload_required = false;
    }

    static void encode_producer(std::string& out, const std::string& id, const Producer& p) {
        using namespace journal;
        require(!id.empty() && valid_source(p));
        out += 'S';
        text(out, id); u32(out, unsigned(p.status)); text(out, p.modulus);
        u32(out, p.published_curves); u64(out, p.saved_start); u32(out, p.saved_count);
        u32(out, p.prefix_count); u64(out, p.pending_skip); u32(out, p.pending_count);
        u64(out, p.factor_record); u64(out, p.part_end);
    }

    void encode_curve(std::string& out, const std::string& target, uint64_t record, const CurveResult& r) {
        using namespace journal;
        const auto [it, inserted] = ids.emplace(target, targets.size());
        if (inserted) {
            targets.push_back(target);
            out += 'T';
            text(out, target);
        }
        out += 'C';
        u64(out, it->second); u64(out, record); u64(out, r.point_key);
        u64(out, r.b2_min); u64(out, r.b2); text(out, r.report); text(out, r.outcome_key);
    }

    static void encode_publication(std::string& out, const std::string& id, const Publication& p) {
        using namespace journal;
        out += 'P';
        text(out, id); u32(out, p.published); text(out, p.path); text(out, p.report);
        u32(out, p.append.pending); u64(out, p.append.offset); text(out, p.append.anchor);
    }

    static bool valid_source(const Producer& p) {
        return unsigned(p.status) <= unsigned(Status::Factored) && !p.modulus.empty() &&
            p.saved_start <= UINT64_MAX - p.saved_count && p.prefix_count <= p.saved_count &&
            p.saved_count <= p.published_curves &&
            (!p.pending_count || (p.pending_skip >= p.saved_start && p.pending_count <= p.saved_count &&
                p.pending_skip - p.saved_start <= p.saved_count - p.pending_count)) &&
            (p.factor_record == UINT64_MAX || (p.factor_record >= p.saved_start &&
                p.factor_record - p.saved_start < p.saved_count)) &&
            (p.part_end == UINT64_MAX || (p.part_end >= p.saved_start &&
                p.part_end - p.saved_start <= p.saved_count));
    }

    void replay(std::string_view bytes) {
        const auto end = valid + bytes.size();
        valid += journal::replay(bytes, sequence, [&](std::string_view edits) {
            using journal::require;
            journal::Reader in(edits);
            while (in.left()) {
                switch (in.take(1).front()) {
                case 'T': {
                    auto target = in.text();
                    require(!target.empty() && ids.emplace(target, targets.size()).second);
                    targets.push_back(std::move(target));
                    break;
                }
                case 'S': {
                    const auto id = in.text();
                    Producer p;
                    p.status = static_cast<Status>(in.u32()); p.modulus = in.text();
                    p.published_curves = in.u32(); p.saved_start = in.u64(); p.saved_count = in.u32();
                    p.prefix_count = in.u32(); p.pending_skip = in.u64(); p.pending_count = in.u32();
                    p.factor_record = in.u64(); p.part_end = in.u64();
                    require(!id.empty() && valid_source(p));
                    producers[id] = std::move(p);
                    break;
                }
                case 'C': {
                    const auto target = in.u64(), record = in.u64();
                    CurveResult r{in.u64(), in.u64(), in.u64(), in.text(), in.text()};
                    require(target < targets.size() && record && !r.report.empty() &&
                            curves[targets[target]].emplace(record, std::move(r)).second);
                    break;
                }
                case 'A': {
                    const auto id = in.text();
                    require(pending.count(id) && !publications.at(id).append.pending);
                    auto& cursor = publications.at(id).append;
                    cursor.pending = true;
                    cursor.offset = in.u64();
                    cursor.anchor = in.text();
                    require(cursor.valid());
                    break;
                }
                case 'K': {
                    const auto id = in.text();
                    require(pending.erase(id) == 1);
                    auto& pub = publications.at(id);
                    require(pub.append.pending);
                    pub.published = true;
                    pub.append = {};
                    pub.report.clear();
                    break;
                }
                case 'P': {
                    const auto id = in.text();
                    Publication p;
                    p.published = in.flag(); p.path = in.text(); p.report = in.text();
                    p.append.pending = in.flag(); p.append.offset = in.u64(); p.append.anchor = in.text();
                    require(!id.empty() && !publications.count(id) && p.append.valid() &&
                            (p.published ? !p.append.pending : !p.report.empty() && !p.path.empty()));
                    if (p.published) pending.erase(id);
                    else pending.insert(id);
                    publications[id] = std::move(p);
                    break;
                }
                default: require(false);
                }
            }
        });
        inspected = end;
    }

    static Ledger legacy(const std::string& bytes) {
        Ledger ledger;
        ledger.legacy_size = bytes.size();
        std::istringstream input(bytes);
        // Formatted extraction into unsigned types accepts a leading minus.
        const auto decimal = [](std::istream& in) -> std::istream& {
            in >> std::ws;
            const auto ch = in.peek();
            if (ch < '0' || ch > '9') in.setstate(std::ios::failbit);
            return in;
        };
        const auto invalid = [] { return std::runtime_error("invalid shared Stage2 checkpoint"); };
        std::string format;
        size_t producers_count, targets_count, publications_count;
        if (!(input >> format >> decimal >> producers_count >> decimal >> targets_count >> decimal >> publications_count) ||
            format != "ECMSTAGE2SHARED1") throw invalid();
        for (size_t i = 0; i < producers_count; ++i) {
            std::string id;
            unsigned status;
            Producer producer;
            if (!(input >> id >> decimal >> status >> std::quoted(producer.modulus) >> decimal >> producer.published_curves >>
                  decimal >> producer.saved_start >> decimal >> producer.saved_count >> decimal >> producer.prefix_count >>
                  decimal >> producer.pending_skip >> decimal >> producer.pending_count >> decimal >> producer.factor_record) ||
                status > unsigned(Status::Factored)) throw invalid();
            producer.status = static_cast<Status>(status);
            if (!valid_source(producer) || !ledger.producers.emplace(std::move(id), std::move(producer)).second) throw invalid();
        }
        for (size_t i = 0; i < targets_count; ++i) {
            std::string modulus;
            size_t count;
            if (!(input >> std::quoted(modulus) >> decimal >> count) || modulus.empty()) throw invalid();
            auto [entry, inserted] = ledger.curves.try_emplace(std::move(modulus));
            if (!inserted) throw invalid();
            for (size_t j = 0; j < count; ++j) {
                uint64_t record;
                CurveResult result;
                if (!(input >> decimal >> record >> decimal >> result.point_key >> decimal >> result.b2_min >> decimal >> result.b2 >> std::quoted(result.report)) ||
                    !record || result.report.empty() || !entry->second.emplace(record, std::move(result)).second)
                    throw invalid();
            }
        }
        for (size_t i = 0; i < publications_count; ++i) {
            std::string id;
            Publication publication;
            if (!(input >> std::quoted(id) >> decimal >> publication.published >> std::quoted(publication.path) >>
                  std::quoted(publication.report) >> decimal >> publication.append.pending >> decimal >> publication.append.offset >>
                  std::quoted(publication.append.anchor)) || id.empty() || !publication.append.valid() ||
                (publication.published ? publication.append.pending : publication.report.empty() || publication.path.empty()) ||
                !ledger.publications.emplace(std::move(id), std::move(publication)).second) throw invalid();
        }
        input >> std::ws;
        if (!input.eof()) throw invalid();
        for (const auto& [id, p] : ledger.publications)
            if (!p.published) ledger.pending.insert(id);
        return ledger;
    }
};

inline std::filesystem::path checkpoint_path(std::filesystem::path save) {
    save += ".stage2.ckpt";
    return save;
}

} // namespace ecm_handoff
