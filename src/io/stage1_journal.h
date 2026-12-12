#pragma once
#include "stage1_binary.h"
#include "common/stage1/sigma.h"
#include <algorithm>
#include <vector>

// One immutable task header and a sequence of atomic sets of curve replacements.
// Only a physically incomplete final append may be ignored. A complete frame
// with a bad checksum or commit marker invalidates the entire candidate.
namespace ecm_stage1_checkpoint::journal {
using namespace ecm_stage1_binary;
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
