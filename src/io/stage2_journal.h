#pragma once
#include "io/stage1_binary.h"
#include <chrono>
#include <random>

// Shared Stage2 journal. The first transaction is a full snapshot. A valid
// length checksum is required before accepting a short payload as a torn tail.
namespace ecm_handoff::journal {
using ecm_stage1_binary::crc32c;
using ecm_stage1_binary::u32;
using ecm_stage1_binary::u64;
constexpr std::string_view magic = "ECMS2J02";
constexpr size_t header_size = 20, frame_header = 24, trailer = 16;

inline void require(bool valid) {
    if (!valid) throw std::runtime_error("invalid Stage2 checkpoint transaction");
}

struct Reader : ecm_stage1_binary::Reader {
    using ecm_stage1_binary::Reader::Reader;
    std::string_view take(uint64_t size) {
        require(size <= left());
        return ecm_stage1_binary::Reader::take(size);
    }
    uint32_t u32() {
        require(left() >= 4);
        return ecm_stage1_binary::Reader::u32();
    }
    uint64_t u64() {
        require(left() >= 8);
        return ecm_stage1_binary::Reader::u64();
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
