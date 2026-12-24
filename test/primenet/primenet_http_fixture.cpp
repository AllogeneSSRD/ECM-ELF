// The fixture deliberately has no implementation of network I/O.
#include "primenet/client.h"
#include "ecm/platform/cpu_isa.h"
#include "platform/cpu_inventory.h"
#include <initializer_list>
#include <iostream>
#include <utility>

namespace primenet {
static Json scripted_reply(const HttpRequest &request) {
    const auto &path = request.path;
    const bool chunk = !request.body.empty(), handshake = !chunk && path.rfind("/proof_upload/?", 0) == 0;
    const auto root = fs::current_path();
    if (chunk || handshake) {
        auto entry = object();
        entry.set("host", str(request.host));
        entry.set("path", str(path));
        entry.set("type", str(request.content_type));
        if (chunk) {
            const auto split = request.body.find("\r\n\r\n");
            const auto boundary = request.content_type.substr(request.content_type.find("boundary=") + 9);
            const auto start = "--" + boundary + "\r\nContent-Disposition: form-data; name=\"Data\"\r\n\r\n";
            const auto end = "\r\n--" + boundary + "--\r\n";
            require(split + 4 == start.size() && request.body.rfind(start, 0) == 0 &&
                        request.body.size() > start.size() + end.size() &&
                        request.body.compare(request.body.size() - end.size(), end.size(), end) == 0,
                    "invalid proof multipart");
            auto body = request.body.substr(start.size(), request.body.size() - start.size() - end.size());
            entry.set("bytes", num(body.size()));
            ecm_io::write_atomic(root / "last-chunk.bin", body);
        }
        ecm_io::append_durable_line(root / "proof-http.jsonl", entry.dump());
    } else
        ecm_io::append_durable_line(root / "captured.txt", path);
    auto replies = parse(ecm_io::read_file(root / "replies.json"));
    if (replies.items.empty())
        throw Failure("unscripted request");
    auto item = replies.items.front();
    replies.items.erase(replies.items.begin());
    save(root / "replies.json", replies);
    const auto type = item.get("t").text();
    require(chunk       ? type == "proof_chunk"
            : handshake ? type == "proof_init"
                        : path.find("&t=" + type + "&") != path.npos,
            "wrong request sequence");
    if (item.has("disable")) {
        const auto file = root / "offline.toml";
        auto config = ecm_io::read_file(file);
        config.replace(config.find("enabled=true"), 12, "enabled=false");
        ecm_io::write_atomic(file, config);
        // Ensure a distinct stamp even on filesystems with coarse resolution.
        fs::last_write_time(file, fs::last_write_time(file) + std::chrono::seconds(2));
    }
    return item;
}
// An unexpected request is a test failure, even if the synchronizer catches
// the transport error and queues a retry. Do not unwind through WinHTTP's C ABI.
Json scripted_request(const HttpRequest &request) {
    try {
        return scripted_reply(request);
    } catch (const std::exception &e) {
        ecm_io::write_atomic(fs::current_path() / "fixture-error.txt", e.what());
        auto failure = object();
        failure.set("before", num(1));
        return failure;
    }
}
#ifndef ECM_MOCK_WINHTTP
HttpReply https_request(const HttpRequest &request) {
    auto item = scripted_request(request);
    if (item.has("before") || item.has("tls"))
        throw Failure("mock connection failure");
    if (item.has("after") || item.has("read_error") || item.has("send_timeout"))
        throw Uncertain("mock acknowledgement lost");
    return {unsigned(count(item, "status")), item.get("body").text()};
}
#endif
} // namespace primenet
int ecm_primenet_main(int, char **, const std::string &);
int main(int argc, char **argv) {
    if (argc == 2 && std::string(argv[1]) == "--sysfs-caches") {
        ecm_platform::CpuInventory cpu;
        ecm_platform::read_sysfs_cpu_caches(cpu, "cpu");
        auto result = primenet::object();
        for (const auto &[key, value] : primenet::computer_fields(cpu))
            result.set(key, primenet::str(value));
        std::cout << result.dump() << '\n';
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--cpu-samples") {
        using namespace ecm_platform;
        using Groups = std::initializer_list<std::pair<unsigned, unsigned>>; // instances, KiB each
        const auto show = [](const char *name, unsigned cores, unsigned threads, uint32_t isa,
                             Groups l1, Groups l2, Groups l3) {
            CpuInventory cpu;
            cpu.cores = cores;
            cpu.threads = threads;
            cpu.isa = isa;
            cpu.sse = (isa & kCpuIsaSse2) != 0;
            cpu.sse41 = (isa & kCpuIsaAvx) != 0;
            size_t level = 0;
            for (const auto groups : {l1, l2, l3}) {
                for (const auto &[count, kib] : groups)
                    for (unsigned i = 0; i < count; ++i)
                        cpu.caches[level].add(kib);
                ++level;
            }
            auto result = primenet::object();
            result.set("sample", primenet::str(name));
            for (const auto &[key, value] : primenet::computer_fields(cpu))
                result.set(key, primenet::str(value));
            std::cout << result.dump() << '\n';
        };
        constexpr uint32_t avx2 = kCpuIsaSse2 | kCpuIsaAvx | kCpuIsaAvx2 | kCpuIsaFma;
        constexpr uint32_t avx512 = avx2 | kCpuIsaAvx512F;
        show("unknown", 0, 0, 0, {}, {}, {});
        show("basic", 4, 4, kCpuIsaSse2, {}, {}, {{1, 0}});
        show("single-reading", 8, 16, avx2, {{1, 32}}, {{1, 512}}, {{1, 8192}});
        show("i5-1235U", 10, 12, avx2, {{2, 48}, {8, 32}}, {{2, 1280}, {2, 2048}}, {{1, 12288}});
        show("HX370", 12, 24, avx512, {{12, 48}}, {{12, 1024}}, {{1, 16384}, {1, 8192}});
        show("9950X3D", 16, 32, avx512, {{16, 48}}, {{16, 1024}}, {{1, 98304}, {1, 32768}});
        show("dual-socket", 64, 128, avx2, {{64, 32}}, {{64, 512}}, {{8, 32768}});
        // P, E and LP E groups. A shared L2 contributes one reading per cluster, not per core.
        show("155H", 16, 22, avx2, {{6, 48}, {8, 32}, {2, 32}}, {{6, 2048}, {2, 2048}, {1, 2048}}, {{1, 24576}});
        show("155U", 12, 14, avx2, {{2, 48}, {8, 32}, {2, 32}}, {{2, 2048}, {2, 2048}, {1, 2048}}, {{1, 12288}});
        show("225H", 14, 14, avx2, {{4, 48}, {8, 32}, {2, 32}}, {{4, 3072}, {2, 4096}, {1, 2048}}, {{1, 18432}});
        show("255H", 16, 16, avx2, {{6, 48}, {8, 32}, {2, 32}}, {{6, 3072}, {2, 4096}, {1, 2048}}, {{1, 24576}});
        show("258V", 8, 8, avx2, {{4, 48}, {4, 32}}, {{4, 2560}, {1, 4096}}, {{1, 12288}});
        show("388H", 16, 16, avx2, {{4, 48}, {8, 32}, {4, 32}}, {{4, 3072}, {2, 4096}, {1, 4096}}, {{1, 18432}});
        show("355", 8, 8, avx2, {{4, 48}, {4, 32}}, {{4, 3072}, {1, 4096}}, {{1, 12288}});
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--fixture-id") {
        std::cout << "ECM-ELF PrimeNet no-network fixture v1\n";
        return 0;
    }
    if (argc < 3 || std::string(argv[1]) != "primenet")
        return 2;
    return ecm_primenet_main(argc, argv, ".");
}
