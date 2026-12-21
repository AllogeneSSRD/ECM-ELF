// The fixture deliberately has no implementation of network I/O.
#include "primenet/client.h"
#include <iostream>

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
    if (argc == 2 && std::string(argv[1]) == "--fixture-id") {
        std::cout << "ECM-ELF PrimeNet no-network fixture v1\n";
        return 0;
    }
    if (argc < 3 || std::string(argv[1]) != "primenet")
        return 2;
    return ecm_primenet_main(argc, argv, ".");
}
