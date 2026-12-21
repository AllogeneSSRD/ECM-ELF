#include "client.h"
#include "ecm/platform/program_version.h"
#include <memory>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winhttp.h>
#elif defined(ECM_PRIMENET_CURL)
#include <curl/curl.h>
#endif

namespace primenet {
namespace {
constexpr int connect_ms = 15000, transfer_ms = 60000;
#ifdef _WIN32
struct Close {
    void operator()(HINTERNET h) const { WinHttpCloseHandle(h); }
};
using Handle = std::unique_ptr<void, Close>;

[[noreturn]] void failed(const char *operation, bool attempted) {
    const DWORD error = GetLastError();
    const auto message = "PrimeNet " + std::string(operation) + " (WinHTTP " + std::to_string(error) + ")";
    if (attempted)
        throw Uncertain(message);
    throw Failure(message);
}
#elif defined(ECM_PRIMENET_CURL)
size_t append(char *ptr, size_t unit, size_t n, void *output) noexcept {
    auto &body = *static_cast<std::string *>(output);
    if (!unit || n > (response_limit - body.size()) / unit)
        return 0;
    try {
        body.append(ptr, unit * n);
    } catch (...) {
        return 0;
    }
    return unit * n;
}
#endif
} // namespace
HttpReply https_request(const HttpRequest &message) {
    // Never log the query or response body. The proof upload URL can carry a ticket.
    const auto &path = message.path;
    const bool post = !message.body.empty();
    if (path.empty() || path.front() != '/' || path.find_first_of("\r\n#") != path.npos)
        throw Failure("invalid PrimeNet request path");
    const std::string agent = std::string(ecm_program::name) + "/" + ecm_program::version;
#ifdef _WIN32
    const std::wstring name(agent.begin(), agent.end()), resource(path.begin(), path.end());
    Handle session(WinHttpOpen(name.c_str(), WINHTTP_ACCESS_TYPE_DEFAULT_PROXY, WINHTTP_NO_PROXY_NAME,
                               WINHTTP_NO_PROXY_BYPASS, 0));
    if (!session || !WinHttpSetTimeouts(session.get(), connect_ms, connect_ms, connect_ms, transfer_ms))
        failed("session setup", false);
    DWORD retries = 1;
    if (!WinHttpSetOption(session.get(), WINHTTP_OPTION_CONNECT_RETRIES, &retries, sizeof(retries)))
        failed("connection policy", false);
    const std::wstring host(message.host.begin(), message.host.end());
    Handle connection(WinHttpConnect(session.get(), host.c_str(), INTERNET_DEFAULT_HTTPS_PORT, 0));
    if (!connection)
        failed("connection setup", false);
    Handle request(
        WinHttpOpenRequest(connection.get(), post ? L"POST" : L"GET", resource.c_str(), nullptr,
                           WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES,
                           WINHTTP_FLAG_SECURE | WINHTTP_FLAG_ESCAPE_DISABLE_QUERY | WINHTTP_FLAG_REFRESH));
    if (!request)
        failed("request setup", false);
    DWORD disabled = WINHTTP_DISABLE_COOKIES | WINHTTP_DISABLE_REDIRECTS | WINHTTP_DISABLE_AUTHENTICATION;
    if (!WinHttpSetOption(request.get(), WINHTTP_OPTION_DISABLE_FEATURE, &disabled, sizeof(disabled)))
        failed("request policy", false);
    // Retain the OS defaults for certificate and hostname verification.
    std::wstring headers = L"Cache-Control: no-store\r\n";
    if (post)
        headers += L"Content-Type: " +
                   std::wstring(message.content_type.begin(), message.content_type.end()) + L"\r\n";
    const DWORD bytes = DWORD(message.body.size());
    if (!WinHttpSendRequest(request.get(), headers.c_str(), DWORD(-1),
                            post ? const_cast<char *>(message.body.data()) : nullptr, bytes, bytes, 0)) {
        const auto e = GetLastError();
        failed("send", e != ERROR_WINHTTP_NAME_NOT_RESOLVED && e != ERROR_WINHTTP_CANNOT_CONNECT &&
                           e != ERROR_WINHTTP_SECURE_FAILURE);
    }
    if (!WinHttpReceiveResponse(request.get(), nullptr))
        failed("receive", true);
    DWORD status = 0, size = sizeof(status);
    if (!WinHttpQueryHeaders(request.get(), WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                             WINHTTP_HEADER_NAME_BY_INDEX, &status, &size, WINHTTP_NO_HEADER_INDEX))
        failed("response status", true);
    HttpReply reply{status, {}};
    if (status != 200 && status != 409)
        return reply;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(transfer_ms);
    for (;;) {
        char buf[4096];
        DWORD n = 0;
        if (!WinHttpReadData(request.get(), buf, sizeof(buf), &n))
            failed("response body", true);
        if (!n)
            break;
        if (n > response_limit - reply.body.size())
            throw Uncertain("PrimeNet response too large");
        if (std::chrono::steady_clock::now() > deadline)
            throw Uncertain("PrimeNet response timed out");
        reply.body.append(buf, n);
    }
    return reply;
#elif defined(ECM_PRIMENET_CURL)
    static const auto initialized = curl_global_init(CURL_GLOBAL_DEFAULT);
    if (initialized != CURLE_OK)
        throw Failure("cannot initialize libcurl");
    std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> handle(curl_easy_init(), &curl_easy_cleanup);
    if (!handle)
        throw Failure("cannot create HTTPS request");
    auto set = [&](CURLoption key, auto value) {
        if (curl_easy_setopt(handle.get(), key, value) != CURLE_OK)
            throw Failure("cannot set HTTPS option");
    };
    const auto url = "https://" + message.host + path;
    std::unique_ptr<curl_slist, decltype(&curl_slist_free_all)> headers(nullptr, &curl_slist_free_all);
    if (post) {
        headers.reset(curl_slist_append(nullptr, ("Content-Type: " + message.content_type).c_str()));
        if (!headers)
            throw Failure("cannot allocate HTTPS headers");
        set(CURLOPT_HTTPHEADER, headers.get());
        set(CURLOPT_POSTFIELDS, message.body.data());
        set(CURLOPT_POSTFIELDSIZE_LARGE, curl_off_t(message.body.size()));
    }
    HttpReply reply{};
    set(CURLOPT_URL, url.c_str());
    set(CURLOPT_USERAGENT, agent.c_str());
    set(CURLOPT_FOLLOWLOCATION, 0L);
    set(CURLOPT_SSL_VERIFYPEER, 1L);
    set(CURLOPT_SSL_VERIFYHOST, 2L);
    set(CURLOPT_CONNECTTIMEOUT_MS, long(connect_ms));
    set(CURLOPT_TIMEOUT_MS, long(transfer_ms));
    set(CURLOPT_NOSIGNAL, 1L);
    set(CURLOPT_WRITEFUNCTION, &append);
    set(CURLOPT_WRITEDATA, &reply.body);
    const auto result = curl_easy_perform(handle.get());
    if (result != CURLE_OK) {
        const auto error = "PrimeNet HTTPS (curl " + std::to_string(result) + ")";
        if (result == CURLE_COULDNT_RESOLVE_HOST || result == CURLE_COULDNT_RESOLVE_PROXY ||
            result == CURLE_COULDNT_CONNECT || result == CURLE_PEER_FAILED_VERIFICATION ||
            result == CURLE_SSL_CONNECT_ERROR)
            throw Failure(error);
        throw Uncertain(error);
    }
    long status = 0;
    if (curl_easy_getinfo(handle.get(), CURLINFO_RESPONSE_CODE, &status) != CURLE_OK)
        throw Uncertain("missing HTTPS status");
    reply.status = static_cast<unsigned>(status);
    return reply;
#else
    throw Failure("PrimeNet HTTPS is unavailable in this build. Build with libcurl development files.");
#endif
}
} // namespace primenet
