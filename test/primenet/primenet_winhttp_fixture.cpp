// Link-time substitutes for the WinHTTP calls made by src/primenet/https.cpp.
// No handles or sockets are opened. The test target does not link winhttp.lib.
#include "primenet/client.h"
#include <windows.h>
#include <winhttp.h>

#ifndef ECM_MOCK_WINHTTP
#error Only build this source in the offline PrimeNet fixture.
#endif

namespace primenet {
Json scripted_request(const HttpRequest &request);
}

namespace {
using primenet::require;
struct Exchange {
    int session{}, connection{}, request{};
    bool bounded = false, no_retry = false, isolated = false, sent = false;
    std::wstring resource, host, verb;
    primenet::Json item;
    std::string body;
    size_t offset = 0;
} current;
BOOL failure(DWORD reason) {
    SetLastError(reason);
    return FALSE;
}

// WinHTTP takes wide strings, but this client sends ASCII host names,
// percent-encoded paths and an ASCII multipart content type.
std::string wire_ascii(std::wstring_view value, bool allow_space = false) {
    std::string bytes;
    bytes.reserve(value.size());
    for (const auto ch : value) {
        require(ch >= (allow_space ? L' ' : L'!') && ch <= L'~', "unexpected character in PrimeNet request");
        bytes.push_back(static_cast<char>(ch));
    }
    return bytes;
}
} // namespace

HINTERNET WINAPI WinHttpOpen(LPCWSTR agent, DWORD, LPCWSTR proxy, LPCWSTR bypass, DWORD flags) {
    require(agent && std::wstring_view(agent).rfind(L"ECM-ELF/", 0) == 0 && !proxy && !bypass && !flags,
            "unexpected WinHTTP session");
    current = {};
    return &current.session;
}

BOOL WINAPI WinHttpSetTimeouts(HINTERNET handle, int dns, int connect, int send, int receive) {
    require(handle == &current.session && dns > 0 && connect > 0 && send > 0 && receive > 0,
            "missing WinHTTP timeout");
    current.bounded = true;
    return TRUE;
}

BOOL WINAPI WinHttpSetOption(HINTERNET handle, DWORD option, LPVOID data, DWORD size) {
    require(data && size == sizeof(DWORD), "unexpected WinHTTP option");
    const auto value = *static_cast<DWORD *>(data);
    if (option == WINHTTP_OPTION_CONNECT_RETRIES) {
        require(handle == &current.session && value == 1, "unexpected connection retries");
        current.no_retry = true;
    } else {
        require(handle == &current.request && option == WINHTTP_OPTION_DISABLE_FEATURE &&
                    value == (WINHTTP_DISABLE_COOKIES | WINHTTP_DISABLE_REDIRECTS |
                              WINHTTP_DISABLE_AUTHENTICATION),
                "unexpected WinHTTP policy");
        current.isolated = true;
    }
    return TRUE;
}

HINTERNET WINAPI WinHttpConnect(HINTERNET handle, LPCWSTR host, INTERNET_PORT port, DWORD) {
    require(handle == &current.session && host && port == 443, "unexpected PrimeNet endpoint");
    current.host = host;
    return &current.connection;
}

HINTERNET WINAPI WinHttpOpenRequest(HINTERNET handle, LPCWSTR verb, LPCWSTR resource, LPCWSTR,
                                    LPCWSTR referrer, LPCWSTR *, DWORD flags) {
    require(handle == &current.connection &&
                (std::wstring_view(verb) == L"GET" || std::wstring_view(verb) == L"POST") && !referrer &&
                flags == (WINHTTP_FLAG_SECURE | WINHTTP_FLAG_ESCAPE_DISABLE_QUERY | WINHTTP_FLAG_REFRESH),
            "unexpected WinHTTP request");
    current.verb = verb;
    current.resource = resource;
    return &current.request;
}

BOOL WINAPI WinHttpSendRequest(HINTERNET handle, LPCWSTR headers, DWORD, LPVOID body, DWORD count,
                               DWORD total, DWORD_PTR) {
    require(handle == &current.request && current.bounded && current.no_retry && current.isolated &&
                !current.sent && count == total && headers &&
                std::wstring_view(headers).find(L"no-store") != std::wstring_view::npos,
            "unexpected WinHTTP dispatch");
    current.sent = true;
    const auto path = wire_ascii(current.resource);
    const auto host = wire_ascii(current.host);
    primenet::HttpRequest wire{host, path, {}, {}};
    if (current.verb == L"POST") {
        require(count && body && count < 9 * 1024 * 1024, "invalid proof block");
        std::wstring h(headers);
        auto i = h.find(L"Content-Type: ");
        require(i != h.npos, "missing multipart type");
        h = h.substr(i + 14);
        h.resize(h.find(L"\r\n"));
        wire.content_type = wire_ascii(h, true);
        wire.body.assign(static_cast<const char *>(body), count);
    } else {
        require(!body && !count, "unexpected GET body");
        require(host == (path.rfind("/proof_upload/?", 0) == 0 ? "www.mersenne.org" : "v5.mersenne.org"),
                "unexpected PrimeNet endpoint");
    }
    current.item = primenet::scripted_request(wire);
    if (current.item.has("before"))
        return failure(ERROR_WINHTTP_CANNOT_CONNECT);
    if (current.item.has("tls"))
        return failure(ERROR_WINHTTP_SECURE_FAILURE);
    if (current.item.has("send_timeout"))
        return failure(ERROR_WINHTTP_TIMEOUT);
    return TRUE;
}

BOOL WINAPI WinHttpReceiveResponse(HINTERNET handle, LPVOID) {
    require(handle == &current.request && current.sent, "missing WinHTTP request");
    if (current.item.has("after"))
        return failure(ERROR_WINHTTP_CONNECTION_ERROR);
    current.body = current.item.get("body").text();
    return TRUE;
}

BOOL WINAPI WinHttpQueryHeaders(HINTERNET handle, DWORD level, LPCWSTR, LPVOID out, LPDWORD size, LPDWORD) {
    require(handle == &current.request && level == (WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER) &&
                out && size && *size == sizeof(DWORD),
            "missing HTTP status");
    *static_cast<DWORD *>(out) = static_cast<DWORD>(primenet::count(current.item, "status"));
    return TRUE;
}

BOOL WINAPI WinHttpReadData(HINTERNET handle, LPVOID out, DWORD capacity, LPDWORD received) {
    require(handle == &current.request &&
                (primenet::count(current.item, "status") == 200 ||
                 primenet::count(current.item, "status") == 409) &&
                capacity && received,
            "unexpected HTTP body read");
    if (current.offset && current.item.has("read_error"))
        return failure(ERROR_WINHTTP_CONNECTION_ERROR);
    // Fragment response lines, including the end marker.
    const auto n = std::min<size_t>({17, capacity, current.body.size() - current.offset});
    current.body.copy(static_cast<char *>(out), n, current.offset);
    current.offset += n;
    *received = static_cast<DWORD>(n);
    return TRUE;
}
BOOL WINAPI WinHttpCloseHandle(HINTERNET) { return TRUE; }
