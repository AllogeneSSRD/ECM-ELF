#pragma once

#include <winsock2.h>
#include <openssl/ssl.h>
#include <atomic>
#include <chrono>
#include <memory>
#include <string>
#include <string_view>

namespace ecmgui_v2::worker_web_transport {
using Clock=std::chrono::steady_clock;
using Context=std::shared_ptr<SSL_CTX>;
Context load(const std::string& certificate,const std::string& key);
bool wait_socket(SOCKET socket,bool writing);

class Connection {
public:
    Connection(SOCKET socket,const Context& context,const std::atomic<bool>& stopping);
    bool handshake(Clock::time_point deadline);
    int read(char* buffer,int length,Clock::time_point deadline);
    bool write(std::string_view data,Clock::time_point deadline);
    void close();
private:
    SOCKET socket_;
    const std::atomic<bool>& stopping_;
    const bool encrypted_;
    std::unique_ptr<SSL,decltype(&SSL_free)> ssl_;
    template<class Operation> int run_tls(Clock::time_point deadline,Operation operation);
    template<class Operation> int run_plain(Clock::time_point deadline,bool writing,Operation operation);
};
}
