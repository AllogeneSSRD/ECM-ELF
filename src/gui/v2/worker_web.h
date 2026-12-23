#pragma once

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ecmgui_v2 {
class WorkerWeb {
public:
    enum class Action { Start, Stop, StartAll, StopAll, WatchOn, WatchOff };
    struct Command { Action action; int worker; };
    struct LanAddress { std::string interface_name,address; };
    struct TlsFiles { std::string certificate,key; };

    WorkerWeb();
    ~WorkerWeb();
    static std::string generate_token();
    static bool valid_token(const std::string& token);
    static std::vector<LanAddress> lan_ipv4_addresses();
    bool configure(const std::string& address,int port,const std::string& token,const std::optional<TlsFiles>& tls,std::string& error);
    void stop();
    bool running() const { return bool(service_); }
    std::string token() const;
    void publish(std::string snapshot);
    std::vector<Command> take_commands();
private:
    struct Service;
    std::unique_ptr<Service> service_;
};
}
