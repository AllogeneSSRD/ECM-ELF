#pragma once

#include <memory>
#include <string>
#include <vector>

namespace ecmgui_v2 {
class WorkerWeb {
public:
    enum class Action { Start, Stop, StartAll, StopAll, WatchOn, WatchOff };
    struct Command { Action action; int worker; };
    struct LanAddress { std::string interface_name,address; };

    WorkerWeb();
    ~WorkerWeb();
    static std::string generate_token();
    static bool valid_token(const std::string& token);
    static std::vector<LanAddress> lan_ipv4_addresses();
    bool start(const std::string& address,int port,const std::string& token,std::string& error);
    void reset_session(const std::string& token);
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
