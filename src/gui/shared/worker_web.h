#pragma once

#include <future>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ecmgui { class GpuMonitor; }
namespace ecmgui {
class NpuMonitor;
class WorkerTelemetry;
class WorkerWeb {
public:
    enum class Action { Start, Stop, StartAll, StopAll, WatchOn, WatchOff };
    struct Command { Action action; int worker; };
    struct LanAddress { std::string interface_name,address; };
    struct TlsFiles { std::string certificate,key; };

    struct Asset { const char* type=nullptr; std::string_view body; };
    using Assets = Asset (*)(std::string_view path);
    struct RpcReply { int code=500; std::string body="null"; };
    struct RpcCall { std::string method,path,body; std::promise<RpcReply> reply; };
    explicit WorkerWeb(Assets assets);
    ~WorkerWeb();
    static std::string generate_token();
    static bool valid_token(const std::string& token);
    static std::vector<LanAddress> lan_ipv4_addresses();
    bool configure(const std::string& address,int port,const std::string& token,const std::optional<TlsFiles>& tls,std::string& error);
    void stop();
    bool running() const { return bool(service_); }
    std::string token() const;
    void publish(std::string snapshot);
    // Both monitors must outlive the service. Read their caches, never call a driver on the HTTP thread.
    void attach_monitors(const ecmgui::GpuMonitor& gpu,const NpuMonitor& npu);
    void attach_telemetry(std::shared_ptr<WorkerTelemetry> telemetry);
    void publish_archive(std::string archive);
    void enable_tools(bool enabled);
    // Keep existing telemetry clients connected during a cancellable exit.
    void suspend_control(bool suspended);
    static std::optional<Command> command_for(std::string_view path);
    bool watching_performance() const;
    bool watching_archive() const;
    std::vector<Command> take_commands();
    std::vector<std::unique_ptr<RpcCall>> take_rpc_calls();
private:
    struct Service;
    Assets assets_;
    std::unique_ptr<Service> service_;
};
}
