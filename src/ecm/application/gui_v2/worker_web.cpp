#include <winsock2.h>
#include <ws2tcpip.h>
#include <iphlpapi.h>
#include <bcrypt.h>
#include "worker_web.h"
#include "worker_web_page.h"
#include "worker_web_session.h"
#include "worker_web_transport.h"
#include <atomic>
#include <algorithm>
#include <charconv>
#include <chrono>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <thread>

namespace ecmgui_v2 {
namespace {
using worker_web_transport::Clock;
using namespace std::chrono_literals;

struct Socket {
    SOCKET value=INVALID_SOCKET;
    ~Socket(){if(value!=INVALID_SOCKET)closesocket(value);}
};

}

std::string WorkerWeb::generate_token(){
    unsigned char random[32];
    if(BCryptGenRandom(nullptr,random,sizeof(random),BCRYPT_USE_SYSTEM_PREFERRED_RNG)!=0)
        throw std::runtime_error("Cannot generate the Worker web access token.");
    std::string result;
    constexpr char hex[]="0123456789abcdef";
    for(auto byte:random){result+=hex[byte>>4];result+=hex[byte&15];}
    return result;
}
bool WorkerWeb::valid_token(const std::string& token){
    return token.size()>=6&&token.size()<=128&&
        token.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")==token.npos;
}

namespace {
bool equal_token(std::string_view provided,std::string_view expected){
    if(provided.size()!=expected.size())return false;
    unsigned difference=0;
    for(size_t i=0;i<expected.size();++i)difference|=provided[i]^expected[i];
    return difference==0;
}

struct Reply {
    const char* status;
    const char* type="text/plain; charset=utf-8";
    std::string body;
    std::string cookie;
};

struct Request {
    std::string_view method,path,authorization,cookie,host,origin,action;
    bool parse(std::string_view input){
        const auto line_end=input.find("\r\n");
        if(line_end==input.npos)return false;
        const auto line=input.substr(0,line_end);
        const auto first=line.find(' '),last=line.rfind(' ');
        if(first==line.npos||first==last||line.substr(last+1)!="HTTP/1.1")return false;
        method=line.substr(0,first);path=line.substr(first+1,last-first-1);
        input.remove_prefix(line_end+2);
        bool content_length_seen=false;
        while(!input.empty()){
            if(input=="\r\n")return !host.empty();
            const auto end=input.find("\r\n");
            if(end==input.npos)return false;
            const auto header=input.substr(0,end);
            const auto colon=header.find(':');
            if(colon==header.npos||colon==0)return false;
            std::string key;
            for(const char c:header.substr(0,colon)){
                if(!((c>='a'&&c<='z')||(c>='A'&&c<='Z')||(c>='0'&&c<='9')||c=='-'))return false;
                key+=c>='A'&&c<='Z'?char(c-'A'+'a'):c;
            }
            auto value=header.substr(colon+1);
            const auto start=value.find_first_not_of(" \t");
            value=start==value.npos?std::string_view{}:value.substr(start,value.find_last_not_of(" \t")-start+1);
            if(key=="transfer-encoding")return false;
            if(key=="content-length"){
                if(content_length_seen||value!="0")return false;
                content_length_seen=true;
            }
            std::string_view* target=key=="authorization"?&authorization:key=="cookie"?&cookie:key=="host"?&host:
                key=="origin"?&origin:key=="x-ecm-action"?&action:nullptr;
            if(target){
                if(!target->empty()||value.empty())return false;
                *target=value;
            }
            input.remove_prefix(end+2);
        }
        return false;
    }
    bool same_origin_action(bool encrypted) const {
        const std::string_view scheme=encrypted?"https://":"http://";
        return action=="1"&&origin.substr(0,scheme.size())==scheme&&origin.substr(scheme.size())==host;
    }
};
}

struct WorkerWeb::Service {
    Service(const std::string& address,int port,const std::string& access_token,worker_web_transport::Context context):
        bind_address(address),bind_port(port),token(access_token),tls(std::move(context)){
        if(port<1||port>65535)throw std::runtime_error("Worker web port must be 1–65535.");
        WSADATA data{};
        const int error=WSAStartup(MAKEWORD(2,2),&data);
        if(error)throw std::runtime_error("Worker web Winsock startup failed ("+std::to_string(error)+").");
        try {
            addrinfo hints{};
            hints.ai_family=AF_UNSPEC;hints.ai_socktype=SOCK_STREAM;hints.ai_protocol=IPPROTO_TCP;
            hints.ai_flags=AI_NUMERICHOST|AI_NUMERICSERV;
            addrinfo* addresses=nullptr;
            if(getaddrinfo(address.c_str(),std::to_string(port).c_str(),&hints,&addresses)!=0)
                throw std::runtime_error("Worker web bind address must be a numeric IPv4 or IPv6 address.");
            const std::unique_ptr<addrinfo,decltype(&freeaddrinfo)> resolved(addresses,freeaddrinfo);
            listener.value=socket(resolved->ai_family,SOCK_STREAM,IPPROTO_TCP);
            const int enabled=1;
            unsigned long nonblocking=1;
            if(listener.value==INVALID_SOCKET||
               setsockopt(listener.value,SOL_SOCKET,SO_EXCLUSIVEADDRUSE,reinterpret_cast<const char*>(&enabled),sizeof(enabled))!=0||
               ioctlsocket(listener.value,FIONBIO,&nonblocking)!=0||
               bind(listener.value,resolved->ai_addr,static_cast<int>(resolved->ai_addrlen))!=0||
               listen(listener.value,SOMAXCONN)!=0)
                throw std::runtime_error("Worker web listen failed ("+std::to_string(WSAGetLastError())+").");
            thread=std::thread([this]{run();});
        } catch(...) {
            if(listener.value!=INVALID_SOCKET){closesocket(listener.value);listener.value=INVALID_SOCKET;}
            WSACleanup();
            throw;
        }
    }

    ~Service(){
        stopping=true;
        thread.join();
        closesocket(listener.value);listener.value=INVALID_SOCKET;
        WSACleanup();
    }

    Reply route(const Request& request,std::string_view peer,unsigned accepted_generation,bool encrypted) {
        const auto path=request.path;
        if(request.method=="GET"){
            if(path=="/")return {"200 OK","text/html; charset=utf-8",worker_web_page};
            if(path=="/worker.css")return {"200 OK","text/css; charset=utf-8",worker_web_css};
            if(path=="/worker.js")return {"200 OK","text/javascript; charset=utf-8",worker_web_js};
        }
        if(path.substr(0,5)!="/api/")return {"404 Not Found"};
        const std::lock_guard lock(mutex);
        if(generation!=accepted_generation)return {"503 Service Unavailable"};
        if(request.method=="GET"&&path=="/api/workers")
            return {"200 OK","application/json; charset=utf-8",snapshot};
        const auto id=WorkerWebSessions::cookie_id(request.cookie,encrypted);
        const auto now=Clock::now();
        if(request.method=="GET"&&path=="/api/session")
            return {sessions.authorized(id,now,false)?"204 No Content":"401 Unauthorized"};
        if(request.method!="POST")return {"405 Method Not Allowed"};
        if(!request.same_origin_action(encrypted))return {"403 Forbidden"};
        if(path=="/api/session"){
            if(sessions.login_limited(peer,now))return {"429 Too Many Requests"};
            if(request.authorization.substr(0,7)!="Bearer "||!equal_token(request.authorization.substr(7),token)){
                sessions.bad_login(peer,now);
                return {"401 Unauthorized"};
            }
            auto new_id=generate_token();
            auto cookie=WorkerWebSessions::cookie(new_id,encrypted);
            sessions.create(std::move(new_id),id,now);
            return {"204 No Content","text/plain",{},std::move(cookie)};
        }
        if(path=="/api/logout"){
            sessions.revoke(id);
            return {"204 No Content","text/plain",{},WorkerWebSessions::cookie({},encrypted)};
        }
        if(!sessions.authorized(id,now))return {"401 Unauthorized"};
        Command command{};
        if(path=="/api/watch/on")command.action=Action::WatchOn;
        else if(path=="/api/watch/off")command.action=Action::WatchOff;
        else {
            const bool start=path.substr(0,11)=="/api/start/";
            const bool stop=path.substr(0,10)=="/api/stop/";
            if(!start&&!stop)return {"404 Not Found"};
            const auto target=path.substr(start?11:10);
            command.action=start?Action::Start:Action::Stop;
            if(target=="all")command.action=start?Action::StartAll:Action::StopAll;
            else {
                const auto parsed=std::from_chars(target.data(),target.data()+target.size(),command.worker);
                if(parsed.ec!=std::errc{}||parsed.ptr!=target.data()+target.size()||command.worker<1||command.worker>64)
                    return {"404 Not Found"};
            }
        }
        if(commands.size()>=64)return {"503 Service Unavailable"};
        commands.push_back(command);
        return {"202 Accepted"};
    }

    void serve(SOCKET socket,std::string_view peer){
        worker_web_transport::Context context;
        unsigned accepted_generation;
        {
            const std::lock_guard lock(mutex);
            context=tls;accepted_generation=generation;
        }
        worker_web_transport::Connection connection(socket,context,stopping);
        const auto read_deadline=Clock::now()+2500ms;
        if(!connection.handshake(read_deadline))return;
        std::string input;
        char buffer[2048];
        size_t header_end=std::string::npos;
        while(!stopping&&Clock::now()<read_deadline&&input.size()<8192){
            const int received=connection.read(buffer,sizeof(buffer),read_deadline);
            if(received<=0)return;
            input.append(buffer,received);
            header_end=input.find("\r\n\r\n");
            if(header_end!=input.npos)break;
        }
        if(stopping||header_end==input.npos)return;
        Request request;
        const auto reply=input.size()<=8192&&header_end+4==input.size()&&request.parse(input)
            ?route(request,peer,accepted_generation,bool(context)):Reply{"400 Bad Request"};
        const std::string response=std::string("HTTP/1.1 ")+reply.status+"\r\nConnection: close\r\nContent-Type: "+reply.type+
            "\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nReferrer-Policy: no-referrer"
            "\r\nContent-Security-Policy: default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; frame-ancestors 'none'; form-action 'self'; base-uri 'none'"
            +(reply.cookie.empty()?std::string{}:"\r\nSet-Cookie: "+reply.cookie)+
            (std::string_view(reply.status)=="204 No Content"?std::string{}:"\r\nContent-Length: "+std::to_string(reply.body.size()))+
            "\r\n\r\n"+reply.body;
        if(connection.write(response,Clock::now()+1500ms))connection.close();
    }

    void run(){
        while(!stopping){
            if(!worker_web_transport::wait_socket(listener.value,false))continue;
            sockaddr_storage peer{};
            int peer_size=sizeof(peer);
            Socket client{accept(listener.value,reinterpret_cast<sockaddr*>(&peer),&peer_size)};
            if(client.value==INVALID_SOCKET)continue;
            unsigned long nonblocking=1;
            if(ioctlsocket(client.value,FIONBIO,&nonblocking)!=0)continue;
            char host[NI_MAXHOST]{};
            getnameinfo(reinterpret_cast<sockaddr*>(&peer),peer_size,host,sizeof(host),nullptr,0,NI_NUMERICHOST);
            try {serve(client.value,host);} catch(const std::exception&) { /* Drop this connection. */ }
        }
    }

    Socket listener;
    const std::string bind_address;
    const int bind_port;
    std::string token;
    worker_web_transport::Context tls;
    unsigned generation=0;
    WorkerWebSessions sessions;
    std::atomic<bool> stopping=false;
    std::thread thread;
    std::mutex mutex;
    std::string snapshot=R"({"workers":[]})";
    std::vector<Command> commands;
};

WorkerWeb::WorkerWeb()=default;
WorkerWeb::~WorkerWeb()=default;

bool WorkerWeb::configure(const std::string& address,int port,const std::string& token,const std::optional<TlsFiles>& files,std::string& error){
    try {
        if(!valid_token(token))throw std::runtime_error("Invalid Worker web access token.");
        worker_web_transport::Context tls;
        if(files)tls=worker_web_transport::load(files->certificate,files->key);
        if(service_&&service_->bind_address==address&&service_->bind_port==port){
            const std::lock_guard lock(service_->mutex);
            service_->token=token;
            service_->tls=std::move(tls);
            ++service_->generation;
            service_->snapshot=R"({"workers":[]})";
            service_->commands.clear();
            service_->sessions.clear();
        }else{
            stop();
            service_=std::make_unique<Service>(address,port,token,std::move(tls));
        }
        error.clear();return true;
    } catch(const std::exception& failure){stop();error=failure.what();return false;}
}
void WorkerWeb::stop(){service_.reset();}
std::string WorkerWeb::token()const{
    if(!service_)return {};
    const std::lock_guard lock(service_->mutex);
    return service_->token;
}
std::vector<WorkerWeb::LanAddress> WorkerWeb::lan_ipv4_addresses(){
    ULONG size=15000;
    std::vector<unsigned char> buffer;
    DWORD result=ERROR_BUFFER_OVERFLOW;
    PIP_ADAPTER_ADDRESSES first=nullptr;
    for(int attempt=0;attempt<3&&result==ERROR_BUFFER_OVERFLOW;++attempt){
        buffer.resize(size);
        first=reinterpret_cast<PIP_ADAPTER_ADDRESSES>(buffer.data());
        result=GetAdaptersAddresses(AF_INET,GAA_FLAG_INCLUDE_GATEWAYS|GAA_FLAG_SKIP_ANYCAST|
            GAA_FLAG_SKIP_MULTICAST|GAA_FLAG_SKIP_DNS_SERVER,nullptr,first,&size);
    }
    if(result!=NO_ERROR)return {};
    std::vector<PIP_ADAPTER_ADDRESSES> interfaces;
    for(auto* adapter=first;adapter;adapter=adapter->Next)
        if(adapter->OperStatus==IfOperStatusUp&&adapter->IfType!=IF_TYPE_SOFTWARE_LOOPBACK)
            interfaces.push_back(adapter);
    std::stable_sort(interfaces.begin(),interfaces.end(),[](const auto* a,const auto* b){
        if(bool(a->FirstGatewayAddress)!=bool(b->FirstGatewayAddress))return a->FirstGatewayAddress!=nullptr;
        return a->Ipv4Metric<b->Ipv4Metric;
    });
    std::vector<LanAddress> addresses;
    for(const auto* adapter:interfaces){
        std::string name;
        if(const auto* wide=adapter->FriendlyName){
            const int length=WideCharToMultiByte(CP_UTF8,0,wide,-1,nullptr,0,nullptr,nullptr);
            if(length>1){
                name.resize(length);
                WideCharToMultiByte(CP_UTF8,0,wide,-1,name.data(),length,nullptr,nullptr);
                name.pop_back();
            }
        }
        for(const auto* entry=adapter->FirstUnicastAddress;entry;entry=entry->Next){
            if(!entry->Address.lpSockaddr||entry->Address.lpSockaddr->sa_family!=AF_INET||
               entry->Address.iSockaddrLength<sizeof(sockaddr_in)||entry->DadState!=IpDadStatePreferred)continue;
            const auto* socket=reinterpret_cast<const sockaddr_in*>(entry->Address.lpSockaddr);
            const auto ipv4=ntohl(socket->sin_addr.s_addr);
            if(ipv4==0||(ipv4>>24)==127)continue;
            char host[INET_ADDRSTRLEN];
            if(InetNtopA(AF_INET,&socket->sin_addr,host,sizeof(host))&&
               std::none_of(addresses.begin(),addresses.end(),[host](const LanAddress& a){return a.address==host;}))
                addresses.push_back({name,host});
        }
    }
    return addresses;
}
void WorkerWeb::publish(std::string snapshot){
    if(!service_)return;
    const std::lock_guard lock(service_->mutex);
    service_->snapshot=std::move(snapshot);
}
std::vector<WorkerWeb::Command> WorkerWeb::take_commands(){
    std::vector<Command> pending;
    if(service_){
        const std::lock_guard lock(service_->mutex);
        pending.swap(service_->commands);
    }
    return pending;
}
}
