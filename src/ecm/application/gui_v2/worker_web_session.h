#pragma once

#include <algorithm>
#include <chrono>
#include <deque>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ecmgui_v2 {
class WorkerWebSessions {
public:
    using Clock=std::chrono::steady_clock;
    using Time=Clock::time_point;
    static constexpr std::string_view cookie_name(bool encrypted){
        return encrypted?"__Host-ecm_worker":"ecm_worker_http";
    }

    static std::string_view cookie_id(std::string_view header,bool encrypted){
        std::string_view id;
        while(!header.empty()){
            const auto end=header.find(';');
            auto item=header.substr(0,end);
            const auto first=item.find_first_not_of(" \t");
            if(first!=item.npos)item.remove_prefix(first);
            const auto separator=item.find('=');
            if(separator!=item.npos&&item.substr(0,separator)==cookie_name(encrypted)){
                const auto value=item.substr(separator+1);
                if(!id.empty()||value.size()!=64||value.find_first_not_of("0123456789abcdef")!=value.npos)return {};
                id=value;
            }
            if(end==header.npos)break;
            header.remove_prefix(end+1);
        }
        return id;
    }

    static std::string cookie(std::string_view id,bool encrypted){
        return std::string(cookie_name(encrypted))+"="+std::string(id)+
            (encrypted?"; Path=/; Secure":"; Path=/api")+"; HttpOnly; SameSite=Strict"+
            (id.empty()?"; Max-Age=0":"");
    }

    bool login_limited(std::string_view peer,Time now){
        using namespace std::chrono_literals;
        while(!failures_.empty()&&now-failures_.front().time>=1min)failures_.pop_front();
        return failures_.size()>=32||std::count_if(failures_.begin(),failures_.end(),
            [peer](const Failure& attempt){return attempt.peer==peer;})>=5;
    }
    void bad_login(std::string_view peer,Time now){failures_.push_back({std::string(peer),now});}

    void create(std::string id,std::string_view previous,Time now){
        prune(now);revoke(previous);
        if(sessions_.size()>=64){
            const auto oldest=std::min_element(sessions_.begin(),sessions_.end(),
                [](const Session& a,const Session& b){return a.last_used<b.last_used;});
            sessions_.erase(oldest);
        }
        sessions_.push_back({std::move(id),now,now});
    }
    bool authorized(std::string_view id,Time now,bool touch=true){
        prune(now);
        for(auto& session:sessions_)if(session.id==id){if(touch)session.last_used=now;return true;}
        return false;
    }
    void revoke(std::string_view id){
        sessions_.erase(std::remove_if(sessions_.begin(),sessions_.end(),
            [id](const Session& session){return session.id==id;}),sessions_.end());
    }
    void clear(){sessions_.clear();failures_.clear();}
private:
    struct Session {std::string id;Time issued,last_used;};
    struct Failure {std::string peer;Time time;};
    std::vector<Session> sessions_;
    std::deque<Failure> failures_;
    void prune(Time now){
        using namespace std::chrono_literals;
        sessions_.erase(std::remove_if(sessions_.begin(),sessions_.end(),[now](const Session& session){
            return now-session.issued>=8h||now-session.last_used>=30min;
        }),sessions_.end());
    }
};
}
