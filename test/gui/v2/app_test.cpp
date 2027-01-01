#include "gui/shared/config_preview.h"
#include <winsock2.h>
#include <ws2tcpip.h>
#include <openssl/pem.h>
#include <openssl/ssl.h>
#include <openssl/x509v3.h>
#include "../../../src/gui/v2/app.h"
#include "../../../src/gui/shared/worker_web_session.h"
#include "../../../src/gui/v2/worker_web_page.h"
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>
#include <cstring>
#include "imgui_internal.h"
#include "../../../src/gui/v2/ui/scroll.h"
#include "../../../src/gui/v2/ui/queue_order.h"
#include "../../../src/gui/shared/probability_presets.h"
#include "../../../src/gui/v2/ui/navigation.h"
#include "../../../src/gui/v2/ui/chart.h"
#include "../../../src/gui/v2/ui/i18n.h"
#include "../../../src/gui/v2/ui/presentation.h"
#include "../../../src/gui/v2/ui/worker_presentation.h"
#include "../../../src/gui/shared/worker_web_snapshot.h"
#include "ecm/stage1/ntt_shape_text.h"
#include "../../../src/gui/v2/ui/log_presentation.h"
namespace fs=std::filesystem;
static void write(const fs::path& p,const std::string& text){std::ofstream f(p,std::ios::binary);f<<text;assert(f.good());}
static std::string read(const fs::path& p){std::ifstream f(p,std::ios::binary);return {std::istreambuf_iterator<char>(f),{}};}
static void worker_web_test_certificate(const fs::path& certificate,const fs::path& key_path){
    const std::unique_ptr<EVP_PKEY,decltype(&EVP_PKEY_free)> key(
        EVP_PKEY_Q_keygen(nullptr,nullptr,"EC","prime256v1"),EVP_PKEY_free);
    const std::unique_ptr<X509,decltype(&X509_free)> cert(X509_new(),X509_free);
    assert(key&&cert&&X509_set_version(cert.get(),2)==1);
    assert(ASN1_INTEGER_set(X509_get_serialNumber(cert.get()),1)==1);
    assert(X509_gmtime_adj(X509_getm_notBefore(cert.get()),-60)&&X509_gmtime_adj(X509_getm_notAfter(cert.get()),600));
    assert(X509_set_pubkey(cert.get(),key.get())==1);
    auto* subject=X509_get_subject_name(cert.get());
    assert(X509_NAME_add_entry_by_txt(subject,"CN",MBSTRING_ASC,
        reinterpret_cast<const unsigned char*>("localhost"),-1,-1,0)==1);
    assert(X509_set_issuer_name(cert.get(),subject)==1);
    const std::unique_ptr<X509_EXTENSION,decltype(&X509_EXTENSION_free)> san(
        X509V3_EXT_conf_nid(nullptr,nullptr,NID_subject_alt_name,"DNS:localhost,IP:127.0.0.1"),X509_EXTENSION_free);
    assert(san&&X509_add_ext(cert.get(),san.get(),-1)==1&&X509_sign(cert.get(),key.get(),EVP_sha256())>0);
    const std::unique_ptr<BIO,decltype(&BIO_free)> cert_file(BIO_new_file(certificate.u8string().c_str(),"wb"),BIO_free);
    const std::unique_ptr<BIO,decltype(&BIO_free)> key_file(BIO_new_file(key_path.u8string().c_str(),"wb"),BIO_free);
    assert(cert_file&&key_file&&PEM_write_bio_X509(cert_file.get(),cert.get())==1&&
        PEM_write_bio_PrivateKey(key_file.get(),key.get(),nullptr,nullptr,0,nullptr,nullptr)==1);
}
static void worker_web_session_contract(){
    using ecmgui::WorkerWebSessions;
    using namespace std::chrono_literals;
    WorkerWebSessions sessions;
    const WorkerWebSessions::Time now{};
    const std::string id(64,'a'), replacement(64,'b');
    const auto pair=std::string(WorkerWebSessions::cookie_name(true))+"="+id;
    assert(WorkerWebSessions::cookie_id("other=1; "+pair,true)==id);
    assert(WorkerWebSessions::cookie_id(pair+"; "+pair,true).empty());
    assert(WorkerWebSessions::cookie_id(pair,false).empty());
    sessions.create(id,{},now);
    assert(sessions.authorized(id,now+29min,false));
    assert(!sessions.authorized(id,now+30min));
    sessions.create(id,{},now);
    for(int step=1;step<24;++step)assert(sessions.authorized(id,now+20min*step));
    assert(!sessions.authorized(id,now+8h));
    sessions.create(id,{},now);
    sessions.create(replacement,id,now);
    assert(!sessions.authorized(id,now)&&sessions.authorized(replacement,now));
    for(int i=0;i<5;++i)sessions.bad_login("first",now);
    assert(sessions.login_limited("first",now)&&!sessions.login_limited("second",now));
    assert(!sessions.login_limited("first",now+1min));
}
static void worker_web_contract(const fs::path& root,const fs::path& fixture){
    using ecmgui::WorkerWeb;
    {
        using namespace ecmgui::web_snapshot;
        RecentAlerts alerts;
        alerts.observe(1,4,false,false,1000);
        assert(alerts.snapshot().items.empty());
        alerts.observe(1,6,false,true,1500);
        alerts.observe(1,6,false,true,2000);
        alerts.observe(1,6,true,false,2500,"INPUT[config] private path");
        alerts.observe(1,6,true,false,2600,"duplicate");
        assert(alerts.local_errors().get("3").text()=="INPUT[config] private path");
        assert(alerts.snapshot().dump().find("private path")==std::string::npos);
        const auto events=alerts.snapshot();
        assert(events.items.size()==3&&events.items[0].get("kind").text()=="hit");
        assert(events.items[0].get("count").scalar=="2"&&events.items[1].get("kind").text()=="empty");
        assert(events.items[2].get("kind").text()=="error");
        for(int i=0;i<120;++i)alerts.observe(1,7+i,false,false,3000+i);
        assert(alerts.local_errors().dump()=="{}");
        const auto limited=alerts.snapshot();
        assert(limited.items.size()==96&&limited.items.back().get("id").scalar=="123");
    }
    {
        ecmgui::web_snapshot::RecentAlerts watch;
        watch.observe(1,0,false,true,1000,{},true);
        for(int i=0;i<110;++i){
            watch.observe(1,0,false,false,1001+2*i,{},true);
            watch.observe(1,0,false,true,1002+2*i,{},true);
        }
        watch.observe(2,0,false,true,1300,{},true);
        assert(watch.snapshot().items.size()==2);
        watch.observe(1,0,false,true,1400,{},true,1);
        watch.observe(1,0,false,true,1500,{},true,1);
        assert(watch.snapshot().items.size()==3);
        watch.observe(1,0,false,false,1600,{},true,1,1);
        watch.observe(1,0,false,true,1700,{},true,1,1);
        assert(watch.snapshot().items.size()==4);
        watch.observe(1,0,false,false,1710,{},true,1,0);
        watch.observe(1,0,false,true,1720,{},true,1,0);
        watch.observe(1,0,false,true,1730,{},true,1,1);
        assert(watch.snapshot().items.size()==4);
        watch.observe(1,0,false,false,1800);
        watch.observe(1,0,false,true,1900);
        assert(watch.snapshot().items.size()==5);
    }
    {
        const auto memory=ecmgui::parse_line("stage1_ntt_memory: owned_bytes=1048576 observed_bytes=2048000 budget_bytes=4294967296").stage1;
        assert(memory.backend=="ntt" && memory.details.at("owned_bytes")=="1048576");
        assert(memory.details.at("observed_bytes")=="2048000" && memory.details.at("budget_bytes")=="4294967296");
        assert(!ecmgui::parse_line("stage1_ntt_memory: owned_bytes=1 observed_bytes=1 budget_bytes=18446744073709551616").stage1.valid());
        assert(!ecmgui::parse_line("stage1_ntt_memory: owned_bytes=1 observed_bytes=1").stage1.valid());
        const auto plan=ecmgui::parse_line("ibdwt plan      : M18049 FFT=640 (odd_m=5) 8x(AVX-512) maxerr=0.1").stage1;
        assert(plan.backend=="cpu" && plan.details.at("fft_length")=="640" && plan.details.at("fft_shape")=="5×128");
        assert(!ecmgui::parse_line("ibdwt plan      : M18049 FFT=640 (odd_m=0) 8x(AVX-512)").stage1.valid());
        ecmgui::ProgressInfo lane;
        lane.valid=lane.prp=lane.prp_cf=lane.prp_dc=true;
        lane.lane=2; lane.proof_phase="fold"; lane.proof_level=3; lane.proof_power=6;
        lane.level_done=16; lane.level_total=32; lane.eta_s=-1; lane.fold_eta=5;
        const auto proof=ecmgui::web_snapshot::iteration_fields(lane);
        assert(proof.get("type").text()=="PRP-CF DC" && proof.get("level_done").scalar=="16");
        assert(!proof.has("eta_s") && proof.has("fold_eta_s") && !proof.has("iter_s"));
        lane={}; lane.valid=lane.pm1=true; lane.pm1_old_b1=5000; lane.pm1_target_b1=10000;
        const auto extension=ecmgui::web_snapshot::iteration_fields(lane);
        assert(extension.get("old_b1").text()=="5000" && extension.get("target_b1").text()=="10000");
    }
    {
        using namespace ecmgui::web_snapshot;
        ecmgui::WorkerView model;
        model.stage1_execution.backend="cpu";
        model.stage1_execution.details={{"fft_length","1024"},{"file","private/path"},{"B1","100"},
                                        {"naf","12"},{"fft_description","AVX-512 32x32"}};
        const auto meta=details(model,{});
        assert(meta.get("naf").text()=="12"&&meta.get("fft_description").text()=="AVX-512 32x32");
        model.stage1_execution.details.erase("naf");
        model.stage1_execution.details["prac"]="2";
        model.stage1_execution.details["prac_entries"]="32";
        const auto prac=details(model,{});
        assert(prac.get("prac").text()=="2"&&prac.get("prac_entries").text()=="32"&&!prac.has("naf"));
        assert(meta.get("fft_length").text()=="1024"&&meta.get("B1").text()=="100"&&!meta.has("file"));
        assert(!meta.has("cpu_work"));
        model.progress=ecmgui::parse_line("stage1: [====> ] 28.9%  32.0/128 (~2.00 s/curve) elapsed 64.0s ETA 182.0s "
            "equivalent=37.00000000 batch_curves=37,38,39,40 batch_pct=75 batch_eta=5 "
            "batch_curves=33,34,35,36 batch_pct=50 batch_eta=9.2").progress;
        const auto report=details(model,{});
        assert(report.get("completed").text()=="32"&&report.get("total").text()=="128");
        const auto& work=report.get("cpu_work");
        assert(work.get("equivalent_curves").scalar=="37.000000");
        assert(work.get("active_curves").scalar=="8"&&work.get("active_batches").scalar=="2");
        assert(work.get("active_eta_s").scalar=="9.200000"&&work.get("s_per_curve").scalar=="2.000000");
        model.progress.equivalent_curves=31;
        assert(!details(model,{}).has("cpu_work"));
        model.progress={};
        const auto queued=ecmgui::task_display("ECM2=N/A,FFT2=128K,1,2,127,-1,100,4400000000,8");
        assert(queued.b2=="4400000000"&&details(model,queued).get("B2").text()==queued.b2);
        assert(ecmgui::task_display("ECM2=1,2,127,-1,100,\"99\"").b2.empty());
        assert(ecmgui::task_display("ECMSTAGE1=1,2,127,-1,100,8").b2.empty());
        model.stage2=true;
        auto& s=model.stage2_status;
        s.valid=true;s.sigma=18446744073709551614ull;s.curve_model="mont";s.param=0;
        s.d=22;s.p=5;s.b1=7;s.b2=101;s.save="private/path";
        const auto stage=details(model,{});
        assert(stage.get("sigma").type=='s'&&stage.get("sigma").text()=="18446744073709551614");
        assert(stage.get("param").text()=="0"&&stage.get("D").text()=="22"&&stage.get("P").text()=="5");
        assert(stage.get("B2").text()=="101"&&!stage.has("fft_length")&&stage.dump().find("private")==std::string::npos);
        s.curve_model="ed";assert(!details(model,{}).has("param"));
        s.apply(ecmgui::parse_line("real_shape: fft_length=2048 D=22 P=5").stage2);
        assert(details(model,{}).get("fft_length").text()=="2048");
        s.apply(ecmgui::parse_line("stage2_real: backend=gwpoly fft_length=4096 polymult_isa=AVX-512 fft_description=\"FMA3 FFT length 4K\"").stage2);
        assert(details(model,{}).get("fft_description").text()=="FMA3 FFT length 4K");
        assert(details(model,{}).get("polymult_isa").text()=="AVX-512");
        s.apply(ecmgui::parse_line("real_shape: ntt_length=1024 D=22 P=5").stage2);
        assert(!details(model,{}).has("fft_description")&&!details(model,{}).has("polymult_isa"));
        assert(!details(model,{}).has("fft_length")&&details(model,{}).get("ntt_length").text()=="1024");
        s.apply(ecmgui::parse_line("curve_start: 2/2 record=2 sigma=17 B1=20 curve_model=ed").stage2);
        assert(!details(model,{}).has("ntt_length"));
        s.phase="Giant points";s.batch=2;s.batches=8;s.batch_left=12.5;
        const auto timed=details(model,{});
        assert(timed.get("phase_key").text()=="giant"&&timed.get("phase_eta_s").scalar=="12.500000");
        s.batch_left=-1;
        assert(!details(model,{}).has("phase_eta_s"));
        ecmgui::ui::Stage2Timing timing;
        const auto placeholder=phase_segments(s,timing);
        assert(placeholder.items.size()==11&&!placeholder.items[0].has("seconds")&&!placeholder.items[0].has("source"));
        timing.seconds[0]=2;timing.sources[0]=1;
        timing.seconds[5]=6;timing.sources[5]=2;
        const auto segments=phase_segments(s,timing);
        assert(segments.items[0].get("source").text()=="previous"&&segments.items[0].get("weight").scalar=="0.250000");
        assert(segments.items[5].get("key").text()=="giant"&&segments.items[5].get("source").text()=="tune");
        assert(segments.items[5].get("seconds").scalar=="6.000000"&&segments.items[5].get("weight").scalar=="0.750000");
    }
    assert(!WorkerWeb::valid_token("Ab-12")&&WorkerWeb::valid_token("Ab-_12"));
    WSADATA data{};
    assert(WSAStartup(MAKEWORD(2,2),&data)==0);
    const auto reserve_address=[]{
        sockaddr_in address{};
        address.sin_family=AF_INET;
        address.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
        const SOCKET probe=socket(AF_INET,SOCK_STREAM,IPPROTO_TCP);
        assert(probe!=INVALID_SOCKET&&bind(probe,reinterpret_cast<const sockaddr*>(&address),sizeof(address))==0);
        int length=sizeof(address);
        assert(getsockname(probe,reinterpret_cast<sockaddr*>(&address),&length)==0);
        closesocket(probe);
        return address;
    };
    auto address=reserve_address();
    worker_web_session_contract();
    const auto folder=root/"worker-web";
    const auto tls_folder=root/"worker-web-tls";
    fs::create_directories(folder);
    fs::create_directories(tls_folder);
    const auto certificate=tls_folder/"worker-web.crt",key=tls_folder/"worker-web.key";
    worker_web_test_certificate(certificate,key);
    const WorkerWeb::TlsFiles files{certificate.u8string(),key.u8string()};

    WorkerWeb web(ecmgui_v2::classic_asset);
    std::string error;
    const auto token=WorkerWeb::generate_token();
    assert(!web.configure("0.0.0.0",ntohs(address.sin_port),token,WorkerWeb::TlsFiles{files.certificate,files.key+".missing"},error));
    assert(!web.running()&&!error.empty());
    assert(web.configure("0.0.0.0",ntohs(address.sin_port),token,files,error));
    assert(token.size()==64&&web.token()==token);
    const std::unique_ptr<SSL_CTX,decltype(&SSL_CTX_free)> client(SSL_CTX_new(TLS_client_method()),SSL_CTX_free);
    assert(client&&SSL_CTX_load_verify_locations(client.get(),files.certificate.c_str(),nullptr)==1);
    SSL_CTX_set_verify(client.get(),SSL_VERIFY_PEER,nullptr);
    const auto connect_to_web=[&]{
        const SOCKET connection=socket(AF_INET,SOCK_STREAM,IPPROTO_TCP);
        assert(connection!=INVALID_SOCKET);
        DWORD timeout=5000;
        assert(setsockopt(connection,SOL_SOCKET,SO_RCVTIMEO,reinterpret_cast<const char*>(&timeout),sizeof(timeout))==0);
        assert(connect(connection,reinterpret_cast<const sockaddr*>(&address),sizeof(address))==0);
        return connection;
    };
    {
        const auto connection=connect_to_web();
        constexpr std::string_view plaintext="GET / HTTP/1.1\r\nHost: localhost\r\n\r\n";
        assert(send(connection,plaintext.data(),static_cast<int>(plaintext.size()),0)==plaintext.size());
        char buffer[128];
        const int count=recv(connection,buffer,sizeof(buffer),0);
        assert(count<=0||std::string_view(buffer,count).find("HTTP/")==std::string_view::npos);
        closesocket(connection);
    }
    bool encrypted=true;
    const auto request=[&](const std::string& method,const std::string& path,const std::string& headers){
        const auto connection=connect_to_web();
        const std::unique_ptr<SSL,decltype(&SSL_free)> tls(encrypted?SSL_new(client.get()):nullptr,SSL_free);
        if(encrypted){
            assert(tls&&SSL_set1_host(tls.get(),"localhost")==1&&SSL_set_fd(tls.get(),static_cast<int>(connection))==1);
            assert(SSL_connect(tls.get())==1&&SSL_get_verify_result(tls.get())==X509_V_OK);
        }
        const auto payload=method+" "+path+" HTTP/1.1\r\nHost: localhost\r\n"+headers+"\r\n";
        const auto length=static_cast<int>(payload.size());
        assert((tls?SSL_write(tls.get(),payload.data(),length):send(connection,payload.data(),length,0))==length);
        std::string response;
        char buffer[2048];
        int count;
        while((count=tls?SSL_read(tls.get(),buffer,sizeof(buffer)):recv(connection,buffer,sizeof(buffer),0))>0)
            response.append(buffer,count);
        if(tls){
            assert(SSL_get_error(tls.get(),count)==SSL_ERROR_ZERO_RETURN);
            SSL_shutdown(tls.get());
        }else assert(count==0);
        closesocket(connection);
        return response;
    };
    std::string action="Origin: https://localhost\r\nX-ECM-Action: 1\r\n";
    const auto auth=[&](const std::string& value){return action+"Authorization: Bearer "+value+"\r\n";};
    const auto login=[&](const std::string& value){
        const auto response=request("POST","/api/session",auth(value));
        assert(response.find("204 No Content")!=response.npos);
        const auto prefix="Set-Cookie: "+std::string(ecmgui::WorkerWebSessions::cookie_name(encrypted))+"=";
        const auto start=response.find(prefix);
        assert(start!=response.npos&&response.find(value)==response.npos);
        const auto end=response.find(';',start);
        const auto attributes=encrypted?"; Path=/; Secure; HttpOnly; SameSite=Strict":"; Path=/api; HttpOnly; SameSite=Strict";
        assert(end==start+prefix.size()+64&&response.find(attributes,end)==end);
        assert((response.find("; Secure",end)!=response.npos)==encrypted);
        return "Cookie: "+response.substr(start+12,end-start-12)+"\r\n";
    };
    const auto home=request("GET","/","");
    assert(home.find("200 OK")!=home.npos&&home.find("/worker.js")!=home.npos);
    assert(request("GET","/worker.js","").find("/api/workers")!=std::string::npos);
    assert(request("GET","/worker.css","").find("200 OK")!=std::string::npos);
    assert(request("GET","/gui.js","").find("404 Not Found")!=std::string::npos);
    const auto lan_addresses=WorkerWeb::lan_ipv4_addresses();
    if(!lan_addresses.empty()){
        const auto loopback=address.sin_addr;
        assert(InetPtonA(AF_INET,lan_addresses.front().address.c_str(),&address.sin_addr)==1);
        assert(address.sin_addr.s_addr!=htonl(INADDR_ANY)&&address.sin_addr.s_addr!=loopback.s_addr);
        assert(request("GET","/","").find("200 OK")!=std::string::npos);
        address.sin_addr=loopback;
    }
    assert(request("GET","/api/workers","").find("200 OK")!=std::string::npos);
    assert(request("POST","/api/stop/all",auth(token)).find("401 Unauthorized")!=std::string::npos);
    assert(request("POST","/api/watch/on",action).find("401 Unauthorized")!=std::string::npos);
    assert(web.take_commands().empty());
    web.publish(R"({"workers":[{"id":1,"fraction":0.5}]})");
    assert(request("GET","/api/workers","").find(R"("fraction":0.5)")!=std::string::npos);
    assert(request("GET","/api/start/1","").find("405 Method Not Allowed")!=std::string::npos);
    const auto cookie=login(token);
    assert(request("GET","/api/session",cookie).find("204 No Content")!=std::string::npos);
    assert(request("POST","/api/stop/all",cookie+"Origin: https://example.org\r\nX-ECM-Action: 1\r\n").find("403 Forbidden")!=std::string::npos);
    assert(request("POST","/api/stop/all",cookie+action+"Content-Length: 1\r\n").find("400 Bad Request")!=std::string::npos);
    assert(request("POST","/api/start/1",cookie+action).find("202 Accepted")!=std::string::npos);
    assert(request("POST","/api/stop/all",cookie+action).find("202 Accepted")!=std::string::npos);
    const auto commands=web.take_commands();
    assert(commands.size()==2&&commands[0].action==WorkerWeb::Action::Start&&commands[0].worker==1);
    assert(commands[1].action==WorkerWeb::Action::StopAll);
    assert(request("POST","/api/logout",cookie+action).find("Max-Age=0")!=std::string::npos);
    assert(request("POST","/api/start/1",cookie+action).find("401 Unauthorized")!=std::string::npos);
    for(int attempt=0;attempt<5;++attempt)
        assert(request("POST","/api/session",auth("invalid")).find("401 Unauthorized")!=std::string::npos);
    assert(request("POST","/api/session",auth(token)).find("429 Too Many Requests")!=std::string::npos);
    assert(web.configure("0.0.0.0",ntohs(address.sin_port),token,std::nullopt,error));
    encrypted=false;
    action="Origin: http://localhost\r\nX-ECM-Action: 1\r\n";
    assert(request("GET","/api/workers","").find("200 OK")!=std::string::npos);
    assert(request("GET","/api/session",cookie).find("401 Unauthorized")!=std::string::npos);
    const auto plain_cookie=login(token);
    assert(request("POST","/api/start/1",plain_cookie+"Origin: https://localhost\r\nX-ECM-Action: 1\r\n").find("403 Forbidden")!=std::string::npos);
    assert(request("POST","/api/start/1",plain_cookie+action).find("202 Accepted")!=std::string::npos);
    assert(request("POST","/api/logout",plain_cookie+action).find("Max-Age=0")!=std::string::npos);
    assert(request("POST","/api/start/1",plain_cookie+action).find("401 Unauthorized")!=std::string::npos);
    web.stop();
    assert(!web.running()&&web.token().empty());
    address=reserve_address();
    const auto config=folder/"ecm.toml";
    write(config,"config_version=4\n[shared]\nworktodo_file=\"worktodo.txt\"\nworker_count=1\n"
        "[stage1]\ntarget=\"cpu\"\n[gui]\nstage1_exe=\""+fixture.generic_u8string()+"\"\n"
        "web_autostart=true\nweb_bind=\"127.0.0.1\"\nweb_port="+std::to_string(ntohs(address.sin_port))+
        "\n[worker.1]\nautostart=false\nextra_args='--scenario v2-checkpoint-stop'\n");
    write(folder/"worktodo.txt","[Worker #1]\nECMSTAGE1=1,2,127,-1,100,1\n");
    ecmgui_v2::UiState state;
    ecmgui_v2::App app(state,stdout);
    app.initialize(config.u8string(),true);
    assert(app.ready&&app.worker_web_token().size()==64);
    const auto saved_token=app.worker_web_token();
    assert(read(config).find("web_token = \""+saved_token+"\"")!=std::string::npos);
    const std::string app_cookie=login(saved_token), app_auth=app_cookie+action;
    app.tick();
    const auto snapshot=request("GET","/api/workers",app_auth);
    assert(snapshot.find(R"("can_start":true)")!=std::string::npos);
    assert(snapshot.find(R"("schema":3)")!=snapshot.npos&&snapshot.find(R"("details":{)")!=snapshot.npos);
    assert(snapshot.find(R"("alerts":[)")!=snapshot.npos);
    assert(snapshot.find(saved_token)==snapshot.npos&&snapshot.find("worktodo.txt")==snapshot.npos);
    const auto initial=request("GET","/api/performance","");
    assert(initial.find("200 OK")!=initial.npos&&initial.find(R"("devices":)")!=initial.npos);
    const auto timeout=GetTickCount64()+12000;
    std::string performance;
    do {
        Sleep(100);
        performance=request("GET","/api/performance","");
    } while (performance.find(R"("kind":"cpu")")==performance.npos && GetTickCount64()<timeout);
    assert(performance.find(R"("kind":"cpu")")!=performance.npos&&performance.find(R"("kind":"memory")")!=performance.npos);
    assert(performance.find(R"("commit_limit_mib":)")!=performance.npos);
    for(const auto* bad:{"","-1","1x","18446744073709551616","000000000000000000000"})
        assert(request("GET",std::string("/api/performance?after=")+bad,"").find("400 Bad Request")!=std::string::npos);
    const auto retained=request("GET","/api/performance?after=0","");
    assert(retained.find(R"("samples":[{)")!=retained.npos&&retained.find(R"("kind":"memory")")!=retained.npos);
    const auto after_restart=request("GET","/api/performance?after=18446744073709551615","");
    assert(after_restart.find(R"("samples":[{)")!=after_restart.npos);
    assert(performance.find(saved_token)==performance.npos&&performance.find("worktodo.txt")==performance.npos);
    assert(request("POST","/api/start/1",app_auth).find("202 Accepted")!=std::string::npos);
    const auto wait=[&](const auto& ready){
        const auto deadline=GetTickCount64()+12000;
        while(!ready()&&GetTickCount64()<deadline){app.tick();Sleep(10);}
        assert(ready());
    };
    wait([&]{const auto& worker=app.controller.workers().front();
        return worker.running()&&std::any_of(worker.raw.begin(),worker.raw.end(),[](const auto& line){return line.find("queue_owner: acquired")!=line.npos;});
    });
    assert(request("GET","/api/workers",app_auth).find(R"("can_stop":true)")!=std::string::npos);
    assert(request("POST","/api/watch/on",app_auth).find("202 Accepted")!=std::string::npos);
    app.tick();
    assert(app.task_watch_enabled()&&request("GET","/api/workers",app_auth).find(R"("task_watch":true)")!=std::string::npos);
    app.set_task_watch(false);
    app.tick();
    assert(request("GET","/api/workers",app_auth).find(R"("task_watch":false)")!=std::string::npos);
    app.set_task_watch(true);
    assert(request("POST","/api/watch/off",app_auth).find("202 Accepted")!=std::string::npos);
    app.tick();
    assert(!app.task_watch_enabled()&&request("GET","/api/workers",app_auth).find(R"("task_watch":false)")!=std::string::npos);
    assert(request("POST","/api/stop/1",app_auth).find("202 Accepted")!=std::string::npos);
    wait([&]{return !app.controller.busy();});
    const auto& logs=app.controller.workers().front().raw;
    assert(std::any_of(logs.begin(),logs.end(),[](const auto& line){return line.find("Checkpoint saved: v2 GUI stop event")!=line.npos;}));
    assert(app.load_config(config.u8string()));
    assert(app.worker_web_token()==saved_token&&request("GET","/api/session",app_cookie).find("401 Unauthorized")!=std::string::npos);
    const auto reloaded_cookie=login(saved_token);
    assert(app.regenerate_worker_web_token());
    assert(request("GET","/api/session",reloaded_cookie).find("401 Unauthorized")!=std::string::npos);
    assert(request("POST","/api/session",auth(saved_token)).find("401 Unauthorized")!=std::string::npos);
    const auto regenerated=app.worker_web_token();
    const std::string manual="T3st-_";
    auto edited=read(config);
    const auto position=edited.find(regenerated);
    assert(position!=edited.npos);edited.replace(position,regenerated.size(),manual);
    write(config,edited);
    assert(app.load_config(config.u8string())&&app.worker_web_token()==manual);
    assert(request("POST","/api/session",auth(regenerated)).find("401 Unauthorized")!=std::string::npos);
    const auto last_http_cookie=login(manual);
    assert(request("GET","/api/session",last_http_cookie).find("204 No Content")!=std::string::npos);
    edited=read(config);
    const auto gui_section=edited.find("[gui]");
    const auto tls_settings=edited.find('\n',gui_section);
    assert(tls_settings!=std::string::npos);
    edited.insert(tls_settings+1,"web_https=true\nweb_tls_cert=\"../worker-web-tls/worker-web.crt\"\n"
        "web_tls_key=\"../worker-web-tls/worker-web.key\"\n");
    write(config,edited);
    assert(app.load_config(config.u8string()));
    encrypted=true;
    action="Origin: https://localhost\r\nX-ECM-Action: 1\r\n";
    assert(request("GET","/api/session",last_http_cookie).find("401 Unauthorized")!=std::string::npos);
    assert(request("GET","/api/session",login(manual)).find("204 No Content")!=std::string::npos);
    std::cout<<"Worker web HTTP and HTTPS session contracts passed\n";
    WSACleanup();
}
static void generator_split(const fs::path& root) {
    const auto dir = root / "generator-split";
    fs::create_directories(dir);
    const auto cfg = dir / "ecm.toml", one = dir / "shared.txt", two = dir / u8"单独.txt";
    write(cfg, u8"config_version=4\n[shared]\nworker_count=4\nworktodo_file='shared.txt'\n"
               "[stage1]\ntarget='gpu'\n[worker.2]\nqueue_skip='stage1'\n"
               "[worker.4]\nworktodo_file='单独.txt'\n");
    write(one, "# shared\n[Worker #1]\n\nold1\n[Worker #3]\n \n\nold3\n\n");
    ecmgui_v2::UiState state;
    auto app = std::make_unique<ecmgui_v2::App>(state,stdout);
    app->initialize(cfg.u8string(),true);
    assert(app->ready && app->gen_workers == std::set<int>({1,3,4}));
    const char* input =
        "Pfactor=FFT2=64K,1,2,127,-1,70,1.5\nPminus1=N/A,1,2,131,-1,100,900,72\n"
        "Pminus1=1,2,137,-1,100,900\nPminus1=1,2,139,-1,100,0\n";
    app->gen_input.set_text(input);
    auto& bounds = app->gen_pm1.b2;
    bounds.ratio = "7";
    assert(!app->read_generator_ratio(bounds) && bounds.ratio=="7");
    write(cfg,read(cfg)+"\n[stage2]\nb2_ratio=20\n[primenet]\nlast_sync_utc='2026-01-01T00:00:00Z'\n");
    assert(!app->preview_generator());
    assert(app->reload_workflow(true) && app->gen_input.text()==input && !app->autostart_pending);
    assert(app->read_generator_ratio(bounds) && bounds.ratio=="20");
    const auto original = read(one);
    app->gen_worker = 5;
    assert(!app->preview_generator());
    app->gen_worker = 2;
    assert(!app->preview_generator());
    app->gen_split = true;
    app->gen_workers.insert(5);
    assert(!app->preview_generator());
    app->gen_workers.erase(5);
    assert(!app->preview_generator()); // Pfactor has no B1.
    app->gen_pm1.convert = false;
    assert(app->preview_generator() && app->gen_preview.text.find("Pfactor=FFT2=64K")!=std::string::npos);
    assert(!app->apply_generator() && read(one)==original && !fs::exists(two));
    app->gen_pm1.convert = true;
    app->gen_pm1.b1 = "50000";
    assert(app->preview_generator() && app->gen_batches.size()==2 &&
           app->gen_preview.segments.size()==3 && app->gen_preview.segments[0].lines.size()==2);
    app->gen_pm1.aid = ecmgui::AidMode::Remove;
    assert(!app->apply_generator() && read(one)==original);
    assert(app->preview_generator() && app->gen_preview.text.find("Pminus1=N/A,")==std::string::npos);
    app->gen_pm1.aid = ecmgui::AidMode::Keep;
    assert(app->preview_generator() && app->gen_preview.text.find("Pminus1=N/A,")!=std::string::npos);
    app->gen_workers.erase(3);
    assert(!app->apply_generator() && read(one)==original);
    app->gen_workers.insert(3);
    assert(app->preview_generator());
    bounds.mode=ecmgui::B2Mode::Ratio;
    assert(!app->apply_generator() && app->preview_generator() && app->gen_preview.b2_min==1000000);
    bounds.ratio="30";
    assert(!app->apply_generator());
    bounds.mode=ecmgui::B2Mode::Zero;
    assert(!app->apply_generator());
    assert(app->preview_generator());
    write(two, "[Worker #4]\n# external edit\n");
    assert(!app->apply_generator() && read(one)==original);
    assert(app->preview_generator());
    const auto sync = [&](const char* when) {
        ecm_config::TomlFile disk;
        std::string error;
        assert(disk.load(cfg.u8string(),error));
        disk.set("primenet","last_sync_utc",when);
        assert(disk.save(error));
    };
    sync("2026-01-01T01:00:00Z");
    assert(app->apply_generator() && !app->apply_generator());
    assert(app->config.get("primenet","last_sync_utc")=="2026-01-01T01:00:00Z");
    fs::last_write_time(cfg,fs::last_write_time(cfg)+std::chrono::seconds(2));
    assert(app->refresh_workflow());
    assert(app->edit_business("stage2","b2_ratio","31"));
    sync("2026-01-01T02:00:00Z");
    assert(app->read_generator_ratio(bounds) && bounds.ratio=="20");
    assert(app->config.dirty() && ecm_config::read_stage2(ecm_config::selected_entries(
        app->config.lines(),1,{"b2_ratio"},app->config_path)).b2_ratio==31);
    assert(app->save_business() && read(cfg).find("2026-01-01T02:00:00Z")!=std::string::npos);
    app->gen_split=true;
    assert(app->read_generator_ratio(bounds) && bounds.ratio=="31");
    auto changed=read(cfg);
    changed.insert(changed.find("[worker.4]")+10,"\nb2_ratio=23");
    write(cfg,changed);
    assert(!app->refresh_workflow());
    assert(app->reload_workflow(true) && app->gen_split && !app->gen_valid);
    assert(!app->read_generator_ratio(bounds) && bounds.ratio=="31");
    app->gen_workers={4};
    assert(app->read_generator_ratio(bounds) && bounds.ratio=="23");
    const auto baseline = app->config.workflow_source();
    assert(app->edit_business("stage2","b2_ratio","50"));
    auto conflict = read(cfg);
    const auto key = conflict.find("b2_ratio=31");
    assert(key != conflict.npos);
    conflict.replace(key,11,"b2_ratio=41");
    write(cfg,conflict);
    std::string guard_error;
    assert(!app->config.save(guard_error,&baseline) && !app->save_business());
    assert(read(cfg)==conflict && app->config.dirty());
    assert(!app->reload_workflow() && app->config.dirty());
    assert(app->reload_workflow(true) && !app->config.dirty());
    assert(app->gen_workers==std::set<int>({4}) && app->gen_input.text()==input);
    assert(read(one)=="# shared\n[Worker #1]\nold1\nPminus1=FFT2=64K,1,2,127,-1,50000,0\n"
           "Pminus1=1,2,139,-1,50000,0\n\n[Worker #3]\nold3\nPminus1=N/A,1,2,131,-1,50000,0\n\n");
    assert(read(two)=="[Worker #4]\n# external edit\nPminus1=1,2,137,-1,50000,0\n\n");
    app->gen_workers={1,3};
    app->gen_input.set_text(std::string("#")+std::string(70000,'x')+"\nPRP=1,2,127,-1");
    assert(app->preview_generator() && app->gen_preview.output_count()==1);
    app->gen_input.set_text("PRP=1,2,131,-1");
    assert(!app->apply_generator());
    app->gen_input.set_text("PRP=FFT2=128K,1,2,127,-1\nPRPDC=1,2,137,-1\n");
    assert(app->preview_generator() && app->gen_batches.size()==1 && app->gen_preview.output_count()==2);
    write(cfg, read(cfg)+"# changed after preview\n");
    assert(!app->apply_generator() && read(one).find("PRP=")==std::string::npos);
    assert(!app->preview_generator());
    assert(ecmgui::task_display("ECMSTAGE1=FFT=1M,1,2,127,-1,\"x.save\",0,0,4").curves==4);
    const auto display = ecmgui::task_display("Pminus1=N/A,FFT2=200K,1,2,127,-1,5e4,0");
    assert(display.valid && display.pm1 && display.mersenne_bits==127 && !display.has_aid);
    std::cout<<"{\"generator_split\":true,\"copy_only_pfactor\":true,\"multi_queue_preflight\":true}\n";
}
static void generator_while_running(const fs::path& root,const fs::path& fixture){
    const auto dir=root/"generator-running";fs::create_directories(dir);
    const auto cfg=dir/"ecm.toml",queue=dir/"worktodo.txt";
    write(cfg,"config_version=4\n[shared]\nworktodo_file=\"worktodo.txt\"\nworker_count=2\n"
              "[stage1]\ntarget=\"cpu\"\n[gui]\nstage1_exe=\""+fixture.generic_u8string()+"\"\n"
              "[worker.1]\nautostart=false\nextra_args='--scenario v2-checkpoint-stop'\n[worker.2]\nautostart=false\n[primenet]\nenabled=false\n");
    write(queue,"[Worker #1]\nECMSTAGE1=1,2,127,-1,100,1\n[Worker #2]\n");
    ecmgui_v2::UiState state;ecmgui_v2::App app(state,stdout);app.initialize(cfg.u8string(),true);
    assert(app.start(1));
    const auto wait=[&](const auto& done){const auto deadline=GetTickCount64()+15000;
        while(!done()&&GetTickCount64()<deadline){app.tick();Sleep(10);}assert(done());};
    wait([&]{for(const auto& line:app.controller.workers()[0].raw)
        if(line.find("queue_owner: acquired")!=line.npos)return true;return false;});
    app.gen_input.set_text("ECM2=1,2,137,-1,100,1,0\n");
    app.gen_options.use_recommended=false;app.gen_options.curves_fixed=4;app.gen_worker=2;
    assert(app.preview_generator());
    write(cfg,read(cfg)+"last_sync_utc='2026-01-01T03:00:00Z'\n");
    assert(app.reload_workflow() && app.controller.busy() && app.gen_valid);
    assert(app.apply_generator());
    assert(app.controller.busy()&&read(queue).find("ECMSTAGE1=",read(queue).find("[Worker #2]"))!=std::string::npos);
    app.gen_worker=1;
    assert(app.preview_generator());
    assert(app.apply_generator());
    assert(app.controller.busy());
    const auto appended=read(queue);
    const auto section2=appended.find("[Worker #2]");
    assert(section2!=appended.npos);
    assert(appended.substr(0,section2).find("ECMSTAGE1=1,2,127,-1,100,1")!=appended.npos);
    assert(appended.substr(0,section2).find("ECMSTAGE1=1,2,137,-1,")!=appended.npos);
    assert(appended.find("ECMSTAGE1=1,2,137,-1,",section2)!=appended.npos);
    write(cfg,read(cfg)+"\n[stage2]\nb2_ratio=45\n");
    assert(!app.reload_workflow(true) && app.controller.busy());
    app.controller.request_stop(1);wait([&]{return !app.controller.busy();});
    std::cout<<"{\"generator_while_running\":true,\"append_to_active_worker\":true}\n";
}
// Run with a locking worker whose protocol-query API is deliberately disabled.
static void no_protocol_probe(const fs::path& root,const fs::path& fixture){
    const auto dir=root/"no-protocol";fs::create_directories(dir);
    const auto probe=dir/"unexpected-probe.txt",queue=dir/"worktodo.txt",cfg=dir/"ecm.toml";
    assert(_putenv_s("ECM_TEST_PROTOCOL_PROBE",probe.u8string().c_str())==0);
    const auto setup=[&](const std::string& args,bool autostart=false,const fs::path& exe=fs::path{}){
        write(queue,"[Worker #1]\nECMSTAGE1=1,2,127,-1,100,1\n");
        write(cfg,"config_version=4\n[shared]\nworktodo_file=\"worktodo.txt\"\n[stage1]\ntarget=\"cpu\"\n[gui]\nstage1_exe=\""+(exe.empty()?fixture:exe).generic_u8string()+"\"\nstage2_exe=\""+fixture.generic_u8string()+"\"\n[worker.1]\nautostart="+(autostart?"true":"false")+"\nextra_args='"+args+"'\n");
    };
    const auto wait=[&](ecmgui_v2::App& app,const auto& done){
        const auto deadline=GetTickCount64()+15000;
        while(!done()&&GetTickCount64()<deadline){app.tick();Sleep(10);}assert(done());
    };
    const auto acquired=[](const ecmgui_v2::App& app){
        for(const auto& line:app.controller.workers()[0].raw)if(line.find("queue_owner: acquired")!=line.npos)return true;
        return false;
    };
    setup("--scenario v2-checkpoint-stop");
    {ecmgui_v2::UiState state;ecmgui_v2::App app(state,stdout);app.initialize(cfg.u8string(),true);
     // A real worker owner blocks dispatch even without the query handshake.
     {ecm_queue::OwnerLease owner(queue.u8string(),1);assert(!app.start(1));}
     {ecm_queue::OwnerLease gui(queue.u8string(),1,".gui-control.lock");assert(!app.start(1));}
     assert(app.start(1));wait(app,[&]{return acquired(app);});
     ecmgui_v2::UiState second_state;ecmgui_v2::App second(second_state,stdout);second.initialize(cfg.u8string(),true);assert(!second.start(1));
     app.controller.request_stop(1);wait(app,[&]{return !app.controller.busy();});}
    setup("--scenario v2-checkpoint-stop",true);
    {ecmgui_v2::UiState state;ecmgui_v2::App app(state,stdout);app.initialize(cfg.u8string(),true);app.tick();wait(app,[&]{return acquired(app);});
     app.controller.request_stop(1);wait(app,[&]{return !app.controller.busy();});}
    setup("--scenario ok --lines 0");
    {ecmgui_v2::UiState state;ecmgui_v2::App app(state,stdout);app.initialize(cfg.u8string(),true);assert(!app.controller.workers()[0].stage2);
     write(queue,"[Worker #1]\nECMSTAGE2=1,2,137,-1,\"ed_m137.save\",0,0,10\n");
     assert(app.start(1)&&app.controller.workers()[0].stage2);wait(app,[&]{return acquired(app)&&!app.controller.busy();});}
    setup("--scenario crash-once --lines 0 --marker \""+(dir/"crashed-once").generic_u8string()+"\"");
    {ecmgui_v2::UiState state;ecmgui_v2::App app(state,stdout);app.initialize(cfg.u8string(),true);assert(app.start(1));
     wait(app,[&]{return app.controller.workers()[0].restarts()==1&&!app.controller.busy();});}
    for(const auto& exe:{dir/"missing.exe",dir/"invalid.exe"}){
        if(exe.filename()=="invalid.exe")write(exe,"not an executable");setup("",false,exe);
        ecmgui_v2::UiState state;ecmgui_v2::App app(state,stdout);app.initialize(cfg.u8string(),true);
        assert(!app.start(1)&&app.status.find("CreateProcessW failed")!=app.status.npos);
    }
    assert(!fs::exists(probe));assert(_putenv_s("ECM_TEST_PROTOCOL_PROBE","")==0);
    std::cout<<"{\"no_protocol_probe\":true,\"manual_autostart_restart_stage_switch\":true,\"queue_locks_preserved\":true,\"spawn_errors_preserved\":true}\n";
}
static void task_watch_dispatch(const fs::path& root,const fs::path& fixture){
    const auto dir=root/"task-watch";
    fs::create_directories(dir);
    const auto cfg=dir/"ecm.toml",queue=dir/"worktodo.txt";
    const std::string header="[Worker #1]\n";
    const std::string task="ECMSTAGE1=1,2,127,-1,100,1\n";
    write(queue,header);
    write(cfg,"config_version=4\n[shared]\nworktodo_file=\"worktodo.txt\"\n[stage1]\ntarget=\"cpu\"\n[gui]\nstage1_exe=\""+
        fixture.generic_u8string()+"\"\n[worker.1]\nautostart=false\nextra_args='--scenario v2-checkpoint-stop'\n");
    ecmgui_v2::UiState state;
    ecmgui_v2::App app(state,stdout);
    app.initialize(cfg.u8string(),true);
    const auto worker=[&]() -> const ecmgui::WorkerView& {return app.controller.workers().front();};
    const auto running=[&]{return worker().running();};
    const auto stopped=[&]{return !app.controller.busy()&&!worker().stop_requested;};
    const auto wait=[&](const auto& done){
        const auto deadline=GetTickCount64()+10000;
        while(!done()&&GetTickCount64()<deadline){app.tick();Sleep(10);}
        assert(done());
    };
    const auto owner_acquisitions=[&]{
        size_t count=0;
        for(const auto& line:worker().raw)
            if(line.find("queue_owner: acquired")!=line.npos)++count;
        return count;
    };
    const auto base=GetTickCount64();
    constexpr unsigned long long interval=5*60*1000;
    assert(!app.task_watch_enabled());
    app.set_task_watch(true);
    app.poll_task_watch(base);
    assert(!running());

    // A changed queue triggers immediately, but its owner can block dispatch.
    {
        ecm_queue::OwnerLease owner(queue.u8string(),1);
        write(queue,header+task);
        app.poll_task_watch(base+1000);
        assert(!running()&&app.status.find("queue")!=app.status.npos);
    }
    app.poll_task_watch(base+2000);
    assert(!running());
    write(queue,header+task+"\n");
    app.poll_task_watch(base+3000);
    assert(running());
    wait([&]{return owner_acquisitions()==1;});

    app.stop_worker(1);
    wait(stopped);
    app.poll_task_watch(base+interval);
    assert(app.task_watch_enabled()&&!running());
    assert(app.start(1));
    wait([&]{return owner_acquisitions()==2;});
    app.stop_all();
    wait(stopped);
    app.poll_task_watch(base+2*interval);
    assert(!app.task_watch_enabled()&&!running());

    // Without a second edit, the five-minute scan retries a previously busy queue.
    app.set_task_watch(true);
    app.status.clear();
    {
        ecm_queue::OwnerLease owner(queue.u8string(),1);
        app.poll_task_watch(base+3*interval);
        assert(!running()&&app.status.find("queue")!=app.status.npos);
    }
    app.poll_task_watch(base+4*interval);
    assert(running());
    wait([&]{return owner_acquisitions()==3;});
    app.stop_all();
    wait(stopped);
    std::cout<<"{\"task_watch\":true,\"queue_change\":true,\"periodic_scan\":true,\"queue_owner_respected\":true,\"safe_stop_respected\":true}\n";
}
static void pause_schedule_rules(){
    ecmgui::PauseSchedule schedule;
    ecmgui::PauseScheduleError error;
    assert(schedule.parse({"[1,3-4], 1-5, 08:30-12:00|13:00-17:30", "2, Mon, 08:30-09:30", "#5, 7, 22:00-02:00"},error));
    std::vector<ecmgui::PauseWorker> workers{{1,true},{2,true},{3,true},{4,true},{5,false},{6,true}};
    assert(schedule.paused_workers(0,509,workers).empty());
    assert((schedule.paused_workers(0,510,workers)==std::set<int>{1,2,3,4,6}));
    workers[1].active=false;
    workers[4].active=true;
    assert((schedule.paused_workers(0,511,workers)==std::set<int>{1,2,3,4,6}));
    assert((schedule.paused_workers(0,570,workers)==std::set<int>{1,3,4}));
    assert(schedule.paused_workers(0,720,workers).empty());
    assert((schedule.paused_workers(0,780,workers)==std::set<int>{1,3,4}));
    assert((schedule.paused_workers(6,22*60,workers)==std::set<int>{5}));
    assert((schedule.paused_workers(0,119,workers)==std::set<int>{5}));
    assert(schedule.paused_workers(0,120,workers).empty());
    assert(schedule.parse({",, 03:00-04:00"},error));
    assert(schedule.paused_workers(6,180,workers).size()==workers.size());
    assert(schedule.parse({"*,Tue|4,*"},error));
    assert(schedule.paused_workers(3,0,workers).size()==workers.size());
    assert(!schedule.parse({"#2","[],*,*"},error)&&error.item==2&&error.group==ecmgui::PauseScheduleError::Worker);
    assert(!schedule.parse({"1,8,*"},error)&&error.group==ecmgui::PauseScheduleError::Weekday);
    assert(!schedule.parse({"1,1,08:00-08:00"},error)&&error.group==ecmgui::PauseScheduleError::Time);
    assert(schedule.parse({"foo bar, [1, 3-4], 1, 08 : 30 - 09:00"},error));
    assert(!schedule.needs_applications(0,509)&&schedule.needs_applications(0,510));
    assert(schedule.paused_workers(0,510,workers,{LR"(C:\other.exe)"}).empty());
    for (const std::wstring& path : {LR"(c:\foobar.exe)", LR"(C:\FOOBAR\name.exe)", LR"(C:\myFoo Barprog.exe)"})
        assert((schedule.paused_workers(0,510,workers,{path})==std::set<int>{1,3,4}));
    assert(schedule.paused_workers(0,540,workers,{LR"(C:\FOOBAR\name.exe)"}).empty());
    assert(schedule.paused_workers(0,510,workers).empty());
    for (const std::string row : {"*,1,*,*", "*, 1, *, *   "}) {
        assert(schedule.parse({row},error)&&!schedule.needs_applications(0,510));
        assert((schedule.paused_workers(0,510,workers)==std::set<int>{6}));
    }
}
static void scheduled_worker_dispatch(const fs::path& root,const fs::path& fixture){
    const auto dir=root/"pause-schedule";
    fs::create_directories(dir);
    const auto cfg=dir/"ecm.toml",queue=dir/"worktodo.txt";
    write(queue,"[Worker #1]\nECMSTAGE1=1,2,127,-1,100,1\n[Worker #2]\nECMSTAGE1=1,2,137,-1,100,1\n");
    const auto args="\nautostart=false\nextra_args='--scenario v2-checkpoint-stop'\n";
    write(cfg,"config_version=4\n[shared]\nworktodo_file=\"worktodo.txt\"\nworker_count=2\n[stage1]\ntarget=\"cpu\"\n[gui]\nstage1_exe=\""+
        fixture.generic_u8string()+"\"\npause_schedule = [\n  '#1, 1, 08:30-09:00', # preserve rule note\n] # preserve schedule note\n[worker.1]"+args+"[worker.2]"+args);

    // Computation readers accept the GUI array and ignore its scheduling semantics.
    for(const auto mode:{ecm_config::TomlReadMode::Computation,ecm_config::TomlReadMode::Stage1,ecm_config::TomlReadMode::Stage2}){
        std::vector<ecm_config::TomlLine> lines;
        assert(ecm_config::read_toml(cfg.u8string(),lines,mode));
    }
    ecmgui_v2::UiState state;
    ecmgui_v2::App app(state,stdout);
    app.initialize(cfg.u8string(),true);
    assert(app.ready);
    SYSTEMTIME time{};time.wDayOfWeek=1;time.wHour=8;time.wMinute=29;
    const auto worker=[&](int i) -> const ecmgui::WorkerView& {return app.controller.workers().at(i-1);};
    const auto wait=[&](const auto& done){
        const auto deadline=GetTickCount64()+10000;
        while(!done()&&GetTickCount64()<deadline){app.tick(time);Sleep(10);}
        assert(done());
    };
    const auto acquired=[&](int i,int count){
        for(const auto& line:worker(i).raw)if(line.find("queue_owner: acquired")!=line.npos)--count;
        return count==0;
    };
    app.tick(time);
    assert(app.start(1));
    wait([&]{return acquired(1,1);});
    time.wMinute=30;
    app.set_task_watch(true);
    app.tick(time);
    wait([&]{return !worker(1).running()&&!worker(1).stop_requested&&acquired(2,1);});
    assert(!app.start(1)&&worker(2).running()&&app.task_watch_enabled());
    app.stop_worker(2);
    wait([&]{return !worker(2).running()&&!worker(2).stop_requested;});
    time.wHour=9;time.wMinute=0;
    app.tick(time);
    wait([&]{return acquired(1,2);});
    assert(!worker(2).running());
    const auto before=read(cfg);
    assert(!app.save_pause_schedule({"#2,8,*"})&&read(cfg)==before);
    assert(app.save_pause_schedule({"#1, Mon, 09:00-09:30"}));
    const auto saved=read(cfg);
    assert(saved.find("# preserve rule note")!=saved.npos&&saved.find("# preserve schedule note")!=saved.npos);
    app.tick(time);
    wait([&]{return !worker(1).running()&&!worker(1).stop_requested;});
    app.stop_all();
    time.wMinute=30;
    app.tick(time);
    assert(!worker(1).running()&&!worker(2).running()&&!app.task_watch_enabled());
    assert(app.load_config(cfg.u8string()));
    assert((ecm_config::toml_string_array(app.config.get("gui","pause_schedule"))==std::vector<std::string>{"#1, Mon, 09:00-09:30"}));

    // Only the directory name matches. Keep the clock in the same minute for both polls.
    const std::string rule="ecm pause foobar, #1, *, *";
    assert(app.save_pause_schedule({rule}));
    app.tick(time);
    assert(app.start(1));
    wait([&]{return acquired(1,1);});
    const auto program=dir/"ECM Pause FooBar"/"name.exe";
    fs::create_directories(program.parent_path());
    fs::copy_file(fixture,program);
    auto command=L"\""+program.wstring()+L"\" --scenario hang --lines 0";
    STARTUPINFOW startup{};startup.cb=sizeof(startup);
    PROCESS_INFORMATION process{};
    assert(CreateProcessW(program.c_str(),command.data(),nullptr,nullptr,FALSE,CREATE_NO_WINDOW,
                          nullptr,nullptr,&startup,&process));
    CloseHandle(process.hThread);
    wait([&]{return !worker(1).running()&&!worker(1).stop_requested;});
    assert(!app.start(1)&&!app.task_watch_enabled());
    assert(TerminateProcess(process.hProcess,0));
    assert(WaitForSingleObject(process.hProcess,5000)==WAIT_OBJECT_0);
    CloseHandle(process.hProcess);
    wait([&]{return acquired(1,2);});
    app.stop_all();
    wait([&]{return !app.controller.busy()&&!worker(1).stop_requested;});
    std::cout<<"{\"pause_schedule\":true,\"task_watch_obeys_pause\":true,\"only_scheduled_worker_resumed\":true,\"toml_round_trip\":true,\"application_path_pause_and_resume_same_minute\":true}\n";
}
static void worker_breaker_recovery(const fs::path& root,const fs::path& fixture){
    const auto dir=root/"breaker-recovery";fs::create_directories(dir);
    const auto cfg=dir/"ecm.toml",queue=dir/"worktodo.txt",fixed=dir/"fault-fixed";
    const std::string queued="[Worker #1]\nECMSTAGE1=1,2,127,-1,100,1\n";
    write(queue,queued);
    write(cfg,"config_version=4\n[shared]\nworktodo_file=\"worktodo.txt\"\n[gui]\nstage1_exe=\""+fixture.generic_u8string()+
        "\"\n[worker.1]\nautostart=true\nextra_args='--scenario v2-recover-after-breaker --marker \""+
        fixed.generic_u8string()+"\"'\n");
    ecmgui_v2::UiState state;
    ecmgui_v2::App app(state,stdout);app.initialize(cfg.u8string(),true);
    const auto worker=[&]() -> const ecmgui::WorkerView& {return app.controller.workers().at(0);};
    const auto wait=[&](ecmgui::WorkerRunState expected){
        const auto deadline=GetTickCount64()+20000;
        do {app.tick();if(worker().state()==expected)return;Sleep(10);}while(GetTickCount64()<deadline);
        assert(false);
    };
    wait(ecmgui::WorkerRunState::Error);
    assert(worker().breaker_tripped()&&worker().restarts()==2&&!app.controller.busy());
    assert(worker().state_text().find("INPUT[config]\nfile=fixture.toml:31\nworker=1\nkey=stage1_cpu_memory_mib\nvalue=-1\ninvalid budget\nexpected nonnegative integer")!=std::string::npos);
    write(fixed,"ready");
    app.set_task_watch(true);
    app.poll_task_watch(GetTickCount64());
    assert(worker().breaker_tripped()&&!app.controller.busy());
    app.set_task_watch(false);
    assert(!app.start(1,ecmgui::WorkerStart::Automatic));
    {ecm_queue::OwnerLease owner(queue.u8string(),1);assert(!app.start(1));}
    {ecm_queue::OwnerLease control(queue.u8string(),1,".gui-control.lock");app.start_all();}
    assert(worker().breaker_tripped()&&worker().restarts()==2&&!app.controller.busy());
    assert(app.start(1));
    wait(ecmgui::WorkerRunState::QueueEmpty);
    assert(!worker().breaker_tripped()&&worker().restarts()==0);

    fs::remove(fixed);
    app.start_all();
    wait(ecmgui::WorkerRunState::Error);
    assert(worker().breaker_tripped()&&worker().restarts()==2);
    write(fixed,"ready");
    app.start_all();
    wait(ecmgui::WorkerRunState::QueueEmpty);
    assert(!worker().breaker_tripped()&&worker().restarts()==0&&read(queue)==queued);
    std::cout<<"{\"worker_breaker_manual_recovery\":true,\"start_all_recovery\":true,\"retry_budget_reset\":true,\"queue_locks_preserved\":true}\n";
}
static void stage2_raw_times(const fs::path& root,const fs::path& fixture){
    const auto dir=root/"stage2-raw";fs::create_directories(dir);
    const auto cfg=dir/"ecm.toml";
    write(dir/"worktodo.txt","[Worker #1]\nECMSTAGE2=1,2,137,-1,\"fixture.save\",0,0,4\n");
    write(cfg,"config_version=4\n[shared]\nworktodo_file=\"worktodo.txt\"\n[gui]\nstage2_exe=\""+fixture.generic_u8string()+"\"\n[worker.1]\nautostart=false\nextra_args=\"--scenario v2-stage2-raw-times\"\n");
    const auto drain=[](auto& controller,const auto& tick){
        const auto deadline=GetTickCount64()+5000;
        while(controller.busy()&&GetTickCount64()<deadline){tick();Sleep(10);}assert(!controller.busy());
    };
    {ecmgui_v2::UiState state;ecmgui_v2::App app(state,stdout);app.initialize(cfg.u8string(),true);assert(app.start(1));
     drain(app.controller,[&]{app.tick();});const auto& worker=app.controller.workers()[0];
     assert(worker.hist_s_per_curve==(std::vector<float>{10,30,5}));
     assert(worker.progress.s_per_curve==5&&worker.progress.eta_s==5);
     const auto shown=ecmgui_v2::ui::worker_progress(worker,false);assert(shown.speed=="5.00"&&shown.eta=="5 s");}
    // The original GUI retains its existing presentation policy.
    {ecm_config::TomlFile config;std::string error;assert(config.load(cfg.u8string(),error));ecmgui::WorkerController legacy(config);
     ecmgui::WorkerSettings settings;settings.ini_path=cfg.u8string();settings.stage2_exe=fixture.u8string();settings.num_workers=1;
     legacy.configure(settings);legacy.suppress_autostart();assert(legacy.start(1));drain(legacy,[&]{legacy.tick();});
     assert(legacy.workers()[0].hist_s_per_curve==(std::vector<float>{10,20,15}));}
    std::cout<<"{\"stage2_raw_history\":true,\"raw_display_and_eta\":true,\"legacy_average_preserved\":true}\n";
}
static void stage2_paired_views(const fs::path& root,const fs::path& fixture){
    const auto dir=root/"stage2-paired";fs::create_directories(dir);
    const auto cfg=dir/"ecm.toml";
    write(dir/"worktodo.txt","[Worker #1]\nECMSTAGE2=1,2,137,-1,\"fixture.save\",0,0,5\n");
    write(cfg,"config_version=4\n[shared]\nworktodo_file=\"worktodo.txt\"\n[gui]\nstage2_exe=\""+fixture.generic_u8string()+
        "\"\n[worker.1]\nautostart=false\nextra_args=\"--scenario v2-stage2-paired\"\n");
    ecmgui_v2::UiState state;
    ecmgui_v2::App app(state,stdout);app.initialize(cfg.u8string(),true);assert(app.start(1));
    const auto worker=[&]() -> const ecmgui::WorkerView& {return app.controller.workers()[0];};
    const auto wait=[&](const auto& predicate){
        const auto deadline=GetTickCount64()+5000;
        do{app.tick();if(predicate())return;Sleep(10);}while(GetTickCount64()<deadline);
        assert(false);
    };
    wait([&]{return worker().stage2_status.curves.size()==3;});
    const auto& status=worker().stage2_status;
    const auto shown=status.visible_curves();
    assert(shown.size()==2&&shown[0]->current==2&&shown[1]->current==3);
    assert(status.done==1&&shown[0]->batch==2&&shown[0]->bits==318&&shown[1]->batch==0);
    assert(shown[0]->phase=="Giant points"&&shown[1]->phase=="Generate and normalize baby points");
    assert(ecmgui_v2::ui::worker_progress(worker(),false).eta=="--");
    auto* context=ImGui::CreateContext();auto& io=ImGui::GetIO();io.IniFilename=nullptr;io.DisplaySize={1500,850};io.DeltaTime=1.f/60;
    ecmgui_v2::ui::Settings style;ecmgui_v2::ui::Fonts fonts;
    auto* font=io.Fonts->AddFontDefault();fonts.body=fonts.mono=font;io.Fonts->Build();
    for(int i=0;i<2;++i){
        ImGui::NewFrame();ImGui::SetNextWindowPos({0,0});ImGui::SetNextWindowSize({1500,850});
        ImGui::Begin("paired-workspace");app.draw_page(style,fonts,0);ImGui::End();ImGui::Render();
    }
    const auto& summary=app.worker_summary_texts.at(1);
    assert(summary.find("Curve #")==summary.npos);
    assert(summary.find("Edwards  B1=20  B2=50*B1=1,000  sigma=17  D=210  P=24")!=summary.npos);
    assert(summary.find("Edwards  B1=20  B2=55*B1=1,100  sigma=18  D=330  P=40")!=summary.npos);
    assert(summary.find("sigma=19")==summary.npos);
    assert(ecmgui_v2::ui::stage2_curve_label(*shown[0],false)=="Curve #2 / 5");
    const auto first=summary.find('\n');
    const auto second=summary.find('\n',first+1);
    const auto third=summary.find('\n',second+1);
    assert(summary.substr(first+1,second-first-1).find("Edwards  B1=")==0);
    assert(summary.substr(second+1,third-second-1)==
           "gwpoly  |  Estimated stage1 time = 27.46 sec, stage2 time = 19.03 sec, runtime ratio: 0.693x");
    assert(summary.find("\neds-gw  |  Estimated stage1 time = ")!=summary.npos);
    assert(summary.find("Phase:")==summary.npos&&std::count(summary.begin(),summary.end(),'\n')==4);
    ImGui::DestroyContext(context);
    wait([&]{return status.done==4&&status.workers==1;});
    assert(status.visible_curves().size()==1&&status.visible_curves().front()->current==5&&status.progress().eta_s<0);
    wait([&]{return !app.controller.busy();});
    // Parallel queue rates take precedence over individual active times (12 and 5).
    assert(worker().hist_s_per_curve == (std::vector<float>{8, 10.5f, 7.5f, 3}));
    assert(status.done==5&&status.progress().eta_s==0&&status.curves.empty());
    const auto& log=app.controller.task_log();
    assert(log.size()==2 && !log.front().completed && log.back().completed==1);
    std::cout<<"{\"stage2_parallel_views\":true,\"pipeline_hidden\":true,\"serial_fallback\":true,\"all_curve_samples\":true}\n";
}
static void watched_stage2_log(const fs::path& root,const fs::path& fixture) {
    const auto dir=root/"watch-stage2-log";fs::create_directories(dir);
    const auto cfg=dir/"ecm.toml",queue=dir/"worktodo.txt",marker=dir/"claim";
    write(queue,"[Worker #1]\n");
    write(cfg,"config_version=4\n[shared]\nworktodo_file='worktodo.txt'\n[gui]\nstage2_exe='"+fixture.generic_u8string()+
        "'\n[worker.1]\nautostart=false\nextra_args='--scenario v2-watch-stage2-log --marker \""+marker.generic_u8string()+"\"'\n");
    ecmgui_v2::UiState state;
    ecmgui_v2::App app(state,stdout);app.initialize(cfg.u8string(),true);
    app.set_task_watch(true);
    const auto base=GetTickCount64();
    app.poll_task_watch(base);
    assert(!app.controller.busy());
    write(queue,"[Worker #1]\nECMSTAGE2=1,2,16879,-1,\"ed_m16879.save\",0,0,1\n");
    ecmgui::WorkerSnapshots snapshots;
    snapshots.reset();
    ecmgui::WorkerDisplay display;
    const auto sample=[&]{
        const auto label=[](const auto&){return std::string{};};
        return snapshots.build(app,display,GetTickCount64(),{ecmgui_v2::ui::text,false},label,label);
    };
    const auto probe=[&](unsigned round,size_t expected){
        app.poll_task_watch(base+2000+round*300000ULL);
        assert(app.controller.busy());
        if(round%2) sample(); // Alternate visible restarts and probes completed entirely between samples.
        const auto deadline=GetTickCount64()+5000;
        while(app.controller.busy()&&GetTickCount64()<deadline){app.tick();Sleep(10);}
        assert(!app.controller.busy());
        const auto snapshot=sample();
        const auto& alerts=snapshot.get("alerts").items;
        std::cout<<"watch: probe "<<round<<", empty notifications "<<alerts.size()<<std::endl;
        assert(alerts.size()==expected);
        assert(alerts.back().get("worker").scalar=="1" && alerts.back().get("kind").text()=="empty");
    };
    probe(0,1);
    probe(1,1);
    probe(2,1);
    assert(app.controller.task_log().empty());
    assert(app.controller.workers().front().progress_lines==3); // Diagnostics include all three queue summaries.
    write(marker,"ready");
    probe(3,2);
    const auto& log=app.controller.task_log();
    assert(log.size()==2 && !log.front().completed && log.back().completed==1);
    for(const auto& entry:log) {
        assert(entry.task=="ECM Stage2 M16879");
        std::string stamp,plain;
        ecmgui::split_timestamp("["+entry.timestamp+"] event",stamp,plain);
        assert(stamp.size()==19 && stamp==entry.timestamp && plain=="event");
    }
    const auto& events=app.controller.workers().front().events;
    assert(std::find(events.begin(),events.end(),"task_done: requested=1 available=1 completed=1")!=events.end());
    std::cout<<"watch: Stage2 start and completion timestamped, original events unchanged\n";
}
static void manager_task_log(const fs::path& root,const fs::path& fixture) {
    watched_stage2_log(root,fixture);
    {
        const auto folder=root/"handoff-watch";
        fs::create_directories(folder);
        const auto cfg=folder/"ecm.toml", queue=folder/"worktodo.txt";
        const std::string one="[Worker #1]\nECMSTAGE2N=\"first.save\",0,0,1\n";
        write(queue,one);
        write(cfg,"config_version=4\n[shared]\nworker_count=2\nworktodo_file='worktodo.txt'\n"
            "[stage1]\nhandoff_workers='1-2'\nhandoff_rebalance=true\n[gui]\nstage2_exe='"+fixture.generic_u8string()+
            "'\n[worker.1]\nautostart=false\n[worker.2]\nautostart=false\nextra_args='--scenario v2-watch-stage2-log'\n");
        ecmgui_v2::UiState state;
        ecmgui_v2::App app(state,stdout);
        app.initialize(cfg.u8string(),true);
        app.set_task_watch(true);
        app.stop_worker(1);
        const auto base=GetTickCount64();
        app.poll_task_watch(base);
        assert(!app.controller.busy());
        const auto two=one+"ECMSTAGE2N=\"second.save\",1200,0,1\n\n[Worker #2]\n";
        write(queue,two);
        app.poll_task_watch(base+2000);
        const auto& workers=app.controller.workers();
        assert(!workers[0].running() && workers[1].stage2 && workers[1].running());
        const auto deadline=GetTickCount64()+5000;
        while(app.controller.busy()&&GetTickCount64()<deadline){app.tick();Sleep(10);}
        assert(!app.controller.busy() && read(queue)==two);
        app.stop_worker(2);
        write(queue,two+"\n");
        app.poll_task_watch(base+4000);
        assert(!app.controller.busy());
        std::cout<<"watch: idle Stage2 dispatch, paused source, paused receiver, read-only GUI\n";
    }
    const auto dir=root/"manager-log";fs::create_directories(dir);
    const auto cfg=dir/"ecm.toml";
    write(dir/"worktodo.txt","[Worker #1]\nECMSTAGE1=1,2,127,-1,100,1\n");
    write(cfg,"config_version=4\n[shared]\nworktodo_file='worktodo.txt'\n[gui]\nstage1_exe='"+fixture.generic_u8string()+
        "'\n[worker.1]\nautostart=false\nextra_args='--scenario v2-manager-log'\n");
    ecmgui_v2::UiState state;
    ecmgui_v2::App app(state,stdout);app.initialize(cfg.u8string(),true);assert(app.start(1));
    const auto deadline=GetTickCount64()+5000;
    while(app.controller.busy()&&GetTickCount64()<deadline){app.tick();Sleep(10);}
    assert(!app.controller.busy());
    const auto& log=app.controller.task_log();
    assert(log.size()==4 && log[0].timestamp=="2026-01-01 10:00:00");
    assert(log[1].timestamp=="2026-01-01 10:00:15");
    assert(log[2].timestamp.size()==19 && log[3].timestamp.size()==19);
    assert(log[0].task=="ECM Stage1 M127" && log[2].task=="PRP-CF M29");
    for(size_t i=0;i<4;++i) {
        assert(log[i].worker==1 && log[i].completed==static_cast<long long>(i%2));
        assert(log[i].task==log[i/2*2].task);
    }
    const auto& worker=app.controller.workers().front();
    assert(worker.tasks_done==2 && worker.progress_lines>=29 && worker.raw.size()>29);
    std::cout<<"manager task starts and completions only, worker output preserved\n";
}
static void pm1_batch_progress(const fs::path& root,const fs::path& fixture) {
    const auto dir=root/"pm1-batch";fs::create_directories(dir);
    const auto cfg=dir/"ecm.toml";
    write(dir/"worktodo.txt","[Worker #1]\nPminus1=1,2,1242271,-1,32768,10000000000\n");
    write(cfg,"config_version=4\n[shared]\nworktodo_file='worktodo.txt'\n[gui]\nstage1_exe='"+fixture.generic_u8string()+
        "'\n[worker.1]\nautostart=false\nextra_args='--scenario v2-pm1-batch --marker \""+dir.generic_u8string()+"\"'\n");
    ecmgui_v2::UiState state;
    ecmgui_v2::App app(state,stdout);app.initialize(cfg.u8string(),true);assert(app.start(1));
    const auto& worker=app.controller.workers().front();
    const auto wait=[&](const auto& ready){
        const auto deadline=GetTickCount64()+5000;
        while(!ready()&&GetTickCount64()<deadline){app.tick();Sleep(10);}
        assert(ready());
    };
    wait([&]{return worker.progress.pm1&&worker.progress.pm1_total==47250;});
    assert(worker.iteration_lanes.size()==2);
    assert(!ecmgui_v2::ui::worker_stage1_batch(worker).visible);
    write(dir/"show-ntt", "");
    wait([&]{return worker.iteration_lanes.back().pm1_done==10000;});
    assert(worker.progress.pm1_done==6912);
    const auto& log=app.controller.task_log();
    assert(log.size()==2 && log[0].task=="P-1 M1242271" && log[1].task=="P-1 M1242299");
    const auto shown=ecmgui_v2::ui::worker_progress(worker,false);
    assert(shown.iterations=="300" && shown.speed=="157.50" && shown.eta=="403 s");
    auto* context=ImGui::CreateContext();auto& io=ImGui::GetIO();io.IniFilename=nullptr;
    io.DisplaySize={1270,850};io.DeltaTime=1.f/60;
    ecmgui_v2::ui::Settings style;ecmgui_v2::ui::Fonts fonts;
    fonts.body=fonts.mono=io.Fonts->AddFontDefault();io.Fonts->Build();
    const auto frame=[&]{
        ImGui::NewFrame();ImGui::SetNextWindowPos({0,0});ImGui::SetNextWindowSize(io.DisplaySize);
        ImGui::Begin("parallel");app.draw_page(style,fonts,0);ImGui::End();ImGui::Render();
    };
    const auto toggle=[&]{
        const auto button=app.iteration_toggle_controls.at(1);
        io.AddMousePosEvent(button.x,button.y);frame();
        io.AddMouseButtonEvent(0,true);frame();io.AddMouseButtonEvent(0,false);frame();frame();
    };
    frame();frame();
    assert(app.worker_summary_texts.at(1).find("M1242271")!=std::string::npos);
    assert(app.worker_summary_texts.at(1).find("M1242299")==std::string::npos);
    toggle();
    assert(app.worker_summary_texts.at(1).find("ETA 403 s")!=std::string::npos);
    assert(app.worker_summary_texts.at(1).find("M1242299")!=std::string::npos);
    assert(app.worker_summary_texts.at(1).find("ETA 100 s")!=std::string::npos);
    io.DisplaySize.x=660;frame();frame();
    assert(app.worker_field_overflow<1 && app.worker_table_scroll_max_x<1);
    toggle();
    assert(app.worker_summary_texts.at(1).find("M1242299")==std::string::npos);
    ImGui::DestroyContext(context);
    assert(worker.stage1_execution.details.at("graph")=="4"&&worker.stage1_execution.details.at("B2")=="10000000000");
    write(dir/"retire-lanes", "");
    wait([&]{return worker.iteration_lanes.size()==2 && worker.iteration_lanes.back().pm1_total==60000;});
    assert(worker.progress.pm1_done==10000 && worker.progress.proof_exponent==1242299);
    assert(log.size()==3 && !log.back().completed && log.back().task=="P-1 M1242331");
    assert(worker.iteration_lanes.back().proof_exponent==1242331 && worker.iteration_lanes.back().eta_s<0);
    assert(ecmgui_v2::ui::worker_progress(worker,false).speed=="150.00");
    assert(worker.stage1_execution.details.at("graph")=="4");
    app.stop_worker(1);wait([&]{return !app.controller.busy();});
    std::cout<<"P-1 task rows, independent ETA, expansion, collapse and refill passed\n";
}
static void stage1_ntt_progress(const fs::path& root,const fs::path& fixture) {
    const auto dir=root/"stage1-ntt";fs::create_directories(dir);
    write(dir/"worktodo.txt","[Worker #1]\nECM2=1,2,15919,-1,44000000,4400000000,1000,\"1782929\"\n");
    const auto cfg=dir/"ecm.toml";
    const auto set_targets=[&](const char* targets){
        write(cfg,"config_version=4\n[shared]\nworker_count=4\nworktodo_file='worktodo.txt'\n[gui]\nstage1_exe='"+
            fixture.generic_u8string()+"'\n[worker.1]\nname='Stage1'\nautostart=false\nextra_args='--scenario v2-ntt-progress'\n"
            "handoff_workers='"+targets+"'\n[worker.2]\nname='Worker2'\nautostart=false\n"
            "extra_args='--scenario v2-checkpoint-stop'\n[worker.3]\nname='Worker3'\n[worker.4]\nname='Worker4'\n");
    };
    set_targets("2[:15910], 3[15910:]");
    ecmgui_v2::UiState state;
    ecmgui_v2::App app(state,stdout);app.initialize(cfg.u8string(),true);assert(app.start(1));
    const auto deadline=GetTickCount64()+5000;
    while(!app.controller.workers()[0].stage1_handoff.local_status.worker&&GetTickCount64()<deadline){app.tick();Sleep(10);}
    const auto& worker=app.controller.workers()[0];
    assert(worker.stage1_handoff.local_status.bits==15890);
    assert(ecmgui_v2::ui::stage1_handoff(worker.stage1_handoff,worker.stage1_execution,false)==
           "Stage2 → ECM-ELF (Worker2)");
    const auto shown=ecmgui_v2::ui::worker_progress(worker,false);
    assert(shown.label=="14.4%"&&shown.speed=="2.50"&&shown.eta=="856 s");
    assert(worker.hist_s_per_curve==(std::vector<float>{2.5f}));
    const auto selection=ecmgui_v2::ui::stage1_log_execution(worker.stage1_execution,false);
    const auto opencl=ecmgui::parse_line("Stage1 execution: curve=ed param=e backend=ntt platform=opencl");
    assert(ecmgui_v2::ui::stage1_execution(opencl.stage1,false,true).find("OpenCL/NTT")!=selection.npos);
    assert(selection.find("policy=balanced")!=selection.npos && selection.find("latency=1.25")!=selection.npos);
    const auto batch=ecmgui_v2::ui::stage1_ntt_batch(worker.stage1_ntt);
    assert(batch.visible&&batch.fraction==.5f&&batch.label=="curve 129–160  50.0%  ETA 40 s");
    const auto expect_route=[&](const char* expected){
        const auto route=ecmgui_v2::ui::worker_handoff(worker,false);
        if(route!=expected)std::cerr<<"Expected "<<expected<<", got "<<route<<'\n';
        assert(route==expected);
    };
    set_targets("3, 4");
    assert(app.start(2));
    expect_route("Stage2 → ECM-ELF (Worker3, 4)");
    const auto worker2_deadline=GetTickCount64()+5000;
    const auto& worker2=app.controller.workers()[1];
    const auto worker2_ready=[&]{
        return std::any_of(worker2.raw.begin(),worker2.raw.end(),[](const auto& line){
            return line.find("waiting for v2 checkpoint stop")!=line.npos;
        });
    };
    while(!worker2_ready()&&GetTickCount64()<worker2_deadline){app.tick();Sleep(10);}
    assert(worker2_ready()&&worker2.running());
    set_targets("3[:15910], 4[15910:]");
    app.stop_worker(2);
    expect_route("Stage2 → ECM-ELF (Worker3)");
    assert(worker.running()&&worker.stage1_ntt.valid);
    app.stop_worker(1);
    const auto stop_deadline=GetTickCount64()+5000;
    while(app.controller.busy()&&GetTickCount64()<stop_deadline){app.tick();Sleep(10);}
    assert(!app.controller.busy());
    expect_route("Stage2 → ECM-ELF (Worker3)");
    std::cout<<"{\"stage1_ntt_total\":true,\"resumed_batch\":true,\"speed_eta\":true,\"handoff_refresh\":true}\n";
}
static void stage1_cpu_details(const fs::path& root,const fs::path& fixture) {
    const auto dir=root/"stage1-cpu";fs::create_directories(dir);
    write(dir/"worktodo.txt","[Worker #1]\nECM2=1,2,18049,-1,44000000,0,128\n");
    const auto cfg=dir/"ecm.toml";
    write(cfg,"config_version=4\n[shared]\nworker_count=1\nworktodo_file='worktodo.txt'\n[gui]\nstage1_exe='"+
        fixture.generic_u8string()+"'\n[stage1]\ntarget='cpu'\n[worker.1]\nautostart=false\nextra_args='--scenario v2-cpu-details'\n");
    ecmgui_v2::UiState state;ecmgui_v2::App app(state,stdout);
    app.initialize(cfg.u8string(),true);assert(app.start(1));
    const auto& worker=app.controller.workers()[0];
    const auto deadline=GetTickCount64()+5000;
    while(!worker.progress.valid&&GetTickCount64()<deadline){app.tick();Sleep(10);}
    assert(worker.stage1_execution.backend=="cpu");
    const auto batch=ecmgui_v2::ui::worker_stage1_batch(worker);
    assert(batch.visible && batch.label=="curve 1–8  62.5%  ETA 9 s" && batch.fraction==.625f);
    assert(worker.progress.pct==25 && worker.progress.eta_s==192);
    assert(ecmgui_v2::ui::worker_cpu_threads(worker).smt_active);
    auto* context=ImGui::CreateContext();auto& io=ImGui::GetIO();io.IniFilename=nullptr;
    io.DisplaySize={1270,850};io.DeltaTime=1.f/60;
    ecmgui_v2::ui::Settings style;ecmgui_v2::ui::Fonts fonts;
    fonts.body=fonts.mono=io.Fonts->AddFontDefault();io.Fonts->Build();
    const auto frame=[&]{
        ImGui::NewFrame();ImGui::SetNextWindowPos({0,0});ImGui::SetNextWindowSize(io.DisplaySize);
        ImGui::Begin("cpu-details");app.draw_page(style,fonts,0);ImGui::End();ImGui::Render();
    };
    const auto toggle=[&]{
        const auto button=app.iteration_toggle_controls.at(1);
        io.AddMousePosEvent(button.x,button.y);frame();
        io.AddMouseButtonEvent(0,true);frame();io.AddMouseButtonEvent(0,false);frame();frame();
    };
    frame();frame();
    const auto compact_height=app.worker_table_required_height;
    toggle();
    assert(app.expanded_iterations.count(1));
    assert(app.worker_table_required_height>compact_height);
    toggle();
    assert(!app.expanded_iterations.count(1) && app.worker_table_required_height==compact_height);
    const auto& summary=app.worker_summary_texts.at(1);
    assert(summary.find(" | P/E=[4,2] SMT=[1,0]\nStage1")!=summary.npos);
    assert(summary.find("threads=")==summary.npos && summary.find("lanes=")==summary.npos);
    assert(summary.find("\nStage1 Edwards | CPU/IBDWT 18049 bits | B1=44,000,000")!=summary.npos);
    assert(summary.find("iter=")==summary.npos&&summary.find("NTT")==summary.npos);
    ImGui::DestroyContext(context);
    app.stop_worker(1);
    const auto stop_deadline=GetTickCount64()+5000;
    while(app.controller.busy()&&GetTickCount64()<stop_deadline){app.tick();Sleep(10);}
    assert(!app.controller.busy());
}
static void stage1_details(const fs::path& root) {
    // Earlier GUI scenarios may have activated a different language.
    std::string stage1_language_error;
    assert(ecmgui_v2::ui::load_languages(ecmgui::exe_dir()+"/localization/v2",
                                         stage1_language_error,"chineseSimplified.xml"));
    {
        using namespace ecmgui_v2::ui;
        const auto cpu=ecmgui::parse_line("Stage1 execution: curve=ed param=e backend=cpu "
            "cpu_impl=simd_ibdwt chain=naf modulus_bits=18049 B1=44000000 iter_total=63477241 "
            "threads=6 curves=128 ckpt_ms=10000 ibdwt_isa=AVX-512 ibdwt_lanes=8 ibdwt_p=18049 "
            "naf=12 naf_encoding=packed").stage1;
        const auto compact=stage1_execution(cpu,false);
        assert(compact=="Stage1 Edwards | CPU/IBDWT 18049 bits | B1=44,000,000 | iter=63477241 | AVX-512 | NAF=12");
        const auto full=stage1_log_execution(cpu,true);
        assert(full.find("线程=6")!=full.npos && full.find("SIMD 路数=8")!=full.npos);
        assert(full.find("CPU/IBDWT")!=full.npos && full.find("naf_encoding=packed")!=full.npos);
        assert(full.find("NTT")==full.npos && full.find("modulus_bits=")==full.npos);
        const auto mont=ecmgui::parse_line("Stage1 execution: curve=mont param=m0 backend=cpu "
            "cpu_impl=ifma chain=prac modulus_bits=127 B1=50000 prac_entries=5133 threads=2 simd_lanes=8 prac=3").stage1;
        const auto prac=stage1_execution(mont,false);
        assert(prac.find("PARAM0 | CPU/IFMA 127 bits | B1=50,000 | PRAC entries=5133")!=prac.npos);
        assert(prac.find("iter=")==prac.npos && prac.find(" | PRAC=3")!=prac.npos);
        assert(stage1_execution(mont,false,true).find("threads=2 | lanes=8 | PRAC=3")!=std::string::npos);
        const auto scalar=ecmgui::parse_line("Stage1 execution: curve=ed param=e backend=cpu cpu_impl=scalar chain=binary").stage1;
        assert(stage1_execution(scalar,false)=="Stage1 Edwards | CPU/GMP | Binary");
        const auto gw=ecmgui::parse_line("Stage1 execution: curve=mont param=m0 backend=cpu cpu_impl=gwnum chain=ladder threads=1").stage1;
        assert(stage1_execution(gw,false).find("CPU/GWNUM | ladder")!=std::string::npos);
        ecmgui::WorkerView worker;
        worker.stage1_execution=cpu;
        const auto sample=[&](const std::string& tail){
            worker.progress=ecmgui::parse_line("stage1: [bar] 90.0%  9/10 (~1 s/curve) elapsed 9s ETA 1s"+tail).progress;
            assert(worker.progress.valid && worker.progress.eta_s==1);
            return worker_stage1_batch(worker);
        };
        worker.progress=ecmgui::parse_line("stage1: [bar] 0.1%  0/512 (~178.67 s/curve)  elapsed 3.0s  ETA 91366.0s equivalent=0.63200000 batch_curves=1,2 batch_pct=3").progress;
        const auto summary=worker_progress(worker,false);
        assert(worker.progress.valid && worker.progress.curves_done==0 && worker.progress.equivalent_curves==.632);
        assert(summary.label=="0 / 512  (0.1%)" && summary.speed=="178.67" && worker.progress.eta_s==91366);
        worker.progress=ecmgui::parse_line("stage1: [bar] 50.0%  0/4 (~180.00 s/curve)  elapsed 2.0s  ETA -- equivalent=2").progress;
        assert(worker.progress.eta_s<0 && worker_progress(worker,false).eta=="--");
        assert(sample(" batch_curves=9,10 batch_pct=25").label=="curve 9–10  25.0%");
        assert(sample(" batch_curves=2,4,5 batch_pct=90 batch_eta=3").label=="curve 2,4–5  90.0%  ETA 3 s");
        assert(sample(" batch_curves=9,10 batch_pct=25 batch_eta=7 batch_curves=1 batch_pct=100 batch_eta=0").label==
               "curve 1,9–10  50.0%  ETA 7 s");
        assert(has_cpu_batches(worker) && worker.progress.cpu_batches.front().curves.front()==1);
        assert(sample(" batch_curves=3,4 batch_pct=20 batch_curves=1,2 batch_pct=30 batch_eta=9").label==
               "curve 1–4  25.0%");
        assert(!sample(" batch_curves=1,2 batch_pct=30 batch_curves=2,3 batch_pct=50").visible);
        assert(sample(" batch_curves=10 batch_pct=50").label=="curve 10  50.0%");
        for(const auto* tail:{""," batch_curves=3,3 batch_pct=25"," batch_curves=0 batch_pct=10",
                " batch_curves=11 batch_pct=80"," batch_curves=1 batch_pct=101"," batch_curves=1 batch_pct=4 batch_eta=nan"})
            assert(!sample(tail).visible);
        assert(!ecmgui::parse_line("CPU Stage1: P/E threads=[2,0] SMT extra=[0,1]").cpu_layout);
        assert(ecmgui::task_display("ECMSTAGE1=1,2,127,-1,100,4").b1=="100");
        assert(ecmgui::task_display("ECMSTAGE1=1,2,127,-1,\"123.save\",0,0,4").b1.empty());
    }
    {
        const auto dir=root/fs::u8path(u8"自动名称");fs::create_directories(dir);
        const auto cfg=dir/"ecm.toml";
        write(cfg,"# keep this comment\nconfig_version=4\n[shared]\nworker_count=3\n"
                  "[stage1]\ntarget=\"cpu\"\n[worker.2]\nname=\"Custom name\"\n[worker.3]\nname=\"\"\n");
        const auto cpu=ecmgui::worker_device_model(ecmgui::WorkerDevice::cpu,0);
        ecmgui_v2::UiState state;ecmgui_v2::App app(state,stdout);
        assert(!cpu.empty() && app.load_config(cfg.u8string()));
        ecm_config::TomlFile persisted;std::string error;
        assert(persisted.load(cfg.u8string(),error));
        assert(persisted.get("workers.1","name")==cpu && persisted.get("workers.2","name")=="Custom name" &&
               persisted.get("workers.3","name")==cpu);
        assert(app.controller.workers()[0].name==cpu && app.controller.workers()[2].name==cpu);
        const auto saved=read(cfg);
        assert(saved.find("# keep this comment")!=saved.npos && app.load_config(cfg.u8string()) && read(cfg)==saved);
    }
    {
        const auto dir=root/"worker-device-labels";fs::create_directories(dir);
        const auto cfg=dir/"ecm.toml";
        write(dir/"worktodo.txt","[Worker #1]\nECMSTAGE2=1,2,127,-1,\"e_m127_100.save\",0,0,1\n"
            "[Worker #2]\nECMSTAGE2=1,2,127,-1,\"e_m127_100.save\",0,0,1\n"
            "[Worker #3]\nECMSTAGE2=1,2,127,-1,\"e_m127_100.save\",0,0,1\n"
            "[Worker #4]\nECMSTAGE1=1,2,127,-1,100,1\n");
        const std::string content="config_version=4\n[shared]\nworker_count=4\nworktodo_file=\"worktodo.txt\"\n"
            "[stage1]\ntarget=\"cpu\"\nstage1_gpu_device=7\n[stage2]\ndevice=\"cpu\"\nstage2_gpu_device=2\n"
            "[worker.1]\nname=\"Alpha\"\nautostart=false\n[worker.2]\nname=\"Beta\"\ndevice=\"gpu\"\nautostart=false\n"
            "[worker.3]\nname=\"Gamma\"\ndevice=\"cpu\"\nautostart=false\n[worker.4]\nname=\"Delta\"\nautostart=false\n";
        write(cfg,content);ecmgui_v2::UiState state;ecmgui_v2::App app(state,stdout);
        assert(app.load_config(cfg.u8string()));
        const auto label=[&](size_t i){return ecmgui_v2::ui::worker_device_name(app.controller.workers()[i]);};
        assert(label(0)=="CPU: Alpha"&&label(1)=="GPU 2: Beta"&&label(2)=="CPU: Gamma"&&label(3)=="CPU: Delta");
        auto changed=content;const auto at=changed.find("[stage2]\ndevice=\"cpu\"");
        changed.replace(at,std::strlen("[stage2]\ndevice=\"cpu\""),"[stage2]\ndevice=\"gpu\"");write(cfg,changed);
        assert(app.load_config(cfg.u8string()));
        assert(label(0)=="GPU 2: Alpha"&&label(2)=="CPU: Gamma"&&label(3)=="CPU: Delta");
    }
    {
        std::string error;
        assert(ecmgui_v2::ui::load_languages(ecmgui::exe_dir()+"/localization/v2",error,"chineseSimplified.xml"));
        const auto pm1selection=ecmgui::parse_line("pm1_stage1_batch: length=32 batch=4 available=4 B2=0 policy=latency reason=optimum");
        const auto pm1details=ecmgui_v2::ui::stage1_log_execution(pm1selection.stage1,true);
        assert(pm1details.find("选批策略=latency")!=std::string::npos);
        ecmgui::WorkerView worker;worker.task="ECM2=1,2,15919,-1,44000000,4400000000,1000,\"1782929\"";
        assert(ecmgui_v2::ui::worker_task(worker,true)=="M15919 / 已知因子  curves = 1000");
        worker.task="ECMSTAGE1=1,2,5351,-1,\"e_m5351_260e6.save\",0,0,300";
        assert(ecmgui_v2::ui::worker_task(worker,false)=="M5351  curves = 300");
        worker.task="ECMSTAGE2=1,2,5351,-1,\"e_m5351_260e6.save\",0,0,300";
        assert(!ecmgui::task_display(worker.task).has_factors);
        worker.task="ECMSTAGE2N=N/A,\"ed.save\",0,0,300,\"1782929\"";
        assert(ecmgui_v2::ui::worker_task(worker,false)=="N (Stage1 save) / Known factors  curves = 300");
        worker.task="ECM=1,2,5351,-1,44000000";
        assert(ecmgui::task_display(worker.task).curves==100);
        worker.task="ECM=1,2,5351,-1,44000000,\"7\"";
        assert(ecmgui::task_display(worker.task).has_factors&&ecmgui::task_display(worker.task).curves==100);
        worker.task="ECM=1,2,5351,-1,44000000,0,\"7\"";
        assert(ecmgui::task_display(worker.task).curves==100);
        worker.task="ECMSTAGE2N=\"ed.save\",\"7\"";
        assert(ecmgui::task_display(worker.task).has_factors&&ecmgui::task_display(worker.task).curves==0);
    }
    const auto execution=ecmgui::parse_line("Stage1 execution: curve=ed param=e backend=ntt ntt_type=weighted "
        "B1=1024 iter_total=1500 ntt_bits=127 ntt_length=32 ntt_bpw=24 naf=0 ntt_shape=1:3:4:5:1:2,3:3,2 "
        "ntt_forward_pass_bits=2+3 ntt_max_radix_bits=4 carrier_exponent=127 "
        "uses=\"TILE_INVERSE=1, WARP_TAIL=0\"").stage1;
    const auto compact=ecmgui_v2::ui::stage1_execution(execution,false);
    {ecmgui::WorkerView worker;
     worker.progress=ecmgui::parse_line("GPU: [bar] 50.0%  500, +100 bits (~1.20 s/curve) elapsed 1s remaining 1s iter_per_s=1000").progress;
     assert(ecmgui_v2::ui::worker_progress(worker,false).iterations=="1000");
     worker.stage2=true;assert(ecmgui_v2::ui::worker_progress(worker,false).iterations=="--");}
    assert(compact.find("CUDA/NTT 127 bits | B1=1,024 | iter=1500 | NTT: 32 1:4x8:0 NAF=0 | Graph=5")!=compact.npos &&
           compact.find("bpw=")==compact.npos && compact.find('\n')==compact.npos &&
           compact.find("ntt_forward_pass_bits")==compact.npos);
    const auto legacy_details = ecmgui_v2::ui::stage1_execution(execution,false,true);
    assert(legacy_details.find("NTT shape=1:4x8:0 | Graph=5")!=legacy_details.npos);
    assert(legacy_details.find("ntt_forward_pass_bits=2+3")!=legacy_details.npos &&
           legacy_details.find("ntt_max_radix_bits")==legacy_details.npos);
    assert(execution.details.at("uses")=="TILE_INVERSE=1, WARP_TAIL=0" &&
           !execution.details.count("WARP_TAIL"));
    assert(ecmgui_v2::ui::stage1_log_execution(execution,false).find(
        "CUDA/NTT | iter_total=1500 | 127 bits | carrier_exponent=127 | uses=TILE_INVERSE=1, WARP_TAIL=0")!=std::string::npos);
    const auto without_uses = ecmgui::parse_line(
        "Stage1 execution: curve=ed param=e backend=ntt ntt_bits=127").stage1;
    assert(ecmgui_v2::ui::stage1_log_execution(without_uses,true)=="Stage1 执行 Edwards | CUDA/NTT | 127 bits | use=--");
    const auto ordered = ecmgui::parse_line("Stage1 execution: curve=ed param=e backend=ntt "
        "B1=44000000 ntt_bits=18451 ntt_length=768 ntt_shape=20:3x256:0 ntt_graph_bits=16 "
        "device=0 ntt_resume=1950288 iter_total=63477239 carrier_exponent=18451 target_bits=18398 "
        "ntt_max_exp=20058 ntt_fused_max_exp=19290 ntt_plan_max_exp=20058 ntt_bpw=25 "
        "ntt_bpw_avg=24.024740 ntt_bpw_max=25 ntt_u=453174659756590591 ntt_q=8541696466103095297 "
        "uses=\"CRT_DUAL_STREAM=1, CRT_DUAL_STREAM_ASYNC=1\"").stage1;
    assert(ecmgui_v2::ui::stage1_log_execution(ordered,true)==
        "Stage1 执行 Edwards | CUDA/NTT | device=0 | ntt_resume=1950288 | iter_total=63477239 | 18451 bits"
        " | carrier_exponent=18451 | targetbits=18398 | ntt_fused_max_exp=19290 | ntt_max_exp=20058"
        " | ntt_bpw_avg=24.024740 | ntt_bpw_max=25 | ntt_q=8541696466103095297 | ntt_u=453174659756590591"
        " | uses=CRT_DUAL_STREAM=1, CRT_DUAL_STREAM_ASYNC=1");
    assert(ecmgui_v2::ui::stage1_execution(ordered,true,true).find("NTT 形状=20:3x256:0")!=std::string::npos);
    for (const std::string_view sample : {"1:5x2x4096:3", "1:12:r5+1+12:12+1+r5:3",
                                          "weighted/t12/w1/r5+1+12/12+1+r5/pfa-coalesced+outer/inv-fused"}) {
        const auto mixed = ecmgui::parse_line("Stage1 execution: curve=ed param=e backend=ntt ntt_type=weighted "
            "ntt_length=40960 ntt_shape=" + std::string(sample) + " ntt_graph_bits=0").stage1;
        const auto mixed_details = ecmgui_v2::ui::stage1_execution(mixed,false,true);
        assert(mixed_details.find("L=40K") != mixed_details.npos);
        assert(mixed_details.find("NTT shape=1:5x2x4096:3 | Graph=0") != mixed_details.npos);
    }
    using ecm_stage1::ntt_shape_text;
    using ecm_stage1::NttPfaCode;
    assert(ntt_shape_text(20, "3x8", NttPfaCode::None) == "20:3x256:0");
    assert(ntt_shape_text(13, "11", NttPfaCode::None) == "13:2048:0");
    assert(ntt_shape_text(1, "r5+1+9", NttPfaCode::FusedOuter) == "1:5x2x512:3");
    assert(ntt_shape_text(1, "3x(10)", NttPfaCode::None) == "1:3x(1024):0");
    const auto crt = ecmgui::parse_line("Stage1 execution: curve=ed param=e backend=ntt ntt_type=20 "
        "ntt_length=768 ntt_shape=20:8:3x8:3x8:0").stage1;
    assert(crt.details.at("ntt_shape") == "20:3x256:0");
    for (const std::string_view sample : {"12:10:3x(2+10):3x(10+2):0", "12:3x(4x1024):0"}) {
        const auto cubic_pm1 = ecmgui::parse_line("pm1_stage1_ntt: length=12288 bpw=24 shape=" +
            std::string(sample) + " graph=4").stage1;
        assert(ecmgui_v2::ui::stage1_execution(cubic_pm1,false).find("shape=12:3x(4x1024):0") != std::string::npos);
    }
    assert(ecmgui_v2::ui::ntt_length_text("1536")=="1536");
    const auto prpll=ecm_stage1::prpll_shape_text(71,"1:512:3:256:202");
    assert(prpll=="71:256:3:512:202");
    const auto prpll_ed=ecmgui::parse_line("Stage1 execution: curve=ed param=e backend=ntt ntt_type=71 "
        "ntt_length=786432 ntt_shape="+prpll+" ntt_graph_bits=1 prpll_uses=\"LAYOUT=3, INPLACE=1\"").stage1;
    assert(ecmgui_v2::ui::stage1_execution(prpll_ed,false).find("NTT: 768K 71:256:3:512:202")!=std::string::npos);
    const auto prpll_log = ecmgui_v2::ui::stage1_log_execution(prpll_ed,false);
    assert(prpll_log.find("prpll_uses=LAYOUT=3, INPLACE=1")!=std::string::npos &&
           prpll_log.find("use=--")==std::string::npos);
    const auto prpll_pm1=ecmgui::parse_line("pm1_stage1_ntt: length=393216 bpw=26 shape="+
        ecm_stage1::prpll_shape_text(74,"4:256:3:256:101")+" graph=4 prpll_uses=\"LAYOUT=3, INPLACE=1\"").stage1;
    assert(ecmgui_v2::ui::stage1_execution(prpll_pm1,false).find("length=384K | bpw=26 | shape=74:256:3:256:101")!=std::string::npos);
    assert(ecmgui_v2::ui::stage1_log_execution(prpll_pm1,false).find("prpll_uses=LAYOUT=3, INPLACE=1")!=std::string::npos);
    const auto pm1_without_uses = ecmgui::parse_line(
        "pm1_stage1_ntt: length=32 bpw=20 shape=1:32:0 graph=0").stage1;
    assert(ecmgui_v2::ui::stage1_log_execution(pm1_without_uses,false)==
           "Stage1 CUDA/NTT | length=32 | bpw=20 | shape=1:32:0 | graph=0 | use=--");
    {
        assert(ecmgui::format_bound(0ull)=="0" && ecmgui::format_bound("999")=="999");
        assert(ecmgui::format_bound(std::numeric_limits<unsigned long long>::max())=="18,446,744,073,709,551,615");
        assert(ecmgui::format_bound("").empty() && ecmgui::format_bound("--")=="--");
        assert(ecmgui::format_rounded_bound(110e6)=="110,000,000");
        ecmgui::WorkerView worker;
        worker.stage2=true;
        worker.execution_target="cpu";
        worker.cpu_layout=ecmgui::parse_line("CPU Stage2: P/E threads=[4,6] SMT extra=[1,2]").cpu_layout;
        const auto threads=ecmgui_v2::ui::worker_cpu_threads(worker);
        assert(threads.pe==" | P/E=[4,6]"&&threads.smt=="SMT=[1,2]"&&threads.smt_active);
        worker.cpu_layout=ecmgui::parse_line("CPU Stage2: P/E threads=[4,0] SMT extra=[0,0]").cpu_layout;
        assert(!ecmgui_v2::ui::worker_cpu_threads(worker).smt_active);
        worker.execution_target="gpu";
        assert(ecmgui_v2::ui::worker_cpu_threads(worker).pe.empty());
    }
    {
        ecmgui::Stage2Status curves;
        const auto apply=[&](const char* line){curves.apply(ecmgui::parse_line(line).stage2);};
        apply("stage2_plan: available=2 completed=0 B2=5000000 D=1050");
        apply("stage2_queue: workers=2 completed=0");
        apply("curve_start: 1/2 record=1 sigma=26 B1=4096 curve_model=ed completed=0");
        apply("curve_start: 2/2 record=2 sigma=27 B1=4096 curve_model=ed completed=0");
        apply("[curve 1/2] real_shape: D=1050 P=120");
        apply("[curve 1/2] stage2_memory: scope=ram used_bytes=7864320000 budget_bytes=8589934592");
        apply("[curve 2/2] batched_progress: batch=1/2 t=1 s left=1 s scope=cuda_arena used_bytes=1048576000 budget_bytes=2147483648");
        for(bool zh:{false,true}) {
            const auto parameters=ecmgui_v2::ui::stage2_construction(curves.curve_for(1),zh);
            assert(parameters.find("D=1050  P=120")!=std::string::npos && parameters.find("Memory")==std::string::npos);
            assert(ecmgui_v2::ui::stage2_estimate_line(curves.curve_for(1),zh).find("  |  Memory 7500 / 8192 MiB")!=std::string::npos);
        }
        assert(ecmgui_v2::ui::stage2_estimate_line(curves.curve_for(2),false).find("CUDA arena 1000 / 2048 MiB")!=std::string::npos);
        apply("[curve 2/2] stage2_memory: scope=opencl_buffers used_bytes=0 budget_bytes=4294967296");
        assert(ecmgui_v2::ui::stage2_estimate_line(curves.curve_for(2),false).find("OpenCL buffers 0 / 4096 MiB")!=std::string::npos);
    }
    {
        ecmgui::WorkerView worker;worker.stage2=true;
        for(const auto* line:{"stage2_plan: available=2 completed=0 B2=5000000",
                              "curve_start: 1/2 record=1 sigma=26 B1=4096",
                              "stage2_execution_plan: backend=gwpoly B1=4096 B2=5000000 D=1050"})
            worker.stage2_status.apply(ecmgui::parse_line(line).stage2);
        assert(ecmgui_v2::ui::worker_backend_prefix(worker)=="gwpoly  |  ");
        assert(ecmgui_v2::ui::worker_shape(worker).find("B1=")==0);
        worker.stage2_status.apply(ecmgui::parse_line("curve_start: 2/2 record=2 sigma=27 B1=4096").stage2);
        assert(ecmgui_v2::ui::worker_backend_prefix(worker).empty());
        worker.stage2_status.apply(ecmgui::parse_line("stage2_execution_plan: backend=eds-gw B1=4096 B2=6000000 D=210").stage2);
        assert(ecmgui_v2::ui::worker_backend_prefix(worker)=="eds-gw  |  ");
        assert(ecmgui_v2::ui::worker_shape(worker).find("B1=")==0);
        worker.stage2=false;worker.stage1_execution.backend="ntt";
        assert(ecmgui_v2::ui::worker_backend_prefix(worker)=="ntt  |  ");
    }
    const auto unknown_pfa = ecmgui::parse_line("Stage1 execution: curve=ed param=e backend=ntt "
        "ntt_length=40960 ntt_shape=1:12:4:16:1:r5,1,12:12,1,r5").stage1;
    assert(unknown_pfa.details.at("ntt_shape") == "1:5x2x4096:?");
    const auto memory = ecmgui::parse_line("Stage1 execution: curve=ed param=e backend=ntt ntt_type=weighted "
        "ntt_length=1024 ntt_memory_per_curve_bytes=41867520 ntt_memory_config_mib=6144 "
        "ntt_memory_device_bytes=8388608000 ntt_naf_memory_mb=4096 max_curves_in_memory=98").stage1;
    const auto estimate = ecmgui_v2::ui::stage1_execution(memory,false,true);
    assert(estimate.find("39.93 MiB/curve | Limit (config / device) 6144 MiB / 8000 MiB | Max 98 curves | NAF 4096 MB") != estimate.npos);
    assert(estimate.find("ntt_memory_per_curve_bytes=") == estimate.npos);
    const auto zh_estimate = ecmgui_v2::ui::stage1_execution(memory,true);
    assert(zh_estimate.find("MiB")==zh_estimate.npos && zh_estimate.find("最多")==zh_estimate.npos);
    const auto binary=ecmgui::parse_line("Stage1 execution: curve=ed param=e backend=cgbn "
        "kernel_weight=1024 tpi=8 naf=0 algorithm=binary").stage1;
    const auto cgbn=ecmgui_v2::ui::stage1_execution(binary,false);
    assert(cgbn.find("CGBN＜1024, 8＞ | Binary")!=cgbn.npos && cgbn.find("x-only")==cgbn.npos);
    const auto naf=ecmgui::parse_line("Stage1 execution: curve=ed param=e backend=cgbn "
        "kernel_weight=2048 tpi=16 naf=5 algorithm=naf").stage1;
    assert(ecmgui_v2::ui::stage1_execution(naf,false).find("CGBN＜2048, 16＞ | NAF window=5")!=std::string::npos);
    const auto prac=ecmgui::parse_line("Stage1 execution: curve=mont param=m0 backend=cgbn "
        "kernel_weight=1024 tpi=8 chain=prac prac=3").stage1;
    assert(ecmgui_v2::ui::stage1_execution(prac,false).find("CGBN＜1024, 8＞ | PRAC level=3")!=std::string::npos);
    const auto mont=ecmgui::parse_line("Stage1 execution: curve=mont param=m0 backend=ntt naf=0 chain=ladder").stage1;
    const auto ladder=ecmgui_v2::ui::stage1_execution(mont,false,true);
    assert(ladder.find("chain=ladder")!=ladder.npos && ladder.find("x-only")==ladder.npos &&
           ladder.find("NAF=")==ladder.npos);
    const auto path=root/"stage1-details.toml";
    write(path,"config_version=4\n[shared]\nworker_count=2\n[stage1]\nhandoff_mode='off'\n"
        "[worker.2]\nhandoff_mode='prime95'\nhandoff_unsupported='ecm-elf'\n"
        "handoff_workers='auto'\nhandoff_worktodo_file='local-queue.txt'\n"
        "prime95_worktodo_file='prime95.txt'\n");
    ecmgui_v2::UiState state;ecmgui_v2::App app(state,stdout);
    assert(app.load_config(path.u8string()));
    const auto& workers=app.controller.workers();
    assert(ecmgui_v2::ui::stage1_handoff(workers.at(0).stage1_handoff,{},false).find("Off")!=std::string::npos);
    const auto& plan=workers.at(1).stage1_handoff;
    assert(plan.prime95 && plan.local_fallback && !plan.local && plan.local_workers=="auto");
    const auto details=ecmgui_v2::ui::stage1_handoff(plan,{},false,true);
    assert(details.find("compatible saved points")==details.npos &&
           details.find("local-queue.txt")!=details.npos && details.find("prime95.txt")!=details.npos);
    ecmgui::Stage1HandoffPlan direct;
    direct.local=true;
    direct.local_workers="2";
    assert(ecmgui_v2::ui::stage1_handoff(direct,prac,false)=="Stage2 → ECM-ELF (Worker2)");
    const auto sliced_config=root/"stage1-sliced.toml";
    write(root/"sliced.txt","[Worker #1]\nECM2=1,2,4095,-1,1000,2000,1\n"
         "[Worker #2]\nECM2=1,2,4096,-1,1000,2000,1\n"
         "[Worker #3]\nECM2=1,2,4096,-1,1000,2000,1,\"3\"\n"
         "[Worker #4]\nECM2=1,2,4096,-1,1000,2000,1\n");
    write(sliced_config,"config_version=4\n[shared]\nworker_count=5\nworktodo_file='sliced.txt'\n"
        "[stage1]\nhandoff_workers='2[:4096], 3[4096:]'\n"
        "[worker.4]\nhandoff_workers='2[:4096]'\n[worker.5]\nhandoff_workers='2[], 3[:]'\n");
    ecmgui_v2::UiState sliced_state;
    ecmgui_v2::App sliced_app(sliced_state,stdout);
    assert(sliced_app.load_config(sliced_config.u8string()));
    const auto target=[&](std::size_t i) {
        return ecmgui_v2::ui::stage1_handoff(sliced_app.controller.workers().at(i).stage1_handoff,{},false);
    };
    assert(target(0)=="Stage2 → ECM-ELF (Worker2)");
    assert(target(1)=="Stage2 → ECM-ELF (Worker3)");
    assert(target(2).find("Waiting for cofactor width")!=std::string::npos);
    assert(target(3).find("No worker matches")!=std::string::npos);
    assert(target(4)=="Stage2 → ECM-ELF (Worker2, 3)");
    const auto fallback=ecmgui_v2::ui::stage1_handoff(plan,execution,false,true);
    assert(fallback.find("local-queue.txt")!=fallback.npos && fallback.find("prime95.txt")==fallback.npos);
    const auto param3=ecmgui::parse_line("Stage1 execution: curve=mont param=m3 backend=cgbn").stage1;
    const auto prime95=ecmgui_v2::ui::stage1_handoff(plan,param3,false,true);
    assert(prime95.find("prime95.txt")!=prime95.npos && prime95.find("local-queue.txt")!=prime95.npos);
    const auto param2=ecmgui::parse_line("Stage1 execution: curve=mont param=m2 backend=cgbn").stage1;
    assert(ecmgui_v2::ui::stage1_handoff(direct,param2,false)=="Stage2 → ECM-ELF (Worker2)");
    const auto fallback_for_param2=ecmgui_v2::ui::stage1_handoff(plan,param2,false,true);
    assert(fallback_for_param2.find("local-queue.txt")!=fallback_for_param2.npos &&
           fallback_for_param2.find("prime95.txt")==fallback_for_param2.npos);
    auto keep_plan=plan;
    keep_plan.local_fallback=false;
    const auto keep=ecmgui_v2::ui::stage1_handoff(keep_plan,param2,false,true);
    assert(keep.find("incompatible")!=keep.npos && keep.find("prime95.txt")==keep.npos &&
           keep.find("local-queue.txt")==keep.npos);
}
static void workflow_errors(const fs::path& root){
    const auto path=root/"workflow-error.toml";
    write(path,"config_version=4\n[shared]\nworker_count=\"invalid\"\n");
    ecmgui_v2::UiState state;ecmgui_v2::App app(state,stdout);app.initialize(path.u8string(),true);
    assert(!app.ready&&app.workflow_load_error.find("worker_count")!=std::string::npos);
    assert(app.workflow_load_error.find(":3")!=std::string::npos&&std::string(app.config_input)==path.u8string());
    const auto error=app.workflow_load_error;app.status="unrelated UI notification";
    assert(app.workflow_load_error==error); // The Workers view keeps the diagnostic.
    write(path,"config_version=4\n[shared]\nworker_count=2\n[worker.1]\nautostart=false\ntune_file=\"gpu0.toml\"\n"
        "[worker.2]\nautostart=false\ntune_file=\"gpu1.toml\"\n");
    assert(app.load_config(path.u8string())&&app.ready&&app.controller.workers().size()==2&&app.workflow_load_error.empty());
    write(path,read(path)+"[stage1]\nfuture_stage1=true\ncurve=\"future\"\n[stage2]\n"
        "giant_backend=\"future\"\nfuture_stage2=[\"future\"]\n");
    assert(app.load_config(path.u8string())&&app.ready&&app.controller.workers().size()==2);
    assert(app.edit_business("stage2","b2_ratio","40")&&app.save_business());
    assert(read(path).find("giant_backend=\"future\"")!=std::string::npos);
    write(path,"config_version=4\n[shared]\nworker_count=\"invalid\"\n");
    assert(!app.load_config(path.u8string())&&app.ready&&app.controller.workers().size()==2&&!app.workflow_load_error.empty());
    write(path,"config_version=4\n[shared]\nworker_count=65\n");
    assert(!app.load_config(path.u8string())&&app.controller.workers().size()==2&&app.workflow_worker_count==2);
    write(path,"config_version=4\n[shared]\nworker_count=3\n");
    assert(app.load_config(path.u8string())&&app.controller.workers().size()==3&&app.workflow_worker_count==3);
    write(path,"config_version=3\n[shared]\nworker_count=4\n");
    assert(!app.load_config(path.u8string())&&app.controller.workers().size()==3);
    write(path,"config_version=4\n");
    assert(app.load_config(path.u8string())&&app.controller.workers().size()==1);
}
static void result_table_contract(const fs::path& root){
    const auto row=[](int exponent,int b1,int day,bool factored=false){
        return std::string("{\"status\":\"")+(factored?"F":"NF")+"\",\"exponent\":"+std::to_string(exponent)+
            ",\"worktype\":\"ECM\",\"b1\":"+std::to_string(b1)+",\"b2\":"+std::to_string(b1)+
            ",\"curves\":1,\"timestamp\":\"2026-11-0"+std::to_string(day)+" 00:00:00\","
            "\"program\":{\"name\":\"ECM-ELF\",\"version\":\"fixture\"},\"checksum\":{\"version\":1,\"checksum\":\"1234ABCD\"}"+
            (factored?",\"stage\":1,\"Edwards\":{\"sigma\":26},\"factors\":[\"233\"]":"")+"}\n";
    };
    {
        const auto mixed=root/"mixed-prp.txt";
        const std::string common=R"(,"worktype":"PRP-3","program":{"name":"ECM-ELF","version":"0.97.0"}})";
        const std::string prp=R"({"status":"C","exponent":29,"res64":"0000000003E258D9","residue-type":5,"known-factors":["233"])"+common;
        const std::string prime=R"({"status":"P","exponent":31)"+common;
        write(mixed,row(100,100,2)+prp+"\n"+prime+"\n");
        ecmgui::ResultStore store;
        store.set_paths({mixed.u8string()});
        assert(store.refresh() && store.files().front().invalid_lines==0 && store.rows().size()==3);
        ecmgui::ResultFilter filter;
        filter.status="C";
        assert(store.rows()[1].model=="PRP-CF" && store.rows()[1].factors=="233");
        assert(store.copy_text(store.filtered(filter))==prp+"\n");
        filter.status="P";
        assert(store.copy_text(store.filtered(filter))==prime+"\n");
    }
    const auto a=root/"sort-first.txt",b=root/"sort-second.txt";
    const auto first=row(100,100,2)+row(10,10,3,true)+row(2,2,1);
    const auto second=row(20,20,4);
    write(a,first);write(b,second);
    ecmgui_v2::UiState state;ecmgui_v2::App app(state,stdout);
    const auto workflow=root/"result-workflow.toml";
    write(workflow,"config_version = 4\n[shared]\nworktodo_file = \"worktodo.txt\"\nworker_count = 1\n"
        "[gui]\ngroup_order_gp = \"./missing-order-fixture.exe\"\n");
    assert(app.load_config(workflow.u8string()));
    app.results.set_paths({a.u8string(),b.u8string()});assert(app.results.refresh());
    auto* context=ImGui::CreateContext();auto& io=ImGui::GetIO();
    io.IniFilename=nullptr;io.DisplaySize={1600,900};io.DeltaTime=1.f/60;
    // Match the generator fixture when switching pages with dynamic font sizes.
    io.BackendFlags|=ImGuiBackendFlags_RendererHasTextures;
    io.Fonts->AddFontDefault();
    static std::string clipboard;
    static bool allow_clipboard=false;
    auto& platform=ImGui::GetPlatformIO();
    platform.Platform_SetClipboardTextFn=[](ImGuiContext*,const char* value){if(allow_clipboard)clipboard=value;};
    platform.Platform_GetClipboardTextFn=[](ImGuiContext*){return clipboard.c_str();};
    ecmgui_v2::ui::Fonts fonts;ecmgui_v2::ui::Settings style;
    ImGuiID table_id=0;
    const auto draw_frame=[&](ecmgui_v2::App& view,int page=1){
        ImGui::NewFrame();ImGui::SetNextWindowPos({0,0});ImGui::SetNextWindowSize({1500,800});
        ImGui::Begin("result-sort-contract",nullptr,ImGuiWindowFlags_NoSavedSettings);
        table_id=ImGui::GetID("results");view.draw_page(style,fonts,page);
        ImGui::End();ImGui::Render();
    };
    const auto frame=[&]{draw_frame(app);};
    const auto click_at=[&](ImVec2 pos){
        io.AddMousePosEvent(pos.x,pos.y);frame();
        io.AddMouseButtonEvent(0,true);frame();io.AddMouseButtonEvent(0,false);frame();frame();
    };
    const auto click=[&](int column){
        const auto* table=ImGui::TableFindByID(table_id);assert(table);
        click_at({(table->Columns[column].MinX+table->Columns[column].MaxX)*.5f,table->OuterRect.Min.y+9});
    };
    const auto has_color=[](ImU32 color){
        const auto* draw=ImGui::GetDrawData();
        for(int i=0;i<draw->CmdListsCount;++i)
            for(const auto& vertex:draw->CmdLists[i]->VtxBuffer)if(vertex.col==color)return true;
        return false;
    };
    ecmgui_v2::ui::apply_theme(style);frame();frame();
    assert((app.result_indices==std::vector<size_t>{3,1,0,2}));
    const auto* initial_table=ImGui::TableFindByID(table_id);
    assert(initial_table&&std::string_view(ImGui::TableGetColumnName(initial_table,2))=="Exponent");
    for(int i:{2,3,4,5}){
        const auto& column=initial_table->Columns[i];
        assert(std::abs(column.ContentMaxXUnfrozen-column.WorkMaxX)<=1.f);
    }
    click(2);assert(app.result_sort_column==2&&(app.result_indices==std::vector<size_t>{2,1,3,0}));
    click(2);click(2);assert(app.result_sort_column==-1);
    const auto selected_id=app.results.rows()[1].id;app.selected_results.insert(selected_id);
    click(0);assert(app.result_sort_column==-1);
    click(3);assert((app.result_indices==std::vector<size_t>{2,1,3,0}));
    click(3);assert((app.result_indices==std::vector<size_t>{0,3,1,2}));
    write(b,second+row(50,50,5));assert(app.results.refresh());app.result_view_dirty=true;frame();
    assert((app.result_indices==std::vector<size_t>{0,4,3,1,2}));
    click(3);assert(app.result_sort_column==-1);
    assert((app.result_indices==std::vector<size_t>{4,3,1,0,2}));
    assert(app.selected_results.size()==1&&app.selected_results.count(selected_id));
    for(bool light:{false,true}){
        state.ui_theme=light?"light":"dark";style.light=light;ecmgui_v2::ui::apply_theme(style);frame();
        const auto tint=ImGui::GetColorU32(ecmgui_v2::ui::palette(light).success_bg);
        const auto p=ecmgui_v2::ui::palette(light);
        const auto unread=ImGui::GetColorU32(ImVec4{(p.bg.x+p.info_bg.x)*.5f,(p.bg.y+p.info_bg.y)*.5f,(p.bg.z+p.info_bg.z)*.5f,1});
        assert(has_color(tint)&&has_color(unread)&&tint!=unread);
    }
    assert(app.result_uncopied_count==5);
    click_at(app.result_copy_controls[0]);assert(app.result_uncopied_count==5&&app.result_copies.last_copy().empty());
    assert(read(workflow).find("results_last_copy_utc")==std::string::npos);
    app.config.set("shared","workflow_worker_count","2");
    allow_clipboard=true;
    click_at(app.result_copy_controls[0]);assert(clipboard==row(10,10,3,true)&&app.result_uncopied_count==4);
    assert(!app.result_copies.last_copy().empty());
    click_at(app.result_copy_controls[1]);
    assert(clipboard==row(50,50,5)+second+row(100,100,2)+row(2,2,1)&&app.result_uncopied_count==0);
    const auto palette=ecmgui_v2::ui::palette(true);
    assert(has_color(ImGui::GetColorU32(palette.success_bg)));
    assert(read(workflow).find("results_last_copy_utc = \""+app.result_copies.last_copy()+"\"")!=std::string::npos);
    assert(app.config.dirty()&&app.config.get("shared","workflow_worker_count")=="2");
    assert(read(workflow).find("worker_count = 1")!=std::string::npos);
    ecmgui_v2::UiState restarted_state;
    ecmgui_v2::App restarted(restarted_state,stdout);
    assert(restarted.load_config(workflow.u8string()));
    assert(restarted.result_copies.last_copy()==app.result_copies.last_copy());
    for(const auto& key:app.result_copy_keys)assert(restarted.result_copies.contains(key));
    assert(read(a)==first&&read(b)==second+row(50,50,5));
    restarted.results.set_paths({a.u8string(),b.u8string()});
    write(b,read(b)+row(60,60,6));
    assert(restarted.results.refresh());
    draw_frame(restarted);
    assert(restarted.result_uncopied_count==1);

    app.group_order_input.backend=1;
    app.selected_results.insert(app.results.rows()[0].id);
    click_at(app.result_order_control);
    assert(state.ui_page!=7&&app.group_order_completions==0);
    app.selected_results.erase(app.results.rows()[0].id);
    click_at(app.result_order_control);
    assert(state.ui_page==7);
    draw_frame(app,7);
    assert(app.group_order_completions==1&&app.group_order_job.snapshot.factor=="233");
    assert(std::abs(app.group_order_job.input_digits-std::log10(233.0))<1e-9);
    assert(std::abs(app.group_order_job.input_bits-std::log2(233.0))<1e-9);
    assert(app.group_order_job.snapshot.sigma=="26"&&app.group_order_job.snapshot.profile==1);
    assert(app.group_order_job.snapshot.backend==1&&app.group_order_input.gp=="./missing-order-fixture.exe");

    auto multiple=row(77,77,7);
    multiple.insert(multiple.size()-2,",\"stage\":2,\"sigma\":27,\"param\":2,\"factors\":[\"65537\",\"00018446744073709551616\"]");
    multiple.replace(multiple.find("\"NF\""),4,"\"F\"");
    write(b,read(b)+multiple);
    assert(app.results.refresh());
    app.result_view_dirty=true;
    app.selected_results.clear();
    state.ui_page=1;
    state.ui_right_pages=1<<7;
    frame();
    const auto* table=ImGui::TableFindByID(table_id);
    assert(table&&app.results.rows()[app.result_indices.front()].target=="M77");
    const float row_height=ImGui::GetFontSize()+2*table->RowCellPaddingY;
    const float second_factor_x=table->Columns[8].WorkMinX+ImGui::CalcTextSize("65537,").x+ImGui::GetStyle().ItemInnerSpacing.x+5;
    click_at({second_factor_x,table->OuterRect.Min.y+1.5f*row_height});
    assert(state.ui_page==1&&state.ui_right_page==7&&app.selected_results.empty());
    draw_frame(app,7);
    assert(app.group_order_completions==2&&app.group_order_job.snapshot.factor=="00018446744073709551616");
    assert(std::abs(app.group_order_job.input_digits-64*std::log10(2.0))<1e-9);
    assert(std::abs(app.group_order_job.input_bits-64.0)<1e-9);
    assert(app.group_order_job.snapshot.sigma=="27"&&app.group_order_job.snapshot.profile==5);
    // Paste through ImGui, using the missing GP fixture so no real job runs.
    const auto order_frame=[&]{draw_frame(app,7);};
    const auto order_click=[&](ImVec2 pos){
        io.AddMousePosEvent(pos.x,pos.y);order_frame();
        io.AddMouseButtonEvent(0,true);order_frame();
        io.AddMouseButtonEvent(0,false);order_frame();order_frame();
    };
    const auto paste=[&](const char* field,const std::string& text){
        const auto box=app.group_order_form.fields.at(field);
        order_click({box.input_min.x+5,(box.input_min.y+box.input_max.y)*.5f});
        clipboard=text;
        io.AddKeyEvent(ImGuiMod_Ctrl,true);
        for(const auto key:{ImGuiKey_A,ImGuiKey_V}){
            io.AddKeyEvent(key,true);order_frame();
            io.AddKeyEvent(key,false);order_frame();
        }
        io.AddKeyEvent(ImGuiMod_Ctrl,false);order_frame();
    };
    const std::string max_sigma="18446744073709551615";
    const std::string padded_factor=std::string(1230,'0')+"1009";
    paste("factor","  "+padded_factor+" ");
    paste("sigma"," "+max_sigma+"  ");
    order_click(app.group_order_calculate);
    assert(app.group_order_input.factor==padded_factor&&app.group_order_input.sigma==max_sigma);
    assert(app.group_order_job.snapshot.factor==padded_factor&&app.group_order_job.snapshot.sigma==max_sigma);
    assert(app.group_order_input.gp=="./missing-order-fixture.exe");
    for(const auto& invalid:{"   "," 10 09 "," +1009 "}){
        paste("factor",invalid);
        order_click(app.group_order_calculate);
        assert(!app.group_order_job.error.empty()&&!app.group_order_job.busy());
    }
    paste("factor",u8" \u3000\u00a01009\u3000 ");
    for(const auto& invalid:{" 2 6 "," 18446744073709551616 ","   "}){
        paste("sigma",invalid);
        order_click(app.group_order_calculate);
        assert(!app.group_order_job.error.empty()&&!app.group_order_job.busy());
    }
    paste("sigma",u8"\u00a0 26 \u3000");
    order_click(app.group_order_calculate);
    assert(app.group_order_job.snapshot.factor=="1009"&&app.group_order_job.snapshot.sigma=="26");
    ImGui::DestroyContext(context);
    std::cout<<"{\"result_sort_cycle\":true,\"sort_survives_refresh\":true,\"factored_row_both_themes\":true,\"copy_selected_then_new\":true,\"copy_history_restored\":true,\"result_group_order_link\":true}\n";
}
static void stage2_main_config(const fs::path& root,const fs::path& combined) {
    assert(!fs::exists(root));
    fs::create_directories(root);
    const auto config=root/"ecm.toml";
    write(config,"config_version = 4\n[shared]\nworker_count = 3\nworktodo_file = \"worktodo.txt\"\n"
        "[stage2]\ndevice = \"gpu\"\nstage2_gpu_device = 0\n[gui]\nstage2_exe = \""+
        combined.generic_u8string()+"\"\n[worker.3]\ndevice = \"cPu\"\n");
    write(root/"worktodo.txt","[Worker #1]\nECMSTAGE2N=first.save,300\n"
        "[Worker #2]\n[Worker #3]\nECMSTAGE2N=third.save,300\n");
    ecmgui_v2::UiState state;
    ecmgui_v2::App app(state,stdout);
    app.initialize(config.u8string(),true);
    const auto& workers=app.controller.workers();
    assert(workers.size()==3&&workers[2].stage2);
    assert(fs::equivalent(fs::u8path(workers[2].exe),combined));
    assert(workers[2].execution_target=="cpu"&&!workers[2].duplicate_device);
    assert(workers[0].execution_target=="gpu");
}
// Exercise presentation and publication without invoking the numerical engine.
static void probability_page_ui(const fs::path& root) {
    using namespace ecmgui_v2;
    std::string language_error;
    assert(ui::load_languages(ecmgui::exe_dir()+"/localization/v2",language_error,"chineseSimplified.xml"));
    assert(!fs::exists(root));
    fs::create_directories(root);
    auto* context=ImGui::CreateContext();
    auto& io=ImGui::GetIO();
    io.IniFilename=nullptr;
    io.DisplaySize={1920,1080};
    io.DeltaTime=1.f/60;
    io.BackendFlags|=ImGuiBackendFlags_RendererHasTextures;
    ui::Fonts fonts;
    fonts.reload(false,false,stdout);
    UiState preferences;
    preferences.ui_probability_auto=false;
    auto app=std::make_unique<App>(preferences,stdout);
    auto& plan=app->probability_plan;
    auto& request=app->probability_request;
    assert(plan.tf_depth==68&&plan.trial==App::ProbabilityPlan::Trial::Unknown);
    assert(request.parameters.stage2&&request.parameters.ratio_mode&&request.parameters.b2_ratio==100);
    const auto lo=request.size_min,hi=request.size_max;
    app->set_factor_digits(true);
    assert(request.decimal_digits&&request.size_min!=lo&&request.size_max!=hi);
    app->set_factor_digits(false);
    assert(std::abs(request.size_min-lo)<1e-10&&std::abs(request.size_max-hi)<1e-10);

    const auto config=root/"page.toml",queue=root/"preview.txt";
    write(config,"config_version=4\n[shared]\nworker_count=1\nworktodo_file='preview.txt'\n"
                 "[gui]\nprobability_auto=false\n[primenet]\nenabled=false\n");
    const std::string rows="[Worker #1]\nECM2=N/A,1,2,127,-1,10,20,3\n"
        "ECM2=,1,2,127,-1,10,20,3\nECM2=FFT2=128K,1,2,127,-1,10,20,3,0\n"
        "ECM2=1,2,101,-1,10,20,3,18446744073709551616\n"
        "ECM2=1,2,101,-1,10,20,3,bad\nECM2=1,2,101,-1,10,20,3,0,extra\n"
        "ECM2=1,2,101,-1,10,20,3,0,\"23\"junk\nECM2=1,2,101,-1,10,20,3,0,\"23,,47\"\n"
        "ECMSTAGE1=1,2,37,-1,\"m3_m37_11e6.save\",0,20,9,\"223,616318177\"\n";
    write(queue,rows);
    assert(app->load_config(config.u8string()));
    app->read_probability_tasks();
    assert(app->probability_tasks.size()==4&&read(queue)==rows);
    app->import_probability_task(app->probability_tasks.front());
    plan.trial=App::ProbabilityPlan::Trial::Known;
    plan.tf_depth=63;
    app->t_level_request.starting_level=75;
    app->t_level_request.history.push_back(request.parameters);
    app->import_probability_task(app->probability_tasks.back());
    assert(plan.tf_depth==68&&!app->t_level_request.starting_level&&app->t_level_request.history.empty());
    app->import_probability_task(app->probability_tasks.front());
    assert(plan.trial==App::ProbabilityPlan::Trial::Unknown&&plan.tf_depth==63);
    assert(app->t_level_request.starting_level==75&&app->t_level_request.history.size()==1);

    app->poll_probability(0);
    assert(preferences.ui_probability_ratio);
    std::promise<App::ProbabilityOutput> stale;
    app->probability_job=stale.get_future();
    app->restore_probability();
    assert(app->probability_history_drafts.empty());
    App::ProbabilityOutput old;
    old.planned_tf=99;
    stale.set_value(std::move(old));
    app->poll_probability(1);
    assert(!app->probability_job.valid()&&!plan.planned_tf&&plan.dirty);
    std::promise<App::ProbabilityOutput> failed;
    app->probability_job=failed.get_future();
    failed.set_exception(std::make_exception_ptr(std::runtime_error("mock failure")));
    app->poll_probability(2);
    assert(plan.error=="probability.failed"&&!plan.dirty);
    assert(app->probability_cache.empty());
    std::promise<App::ProbabilityOutput> ready;
    app->probability_job=ready.get_future();
    App::ProbabilityOutput sample;
    sample.planned_tf=80;
    ready.set_value(std::move(sample));
    app->poll_probability(3);
    assert(plan.error.empty()&&plan.planned_tf==80);
    assert(app->probability_cache.size()==1&&!app->probability_cached);
    using Mode=App::ProbabilityPlan::Mode;
    plan.mode=Mode::Target;
    plan.change();
    app->poll_probability(4);
    assert(plan.dirty&&!app->probability_cached);
    std::promise<App::ProbabilityOutput> obsolete;
    app->probability_job=obsolete.get_future();
    plan.mode=Mode::Batch;
    plan.change();
    app->poll_probability(5);
    assert(app->probability_cached&&!plan.dirty&&plan.planned_tf==80);
    App::ProbabilityOutput late;
    late.planned_tf=77;
    obsolete.set_value(std::move(late));
    app->poll_probability(6);
    assert(!app->probability_job.valid()&&app->probability_cache.size()==1&&plan.planned_tf==80);

    // Distinct snapshots, exact keys and eviction are tested with dummy UI outputs.
    const double original=request.parameters.curves;
    const auto edit=[&](double value){
        request.parameters.curves=value;
        plan.change();
        app->poll_probability(7);
    };
    for(size_t i=1;i<=App::probability_cache_limit;++i){
        edit(original+static_cast<double>(i));
        assert(plan.dirty&&!app->probability_cached);
        std::promise<App::ProbabilityOutput> job;
        app->probability_job=job.get_future();
        App::ProbabilityOutput out;
        out.planned_tf=100.0+static_cast<double>(i);
        job.set_value(std::move(out));
        app->poll_probability(8);
    }
    assert(app->probability_cache.size()==App::probability_cache_limit);
    edit(original);
    assert(plan.dirty&&!app->probability_cached);
    edit(std::nextafter(original+1,original));
    assert(plan.dirty&&!app->probability_cached);
    edit(original+1);
    assert(!plan.dirty&&app->probability_cached&&plan.planned_tf==101);
    preferences.ui_probability_auto=true;
    app->poll_probability(10);
    assert(!app->probability_job.valid());
    preferences.ui_probability_auto=false;
    app->restore_probability();
    assert(app->probability_cache.empty()&&!app->probability_cached);

    std::string result_text;
    static std::string copied_summary;
    ImGui::GetPlatformIO().Platform_SetClipboardTextFn=[](ImGuiContext*,const char* value){copied_summary=value;};
    const auto frame=[&](float width,bool zh,const char* key=nullptr,bool capture=false){
        fonts.chinese=zh;
        ImGui::NewFrame();
        ImGui::SetNextWindowSize({width,plan.history==App::ProbabilityPlan::History::Batches?980.f:340.f});
        ImGui::Begin("page-ui",nullptr,ImGuiWindowFlags_NoSavedSettings);
        if(capture)ImGui::LogToBuffer(0);
        app->draw_page({},fonts,3);
        if(capture){
            result_text=ImGui::GetCurrentContext()->LogBuffer.c_str();
            ImGui::LogFinish();
        }
        const auto& children=ImGui::GetCurrentWindow()->DC.ChildWindows;
        assert(children.Size==1);
        const float scroll=children[0]->Scroll.y;
        if(key&&std::string_view(key)=="t_level.remove_history"){
            ImGui::ActivateItemByID(ImHashStr(ui::text(key,zh),0,children[0]->GetID(0)));
        }else if(key&&std::string_view(key)=="probability.copy_summary"){
            ImGui::ActivateItemByID(children[0]->GetID(ui::text(key,zh)));
        }else if(key&&std::string_view(key)=="probability.relative"){
            ImGui::ActivateItemByID(ImHashStr("###check",0,children[0]->GetID(ui::text(key,zh))));
        }else if(key&&(std::string_view(key)=="probability.depth"||std::string_view(key)=="probability.run")){
            ImGui::ActivateItemByID(ImHashStr(ui::text(key,zh),0,children[0]->GetID("mode")));
        }else if(key)ImGui::ActivateItemByID(ImGui::GetID(ui::text(key,zh)));
        ImGui::End();
        ImGui::Render();
        assert(!app->probability_job.valid());
        return scroll;
    };
    for(bool zh:{false,true}){
        const float width=zh?1500.f:460.f;
        frame(width,zh);
        frame(width,zh,"probability.jump_results");
        const auto fixed=app->calculate_control;
        frame(width,zh);
        assert(frame(width,zh)>0);
        assert(app->calculate_control.y==fixed.y&&app->calculate_control.x==fixed.x);
        frame(width,zh,"probability.jump_inputs");
        frame(width,zh);
        assert(frame(width,zh)==0);
    }
    const auto activate=[&](const char* label){frame(1500,true,label);frame(1500,true);};
    activate("probability.depth");
    assert(plan.mode==Mode::Target);
    using Plan=App::ProbabilityPlan;
    plan.history=Plan::History::Level;
    app->t_level_request.starting_level=Plan::input_level(40,true);
    app->t_level_request.target=Plan::input_level(45,true);
    activate("probability.relative");
    assert(plan.mode==Mode::Increase&&preferences.ui_probability_mode==2);
    assert(std::abs(Plan::display_level(plan.level_increase,true,true)-5)<1e-10);
    activate("probability.run");
    assert(plan.mode==Mode::Batch);
    activate("probability.depth");
    assert(plan.mode==Mode::Increase);
    activate("probability.relative");
    assert(plan.mode==Mode::Target&&preferences.ui_probability_mode==1);
    assert(std::abs(Plan::display_level(app->t_level_request.target,true)-45)<1e-10);
    plan.goal=Plan::Goal::Trial;
    plan.trial=Plan::Trial::Known;
    plan.tf_target=75;
    activate("probability.relative");
    assert(plan.tf_increase==7);
    plan.tf_increase=9;
    activate("probability.relative");
    assert(plan.tf_target==77);
    plan.goal=Plan::Goal::Level;
    plan.history=App::ProbabilityPlan::History::Batches;
    auto& history=app->t_level_request.history;
    history.assign(3,request.parameters);
    history[1].curves=22;
    frame(1500,true,"t_level.remove_history");
    frame(1500,true);
    assert(history.size()==2&&history.front().curves==22);
    // Mock display values only. Exercise the result widgets without starting a job.
    using Status=App::AnyFactorEstimate::Status;
    plan.dirty=plan.edited=false;
    app->probability_ready=app->t_level_ready=true;
    app->t_level_result.total_level=100;
    app->t_level_result.previous_level=95;
    plan.any_factor.status=Status::Available;
    plan.any_factor.at_least_one=.125;
    plan.any_factor.tf_unknown_used_ecm=true;
    plan.any_factor.curve={{90,.1,.09},{100,.125,.11}};
    app->t_level_result.points={{90,.4,.3},{100,.6,.5}};
    app->probability_result.parameters.factor_bits=95;
    app->probability_result.sizes={{80,.3,.4,.2},{110,.2,.3,.1}};
    for(const bool zh:{true,false}){
        const float width=zh?1500.f:460.f;
        frame(width,zh,"probability.jump_results");
        frame(width,zh);
        frame(width,zh,nullptr,true);
        assert(result_text.find(ui::text("probability.batch_suffix",zh))!=std::string::npos);
        assert(result_text.find(ui::text("probability.total_suffix",zh))!=std::string::npos);
        assert(result_text.find(std::string("—")+ui::text("probability.total_suffix",zh))!=std::string::npos);
        auto* parent=ImGui::FindWindowByName("page-ui");
        auto* body=parent->DC.ChildWindows[0];
        auto* metrics=ImGui::TableFindByID(body->GetID("snapshot-metrics"));
        assert(metrics&&metrics->ColumnsCount==(zh?3:1));
        const auto pos=metrics->OuterRect.Min;
        io.AddMousePosEvent(pos.x+20,pos.y+12);
        bool hover=false;
        for(int i=0;i<30;++i){
            frame(width,zh);
            for(auto* window:ImGui::GetCurrentContext()->Windows)
                if(window->Active&&(window->Flags&ImGuiWindowFlags_Tooltip))hover=true;
        }
        assert(hover);
        if(zh){
            // The first chart is already open without a header click.
            const auto plot=ImHashStr("plot",0,body->GetID("any-factor-t-level"));
            bool sampled=false;
            for(float y=metrics->OuterRect.Max.y+80;y<body->ClipRect.Max.y&&!sampled;y+=20){
                io.AddMousePosEvent(pos.x+200,y);
                frame(width,zh);
                if(ImGui::GetCurrentContext()->HoveredId!=plot)continue;
                for(auto* window:ImGui::GetCurrentContext()->Windows)
                    if(window->Active&&(window->Flags&ImGuiWindowFlags_Tooltip))sampled=true;
            }
            assert(sampled);
        }
        io.AddMousePosEvent(-1,-1);
    }
    // Keep the two unit selectors independent and use a mock value absent from the charts.
    auto& snapshot=app->probability_result;
    snapshot.parameters.curves=1;
    snapshot.probability.selected=.125;
    plan.specified_total=.5075;
    for(bool zh:{false,true}){
        for(bool digits:{false,true}){
            preferences.ui_probability_t_level_digits=!digits;
            snapshot.request.decimal_digits=digits;
            snapshot.parameters.factor_bits=ecmgui::probability_ui::bits_from_size(45,digits);
            frame(1500,zh,"probability.jump_results");
            frame(1500,zh);
            copied_summary.clear();
            frame(1500,zh,"probability.copy_summary",true);
            frame(1500,zh);
            const std::string batch=std::string("12.5%")+ui::text("probability.batch_suffix",zh);
            const std::string total=std::string("50.75%")+ui::text("probability.total_suffix",zh);
            assert(result_text.find(batch)!=std::string::npos&&result_text.find(total)!=std::string::npos);
            const std::string size=std::string("45")+(digits?ui::text("probability.result_digits",zh):" bit");
            assert(copied_summary.find(size+")  "+batch+"  "+total)!=std::string::npos);
        }
    }
    plan.specified_total=0.5;
    snapshot.parameters.factor_bits=100;
    frame(1500,true,"probability.jump_results");
    frame(1500,true);
    frame(1500,true,nullptr,true);
    const std::string total_label=ui::text("probability.total_suffix",true);
    assert(result_text.find("50%"+total_label)!=std::string::npos);
    assert(result_text.find("—"+total_label)==std::string::npos);
    plan.specified_total.reset();
    app->probability_result.parameters.factor_bits=130;
    frame(1500,true,nullptr,true);
    assert(result_text.find("—"+total_label)!=std::string::npos);
    plan.history=Plan::History::None;
    frame(1500,true,nullptr,true);
    assert(result_text.find(total_label)!=std::string::npos&&result_text.find("—"+total_label)==std::string::npos);
    plan.any_factor.status=Status::Unavailable;
    plan.any_factor.reason="probability.any_factor.need_tf";
    frame(460,true);
    plan.any_factor.status=Status::Zero;
    app->t_level_result.already_sufficient=true;
    frame(1500,false);
    app->probability_ready=app->t_level_ready=false;
    plan.planned_tf=75;
    frame(460,true);
    app.reset();
    ImGui::DestroyContext(context);
    std::cout<<"PASS: probability page UI, mock snapshots, queue preview and history isolation\n";
}

static void primenet_schedule_widths() {
    using namespace ecmgui_v2;
    auto *context = ImGui::CreateContext();
    auto &io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.DisplaySize = {2400, 900};
    io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures;
    ui::Fonts fonts;
    fonts.reload(true, false, stdout);
    PrimeNetPanel panel;
    const auto layout = [&](float width, bool zh) {
        ImGuiID id = 0;
        // Let ImGui measure the rows, apply the widths and update the scroll range.
        for (int i = 0; i < 4; ++i) {
            ImGui::NewFrame();
            ImGui::SetNextWindowPos({0, 0});
            ImGui::SetNextWindowSize({width, 600});
            ImGui::Begin("schedule", nullptr, ImGuiWindowFlags_NoSavedSettings);
            id = ImGui::GetID("##pn.workers");
            panel.draw_worker_table(zh);
            ImGui::End();
            ImGui::Render();
        }
        const auto *table = ImGui::TableFindByID(id);
        assert(table && table->ColumnsCount == 7);
        return table;
    };
    panel.status = ecm_results::json::parse(R"({"workers":[{"worker":1,"status":"ready"}]})");
    const auto short_width = layout(2200, false)->Columns[6].WidthGiven;
    panel.status = ecm_results::json::parse(R"({"workers":[
        {"worker":1,"status":"ready"},
        {"worker":2,"work_preference":161,"last_preference":161,"preference_status":"sent",
         "worktodo_tasks":12345,"seconds":86399,"duration_state":"partial",
         "status":"unknown_duration","timing_wait":"stage1_rate"}]})");
    for (const bool zh : {false, true}) {
        ImGui::GetStyle().FontScaleMain = zh ? 1.5f : 1.0f;
        const auto *wide = layout(2200, zh);
        assert(wide->InnerWindow->ScrollMax.x == 0);
        if (!zh) assert(wide->Columns[6].WidthGiven > short_width);
        for (const auto &col : wide->Columns) {
            const auto right = std::max(col.ContentMaxXHeadersIdeal,
                                        std::max(col.ContentMaxXFrozen, col.ContentMaxXUnfrozen));
            assert(right <= col.WorkMaxX + 1.0f);
        }
        const auto *narrow = layout(340, zh);
        assert(narrow->InnerWindow->ScrollMax.x > 0 && narrow->FreezeColumnsRequest == 1);
    }
    auto rows = panel.status.get("workers");
    const auto short_row = rows.items.front();
    rows.items.assign(12, short_row);
    panel.status.set("workers", std::move(rows));
    ImGui::GetStyle().FontScaleMain = 1.0f;
    const auto *many = layout(2200, false);
    assert(many->InnerWindow->ScrollMax.y > 0 && many->FreezeRowsRequest == 1);
    assert(many->Columns[6].WidthGiven == short_width);
    ImGui::DestroyContext(context);
    std::cout << "{\"primenet_schedule_widths\":true,\"horizontal_scroll\":true,\"vertical_scroll\":true}\n";
}

int main(int argc,char** argv){
    if(argc==3&&(std::string_view(argv[1])=="--results-ui" || std::string_view(argv[1])=="--stage1-details" ||
                 std::string_view(argv[1])=="--worker-web")){
        const auto root=fs::absolute(fs::u8path(argv[2]));
        assert(!fs::exists(root));
        fs::create_directories(root);
        std::string error;
        assert(ecmgui_v2::ui::load_languages(ecmgui::exe_dir()+"/localization/v2",error));
        if(std::string_view(argv[1])=="--worker-web"){
            worker_web_contract(root,fs::u8path(ecmgui::exe_dir())/"ecm_gui_v2_fake_worker.exe");
        }
        else if(std::string_view(argv[1])=="--stage1-details"){
            stage1_details(root);
            stage1_cpu_details(root,fs::u8path(ecmgui::exe_dir())/"ecm_gui_v2_fake_worker.exe");
        }
        else result_table_contract(root);
        return 0;
    }
    if(argc==3&&std::string_view(argv[1])=="--probability-ui"){
        probability_page_ui(fs::absolute(fs::u8path(argv[2])));
        return 0;
    }
    if(argc==4&&std::string_view(argv[1])=="--stage2-main-config") {
        stage2_main_config(fs::absolute(fs::u8path(argv[2])),fs::absolute(fs::u8path(argv[3])));
        return 0;
    }
    pause_schedule_rules();
    std::string localization_error;assert(ecmgui_v2::ui::load_languages(ecmgui::exe_dir()+"/localization/v2",localization_error));
    if (argc == 2 && std::string_view(argv[1]) == "--primenet-schedule") {
        primenet_schedule_widths();
        return 0;
    }
    {
        ecmgui::WorkerView worker;
        worker.stage1_execution = ecmgui::parse_line("Stage1 execution: curve=mont param=m3 backend=opencl "
            "algorithm=param3 field_mul=fios field_sqr=fios_sym workgroup=64 iter_total=89").stage1;
        const auto display = ecmgui_v2::ui::stage1_execution(worker.stage1_execution,false);
        assert(display.find("mul=fios | sqr=fios_sym | WG=64 | iter=89") != std::string::npos);
        const auto pick = ecmgui::parse_line("stage1_param3_batch_selection: source=tune remaining=9000 "
            "batch=8192 policy=balanced penalty=0.1 latency_factor=1.7 score=1345").stage1;
        assert(pick.backend=="opencl" && pick.details.at("selection_batch")=="8192");
        worker.stage1_execution.details.insert(pick.details.begin(),pick.details.end());
        const auto summary = ecmgui_v2::ui::stage1_log_execution(worker.stage1_execution,false);
        for (const auto token : {"balanced","8192","1.7","1345","fios_sym"})
            assert(summary.find(token)!=std::string::npos);
        worker.progress = ecmgui::parse_line("GPU: [===] 100.0%  89, +39 bits (~0.00 s/curve)  "
            "elapsed 0.0s  remaining 0.0s iter_per_s=129139.073").progress;
        assert(ecmgui_v2::ui::worker_progress(worker,false).iterations == "129139");
    }
    if(argc==4&&std::string_view(argv[1])=="--manager-log") {
        const auto root=fs::absolute(fs::u8path(argv[2]));assert(!fs::exists(root));
        const auto fixture=fs::absolute(fs::u8path(argv[3]));
        manager_task_log(root,fixture);
        pm1_batch_progress(root,fixture);
        stage2_paired_views(root,fixture);
        return 0;
    }
    if(argc==4&&std::string_view(argv[1])=="--pm1-batch") {
        const auto root=fs::absolute(fs::u8path(argv[2]));assert(!fs::exists(root));
        pm1_batch_progress(root,fs::absolute(fs::u8path(argv[3])));
        return 0;
    }
    {
        ecmgui::WorkerView worker;
        worker.task="PRP=0123456789abcdef0123456789abcdef,1,2,29,-1,99,0,\"233,1103\"";
        worker.progress=ecmgui::parse_line("prp_progress: iter=12/29 iter_per_s=2.0 elapsed=6 ETA=8.5").progress;
        assert(ecmgui_v2::ui::worker_task(worker,false)=="PRP-CF M29 / Known factors");
        assert(ecmgui_v2::ui::worker_handoff(worker,false).empty());
        assert(ecmgui_v2::ui::worker_stage1_batch(worker).label=="PRP-CF  12 / 29 iter");
        assert(ecmgui_v2::ui::worker_progress(worker,false).iterations=="2");
        worker.progress=ecmgui::parse_line("prp_proof: phase=fold done=40/100 p=29 power=5 batch=2 elapsed=8.0 ETA=13.5 backend=cuda").progress;
        auto fold_display=ecmgui_v2::ui::worker_progress(worker,false);
        assert(fold_display.label.find("40.0%")!=std::string::npos && fold_display.label.find("Fold")!=std::string::npos);
        assert(fold_display.iterations=="--" && fold_display.eta!="--");
        assert(ecmgui_v2::ui::worker_stage1_batch(worker).label.find("M29")!=std::string::npos);
        const std::string level_event="prp_proof: phase=fold done=115/263 p=19550081 power=8 batch=2 elapsed=8.0 ETA=-1 backend=cuda prep=1 fold=0 at=10 factor_bits=78 test=0.5 prep_eta=-1 chain=0 resumed=6 level=7/8 level_done=46/65 fold_eta=13.5";
        worker.progress=ecmgui::parse_line(level_event).progress;
        assert(worker.progress.valid && worker.progress.proof_level==7);
        assert(ecmgui_v2::ui::worker_progress(worker,false).label.find("7/8")!=std::string::npos);
        assert(ecmgui_v2::ui::worker_stage1_batch(worker).label.find("46/65")!=std::string::npos);
        assert(ecmgui_v2::ui::worker_stage1_batch(worker,true).label.find("层 7/8")!=std::string::npos);
        assert(ecmgui_v2::ui::worker_progress(worker,true).eta.find("仅折叠")!=std::string::npos);
        const auto detail=ecmgui_v2::ui::iteration_detail(worker.progress,false);
        assert(detail.find("7/8")!=std::string::npos && detail.find("46/65")!=std::string::npos);
        assert(detail.find("115 / 263")!=std::string::npos && detail.find("ETA --")==std::string::npos);
        auto bad_level=level_event;
        bad_level.replace(bad_level.find("46/65"),5,"45/65");
        assert(!ecmgui::parse_line(bad_level).progress.valid);
        worker.progress=ecmgui::parse_line("prp_proof: phase=verify done=1/4 p=37 power=4 batch=2 elapsed=8 ETA=24").progress;
        assert(ecmgui_v2::ui::worker_progress(worker,false).label.find("Verify")!=std::string::npos);
        assert(ecmgui_v2::ui::worker_stage1_batch(worker).label.find("M37")!=std::string::npos);
        assert(!ecmgui::parse_line("prp_proof: phase=fold done=5/4 p=37").progress.valid);
        auto& lanes=worker.iteration_lanes;
        auto event=[&](const char* line){ecmgui::apply_iteration_event(lanes,ecmgui::parse_line(line).progress);};
        event("iteration_lane: start lane=1 batch=2 p=29 kind=prp");
        event("iteration_lane: start lane=2 batch=2 p=37 kind=prpdc cf=1");
        event("prp_progress: iter=9/29 iter_per_s=2 elapsed=5 ETA=10 batch=2 p=29 lane=1 throughput=5");
        event("prp_progress: iter=13/37 iter_per_s=3 elapsed=5 ETA=8 batch=2 p=37 lane=2 throughput=5");
        assert(lanes.size()==2 && lanes.front().s_per_curve==29./5 && lanes.back().s_per_curve==37./5);
        assert(ecmgui_v2::ui::iteration_details(worker,false,false).find("ETA 10 s")!=std::string::npos);
        assert(ecmgui_v2::ui::iteration_details(worker,false,true).find("PRP-CF DC M37")!=std::string::npos);
        event("prp_proof: phase=prepare done=4/8 p=29 power=2 batch=2 elapsed=2 ETA=-1 backend=cpu prep=0 fold=0 at=10 factor_bits=8 test=0 prep_eta=2");
        assert(lanes.front().factor_bits==8 && lanes.front().prepare_eta==2 && lanes.back().eta_s==8);
        event("prp_proof: phase=fold done=2/5 p=29 power=2 batch=2 elapsed=2 ETA=12 backend=cpu");
        assert(lanes.front().eta_s==12 && lanes.back().s_per_curve==37./3 && lanes.back().prp_dc);
        event("iteration_lane: end lane=1 batch=2 p=29");
        assert(lanes.size()==1 && lanes.front().proof_exponent==37);
        event("iteration_lane: end lane=2 batch=2 p=37");
        assert(lanes.empty());
        event("iteration_lane: start lane=1 batch=2 p=29 kind=pm1");
        event("iteration_lane: start lane=2 batch=2 p=37 kind=pm1");
        event("pm1_stage1_progress: iter=10/100 10.00% iter_per_s=2 elapsed=1s ETA=45s "
              "first_iter=100 old_B1=0 target_B1=1000 phase=stage1 s_per_curve=5 batch=2 p=37 lane=2 throughput=2");
        event("pm1_b1_progress: done=50/100 50.00% elapsed=1s ETA=1s "
              "old_B1=0 target_B1=1000 lane=1 batch=2 p=29");
        assert(lanes.size()==2 && lanes[1].throughput==2 && lanes[1].s_per_curve==50 &&
               lanes[0].pm1_phase=="b1" && lanes[0].throughput==0 && lanes[0].s_per_curve==0);
        event("iteration_lane: end lane=1 batch=2 p=29");
        event("iteration_lane: end lane=2 batch=2 p=37");
        assert(lanes.empty());
        worker.task="Pminus1=0123456789abcdef0123456789abcdef,1,2,37,-1,17,0,60,0,\"223\"";
        worker.stage1_execution=ecmgui::parse_line("pm1_stage1_batch: length=2 batch=2 available=2 target=95% B2=1700").stage1;
        assert(ecmgui_v2::ui::worker_task(worker,false)=="P-1 M37 / Known factors  B1=17  B2=1,700");
        assert(ecmgui_v2::ui::stage1_execution(worker.stage1_execution,false)=="Stage1 CUDA/NTT | length=2");
        assert(ecmgui_v2::ui::worker_handoff(worker,false)=="Stage2 → Prime95");
        worker.progress=ecmgui::parse_line("pm1_stage1_progress: iter=23/100 23.00% iter_per_s=0.000 elapsed=0.0s ETA=--").progress;
        auto display=ecmgui_v2::ui::worker_progress(worker,false);
        assert(display.label=="23.0%" && display.iterations=="--" && display.eta=="--");
        assert(ecmgui_v2::ui::pm1_batch(worker).label=="Pminus1 1–2  23 / 100 iter");
        worker.progress=ecmgui::parse_line("pm1_b1_progress: done=50/100 50.00% elapsed=10.0s ETA=20.0s "
                                           "old_B1=0 target_B1=1000 lane=1 batch=1 p=37").progress;
        display=ecmgui_v2::ui::worker_progress(worker,false);
        assert(display.fraction==.5f && display.label=="Generating B1 50.0%" &&
               display.iterations=="--" && display.eta=="20 s");
        assert(ecmgui_v2::ui::pm1_batch(worker).label==
               "Pminus1  Generating B1  B1=1 → 1,000  50.0%");
        assert(ecmgui_v2::ui::worker_task(worker,false).find("B1=1 → 1,000")!=std::string::npos &&
               ecmgui_v2::ui::worker_task(worker,false).find("Generating B1")!=std::string::npos);
        const auto plan=ecmgui::parse_line("pm1_stage1_ntt: length=2 bpw=20 shape=ibdwt:1:1:1:0 graph=0").stage1;
        worker.stage1_execution.details.insert(plan.details.begin(),plan.details.end());
        worker.progress=ecmgui::parse_line("pm1_stage1_progress: iter=3000000000/6000000000 50.00% iter_per_s=512.000 elapsed=10.0s ETA=72.0s first_iter=4000000000 old_B1=11000 target_B1=17000 phase=finish_old").progress;
        display=ecmgui_v2::ui::worker_progress(worker,false);
        assert(display.fraction==.5f && display.iterations=="512" && display.speed=="--" && display.eta_detail=="72 s (1 m 12 s)");
        assert(ecmgui_v2::ui::worker_task(worker,false)=="P-1 M37 / Known factors  B1=11,000 → 17,000  B2=1,700  |  Finishing old B1");
        assert(ecmgui_v2::ui::worker_task(worker,true).find("完成旧 B1")!=std::string::npos);
        assert(ecmgui_v2::ui::stage1_execution(worker.stage1_execution,false,false,&worker.progress)==
            "Stage1 CUDA/NTT | iter=4000000000 | length=2 | bpw=20 | shape=ibdwt:1:1:1:0 | graph=0");
        worker.progress=ecmgui::parse_line("pm1_stage1_progress: iter=0/0 100.00% iter_per_s=0.000 elapsed=0.0s ETA=0.0s first_iter=0 old_B1=13 target_B1=14 phase=extend").progress;
        assert(ecmgui_v2::ui::worker_task(worker,false).find("Extending B1")!=std::string::npos);
        assert(ecmgui_v2::ui::pm1_batch(worker).fraction==1.f &&
            ecmgui_v2::ui::worker_progress(worker,false).eta=="0 s");
        assert(ecmgui::parse_line("P-1 Stage1 complete M37 B1=17 lane=1 result=223 save=m0000037").hit.factor=="223");
        assert(!ecmgui::parse_line("P-1 Stage1 complete M37 result=gcd=target save=m0000037").is_hit);
        assert(ecmgui::parse_line("P-1 verified k=30/30 errors=0 M37 B1=17 lane=1").kind==ecmgui::LogKind::Event);
    }
    {ecmgui::WorkerView worker;worker.stage2=true;auto& status=worker.stage2_status;
     const auto apply=[&](const char* line){status.apply(ecmgui::parse_line(line).stage2);};
     apply("stage2_plan: save=f.save requested=5 available=5 completed=2 B2=1000 D=210");
     assert(ecmgui_v2::ui::worker_progress(worker,false).speed=="--");
     apply("curve_start: 3/5 record=3 sigma=17 B1=20");
     apply("stage2_full_wall: init=1 main=9 total=10");apply("curve_done: 3/5 record=3 wall=100");
     assert(status.progress(false).s_per_curve==10&&status.progress(false).eta_s==20);
     apply("curve_start: 4/5 record=4 sigma=18 B1=20");assert(status.progress(false).s_per_curve==10);
     apply("curve_done: 4/5 record=4 wall=30");
     assert(status.progress().s_per_curve==20&&status.progress(false).s_per_curve==30);
     auto shown=ecmgui_v2::ui::worker_progress(worker,false);assert(shown.speed=="30.00"&&shown.eta=="30 s");
     apply("curve_start: 5/5 record=5 sigma=19 B1=20");apply("curve_done: 5/5 record=5 wall=0");
     assert(status.progress(false).s_per_curve==0&&ecmgui_v2::ui::worker_progress(worker,false).speed=="--");
     apply("stage2_plan: save=next.save requested=5 available=5 completed=0 B2=1000 D=210");
     assert(status.progress(false).s_per_curve==0&&status.measured_curves==0);}
    {ecmgui::WorkerView worker;worker.stage2=true;auto& status=worker.stage2_status;
     const auto apply=[&](const char* line){status.apply(ecmgui::parse_line(line).stage2);};
     apply("stage2_plan: save=f.save requested=3 available=3 completed=1 remaining=2 B2=40000 D=210");
     assert(ecmgui_v2::ui::worker_progress(worker,false).label=="1 / 3  (33.3%)");
     apply("curve_start: 1/3 record=2 sigma=18 B1=1000 curve_model=ed completed=1");
     assert(status.current==1 && status.done==1 && status.total==3);
     apply("curve_done: 1/3 record=2 completed=2 wall=4 active=4");
     assert(status.done==2 && status.progress(false).eta_s==4);
     apply("curve_start: 3/3 record=4 sigma=18 B1=1000 curve_model=ed completed=2");
     assert(ecmgui_v2::ui::worker_progress(worker,false).label=="2 / 3  (66.7%)");
     apply("curve_done: 3/3 record=4 completed=3 wall=6 active=6");
     assert(ecmgui_v2::ui::worker_progress(worker,false).label=="3 / 3  (100.0%)");}
    {ecmgui::WorkerView worker;worker.resume_pct=23.8;
     auto display=ecmgui_v2::ui::worker_progress(worker,false);assert(display.label=="23.8% (resumed)"&&display.eta=="--"&&display.fraction>.237f&&display.fraction<.239f);
     worker.progress.valid=true;worker.progress.pct=50;worker.progress.curves_done=5;worker.progress.curves_total=10;worker.progress.s_per_curve=2;worker.progress.eta_s=65;
     display=ecmgui_v2::ui::worker_progress(worker,false);assert(display.label=="5 / 10  (50.0%)"&&display.speed=="2.00"&&display.eta=="65 s"&&display.eta_detail=="65 s (1 m 5 s)");
     using ecmgui_v2::ui::eta_text;
     assert(eta_text(3599.8,true)=="3600 s (1 h 0 m 0 s)");
     assert(eta_text(90061,true)=="90061 s (1 d 1 h 1 m 1 s)");
     assert(eta_text(-1)=="--"&&eta_text(std::numeric_limits<double>::infinity())=="--");
     worker.stage2=true;worker.stage2_status.valid=true;worker.stage2_status.total=10;worker.stage2_status.done=2;
     worker.stage2_status.current=3;worker.stage2_status.sigma=17;worker.stage2_status.curve_model="ed";
     display=ecmgui_v2::ui::worker_progress(worker,false);assert(display.label=="2 / 10  (20.0%)"&&display.speed=="--"&&display.eta=="--");
     const auto phase=ecmgui_v2::ui::worker_phase(worker,false);assert(phase.find("sigma=17")!=std::string::npos&&phase.find("param=")==std::string::npos);
     assert(ecmgui_v2::ui::worker_shape(worker)=="B1=--  B2=--*B1=--  S=-- bits  D=--  P=--");
     worker.stage2_status.b1=260000000;worker.stage2_status.b2=1300000000000ULL;worker.stage2_status.bits=4283;worker.stage2_status.d=1381380;worker.stage2_status.p=126720;
     assert(ecmgui_v2::ui::worker_shape(worker)=="B1=260,000,000  B2=5000*B1=1,300,000,000,000  S=4283 bits  D=1381380  P=126720");
     for(bool zh:{false,true})
        assert(ecmgui_v2::ui::worker_phase(worker,zh).find("B1=260,000,000 B2=1,300,000,000,000")!=std::string::npos);
     const auto direct=ecmgui_v2::ui::stage2_construction(worker.stage2_status,false);
     assert(direct.find("Edwards")!=std::string::npos&&direct.find("param=")==std::string::npos&&direct.find("B2=5000*B1=1,300,000,000,000")!=std::string::npos&&direct.find("sigma=17")!=std::string::npos);
     worker.stage2_status.b2=1300130000000ULL;
     assert(ecmgui_v2::ui::stage2_construction(worker.stage2_status,false).find("B2=5000.50*B1=1,300,130,000,000")!=std::string::npos);
     worker.stage2_status.curve_model="mont";worker.stage2_status.param=3;
     assert(ecmgui_v2::ui::stage2_construction(worker.stage2_status,false).find("Montgomery param=3")!=std::string::npos);
     worker.stage2_status.curve_model="ed";worker.stage2_status.param=-1;
     auto batch=ecmgui_v2::ui::stage2_batch(worker.stage2_status,false);assert(!batch.visible);
     worker.stage2_status.phase="Giant points";worker.stage2_status.batch=2;worker.stage2_status.batches=8;worker.stage2_status.batch_left=12;
     batch=ecmgui_v2::ui::stage2_batch(worker.stage2_status,false);assert(batch.visible&&batch.fraction==.25f&&batch.label=="Giant batch 2 / 8"&&batch.remaining=="Phase remaining 12.0 s");
     worker.stage2_status.batch=9;worker.stage2_status.batch_left=-1;
     batch=ecmgui_v2::ui::stage2_batch(worker.stage2_status,true);assert(batch.fraction==1&&batch.remaining=="阶段剩余 --");
     using ecmgui_v2::ui::log_tone;using ecmgui_v2::ui::LogTone;
     assert(log_tone(ecmgui::parse_line("[2026-10-22 12:00:00] Checkpoint saved: test"))==LogTone::Info);
     assert(log_tone(ecmgui::parse_line("stage2_phase: Giant points elapsed=4"))==LogTone::Stage2);
     assert(log_tone(ecmgui::parse_line("FATAL: test"))==LogTone::Error);
     assert(log_tone(ecmgui::parse_line("WARNING: test"))==LogTone::Warning);
     assert(log_tone(ecmgui::parse_line("factor[0]=123"))==LogTone::Success);}
    int mask=0,center=0,right=4;
    for(int i=0;i<5;++i)assert(ecmgui_v2::ui::move_page(mask,center,right,i,true));
    assert(mask==31&&center==6&&ecmgui_v2::ui::move_page(mask,center,right,6,true));
    assert(center==7&&ecmgui_v2::ui::move_page(mask,center,right,7,true));
    assert(center==8&&!ecmgui_v2::ui::move_page(mask,center,right,8,true));
    assert(!ecmgui_v2::ui::move_page(mask,center,right,5,true));
    assert(ecmgui_v2::ui::move_page(mask,center,right,3,false)&&center==8&&!ecmgui_v2::ui::pinned(mask,3));
    assert(!ecmgui_v2::ui::move_page(mask,center,right,-1,true));
    std::string order="0123456";
    assert(ecmgui_v2::ui::reorder_page(order,4,1,false)&&order=="0412356");
    assert(ecmgui_v2::ui::reorder_page(order,0,6,true)&&order=="4123560");
    assert(!ecmgui_v2::ui::reorder_page(order,3,3,false)&&!ecmgui_v2::ui::reorder_page(order,8,2,false));
    using namespace ecmgui_v2::ui;
    {LogVisibility logs;logs.change_view(0);assert(logs.visible(true,false,true)&&!logs.visible(true,false,false));
     logs.change_view(1);logs.manual=true;assert(logs.visible(false,false,false));logs.change_view(2);assert(!logs.visible(true,false,false));
     assert(logs.visible(true,true,false)&&!logs.visible(false,true,false));
     std::vector<ChartSeries> samples{{"speed",{},{{0,100},{1,1.75},{2,2.25},{3,std::numeric_limits<double>::quiet_NaN()}}}};
     const auto fit=chart_bounds(samples,0,true,1,3);assert(fit.ymin>0&&fit.ymin<1.75&&fit.ymax>2.25&&fit.ymax<3);
     assert(chart_bounds(samples).ymin==0&&chart_bounds(samples).ymax>=100);
     const auto none=chart_bounds(samples,0,true,4,5);assert(none.ymin==0&&none.ymax==1);
     samples[0].points={{0,.001},{1,.001}};const auto flat=chart_bounds(samples,0,true);assert(flat.ymin<.001&&flat.ymax>.001&&flat.ymin>=0);
     samples[0].visible=false;const auto hidden=chart_bounds(samples,0,true);assert(hidden.ymin==0&&hidden.ymax==1);}
    assert(language_label("english.xml")=="english"&&language_label("custom.name.XML")=="custom.name");
    assert(language_label("自定义语言.xml")=="自定义语言");
    assert(memory_occupancy(4096,8192)==50);assert(std::isnan(memory_occupancy(1,0)));
    assert(power_value(9.4,55)==9.4&&power_value(165,55)==165);
    assert(power_value(0,55)==0&&power_readout(0,55)=="0.0 / 55 W");
    assert(std::isnan(power_value(590,55))&&std::isnan(power_value(165.000001,55)));
    assert(power_readout(590,55)=="-- / 55 W"&&power_readout(165,55)=="165.0 / 55 W");
    assert(power_value(590,0)==590&&power_readout(590,0)=="590.0 / -- W");
    assert(power_readout(590,std::numeric_limits<double>::quiet_NaN())=="590.0 / -- W");
    assert(power_value(590,285)==590); // Per-device/sample limit, not a global ceiling.
    for(double bad:{-1.,std::numeric_limits<double>::infinity(),std::numeric_limits<double>::quiet_NaN()})assert(std::isnan(power_value(bad,55)));
    assert(std::isnan(power_value(9,55,false))&&power_readout(9,55,false)=="-- / 55 W");
    std::vector<ChartSeries> power_charts{{"power",{},{{-1,power_value(9.2,55)},{-.5,power_value(590,55)},{0,power_value(9.4,55)}}}};
    assert(power_charts[0].points.size()==3&&std::isnan(power_charts[0].points[1].y));
    assert(chart_bounds(power_charts).ymax<11&&chart_nearest(power_charts[0].points,-.5)!=1);
    power_charts[0].points={{0,power_value(590,55)}};assert(chart_nearest(power_charts[0].points,0)==-1&&chart_bounds(power_charts).ymax==1);
    assert(percent(.95)==95&&probability(95)==.95);assert(integer_step(29.9,3)==10&&integer_step(15,3)==5);
    std::vector<ChartSeries> charts{{"measured",{},{{-60,20},{-30,std::numeric_limits<double>::quiet_NaN()},{0,80}}}};
    const auto bounds=chart_bounds(charts);assert(bounds.xmin==-60&&bounds.xmax==0&&bounds.ymax>=80);
    assert(chart_nearest(charts[0].points,-29)==2);assert(chart_bounds(charts,100).ymax==100);
    charts[0].visible=false;const auto empty=chart_bounds(charts);assert(empty.xmax>empty.xmin&&empty.ymax>empty.ymin);
    assert(message("Preview ready: C:/test.toml",true)=="预览已就绪：C:/test.toml");assert(message("raw worker payload",true)=="raw worker payload");
    const auto edwards=ecmgui::curve_divisor(1);assert(edwards>28&&edwards<31);
    assert(ecmgui::curve_divisor(1,true)==26.408122047632308);
    assert(ecmgui::edwards_profiles()==(std::array<int,4>{1,2,6,7}));
    assert(ecmgui::curve_divisor(5,true)==20.15667357813588&&ecmgui::curve_divisor(5)==ecmgui::curve_divisor(0));
    assert(ecmgui::curve_divisor(6,true)==14.16200621274284&&ecmgui::curve_divisor(7,true)==8.510017237617587);
    for(const auto& preset:ecmgui::curve_presets){assert(ecmgui::curve_divisor(preset.id)>0);if(preset.generator)assert(std::string(preset.generator)=="e"||std::string(preset.generator)=="m0"||std::string(preset.generator)=="m2"||std::string(preset.generator)=="m3");}
    ecmgui_v2::ui::SmoothScroll scroll;scroll.add(0,-3);double total=0,x=0,y=0;int steps=0;
    while(scroll.active()){scroll.step(.016,x,y);assert(y<=0);total+=y;assert(++steps<100);}
    assert(std::abs(total+3)<1e-9&&steps>1);
    {auto* context=ImGui::CreateContext();auto& io=ImGui::GetIO();io.IniFilename=nullptr;io.DisplaySize={600,400};io.DeltaTime=1.f/60;
     io.ConfigFlags|=ImGuiConfigFlags_NavEnableKeyboard;io.Fonts->AddFontDefault();unsigned char* pixels;int width,height;io.Fonts->GetTexDataAsRGBA32(&pixels,&width,&height);
     for(float size:{15.f,24.f}){
         ImGui::GetStyle().FontSizeBase=size;ImGui::GetStyle().FramePadding={10,6};bool checked=false;CheckboxMetrics metrics;
         const auto frame=[&](bool disabled=false,bool mixed=false,bool focus=false){
             ImGui::NewFrame();ImGui::SetNextWindowPos({0,0});ImGui::SetNextWindowSize({500,300});ImGui::Begin("checkbox-contract",nullptr,ImGuiWindowFlags_NoSavedSettings);
             if(focus)ImGui::SetKeyboardFocusHere();ImGui::BeginDisabled(disabled);ImGui::PushItemFlag(ImGuiItemFlags_MixedValue,mixed);
             const bool changed=checkbox("Option",&checked,&metrics);ImGui::PopItemFlag();ImGui::EndDisabled();ImGui::End();ImGui::Render();return changed;
         };
         frame();assert(metrics.box<metrics.native_frame*.8f&&metrics.stroke<metrics.box*.1f);
         io.AddMousePosEvent(metrics.min.x+metrics.box*.5f,metrics.min.y+metrics.box*.5f);frame();
         io.AddMouseButtonEvent(0,true);frame();io.AddMouseButtonEvent(0,false);assert(frame()&&checked);
         io.AddMousePosEvent(metrics.max.x+15,metrics.min.y+metrics.box*.5f);frame();
         io.AddMouseButtonEvent(0,true);frame();io.AddMouseButtonEvent(0,false);assert(frame()&&!checked);
         io.AddMouseButtonEvent(0,true);frame(true);io.AddMouseButtonEvent(0,false);assert(!frame(true)&&!checked);
         io.AddMousePosEvent(-100,-100);frame(false,false,true);frame();
         io.AddKeyEvent(ImGuiKey_Tab,true);frame();io.AddKeyEvent(ImGuiKey_Tab,false);frame();
         io.AddKeyEvent(ImGuiKey_Space,true);const bool key_down=frame();io.AddKeyEvent(ImGuiKey_Space,false);const bool key_up=frame();assert((key_down||key_up)&&checked);
         frame(false,true);assert(metrics.mixed);
     }ImGui::DestroyContext(context);}
    assert(argc==2||argc==3);const auto root=fs::absolute(argv[1]);assert(!fs::exists(root));fs::create_directories(root);
    primenet_schedule_widths();
    probability_page_ui(root/"page-ui");
    {
        const auto path=root/"primenet.toml";
        {std::ofstream config(path);config<<"config_version=4\n[shared]\nuser='fixture'\ncomputer='local'\n[primenet]\nuser_id='sample-login'\nenabled=false\nauto_upload_proofs=false\nproof_chunk_mib=3\nprp_checkin_minutes=9\nassignment_guard='normal'\nstage2_backlog_guard='strict'\n";}
        auto* context=ImGui::CreateContext();
        auto& io=ImGui::GetIO();io.IniFilename=nullptr;io.DisplaySize={1100,900};io.DeltaTime=1.f/60;
        io.BackendFlags|=ImGuiBackendFlags_RendererHasTextures;
        ecmgui_v2::ui::Fonts fonts;fonts.reload(false,false,stdout);
        ecmgui_v2::UiState preferences;
        auto panel=std::make_unique<ecmgui_v2::App>(preferences,stdout);
        assert(panel->load_config(path.u8string()));
        panel->tick();
        ecmgui_v2::PrimeNetPanel history;
        const auto eta = [](const char* json) {
            return ecmgui_v2::PrimeNetPanel::worker_eta(ecm_results::json::parse(json));
        };
        assert(eta(R"({"seconds":0,"duration_state":"empty"})")=="0s");
        assert(eta(R"({"seconds":0,"duration_state":"unknown"})")=="—");
        assert(eta(R"({"seconds":0})")=="—");
        assert(eta(R"({"seconds":5})")=="5s");
        assert(eta(R"({"seconds":65})")=="1m 5s");
        assert(eta(R"({"seconds":5400,"duration_state":"partial"})")=="1h 30m*");
        assert(eta(R"({"seconds":3600,"duration_state":"estimated"})")=="1h");
        assert(eta(R"({"seconds":86399})")=="23h 59m");
        assert(eta(R"({"seconds":86400})")=="1d");
        assert(eta(R"({"seconds":486059})")=="5d 15h");
        using Window = ecmgui_v2::HistoryWindow;
        constexpr std::time_t march = 1709251200; // 2024-03-01 00:00 UTC
        history.set_window(Window::Day, march);
        assert(history.from=="2024-02-29T00:00:00Z" && history.to=="2024-03-01T00:00:00Z");
        history.set_window(Window::Today, march+3661);
        assert(history.from=="2024-03-01T00:00:00Z" && history.to=="2024-03-01T01:01:01Z");
        history.set_window(Window::Week, march);
        assert(history.from=="2024-02-23T00:00:00Z" && history.first.days()==29);
        history.set_window(Window::Month, march);
        assert(history.from=="2024-01-31T00:00:00Z");
        history.set_window(Window::All, march);
        assert(history.from=="1970-01-01T00:00:00Z");
        history.first = {2026, 2, 28, 12, 30, 0};
        history.last = {2026, 3, 1, 23, 59, 59};
        history.token="123";
        history.set_window(Window::Custom, march);
        assert(history.token.empty() && history.first.days()==28);
        assert(history.from=="2026-02-28T12:30:00Z" && history.to=="2026-03-01T23:59:59Z");
        history.preview.set_text(std::string(72000, 'a'));
        assert(history.preview.text().size()==72000 && !history.show_uploaded);
        history.action = "history";
        history.accept_reply(ecm_results::json::parse(R"({"count":1,"token":"17"})"));
        assert(history.token == "17");
        history.action = "confirm";
        history.accept_reply(ecm_results::json::parse(R"({"error":"busy"})"));
        assert(history.token == "17");
        history.accept_reply(ecm_results::json::parse(R"({"summary":{"results":1}})"));
        assert(history.token.empty() && !history.selection.has("count"));
        assert(history.summary.get("results").text() == "1");

        // Model a runner holding its lease past several UI ticks, including
        // startup before its named stop event becomes available.
        const auto pid = GetCurrentProcessId();
        const auto event_name = L"Local\\ECM_ELF_PrimeNet_" + std::to_wstring(pid);
        ecmgui_v2::PrimeNetShutdown shutdown{CreateEventW(nullptr, TRUE, FALSE, nullptr), pid};
        assert(shutdown.process && !shutdown.poll());
        HANDLE stop = CreateEventW(nullptr, TRUE, FALSE, event_name.c_str());
        assert(stop && !shutdown.poll() && WaitForSingleObject(stop, 0) == WAIT_OBJECT_0);
        assert(!shutdown.poll() && shutdown.process);
        assert(SetEvent(shutdown.process) && shutdown.poll() && !shutdown.process);
        CloseHandle(stop);

        bool connect_visible=false,connect_disabled=false;
        const auto frame=[&](const char* activate){
            ImGui::NewFrame();ImGui::SetNextWindowSize({780,700});
            ImGui::Begin("primenet-page",nullptr,ImGuiWindowFlags_NoSavedSettings);
            panel->draw_page({},fonts,8);
            assert(ImGui::GetCursorPosY()>100);
            ImGui::PushID("primenet");
            connect_visible=ImGui::GetItemID()==ImGui::GetID(ecmgui_v2::ui::text("pn.connect",fonts.chinese));
            connect_disabled=(ImGui::GetItemFlags()&ImGuiItemFlags_Disabled)!=0;
            if(activate){
                const char* caption=ecmgui_v2::ui::text(activate,fonts.chinese);
                if(std::string(activate)=="pn.https"||std::string(activate)=="pn.consent"){
                    ImGui::PushID(caption);
                    ImGui::ActivateItemByID(ImGui::GetID("###check"));
                    ImGui::PopID();
                }else ImGui::ActivateItemByID(ImGui::GetID(caption));
            }
            ImGui::PopID();
            ImGui::End();ImGui::Render();
        };
        char order[128] = "[\"prp\", \"stage2\", \"prpdc\"]";
        auto order_frame = [&](int row, const char* action) {
            ImGui::NewFrame();
            ImGui::SetNextWindowSize({600,420});
            ImGui::Begin("priority-editor",nullptr,ImGuiWindowFlags_NoSavedSettings);
            const auto* meta = ecm_config::toml_option("shared","priority");
            assert(meta);
            ecmgui_v2::ui::queue_order_editor(order,sizeof(order),meta->conversion,false);
            if (action) {
                ImGui::PushID(row);
                ImGui::ActivateItemByID(ImGui::GetID(action));
                ImGui::PopID();
            }
            ImGui::End();
            ImGui::Render();
        };
        order_frame(1,"up");order_frame(0,nullptr);
        assert(ecm_config::toml_string_array(order).front()=="stage2");
        order_frame(1,ecmgui_v2::ui::text("queue.omit",false));order_frame(0,nullptr);
        assert(ecm_config::toml_string_array(order)==std::vector<std::string>({"stage2","prpdc"}));
        frame(nullptr);frame("pn.onboard");frame(nullptr);
        frame("pn.next");frame(nullptr);
        // Check the consent gate without ever activating the network button.
        frame("pn.https");frame(nullptr);frame("pn.next");frame(nullptr);frame(nullptr);
        assert(connect_visible&&connect_disabled);
        frame("pn.consent");frame(nullptr);frame(nullptr);
        assert(connect_visible&&!connect_disabled);
        frame("pn.back");frame(nullptr);frame("pn.next");frame(nullptr);frame(nullptr);
        assert(connect_visible&&connect_disabled);
        frame("pn.back");frame(nullptr);frame("pn.https");frame(nullptr);frame("pn.next");frame(nullptr);frame(nullptr);
        assert(!connect_visible&&!fs::exists(fs::path(path.u8string()+".primenet")));
        const auto simulator=fs::path(path.u8string()+".primenet-sim");
        assert(!panel->config.dirty()&&!fs::exists(simulator));
        // Run this part only with the matching local simulator next to the GUI fixture.
        if(GetEnvironmentVariableW(L"ECM_TEST_PRIMENET_SIM",nullptr,0)){
            frame("pn.activate");frame(nullptr);
            assert(panel->config.get("primenet","enabled")=="true");
            assert(panel->config.get("primenet","user_id")=="sample-login");
            assert(panel->config.get("primenet","auto_upload_proofs")=="false");
            assert(panel->config.get("primenet","proof_chunk_mib")=="3");
            assert(panel->config.get("primenet","prp_checkin_minutes")=="9");
            assert(panel->config.get("primenet","assignment_guard")=="normal");
            assert(panel->config.get("primenet","stage2_backlog_guard")=="strict");
            assert(panel->config.get("shared","user")=="fixture");
            for(int i=0;i<100&&!fs::exists(simulator/"status.json");++i)Sleep(50);
            const auto status=ecm_results::json::parse(ecm_io::read_file(simulator/"status.json"));
            assert(status.get("mode").text()=="simulation");
            panel->tick();
            frame("pn.recover");frame(nullptr);frame(nullptr);
            const auto modalAction = [&](const char* key, bool checkbox = false) {
                const auto* title = ecmgui_v2::ui::text("pn.communication", fonts.chinese);
                auto* popup = ImGui::FindWindowByName(title);
                assert(popup && popup->Active);
                const auto id = popup->GetID(ecmgui_v2::ui::text(key, fonts.chinese));
                ImGui::ActivateItemByID(checkbox ? ImHashStr("###check", 0, id) : id);
                frame(nullptr);
                frame(nullptr);
            };
            modalAction("pn.manual_only");
            modalAction("pn.contact", true);
            modalAction("pn.save_mode");
            assert(panel->config.get("primenet", "communication_mode") == "manual");
            frame("pn.recover");frame(nullptr);frame(nullptr);
            modalAction("pn.send_now");
            for (int i=0; i<100; ++i) {
                Sleep(50);
                panel->tick();
                auto update = ecm_results::json::parse(ecm_io::read_file(simulator/"status.json"));
                if (update.get("activity").has("last_reconcile_utc")) break;
            }
            assert(read(simulator/"state.json").find("last_reconcile_utc") != std::string::npos);
            assert(panel->config.get("primenet", "communication_mode") == "manual");
            Sleep(100);panel->tick();
            const auto requests = simulator/"requests.jsonl";
            const auto offset = read(requests).size();
            frame("pn.recover");frame(nullptr);frame(nullptr);
            modalAction("pn.recover", true);
            modalAction("pn.update_preferences", true);
            modalAction("pn.send_now");
            for (int i=0; i<100; ++i) {
                Sleep(50);
                panel->tick();
                const auto latest = ecm_results::json::parse(ecm_io::read_file(simulator/"status.json"));
                if (latest.get("activity").get("latest").get("preferences").text() == "1") break;
            }
            std::istringstream sent(read(requests).substr(offset));
            std::string line;
            int calls = 0;
            while (std::getline(sent, line)) {
                const auto po = ecm_results::json::parse(line);
                assert(po.get("t").text() == "po" && po.get("c").text() == "0");
                assert(po.get("nw").text() == "1" && po.get("w").text() == "8");
                ++calls;
            }
            assert(calls == 1);
            const auto latest = ecm_results::json::parse(ecm_io::read_file(simulator/"status.json"));
            const auto& row = latest.get("workers").items.at(0);
            assert(row.has("worktodo_tasks"));
            assert(row.get("assignment_guard").text() == "normal");
            assert(row.get("stage2_backlog_guard").text() == "strict");
            assert(row.get("work_preference").text() == "8" && row.get("last_preference").text() == "8");
            assert(row.get("preference_status").text() == "synced");
            // Exercise the expanded page against the local CLI, with no OS clipboard access.
            static std::string preview_clipboard;
            const std::string stage1 = R"(ECMSTAGE1=1,2,127,-1,"e_127_50000.save",0,2,12)";
            preview_clipboard = stage1 + "\n";
            for (int i=0; i<200; ++i) preview_clipboard += "Pminus1=1,2,131,-1,50000,0\n";
            auto& platform = ImGui::GetPlatformIO();
            platform.Platform_SetClipboardTextFn=[](ImGuiContext*,const char* text){preview_clipboard=text;};
            platform.Platform_GetClipboardTextFn=[](ImGuiContext*){return preview_clipboard.c_str();};
            const auto inspect = [&](const char* action = nullptr) {
                panel->tick();
                ImGui::NewFrame();
                ImGui::SetNextWindowPos({0,0});
                ImGui::SetNextWindowSize({900,2200});
                ImGui::Begin("primenet-inspect",nullptr,ImGuiWindowFlags_NoSavedSettings);
                ImGui::PushID("primenet");
                for(auto key: {"pn.preview","pn.history"})
                    ImGui::GetStateStorage()->SetInt(ImGui::GetID(ecmgui_v2::ui::text(key,fonts.chinese)),1);
                if(action) ImGui::ActivateItemByID(ImGui::GetID(ecmgui_v2::ui::text(action,fonts.chinese)));
                ImGui::PopID();
                panel->draw_page({},fonts,8);
                ImGui::End();
                ImGui::Render();
            };
            io.DisplaySize.y=2300;
            inspect("pn.paste_preview");
            inspect();
            for(int i=0; i<100 && preview_clipboard!=stage1; ++i){
                Sleep(40);
                inspect("pn.copy_row");
                inspect();
            }
            assert(preview_clipboard==stage1);
            inspect("pn.custom_range");
            inspect("pn.full_days");
            inspect("pn.week");
            inspect();
            io.DisplaySize.y=900;
            assert(read(requests).size()==offset+sent.str().size());
            Sleep(100);panel->tick();frame("pn.disable");frame(nullptr);
            assert(panel->config.get("primenet","enabled")=="false");
            assert(!panel->config.get("primenet","last_sync_utc").empty());
        }
        panel.reset();ImGui::DestroyContext(context);
    }
    // Exercise a real queue-empty exit followed by a simulated ga. The
    // network-free fixture is adjacent to this GUI test. Only the CPU
    // computation uses the separately supplied worker executable.
    wchar_t compute_path[32768]{};
    const auto cpu_path_size=GetEnvironmentVariableW(L"ECM_TEST_PRIMENET_CPU",compute_path,32768);
    if(GetEnvironmentVariableW(L"ECM_TEST_PRIMENET_SIM",nullptr,0) && cpu_path_size>0 && cpu_path_size<32768){
        const auto dir=root/"primenet-refill";
        fs::create_directories(dir);
        const auto cfg=dir/"local.toml", simulator=dir/"local.toml.primenet-sim";
        write(dir/"worktodo.txt","[Worker #1]\n");
        write(cfg,"config_version=4\n[shared]\nuser='fixture'\ncomputer='local'\nworktodo_file='worktodo.txt'\n"
                  "[stage1]\nhardware='cpu'\nprp_cf_cache='cache'\nprp_cf_output='proofs'\nprp_cf_power=2\n"
                  "[gui]\nstage1_exe='"+fs::path(compute_path).generic_u8string()+"'\n"
                  "[primenet]\ntransport='simulation'\nenabled=true\nwork_preference=160\nmax_assignments=1\n"
                  "[worker.1]\nautostart=true\n");
        ecmgui_v2::UiState state;
        auto panel=std::make_unique<ecmgui_v2::App>(state,stdout);
        panel->initialize(cfg.u8string(),true);
        auto wait_for=[&](auto pred){
            const auto limit=GetTickCount64()+20000;
            while(GetTickCount64()<limit){
                panel->tick();
                if(pred()) return true;
                Sleep(25);
            }
            return false;
        };
        const auto empty=[&]{
            return panel->controller.workers().front().state()==ecmgui::WorkerRunState::QueueEmpty;
        };
        assert(wait_for([&]{return fs::exists(simulator/"status.json")&&empty();}));
        assert(!panel->task_watch_enabled());
        write(simulator/"mock.json",R"({"assignments":["PRP=AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA,1,2,29,-1,99,0,3,5,\"233\""]})");
        assert(wait_for([&]{
            if(!empty()||!fs::exists(dir/"results.json.txt"))return false;
            auto s=ecm_results::json::parse(ecm_io::read_file(simulator/"status.json"));
            return s.get("outbox").get("accepted").text()=="1" && s.get("proofs").items.size()==1 &&
                   s.get("proofs").items[0].get("state").text()=="uploaded";
        }));
        assert(!fs::exists(dir/"local.toml.primenet"));
        std::cout<<"{\"primenet_queue_empty_refill\":true,\"simulated_receipt\":true}\n";
    }
    generator_split(root);
    workflow_errors(root);
    stage1_details(root);
    if(argc>2){
        const auto fixture=fs::absolute(fs::u8path(argv[2]));
        manager_task_log(root,fixture);
        pm1_batch_progress(root,fixture);
        worker_web_contract(root,fixture);
        generator_while_running(root,fixture);
        stage1_cpu_details(root,fixture);
        stage1_ntt_progress(root,fixture);
    }
    {using namespace ecmgui_v2::ui;
     auto previous=ecmgui::ui::no_phase_seconds(),tuned=ecmgui::ui::no_phase_seconds();previous[5]=20;tuned[5]=80;tuned[2]=10;
     auto timing=ecmgui::ui::stage2_timing(previous,tuned,0);assert(timing.seconds[5]==20&&timing.sources[5]==1&&timing.seconds[2]==10&&timing.sources[2]==2);
     assert(std::abs(timing.fractions()[5]-2./3)<1e-6);
     assert(ecmgui::ui::stage2_timing(previous,tuned,1).seconds[2]==-1&&ecmgui::ui::stage2_timing(previous,tuned,2).seconds[5]==80);
     tuned[2]=std::numeric_limits<double>::infinity();assert(ecmgui::ui::stage2_timing(ecmgui::ui::no_phase_seconds(),tuned,2).seconds[2]==-1);
     assert(ecmgui::ui::stage2_phase_index("Giant points, G trees and fold")==5&&ecmgui::ui::stage2_phase_index("unrecognized")==-1);
     ecmgui::Stage2Curve eds;eds.backend="eds-gw";eds.phase="EDS giant steps";
     assert(ecmgui::ui::stage2_phase_index("Build EDS home window")==2&&ecmgui::ui::stage2_phase_index(eds.phase)==5&&
            ecmgui::ui::stage2_phase_index("EDS final GCD")==7&&stage2_phase_name(eds,false)==eds.phase);
     assert(ecmgui::ui::Stage2Timing{}.fractions(eds)[5]>.5&&ecmgui::ui::Stage2Timing{}.fractions(eds)[3]==0);
     ecmgui::Stage2Status status;status.bits=4283;status.d=1381380;status.b2=1300000000000ULL;
     status.phase="Publish result";assert(ecmgui::ui::stage2_bounded_fraction(status,1)==.99f);
     status.phase="complete";status.current=2;status.done=1;assert(ecmgui::ui::stage2_bounded_fraction(status,1)==.99f);
     status.phase="curve_done";assert(ecmgui::ui::stage2_bounded_fraction(status,0)==1);status.phase.clear();
     const auto tune=root/"tune.toml";
     write(tune,"[profile]\nformat=8\nunit=\"full_stage2\"\n[condition.0]\nuuid_hex=\"aabb\"\n[width.4283.table.0]\ncondition=0\narithmetic_bits=4283\nphase_accounting=\"exclusive_engine_v1\"\nphase_baby_seconds=10\nmatrix=[\n[\"d\",\"b2\",\"phase_giant_loop_seconds\",\"checked\"],\n[1381380,1300000000000,80,6591],\n]\n");
     ecmgui::ui::Stage2Tune table;table.load(tune);auto row=table.lookup(status,"GPU-aabb");assert(table.notice.empty()&&row[2]==10&&row[5]==80);
     assert(table.lookup(status,"GPU-ccdd")[5]==-1);status.d=210;assert(table.lookup(status,"GPU-aabb")[5]==-1);status.d=1381380;
     const auto bad=root/"bad-tune.toml";write(bad,"[profile]\nformat=8\nunit=\"full_stage2\"\n[width.4283.table.0]\nmatrix=[\n[\"d\",\"d\"],\n");table.load(bad);assert(!table.notice.empty()&&table.lookup(status,"GPU-aabb")[5]==-1);
     ecmgui::WorkerView w;w.exe="fixture.exe";w.device=0;
     w.raw={"stage2_plan: save=test.save requested=2 available=2 completed=0 B2=1300000000000 D=1381380",
       "curve_start: 1/2 record=1 sigma=17 B1=20 checksum=verified curve_model=ed",
       "real_shape: B1=20 B2=1300000000000 S_bits=4283 D=1381380 P=126720",
       "stage2_phase: Generate and normalize baby points previous=0 elapsed=0",
       "stage2_phase: Giant points previous=10 elapsed=10",
       "stage2_phase: Normalize fold and descend F tree previous=20 elapsed=30",
       "curve_done: 1/2 record=1 seconds=35"};
     ecmgui::ui::Stage2TimingHistory history;const auto cache=root/"stage2-times.json";history.load(cache);history.observe(w,"GPU-aabb");
     for(const auto& line:w.raw){const auto parsed=ecmgui::parse_line(line);if(parsed.stage2.kind!=ecmgui::Stage2Event::Kind::None)w.stage2_status.apply(parsed.stage2);}
     const auto scope=ecmgui::ui::stage2_scope(w,"GPU-aabb");assert(history.lookup(scope)[2]==10&&history.lookup(scope)[5]==20);
     ecmgui::ui::Stage2TimingHistory restored;restored.load(cache);assert(restored.notice.empty()&&restored.lookup(scope)[5]==20);
     history.observe(w,"GPU-aabb");assert(history.lookup(scope)[5]==20); // No double-count on repeated view/tick.
     const auto corrupt=root/"corrupt-times.json";write(corrupt,"{broken");ecmgui::ui::Stage2TimingHistory retained;retained.load(corrupt);retained.observe(w,"GPU-aabb");assert(read(corrupt)=="{broken"&&!retained.notice.empty());
    }
    {
        // Exercise external edits, Unicode paths, fallback and transactional reload.
        const auto loc=root/fs::u8path("语言资源");fs::create_directories(loc);
        const auto original=fs::u8path(language_directory());
        for(const auto& item:fs::directory_iterator(original))if(item.path().extension()==".xml")fs::copy_file(item.path(),loc/item.path().filename());
        const auto english=read(loc/"english.xml"),chinese=read(loc/"chineseSimplified.xml");
        auto changed=chinese;size_t at=0;bool found=false;
        while((at=changed.find("name=\"已停止\"",at))!=changed.npos){found=true;changed.replace(at,std::strlen("name=\"已停止\""),"name=\"外部编辑测试\"");at+=std::strlen("name=\"外部编辑测试\"");}
        assert(found);write(loc/"chineseSimplified.xml",changed);
        std::string error;assert(load_languages(loc.u8string(),error));assert(message("Stopped",true)=="外部编辑测试");
        // A missing translated entry falls back to the external English baseline.
        auto fallback=chinese;const auto begin=fallback.find("<Item id=\"status.stopped\"");assert(begin!=fallback.npos);fallback.erase(begin,fallback.find("/>",begin)+2-begin);write(loc/"chineseSimplified.xml",fallback);
        assert(load_languages(loc.u8string(),error));assert(std::string(text("status.stopped",true))=="Stopped");
        auto invalid=chinese;const auto format=invalid.find("%.1f s");assert(format!=invalid.npos);invalid.replace(format,4,"%s");write(loc/"chineseSimplified.xml",invalid);
        assert(!load_languages(loc.u8string(),error)&&error.find("format mismatch")!=error.npos);
        assert(std::string(text("status.stopped",true))=="Stopped");
        write(loc/"chineseSimplified.xml",chinese);write(loc/"english.xml","<EcmGui><Native-Langue><Panel id=\"ui\"><Item id=\"bad\" name=\"broken\"/>");
        assert(!load_languages(loc.u8string(),error));
        write(loc/"english.xml",english);assert(load_languages(loc.u8string(),error));
        auto duplicate=chinese;const auto close=duplicate.find("</Panel>");assert(close!=duplicate.npos);duplicate.insert(close,"<Item id=\"status.stopped\" name=\"Duplicate\"/>");write(loc/"chineseSimplified.xml",duplicate);
        assert(!load_languages(loc.u8string(),error)&&error.find("Duplicate")!=error.npos);
        assert(message("Stopped",true)=="已停止");fs::remove(loc/"chineseSimplified.xml");
        assert(load_languages(loc.u8string(),error)&&!error.empty());assert(message("Stopped",true)=="Stopped");
        write(loc/"chineseSimplified.xml",chinese);assert(load_languages(loc.u8string(),error));
        assert(message("Stopped",true)=="已停止");
        write(loc/fs::u8path("自定义语言.xml"),changed);assert(load_languages(loc.u8string(),error,"自定义语言.xml"));
        assert(selected_language_file()=="自定义语言.xml"&&message("Stopped",true)=="外部编辑测试");
        const auto files=language_files();assert(std::find(files.begin(),files.end(),"自定义语言.xml")!=files.end());
        assert(std::none_of(files.begin(),files.end(),[](const auto& name){return name.rfind("options.",0)==0;}));
        assert(!load_languages(loc.u8string(),error,"../chineseSimplified.xml")&&selected_language_file()=="自定义语言.xml");
        assert(!load_languages(loc.u8string(),error,"options.english.xml")&&selected_language_file()=="自定义语言.xml");
        write(loc/"bad-custom.xml",invalid);assert(!load_languages(loc.u8string(),error,"bad-custom.xml")&&selected_language_file()=="自定义语言.xml");
        const std::string legacy="<EcmGui><Native-Langue><Panel id=\"ui\"><Item id=\"start_e4bb9f1e\" name=\"旧版开始\"/><Item id=\"message_24\" name=\"旧版停止\"/></Panel></Native-Langue></EcmGui>";
        write(loc/"legacy.xml",legacy);assert(load_languages(loc.u8string(),error,"legacy.xml"));
        assert(std::string(text("action.start",true))=="旧版开始"&&std::string(text("start_e4bb9f1e",true))=="旧版开始"&&message("Stopped",true)=="旧版停止");
        auto mixed=legacy;const auto panel_end=mixed.find("</Panel>");mixed.insert(panel_end,"<Item id=\"action.start\" name=\"Duplicate\"/>");write(loc/"mixed.xml",mixed);
        assert(!load_languages(loc.u8string(),error,"mixed.xml")&&error.find("Duplicate")!=error.npos&&selected_language_file()=="legacy.xml");
        write(loc/"bad-legacy.xml","<EcmGui><Native-Langue><Panel id=\"ui\"><Item id=\"worker_version_s_8c3af2a1\" name=\"%d\"/></Panel></Native-Langue></EcmGui>");
        assert(!load_languages(loc.u8string(),error,"bad-legacy.xml")&&error.find("format mismatch")!=error.npos&&selected_language_file()=="legacy.xml");
        assert(load_languages(original.u8string(),error));
    }
    const auto cfg=root/"ecm.toml",queue=root/"worktodo.txt";
    write(cfg,"# preserve comment\nconfig_version=4\n[shared]\nworktodo_file=\"worktodo.txt\"\nworker_count=2\n[stage1]\ntarget=\"cpu\"\n[gui]\nfont_size=\"auto\"\n[worker.1]\nautostart=false\n[worker.2]\nautostart=false\n");
    write(queue,"# queue preserved\n[Worker #1]\n[Worker #2]\n");
    ecmgui_v2::UiState state;ecmgui_v2::App app(state,stdout);app.initialize(cfg.u8string(),true);assert(app.ready);
    const auto original=read(cfg);
    assert(app.gen_options.curve_type=="e"&&app.gen_options.aid==ecmgui::AidMode::Keep);
    app.gen_input.set_text("ECM2=0123456789ABCDEF0123456789ABCDEF,1,2,127,-1,100,1,0\n"
                              "ECM=1,2,137,-1,100,1,0\n");
    app.gen_options.use_recommended=false;app.gen_options.curves_fixed=4;app.gen_worker=2;
    assert(app.preview_generator());assert(app.gen_preview.segments.size()==1&&app.gen_preview.segments.front().worker==2);
    const auto kept_aid=app.gen_preview.segments.front().lines;
    assert(kept_aid.size()==2&&kept_aid[0].find("ECMSTAGE1=0123456789ABCDEF0123456789ABCDEF,1,2,127,-1,")==0);
    assert(kept_aid[0].find("e_m127_100.save")!=std::string::npos);
    app.gen_options.aid=ecmgui::AidMode::ReplaceNA;
    assert(!app.apply_generator());
    assert(app.preview_generator());
    assert(app.gen_preview.segments.front().lines[0].find("ECMSTAGE1=N/A,1,2,127,-1,")==0);
    assert(kept_aid[1].find("ECMSTAGE1=1,2,137,-1,")==0);
    assert(app.gen_preview.segments.front().lines[1]=="ECMSTAGE1=N/A,"+kept_aid[1].substr(10));
    app.gen_options.aid=ecmgui::AidMode::Remove;
    assert(!app.apply_generator());
    assert(app.preview_generator());
    assert(app.gen_preview.segments.front().lines[0].find("ECMSTAGE1=1,2,127,-1,")==0);
    assert(app.gen_preview.segments.front().lines[1]==kept_aid[1]);
    app.gen_options.aid=ecmgui::AidMode::Keep;
    assert(app.preview_generator());
    std::strcpy(app.gen_b1,"200");assert(!app.apply_generator());assert(read(queue)=="# queue preserved\n[Worker #1]\n[Worker #2]\n");
    assert(app.preview_generator());write(queue,read(queue)+"# external edit\n");assert(!app.apply_generator());
    assert(app.preview_generator());assert(app.apply_generator());assert(!app.apply_generator());
    const auto appended=read(queue);assert(appended.find("ECMSTAGE1=")>appended.find("[Worker #2]"));
    app.gen_options.curve_type="m3";assert(!app.preview_generator());app.gen_options.curve_type="m0";
    assert(!app.edit_business("gui","font_size","20"));assert(!app.edit_business("stage1","not_known","4"));
    assert(app.edit_business("stage2","b2_ratio","20"));assert(!app.start(1));
    assert(app.preview_generator());assert(app.apply_generator());
    const char* prp="PRP=0123456789abcdef0123456789abcdef,1,2,29,-1,99,0,\"233,1103\"";
    app.gen_input.set_text(prp);
    app.gen_options.use_recommended=true;
    app.gen_options.aid=ecmgui::AidMode::Remove;
    assert(app.preview_generator() && app.gen_preview.segments.front().lines.at(0)==prp);
    const auto imported=ecmgui::preview_prp(std::string(prp)+"\\\n"+prp,2);
    assert(imported.ok && imported.duplicates==1 && imported.segments.front().lines.at(0)==prp);
    assert(!ecmgui::preview_prp(std::string(prp)+"\nECM=1,2,29,-1,100,0,1",2).ok);
    assert(app.apply_generator() && read(queue).find(prp)!=std::string::npos);
    assert(read(queue).find(prp)>read(queue).find("[Worker #2]"));
    assert(app.config.dirty()&&read(cfg)==original);assert(app.save_business());
    assert(read(cfg).find("# preserve comment")!=std::string::npos&&read(cfg).find("font_size=\"auto\"")!=std::string::npos);
    assert(app.edit_business("stage2","b2_ratio","30"));write(cfg,read(cfg)+"# changed externally\n");assert(!app.save_business());assert(app.load_config(cfg.u8string()));
    {
        const auto v4_path = root / "workflow-v4.toml";
        write(v4_path, "config_version = 4\n[shared]\nqueue_order = \"file_order\"\n"
                       "[stage1]\nstage1_gpu_device = 0\n"
                       "[stage2]\nstage2_gpu_device = 1\n"
                       "[worker.2]\nautostart = false\nstage2_gpu_device = 2\n");
        ecmgui_v2::UiState preferences;
        ecmgui_v2::App v4(preferences, stdout);
        assert(v4.load_config(v4_path.u8string()));
        assert(!v4.edit_business("shared", "prp_cf_auto", "true"));
        assert(v4.edit_business("stage1", "prp_cf_auto", "true"));
        assert(v4.edit_business("stage1", "prp_cf_proof", "false"));
        assert(v4.edit_business("stage1", "prp_cf_power", "5"));
        assert(!v4.edit_business("stage1", "prp_cf_power", "11"));
        assert(!v4.edit_business("stage1", "prp_cf_power", "++1"));
        assert(v4.edit_business("stage1", "prp_cf_power", "auto"));
        assert(v4.edit_business("worker.2", "prp_cf_power", "-1"));
        assert(v4.edit_business("worker.2", "prp_cf_power", "+1"));
        assert(v4.edit_business("stage1", "prp_cf_cert", "true"));
        assert(v4.edit_business("worker.2", "prp_cf_keep_points", "true"));
        assert(v4.edit_business("shared", "queue_order", "stage1_first"));
        assert(v4.edit_business("stage1", "ntt_batch_policy", "balanced"));
        assert(v4.edit_business("stage1", "ntt_batch_penalty", "0.15"));
        assert(v4.edit_business("worker.2", "ntt_batch_max_latency_factor", "1.5"));
        assert(!v4.edit_business("stage1", "ntt_batch_policy", "fastest"));
        assert(!v4.edit_business("stage1", "ntt_batch_penalty", "1.5"));
        assert(!v4.edit_business("worker.2", "ntt_batch_max_latency_factor", "0.5"));
        assert(v4.edit_business("worker.2", "stage2_gpu_device", "3"));
        assert(v4.edit_business("worker.2", "autostart", "true"));
        assert(!v4.edit_business("shared", "queue_order", "unknown"));
        assert(v4.edit_business("worker.2", "queue_order", "[\"prpdc\", \"prp\", \"stage2\"]"));
        assert(!v4.edit_business("worker.2", "queue_order", "[\"prp\", \"PRP\"]"));
        assert(v4.save_business());
        const auto saved = read(v4_path);
        assert(saved.find("prp_cf_auto = true") > saved.find("[stage1]") &&
               saved.find("prp_cf_auto = true") < saved.find("[stage2]"));
        assert(saved.find("prp_cf_power = \"+1\"") != saved.npos &&
               saved.find("prp_cf_power = \"auto\"") != saved.npos &&
               saved.find("prp_cf_cert = true") != saved.npos &&
               saved.find("prp_cf_keep_points = true") != saved.npos);
        assert(saved.find("queue_order = \"stage1_first\"") != saved.npos &&
               saved.find("stage2_gpu_device = 3") != saved.npos &&
               saved.find("autostart = true") != saved.npos);
        const auto first = ecmgui::preview_stage1(ecm_config::preview_entries(v4.config.lines(), 2));
        const auto second = ecmgui::preview_stage2(ecm_config::preview_entries(v4.config.lines(), 2));
        assert(first.device == 0 && second.device == 3);
        assert(first.worktodo_priority.rank(ecm_config::QueueKind::PrpDC) == 0 &&
               second.worktodo_priority.rank(ecm_config::QueueKind::Stage2) == 2);
        assert(first.ntt_batch_policy=="balanced" && first.ntt_batch_penalty==0.15 &&
               first.ntt_batch_max_latency_factor==1.5);
    }
    using namespace ecmgui::probability_ui;Request request;const auto forward=calculate(request);assert(forward.error.empty());
    {
        using Plan=ecmgui_v2::App::ProbabilityPlan;
        assert(Plan::display_level(0,true)==0&&Plan::input_level(0,true)==0);
        for(double value:{1.,30.,45.25,600.}){
            const auto bits=Plan::input_level(value,true);
            assert(bits==bits_from_size(value,true));
            assert(std::abs(Plan::display_level(bits,true)-value)<1e-12);
            assert(Plan::display_level(bits,false)==bits&&Plan::input_level(bits,false)==bits);
            const auto increase=Plan::input_level(2.5,true,true);
            assert(std::abs(Plan::display_level(increase,true,true)-2.5)<1e-12);
            assert(std::abs(Plan::display_level(bits+increase,true)-(value+2.5))<1e-12);
        }
        auto* context=ImGui::CreateContext();
        auto& io=ImGui::GetIO();
        io.IniFilename=nullptr;io.DisplaySize={1680,1200};io.DeltaTime=1.f/60;
        io.BackendFlags|=ImGuiBackendFlags_RendererHasTextures;
        ecmgui_v2::ui::Fonts fonts;fonts.reload(false,false,stdout);
        ecmgui_v2::UiState preferences;
        auto app=std::make_unique<ecmgui_v2::App>(preferences,stdout);
        auto& plan=app->probability_plan;
        auto frame=[&](float width,bool zh,const char* activate=nullptr){
            fonts.chinese=zh;
            ImGui::NewFrame();
            ImGui::SetNextWindowSize({width,1050});
            ImGui::Begin("probability-page",nullptr,ImGuiWindowFlags_NoSavedSettings);
            app->draw_page({},fonts,3);
            if(activate&&std::string_view(activate)=="t_level.digits"){
                ImGui::PushID(ecmgui_v2::ui::text(activate,zh));
                ImGui::ActivateItemByID(ImGui::GetID("###check"));
                ImGui::PopID();
            }else if(activate)ImGui::ActivateItemByID(ImGui::GetID(activate));
            ImGui::End();ImGui::Render();
        };
        const auto finish_job=[&]{
            assert(app->probability_job.valid());
            assert(app->probability_job.wait_for(std::chrono::seconds(10))==std::future_status::ready);
            app->poll_probability(ImGui::GetTime());
            assert(!app->probability_job.valid());
        };
        const auto calculate_plan=[&]{
            plan.change();
            app->poll_probability(ImGui::GetTime(),true);
            finish_job();
        };
        frame(490,false,"###calculate-snapshot");
        frame(490,false);
        finish_job();
        assert(app->probability_form.columns==1);
        assert(app->probability_ready&&app->t_level_ready);
        assert(app->t_level_result.error.empty()&&app->probability_result.error.empty());
        assert(app->probability_result.parameters.curves==app->t_level_result.batch.curves);
        frame(2200,true);
        assert(app->probability_form.columns==2);
        frame(1500,true);
        assert(app->calculate_control.x<io.DisplaySize.x/2);
        plan.trial=Plan::Trial::Known;plan.tf_depth=75;
        plan.history=Plan::History::Level;app->t_level_request.starting_level=100;
        app->t_level_request.history.push_back(request.parameters);
        plan.mode=Plan::Mode::Increase;plan.level_increase=1;
        calculate_plan();
        assert(app->t_level_result.request.history.empty()&&app->t_level_request.history.size()==1);
        assert(app->t_level_result.request.relative_target&&app->t_level_result.target_level==101);
        assert(app->probability_ready&&app->probability_result.parameters.curves==app->t_level_result.batch.curves);
        assert(preferences.ui_probability_t_level_digits);
        for(bool digits:{false,true}){
            const float width=digits?1500.f:490.f;
            frame(width,digits,"t_level.digits");frame(width,digits);
            assert(preferences.ui_probability_t_level_digits==digits);
            assert(!plan.dirty&&!app->probability_job.valid());
            assert(plan.level_increase==1&&app->t_level_request.starting_level==100);
            assert(app->t_level_ready&&app->t_level_result.target_level==101);
            assert(!app->probability_request.decimal_digits&&plan.tf_depth==75);
        }
        plan.goal=Plan::Goal::Trial;plan.tf_increase=3;
        calculate_plan();frame(490,true);
        assert(plan.planned_tf==78&&!app->probability_ready&&!app->t_level_ready);
        assert(app->probability_form.fields.empty()&&app->probability_curve_controls.empty());
        plan.trial=Plan::Trial::Unknown;
        calculate_plan();
        assert(plan.error=="probability.need_tf"&&!plan.planned_tf);
        plan.mode=Plan::Mode::Target;plan.tf_target=80;
        calculate_plan();
        assert(plan.error.empty()&&plan.planned_tf==80);
        // Verify "any new factor" probability across TF and ECM modes.
        {
            using Est=ecmgui_v2::App::AnyFactorEstimate;
            plan.exponent[0]='\0';plan.factors[0]='\0';
            plan.trial=Plan::Trial::Unknown;
            calculate_plan();
            assert(plan.any_factor.status==Est::Status::Unavailable);
            assert(std::string_view(plan.any_factor.reason)=="probability.any_factor.need_tf");

            plan.trial=Plan::Trial::None;
            calculate_plan();
            assert(plan.any_factor.status==Est::Status::Unavailable);
            assert(std::string_view(plan.any_factor.reason)=="probability.any_factor.need_exponent");

            const auto set_text=[](auto& dst,std::string_view src){
                std::copy_n(src.data(),src.size(),dst);dst[src.size()]='\0';
            };
            set_text(plan.exponent,"127");
            calculate_plan();
            assert(plan.any_factor.status==Est::Status::Available&&plan.any_factor.lower_clamped_by_p);
            assert(std::abs(plan.any_factor.lower_bits-std::log2(255.0))<1e-12);
            assert(plan.any_factor.cofactor_capped&&std::abs(plan.any_factor.upper_bits-63.5)<1e-12);
            assert(plan.any_factor.composite_note);

            set_text(plan.exponent,"100");set_text(plan.factors,"1048576");
            plan.trial=Plan::Trial::Known;plan.tf_depth=30;plan.tf_target=80;
            calculate_plan();
            assert(plan.any_factor.status==Est::Status::Available&&plan.any_factor.cofactor_capped);
            assert(std::abs(plan.any_factor.upper_bits-40.0)<1e-9);
            assert(std::abs(plan.any_factor.at_least_one-(1.0-30.0/40.0))<1e-9);

            set_text(plan.exponent,"20");set_text(plan.factors,"2097152");
            calculate_plan();
            assert(plan.any_factor.status==Est::Status::Unavailable);
            assert(std::string_view(plan.any_factor.reason)=="probability.any_factor.bad_cofactor");

            plan.exponent[0]='\0';plan.factors[0]='\0';
            plan.trial=Plan::Trial::Known;plan.tf_depth=75;plan.tf_target=80;
            calculate_plan();
            assert(plan.any_factor.status==Est::Status::Available&&plan.any_factor.method==Est::Method::TrialRange);
            assert(std::abs(plan.any_factor.expected_count-std::log(80.0/75.0))<1e-12);
            assert(std::abs(plan.any_factor.at_least_one-(1.0-75.0/80.0))<1e-12);
            const double p0=75.0/80.0,lam=std::log(80.0/75.0);
            assert(std::abs(plan.any_factor.exact_one-p0*lam)<1e-12);
            assert(std::abs(plan.any_factor.two_or_more-(1.0-p0*(1.0+lam)))<1e-12);

            for(double b:{70.0,76.0,86.0}){
                plan.tf_depth=b-1.0;plan.tf_target=b;
                calculate_plan();
                assert(plan.any_factor.status==Est::Status::Available);
                assert(std::abs(plan.any_factor.expected_count-std::log(b/(b-1.0)))<1e-12);
                assert(std::abs(plan.any_factor.at_least_one-1.0/b)<1e-12);
            }

            // ECM NHPP integral: default batch (B1=110e6, B2=11e9, 960 curves, Suyama) from TF=75.
            plan.goal=Plan::Goal::Level;plan.mode=Plan::Mode::Batch;
            plan.history=Plan::History::None;plan.tf_depth=75;
            app->probability_request.parameters=request.parameters;
            app->t_level_request.history.clear();
            calculate_plan();
            assert(plan.any_factor.status==Est::Status::Available&&plan.any_factor.method==Est::Method::EcmIntegral);
            assert(std::abs(plan.any_factor.expected_count-0.686142)<5e-4);
            assert(std::abs(plan.any_factor.at_least_one-0.496485)<5e-4);
            frame(1500,true);

            // Adding 960 identical prior curves shrinks new-factor probability to ~4.50%.
            plan.history=Plan::History::Batches;
            app->t_level_request.history.push_back(request.parameters);
            calculate_plan();
            assert(plan.any_factor.status==Est::Status::Available);
            assert(std::abs(plan.any_factor.expected_count-0.046086)<5e-4);
            assert(std::abs(plan.any_factor.at_least_one-0.045040)<5e-4);
            assert(!plan.any_factor.curve.empty()&&plan.any_factor.has_marker);
            // Exact cumulative detection for 960 identical prior curves + 960 current curves: 1 - (1 - batch)^2.
            {
                const double batch_p=cumulative(app->probability_result.probability.selected,app->probability_result.parameters.curves);
                const double expected_total=1.0-(1.0-batch_p)*(1.0-batch_p);
                assert(plan.specified_total.has_value());
                assert(std::abs(*plan.specified_total-expected_total)<1e-12);
                // Stage1-only view with Stage2 enabled must not mix single-stage slice with total history.
                app->probability_request.parameters.scope=Scope::Stage1;
                calculate_plan();
                assert(!plan.specified_total.has_value());
                app->probability_request.parameters.scope=Scope::Combined;
                calculate_plan();
                assert(plan.specified_total.has_value());
            }

            // Unknown TF with prior ECM history (batches) still computes nearly identical result.
            plan.trial=Plan::Trial::Unknown;
            calculate_plan();
            assert(plan.any_factor.status==Est::Status::Available&&plan.any_factor.tf_unknown_used_ecm);
            assert(std::abs(plan.any_factor.expected_count-0.046086)<5e-4);
            assert(std::abs(plan.any_factor.at_least_one-0.045040)<5e-4);
            assert(plan.any_factor.effective_lower_bits>60.0);
            assert(!plan.any_factor.curve.empty()&&plan.any_factor.has_marker);
            // Verify curve matches actual batch probability near marker t-level.
            double nearest_diff=1.0,nearest_prob=0.0;
            for(const auto& pt:plan.any_factor.curve){
                const double d=std::abs(pt.bits-plan.any_factor.marker_bits);
                if(d<nearest_diff){nearest_diff=d;nearest_prob=pt.probability;}
            }
            assert(std::abs(nearest_prob-plan.any_factor.at_least_one)<0.005);
            frame(1500,true);

            // Unknown TF with prior ECM t-level also works.
            plan.history=Plan::History::Level;app->t_level_request.starting_level=100;
            calculate_plan();
            assert(plan.any_factor.status==Est::Status::Available&&plan.any_factor.tf_unknown_used_ecm);
            assert(std::abs(plan.any_factor.expected_count-0.345410)<1e-3);
            assert(std::abs(plan.any_factor.at_least_one-0.292070)<1e-3);
            assert(plan.specified_total.has_value());
            {
                const double batch_p=cumulative(app->probability_result.probability.selected,app->probability_result.parameters.curves);
                assert(*plan.specified_total>batch_p&&*plan.specified_total<=1.0);
                // At factor_bits == starting_level, prior hazard == 1 so miss = exp(-1) * (1 - batch_p).
                const double saved_bits=app->probability_request.parameters.factor_bits;
                app->probability_request.parameters.factor_bits=100;
                calculate_plan();
                const double batch_100=cumulative(app->probability_result.probability.selected,app->probability_result.parameters.curves);
                const double expected_100=1.0-std::exp(-1.0)*(1.0-batch_100);
                assert(plan.specified_total.has_value()&&std::abs(*plan.specified_total-expected_100)<1e-12);
                app->probability_request.parameters.factor_bits=saved_bits;
            }

            // Unknown TF with no prior ECM -> unavailable with need_tf_or_ecm.
            plan.history=Plan::History::None;
            calculate_plan();
            assert(plan.any_factor.status==Est::Status::Unavailable);
            assert(std::string_view(plan.any_factor.reason)=="probability.any_factor.need_tf_or_ecm");

            // Restore state for already_sufficient test.
            plan.trial=Plan::Trial::Known;plan.tf_depth=75;

            // Prior t-level target already met -> 0% with already_sufficient.
            plan.mode=Plan::Mode::Target;app->t_level_request.target=140;
            plan.history=Plan::History::Level;app->t_level_request.starting_level=145;
            calculate_plan();
            assert(plan.any_factor.status==Est::Status::Zero&&plan.any_factor.already_sufficient);

            // Restore test state expected by the following assertions.
            plan.mode=Plan::Mode::Batch;plan.goal=Plan::Goal::Level;
            plan.history=Plan::History::Batches;plan.tf_depth=75;
            app->t_level_request.starting_level=100;
            app->t_level_request.history.clear();
            app->t_level_request.history.push_back(request.parameters);
        }
        plan.history=Plan::History::Batches;plan.mode=Plan::Mode::Batch;
        calculate_plan();frame(960,false);
        assert(app->t_level_result.request.starting_level==0&&app->t_level_result.request.history.size()==1);
        assert(!plan.planned_tf&&app->t_level_ready&&app->probability_ready);
        // Use a new input to exercise debounce rather than revisiting the last snapshot.
        app->probability_request.parameters.curves=17;
        plan.change();app->poll_probability(10);
        app->poll_probability(10.35);
        assert(!app->probability_job.valid());
        app->poll_probability(10.5);
        assert(app->probability_job.valid());
        // Editing the draft invalidates the job even if it finished between two frames.
        app->probability_request.parameters.curves=12;
        plan.change();app->poll_probability(10.55);
        if(app->probability_job.valid())finish_job();
        assert(plan.dirty);
        app->poll_probability(11);finish_job();
        assert(!plan.dirty&&app->t_level_result.batch.curves==12);
        preferences.ui_probability_auto=false;
        plan.change();app->poll_probability(12);app->poll_probability(14);
        assert(!app->probability_job.valid());
        plan.factors[0]=',';
        calculate_plan();
        assert(plan.error=="probability.bad_factors"&&!app->probability_ready&&!app->t_level_ready);
        const auto config=root/"probability.toml",queue=root/"estimate-queue.txt";
        write(config,"config_version=4\n[shared]\nworker_count=2\nworktodo_file='estimate-queue.txt'\n"
                     "[gui]\nprobability_auto=false\nprobability_mode=1\nprobability_profile=5\n");
        const std::string lines="[Worker #1]\nECM2=N/A,1,2,127,-1,50000,5000000,10\n"
            "PRP=1,2,37,-1,99,0\n[Worker #2]\n"
            "ECMSTAGE1=1,2,37,-1,\"m3_m37_11e6.save\",0,20,9,\"223,616318177\"\n"
            "ECMSTAGE1=1,2,37,-1,\"broken.save\",0,0,9\n"
            "[Worker #3]\nECM2=1,2,127,-1,50000,5000000,12\n";
        write(queue,lines);
        assert(app->load_config(config.u8string()));
        assert(plan.mode==Plan::Mode::Target&&app->probability_profile==5&&!preferences.ui_probability_auto);
        app->read_probability_tasks();
        assert(app->probability_tasks.size()==2&&!app->probability_incomplete);
        app->import_probability_task(app->probability_tasks[0]);
        const auto& batch=app->probability_request.parameters;
        assert(batch.stage2&&batch.b2==5000000&&batch.curves==10&&std::string(plan.exponent)=="127");
        plan.history=Plan::History::Level;plan.trial=Plan::Trial::Known;
        app->import_probability_task(app->probability_tasks[1]);
        assert(app->probability_tasks[1].worker==2&&app->probability_profile==4);
        assert(batch.b1==11000000&&!batch.stage2&&batch.curves==9&&std::string(plan.factors)=="223,616318177");
        assert(plan.history==Plan::History::None&&plan.trial==Plan::Trial::Unknown);
        assert(read(queue)==lines&&!app->config.dirty());
        app.reset();
        ImGui::DestroyContext(context);
    }
    auto inverse=request;inverse.solve=Solve::Curves;inverse.target=.75;const auto solved=calculate(inverse);assert(solved.error.empty());assert(cumulative(solved.probability.selected,solved.parameters.curves)>=.75);
    const auto csv=curve_csv(forward);request.parameters.b1=10;assert(curve_csv(forward)==csv);
    {
        TLevelRequest plan;
        const auto first=calculate_t_level(plan);
        assert(first.error.empty()&&!first.previous_level&&first.batch_level&&first.total_level);
        assert(*first.batch_level==*first.total_level);
        auto threshold=plan.batch;threshold.factor_bits=*first.total_level;
        assert(std::abs(miss(evaluate(threshold).combined,threshold.curves)-std::exp(-1.))<1e-8);

        plan.history.push_back(plan.batch);
        plan.batch.b1*=2;
        const auto combined=calculate_t_level(plan);
        assert(combined.error.empty()&&combined.previous_level==first.total_level&&combined.total_level);
        assert(*combined.total_level>std::max(*combined.previous_level,*combined.batch_level));
        threshold=plan.batch;threshold.factor_bits=*combined.total_level;
        auto prior=plan.history.front();prior.factor_bits=threshold.factor_bits;
        assert(std::abs(miss(evaluate(prior).combined,prior.curves)*
                        miss(evaluate(threshold).combined,threshold.curves)-std::exp(-1.))<1e-8);
        assert(t_level_csv(combined).find("factor_bits,previous_miss,total_miss")!=std::string::npos);

        plan.solve=TLevelSolve::Curves;plan.relative_target=true;plan.target=3;
        const auto curves=calculate_t_level(plan);
        assert(curves.error.empty()&&curves.total_level&&*curves.total_level>=curves.target_level-1e-8);
        assert(std::floor(curves.batch.curves)==curves.batch.curves);
        plan.solve=TLevelSolve::Forward;plan.batch.curves=curves.batch.curves-1;
        const auto fewer=calculate_t_level(plan);
        assert(fewer.error.empty()&&fewer.total_level&&*fewer.total_level<curves.target_level);

        plan.batch=combined.batch;plan.relative_target=false;plan.target=*combined.total_level-1;
        for(const auto bound:{TLevelSolve::B1,TLevelSolve::B2}) {
            plan.solve=bound;
            const auto solved_bound=calculate_t_level(plan);
            assert(solved_bound.error.empty()&&solved_bound.total_level&&*solved_bound.total_level>=plan.target-1e-8);
            plan.solve=TLevelSolve::Forward;
            const auto original=plan.batch;
            plan.batch=solved_bound.batch;
            if(bound==TLevelSolve::B1)plan.batch.b1-=1;else plan.batch.b2-=1;
            const auto smaller=calculate_t_level(plan);
            assert(smaller.error.empty()&&smaller.total_level&&*smaller.total_level<plan.target);
            plan.batch=original;
        }
        plan.solve=TLevelSolve::Recommend;
        const auto suggested=calculate_t_level(plan);
        assert(suggested.error.empty()&&suggested.total_level&&*suggested.total_level>=plan.target-1e-8);
        assert(suggested.batch.curves>=1&&std::floor(suggested.batch.b1)==suggested.batch.b1);
        plan.solve=TLevelSolve::Curves;plan.target=*first.total_level-1;
        const auto sufficient=calculate_t_level(plan);
        assert(sufficient.error.empty()&&sufficient.already_sufficient&&sufficient.batch.curves==0);
        plan.history.clear();plan.starting_level=*first.total_level;plan.batch=first.batch;plan.solve=TLevelSolve::Forward;
        const auto estimated=calculate_t_level(plan);
        assert(estimated.error.empty()&&estimated.previous_level==first.total_level&&estimated.total_level);
        plan.starting_level=0;plan.history.push_back(first.batch);
        const auto repeated=calculate_t_level(plan);
        assert(repeated.error.empty()&&repeated.total_level&&std::abs(*estimated.total_level-*repeated.total_level)<1e-8);
        plan.history.clear();plan.batch.curves=0;
        const auto empty=calculate_t_level(plan);
        assert(empty.error.empty()&&!empty.total_level&&!empty.batch_level);
        plan.solve=TLevelSolve::Curves;plan.relative_target=true;plan.target=3;
        assert(calculate_t_level(plan).error=="missing_starting_level");
    }
    {auto* context=ImGui::CreateContext();ImGui::GetIO().IniFilename=nullptr;state.ui_theme="light";
     assert(app.edit_business("stage2","b2_ratio","40")&&app.save_layout_config());
     const auto saved_config=read(cfg);
     assert(!app.config.dirty()&&saved_config.find("b2_ratio = 40")!=saved_config.npos&&
            saved_config.find("theme = \"light\"")!=saved_config.npos);
     assert(app.save_layout_config()&&read(cfg)==saved_config); // Clean workflow is not rewritten.
     assert(app.edit_business("stage2","b2_ratio","50"));write(cfg,saved_config+"# external save conflict\n");
     assert(!app.save_layout_config()&&read(cfg)==saved_config+"# external save conflict\n"&&app.config.dirty());
     state.ui_theme="dark";
     assert(app.persist_preferences()&&app.config.dirty());
     const auto merged=read(cfg);
     assert(merged.find("# external save conflict")!=merged.npos&&merged.find("theme = \"dark\"")!=merged.npos&&
            merged.find("b2_ratio = 40")!=merged.npos&&merged.find("b2_ratio = 50")==merged.npos);
     assert(app.load_config(cfg.u8string())&&state.ui_theme=="dark");
     ImGui::DestroyContext(context);}
    assert(original.find("font_size=\"auto\"")!=std::string::npos);
    {const auto path=root/"gp-config.toml";write(path,"# preserve GP comment\nconfig_version=4\n[stage2]\nb2_ratio=10\n[worker.1]\nautostart=false\n");
     ecmgui_v2::UiState preferences;ecmgui_v2::App gp_app(preferences,stdout);assert(gp_app.load_config(path.u8string()));
     assert(gp_app.edit_business("stage2","b2_ratio","25"));gp_app.group_order_input.gp="C:/GP Folder/gp.exe";assert(gp_app.save_group_order_gp());
     assert(gp_app.config.dirty()&&gp_app.config.get("shared","b2_ratio")=="25");
     const auto saved=read(path);assert(saved.find("b2_ratio=10")!=saved.npos&&saved.find("# preserve GP comment")!=saved.npos&&saved.find("C:/GP Folder/gp.exe")!=saved.npos);
     write(path,saved+"# external edit\n");gp_app.group_order_input.gp="other.exe";assert(!gp_app.save_group_order_gp()&&read(path)==saved+"# external edit\n");}
    {ecmgui_v2::UiState preferences;ecmgui_v2::App notify(preferences,stdout);
     auto& job=notify.group_order_job;job.result.type='o';job.result.set("status",ecm_results::json::Value::string("complete"));
     notify.notify_group_order();notify.notify_group_order();
     assert(notify.group_order_completions==2&&notify.toasts.size()==2&&notify.group_order_success&&!notify.toasts.back().error);
     for(const char* status:{"partial","resource_limit","invalid_input"}){
         job.result.set("status",ecm_results::json::Value::string(status));notify.notify_group_order();assert(!notify.group_order_success&&notify.toasts.back().error);}
     ecmgui::OrderInput input{"1009","26",(root/"missing-gp.exe").u8string(),0,1};
     assert(job.start(input,"missing-helper.exe")&&!job.busy());notify.notify_group_order();assert(!notify.group_order_success&&notify.toasts.back().error);
     input.sigma="invalid";assert(!job.start(input,"missing-helper.exe"));notify.notify_group_order();assert(!notify.group_order_success&&notify.toasts.back().error);
     assert(notify.group_order_completions==7);}
    {ecmgui_v2::UiState preferences;ecmgui_v2::App text_app(preferences,stdout);
     text_app.group_order_loaded=true;text_app.group_order_input={"1009","26","",0,1};text_app.group_order_job.snapshot=text_app.group_order_input;
     text_app.group_order_job.result=ecm_results::json::parse(R"({"status":"complete","backend":"gp","all_proven":true,"modulus_primality":"proven","group_computed":true,"point_minimality":true,"group_order":"996","point_order":"249","cofactor":"1","group_factors":[{"prime":"2","exponent":"2"},{"prime":"3","exponent":"1"},{"prime":"83","exponent":"1"}],"point_factors":[{"prime":"3","exponent":"1"},{"prime":"83","exponent":"1"}]})");
     auto* context=ImGui::CreateContext();auto& io=ImGui::GetIO();io.IniFilename=nullptr;io.DisplaySize={1800,1400};io.DeltaTime=1.f/60;
     io.Fonts->AddFontDefault();unsigned char* pixels;int width,height;io.Fonts->GetTexDataAsRGBA32(&pixels,&width,&height);
     static std::string copied;auto& platform=ImGui::GetPlatformIO();
     platform.Platform_SetClipboardTextFn=[](ImGuiContext*,const char* value){copied=value;};
     platform.Platform_GetClipboardTextFn=[](ImGuiContext*){return copied.c_str();};
     const auto frame=[&]{ImGui::NewFrame();ImGui::SetNextWindowPos({0,0});ImGui::SetNextWindowSize({1500,1200});ImGui::Begin("order-text-contract",nullptr,ImGuiWindowFlags_NoSavedSettings);text_app.draw_group_order(false);ImGui::End();ImGui::Render();};
     frame();frame();const auto lo=text_app.group_order_output_min,hi=text_app.group_order_output_max;
     io.AddMousePosEvent(lo.x+1,lo.y+ImGui::GetFontSize()*.5f+2);frame();io.AddMouseButtonEvent(0,true);frame();
     io.AddMousePosEvent(hi.x-4,hi.y-3);frame();io.AddMouseButtonEvent(0,false);frame();assert(text_app.group_order_selection>0);
     const auto copy=[&]{copied.clear();io.AddKeyEvent(ImGuiMod_Ctrl,true);io.AddKeyEvent(ImGuiKey_C,true);frame();io.AddKeyEvent(ImGuiKey_C,false);io.AddKeyEvent(ImGuiMod_Ctrl,false);frame();};
     copy();assert(copied=="Group order #E(F_p): 996\n    = 2^2 × 3 × 83\nPoint order ord(P): 249\n    = 3 × 83");
     const auto original=copied;io.AddInputCharactersUTF8("overwrite");frame();copy();assert(copied==original);
     ImGui::DestroyContext(context);}
    {
        ecmgui_v2::UiState preferences;
        auto generator=std::make_unique<ecmgui_v2::App>(preferences,stdout);
        const std::string first="[Worker #1]";
        const std::string preview=first+"\nECMSTAGE1=1,2,137,-1,100,1\n";
        generator->gen_preview.text=preview;
        auto* context=ImGui::CreateContext();
        auto& io=ImGui::GetIO();io.IniFilename=nullptr;io.DisplaySize={1200,850};io.DeltaTime=1.f/60;
        // Generator buttons use dynamic font sizes, as in the DX11 renderer.
        io.BackendFlags|=ImGuiBackendFlags_RendererHasTextures;
        ecmgui_v2::ui::Fonts fonts;
        fonts.reload(false,false,stdout);
        static std::string copied;
        ImGui::GetPlatformIO().Platform_SetClipboardTextFn=[](ImGuiContext*,const char* value){copied=value;};
        ImGui::GetPlatformIO().Platform_GetClipboardTextFn=[](ImGuiContext*){return copied.c_str();};
        ImGui::GetPlatformIO().Platform_SetImeDataFn=nullptr;
        ImVec2 lo,hi,input;
        float width = 1100;
        const auto frame=[&]{
            ImGui::NewFrame();ImGui::SetNextWindowPos({0,0});ImGui::SetNextWindowSize({width,800});
            ImGui::Begin("generator-text-contract",nullptr,ImGuiWindowFlags_NoSavedSettings);
            input=ImGui::GetCursorScreenPos();
            input.x+=ImGui::GetStyle().FramePadding.x+1;
            input.y+=2*ImGui::GetTextLineHeightWithSpacing()+ImGui::GetFrameHeight()/2;
            generator->draw_page({}, fonts, 2);
            lo=ImGui::GetItemRectMin();hi=ImGui::GetItemRectMax();
            ImGui::End();ImGui::EndFrame();
        };
        frame();frame();
        assert(generator->gen_input_tasks==0);
        const auto size = [&]{return generator->generator_text_size(fonts.base_size);};
        assert(size()==13 && generator->generator_text_size(10)==10 && generator->generator_text_size(20)==18);
        const auto wheel = [&](float ticks){ io.AddMouseWheelEvent(0,ticks);frame();frame(); };
        io.AddMousePosEvent(input.x,input.y);frame();
        const float preview_top = lo.y;
        wheel(1);
        assert(size()==13);
        io.AddKeyEvent(ImGuiMod_Ctrl,true);frame();
        wheel(-1);
        assert(size()==12);
        wheel(.25f);wheel(.25f);wheel(.25f);wheel(.25f);
        assert(size()==13);
        wheel(50);
        assert(size()==30 && lo.y==preview_top);
        wheel(-50);
        assert(size()==10 && lo.y==preview_top);
        io.AddKeyEvent(ImGuiKey_0,true);frame();
        io.AddKeyEvent(ImGuiKey_0,false);io.AddKeyEvent(ImGuiMod_Ctrl,false);frame();
        assert(size()==13 && generator->gen_text_zoom_px==0);
        io.AddMouseButtonEvent(0,true);frame();
        io.AddMouseButtonEvent(0,false);frame();
        io.AddInputCharactersUTF8("ECM2=1,2,127,-1,100,1,0\n# comment\nECM=invalid\nECM=1,2,127,-1,100\n");frame();
        assert(generator->gen_input_tasks==2);
        const auto revision=generator->gen_input.revision();
        const auto signature=generator->generator_signature();
        io.AddKeyEvent(ImGuiMod_Ctrl,true);frame();wheel(1);
        assert(size()==14 && generator->gen_input.revision()==revision && generator->generator_signature()==signature);
        io.AddKeyEvent(ImGuiKey_A,true);frame();
        io.AddKeyEvent(ImGuiKey_A,false);io.AddKeyEvent(ImGuiMod_Ctrl,false);
        io.AddKeyEvent(ImGuiKey_Delete,true);frame();
        io.AddKeyEvent(ImGuiKey_Delete,false);frame();
        assert(generator->gen_input_tasks==0);
        io.AddInputCharactersUTF8("PRP=1,2,29,-1,99,0,\"233,1103\"\n");frame();
        assert(generator->gen_input_tasks==1);
        frame();
        const auto y=lo.y+ImGui::GetStyle().FramePadding.y+ImGui::GetFontSize()*.5f;
        io.AddMousePosEvent(lo.x+ImGui::GetStyle().FramePadding.x+1,y);frame();
        const auto output_top=lo.y, output_bottom=hi.y;
        const auto before_zoom=generator->generator_signature();
        wheel(-1);
        assert(size()==14);
        io.AddKeyEvent(ImGuiMod_Ctrl,true);frame();wheel(-1);
        assert(size()==13 && lo.y==output_top && hi.y==output_bottom);
        wheel(3);
        assert(size()==16 && lo.y==output_top && hi.y==output_bottom);
        io.AddMousePosEvent(input.x,input.y);frame();wheel(1);
        assert(size()==17);
        io.AddMousePosEvent(lo.x+ImGui::GetStyle().FramePadding.x+1,y);frame();
        io.AddKeyEvent(ImGuiKey_0,true);frame();
        io.AddKeyEvent(ImGuiKey_0,false);io.AddKeyEvent(ImGuiMod_Ctrl,false);frame();
        assert(size()==13 && fonts.base_size==15 && generator->generator_signature()==before_zoom);
        assert(generator->gen_preview.text==preview);
        io.AddMouseButtonEvent(0,true);frame();
        io.AddMousePosEvent(hi.x-30,y);frame();
        io.AddMouseButtonEvent(0,false);frame();
        io.AddInputCharactersUTF8("overwrite");frame();
        copied.clear();io.AddKeyEvent(ImGuiMod_Ctrl,true);io.AddKeyEvent(ImGuiKey_C,true);frame();
        assert(copied==first&&generator->gen_preview.text==preview);
        const auto check_form = [&](bool wide) {
            frame();frame();
            const auto& form=generator->generator_form;
            assert(form.columns==(wide ? 2 : 1));
            for(const auto& [name,field]:form.fields) {
                std::printf("generator width=%.0f %s (%.1f, %.1f)-(%.1f, %.1f) right=%.1f\n",width,name.c_str(),
                            field.input_min.x,field.input_min.y,field.input_max.x,field.input_max.y,field.right);
                assert(field.label_max.x<=field.input_min.x && field.input_max.x<=field.right+1);
                assert(field.input_min.x<field.input_max.x);
                if (field.action_max.x>0)
                    assert(field.input_max.x<=field.action_min.x+1 && field.action_max.x<=field.right+1);
            }
            const auto follows = [&](const char* first, const char* second) {
                const auto& a = form.fields.at(first);
                const auto& b = form.fields.at(second);
                if (b.input_min.y >= a.input_max.y) return false;
                assert(b.input_min.x >= a.input_max.x);
                assert(std::abs((a.input_min.y+a.input_max.y)-(b.input_min.y+b.input_max.y))<3);
                return true;
            };
            const bool paired = follows("b1","b2");
            const bool inline_modes = follows("b2","b2-mode");
            if (width >= 1100) assert(paired && inline_modes);
            if (form.fields.count("pfactor")) {
                const bool conversion = follows("aid","pfactor");
                const bool depth = follows("pfactor","drop-depth");
                if (width >= 1100) assert(conversion && depth);
            } else if (form.fields.count("drop-depth")) {
                const bool depth = follows("aid","drop-depth");
                if (width >= 1100) assert(depth);
            }
        };
        generator->gen_input.set_text("Pfactor=FFT2=256K,1,2,127,-1,65,1.5");
        check_form(false); // Worker spans the form. Pfactor shares the AID row.
        assert(generator->gen_input_tasks==1 && generator->generator_form.fields.count("pfactor"));
        const float mode_x = generator->generator_form.fields.at("b2-mode").input_min.x;
        for (auto mode : {ecmgui::B2Mode::Zero, ecmgui::B2Mode::Absolute, ecmgui::B2Mode::Ratio}) {
            generator->gen_pm1.b2.mode=mode;
            check_form(false);
            assert(std::abs(mode_x-generator->generator_form.fields.at("b2-mode").input_min.x)<=1);
        }
        auto split=generator->generator_form.fields.at("worker");
        io.AddMousePosEvent(split.action_min.x+4, (split.action_min.y+split.action_max.y)*.5f);frame();
        io.AddMouseButtonEvent(0,true);frame();io.AddMouseButtonEvent(0,false);frame();
        assert(generator->gen_split);
        width=460;
        check_form(false);
        generator->gen_input.set_text("Pminus1=1,2,127,-1,50000,0");
        fonts.reload(true,false,stdout);
        for (float w : {320.f,460.f,640.f,1100.f}) {
            width=w;
            check_form(false);
            assert(!generator->generator_form.fields.count("pfactor"));
        }
        width=460;
        generator->gen_input.set_text("ECM2=1,2,127,-1,100,0,1");
        check_form(false);
        width=1100;
        check_form(true);
        assert(generator->generator_curve_controls.size()==4);
        std::cout<<"{\"generator_layout\":true,\"shared_text_zoom\":true,\"worker_split_toggle\":true}\n";
        ImGui::DestroyContext(context);
    }
    result_table_contract(root);
    if(argc==3){
        const auto fixture=fs::absolute(argv[2]);
        no_protocol_probe(root,fixture);task_watch_dispatch(root,fixture);scheduled_worker_dispatch(root,fixture);worker_breaker_recovery(root,fixture);
        stage2_raw_times(root,fixture);stage2_paired_views(root,fixture);
    }
    std::cout<<"{\"passed\":true,\"generator_target\":2,\"stale_preview_refused\":true,\"mtime_refused\":true,\"cpu_m3_refused\":true,\"legacy_ui_preserved\":true,\"external_config_refused\":true,\"probability_snapshot\":true,\"order_mouse_selection_clipboard_readonly\":true}\n";
}
