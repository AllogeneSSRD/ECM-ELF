#include "worker_web_transport.h"
#include <openssl/err.h>
#include <stdexcept>

namespace ecmgui_v2::worker_web_transport {
Context load(const std::string& certificate,const std::string& key){
    Context context(SSL_CTX_new(TLS_server_method()),SSL_CTX_free);
    if(!context||!SSL_CTX_set_min_proto_version(context.get(),TLS1_2_VERSION))
        throw std::runtime_error("Cannot initialize the Worker web TLS server.");
    SSL_CTX_set_options(context.get(),SSL_OP_NO_COMPRESSION|SSL_OP_NO_RENEGOTIATION);
    // The GUI has no interactive password prompt for a PEM key.
    SSL_CTX_set_default_passwd_cb(context.get(),[](char*,int,int,void*){return 0;});
    if(SSL_CTX_use_certificate_chain_file(context.get(),certificate.c_str())!=1)
        throw std::runtime_error("Cannot load Worker web TLS certificate chain: "+certificate);
    if(SSL_CTX_use_PrivateKey_file(context.get(),key.c_str(),SSL_FILETYPE_PEM)!=1||
       SSL_CTX_check_private_key(context.get())!=1)
        throw std::runtime_error("Cannot load the matching Worker web TLS private key: "+key);
    return context;
}

bool wait_socket(SOCKET socket,bool writing){
    fd_set sockets;
    FD_ZERO(&sockets);FD_SET(socket,&sockets);
    timeval timeout{0,50000};
    return select(0,writing?nullptr:&sockets,writing?&sockets:nullptr,nullptr,&timeout)>0;
}

Connection::Connection(SOCKET socket,const Context& context,const std::atomic<bool>& stopping):
    socket_(socket),stopping_(stopping),encrypted_(bool(context)),
    ssl_(encrypted_?SSL_new(context.get()):nullptr,SSL_free){
    if(ssl_&&SSL_set_fd(ssl_.get(),static_cast<int>(socket_))!=1)ssl_.reset();
}

template<class Operation> int Connection::run_tls(Clock::time_point deadline,Operation operation){
    if(!ssl_)return 0;
    while(!stopping_&&Clock::now()<deadline){
        ERR_clear_error();
        const int rc=operation(ssl_.get());
        if(rc>0)return rc;
        const int error=SSL_get_error(ssl_.get(),rc);
        if(error!=SSL_ERROR_WANT_READ&&error!=SSL_ERROR_WANT_WRITE)return 0;
        wait_socket(socket_,error==SSL_ERROR_WANT_WRITE);
    }
    return 0;
}
template<class Operation> int Connection::run_plain(Clock::time_point deadline,bool writing,Operation operation){
    while(!stopping_&&Clock::now()<deadline){
        const int rc=operation();
        if(rc>=0)return rc;
        if(WSAGetLastError()!=WSAEWOULDBLOCK)return 0;
        wait_socket(socket_,writing);
    }
    return 0;
}
bool Connection::handshake(Clock::time_point deadline){return !encrypted_||run_tls(deadline,SSL_accept)==1;}
int Connection::read(char* buffer,int length,Clock::time_point deadline){
    if(encrypted_)return run_tls(deadline,[&](SSL* ssl){return SSL_read(ssl,buffer,length);});
    return run_plain(deadline,false,[&]{return recv(socket_,buffer,length,0);});
}
bool Connection::write(std::string_view data,Clock::time_point deadline){
    while(!data.empty()){
        const int length=static_cast<int>(data.size());
        const int sent=encrypted_?run_tls(deadline,[&](SSL* ssl){return SSL_write(ssl,data.data(),length);})
                                 :run_plain(deadline,true,[&]{return send(socket_,data.data(),length,0);});
        if(sent<=0)return false;
        data.remove_prefix(sent);
    }
    return true;
}
void Connection::close(){
    // Send close_notify without waiting for the peer to return it.
    if(ssl_)SSL_shutdown(ssl_.get());
    if(!encrypted_)shutdown(socket_,SD_SEND);
}
}
