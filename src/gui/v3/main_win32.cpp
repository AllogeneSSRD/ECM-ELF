#include <windows.h>
#include <shellapi.h>
#include <shlobj.h>
#include <wrl.h>
#include <WebView2.h>
#include "station.h"
#include "../shared/group_order_runner.h"
#include "../../diagnostics/pari_host.h"
#include "ecm/platform/program_version.h"
#include <shlwapi.h>
#include <deque>
#include <memory>
#include <stdexcept>
#include <charconv>
#include <string_view>

namespace {
using Microsoft::WRL::Callback;
using Microsoft::WRL::ComPtr;
using ecmgui_v3::Station;
using ecmgui_v3::Options;
ComPtr<ICoreWebView2Environment> environment;
ComPtr<ICoreWebView2Controller> controller;
ComPtr<ICoreWebView2> browser;
constexpr wchar_t home[]=L"https://ecm-elf.invalid/";
constexpr UINT connection_failed=WM_APP+1, tray_event=WM_APP+2, bridge_event=WM_APP+3;
Station* app=nullptr;
std::deque<std::string> messages;
bool smoke=false,quitting=false,tray=false,handling=false;
bool creating_view=true,close_pending=false,force_exit_confirmed=false;
std::string caption_path;
int result=1;
WINDOWPLACEMENT placement{};
LONG_PTR framed_style=0;
UINT taskbar_created=0;
HICON app_icon=nullptr;

std::wstring wide(const std::string& value) {
    if(value.empty())return {};
    const int size=MultiByteToWideChar(CP_UTF8,0,value.data(),static_cast<int>(value.size()),nullptr,0);
    std::wstring out(size,L'\0');
    if(size)MultiByteToWideChar(CP_UTF8,0,value.data(),static_cast<int>(value.size()),out.data(),size);
    return out;
}
std::string utf8(const std::wstring_view value){
    if(value.empty())return {};
    const int size=WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,value.data(),static_cast<int>(value.size()),nullptr,0,nullptr,nullptr);
    std::string out(size,'\0');
    if(size)WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,value.data(),static_cast<int>(value.size()),out.data(),size,nullptr,nullptr);
    return out;
}
HICON station_icon(){
    constexpr int n=32;
    DWORD image[n*n]{};
    for(int y=0;y<n;++y)for(int x=0;x<n;++x){
        const int d=std::abs(x-16);
        const int band=y-d/2;
        image[(n-1-y)*n+x]=d<=13&&((y>=2+d/2&&y<=14-d/2)||(band>=17&&band<=20)||(band>=23&&band<=26))?
            (band>=23&&x>15?0xfffe773a:0xff5bd9ee):0xff162531;
    }
    BYTE mask[n*n/8]{};
    return CreateIcon(GetModuleHandleW(nullptr),n,n,1,32,mask,reinterpret_cast<const BYTE*>(image));
}
bool notify(HWND window,bool show){
    NOTIFYICONDATAW data{};
    data.cbSize=sizeof(data);
    data.hWnd=window;
    data.uID=1;
    data.uFlags=NIF_ICON|NIF_MESSAGE|NIF_TIP;
    data.uCallbackMessage=tray_event;
    data.hIcon=app_icon;
    const auto title=L"ECM-ELF  /  GUI v3    ·    "+app->caption("native.running")+L" · "+std::to_wstring(app->running_count());
    std::copy_n(title.data(),std::min<size_t>(title.size(),std::size(data.szTip)-1),data.szTip);
    const bool ok=Shell_NotifyIconW(show?(tray?NIM_MODIFY:NIM_ADD):NIM_DELETE,&data)!=FALSE;
    tray=show&&ok;
    return ok;
}
void restore(HWND window){
    if(tray)notify(window,false);
    ShowWindow(window,IsIconic(window)?SW_RESTORE:SW_SHOW);
    if(controller)controller->put_IsVisible(TRUE);
    SetForegroundWindow(window);
}
// The command bridge is closed during shutdown. Keep a separate, read-only
// progress feed alive even when the last pending snapshot request was dropped.
void show_exit_progress(HWND window) {
    const auto now = GetTickCount64();
    static ULONGLONG next = 0;
    if (now < next) return;
    next = now + 250;
    std::wstring rows;
    unsigned long long longest = 0;
    int count = 0;
    for (const auto& worker : app->controller.workers()) {
        if (!worker.running()) continue;
        const auto deadline = app->controller.stop_deadline(worker);
        const auto left = deadline > now ? (deadline - now + 999) / 1000 : 0;
        if (left > longest) longest = left;
        if (count++) rows += L",";
        rows += L"{\"id\":" + std::to_wstring(worker.index) +
                L",\"stage\":" + (worker.stage2 ? L"2" : L"1") +
                L",\"seconds\":" + std::to_wstring(left) + L"}";
    }
    const auto title = L"ECM-ELF   /   " + app->caption("native.stopping") + L" · " +
                       app->caption("native.remaining") + L" " + std::to_wstring(count) + L" · " +
                       app->caption("native.timeout") + L" " + std::to_wstring(longest) + L" s";
    SetWindowTextW(window, title.c_str());
    if (browser) browser->PostWebMessageAsJson((L"{\"closingWorkers\":[" + rows + L"]}").c_str());
}

void quit(HWND window){
    if(quitting)return;
    quitting=true;
    if(tray)restore(window);
    if(!app->controller.busy()){DestroyWindow(window);return;}
    messages.clear();
    app->begin_exit();
    show_exit_progress(window);
}
void tray_menu(HWND window){
    HMENU menu=CreatePopupMenu();
    if(!menu)return;
    AppendMenuW(menu,MF_STRING,1,app->caption("native.show").c_str());
    AppendMenuW(menu,MF_STRING|(app->url().empty()?MF_GRAYED:0),2,app->caption("native.browser").c_str());
    AppendMenuW(menu,MF_SEPARATOR,0,nullptr);
    AppendMenuW(menu,MF_STRING,3,app->caption(app->controller.busy()?"native.stop_exit":"native.exit").c_str());
    SetMenuDefaultItem(menu,1,FALSE);
    POINT point{};GetCursorPos(&point);SetForegroundWindow(window);
    const auto cmd=TrackPopupMenu(menu,TPM_RETURNCMD|TPM_RIGHTBUTTON,point.x,point.y,0,window,nullptr);
    DestroyMenu(menu);
    if(cmd==1)restore(window);
    if(cmd==2&&!app->url().empty())ShellExecuteW(window,L"open",wide(app->url()).c_str(),nullptr,nullptr,SW_SHOWNORMAL);
    if(cmd==3)quit(window);
}

HRESULT load_asset(ICoreWebView2WebResourceRequestedEventArgs* args){
    ComPtr<ICoreWebView2WebResourceRequest> request;
    LPWSTR uri=nullptr;
    if(FAILED(args->get_Request(&request))||!request||FAILED(request->get_Uri(&uri))||!uri)return E_FAIL;
    const std::wstring_view path(uri);
    const auto base=std::wstring_view(home);
    const auto file=path.substr(0,base.size())==base?ecmgui_v3::asset(utf8(path.substr(base.size()-1))):ecmgui::WorkerWeb::Asset{};
    CoTaskMemFree(uri);
    ComPtr<IStream> content;
    if(file.type){
        content.Attach(SHCreateMemStream(reinterpret_cast<const BYTE*>(file.body.data()),static_cast<UINT>(file.body.size())));
        if(!content)return E_OUTOFMEMORY;
    }
    const auto headers=L"Content-Type: "+wide(file.type?file.type:"text/plain")+
        L"\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nReferrer-Policy: no-referrer"
        L"\r\nContent-Security-Policy: default-src 'none'; script-src 'self'; style-src 'self'; font-src 'self'; connect-src 'self'; frame-ancestors 'none'; form-action 'self'; base-uri 'none'";
    ComPtr<ICoreWebView2WebResourceResponse> response;
    if(FAILED(environment->CreateWebResourceResponse(content.Get(),file.type?200:404,file.type?L"OK":L"Not Found",
                   headers.c_str(),&response)))return E_FAIL;
    return args->put_Response(response.Get());
}

void update_caption(HWND window){
    if(!quitting&&caption_path!=app->config_path){
        caption_path=app->config_path;
        const auto title=L"ECM-ELF   /   GUI v3     "+wide(ecmgui::file_name(caption_path));
        SetWindowTextW(window,title.c_str());
    }
}
void fail(HWND window, const wchar_t* message) {
    if (!IsWindow(window)) return;
    creating_view=false;
    result = 1;
    if (!smoke) MessageBoxW(window, message, L"ECM-ELF GUI v3", MB_ICONERROR);
    PostMessageW(window, WM_CLOSE, 0, 0);
}

void resize(HWND window) {
    RECT bounds{};
    GetClientRect(window, &bounds);
    if (controller) controller->put_Bounds(bounds);
}

void fullscreen(HWND window, bool enabled) {
    if (smoke || !IsWindow(window) || enabled==(framed_style!=0)) return;
    if (enabled) {
        MONITORINFO monitor{};
        monitor.cbSize=sizeof(monitor);
        placement.length=sizeof(placement);
        if (!GetWindowPlacement(window,&placement) ||
            !GetMonitorInfoW(MonitorFromWindow(window,MONITOR_DEFAULTTONEAREST),&monitor)) return;
        framed_style=GetWindowLongPtrW(window,GWL_STYLE);
        SetWindowLongPtrW(window,GWL_STYLE,framed_style&~static_cast<LONG_PTR>(WS_OVERLAPPEDWINDOW));
        const auto& r=monitor.rcMonitor;
        SetWindowPos(window,HWND_TOP,r.left,r.top,r.right-r.left,r.bottom-r.top,SWP_FRAMECHANGED);
    } else {
        SetWindowLongPtrW(window,GWL_STYLE,framed_style);
        framed_style=0;
        SetWindowPlacement(window,&placement);
        SetWindowPos(window,nullptr,0,0,0,0,SWP_NOMOVE|SWP_NOSIZE|SWP_NOZORDER|SWP_FRAMECHANGED);
    }
    resize(window);
}

HRESULT attach(HWND window, ICoreWebView2Controller* value) {
    controller = value;
    if (FAILED(value->get_CoreWebView2(&browser))) return E_FAIL;
    resize(window);
    EventRegistrationToken token{};
    auto navigation = Callback<ICoreWebView2NavigationStartingEventHandler>(
        [](ICoreWebView2*, ICoreWebView2NavigationStartingEventArgs* args) -> HRESULT {
            LPWSTR uri = nullptr;
            args->get_Uri(&uri);
            if (!uri || std::wstring_view(home)!=uri) args->put_Cancel(TRUE);
            CoTaskMemFree(uri);
            return S_OK;
        });
    if (FAILED(browser->add_NavigationStarting(navigation.Get(), &token))) return E_FAIL;
    auto completed = Callback<ICoreWebView2NavigationCompletedEventHandler>(
        [window](ICoreWebView2*, ICoreWebView2NavigationCompletedEventArgs* args) -> HRESULT {
            BOOL success=FALSE;
            COREWEBVIEW2_WEB_ERROR_STATUS status{};
            if (SUCCEEDED(args->get_IsSuccess(&success)) && !success &&
                SUCCEEDED(args->get_WebErrorStatus(&status)) &&
                status!=COREWEBVIEW2_WEB_ERROR_STATUS_OPERATION_CANCELED)
                PostMessageW(window,connection_failed,0,0);
            return S_OK;
        });
    if (FAILED(browser->add_NavigationCompleted(completed.Get(), &token))) return E_FAIL;
    auto popup = Callback<ICoreWebView2NewWindowRequestedEventHandler>(
        [](ICoreWebView2*, ICoreWebView2NewWindowRequestedEventArgs* args) {
            return args->put_Handled(TRUE);
        });
    if (FAILED(browser->add_NewWindowRequested(popup.Get(), &token))) return E_FAIL;
    auto screen = Callback<ICoreWebView2ContainsFullScreenElementChangedEventHandler>(
        [window](ICoreWebView2* sender,IUnknown*) -> HRESULT {
            BOOL active=FALSE;
            if (SUCCEEDED(sender->get_ContainsFullScreenElement(&active))) fullscreen(window,active!=FALSE);
            return S_OK;
        });
    if (FAILED(browser->add_ContainsFullScreenElementChanged(screen.Get(), &token))) return E_FAIL;
    if(FAILED(browser->AddWebResourceRequestedFilter(L"*",COREWEBVIEW2_WEB_RESOURCE_CONTEXT_ALL)))return E_FAIL;
    auto assets=Callback<ICoreWebView2WebResourceRequestedEventHandler>(
        [](ICoreWebView2*,ICoreWebView2WebResourceRequestedEventArgs* args)->HRESULT {
            try {return load_asset(args);}catch(...){return E_FAIL;}
        });
    if(FAILED(browser->add_WebResourceRequested(assets.Get(),&token)))return E_FAIL;
    auto bridge=Callback<ICoreWebView2WebMessageReceivedEventHandler>(
        [window](ICoreWebView2*,ICoreWebView2WebMessageReceivedEventArgs* args)->HRESULT {
            LPWSTR source=nullptr,message=nullptr;
            if(SUCCEEDED(args->get_Source(&source))&&source&&std::wstring_view(home)==source&&
               SUCCEEDED(args->TryGetWebMessageAsString(&message))&&message){
                const std::wstring_view text(message);
                if(quitting){
                    // Defer destruction until the WebView callback has returned.
                    if(text==L"confirm-force-exit")force_exit_confirmed=true;
                }else if(smoke&&text==L"ready"){
                    result=0;
                    PostMessageW(window,WM_CLOSE,0,0);
                }else if(!smoke&&text==L"browser"&&!app->url().empty()){
                    ShellExecuteW(window,L"open",wide(app->url()).c_str(),nullptr,nullptr,SW_SHOWNORMAL);
                }else if(!text.empty()&&text.front()==L'{'&&text.size()<=4194304&&messages.size()<64){
                    messages.emplace_back(utf8(text));
                    PostMessageW(window,bridge_event,0,0);
                }
            }
            CoTaskMemFree(source);CoTaskMemFree(message);
            return S_OK;
        });
    if(FAILED(browser->add_WebMessageReceived(bridge.Get(),&token)))return E_FAIL;
    return browser->Navigate(home);
}

HRESULT launch(HWND window) {
    const auto folder=app->options().profile/"WebView";
    return CreateCoreWebView2EnvironmentWithOptions(nullptr, folder.c_str(), nullptr,
        Callback<ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler>(
        [window](HRESULT hr, ICoreWebView2Environment* env) -> HRESULT {
            if (!IsWindow(window)) return S_OK;
            environment=env;
            if (FAILED(hr) || !env || FAILED(env->CreateCoreWebView2Controller(window,
                Callback<ICoreWebView2CreateCoreWebView2ControllerCompletedHandler>(
                [window](HRESULT status, ICoreWebView2Controller* value) -> HRESULT {
                    if(!IsWindow(window))return S_OK;
                    creating_view=false;
                    if(FAILED(status)||!value||FAILED(attach(window,value)))
                        fail(window,L"WebView2 窗口初始化失败。");
                    else if(close_pending)PostMessageW(window,WM_CLOSE,0,0);
                    return S_OK;
                }).Get()))) fail(window, L"无法创建 WebView2 环境。");
            return S_OK;
        }).Get());
}

LRESULT CALLBACK handle(HWND window, UINT msg, WPARAM wp, LPARAM lp) {
    if(msg==taskbar_created&&tray){
        tray=false;
        if(!notify(window,true))restore(window);
        return 0;
    }
    switch(msg){
    case connection_failed:fail(window,L"无法加载内置界面。请检查 WebView2 Runtime。");return 0;
    case bridge_event:
        // Process outside WebView2 callbacks. A native picker can pump messages.
        if(handling||messages.empty()||quitting)return 0;
        handling=true;
        {
            auto input=std::move(messages.front());messages.pop_front();
            const auto answer=app->message(window,input);
            update_caption(window);
            if(browser)browser->PostWebMessageAsJson(wide(answer).c_str());
        }
        handling=false;
        if(!messages.empty())PostMessageW(window,bridge_event,0,0);
        return 0;
    case tray_event:
        if(lp==WM_LBUTTONUP||lp==WM_LBUTTONDBLCLK)restore(window);
        else if(lp==WM_RBUTTONUP||lp==WM_CONTEXTMENU)tray_menu(window);
        return 0;
    case WM_CLOSE:
        // The loader may pump messages before its asynchronous controller
        // exists. Finish that creation before releasing the parent HWND.
        if(creating_view&&!quitting&&!smoke){
            if(!close_pending){
                close_pending=true;
                if(SetTimer(window,3,8000,nullptr))return 0;
            }else return 0;
        }
        close_pending=false;KillTimer(window,3);
        if(!quitting&&!smoke&&!result&&app->minimize_on_close()){
            if(notify(window,true)){
                if(controller)controller->put_IsVisible(FALSE);
                ShowWindow(window,SW_HIDE);
            }else ShowWindow(window,SW_MINIMIZE);
        }else quit(window);
        return 0;
    case WM_ENDSESSION:
        if(wp)quit(window);
        return 0;
    case WM_GETMINMAXINFO: {
        // Keep the mobile layout reachable at non-default Windows DPI.
        const auto dpi=GetDpiForWindow(window);
        RECT minimum{0,0,MulDiv(360,dpi,96),MulDiv(420,dpi,96)};
        if (AdjustWindowRectExForDpi(&minimum,WS_OVERLAPPEDWINDOW,FALSE,0,dpi))
            reinterpret_cast<MINMAXINFO*>(lp)->ptMinTrackSize={minimum.right-minimum.left,minimum.bottom-minimum.top};
        return 0;
    }
    case WM_SIZE:
        if (controller) controller->put_IsVisible(wp != SIZE_MINIMIZED);
        resize(window);
        return 0;
    case WM_DPICHANGED: {
        if (framed_style) { resize(window); return 0; }
        const auto& r = *reinterpret_cast<RECT*>(lp);
        SetWindowPos(window, nullptr, r.left, r.top, r.right-r.left, r.bottom-r.top, SWP_NOZORDER);
        return 0;
    }
    case WM_SETFOCUS:
        if (controller) controller->MoveFocus(COREWEBVIEW2_MOVE_FOCUS_REASON_PROGRAMMATIC);
        return 0;
    case WM_TIMER:
        if(wp==3&&close_pending){
            creating_view=false;
            PostMessageW(window,WM_CLOSE,0,0);
        }
        if(wp==2){
            if(quitting && force_exit_confirmed &&
               app->controller.exit_phase()==ecmgui::WorkerController::ExitPhase::Stopping){
                app->controller.force_close();
                DestroyWindow(window);
                return 0;
            }
            try {app->tick();}
            catch(const std::exception& e){fail(window,wide(e.what()).c_str());return 0;}
            if(quitting&&(!app->controller.busy()||app->controller.quit_requested()))DestroyWindow(window);
            else if(quitting)show_exit_progress(window);
            else if(tray){
                static int count=-1;
                if(count!=app->running_count()){
                    count=app->running_count();
                    if(!notify(window,true))restore(window);
                }
            }
        }
        if (smoke && wp==1) PostMessageW(window, WM_CLOSE, 0, 0);
        return 0;
    case WM_DESTROY:
        if(tray)notify(window,false);
        messages.clear();
        KillTimer(window,2);
        if (controller) controller->Close();
        browser.Reset();
        controller.Reset();
        environment.Reset();
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(window, msg, wp, lp);
}

Options arguments(int count,wchar_t** argv){
    Options options;
    for(int i=1;i<count;++i){
        const std::wstring_view arg=argv[i];
        if(arg==L"--no-web")options.no_web=true;
        else if(arg==L"--no-autostart")options.no_autostart=true;
        else if(arg==L"--no-sensors")options.no_sensors=true;
        else if(arg==L"--profile"&&i+1<count)options.profile=std::filesystem::absolute(argv[++i]);
        else if(arg==L"--config"&&i+1<count&&options.workflow.empty())options.workflow=utf8(argv[++i]);
        else if(arg==L"--preview"||arg==L"--monitor"||arg==L"--smoke"){
            if(options.preview||options.monitor)throw std::runtime_error("Choose a single launch mode.");
            options.smoke=arg==L"--smoke";
            options.monitor=arg==L"--monitor";
            options.preview=!options.monitor;
            options.port=options.smoke?0:options.monitor?32504:32503;
            if(i+1<count&&argv[i+1][0]!=L'-'){
                const auto text=utf8(argv[++i]);
                const auto parsed=std::from_chars(text.data(),text.data()+text.size(),options.port);
                if(parsed.ec!=std::errc{}||parsed.ptr!=text.data()+text.size()||options.port<1||options.port>65535)
                    throw std::runtime_error("Invalid loopback port.");
            }
        }else if(!arg.empty()&&arg.front()!=L'-'&&options.workflow.empty())options.workflow=utf8(arg);
        else throw std::runtime_error("Usage: ecm_gui_v3.exe [--config ecm.toml] [--no-autostart] [--no-web]");
    }
    if(!options.workflow.empty()&&(options.preview||options.monitor))
        throw std::runtime_error("Preview and monitor modes do not load workflows.");
    if(options.no_web)options.port=0;
    if(options.profile.empty()){
        PWSTR local=nullptr;
        if(FAILED(SHGetKnownFolderPath(FOLDERID_LocalAppData,0,nullptr,&local)))
            throw std::runtime_error("Local AppData is unavailable.");
        options.profile=std::filesystem::path(local)/"ECM-ELF"/(options.smoke?"Smoke":options.preview?"Review":options.monitor?"Monitor":"GUIv3");
        CoTaskMemFree(local);
    }
    std::filesystem::create_directories(options.profile);
    return options;
}

int run(HINSTANCE instance,int show,int count,wchar_t** argv){
    auto options=arguments(count,argv);
    smoke=options.smoke;
    Station station(std::move(options));
    app=&station;
    taskbar_created=RegisterWindowMessageW(L"TaskbarCreated");
    app_icon=station_icon();
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    WNDCLASSW wc{};
    wc.hInstance = instance;
    wc.hIcon=app_icon;
    wc.lpfnWndProc = handle;
    wc.lpszClassName = L"ECMELFv3";
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    if (!RegisterClassW(&wc)) return 1;
    caption_path=app->config_path;
    const auto title=L"ECM-ELF   /   GUI v3     "+wide(ecmgui::file_name(caption_path));
    HWND window = CreateWindowW(wc.lpszClassName, title.c_str(), WS_OVERLAPPEDWINDOW,
        CW_USEDEFAULT, CW_USEDEFAULT, CW_USEDEFAULT, CW_USEDEFAULT, nullptr, nullptr, instance, nullptr);
    if (!window) return 1;
    if(!SetTimer(window,2,100,nullptr)){DestroyWindow(window);return 1;}
    if (smoke) {
        if (!SetTimer(window, 1, 20000, nullptr)) {
            DestroyWindow(window);
            return 1;
        }
    }
    else ShowWindow(window, show == SW_SHOWDEFAULT || show == SW_SHOWNORMAL ? SW_MAXIMIZE : show);
    if (FAILED(launch(window))) fail(window, L"请检查 Microsoft Edge WebView2 Runtime 是否已安装。");
    else if (!smoke) result = 0;
    MSG event{};
    BOOL status;
    while ((status=GetMessageW(&event, nullptr, 0, 0)) > 0) {
        TranslateMessage(&event);
        DispatchMessageW(&event);
    }
    return status == -1 ? 1 : result;
}
}

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR, int show) {
    int count = 0;
    auto argv = CommandLineToArgvW(GetCommandLineW(), &count);
    if (!argv) return 1;
    if(count==2&&std::wstring_view(argv[1])==L"--version"){
        LocalFree(argv);
        const std::string text=std::string("ECM-ELF GUI v3 ")+ecm_program::version+"\n";
        DWORD written=0;
        return WriteFile(GetStdHandle(STD_OUTPUT_HANDLE),text.data(),static_cast<DWORD>(text.size()),&written,nullptr)
            &&written==text.size()?0:1;
    }
    if(count>=2&&std::wstring_view(argv[1])==L"--group-order"){
        const int code=count==4?ecmgui::run_group_order_request(argv[2],argv[3]):2;
        LocalFree(argv);
        return code;
    }
    if(count>=2&&std::wstring_view(argv[1])==L"--pari-host"){
        const int code=count==3?ecm_diagnostics::run_pari_request(argv[2]):2;
        LocalFree(argv);
        return code;
    }
    if (FAILED(CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED))) {
        LocalFree(argv);
        return 1;
    }
    int code=1;
    try {code=run(instance,show,count,argv);}
    catch(const std::exception& e){if(!smoke)MessageBoxW(nullptr,wide(e.what()).c_str(),L"ECM-ELF GUI v3",MB_ICONERROR);}
    if(app_icon)DestroyIcon(app_icon);
    CoUninitialize();
    LocalFree(argv);
    return code;
}
