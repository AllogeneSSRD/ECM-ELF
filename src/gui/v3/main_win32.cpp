#include <windows.h>
#include <windowsx.h>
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
#include <map>
#include <memory>
#include <stdexcept>
#include <charconv>
#include <string_view>
#include <algorithm>
#include <cmath>
#include <vector>

namespace {
using Microsoft::WRL::Callback;
using Microsoft::WRL::ComPtr;
using ecmgui_v3::Station;
using ecmgui_v3::Options;
ComPtr<ICoreWebView2Environment> environment;
constexpr wchar_t home[]=L"https://ecm-elf.invalid/";
constexpr UINT connection_failed=WM_APP+1, tray_event=WM_APP+2, bridge_event=WM_APP+3;
constexpr UINT cancel_exit_event=WM_APP+4, restore_event=WM_APP+5, quit_event=WM_APP+6;

// One station and environment per process. Every top-level window has its own
// WebView, frame, placement, visibility and reply channel, all on the UI STA.
struct View {
    HWND window=nullptr;
    HWND resize_frame=nullptr;
    std::wstring address=home;
    ComPtr<ICoreWebView2Controller> controller;
    ComPtr<ICoreWebView2> browser;
    WINDOWPLACEMENT placement{};
    std::optional<ecmgui_v3::WindowSettings> normal_window;
    LONG_PTR framed_style=0;
    std::vector<RECT> drag_rects;
    int last_state=-1;
    bool creating=true,close_pending=false,dirty=false;
    UINT deferred_close=0;
};
struct Request {
    std::weak_ptr<View> sender;
    std::string text;
};
HWND main_window=nullptr;
std::map<HWND,std::shared_ptr<View>> views;
std::shared_ptr<View> view_for(HWND window) {
    const auto it=views.find(window);
    return it==views.end()?nullptr:it->second;
}
Station* app=nullptr;
std::deque<Request> messages;
bool smoke=false,quitting=false,tray=false,handling=false,confirming=false;
bool force_exit_confirmed=false;
std::string caption_path;
int result=1;
bool applying_geometry=false;
unsigned background_seconds=5;
ULONGLONG next_background=0;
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
void window_state(HWND window, bool force=false);
void restore(HWND window){
    if(tray)notify(window,false);
    ShowWindow(window,IsIconic(window)?SW_RESTORE:SW_SHOW);
    if(auto view=view_for(window);view&&view->controller)view->controller->put_IsVisible(TRUE);
    window_state(window);
    SetForegroundWindow(window);
}
// Exit progress remains live even if normal snapshot polling is paused.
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
    auto remaining = app->caption("native.remaining");
    const auto slot = remaining.find(L"{count}");
    if (slot == std::wstring::npos) remaining += L" " + std::to_wstring(count);
    else remaining.replace(slot, 7, std::to_wstring(count));
    const auto title = L"ECM-ELF   /   " + app->caption("native.stopping") + L" · " + remaining + L" · " +
                       app->caption("native.timeout") + L" " + std::to_wstring(longest) + L" s";
    SetWindowTextW(window, title.c_str());
    if (auto view=view_for(window);view&&view->browser)
        view->browser->PostWebMessageAsJson((L"{\"closingWorkers\":[" + rows + L"]}").c_str());
}

std::string draft_conflict(HWND sender) {
    for (const auto& [window,view]:views)
        if (window!=sender && view->dirty)
            return utf8(app->caption(sender?"native.draft_conflict":"native.external_draft_conflict"));
    return {};
}

bool discard_edits(HWND window) {
    if (confirming) return false;
    const bool all=window==main_window;
    for (const auto& [handle,view]:views) {
        if (!view->dirty || (!all && handle!=window)) continue;
        const auto text=app->caption(all?"native.discard_exit":"native.discard_view");
        confirming=true;
        const int answer=MessageBoxW(nullptr,text.c_str(),L"ECM-ELF GUI v3",
            MB_TASKMODAL|MB_TOPMOST|MB_YESNO|MB_ICONWARNING|MB_DEFBUTTON2);
        confirming=false;
        return answer==IDYES;
    }
    return true;
}

void quit(HWND window, bool ending_session=false){
    if(quitting)return;
    if(!ending_session && !discard_edits(window))return;
    quitting=true;
    if(tray||IsIconic(window))restore(window);
    if(!app->controller.busy()){DestroyWindow(window);return;}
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
    if(cmd==3)PostMessageW(window,quit_event,0,0);
}

HRESULT load_asset(ICoreWebView2WebResourceRequestedEventArgs* args){
    ComPtr<ICoreWebView2WebResourceRequest> request;
    LPWSTR uri=nullptr;
    if(FAILED(args->get_Request(&request))||!request||FAILED(request->get_Uri(&uri))||!uri)return E_FAIL;
    const std::wstring_view url(uri);
    const auto path=url.substr(0,url.find(L'#'));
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
    const auto view=view_for(window);
    if (!view) return;
    view->creating=false;
    if (window==main_window) result = 1;
    if (!smoke) MessageBoxW(window, message, L"ECM-ELF GUI v3", MB_ICONERROR);
    PostMessageW(window, WM_CLOSE, 0, 0);
}

// Retain the standard resizable window styles for keyboard commands, Snap,
// the taskbar and accessibility. The web application paints the whole client.
void window_state(HWND window, bool force) {
    const auto view=view_for(window);
    if (!view || !view->browser) return;
    // WebView2 can keep document.visibilityState visible even after
    // put_IsVisible(FALSE). Publish native visibility on both transitions.
    const bool hidden=(window==main_window && tray) || IsIconic(window);
    const bool pinned=(GetWindowLongPtrW(window,GWL_EXSTYLE)&WS_EX_TOPMOST)!=0;
    const int state=view->framed_style?2:IsZoomed(window)?1:0;
    const int key=state+(hidden?4:0)+(pinned?8:0);
    if (!force && view->last_state==key) return;
    view->last_state=key;
    const std::wstring json=L"{\"windowState\":"+std::to_wstring(state)+
        L",\"windowHidden\":"+(hidden?L"true":L"false")+
        L",\"windowTopmost\":"+(pinned?L"true":L"false")+L",\"dragRegions\":false}";
    view->browser->PostWebMessageAsJson(json.c_str());
}
int resize_border(HWND window) { return MulDiv(6,GetDpiForWindow(window),96); }
LRESULT resize_hit(HWND window, POINT point) {
    const auto view=view_for(window);
    if (!view || view->framed_style || IsZoomed(window)) return HTCLIENT;
    RECT rect{};
    if (!GetWindowRect(window,&rect) || !PtInRect(&rect,point)) return HTCLIENT;
    const int edge=resize_border(window);
    const bool left=point.x<rect.left+edge, right=point.x>=rect.right-edge;
    if (point.y<rect.top+edge) return left?HTTOPLEFT:right?HTTOPRIGHT:HTTOP;
    if (point.y>=rect.bottom-edge) return left?HTBOTTOMLEFT:right?HTBOTTOMRIGHT:HTBOTTOM;
    return left?HTLEFT:right?HTRIGHT:HTCLIENT;
}

// WebView2's child HWND receives mouse input before the host. Only cover the
// resize edges and the unobstructed caption rectangles reported by the page.
// Native hit testing starts Windows move/size synchronously, including a drag
// from maximized, without competing with WebView's pointer capture.
LRESULT CALLBACK frame_proc(HWND frame, UINT msg, WPARAM wp, LPARAM lp) {
    HWND owner=GetParent(frame);
    switch (msg) {
    case WM_NCHITTEST: {
        const auto hit=resize_hit(owner,{GET_X_LPARAM(lp),GET_Y_LPARAM(lp)});
        return hit==HTCLIENT?HTCAPTION:hit;
    }
    case WM_NCLBUTTONDBLCLK:
    case WM_NCLBUTTONDOWN: return SendMessageW(owner,msg,wp,lp);
    case WM_SETCURSOR: return DefWindowProcW(owner,msg,reinterpret_cast<WPARAM>(owner),lp);
    }
    return DefWindowProcW(frame,msg,wp,lp);
}

void layout_frame(const View& view, const RECT& bounds) {
    const auto window=view.window,resize_frame=view.resize_frame;
    if (!resize_frame) return;
    const bool maximized=IsZoomed(window)!=FALSE;
    if (view.framed_style || IsIconic(window) || (maximized && view.drag_rects.empty())) {
        ShowWindow(resize_frame,SW_HIDE);
        return;
    }
    const int w=bounds.right,h=bounds.bottom,edge=maximized?0:resize_border(window);
    HRGN outer=CreateRectRgn(0,0,w,h);
    HRGN inner=CreateRectRgn(edge,edge,w-edge,h-edge);
    bool valid=outer && inner && CombineRgn(outer,outer,inner,RGN_DIFF)!=ERROR;
    for (const auto& rect:view.drag_rects) {
        RECT area{};
        if (IntersectRect(&area,&bounds,&rect))
            valid=valid && SetRectRgn(inner,area.left,area.top,area.right,area.bottom) &&
                  CombineRgn(outer,outer,inner,RGN_OR)!=ERROR;
    }
    if (valid && SetWindowRgn(resize_frame,outer,FALSE)) {
        // SetWindowRgn takes ownership on success.
        SetWindowPos(resize_frame,HWND_TOP,0,0,w,h,SWP_NOACTIVATE|SWP_SHOWWINDOW);
    } else if (outer) DeleteObject(outer);
    if (inner) DeleteObject(inner);
}

// Client coordinates in physical pixels, "left,top,right,bottom;...".
// Publish the list atomically so malformed messages cannot leave partial hits.
void set_drag_rects(View& view, std::string_view text) {
    std::vector<RECT> rects;
    while (!text.empty()) {
        if (rects.size()>=16) return;
        RECT r{};
        for (auto* field:{&r.left,&r.top,&r.right,&r.bottom}) {
            const auto parsed=std::from_chars(text.data(),text.data()+text.size(),*field);
            if (parsed.ec!=std::errc{} || *field < -65535 || *field > 65535) return;
            text.remove_prefix(static_cast<size_t>(parsed.ptr-text.data()));
            if (field==&r.bottom && text.empty()) break;
            if (text.size()<2 || text.front()!=(field==&r.bottom?';':',')) return;
            text.remove_prefix(1);
        }
        if (IsRectEmpty(&r)) return;
        rects.push_back(r);
    }
    view.drag_rects=std::move(rects);
    RECT bounds{};
    if (GetClientRect(view.window,&bounds)) layout_frame(view,bounds);
}

void window_command(HWND window, std::wstring_view action) {
    const auto view=view_for(window);
    if (!view) return;
    if (action==L"close") PostMessageW(window,WM_CLOSE,0,0);
    else if (action==L"main") PostMessageW(main_window,restore_event,0,0);
    else if (action==L"quit") PostMessageW(main_window,quit_event,0,0);
    else if (action==L"dirty" || action==L"clean") view->dirty=action==L"dirty";
    else if (action==L"zoomIn" || action==L"zoomOut" || action==L"zoomReset") {
        double zoom=1.0;
        if (view->controller && SUCCEEDED(view->controller->get_ZoomFactor(&zoom))) {
            const double step=action==L"zoomIn"?1.0:-1.0;
            view->controller->put_ZoomFactor(action==L"zoomReset"?1.0:
                std::clamp((std::round(zoom*10)+step)/10,0.5,3.0));
        }
    }
    else if (window!=main_window && (action==L"ontop" || action==L"normal")) {
        SetWindowPos(window,action==L"ontop"?HWND_TOPMOST:HWND_NOTOPMOST,0,0,0,0,
                     SWP_NOMOVE|SWP_NOSIZE|SWP_NOACTIVATE);
        window_state(window,true);
    } else if (action.substr(0,5)==L"drag:" && action.size()<=1024) {
        set_drag_rects(*view,utf8(action.substr(5)));
    } else if (action.substr(0,7)==L"popout:" && action.size()<=2055 && !quitting && messages.size()<64) {
        messages.push_back({view,utf8(action)});
        PostMessageW(main_window,bridge_event,0,0);
    }
    else if (action==L"minimize") PostMessageW(window,WM_SYSCOMMAND,SC_MINIMIZE,0);
    else if (action==L"maximize" && !view->framed_style)
        PostMessageW(window,WM_SYSCOMMAND,IsZoomed(window)?SC_RESTORE:SC_MAXIMIZE,0);
    // Fallback while the layout is changing or the first report is pending.
    else if (action==L"move" && !view->framed_style) {
        POINT point{};
        if (!GetCursorPos(&point) || !(GetAsyncKeyState(VK_LBUTTON)&0x8000)) return;
        ReleaseCapture();
        PostMessageW(window,WM_NCLBUTTONDOWN,HTCAPTION,MAKELPARAM(point.x,point.y));
    } else if (action.substr(0,8)==L"refresh:") {
        const auto value=action.substr(8);
        for (unsigned seconds : {0u,1u,2u,5u,10u,30u}) {
            if (value==std::to_wstring(seconds)) {
                background_seconds=seconds;
                next_background=0;
                break;
            }
        }
    }
}

void resize(HWND window) {
    const auto view=view_for(window);
    if (!view) return;
    RECT bounds{};
    GetClientRect(window, &bounds);
    if (view->controller && !IsIconic(window)) view->controller->put_Bounds(bounds);
    layout_frame(*view,bounds);
}

// TOML uses physical screen coordinates, including negative monitor origins.
// Keep screen coordinates, like [gui]. The minimized and fullscreen rectangles
// are temporary, and a maximized window still needs its normal restore size.
void track_main_window(View& view) {
    const HWND window = view.window;
    if (window != main_window || view.framed_style || IsIconic(window) || applying_geometry) return;
    if (IsZoomed(window)) {
        if (view.normal_window) view.normal_window->maximized = true;
        return;
    }
    RECT r{};
    if (!GetWindowRect(window, &r) || r.right-r.left < 480 || r.bottom-r.top < 360) return;
    view.normal_window = ecmgui_v3::WindowSettings{static_cast<int>(r.left), static_cast<int>(r.top),
        static_cast<int>(r.right-r.left), static_cast<int>(r.bottom-r.top), false};
}

// Start with the system's position for unspecified axes. Keep the top bar
// reachable if a monitor was removed or its work area changed.
void apply_window_settings(HWND window, const ecmgui_v3::WindowSettings& prefs, bool startup) {
    if (!startup && (IsZoomed(window) || IsIconic(window))) ShowWindow(window,SW_RESTORE);
    RECT r{};
    GetWindowRect(window,&r);
    LONG x=prefs.x==CW_USEDEFAULT?r.left:prefs.x;
    LONG y=prefs.y==CW_USEDEFAULT?r.top:prefs.y;
    MONITORINFO monitor{};
    monitor.cbSize=sizeof(monitor);
    LONG width=prefs.width,height=prefs.height;
    if (GetMonitorInfoW(MonitorFromPoint({x,y},MONITOR_DEFAULTTONEAREST),&monitor)) {
        const auto& work=monitor.rcWork;
        width=std::min(width,work.right-work.left);
        height=std::min(height,work.bottom-work.top);
        x=std::clamp(x,work.left,work.right-width);
        y=std::clamp(y,work.top,work.bottom-height);
    }
    // A cross-monitor SetWindowPos can synchronously suggest a different
    // logical size. The explicit TOML rectangle already uses physical pixels.
    applying_geometry=true;
    SetWindowPos(window,nullptr,x,y,width,height,SWP_NOZORDER|SWP_NOACTIVATE);
    applying_geometry=false;
    if (const auto view=view_for(window)) track_main_window(*view);
    if (!startup && prefs.maximized) ShowWindow(window,SW_MAXIMIZE);
}

void update_window_settings(HWND window) {
    const auto view=view_for(window);
    if (!view || window!=main_window || view->framed_style) return;
    if (auto prefs=app->take_window_settings()) apply_window_settings(window,*prefs,false);
}

void fullscreen(HWND window, bool enabled) {
    const auto view=view_for(window);
    if (smoke || !view || enabled==(view->framed_style!=0)) return;
    auto& framed_style=view->framed_style;
    auto& placement=view->placement;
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
        update_window_settings(window);
    }
    resize(window);
    window_state(window);
}

HRESULT attach(const std::shared_ptr<View>& view, ICoreWebView2Controller* value) {
    const auto window=view->window;
    auto& browser=view->browser;
    const std::weak_ptr<View> weak=view;
    view->controller = value;
    if (FAILED(value->get_CoreWebView2(&browser))) return E_FAIL;
    view->resize_frame=CreateWindowExW(WS_EX_TRANSPARENT|WS_EX_NOACTIVATE,L"ECMELFv3Resize",nullptr,
        WS_CHILD,0,0,0,0,window,nullptr,GetModuleHandleW(nullptr),nullptr);
    if (!view->resize_frame) return E_FAIL;
    resize(window);
#ifdef __ICoreWebView2Settings3_INTERFACE_DEFINED__
    // The application's own menus handle accelerators such as Ctrl+O/S/N
    // and F1. Keep normal text editing shortcuts in inputs.
    ComPtr<ICoreWebView2Settings> settings;
    ComPtr<ICoreWebView2Settings3> keys;
    if (SUCCEEDED(browser->get_Settings(&settings)) && SUCCEEDED(settings.As(&keys)))
        keys->put_AreBrowserAcceleratorKeysEnabled(FALSE);
#endif
    EventRegistrationToken token{};
    auto navigation = Callback<ICoreWebView2NavigationStartingEventHandler>(
        [address=view->address](ICoreWebView2*, ICoreWebView2NavigationStartingEventArgs* args) -> HRESULT {
            LPWSTR uri = nullptr;
            args->get_Uri(&uri);
            if (!uri || address!=uri) args->put_Cancel(TRUE);
            CoTaskMemFree(uri);
            return S_OK;
        });
    if (FAILED(browser->add_NavigationStarting(navigation.Get(), &token))) return E_FAIL;
    auto completed = Callback<ICoreWebView2NavigationCompletedEventHandler>(
        [weak](ICoreWebView2*, ICoreWebView2NavigationCompletedEventArgs* args) -> HRESULT {
            const auto target=weak.lock();
            BOOL success=FALSE;
            COREWEBVIEW2_WEB_ERROR_STATUS status{};
            if (target && target->window && SUCCEEDED(args->get_IsSuccess(&success)) && !success &&
                SUCCEEDED(args->get_WebErrorStatus(&status)) &&
                status!=COREWEBVIEW2_WEB_ERROR_STATUS_OPERATION_CANCELED)
                PostMessageW(target->window,connection_failed,0,0);
            return S_OK;
        });
    if (FAILED(browser->add_NavigationCompleted(completed.Get(), &token))) return E_FAIL;
    auto popup = Callback<ICoreWebView2NewWindowRequestedEventHandler>(
        [weak](ICoreWebView2*, ICoreWebView2NewWindowRequestedEventArgs* args) -> HRESULT {
            const HRESULT handled = args->put_Handled(TRUE);
            const auto target = weak.lock();
            BOOL user_action = FALSE;
            if (FAILED(handled) || !target || !target->window ||
                FAILED(args->get_IsUserInitiated(&user_action)) || !user_action) return handled;
            LPWSTR uri = nullptr;
            if (SUCCEEDED(args->get_Uri(&uri)) && uri && ecmgui_v3::is_project_link(uri))
                ShellExecuteW(target->window, L"open", uri, nullptr, nullptr, SW_SHOWNORMAL);
            CoTaskMemFree(uri);
            return handled;
        });
    if (FAILED(browser->add_NewWindowRequested(popup.Get(), &token))) return E_FAIL;
    if (window!=main_window) {
        auto title=Callback<ICoreWebView2DocumentTitleChangedEventHandler>(
            [weak](ICoreWebView2* sender,IUnknown*) -> HRESULT {
                const auto target=weak.lock();
                LPWSTR value=nullptr;
                if (target && target->window && SUCCEEDED(sender->get_DocumentTitle(&value)) && value && *value)
                    SetWindowTextW(target->window,value);
                CoTaskMemFree(value);
                return S_OK;
            });
        if (FAILED(browser->add_DocumentTitleChanged(title.Get(),&token))) return E_FAIL;
    }
    auto screen = Callback<ICoreWebView2ContainsFullScreenElementChangedEventHandler>(
        [weak](ICoreWebView2* sender,IUnknown*) -> HRESULT {
            const auto target=weak.lock();
            BOOL active=FALSE;
            if (target && target->window && SUCCEEDED(sender->get_ContainsFullScreenElement(&active)))
                fullscreen(target->window,active!=FALSE);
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
        [weak,window](ICoreWebView2*,ICoreWebView2WebMessageReceivedEventArgs* args)->HRESULT {
            const auto target=weak.lock();
            if(!target || !target->window)return S_OK;
            LPWSTR source=nullptr,message=nullptr;
            if(SUCCEEDED(args->get_Source(&source))&&source&&(target->address==source||std::wstring_view(home)==source)&&
               SUCCEEDED(args->TryGetWebMessageAsString(&message))&&message){
                const std::wstring_view text(message);
                if(window==main_window && quitting && text==L"cancel-exit"){
                    PostMessageW(window,cancel_exit_event,0,0);
                }else if(window==main_window && quitting && text==L"confirm-force-exit"){
                    // Defer destruction until the WebView callback has returned.
                    force_exit_confirmed=true;
                }else if(smoke&&text==L"ready"){
                    result=0;
                    PostMessageW(window,WM_CLOSE,0,0);
                }else if(!smoke&&text==L"ready"){
                    window_state(window,true);
                    // The initial WM_SETFOCUS often precedes asynchronous
                    // controller creation. Enable menu shortcuts immediately
                    // without taking focus back from a different window.
                    if(GetForegroundWindow()==window && GetFocus()==window && target->controller)
                        target->controller->MoveFocus(COREWEBVIEW2_MOVE_FOCUS_REASON_PROGRAMMATIC);
                }else if(!smoke&&text.substr(0,7)==L"window:"){
                    window_command(window,text.substr(7));
                }else if(!smoke&&text==L"browser"&&!app->url().empty()){
                    ShellExecuteW(window,L"open",wide(app->url()).c_str(),nullptr,nullptr,SW_SHOWNORMAL);
                }else if(!text.empty()&&text.front()==L'{'&&text.size()<=4194304&&messages.size()<64){
                    messages.push_back({target,utf8(text)});
                    PostMessageW(main_window,bridge_event,0,0);
                }
            }
            CoTaskMemFree(source);CoTaskMemFree(message);
            return S_OK;
        });
    if(FAILED(browser->add_WebMessageReceived(bridge.Get(),&token)))return E_FAIL;
    return browser->Navigate(view->address.c_str());
}

HRESULT create_controller(HWND window) {
    const std::weak_ptr<View> weak=view_for(window);
    if (!environment || weak.expired()) return E_FAIL;
    return environment->CreateCoreWebView2Controller(window,
        Callback<ICoreWebView2CreateCoreWebView2ControllerCompletedHandler>(
        [weak](HRESULT status, ICoreWebView2Controller* value) -> HRESULT {
            const auto view=weak.lock();
            if(!view || !view->window) {
                if(value)value->Close();
                return S_OK;
            }
            view->creating=false;
            if(FAILED(status)||!value||FAILED(attach(view,value)))
                fail(view->window,L"WebView2 窗口初始化失败。");
            else if(view->close_pending)PostMessageW(view->window,WM_CLOSE,0,0);
            return S_OK;
        }).Get());
}

HRESULT launch(HWND window) {
    const auto folder=app->options().profile/"WebView";
    return CreateCoreWebView2EnvironmentWithOptions(nullptr, folder.c_str(), nullptr,
        Callback<ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler>(
        [window](HRESULT hr, ICoreWebView2Environment* env) -> HRESULT {
            if (!IsWindow(window)) return S_OK;
            environment=env;
            if (FAILED(hr) || !env || FAILED(create_controller(window))) fail(window, L"无法创建 WebView2 环境。");
            return S_OK;
        }).Get());
}

void open_view(HWND sender, std::string_view fragment) {
    // Only an encodeURIComponent payload may follow the fixed internal URL.
    // No browser window.open request or caller-supplied host is ever used.
    if (quitting || fragment.empty() || fragment.size()>2048) return;
    constexpr std::string_view unescaped="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_.!~*'()";
    constexpr std::string_view hex="0123456789abcdefABCDEF";
    for (size_t i=0;i<fragment.size();++i) {
        if (unescaped.find(fragment[i])!=std::string_view::npos) continue;
        if (fragment[i]!='%' || i+2>=fragment.size() || hex.find(fragment[i+1])==std::string_view::npos ||
            hex.find(fragment[i+2])==std::string_view::npos) return;
        i+=2;
    }
    auto address=std::wstring(home)+L"#popout="+std::wstring(fragment.begin(),fragment.end());
    MONITORINFO monitor{};
    monitor.cbSize=sizeof(monitor);
    if (!GetMonitorInfoW(MonitorFromWindow(sender,MONITOR_DEFAULTTONEAREST),&monitor)) return;
    const auto& work=monitor.rcWork;
    const int dpi=static_cast<int>(GetDpiForWindow(sender));
    const LONG width=std::min<LONG>(MulDiv(1050,dpi,96),work.right-work.left);
    const LONG height=std::min<LONG>(MulDiv(720,dpi,96),work.bottom-work.top);
    const int offset=MulDiv(28*static_cast<int>((views.size()-1)%6),dpi,96);
    const LONG x=std::min(work.right-width,work.left+(work.right-work.left-width)/2+offset);
    const LONG y=std::min(work.bottom-height,work.top+(work.bottom-work.top-height)/2+offset);
    // Intentionally unowned. A minimized or tray-hidden main window must not
    // hide the secondary view, and Windows can snap it to another display.
    HWND window=CreateWindowW(L"ECMELFv3Popout",L"ECM-ELF   /   GUI v3",WS_OVERLAPPEDWINDOW,
        x,y,width,height,nullptr,nullptr,GetModuleHandleW(nullptr),&address);
    if (!window) {
        MessageBoxW(sender,L"无法创建独立窗口。",L"ECM-ELF GUI v3",MB_ICONERROR);
        return;
    }
    SetWindowPos(window,nullptr,0,0,0,0,SWP_NOMOVE|SWP_NOSIZE|SWP_NOZORDER|SWP_FRAMECHANGED);
    ShowWindow(window,SW_SHOWNORMAL);
    if (FAILED(create_controller(window))) fail(window,L"WebView2 窗口初始化失败。");
}

void dispatch_message(const Request& request) {
    const auto sender=request.sender.lock();
    if (!sender || !sender->window || !sender->browser) return;
    if (request.text.compare(0,7,"popout:")==0) {
        open_view(sender->window,std::string_view(request.text).substr(7));
        return;
    }
    const auto answer=app->message(sender->window,request.text,draft_conflict);
    update_window_settings(main_window);
    update_caption(main_window);
    if(sender->browser)sender->browser->PostWebMessageAsJson(wide(answer).c_str());
}

LRESULT CALLBACK handle(HWND window, UINT msg, WPARAM wp, LPARAM lp) {
    if(msg==WM_NCCREATE){
        auto view=std::make_shared<View>();
        view->window=window;
        const auto param=reinterpret_cast<CREATESTRUCTW*>(lp)->lpCreateParams;
        if (param) view->address=*static_cast<const std::wstring*>(param);
        else main_window=window;
        views.emplace(window,std::move(view));
    }
    const auto view=view_for(window);
    if (!view) return DefWindowProcW(window,msg,wp,lp);
    const bool primary=window==main_window;
    if(primary&&msg==taskbar_created&&tray){
        tray=false;
        if(!notify(window,true))restore(window);
        return 0;
    }
    switch(msg){
    case connection_failed:fail(window,L"无法加载内置界面。请检查 WebView2 Runtime。");return 0;
    case restore_event:
        if (primary) restore(window);
        return 0;
    case cancel_exit_event:
        if (primary && quitting && !force_exit_confirmed && app->controller.exit_phase()==ecmgui::WorkerController::ExitPhase::Stopping) {
            app->cancel_exit();
            quitting=false;
            caption_path.clear();
            update_caption(window);
            if (view->browser) view->browser->PostWebMessageAsJson(L"{\"exitCancelled\":true}");
        }
        return 0;
    case bridge_event:
        // Process outside WebView2 callbacks. A native picker can pump messages.
        if(!primary||handling||messages.empty())return 0;
        handling=true;
        {
            auto request=std::move(messages.front());messages.pop_front();
            dispatch_message(request);
        }
        handling=false;
        for (const auto& [handle,target]:views) {
            if (!target->deferred_close) continue;
            PostMessageW(handle,target->deferred_close,0,0);
            target->deferred_close=0;
        }
        if(!messages.empty())PostMessageW(window,bridge_event,0,0);
        return 0;
    case tray_event:
        if(!primary)return 0;
        if(lp==WM_LBUTTONUP||lp==WM_LBUTTONDBLCLK)restore(window);
        else if(lp==WM_RBUTTONUP||lp==WM_CONTEXTMENU)tray_menu(window);
        return 0;
    case quit_event:
    case WM_CLOSE:
        if (confirming) return 0;
        if (handling) {
            // Never destroy the owner or station inside a native file picker.
            if (view->deferred_close!=quit_event) view->deferred_close=msg;
            return 0;
        }
        if (msg==quit_event) {
            if (primary) {
                restore(window);
                quit(window);
            }
            return 0;
        }
        // The loader may pump messages before its asynchronous controller
        // exists. Finish that creation before releasing the parent HWND.
        if(view->creating&&!quitting&&!smoke){
            if(!view->close_pending){
                view->close_pending=true;
                if(SetTimer(window,3,8000,nullptr))return 0;
            }else return 0;
        }
        view->close_pending=false;KillTimer(window,3);
        if(!primary){
            if(quitting || discard_edits(window))DestroyWindow(window);
            return 0;
        }
        if(!quitting&&!smoke&&!result&&app->minimize_on_close()){
            if (view->normal_window) app->remember_window(*view->normal_window);
            if(notify(window,true)){
                window_state(window);
                if(view->controller)view->controller->put_IsVisible(FALSE);
                ShowWindow(window,SW_HIDE);
            }else ShowWindow(window,SW_MINIMIZE);
        }else quit(window);
        return 0;
    case WM_ENDSESSION:
        if(primary&&wp){
            if (view->normal_window) app->remember_window(*view->normal_window);
            quit(window,true);
        }
        return 0;
    case WM_NCCALCSIZE: {
        // The first member of NCCALCSIZE_PARAMS and the simple form both
        // start with the proposed rectangle. Exclude the taskbar on maximize.
        auto& r=wp?reinterpret_cast<NCCALCSIZE_PARAMS*>(lp)->rgrc[0]:*reinterpret_cast<RECT*>(lp);
        if (!view->framed_style && IsZoomed(window)) {
            MONITORINFO info{};
            info.cbSize=sizeof(info);
            if (GetMonitorInfoW(MonitorFromRect(&r,MONITOR_DEFAULTTONEAREST),&info)) r=info.rcWork;
        }
        return 0;
    }
    case WM_NCHITTEST: return resize_hit(window,{GET_X_LPARAM(lp),GET_Y_LPARAM(lp)});
    case WM_GETMINMAXINFO: {
        // Match [gui] dimensions in physical pixels, also at 150% DPI.
        reinterpret_cast<MINMAXINFO*>(lp)->ptMinTrackSize={480,360};
        return 0;
    }
    case WM_MOVE:
        track_main_window(*view);
        if (view->controller) view->controller->NotifyParentWindowPositionChanged();
        return 0;
    case WM_SIZE:
        track_main_window(*view);
        if (view->controller) view->controller->put_IsVisible(!(primary&&tray) && wp != SIZE_MINIMIZED);
        resize(window);
        window_state(window);
        return 0;
    case WM_DPICHANGED: {
        if (view->framed_style || (primary&&applying_geometry)) { resize(window); return 0; }
        const auto& r = *reinterpret_cast<RECT*>(lp);
        SetWindowPos(window, nullptr, r.left, r.top, r.right-r.left, r.bottom-r.top, SWP_NOZORDER);
        return 0;
    }
    case WM_SETFOCUS:
        if (view->controller) view->controller->MoveFocus(COREWEBVIEW2_MOVE_FOCUS_REASON_PROGRAMMATIC);
        return 0;
    case WM_TIMER:
        if(wp==3&&view->close_pending){
            view->creating=false;
            PostMessageW(window,WM_CLOSE,0,0);
        }
        if(!primary)return 0;
        if(wp==2){
            if(!handling && quitting && force_exit_confirmed &&
               app->controller.exit_phase()==ecmgui::WorkerController::ExitPhase::Stopping){
                app->controller.force_close();
                DestroyWindow(window);
                return 0;
            }
            try {
                // Hidden WebViews can suspend JavaScript timers. The host
                // keeps the same shared ring warm without rendering hidden UI.
                if (background_seconds && (tray || IsIconic(window))) {
                    const auto now=GetTickCount64();
                    if (now>=next_background) {
                        app->keep_monitoring(background_seconds);
                        next_background=now+1000ULL*background_seconds;
                    }
                } else next_background=0;
                app->tick();
            }
            catch(const std::exception& e){fail(window,wide(e.what()).c_str());return 0;}
            if(!handling&&quitting&&(!app->controller.busy()||app->controller.quit_requested()))DestroyWindow(window);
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
        if (primary) {
            if (!result && view->normal_window) app->remember_window(*view->normal_window);
            if(tray)notify(window,false);
            KillTimer(window,2);
            messages.clear();
            std::vector<HWND> detached;
            for (const auto& entry:views) if (entry.first!=window) detached.push_back(entry.first);
            for (const auto child:detached) DestroyWindow(child);
        }
        view->window=nullptr;
        views.erase(window);
        if (view->controller) view->controller->Close();
        view->browser.Reset();
        view->controller.Reset();
        if (primary) {
            main_window=nullptr;
            environment.Reset();
            PostQuitMessage(0);
        }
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
        else if(arg==L"--no-elevate")options.no_elevate=true;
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
    return options;
}

bool elevated_token(){
    HANDLE token=nullptr;
    if(!OpenProcessToken(GetCurrentProcess(),TOKEN_QUERY,&token))return false;
    TOKEN_ELEVATION elevation{};
    DWORD size=0;
    const BOOL ok=GetTokenInformation(token,TokenElevation,&elevation,sizeof(elevation),&size);
    CloseHandle(token);
    return ok&&elevation.TokenIsElevated;
}

bool relaunch_elevated(Options& options,int show,const wchar_t* args){
    options.elevated=elevated_token();
    if(options.elevated||options.no_elevate||options.preview||options.monitor||options.no_sensors)return false;
    std::wstring exe(32768,L'\0');
    const DWORD length=GetModuleFileNameW(nullptr,exe.data(),static_cast<DWORD>(exe.size()));
    if(!length||length>=exe.size()){
        options.elevation_error=GetLastError();
        return false;
    }
    exe.resize(length);
    // Preserve the original quoting and prevent a second request even if the shell returns a filtered token.
    const auto params=std::wstring(L"--no-elevate ")+args;
    const auto cwd=std::filesystem::current_path();
    SHELLEXECUTEINFOW request{};
    request.cbSize=sizeof(request);
    request.fMask=SEE_MASK_NOASYNC|SEE_MASK_FLAG_NO_UI;
    request.lpVerb=L"runas";
    request.lpFile=exe.c_str();
    request.lpParameters=params.c_str();
    request.lpDirectory=cwd.c_str();
    request.nShow=show;
    if(ShellExecuteExW(&request))return true;
    options.elevation_error=GetLastError();
    return false;
}

int run(HINSTANCE instance,int show,int count,wchar_t** argv,const wchar_t* args){
    auto options=arguments(count,argv);
    if(relaunch_elevated(options,show,args))return 0;
    std::filesystem::create_directories(options.profile);
    smoke=options.smoke;
    Station station(std::move(options),draft_conflict);
    app=&station;
    taskbar_created=RegisterWindowMessageW(L"TaskbarCreated");
    app_icon=station_icon();
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    WNDCLASSW wc{};
    wc.hInstance = instance;
    wc.style=CS_DBLCLKS;
    wc.hIcon=app_icon;
    wc.lpfnWndProc = handle;
    wc.lpszClassName = L"ECMELFv3";
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    if (!RegisterClassW(&wc)) return 1;
    auto detached=wc;
    detached.lpszClassName=L"ECMELFv3Popout";
    if (!RegisterClassW(&detached)) return 1;
    WNDCLASSW frame{};
    frame.style=CS_DBLCLKS;
    frame.hInstance=instance;
    frame.lpfnWndProc=frame_proc;
    frame.lpszClassName=L"ECMELFv3Resize";
    if (!RegisterClassW(&frame)) return 1;
    caption_path=app->config_path;
    const auto title=L"ECM-ELF   /   GUI v3     "+wide(ecmgui::file_name(caption_path));
    HWND window = CreateWindowW(wc.lpszClassName, title.c_str(), WS_OVERLAPPEDWINDOW,
        CW_USEDEFAULT, CW_USEDEFAULT, CW_USEDEFAULT, CW_USEDEFAULT, nullptr, nullptr, instance, nullptr);
    if (!window) return 1;
    SetWindowPos(window,nullptr,0,0,0,0,SWP_NOMOVE|SWP_NOSIZE|SWP_NOZORDER|SWP_FRAMECHANGED);
    if(!SetTimer(window,2,100,nullptr)){DestroyWindow(window);return 1;}
    if (smoke) {
        if (!SetTimer(window, 1, 20000, nullptr)) {
            DestroyWindow(window);
            return 1;
        }
    }
    else {
        const auto prefs=app->take_window_settings();
        if (prefs) apply_window_settings(window,*prefs,true);
        else if (const auto view=view_for(window)) track_main_window(*view);
        if (show==SW_SHOWDEFAULT || show==SW_SHOWNORMAL || show==SW_SHOW)
            show=(!prefs || prefs->maximized) ? SW_MAXIMIZE : SW_SHOWNORMAL;
        ShowWindow(window,show);
    }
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

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR args, int show) {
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
    try {code=run(instance,show,count,argv,args);}
    catch(const std::exception& e){if(!smoke)MessageBoxW(nullptr,wide(e.what()).c_str(),L"ECM-ELF GUI v3",MB_ICONERROR);}
    if(app_icon)DestroyIcon(app_icon);
    CoUninitialize();
    LocalFree(argv);
    return code;
}
