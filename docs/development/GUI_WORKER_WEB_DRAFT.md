# GUI v2 Worker 网页服务草稿

在现有 GUI 进程中运行监听线程，网页与资源随 GUI 内置。监听线程读取主线程发布的 Worker 快照，并将经授权的操作加入有界队列。桌面线程处理控制指令，沿用原有队列锁、定时暂停和安全停止逻辑。

`[gui]` 增加 `web_autostart`、`web_bind` 和 `web_port`。监听默认关闭，启用时默认绑定全部 IPv4 接口及 TCP 32500。系统随机口令仅保存在内存，重新载入工作流时轮换并废弃上一会话的待处理指令。同地址和端口复用监听套接字。网络数据和控制路径使用同一口令。正式配置说明见 [GUI v2 使用说明](../usage/GUI_V2.md#worker-网页服务)。

回环回归验证了未授权访问、快照读取、控制请求、重新载入与旧口令失效。GUI 主线程通过 API 启动测试 Worker，并在安全停止后观察到它保存检查点。Edge 另外验证了网页连接、进度条和安全停止按钮。日志和截图见 `data/experiments/gui_worker_web_app_loopback_20261128/` 和 `data/experiments/gui_worker_web_browser_20261128/`。

Worker 汇总表追加横跨所有列的详情行，窄屏按卡片排列。网页读取现有的 ECM 耗时与 P-1 迭代历史，不新增采样线程。任务监听通过同一命令队列调用桌面开关，轮询快照回读实际状态。主题仅影响当前浏览器。

令牌已改为保存到当前工作流的 `[gui] web_token`。首次启用时生成，手动生成时覆盖，也可编辑文件并重新载入。写入沿用工作流时间戳检查，保留内存中其他未保存的配置修改。重新载入清除待处理命令，继续使用配置里的令牌。

Edge 验证了详情分行、曲线图、监听开关、主题偏好和窄屏布局。独立启动两次 GUI 后，同一端口接受同一个 TOML 令牌。截图和日志位于 `data/experiments/gui_worker_web_layout_browser/`、`data/experiments/gui_worker_web_layout_restart/`。

## 局域网访问诊断

隔离 DX11 测试显示，监听 `0.0.0.0` 时回环和 WLAN 地址均返回 HTTP 200，直接连接通配地址在 Windows 报 10049。生产目录未监听 32500，启动日志显示 `web.invalid_token`。现有令牌符合字符集，长度低于旧下限。手动令牌下限调整为 6，空令牌仍生成 64 字符随机值。设置页按活动网卡显示可点击、可复制的 IPv4 地址，并把带网关的接口排在前面。

### HTTPS 与操作会话

监听层用 OpenSSL 提供 TLS，证书未就绪时关闭服务。HTTP 路由层公开 Worker 快照，固定令牌只用于登录。会话层在服务端维护随机 ID、空闲与最长有效期以及登录失败限流。浏览器使用 `Secure`、`HttpOnly`、`SameSite=Strict` 的 Cookie，控制请求需要匹配当前 HTTPS 来源并带操作请求头。主线程继续通过有界队列复用桌面 Worker 控制器。接口和会话互相独立，公开轮询不会延长会话。

独立包附 OpenSSL DLL 和许可。完整发布包核对 GUI 与 OpenCL 使用相同文件，再复用同一份运行库。证书、私钥和工作流令牌由使用者管理。 [GUI v2 使用说明](../usage/GUI_V2.md#worker-网页服务)

原生回归使用临时证书验证握手、拒绝明文、匿名快照、跨站操作拒绝、授权后的启停与检查点保存，以及退出、会话超时、重新载入和令牌轮换。独立 Edge 配置验证了点按控制后登录、刷新保留授权和退出后重新提示。发布布局测试覆盖 GUI 与 OpenCL 的 OpenSSL 负载不一致。原生测试记录在 `data/experiments/gui_worker_web_https_app/`。

### 家庭局域网 HTTP 控制

网页服务启用后默认使用 HTTP。`web_https` 选择同一端口的监听协议。明文 TCP 和 TLS 共用 HTTP 路由、会话生命周期及 Worker 命令队列。两种协议使用独立 Cookie 名，HTTP Cookie 的路径限定为 API，HTTPS Cookie 使用 `Secure` 和 `__Host-`。两种 Cookie 均使用 `HttpOnly` 和 `SameSite=Strict`。重新载入工作流时清除旧会话。HTTPS 证书失败时停止监听。

隔离 Edge 分别通过 WLAN 地址的 HTTP 和回环地址的 HTTPS 验证了匿名进度、点按后登录、刷新后继续操作及退出。HTTP 测试通过浏览器的 Cookie 检查确认了路径、`HttpOnly` 和 `SameSite`。

原生用例验证了默认 HTTP 在没有证书的工作流中启动、拒绝错误来源、执行安全停止并保留检查点，以及在同一端口切换协议后旧会话失效。记录位于 `data/experiments/gui_worker_web_http_app_verified/`。
