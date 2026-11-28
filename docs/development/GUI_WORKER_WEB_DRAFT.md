# GUI v2 Worker 网页服务草稿

在现有 GUI 进程中运行监听线程，网页与资源随 GUI 内置。监听线程读取主线程发布的 Worker 快照，并将经授权的操作加入有界队列。桌面线程处理控制指令，沿用原有队列锁、定时暂停和安全停止逻辑。

`[gui]` 增加 `web_autostart`、`web_bind` 和 `web_port`。监听默认关闭，启用时默认绑定全部 IPv4 接口及 TCP 32500。系统随机口令仅保存在内存，重新载入工作流时轮换并废弃上一会话的待处理指令。同地址和端口复用监听套接字。网络数据和控制路径使用同一口令。正式配置说明见 [GUI v2 使用说明](../usage/GUI_V2.md#worker-网页服务)。

回环回归验证了未授权访问、快照读取、控制请求、重新载入与旧口令失效。GUI 主线程通过 API 启动测试 Worker，并在安全停止后观察到它保存检查点。Edge 另外验证了网页连接、进度条和安全停止按钮。日志和截图见 `data/experiments/gui_worker_web_app_loopback_20261128/` 和 `data/experiments/gui_worker_web_browser_20261128/`。

Worker 汇总表追加横跨所有列的详情行，窄屏按卡片排列。网页读取现有的 ECM 耗时与 P-1 迭代历史，不新增采样线程。任务监听通过同一命令队列调用桌面开关，轮询快照回读实际状态。主题仅影响当前浏览器。

令牌已改为保存到当前工作流的 `[gui] web_token`。首次启用时生成，手动生成时覆盖，也可编辑文件并重新载入。写入沿用工作流时间戳检查，保留内存中其他未保存的配置修改。重新载入清除待处理命令，继续使用配置里的令牌。

Edge 验证了详情分行、曲线图、监听开关、主题偏好和窄屏布局。独立启动两次 GUI 后，同一端口接受同一个 TOML 令牌。截图和日志位于 `data/experiments/gui_worker_web_layout_browser/`、`data/experiments/gui_worker_web_layout_restart/`。
