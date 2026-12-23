# Nsight Systems 临时文件

仓库采集脚本把临时文件放在仓库根目录的 `nsys/run-*/`，每次调用独占一个目录。Git 忽略整个 `/nsys/`。正式报告、SQLite 和日志仍保存在指定的实验目录。

## 手动采集

从仓库根目录执行。把原来的完整命令放到 `--` 后，超时单位为秒。下面用休眠进程检查采集环境。

```powershell
$nsys = 'C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.1.3\target-windows-x64\nsys.exe'
$out = 'data/experiments/nsys-smoke-' + (Get-Date -Format yyyyMMdd-HHmmss)
New-Item -ItemType Directory -Path $out
python tools/bench/nsys_runner.py --timeout 60 -- $nsys profile --trace=none --sample=none --cpuctxsw=none "--output=$out/trace" python -c "import time; time.sleep(2)"
```

采集 GPU 指标仍需相应的驱动权限。直接启动 `nsys.exe`、GUI 或旧的独立脚本不会自动切换目录。已有的 `profile.cmd` 需要重新生成。

## 退出与清理

- Python 采集脚本调用 `nsys_runner.run`。生成管理员批处理时用 `nsys_runner.wrapped`，让超时和清理在提权后生效。只对采集进程及其子进程设置 `TEMP`、`TMP`、`TMPDIR`。
- Windows 通过 Job Object 管理本次进程树。正常退出、报错、超时或采集器收到 Ctrl+C 时，先结束本次遗留的子进程，再清理本次目录。命令行超时返回 124。单独关闭外层窗口时，独立的管理员采集仍受自身超时限制。
- 强制结束管理脚本、断电或文件长期被其他程序锁定时，可能留下单次目录。先确认该目录没有活跃采集，再清理对应的 `run-*`。脚本不会扫描删除其他任务的文件。

运行 `python test/tools/test_nsys_runner.py -v` 可在无 GPU 环境验证清理行为。
