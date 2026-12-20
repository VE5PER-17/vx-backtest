#!/bin/bash
# vx 界面的后台启停（服务器上用）。用法：在项目目录下运行 <vx 包目录>/ui/serve.sh start|stop|status [端口，默认 8790]
# 监听 0.0.0.0（局域网可访问，无密码；只在可信网络里用）；计算子进程限 4 核、nice 19。
set -e
# 项目（vx.yaml）：已设 VX_PROJECT 则用它；否则当前目录有 vx.yaml 就用当前目录
if [ -z "$VX_PROJECT" ] && [ -f vx.yaml ]; then export VX_PROJECT="$PWD"; fi
cd "$(dirname "$0")/../.."                     # vx 包所在目录
PORT="${2:-8790}"
PY="${VXUI_PYTHON:-python3}"                    # 用别的解释器（如虚拟环境）时设 VXUI_PYTHON
RUN="$HOME/.cache/vx_ui"; mkdir -p "$RUN"
PID="$RUN/ui_$PORT.pid"; LOG="$RUN/ui_$PORT.log"
case "$1" in
  start)
    if [ -f "$PID" ] && kill -0 "$(cat "$PID")" 2>/dev/null; then echo "已在运行（pid $(cat "$PID")）"; exit 0; fi
    nohup "$PY" -m vx.ui --host 0.0.0.0 --port "$PORT" --cores 4 >>"$LOG" 2>&1 &
    echo $! > "$PID"; sleep 1; echo "已启动 pid $(cat "$PID")，日志 $LOG" ;;
  stop)
    [ -f "$PID" ] && kill "$(cat "$PID")" 2>/dev/null && rm -f "$PID" && echo "已停止" || echo "没有在运行" ;;
  status)
    if [ -f "$PID" ] && kill -0 "$(cat "$PID")" 2>/dev/null; then echo "运行中 pid $(cat "$PID")，端口 $PORT"; else echo "没有在运行"; fi ;;
  *) echo "用法：$0 start|stop|status [端口]"; exit 2 ;;
esac
