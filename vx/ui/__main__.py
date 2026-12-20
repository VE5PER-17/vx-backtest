"""启动 vx 界面：cd validation && python3 -m vx.ui [--host 0.0.0.0] [--port 8790] [--cores 4]"""
import argparse

from vx.ui.server import serve

ap = argparse.ArgumentParser(description="vx 回测引擎的网页界面")
ap.add_argument("--host", default="127.0.0.1", help="监听地址；局域网访问用 0.0.0.0（默认只监听本机）")
ap.add_argument("--port", type=int, default=8790)
ap.add_argument("--cores", type=int, default=4, help="回测子进程最多用几个核（默认 4）")
a = ap.parse_args()
serve(a.host, a.port, a.cores)
