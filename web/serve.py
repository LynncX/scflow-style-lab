"""Serve the SCFlow studio over loopback, with one lazy, persistent SSH worker."""
import argparse
import base64
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import queue
import re
import shlex
import socket
import struct
import subprocess
import threading
from urllib.parse import unquote
import webbrowser
import zlib

LIMIT = 20 * 1024 * 1024
IMAGE_LIMIT = 5 * 1024 * 1024
SERVICE = "SCFlow-Studio-v1"
PNG = "data:image/png;base64,"
STATIC = {"index.html", "studio.css", "mark.svg", "app.js", "adaptive.js", "live.js", "local.js", "data.js"}
MIME = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
        ".js": "text/javascript; charset=utf-8", ".svg": "image/svg+xml",
        ".png": "image/png", ".jpg": "image/jpeg"}
IDLE = {"state": "idle", "stage": "待使用时加载模型"}


class Problem(Exception):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


def ssh_command():
    # Only local settings may choose the SSH destination. SSH invokes a remote shell.
    host = os.environ.get("SCFLOW_SSH_HOST", "")
    directory = os.environ.get("SCFLOW_REMOTE_DIR", "")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", host):
        raise Problem(503, "请将 SCFLOW_SSH_HOST 设为 SSH 主机别名，再重启工作台。")
    if not re.fullmatch(r"/[\w./ -]+", directory) or ".." in directory.split("/"):
        raise Problem(503, "请将 SCFLOW_REMOTE_DIR 设为远端 worker.sh 所在目录的绝对路径，再重启工作台。")
    return ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ClearAllForwardings=yes",
            "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=12",
            "-o", "ServerAliveInterval=20", "-o", "ServerAliveCountMax=3", host,
            f"cd {shlex.quote(directory)} && bash worker.sh"]


def check_png(value):
    if isinstance(value, str) and len(value) > IMAGE_LIMIT:
        raise Problem(400, "单张 PNG 编码后不得超过 5 MiB，请缩小后重试。")
    if not isinstance(value, str) or not value.startswith(PNG):
        raise ValueError
    data = base64.b64decode(value[len(PNG):], validate=True)
    if not data.startswith(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR") or len(data) < 57:
        raise ValueError
    w, h = struct.unpack_from(">II", data, 16)
    if not (1 <= w == h <= 1024):
        raise ValueError
    pos, pixels = 8, False
    while pos + 12 <= len(data):
        length, tag = struct.unpack_from(">I4s", data, pos)
        end = pos + 8 + length
        if end + 4 > len(data) or zlib.crc32(data[pos + 4:end]) != struct.unpack_from(">I", data, end)[0]:
            raise ValueError
        if tag == b"IEND":
            if pixels and not length and end + 4 == len(data):
                return
            raise ValueError
        if tag == b"IDAT" and length:
            pixels = True
        pos = end + 4
    raise ValueError


def validated(data):
    style, refs, steps = data.get("style"), data.get("refs"), data.get("steps")
    if style not in ("Art_Nouveau", "Impressionism", "Cubism", "custom"):
        raise Problem(400, "请选择有效画派或自定义参考图。")
    if type(steps) is not int or not 0 <= steps <= 4:
        raise Problem(400, "步数应为自动（0）或 1 至 4 的整数。")
    if not isinstance(refs, list) or not 1 <= len(refs) <= 3:
        raise Problem(400, "请选择一至三幅参考画。")
    try:
        check_png(data.get("image"))
        if style == "custom":
            for ref in refs:
                check_png(ref)
        elif any(type(i) is not int or i not in range(3) for i in refs) or len(set(refs)) != len(refs):
            raise Problem(400, "内置参考画编号须在 0 到 2 之间且不可重复。")
    except ValueError:
        raise Problem(400, "图片须为边长不超过 1024 像素的正方形 PNG。") from None
    out = dict(image=data["image"], style=style, refs=refs, steps=steps)
    if "ortho_alpha" in data:
        a = data["ortho_alpha"]
        if isinstance(a, bool) or not isinstance(a, (int, float)) or not math.isfinite(a) or not 0.0 <= float(a) <= 1.0:
            raise Problem(400, "风格强度 α 须在 0.0 至 1.0 之间。")
        out["ortho_alpha"] = round(float(a), 4)
    if "protection_scale" in data:
        ps = data["protection_scale"]
        if isinstance(ps, bool) or not isinstance(ps, (int, float)) or not math.isfinite(ps) or not 0.0 <= float(ps) <= 2.0:
            raise Problem(400, "轮廓保护倍率须在 0.0 至 2.0 之间。")
        out["protection_scale"] = round(float(ps), 4)
    if "mask_gamma" in data:
        mg = data["mask_gamma"]
        if isinstance(mg, bool) or not isinstance(mg, (int, float)) or not math.isfinite(mg) or not 0.5 <= float(mg) <= 3.0:
            raise Problem(400, "掩码锐化指数 γ 须在 0.5 至 3.0 之间。")
        out["mask_gamma"] = round(float(mg), 4)
    return out


class Session:
    def __init__(self, command):
        self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.ready = threading.Event()
        self.results = queue.Queue()
        self.pending = False
        self.error = None


class Worker:
    def __init__(self, command=None, timeout=420):
        self.command, self.timeout = command, timeout
        self.lock = threading.RLock()
        self.busy = threading.Lock()
        self.session = None
        self.info = IDLE

    def status(self):
        with self.lock:
            return self.info.copy()

    def start(self):
        with self.lock:
            if self.session is not None:
                return self.session
            try:
                s = Session(ssh_command() if self.command is None else self.command)
            except Problem as exc:
                self.info = dict(state="error", stage="配置未完成", message=str(exc))
                raise
            except OSError:
                self.info = dict(state="error", stage="启动失败", message="无法启动 SSH，请检查本机 OpenSSH。")
                raise Problem(503, self.info["message"]) from None
            self.session = s
            self.info = dict(state="starting", stage="正在连接 GPU，首次加载可能需要 3 至 5 分钟")
            s.timer = threading.Timer(self.timeout, self._timeout, (s,))
            s.timer.daemon = True
            s.timer.start()
            threading.Thread(target=self._listen, args=(s,), daemon=True).start()
            return s

    def _end(self, s, error=None):
        with self.lock:
            if self.session is not s:
                return
            s.timer.cancel()
            self.session = None
            self.info = IDLE if error is None else dict(state="error", stage="连接已停止", message=str(error))
            s.error = error
            s.ready.set()
            s.results.put(None)
            if s.proc.poll() is None:
                s.proc.kill()
            s.proc.wait()

    def close(self):
        with self.lock:
            if self.session:
                self._end(self.session)

    def _timeout(self, s):
        with self.lock:
            if not s.ready.is_set():
                self._end(s, Problem(504, "模型加载超时，请稍后重试。"))

    def _receive(self, s, event):
        with self.lock:
            if self.session is not s:
                return
            if "error" in event:
                message = short_text(event["error"], "GPU 处理失败，请重新尝试。")
                if not s.ready.is_set():
                    self._end(s, Problem(503, message))
                    return
                result = Problem(502, message)
            elif "image" in event:
                result = {key: event[key] for key in ("image", "params", "mask")}
            else:
                state = event["state"]
                if state not in ("starting", "ready", "running"):
                    raise ValueError
                self.info = dict(state=state, stage=short_text(event.get("stage"), "模型正在准备"))
                if state == "ready":
                    s.timer.cancel()
                    s.ready.set()
                return
            if not s.pending:
                raise ValueError
            s.pending = False
            self.info = dict(state="ready", stage="模型已就绪")
            s.results.put(result)

    def _listen(self, s):
        try:
            while True:
                raw = s.proc.stdout.readline(LIMIT + 1)
                if not raw or len(raw) > LIMIT:
                    break
                self._receive(s, json.loads(raw.decode("utf-8")))
                del raw
        except (OSError, KeyError, TypeError, ValueError, RecursionError):
            pass
        finally:
            with self.lock:
                failed = s.pending or not s.ready.is_set()
                self._end(s, Problem(503, "GPU 连接中断，请检查 SSH 连接后重试。") if failed else None)
            s.proc.stdout.close()
            s.proc.stdin.close()

    def _write(self, s, payload):
        try:
            s.proc.stdin.write(payload)
            s.proc.stdin.flush()
        except (ValueError, OSError):
            self._end(s, Problem(503, "GPU 连接中断，请重试。"))

    def transfer(self, data):
        if not self.busy.acquire(blocking=False):
            raise Problem(409, "已有图片正在处理，请在完成后重试。")
        try:
            payload = (json.dumps(data, ensure_ascii=False) + "\n").encode("utf-8")
            for attempt in range(2):
                s = self.start()
                if not s.ready.wait(self.timeout + 1):
                    self._timeout(s)
                with self.lock:
                    if self.session is not s:
                        raise s.error or Problem(503, "连接已关闭，请重试。")
                    self.info = dict(state="running", stage="正在生成图片")
                    s.pending = True
                # Use a separate writer so a blocked pipe is covered by the deadline.
                threading.Thread(target=self._write, args=(s, payload), daemon=True).start()
                try:
                    result = s.results.get(timeout=self.timeout)
                except queue.Empty:
                    error = Problem(504, "图片处理超时，连接已重置，请重试。")
                    self._end(s, error)
                    raise error from None
                if isinstance(result, Problem):
                    raise result
                if result is not None:
                    return result
                if attempt or not s.error:
                    raise s.error or Problem(503, "连接已关闭。")
        finally:
            self.busy.release()


def short_text(value, fallback):
    if not isinstance(value, str) or not value or len(value) > 200 or "base64" in value:
        return fallback
    return value


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # No request logs or image history.

    def setup(self):
        self.request.settimeout(30)
        super().setup()

    def end_headers(self):
        self.send_header("X-SCFlow-Gateway", SERVICE)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        super().end_headers()

    def reply(self, status, body, mime="application/json; charset=utf-8"):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def handle_route(self):
        port = self.server.server_port
        host = self.headers.get("Host")
        origins = self.headers.get_all("Origin", [])
        if (len(self.headers.get_all("Host", [])) != 1 or host not in (f"127.0.0.1:{port}", f"localhost:{port}")
                or (origins and origins != ["http://" + host])):
            raise Problem(403, "仅允许本机工作台同源访问。")
        path = unquote(self.path.partition("?")[0])
        worker = self.server.worker
        if self.command == "POST":
            if path not in ("/api/warmup", "/api/transfer"):
                raise Problem(404, "接口不存在。")
            if self.headers.get_all("X-SCFlow") != ["1"]:
                raise Problem(403, "缺少工作台请求标识。")
            if self.headers.get_content_type() != "application/json":
                raise Problem(415, "请发送 JSON 数据。")
            lengths = self.headers.get_all("Content-Length", [])
            if self.headers.get("Transfer-Encoding") or len(lengths) != 1 or not lengths[0].isdigit():
                raise Problem(400, "请求长度无效。")
            size = int(lengths[0])
            if size > LIMIT:
                raise Problem(413, "单次请求不得超过 20 MiB，请缩小后重试。")
            body = self.rfile.read(size)
            if len(body) != size:
                raise ValueError
            data = json.loads(body.decode("utf-8"))
            del body
            if not isinstance(data, dict):
                raise ValueError
            if path == "/api/warmup":
                if data:
                    raise ValueError
                worker.start()
                return self.reply(202, worker.status())
            return self.reply(200, worker.transfer(validated(data)))
        if path == "/api/status":
            return self.reply(200, worker.status())
        name = "index.html" if path == "/" else path[1:]
        if not path.startswith("/") or not (name in STATIC or re.fullmatch(
                r"media/[\w-]+\.js|(?:campus|samples)/[\w-]+\.(?:jpg|png)", name)):
            raise Problem(404, "资源不存在。")
        target = (self.server.root / name).resolve()
        if not target.is_relative_to(self.server.root) or not target.is_file():
            raise Problem(404, "资源不存在。")
        return self.reply(200, target.read_bytes(), MIME[target.suffix])

    def do_GET(self):
        try:
            try:
                self.handle_route()
            except Problem as exc:
                self.reply(exc.code, {"error": str(exc)})
            except (ValueError, RecursionError):
                self.reply(400, {"error": "请求数据无效。"})
            except TimeoutError:
                self.reply(408, {"error": "读取请求超时。"})
        except OSError:
            self.close_connection = True

    do_HEAD = do_POST = do_GET


class LoopbackServer(ThreadingHTTPServer):
    # SO_REUSEADDR on Windows can accidentally take over an unrelated listener.
    allow_reuse_address = False
    allow_reuse_port = False

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def make_server(root, port, worker):
    server = LoopbackServer(("127.0.0.1", port), Handler)
    server.root = Path(root).resolve()
    server.worker = worker
    return server


def existing_studio(port):
    conn = HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        conn.request("GET", "/api/status")
        resp = conn.getresponse()
        if (resp.status != 200 or resp.getheader("X-SCFlow-Gateway") != SERVICE
                or resp.headers.get_content_type() != "application/json"):
            return False
        data = json.loads(resp.read(4096))
        return (isinstance(data, dict) and isinstance(data.get("stage"), str)
                and data.get("state") in ("idle", "starting", "running", "ready", "error"))
    except (OSError, HTTPException, ValueError, RecursionError):
        return False
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    missing = sorted(name for name in STATIC if not (args.root / name).is_file())
    if missing:
        parser.error("工作台缺少 " + "、".join(missing) +
                     "。请用 --root 指向完整解压的工作台目录，或按 web/README.md 准备实验数据后运行 "
                     "python web/build.py --out runs/studio，再用 --root runs/studio 启动。")
    worker = Worker()
    try:
        server = make_server(args.root, args.port, worker)
    except OSError:
        if args.open and existing_studio(args.port):
            webbrowser.open(f"http://127.0.0.1:{args.port}/")
            return
        parser.error(f"本机端口 {args.port} 不可用，请使用 --port 指定其他空闲端口。")
    with server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print("SCFlow " + url, flush=True)
        try:
            if args.open:
                webbrowser.open(url)
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            worker.close()


if __name__ == "__main__":
    main()
