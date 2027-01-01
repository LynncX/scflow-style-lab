"""Use a local Python fixture, without invoking SSH."""
import base64
from contextlib import redirect_stderr
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import StringIO
import json
import os
from pathlib import Path
import socket
import struct
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import zlib

if __package__:
    from . import build, serve
else:
    import build
    import serve


def png(width=1, height=1):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    raw = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(bytes((3 * width + 1) * height))) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


PAYLOAD = dict(image=png(), style="Art_Nouveau", refs=[0, 1, 2], steps=0)
HEADERS = {"Content-Type": "application/json; charset=utf-8", "X-SCFlow": "1"}
FAKE = r"""
import sys, os, json, time
from pathlib import Path
def send(**data): print(json.dumps(data,ensure_ascii=False),flush=True)
sys.stderr.write("diagnostics must not be relayed\n")
send(state="starting",stage="载入中")
mode=sys.argv[1]
if mode=="fail":
    send(error="服务无法启动")
    sys.exit(1)
if mode=="hang": time.sleep(15)
time.sleep(.1)
send(state="ready",stage="已就绪")
for line in sys.stdin:
    row=json.loads(line)
    send(state="running",stage="迁移中")
    if mode=="drop" and not Path(sys.argv[2]).exists():
        Path(sys.argv[2]).touch()
        sys.exit(1)
    if row["steps"]==1: time.sleep(.4)
    if row["steps"]==2: time.sleep(12)
    if row["steps"]==3: send(error="参考图无效")
    else: send(image=row["image"], params=dict(keys=sorted(row),pid=os.getpid()), mask="AA==")
    if mode=="idle": sys.exit()
"""


class GatewayTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in serve.STATIC:
            (self.root / name).write_text("studio")
        (self.root / "serve.py").write_text("private")
        (self.root / "media").mkdir()
        (self.root / "media" / "02_Cubism_j1.js").write_text("asset")

    def start(self, mode="ok", timeout=5):
        command = [sys.executable, "-I", "-B", "-X", "utf8", "-u", "-c", FAKE, mode, str(self.root / "once")]
        self.worker = serve.Worker(command=command, timeout=timeout)
        self.addCleanup(self.worker.close)
        server = serve.make_server(self.root, 0, self.worker)
        self.assertEqual(server.server_address[0], "127.0.0.1")
        self.port = server.server_port
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, args=(.03,), daemon=True).start()

    def request(self, path="/api/status", payload=None, headers=None):
        conn = HTTPConnection("127.0.0.1", self.port, timeout=8)
        try:
            method = "GET" if payload is None else "POST"
            body = None if payload is None else json.dumps(payload).encode("utf-8")
            conn.request(method, path, body=body, headers=headers if headers is not None else HEADERS)
            resp = conn.getresponse()
            self.assertIsNone(resp.getheader("Access-Control-Allow-Origin"))
            self.assertIn("no-store", resp.getheader("Cache-Control", ""))
            data = resp.read()
            return resp.status, json.loads(data) if resp.getheader("Content-Type", "").startswith("application/json") else data
        finally:
            conn.close()

    def transfer(self, **changes):
        return self.request("/api/transfer", dict(PAYLOAD, **changes))

    def wait_state(self, name):
        limit = time.monotonic() + 4
        while time.monotonic() < limit:
            status = self.request()[1]
            if status["state"] == name:
                return status
            time.sleep(.02)
        self.fail(status)

    def test_ssh_uses_explicit_worker_directory(self):
        with patch.dict(os.environ, SCFLOW_SSH_HOST="gpu-1.lab", SCFLOW_REMOTE_DIR="/srv/scflow demo/live"):
            command = serve.ssh_command()
        self.assertIn("StrictHostKeyChecking=yes", command)
        self.assertIn("BatchMode=yes", command)
        self.assertEqual(command[-2:], ["gpu-1.lab", "cd '/srv/scflow demo/live' && bash worker.sh"])

    def test_bad_or_absent_ssh_configuration_never_launches_a_process(self):
        for host, directory in [("", ""), ("-oProxyCommand=x", "/srv/live"), ("a b", "/srv/live"),
                                ("gpu", ""), ("gpu", "../live"), ("gpu", "/srv/../live"),
                                ("gpu", "/srv/live; exit"), ("gpu", "/srv/live\n")]:
            with self.subTest(host=host, directory=directory), patch.object(serve, "Session") as session, \
                    patch.dict(os.environ, SCFLOW_SSH_HOST=host, SCFLOW_REMOTE_DIR=directory):
                worker = serve.Worker()
                with self.assertRaisesRegex(serve.Problem, "SCFLOW_") as failed:
                    worker.start()
                self.assertEqual(failed.exception.code, 503)
                self.assertEqual(worker.status()["state"], "error")
                session.assert_not_called()

    def test_unbuilt_root_gives_build_instructions_before_listening(self):
        args = ["serve.py", "--root", str(self.root / "media")]
        (self.root / "media" / "index.html").write_text("studio")
        with patch.object(sys, "argv", args), patch.object(serve, "make_server") as server, \
                redirect_stderr(StringIO()) as messages, self.assertRaises(SystemExit):
            serve.main()
        self.assertIn("data.js", messages.getvalue())
        self.assertIn("web/build.py", messages.getvalue())
        server.assert_not_called()

    def test_missing_archive_stops_before_writing_output(self):
        out = self.root / "new"
        with patch.object(sys, "argv", ["build.py", "--out", str(out)]), \
                patch.object(build, "GRID", self.root / "missing-grid"), \
                redirect_stderr(StringIO()) as messages, self.assertRaises(SystemExit):
            build.main()
        self.assertIn("missing-grid", messages.getvalue())
        self.assertIn("web/README.md", messages.getvalue())
        self.assertFalse(out.exists())

    def test_lazy_warmup_and_persistent_worker(self):
        self.start()
        self.assertEqual(self.request()[1]["state"], "idle")
        self.assertIn(self.request("/api/warmup", {})[0], (200, 202))
        self.wait_state("ready")
        code, first = self.transfer(filename="private.png", ignored="extra")
        self.assertEqual(code, 200)
        self.assertEqual(set(first), {"params", "image", "mask"})
        self.assertEqual(first["params"]["keys"], ["image", "refs", "steps", "style"])
        other = self.transfer(style="custom", refs=[png()], steps=4)[1]
        self.assertEqual(other["params"]["pid"], first["params"]["pid"])
        self.assertEqual(self.transfer(steps=3)[1], {"error": "参考图无效"})
        self.assertEqual(self.transfer()[0], 200)
        self.worker.close()
        self.assertEqual(self.request()[1]["state"], "idle")

    def test_origin_host_and_static_allowlist(self):
        self.start()
        for path in ("/", "/live.js", "/media/02_Cubism_j1.js"):
            self.assertEqual(self.request(path)[0], 200)
        for path in ("/serve.py", "/media/", "/%2e%2e/serve.py", "/media/../live.js", "/media%5c..%5cserve.py"):
            self.assertEqual(self.request(path)[0], 404)
        for extra in ({"Host": "other.local"}, {"Origin": "null"}, {"Origin": "https://evil.example"}):
            self.assertEqual(self.request(headers=extra)[0], 403)
        for headers in ({}, {"Content-Type": "application/json"}, {"X-SCFlow": "1"},
                        dict(HEADERS, Origin="http://elsewhere")):
            self.assertGreaterEqual(self.request("/api/warmup", {}, headers)[0], 400)
        self.assertEqual(self.request()[1]["state"], "idle")

    def test_invalid_uploads_do_not_launch_process(self):
        self.start()
        for change in [dict(image="file://test"), dict(image=png(2, 1)), dict(image=png(1025, 1025)),
                       dict(style="unknown"), dict(refs=[0, 0]), dict(refs=[]), dict(refs=[-1]),
                       dict(refs=[True]), dict(steps=True), dict(steps=5), dict(steps=-1),
                       dict(style="custom", refs=[0]), dict(style="custom", refs=[png()] * 4)]:
            self.assertEqual(self.transfer(**change)[0], 400, change)
        self.assertEqual(self.request()[1]["state"], "idle")

    def test_cold_request_serialization(self):
        self.start()
        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(self.transfer, steps=1)
            self.wait_state("running")
            self.assertEqual(self.transfer()[0], 409)
            self.assertEqual(first.result()[0], 200)

    def test_disconnect_restarts_once(self):
        self.start("drop")
        self.assertEqual(self.transfer()[0], 200)

    def test_startup_failure_relays_safe_message(self):
        self.start("fail")
        self.assertEqual(self.transfer(), (503, {"error": "服务无法启动"}))
        self.wait_state("error")

    def test_idle_exit_returns_idle(self):
        self.start("idle")
        self.assertEqual(self.transfer()[0], 200)
        self.wait_state("idle")

    def test_timeout_cleans_session(self):
        self.start(timeout=1.5)
        self.assertEqual(self.transfer(steps=2)[0], 504)
        self.assertEqual(self.transfer()[0], 200)

    def test_warmup_timeout(self):
        self.start("hang", timeout=.6)
        self.request("/api/warmup", {})
        self.assertIn("超时", self.wait_state("error")["message"])

    def test_second_launch_only_opens_existing_scflow_gateway(self):
        self.start()
        args = ["serve.py", "--open", "--port", str(self.port), "--root", str(self.root)]
        with patch.object(sys, "argv", args), patch.object(serve.webbrowser, "open") as browser, \
                patch.object(serve.ThreadingHTTPServer, "serve_forever", side_effect=AssertionError("不应重复监听")):
            try:
                serve.main()
            except OSError as exc:
                self.fail(f"已有工作台时应复用端口 {exc}")
            browser.assert_called_once_with(f"http://127.0.0.1:{self.port}/")
        self.assertEqual(self.request()[1]["state"], "idle")

    def test_other_local_service_is_not_opened_even_with_valid_status(self):
        class Other(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(dict(state="idle", stage="OK")).encode())

        server = HTTPServer(("127.0.0.1", 0), Other)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, args=(.03,), daemon=True).start()
        args = ["serve.py", "--open", "--port", str(server.server_port), "--root", str(self.root)]
        with patch.object(sys, "argv", args), patch.object(serve.webbrowser, "open") as browser, \
                patch.object(serve.ThreadingHTTPServer, "serve_forever", side_effect=AssertionError("不应覆盖其他服务")):
            try:
                with redirect_stderr(StringIO()) as messages, self.assertRaises(SystemExit) as stopped:
                    serve.main()
            except OSError as exc:
                self.fail(f"应清楚提示用户端口被其他应用占用 {exc}")
            self.assertNotEqual(stopped.exception.code, 0)
            self.assertIn(str(server.server_port), messages.getvalue())
            browser.assert_not_called()

    def test_limits_each_encoded_image_to_five_mib(self):
        self.start()
        old = base64.b64decode(png().split(",")[1])
        padding = b"tEXt" + b"x" * (4 * 1024 * 1024)
        chunk = struct.pack(">I", len(padding) - 4) + padding + struct.pack(">I", zlib.crc32(padding))
        image = "data:image/png;base64," + base64.b64encode(old[:33] + chunk + old[33:]).decode("ascii")
        self.assertEqual(self.transfer(image=image)[0], 400)
        self.assertEqual(self.transfer(style="custom", refs=[image])[0], 400)
        self.assertEqual(self.request()[1]["state"], "idle")

    def test_limits_whole_request_to_twenty_mib(self):
        self.start()
        conn = HTTPConnection("127.0.0.1", self.port, timeout=3)
        self.addCleanup(conn.close)
        headers = dict(HEADERS, **{"Content-Length": str(20 * 1024 * 1024 + 1)})
        conn.request("POST", "/api/warmup", body=b"{}", headers=headers)
        conn.sock.shutdown(socket.SHUT_WR)
        with conn.getresponse() as response:
            self.assertEqual(response.status, 413)
        self.assertEqual(self.request()[1]["state"], "idle")

    def test_accepts_and_validates_live_slider_params(self):
        self.start()
        ok = serve.validated(dict(image=png(), style="Cubism", refs=[0, 1, 2], steps=0,
                                  ortho_alpha=0.65, protection_scale=1.2, mask_gamma=1.5))
        self.assertEqual(ok["ortho_alpha"], 0.65)
        self.assertEqual(ok["protection_scale"], 1.2)
        self.assertEqual(ok["mask_gamma"], 1.5)
        for bad in (dict(ortho_alpha=1.5), dict(ortho_alpha=True), dict(protection_scale=-0.1),
                    dict(protection_scale=2.5), dict(mask_gamma=0.2), dict(mask_gamma=3.5), dict(mask_gamma=False)):
            self.assertEqual(self.transfer(**bad)[0], 400)


if __name__ == "__main__":
    unittest.main()
