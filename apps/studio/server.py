"""Serve the local Studio and its JSON API with the Python standard library."""
import argparse
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import traceback
from urllib.parse import parse_qs, urlsplit

import torch

from .engine import Engine, InputError

INDEX = Path(__file__).with_name("index.html")
MAX_BODY = 4 * 1024 * 1024


class StudioServer(ThreadingHTTPServer):
    def __init__(self, address, engine):
        self.engine = engine
        super().__init__(address, StudioHandler)


class StudioHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def reply(self, status, payload, mime):
        compress = len(payload) > 4096 and "gzip" in self.headers.get("Accept-Encoding", "")
        if compress:
            payload = gzip.compress(payload, compresslevel=1)
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        if compress:
            self.send_header("Content-Encoding", "gzip")
        self.end_headers()
        try:
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass  # A browser may leave while an inference request finishes.

    def json_reply(self, status, result):
        self.reply(status, json.dumps(result, ensure_ascii=False, allow_nan=False,
                                      separators=(",", ":")).encode(), "application/json; charset=utf-8")

    def do_GET(self):
        self.handle_route("GET")

    def do_POST(self):
        self.handle_route("POST")

    def read_json(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY:
                raise ValueError
            data = json.loads(self.rfile.read(length))
        except (ValueError, UnicodeError):
            self.close_connection = True
            raise InputError("请发送有效的 JSON 请求") from None
        if not isinstance(data, dict):
            raise InputError("请求必须是 JSON 对象")
        return data

    def handle_route(self, method):
        engine = self.server.engine
        url = urlsplit(self.path)
        try:
            if method == "GET" and url.path == "/":
                self.reply(200, INDEX.read_bytes(), "text/html; charset=utf-8")
                return
            if method == "GET" and url.path == "/api/health":
                result = engine.health()
            elif method == "GET" and url.path == "/api/catalog":
                result = engine.catalog()
            elif method == "GET" and url.path == "/api/models":
                result = engine.models()
            elif method == "GET" and url.path == "/api/scene":
                query = parse_qs(url.query)
                split, env = (query.get(key, [None])[0] for key in ("split", "env"))
                result = engine.scene(split, env).payload()
                result.update(split=split, env=env)
            elif method == "POST" and url.path in POST_ROUTES:
                result = POST_ROUTES[url.path](engine, self.read_json())
            else:
                self.close_connection = True
                self.json_reply(404, {"error": "接口不存在"})
                return
            self.json_reply(200, result)
        except InputError as error:
            self.json_reply(400, {"error": str(error), **error.details})
        except Exception:
            traceback.print_exc()
            self.json_reply(500, {"error": "服务处理失败，请查看服务器日志"})


POST_ROUTES = {
    "/api/uav_mask": Engine.uav_mask,
    "/api/random_pose": Engine.random_pose,
    "/api/generate": Engine.generate,
    "/api/model": Engine.activate,
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8788)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    engine = Engine(args.device)
    with StudioServer((args.host, args.port), engine) as server:
        print(f"正在预热 {engine.default_model} · {args.device}", flush=True)
        engine.warmup()
        print(f"Path MeanFlow Studio · http://{args.host}:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
