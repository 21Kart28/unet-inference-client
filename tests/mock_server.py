"""A stand-in MONAI Label server for tests and for running the app without MONAI.

Run it by hand with:  python tests/mock_server.py --port 8000
"""

from __future__ import annotations

import argparse
import gzip
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

NRRD_HEADER = "NRRD0004\ntype: uint8\ndimension: 3\nsizes: 4 4 4\nspacings: 1 1 1\nencoding: raw\n\n"
PREDICTION = NRRD_HEADER.encode() + bytes([0] * 21 + [1] * 22 + [0] * 21)
IMAGE = NRRD_HEADER.encode() + bytes(range(64))
TRAIN_STATS = {"epoch": 180, "eval": {"best_metric": 0.9123, "best_metric_epoch": 150}}


class MockMonaiLabel:
    def __init__(self, models=("deepedit_seg",), cases=None, device="cuda:0", gzip_output=False, delay=0.0):
        self.models = list(models)
        self.cases = dict(cases or {"CASE_001": True, "CASE_002": False, "CASE_003": True})
        self.device = device
        self.gzip_output = gzip_output
        self.delay = delay
        self.infer_response = PREDICTION
        self.train_stats = {name: dict(TRAIN_STATS) for name in self.models}
        self.infer_calls = []
        self.url = ""
        self._server = None

    def infer(self, model: str, image: str) -> tuple[int, bytes]:
        """Status and body for one scan. Tests override this to hold a scan open or make it fail."""
        time.sleep(self.delay)
        if model not in self.models or image not in self.cases:
            return 404, b""
        return 200, self.infer_response

    def before_info(self) -> None:
        """Runs before /info/ answers. Tests override this to act like a server busy with a scan."""

    def start(self, port: int = 0, host: str = "127.0.0.1") -> str:
        mock = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                path = urlparse(self.path).path
                query = parse_qs(urlparse(self.path).query)
                if path == "/info/":
                    mock.before_info()
                    models = {name: {"type": "segmentation", "labels": {"aorta": 1}, "dimension": 3,
                                     "description": f"{name} on a DynUNet", "config": {"device": [mock.device]}}
                              for name in mock.models}
                    labeled = sum(mock.cases.values())
                    datastore = {"total": len(mock.cases), "completed": labeled,
                                 "label_tags": {"final": labeled}, "train": labeled}
                    self._json({"models": models, "train_stats": mock.train_stats, "datastore": datastore})
                elif path == "/datastore/image":
                    case = query.get("image", [""])[0]
                    if case not in mock.cases:
                        self.send_error(404)
                        return
                    self._bytes(IMAGE, f'attachment; filename="{case}.nrrd"')
                elif path == "/datastore/":
                    objects = {
                        case: {"image": {"ext": ".nrrd"},
                               "labels": {"final": {"ext": ".nrrd"}} if has_label else {}}
                        for case, has_label in mock.cases.items()
                    }
                    self._json({"objects": objects})
                else:
                    self.send_error(404)

            def do_HEAD(self):
                parsed = urlparse(self.path)
                known = parse_qs(parsed.query).get("image", [""])[0] in mock.cases
                self.send_response(200 if parsed.path == "/datastore/image" and known else 404)
                self.end_headers()

            def do_POST(self):
                parsed = urlparse(self.path)
                model = parsed.path.removeprefix("/infer/")
                image = parse_qs(parsed.query).get("image", [""])[0]
                mock.infer_calls.append((model, image))
                status, body = mock.infer(model, image)
                if status != 200:
                    self.send_error(status)
                    return
                if mock.gzip_output:
                    body = gzip.compress(body)
                self._bytes(body)

            def _bytes(self, body, disposition=None):
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(body)))
                if disposition:
                    self.send_header("Content-Disposition", disposition)
                self.end_headers()
                self.wfile.write(body)

            def _json(self, payload):
                body = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._server = ThreadingHTTPServer((host, port), Handler)
        host, port = self._server.server_address[:2]
        self.url = f"http://{host}:{port}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self.url

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Serve fake MONAI Label endpoints.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 inside a container")
    parser.add_argument("--cases", type=int, default=5, help="number of fake cases")
    parser.add_argument("--gzip", action="store_true", help="gzip the prediction, as the real server does")
    parser.add_argument("--delay", type=float, default=0.0, help="seconds each scan takes")
    parser.add_argument("--models", default="deepedit_seg",
                        help="comma-separated model names to serve, for trying the Models tab")
    args = parser.parse_args()
    cases = {f"CASE_{n:03d}": n % 3 != 0 for n in range(1, args.cases + 1)}
    mock = MockMonaiLabel(models=args.models.split(","), cases=cases, gzip_output=args.gzip, delay=args.delay)
    print(f"Mock MONAI Label server on {mock.start(args.port, args.host)}  (Ctrl+C to stop)")
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        mock.stop()
