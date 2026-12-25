"""Localhost demo UI for SSR-tok retrieval (seminar video)."""

from __future__ import annotations

import argparse
import json
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Experiments.demo.service import DemoRetrieval  # noqa: E402

STATIC_DIR = REPO_ROOT / "Experiments" / "demo" / "static"
SERVICE: DemoRetrieval | None = None


class DemoHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(STATIC_DIR), **kwargs)

    def log_message(self, format: str, *args) -> None:  # noqa: A003
        sys.stderr.write("%s - - [%s] %s\n" % (self.address_string(), self.log_date_time_string(), format % args))

    def end_headers(self) -> None:
        if not urlparse(self.path).path.startswith("/api/"):
            self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self.path = "/index.html"
            return super().do_GET()
        if parsed.path == "/api/health":
            assert SERVICE is not None
            return self._send_json(200, {"ok": True, "device": SERVICE.device})
        if parsed.path == "/api/datasets":
            assert SERVICE is not None
            return self._send_json(200, {"datasets": SERVICE.list_datasets()})
        if parsed.path == "/api/search":
            assert SERVICE is not None
            qs = parse_qs(parsed.query)
            slug = (qs.get("dataset") or ["scifact"])[0]
            qid = (qs.get("qid") or [None])[0]
            text = (qs.get("q") or [None])[0]
            top_k = int((qs.get("top_k") or ["10"])[0])
            try:
                result = SERVICE.search(slug, qid=qid, text=text, top_k=top_k)
            except (ValueError, FileNotFoundError) as exc:
                return self._send_json(400, {"error": str(exc)})
            return self._send_json(200, result)
        return super().do_GET()

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path != "/api/search":
            self.send_error(404)
            return
        assert SERVICE is not None
        body = self._read_json_body()
        slug = body.get("dataset", "scifact")
        try:
            result = SERVICE.search(
                slug,
                qid=body.get("qid"),
                text=body.get("query") or body.get("text"),
                top_k=int(body.get("top_k", 10)),
            )
        except (ValueError, FileNotFoundError) as exc:
            return self._send_json(400, {"error": str(exc)})
        return self._send_json(200, result)


def main() -> None:
    parser = argparse.ArgumentParser(description="SSR-tok localhost retrieval demo")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", default="cpu", help="cpu or cuda:0 for custom query encoding")
    parser.add_argument("--bundle", type=Path, default=None)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--model-cache", type=Path, default=None)
    args = parser.parse_args()

    from Experiments.demo.service import DEFAULT_BUNDLE, DEFAULT_DATA, DEFAULT_MODEL_CACHE

    global SERVICE
    SERVICE = DemoRetrieval(
        bundle_root=args.bundle or DEFAULT_BUNDLE,
        data_root=args.data or DEFAULT_DATA,
        model_cache=args.model_cache or DEFAULT_MODEL_CACHE,
        device=args.device,
    )

    default_ds = SERVICE.catalog.get("default_dataset", "scifact")
    print(f"Warming {default_ds} bundle (postings + corpus text)…", flush=True)
    SERVICE._ensure_dataset(default_ds)
    url = f"http://{args.host}:{args.port}/"
    print(f"SSR-tok demo ready at {url}", flush=True)
    print("Use sample chips for instant results; first custom query loads the model on CPU.", flush=True)
    server = ThreadingHTTPServer((args.host, args.port), DemoHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()