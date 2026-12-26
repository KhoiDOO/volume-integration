#!/usr/bin/env python3
"""Zero-copy local HTTP server for side-by-side rendered-image comparison."""

import argparse
import json
import mimetypes
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple
from urllib.parse import unquote, urlparse

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from viewer.data import load_scene_manifest  # noqa: E402

INDEX_HTML_PATH = Path(__file__).resolve().parent / "index.html"


def make_handler(manifest: Dict[str, Any], path_index: Dict[str, Any]):
    manifest_bytes = json.dumps(manifest).encode("utf-8")
    html_bytes = INDEX_HTML_PATH.read_bytes()

    class ViewerHandler(BaseHTTPRequestHandler):
        def _send_bytes(self, body: bytes, content_type: str, status: int = HTTPStatus.OK) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, path: Optional[Path]) -> None:
            if path is None or not path.is_file():
                self._send_bytes(b"Not found", "text/plain; charset=utf-8", HTTPStatus.NOT_FOUND)
                return
            ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
            self._send_bytes(path.read_bytes(), ctype)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            raw_path = unquote(parsed.path)
            if raw_path in ("/", "/index.html"):
                self._send_bytes(html_bytes, "text/html; charset=utf-8")
                return
            if raw_path == "/api/manifest":
                self._send_bytes(manifest_bytes, "application/json; charset=utf-8")
                return
            parts = [p for p in raw_path.split("/") if p]
            if len(parts) == 3 and parts[0] == "img" and parts[1] == "gt":
                frame = parts[2]
                self._send_file(path_index["gt"].get(frame))
                return
            if len(parts) == 5 and parts[0] == "img" and parts[1] == "run":
                _, _, run_hash, kind, frame = parts
                if kind not in ("color", "mask"):
                    self._send_bytes(b"Invalid kind", "text/plain; charset=utf-8", HTTPStatus.NOT_FOUND)
                    return
                run_entry = path_index["runs"].get(run_hash)
                if not run_entry:
                    self._send_bytes(b"Unknown run", "text/plain; charset=utf-8", HTTPStatus.NOT_FOUND)
                    return
                self._send_file(run_entry.get(kind, {}).get(frame))
                return
            self._send_bytes(b"Not found", "text/plain; charset=utf-8", HTTPStatus.NOT_FOUND)

        def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A002
            pass

    return ViewerHandler


def create_server(
    output_dir: Path, gt_color_dir: Path, host: str = "127.0.0.1", port: int = 8080
) -> Tuple[ThreadingHTTPServer, Dict[str, Any]]:
    manifest, path_index = load_scene_manifest(output_dir, gt_color_dir)
    server = ThreadingHTTPServer((host, int(port)), make_handler(manifest, path_index))
    return server, manifest


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Serve side-by-side GT vs rendered-view comparison UI (zero-copy)."
    )
    parser.add_argument("--output-dir", required=True, type=Path, help="Scene dir or single run dir.")
    parser.add_argument("--gt-color-dir", required=True, type=Path, help="Ground-truth RGB image folder.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1).")
    parser.add_argument("--port", default=8080, type=int, help="Bind port (default 8080).")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    server, manifest = create_server(args.output_dir, args.gt_color_dir, host=args.host, port=args.port)
    host, port = server.server_address[:2]
    print(f"Viewer running at http://{host}:{port}")
    print(f"Scene: {manifest['scene']} | runs: {len(manifest['runs'])} | frames: {len(manifest['frames'])}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping viewer.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
