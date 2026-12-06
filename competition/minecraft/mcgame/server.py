"""HTTP JSON transport for the game service.

    python -m mcgame.server --backend fake --port 8765

Endpoints (all POST bodies and replies are JSON):
    GET  /v1/health                      {"ok": true, "backend": name}
    GET  /v1/tools                       the tool schemas
    POST /v1/reset  {"episodes": [...]}  see GameService.reset
    POST /v1/step   {"steps": [...]}     see GameService.step
    POST /v1/score  {"episode_ids": [...]}
    POST /v1/close  {"episode_ids": [...]}
A bad request gets 400, an unknown episode 404 and a backend fault 500, each with {"error": message}.
"""

import argparse
import json
import logging
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from mcgame.backend import build_backend
from mcgame.backends import register_builtin_backends
from mcgame.service import EpisodeError, GameService

logger = logging.getLogger(__name__)


def build_handler(service: GameService) -> type[BaseHTTPRequestHandler]:
    posts = {
        "/v1/reset": lambda body: service.reset(body["episodes"]),
        "/v1/step": lambda body: service.step(body["steps"]),
        "/v1/score": lambda body: service.score(body["episode_ids"]),
        "/v1/close": lambda body: service.close(body["episode_ids"]),
    }

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:
            if self.path == "/v1/health":
                self._send(HTTPStatus.OK, {"ok": True, "backend": service.backend.name})
            elif self.path == "/v1/tools":
                self._send(HTTPStatus.OK, service.tools())
            else:
                self._send(HTTPStatus.NOT_FOUND, {"error": f"no route GET {self.path}"})

        def do_POST(self) -> None:
            route = posts.get(self.path)
            if route is None:
                self._send(HTTPStatus.NOT_FOUND, {"error": f"no route POST {self.path}"})
                return
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                self._send(HTTPStatus.OK, route(body))
            except EpisodeError as error:
                self._send(HTTPStatus.NOT_FOUND, {"error": error.args[0]})
            except (KeyError, TypeError, ValueError) as error:
                self._send(HTTPStatus.BAD_REQUEST, {"error": f"{type(error).__name__}: {error}"})
            except (
                Exception
            ) as error:  # a backend fault: answer it, so the caller sees why instead of a dropped socket
                logger.exception("%s failed", self.path)
                self._send(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(error).__name__}: {error}"})

        def log_message(self, format: str, *args) -> None:  # noqa: A002 - BaseHTTPRequestHandler's signature
            logger.debug(format, *args)

        def _send(self, status: HTTPStatus, payload: object) -> None:
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return Handler


def build_server(service: GameService, host: str, port: int) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), build_handler(service))


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the Minecraft game contract over HTTP.")
    parser.add_argument("--backend", default="fake")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--option",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="backend option, repeatable; values are read as JSON when they parse",
    )
    args = parser.parse_args()
    options = {}
    for item in args.option:
        key, _, raw = item.partition("=")
        try:
            options[key] = json.loads(raw)
        except json.JSONDecodeError:
            options[key] = raw
    logging.basicConfig(level=logging.INFO)
    register_builtin_backends()
    server = build_server(GameService(build_backend(args.backend, **options)), args.host, args.port)
    logger.info("serving backend %s on http://%s:%d", args.backend, args.host, args.port)
    server.serve_forever()


if __name__ == "__main__":
    main()
