"""An in-memory Endee v2 server, so tests can run the real SDK without a token.

It implements only the routes and wire format this project uses, with exact scoring.
"""

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import msgpack


class FakeEndee(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, bm25_status: int = 200) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.bm25_status = bm25_status
        self.search_status = 200
        self.search_requests = 0
        self.collections: dict[str, dict[str, Any]] = {}

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/api/v2"


@contextmanager
def fake_endee(bm25_status: int = 200) -> Iterator[FakeEndee]:
    server = FakeEndee(bm25_status)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}).start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


class _Handler(BaseHTTPRequestHandler):
    server: FakeEndee

    def log_message(self, *args: object) -> None:
        pass

    def _reply(self, status: int, body: bytes | dict[str, Any]) -> None:
        payload = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _body(self) -> bytes:
        return self.rfile.read(int(self.headers.get("Content-Length", 0)))

    def _collection(self) -> dict[str, Any] | None:
        name = self.path.removeprefix("/api/v2/collection/").split("/")[0]
        found = self.server.collections.get(name)
        if found is None:
            self._reply(404, {"error": "collection not found"})
        return found

    def do_GET(self) -> None:
        if collection := self._collection():
            self._reply(200, {"name": collection["name"], "fields": collection["fields"]})

    def do_DELETE(self) -> None:
        if collection := self._collection():
            del self.server.collections[collection["name"]]
            self._reply(200, {"message": "Collection deleted"})

    def do_POST(self) -> None:
        body = self._body()
        if self.path == "/api/v2/collection":
            self._create(json.loads(body))
        elif collection := self._collection():
            if self.path.endswith("/objects"):
                objects = msgpack.unpackb(body, strict_map_key=False)[0]
                collection["objects"].update({o[0]: o for o in objects})
                self._reply(200, {"upserted": len(objects)})
            elif self.path.endswith("/objects/query"):
                stored = collection["objects"]
                found = [stored[i] for i in json.loads(body)["ids"] if i in stored]
                self._reply(200, msgpack.packb([found]))
            else:
                self._search(collection, json.loads(body))

    def _create(self, spec: dict[str, Any]) -> None:
        modes = {f.get("sparse_model") for f in spec["fields"]}
        if "endee_bm25" in modes and self.server.bm25_status != 200:
            self._reply(self.server.bm25_status, {"error": "BM25 is not in your plan"})
            return
        self.server.collections[spec["name"]] = {**spec, "objects": {}}
        self._reply(201, {"name": spec["name"]})

    def _search(self, collection: dict[str, Any], request: dict[str, Any]) -> None:
        self.server.search_requests += 1
        if self.server.search_status != 200:
            self._reply(self.server.search_status, {"error": "query quota exceeded"})
            return
        objects = [
            o for o in collection["objects"].values() if _matches(o, request.get("filter") or [])
        ]
        ranked = {}
        for entry in request["fields"]:
            ((name, config),) = entry.items()
            scores = [[i, _score(o, name, config["query"])] for i, o in enumerate(objects)]
            if isinstance(config["query"], dict):
                scores = [s for s in scores if s[1] > 0]
            ranked[name] = sorted(scores, key=lambda s: -s[1])[: config["limit"]]
        metadata = {i: [o[0], o[1], o[2]] for i, o in enumerate(objects)}
        self._reply(200, msgpack.packb([metadata, ranked]))


def _matches(obj: list[Any], conditions: list[dict[str, Any]]) -> bool:
    tags = json.loads(obj[2] or "{}")
    return all(tags.get(k) == op["$eq"] for c in conditions for k, op in c.items())


def _score(obj: list[Any], field: str, query: Any) -> float:
    if isinstance(query, dict):
        weights = dict(zip(*obj[4][field], strict=True))
        pairs = zip(query["indices"], query["values"], strict=True)
        return sum(weights.get(i, 0.0) * v for i, v in pairs)
    return sum(a * b for a, b in zip(obj[3][field], query, strict=True))
