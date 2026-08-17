"""Local browser UI for searching a ContextCoder FAISS index.

Run from the repository root:

    PYTHONPATH=. python -m contextcoder.webapp --repo-root data/requests

The server deliberately exposes only the indexed repository's source files and
only through search results.  It is intended for local development, not for
deployment on an untrusted network.
"""

from __future__ import annotations

import argparse
import ast
import json
import mimetypes
import os
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

from contextcoder.embeddings import EmbeddingConfig, FaissIndexBuilder, SentenceTransformerBackend
from contextcoder.generator import GeneratorBackend, NullGeneratorBackend, load_generator_backend


STATIC_DIR = Path(__file__).with_name("static")
LOGO_CANDIDATES = (
    STATIC_DIR.parent.parent / "IIITLogo.png",
    STATIC_DIR.parent.parent / "IIITLogo.jpg",
    STATIC_DIR.parent.parent / "IIITLogo0.png",
)
CHANGE_WORDS = ("add", "change", "fix", "implement", "modify", "refactor", "remove", "replace", "update")

# Sentinel prefixes `source_snippet` returns when it could not read the real
# declaration. Generation is skipped in these cases rather than asking a
# backend to invent replacement code for a snippet nobody actually saw.
_UNAVAILABLE_SNIPPET_PREFIXES = (
    "Source is unavailable",
    "Source is not UTF-8",
    "Could not locate this declaration",
)

MAX_RELATED_APIS_IN_PROMPT = 5

REPLACEMENT_PROMPT_TEMPLATE = (
    "You are an expert Python developer editing an existing open-source file.\n"
    "Rewrite ONLY the function/class below to satisfy the requested change.\n"
    "Keep the same name and signature unless the request requires changing them.\n"
    "Output only the replacement Python code for this declaration -- no explanation, "
    "no markdown code fences.\n\n"
    "Requested change:\n{query}\n\n"
    "Target file: {file_path}\n"
    "Target declaration: {qualified_name}\n\n"
    "Original code (find this):\n{original_code}\n\n"
    "Other potentially relevant repository APIs (context only -- do not redefine them):\n"
    "{related_apis}\n\n"
    "Replacement code:"
)


def load_dotenv_file(path: Path = Path(".env")) -> None:
    """Load simple KEY=VALUE entries without overriding shell variables.

    The root `.env` file is deliberately ignored by Git and is only used for
    local credentials such as HF_TOKEN. A value already exported in the shell
    takes precedence over the file.
    """
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key:
            os.environ.setdefault(key, value.strip().strip('"').strip("'"))


def is_change_request(query: str) -> bool:
    words = {word.strip(".,:;!?()[]{}\"'").lower() for word in query.split()}
    return bool(words.intersection(CHANGE_WORDS))


def _snippet_is_usable(code: str) -> bool:
    """Whether `code` is a real snippet rather than one of the error sentinels."""
    return not any(code.startswith(prefix) for prefix in _UNAVAILABLE_SNIPPET_PREFIXES)


def _build_replacement_prompt(
    query: str, target: Dict[str, Any], related_results: Sequence[Dict[str, Any]]
) -> str:
    related = related_results[:MAX_RELATED_APIS_IN_PROMPT]
    related_apis = (
        "\n".join(f"- {hit['qualified_name']}: {hit['summary']}" for hit in related)
        if related
        else "(none)"
    )
    return REPLACEMENT_PROMPT_TEMPLATE.format(
        query=query,
        file_path=target["display_path"],
        qualified_name=target["qualified_name"],
        original_code=target["code"],
        related_apis=related_apis,
    )


def assemble_change_response(
    query: str,
    target: Dict[str, Any],
    related_results: Sequence[Dict[str, Any]],
    generator: GeneratorBackend,
) -> Dict[str, Any]:
    """Build the "change" section of a query response.

    Pure with respect to I/O other than calling `generator.generate` --
    `target`/`related_results` are already-computed retrieval result
    dicts (see `ContextCoderApp.query`), so this is unit-testable
    without a real FAISS index or embedding model.

    Args:
        query: The user's original natural-language request.
        target: The highest-ranked retrieval result dict (has
            `display_path`, `qualified_name`, `code`, `summary`).
        related_results: Other retrieval results, used only as extra
            prompt context for the generator.
        generator: Any `GeneratorBackend`. The UI normally uses Hugging
            Face hosted inference; `NullGeneratorBackend` can
            be selected explicitly to use retrieval-only mode.

    Returns:
        A dict matching the documented change-request response shape:
        requested_change, file_path, qualified_name, original_code,
        generated_code, generation_available, generator_backend,
        instructions, verification_command.
    """
    file_path = target["display_path"]
    qualified_name = target["qualified_name"]
    original_code = target["code"]
    leaf_name = qualified_name.rsplit(".", 1)[-1]
    verification_command = f'PYTHONPATH=. python -m pytest -k "{leaf_name}"'

    generated_code: Optional[str] = None
    unavailable_reason: Optional[str] = None

    if not _snippet_is_usable(original_code):
        unavailable_reason = "the original snippet could not be located in the current source, so generation was skipped"
    else:
        prompt = _build_replacement_prompt(query, target, related_results)
        try:
            candidates = generator.generate(prompt, 1)
        except Exception as exc:  # A misbehaving/unreachable backend must not break retrieval.
            candidates = []
            unavailable_reason = f"the configured backend '{generator.name}' raised an error: {exc}"

        if candidates and candidates[0].strip():
            generated_code = candidates[0].strip()
        elif unavailable_reason is None:
            unavailable_reason = f"no real code-generation backend is configured (current backend: '{generator.name}')"

    if generated_code is not None:
        instructions = (
            f"Generated by backend '{generator.name}'. Review the replacement code below, then "
            f"substitute it for the original snippet in {file_path}, and run the verification "
            "command. The UI does not write or apply changes automatically."
        )
    else:
        instructions = (
            f"Generation unavailable: {unavailable_reason}. The original snippet above is still "
            "the best-ranked implementation -- inspect and edit it by hand, or restart the UI "
            "with a configured backend and retry:\n"
            "  --generator-backend hf-api       (set HF_TOKEN; no local model download)\n"
            "  --generator-backend custom:your.module:YourBackendClass"
        )

    return {
        "requested_change": query,
        "file_path": file_path,
        "qualified_name": qualified_name,
        "original_code": original_code,
        "generated_code": generated_code,
        "generation_available": generated_code is not None,
        "generator_backend": generator.name,
        "instructions": instructions,
        "verification_command": verification_command,
    }


def _node_range(source: str, qualified_name: str) -> Optional[Tuple[int, int]]:
    """Return 1-based source lines for a top-level or class-member symbol."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None

    pieces = qualified_name.split(".")
    # The indexed name includes modules, so a suffix match is the useful part.
    for start in range(len(pieces)):
        path = pieces[start:]
        node: ast.AST = tree
        found: Optional[ast.AST] = None
        for name in path:
            children = getattr(node, "body", [])
            found = next(
                (child for child in children if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and child.name == name),
                None,
            )
            if found is None:
                break
            node = found
        if found is not None and hasattr(found, "lineno") and hasattr(found, "end_lineno"):
            return found.lineno, found.end_lineno or found.lineno
    return None


def source_snippet(repo_root: Path, file_path: str, qualified_name: str) -> str:
    """Read just the matched Python declaration, bounded to 160 lines."""
    repo_root = repo_root.resolve()
    candidate = (repo_root / file_path).resolve()
    if repo_root not in candidate.parents or candidate.suffix != ".py" or not candidate.is_file():
        return "Source is unavailable for this indexed entry."
    try:
        source = candidate.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return "Source is not UTF-8 text."
    line_range = _node_range(source, qualified_name)
    if not line_range:
        return "Could not locate this declaration in the current source file."
    first, last = line_range
    lines = source.splitlines()
    selected = lines[first - 1 : min(last, first + 159)]
    suffix = "\n# … snippet truncated …" if last - first >= 160 else ""
    return "\n".join(selected) + suffix


class ContextCoderApp:
    def __init__(
        self,
        index_dir: Path,
        repo_root: Path,
        generator: Optional[GeneratorBackend] = None,
    ) -> None:
        self.repo_root = repo_root.resolve()
        backend = SentenceTransformerBackend()
        self.index = FaissIndexBuilder(backend, EmbeddingConfig(embedding_dim=backend.dim))
        self.index.load(index_dir)
        # Passing no backend is retained for programmatic retrieval-only use.
        # The CLI uses hosted Hugging Face inference by default.
        self.generator: GeneratorBackend = generator or NullGeneratorBackend()

    def query(self, query: str, top_k: int = 5) -> Dict[str, Any]:
        query = query.strip()
        if not query:
            return {"error": "Enter a question first."}
        if not 1 <= top_k <= 20:
            return {"error": "Retrieval count must be between 1 and 20."}
        hits = self.index.search(query, top_k=top_k)
        results: List[Dict[str, Any]] = []
        for hit in hits:
            payload = asdict(hit)
            payload["score"] = round(hit.score, 3)
            payload["display_path"] = f"requests/{hit.file_path.lstrip('/')}"
            payload["code"] = source_snippet(self.repo_root, hit.file_path, hit.qualified_name)
            results.append(payload)

        files_to_review = []
        seen_paths = set()
        for result in results:
            path = result["display_path"]
            if path not in seen_paths:
                seen_paths.add(path)
                files_to_review.append({
                    "file_path": path,
                    "qualified_name": result["qualified_name"],
                    "score": result["score"],
                })

        response: Dict[str, Any] = {
            "results": results,
            "change": None,
            "files_to_review": files_to_review,
        }
        if is_change_request(query) and results:
            change = assemble_change_response(query, results[0], results[1:], self.generator)
            change["files_to_review"] = files_to_review
            response["change"] = change
        return response


def make_handler(app: ContextCoderApp):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            print("[contextcoder-ui] " + format % args)

        def _send_json(self, payload: Dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:  # noqa: N802
            if urlparse(self.path).path != "/api/query":
                self._send_json({"error": "Not found."}, HTTPStatus.NOT_FOUND)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if size > 16_384:
                    raise ValueError("Request is too large.")
                payload = json.loads(self.rfile.read(size))
                if not isinstance(payload, dict) or not isinstance(payload.get("query"), str):
                    raise ValueError("Expected a JSON object containing a string 'query'.")
                top_k = payload.get("top_k", 5)
                if isinstance(top_k, bool) or not isinstance(top_k, int):
                    raise ValueError("Retrieval count must be a whole number.")
                self._send_json(app.query(payload["query"], top_k))
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            except Exception as exc:  # Keep tracebacks out of the browser response.
                self._send_json({"error": f"Search failed: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

        def do_GET(self) -> None:  # noqa: N802
            route = urlparse(self.path).path
            if route == "/assets/iiit-logo":
                logo_path = next((path for path in LOGO_CANDIDATES if path.is_file()), None)
                if logo_path is None:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                content = logo_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", mimetypes.guess_type(logo_path.name)[0] or "image/png")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
                return
            relative = "index.html" if route in ("", "/") else route.lstrip("/")
            path = (STATIC_DIR / relative).resolve()
            if STATIC_DIR not in path.parents or not path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            content = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

    return Handler


def main() -> None:
    load_dotenv_file()
    parser = argparse.ArgumentParser(description="Run the local ContextCoder search UI.")
    parser.add_argument("--index-dir", default="data/index")
    parser.add_argument("--repo-root", default="data/requests", help="Repository that was summarized and indexed.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--generator-backend",
        default=os.environ.get("CONTEXTCODER_GENERATOR_BACKEND", "hf-api"),
        help=(
            "Backend for change-request replacement code. 'hf-api' (default) uses hosted "
            "Hugging Face inference and requires HF_TOKEN, but does not download model weights. "
            "'none' disables code generation. 'custom:module.path:ClassName' loads your own backend. "
            "Also settable via the CONTEXTCODER_GENERATOR_BACKEND environment variable."
        ),
    )
    args = parser.parse_args()

    generator = load_generator_backend(args.generator_backend)
    app = ContextCoderApp(Path(args.index_dir), Path(args.repo_root), generator=generator)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(app))
    print(f"ContextCoder UI: http://{args.host}:{args.port}")
    print(f"Generator backend: {generator.name}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
