"""AST-based extraction of functions and classes from a Python repository.

This module implements the first stage of the ContextCoder pipeline:

    Repository -> AST Parser -> Extract functions/classes

It walks a repository directory tree, parses every ``.py`` file with
the standard library ``ast`` module, and produces typed
:class:`~contextcoder.parser.models.ParsedFile` records containing all
top-level functions, methods, and classes, along with their source
text, docstrings, signatures, and line ranges.

Design notes:
    * We use ``ast.get_source_segment`` (Python 3.8+) to slice exact
      source text for each node instead of ``ast.unparse``, so the
      extracted ``source`` is byte-for-byte what was written (original
      formatting, comments inside the body, etc.) rather than a
      regenerated approximation.
    * Parsing errors are captured per-file (``ParsedFile.parse_error``)
      rather than raising, so a single malformed file does not abort
      extraction for the rest of a large repository.
    * Only Python is supported. Non-Python files are ignored; this is
      recorded explicitly in ``ParserConfig.include_extensions``.
"""

from __future__ import annotations

import ast
import logging
from pathlib import Path
from typing import List, Optional

from .config import ParserConfig
from .models import ArgInfo, ClassInfo, FunctionInfo, ParsedFile

logger = logging.getLogger(__name__)


class RepositoryParser:
    """Walks a repository and extracts functions/classes via ``ast``.

    Example:
        >>> parser = RepositoryParser(ParserConfig())
        >>> parsed_files = parser.parse_repository("/path/to/repo")
        >>> total_functions = sum(len(pf.functions) for pf in parsed_files)
    """

    def __init__(self, config: Optional[ParserConfig] = None) -> None:
        """Initialize the parser.

        Args:
            config: Parsing options. Defaults to ``ParserConfig()`` if
                not provided.
        """
        self.config = config or ParserConfig()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def parse_repository(self, repo_path: str | Path) -> List[ParsedFile]:
        """Parse every eligible source file under ``repo_path``.

        Args:
            repo_path: Root directory of the repository to parse.

        Returns:
            A list of :class:`ParsedFile`, one per discovered source
            file (including files that failed to parse, so callers can
            inspect ``parse_error``).

        Raises:
            NotADirectoryError: If ``repo_path`` does not exist or is
                not a directory.
        """
        repo_path = Path(repo_path)
        if not repo_path.is_dir():
            raise NotADirectoryError(f"Not a directory: {repo_path}")

        results: List[ParsedFile] = []
        for file_path in self._iter_source_files(repo_path):
            rel_path = file_path.relative_to(repo_path).as_posix()
            results.append(self.parse_file(file_path, rel_path))

        logger.info(
            "Parsed %d files under %s (%d functions, %d classes)",
            len(results),
            repo_path,
            sum(len(pf.functions) for pf in results),
            sum(len(pf.classes) for pf in results),
        )
        return results

    def parse_file(self, file_path: str | Path, rel_path: Optional[str] = None) -> ParsedFile:
        """Parse a single Python source file.

        Args:
            file_path: Absolute (or CWD-relative) path to the file on
                disk to read and parse.
            rel_path: Path to record on the resulting ``ParsedFile``
                (e.g. relative to a repo root). Defaults to ``str(file_path)``
                if not given.

        Returns:
            A ``ParsedFile`` describing the file's functions and
            classes. If the file cannot be read or parsed, the
            returned ``ParsedFile`` has empty ``functions``/``classes``
            and a populated ``parse_error``.
        """
        file_path = Path(file_path)
        rel_path = rel_path or str(file_path)
        module_name = self._module_name_from_path(rel_path)

        try:
            size = file_path.stat().st_size
            if size > self.config.max_file_size_bytes:
                msg = f"File too large ({size} bytes), skipped"
                logger.warning("%s: %s", rel_path, msg)
                return ParsedFile(file_path=rel_path, module_name=module_name, parse_error=msg)

            source = file_path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            logger.warning("Failed to read %s: %s", rel_path, exc)
            return ParsedFile(file_path=rel_path, module_name=module_name, parse_error=str(exc))

        try:
            tree = ast.parse(source, filename=rel_path)
        except SyntaxError as exc:
            logger.warning("Syntax error parsing %s: %s", rel_path, exc)
            return ParsedFile(file_path=rel_path, module_name=module_name, parse_error=str(exc))

        functions: List[FunctionInfo] = []
        classes: List[ClassInfo] = []

        for node in ast.iter_child_nodes(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn = self._extract_function(node, source, rel_path, module_name, class_name=None)
                if self._should_include(fn.name):
                    functions.append(fn)
            elif isinstance(node, ast.ClassDef):
                class_info, methods = self._extract_class(node, source, rel_path, module_name)
                classes.append(class_info)
                functions.extend(m for m in methods if self._should_include(m.name))

        import_lines = self._extract_import_lines(tree, source)

        return ParsedFile(
            file_path=rel_path,
            module_name=module_name,
            functions=functions,
            classes=classes,
            import_lines=import_lines,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _iter_source_files(self, repo_path: Path):
        for path in sorted(repo_path.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix not in self.config.include_extensions:
                continue
            if any(self.config.should_skip_dir(part) for part in path.parts):
                continue
            yield path

    def _should_include(self, name: str) -> bool:
        if self.config.include_private:
            return True
        if name.startswith("__") and name.endswith("__"):
            return True  # dunders always kept: API-relevant
        return not name.startswith("_")

    @staticmethod
    def _module_name_from_path(rel_path: str) -> str:
        p = Path(rel_path)
        parts = list(p.with_suffix("").parts)
        if parts and parts[-1] == "__init__":
            parts = parts[:-1]
        return ".".join(parts) if parts else p.stem

    def _extract_function(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        source: str,
        rel_path: str,
        module_name: str,
        class_name: Optional[str],
    ) -> FunctionInfo:
        args = self._extract_args(node.args)
        returns = ast.get_source_segment(source, node.returns) if node.returns else None
        decorators = [
            ast.get_source_segment(source, dec) or "" for dec in node.decorator_list
        ]
        func_source = ast.get_source_segment(source, node) or ""
        qualified = (
            f"{module_name}.{class_name}.{node.name}"
            if class_name
            else f"{module_name}.{node.name}"
        )
        return FunctionInfo(
            qualified_name=qualified,
            name=node.name,
            docstring=ast.get_docstring(node),
            args=args,
            returns=returns,
            source=func_source,
            file_path=rel_path,
            start_line=node.lineno,
            end_line=getattr(node, "end_lineno", node.lineno),
            class_name=class_name,
            decorators=decorators,
            is_async=isinstance(node, ast.AsyncFunctionDef),
        )

    def _extract_args(self, args: ast.arguments) -> List[ArgInfo]:
        result: List[ArgInfo] = []

        all_positional = list(args.posonlyargs) + list(args.args)
        defaults = list(args.defaults)
        # Right-align defaults against the tail of positional args.
        pad = len(all_positional) - len(defaults)
        padded_defaults: List[Optional[ast.expr]] = [None] * pad + list(defaults)

        for arg, default in zip(all_positional, padded_defaults):
            result.append(
                ArgInfo(
                    name=arg.arg,
                    annotation=self._unparse_safe(arg.annotation),
                    default=self._unparse_safe(default),
                )
            )

        if args.vararg:
            result.append(ArgInfo(name=f"*{args.vararg.arg}", annotation=self._unparse_safe(args.vararg.annotation)))

        for kwarg, default in zip(args.kwonlyargs, args.kw_defaults):
            result.append(
                ArgInfo(
                    name=kwarg.arg,
                    annotation=self._unparse_safe(kwarg.annotation),
                    default=self._unparse_safe(default),
                )
            )

        if args.kwarg:
            result.append(ArgInfo(name=f"**{args.kwarg.arg}", annotation=self._unparse_safe(args.kwarg.annotation)))

        return result

    @staticmethod
    def _unparse_safe(node: Optional[ast.AST]) -> Optional[str]:
        if node is None:
            return None
        try:
            return ast.unparse(node)
        except Exception:  # pragma: no cover - defensive
            return None

    def _extract_class(
        self, node: ast.ClassDef, source: str, rel_path: str, module_name: str
    ) -> tuple[ClassInfo, List[FunctionInfo]]:
        bases = [ast.get_source_segment(source, b) or "" for b in node.bases]
        methods: List[FunctionInfo] = []
        method_names: List[str] = []

        for child in node.body:
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn = self._extract_function(
                    child, source, rel_path, module_name, class_name=node.name
                )
                methods.append(fn)
                method_names.append(fn.name)

        class_info = ClassInfo(
            qualified_name=f"{module_name}.{node.name}",
            name=node.name,
            docstring=ast.get_docstring(node),
            bases=bases,
            file_path=rel_path,
            start_line=node.lineno,
            end_line=getattr(node, "end_lineno", node.lineno),
            method_names=method_names,
        )
        return class_info, methods

    @staticmethod
    def _extract_import_lines(tree: ast.Module, source: str) -> List[str]:
        lines: List[str] = []
        for node in ast.iter_child_nodes(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                text = ast.get_source_segment(source, node)
                if text:
                    lines.append(text)
        return lines
