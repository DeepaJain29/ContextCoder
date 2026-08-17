"""Orchestrates summarization of parsed repository entities.

Pipeline position::

    parser -> [FunctionSummarizer] -> embeddings

Given the ``ParsedFile`` objects produced by
:mod:`contextcoder.parser`, this module builds one prompt per
function/class, batches calls to a :class:`~contextcoder.summarizer.backends.SummarizerBackend`,
and writes a cache to disk keyed by ``(qualified_name, source_hash)``
so that re-running summarization on an unchanged repository costs
nothing beyond a cache read.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Union

from contextcoder.parser.models import ClassInfo, FunctionInfo, ParsedFile

from .backends import SummarizerBackend
from .config import SummarizerConfig
from .models import FunctionSummary

logger = logging.getLogger(__name__)


def _hash_source(source: str) -> str:
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


class FunctionSummarizer:
    """Summarizes functions and classes extracted by the parser stage.

    Example:
        >>> from contextcoder.parser import RepositoryParser
        >>> from contextcoder.summarizer import RuleBasedBackend, SummarizerConfig, FunctionSummarizer
        >>> parsed = RepositoryParser().parse_repository("/path/to/repo")
        >>> summarizer = FunctionSummarizer(RuleBasedBackend(), SummarizerConfig())
        >>> summaries = summarizer.summarize_parsed_files(parsed)
    """

    def __init__(
        self,
        backend: SummarizerBackend,
        config: Optional[SummarizerConfig] = None,
        cache_path: Optional[Union[str, Path]] = None,
    ) -> None:
        """Initialize the summarizer.

        Args:
            backend: Any object satisfying ``SummarizerBackend``
                (e.g. ``RuleBasedBackend`` or ``HFSummarizerBackend``).
            config: Summarization options. Defaults to
                ``SummarizerConfig()`` if not provided.
            cache_path: Optional path to a JSON cache file. If given
                and the file exists, it is loaded on construction; call
                :meth:`save_cache` to persist updates back to it.
        """
        self.backend = backend
        self.config = config or SummarizerConfig()
        self.cache_path = Path(cache_path) if cache_path else None
        self._cache: Dict[str, FunctionSummary] = {}
        if self.cache_path and self.cache_path.exists():
            self._cache = self._load_cache(self.cache_path)
            logger.info("Loaded %d cached summaries from %s", len(self._cache), self.cache_path)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def summarize_parsed_files(
        self, parsed_files: Sequence[ParsedFile]
    ) -> List[FunctionSummary]:
        """Summarize every function/method and class in ``parsed_files``.

        Args:
            parsed_files: Output of
                ``RepositoryParser.parse_repository(...)``.

        Returns:
            One ``FunctionSummary`` per function/method/class, in the
            same relative order as the input. Entries served from
            cache have ``from_cache=True``.
        """
        pending: List[tuple] = []  # (qualified_name, kind, prompt, file_path, source_hash)
        results: Dict[str, FunctionSummary] = {}

        for pf in parsed_files:
            if pf.parse_error:
                continue
            for fn in pf.functions:
                self._collect(fn, "function", fn.qualified_name, fn.file_path, fn.source, fn.docstring, results, pending)
            for cls in pf.classes:
                cls_source = self._class_source_view(cls)
                self._collect(cls, "class", cls.qualified_name, cls.file_path, cls_source, cls.docstring, results, pending)

        logger.info(
            "Summarizing %d entities (%d cache hits, %d to generate)",
            len(pending) + len(results),
            len(results),
            len(pending),
        )

        for start in range(0, len(pending), self.config.batch_size):
            batch = pending[start : start + self.config.batch_size]
            prompts = [item[2] for item in batch]
            generated_texts = self.backend.generate(prompts)

            for (qualified_name, kind, _prompt, file_path, source_hash), text in zip(
                batch, generated_texts
            ):
                summary = FunctionSummary(
                    qualified_name=qualified_name,
                    kind=kind,
                    summary=text.strip() or "(empty summary generated)",
                    source_hash=source_hash,
                    file_path=file_path,
                    backend_name=self.backend.name,
                    from_cache=False,
                )
                results[qualified_name] = summary
                self._cache[qualified_name] = summary

        if self.cache_path:
            self.save_cache(self.cache_path)

        # Preserve stable ordering: functions/classes in the order encountered.
        ordered_keys = [
            entity.qualified_name
            for pf in parsed_files
            if not pf.parse_error
            for entity in (*pf.functions, *pf.classes)
        ]
        return [results[k] for k in ordered_keys if k in results]

    def save_cache(self, path: Union[str, Path]) -> None:
        """Persist the in-memory summary cache to a JSON file.

        Args:
            path: Destination file path. Parent directories are
                created if needed.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {k: v.to_dict() for k, v in self._cache.items()}
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        logger.debug("Saved %d summaries to cache %s", len(payload), path)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _collect(
        self,
        entity,
        kind: str,
        qualified_name: str,
        file_path: str,
        source: str,
        docstring: Optional[str],
        results: Dict[str, FunctionSummary],
        pending: List[tuple],
    ) -> None:
        source_hash = _hash_source(source)

        cached = self._cache.get(qualified_name)
        if self.config.skip_if_no_change and cached and cached.source_hash == source_hash:
            results[qualified_name] = FunctionSummary(
                qualified_name=cached.qualified_name,
                kind=cached.kind,
                summary=cached.summary,
                source_hash=cached.source_hash,
                file_path=cached.file_path,
                backend_name=cached.backend_name,
                from_cache=True,
            )
            return

        prompt = self._build_prompt(kind, qualified_name, docstring, source)
        pending.append((qualified_name, kind, prompt, file_path, source_hash))

    def _build_prompt(
        self, kind: str, qualified_name: str, docstring: Optional[str], source: str
    ) -> str:
        truncated_source = source
        if len(truncated_source) > self.config.max_source_chars:
            truncated_source = truncated_source[: self.config.max_source_chars] + "\n# ... (truncated)"

        return self.config.prompt_template.format(
            kind=kind,
            qualified_name=qualified_name,
            docstring=docstring or "None",
            source=truncated_source,
        )

    @staticmethod
    def _class_source_view(cls: ClassInfo) -> str:
        """Build a compact textual view of a class for prompting.

        Rather than concatenating every method's full source (which
        would blow up prompt length for large classes), we summarize
        classes from their signature + docstring + method name list —
        method bodies are summarized individually anyway.
        """
        bases = f"({', '.join(cls.bases)})" if cls.bases else ""
        methods = ", ".join(cls.method_names) if cls.method_names else "(no methods)"
        doc = cls.docstring or ""
        return f"class {cls.name}{bases}:\n    \"\"\"{doc}\"\"\"\n    # methods: {methods}"

    @staticmethod
    def _load_cache(path: Path) -> Dict[str, FunctionSummary]:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Failed to load summary cache %s: %s", path, exc)
            return {}
        return {k: FunctionSummary.from_dict(v) for k, v in raw.items()}
