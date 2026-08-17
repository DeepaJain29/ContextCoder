"""Typed data models produced by the AST parsing stage.

These dataclasses are the single source of truth for "what a function
or class looks like" as it flows through the rest of the ContextCoder
pipeline (summarizer -> embeddings -> retrieval -> generator). Keeping
them here (rather than passing around raw dicts) gives every downstream
stage static typing and IDE support.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class ArgInfo:
    """A single function argument.

    Attributes:
        name: Argument name as written in source.
        annotation: Source text of the type annotation, if any.
        default: Source text of the default value expression, if any.
    """

    name: str
    annotation: Optional[str] = None
    default: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FunctionInfo:
    """A single extracted function or method.

    Attributes:
        qualified_name: Dotted path, e.g. ``module.ClassName.method_name``
            or just ``module.function_name`` for top-level functions.
        name: Bare function/method name.
        docstring: The function's docstring, or ``None`` if absent.
        args: Ordered list of ``ArgInfo`` for the function signature.
        returns: Source text of the return annotation, if any.
        source: Full source code text of the function (including
            decorators and the ``def`` line).
        file_path: Path to the source file, relative to the repo root.
        start_line: 1-indexed line number where the function starts.
        end_line: 1-indexed line number where the function ends.
        class_name: Enclosing class's bare name, or ``None`` for
            top-level (module-level) functions.
        decorators: Source text of each decorator applied to the
            function, in source order.
        is_async: Whether the function is defined with ``async def``.
    """

    qualified_name: str
    name: str
    docstring: Optional[str]
    args: List[ArgInfo]
    returns: Optional[str]
    source: str
    file_path: str
    start_line: int
    end_line: int
    class_name: Optional[str] = None
    decorators: List[str] = field(default_factory=list)
    is_async: bool = False

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["args"] = [a if isinstance(a, dict) else a.to_dict() for a in self.args]
        return d


@dataclass(frozen=True)
class ClassInfo:
    """A single extracted class definition.

    Attributes:
        qualified_name: Dotted path, e.g. ``module.ClassName``.
        name: Bare class name.
        docstring: The class's docstring, or ``None`` if absent.
        bases: Source text of each base class expression.
        file_path: Path to the source file, relative to the repo root.
        start_line: 1-indexed line number where the class starts.
        end_line: 1-indexed line number where the class ends.
        method_names: Bare names of methods defined directly on this
            class (the ``FunctionInfo`` objects themselves live in the
            file's ``functions`` list with ``class_name`` set).
    """

    qualified_name: str
    name: str
    docstring: Optional[str]
    bases: List[str]
    file_path: str
    start_line: int
    end_line: int
    method_names: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ParsedFile:
    """All extracted entities from a single source file.

    Attributes:
        file_path: Path relative to the repository root.
        module_name: Dotted module name derived from the file path.
        functions: All top-level functions and methods found in the file.
        classes: All classes found in the file.
        import_lines: Raw source text of each top-level import statement,
            preserved so downstream stages (e.g. context assembly) can
            reconstruct "everything above the target function".
        parse_error: If AST parsing failed for this file, the error
            message is recorded here and ``functions``/``classes`` will
            be empty rather than raising.
    """

    file_path: str
    module_name: str
    functions: List[FunctionInfo] = field(default_factory=list)
    classes: List[ClassInfo] = field(default_factory=list)
    import_lines: List[str] = field(default_factory=list)
    parse_error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "file_path": self.file_path,
            "module_name": self.module_name,
            "functions": [f.to_dict() for f in self.functions],
            "classes": [c.to_dict() for c in self.classes],
            "import_lines": self.import_lines,
            "parse_error": self.parse_error,
        }
