"""ContextCoder: context-driven repository-level code generation.

The project stages currently live at the repository root.  Extending this
package's search path preserves the public ``contextcoder.<stage>`` imports
without duplicating or relocating those modules.
"""

from pathlib import Path

__version__ = "0.1.0"

# Make root-level stage packages (``parser``, ``summarizer``, ...) available
# as ``contextcoder.parser``, ``contextcoder.summarizer``, etc.
__path__.append(str(Path(__file__).resolve().parent.parent))

