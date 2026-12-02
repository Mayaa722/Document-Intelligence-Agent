"""Load versioned prompt files from prompts/ (e.g. "qa_v1" -> prompts/qa_v1.txt)."""

from functools import cache
from pathlib import Path
from string import Template

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


@cache
def load_prompt(name: str) -> Template:
    path = PROMPTS_DIR / f"{name}.txt"
    if not path.is_file():
        raise FileNotFoundError(f"Unknown prompt version: {name} (looked for {path})")
    return Template(path.read_text(encoding="utf-8"))


def render_prompt(name: str, **values: str) -> str:
    """Fill $placeholders. Fails loudly if one is missing."""
    return load_prompt(name).substitute(**values)
