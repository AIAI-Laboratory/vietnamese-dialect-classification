# Python development rules

## Python environment and dependencies

- Use uv exclusively to manage Python environments and dependencies in this repository.
- The project environment is `.venv` at the repository root and is managed by uv. Create it with `uv venv` if absent, then install and synchronize dependencies with `uv sync`.
- Run Python scripts and development tools through `uv run`, for example `uv run python script.py` and `uv run ruff check .`. Shell activation is not required.
- Add runtime dependencies with `uv add <package>` and development dependencies with `uv add --dev <package>`. Remove dependencies with `uv remove` (or `uv remove --dev`).
- Do not use `pip`, `python -m venv`, or install dependencies into system Python. Do not manually edit the environment or `uv.lock`.
- Keep `pyproject.toml` and `uv.lock` consistent and include lockfile changes when dependency declarations change. Never commit `.venv` or credentials.
- Python 3.11 is the minimum supported version. Keep code compatible with it unless explicitly asked to change support.

## Google-style docstrings

- Every new or modified function and method must have a meaningful English docstring, including private functions, async functions, constructors, and test helpers.
- Start with a concise summary of behavior. Include `Args`, `Returns` (or `Yields` for generators), and `Raises` sections when applicable. Describe all parameters except `self` and `cls`; explain meaningful return values and exceptions callers need to handle.
- Use Google-style section headings and indentation. Omit sections that do not apply, and keep descriptions accurate when changing behavior or signatures.
- Add module and public class docstrings as required by Ruff.

Example:

```python
def normalize_name(name: str) -> str:
    """Normalize a name by removing surrounding whitespace.

    Args:
        name: The name to normalize.

    Returns:
        The name without leading or trailing whitespace.

    Raises:
        ValueError: If the name contains only whitespace.
    """
    normalized = name.strip()
    if not normalized:
        raise ValueError("Name must not be empty.")
    return normalized
```

## Required checks

- Before completing Python changes, run `uv run ruff check .` and `uv run ruff format --check .` from the repository root and resolve failures.
- Use `uv run ruff format .` when formatting is needed. Review any automatic fixes before completing the change.
- Do not disable lint rules or add blanket ignores to bypass failures.
- Ruff enforces the supported Google docstring rules, including parameter documentation (`D417`). It does not verify semantic accuracy or require docstrings on every private function; review those requirements manually.

## Git pre-commit hooks

- After setting up or cloning the repository, install hooks with `uv run pre-commit install`.
- Hooks run Ruff lint and format checks on staged Python files using the uv-managed dependencies. Resolve failures before committing; do not bypass hooks.
- Run `uv run pre-commit run --all-files` to check all tracked Python files manually.
