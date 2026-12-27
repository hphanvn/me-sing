"""Mechanical container-boundary checker enforcing Single Front Door imports."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "backend"

# Single Front Door containers: outside code must import from `backend.<container>`,
# never deep-importing `backend.<container>.<private_module>`.
FRONT_DOOR_CONTAINERS = {"audio", "workers", "api", "services"}


def container_of(py_file: Path) -> str | None:
    rel = py_file.relative_to(BACKEND)
    parts = rel.parts
    if len(parts) >= 2 and parts[0] in FRONT_DOOR_CONTAINERS:
        return parts[0]
    return None


def check_file(py_file: Path) -> list[str]:
    errors: list[str] = []
    src_container = container_of(py_file)
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))

    for node in ast.walk(tree):
        module_name: str | None = None
        if isinstance(node, ast.ImportFrom) and node.module:
            module_name = node.module
        elif isinstance(node, ast.Import):
            for alias in node.names:
                _validate_import(py_file, src_container, alias.name, node.lineno, errors)
            continue
        if module_name:
            _validate_import(py_file, src_container, module_name, node.lineno, errors)
    return errors


def _validate_import(
    py_file: Path,
    src_container: str | None,
    module_name: str,
    lineno: int,
    errors: list[str],
) -> None:
    parts = module_name.split(".")
    if len(parts) >= 3 and parts[0] == "backend" and parts[1] in FRONT_DOOR_CONTAINERS:
        target_container = parts[1]
        if src_container != target_container:
            rel = py_file.relative_to(ROOT)
            errors.append(
                f"{rel}:{lineno}: cross-container deep import '{module_name}' "
                f"(import from 'backend.{target_container}' Single Front Door instead)"
            )


def main() -> int:
    violations: list[str] = []
    for py_file in sorted(BACKEND.rglob("*.py")):
        violations.extend(check_file(py_file))
    if violations:
        print("Boundary violations detected:")
        for v in violations:
            print(f"  - {v}")
        return 1
    print("Boundary check passed: all cross-container imports use Single Front Door.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
