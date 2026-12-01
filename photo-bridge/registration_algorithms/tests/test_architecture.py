"""Architecture guard: production must not depend on research or experiments."""
from __future__ import annotations

import ast
from pathlib import Path


def test_production_has_no_research_or_experiment_dependency():
    root = Path(__file__).resolve().parents[1]
    offenders = []
    for path in root.rglob("*.py"):
        if "tests" in path.parts:
            continue
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        for node in ast.walk(tree):
            imported = None
            if isinstance(node, ast.Import):
                imported = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                imported = [node.module or ""]
            if imported and any(name.startswith(("research", "experiments"))
                                or ".research" in name or ".experiments" in name
                                for name in imported):
                offenders.append((str(path.relative_to(root)), ast.unparse(node)))
        if ".omx" in source or ".omx/" in source:
            offenders.append((str(path.relative_to(root)), ".omx reference"))
    assert not offenders, offenders