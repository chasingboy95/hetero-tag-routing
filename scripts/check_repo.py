"""Dependency-free syntax and internal from-import checks."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
paths = sorted(p for d in ("src", "experiments", "scripts") for p in (ROOT/d).glob("*.py"))
paths += [ROOT/"run_hybrid_v2_factorial.py"]
modules = {str(p.relative_to(ROOT).with_suffix("")).replace("/", "."): ast.parse(p.read_text(encoding="utf-8"), filename=str(p)) for p in paths}
for name, tree in modules.items():
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module and node.module.split(".")[0] in ("src", "experiments"):
            if node.module not in modules:
                raise RuntimeError(f"{name}: missing module {node.module}")
            target = modules[node.module]
            symbols = set()
            for stmt in target.body:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    symbols.add(stmt.name)
                elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
                    symbols.update(a.asname or a.name.split(".")[0] for a in stmt.names)
                elif isinstance(stmt, ast.Assign):
                    symbols.update(t.id for t in stmt.targets if isinstance(t, ast.Name))
            for alias in node.names:
                if alias.name != "*" and alias.name not in symbols:
                    raise RuntimeError(f"{name}: missing {node.module}.{alias.name}")
print(f"Syntax and internal from-import checks passed: {len(paths)} Python files.")
