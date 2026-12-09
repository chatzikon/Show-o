#!/usr/bin/env python3
"""Idempotently integrate controlled investigative keywords in CMAlign or Show-o2.

Place this script in the repository root and run `python integrate_keywords.py`.
Accepts CMAlign/models/investigative_rag or Show-o2/investigative_rag layout.
"""
from pathlib import Path
import ast
import shutil

base = Path(__file__).resolve().parent
candidates = [base / "models/investigative_rag", base / "investigative_rag"]
roots = [p for p in candidates if (p / "structured_output.py").is_file()]
if len(roots) != 1:
    raise SystemExit("Expected exactly one investigative_rag folder; run from project root")
root = roots[0]
src_dir = base / "models/investigative_rag"
for name, dest in [
    ("controlled_keywords.py", root / "controlled_keywords.py"),
    ("data/keyword_vocabulary.json", root / "data/keyword_vocabulary.json"),
]:
    source = src_dir / name
    if not source.is_file():
        raise SystemExit(f"Missing integration payload: {source}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() != dest.resolve():
        shutil.copy2(source, dest)

path = root / "structured_output.py"
original = path.read_text(encoding="utf-8")
if "from .controlled_keywords import keyword_prompt as _controlled_keyword_prompt" in original:
    print("Already integrated; module/vocabulary refreshed. No further patch needed.")
    raise SystemExit(0)
tree = ast.parse(original)
lines = original.splitlines(keepends=True)
replacements = {
    "keyword_prompt": (
        "def keyword_prompt(image_description, validated_findings):\n"
        "    from .controlled_keywords import keyword_prompt as _controlled_keyword_prompt\n"
        "    return _controlled_keyword_prompt(image_description, validated_findings)\n"
    ),
    "parse_keyword_output": (
        "def parse_keyword_output(raw_output, validated_findings):\n"
        "    from .controlled_keywords import parse_keyword_output as _controlled_parse_keyword_output\n"
        "    return _controlled_parse_keyword_output(raw_output, validated_findings)\n"
    ),
}
found = {}
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name in replacements:
        found[node.name] = node
if set(found) != set(replacements):
    raise SystemExit("Could not find both expected functions; no patch applied")
for name, node in sorted(found.items(), key=lambda x: x[1].lineno, reverse=True):
    lines[node.lineno-1:node.end_lineno] = [replacements[name].replace("\\n", "\n") + "\n"]
updated = "".join(lines)
ast.parse(updated)
backup = path.with_suffix(".py.pre_controlled_keywords.bak")
if not backup.exists():
    backup.write_text(original, encoding="utf-8")
path.write_text(updated, encoding="utf-8")
print("Integrated controlled investigative keywords:", path)
print("Backup:", backup)
print("Visual keywords, RAG/VR findings, and API response schema unchanged.")
