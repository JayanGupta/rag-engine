"""Read approved files without running source code or notebook outputs."""

import ast
import io
import json
import os
import re
from pathlib import Path

import pathspec

EXT = set(
    ".py .js .jsx .ts .tsx .rs .go .java .c .h .cpp .cs .rb .sh .sql .md .rst .txt .pdf .ipynb .json .toml .yaml .yml .ini .cfg .xml .css .html".split()
)
SKIP = set(
    "node_modules vendor build dist target __pycache__ venv env coverage site".split()
)
MAX = 4 * 1024 * 1024
PRIVATE = re.compile(
    r"(?i)(?:password|secret|access[_-]?token|api[_-]?key|private[_-]?key)[\"']?\s*[:=]\s*\S+|-----BEGIN .*PRIVATE KEY|ghp_\w{24,}|sk-[\w-]{24,}"
)


def link(p):
    return (
        p.is_symlink()
        or getattr(p, "is_junction", lambda: False)()
        or bool(getattr(p.lstat(), "st_file_attributes", 0) & 1024)
    )


def ignored_now(root, p):
    """Recheck new exclusions even before a polling pass completes."""
    for folder in p.parents:
        ignore = folder / ".gitignore"
        if ignore.is_file() and not link(ignore):
            rule = pathspec.GitIgnoreSpec.from_lines(
                ignore.read_text("utf8", errors="replace").splitlines()
            )
            if rule.match_file(p.relative_to(folder).as_posix()):
                return True
        if folder == root:
            break
    return False


def allowed(root, p):
    try:
        rel = p.relative_to(root)
        if not rel.parts or ".." in rel.parts or p.suffix.lower() not in EXT:
            return False
        if p.name.lower() in {
            "credentials.json",
            "secrets.json",
            "secrets.yaml",
            "secrets.yml",
            "service-account.json",
            "package-lock.json",
        }:
            return False
        cur = root
        if root.resolve() != root:
            return False
        for part in rel.parts:
            if part.startswith(".") or part.lower() in SKIP:
                return False
            cur = cur / part
            if link(cur):
                return False
        return p.is_file() and p.stat().st_size <= MAX
    except (OSError, ValueError, RuntimeError):
        return False


def discover(root):
    rules = {}
    for folder, dirs, files in os.walk(root):
        base = Path(folder)
        if base.resolve() != base:
            dirs.clear()
            continue
        ignore = base / ".gitignore"
        inherited = rules.get(base.parent, [])
        if ignore.is_file() and not link(ignore):
            inherited = inherited + [
                (
                    base,
                    pathspec.GitIgnoreSpec.from_lines(
                        ignore.read_text("utf8", errors="replace").splitlines()
                    ),
                )
            ]
        rules[base] = inherited

        def excluded(p, isdir=False):
            return (
                p.name.startswith(".")
                or p.name.lower() in SKIP
                or link(p)
                or any(
                    rule.match_file(
                        p.relative_to(parent).as_posix() + ("/" if isdir else "")
                    )
                    for parent, rule in inherited
                )
            )

        dirs[:] = sorted(d for d in dirs if not excluded(base / d, True))
        for name in sorted(files):
            p = base / name
            if p.suffix.lower() in EXT and not excluded(p) and allowed(root, p):
                yield p


def parts(path, raw):
    ext = path.suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader

        pdf = PdfReader(io.BytesIO(raw))
        for n, page in enumerate(pdf.pages, 1):
            yield f"page {n}", page.extract_text() or ""
        return
    body = raw.decode("utf-8-sig")
    if "\0" in body:
        return
    if ext == ".ipynb":
        for n, cell in enumerate(json.loads(body)["cells"], 1):
            yield f"cell {n}", "".join(cell["source"])
    else:
        yield "file", body


def chunks(path, raw):
    for label, body in parts(path, raw):
        lines = body.splitlines()
        cuts = {0, len(lines)}
        if path.suffix == ".py":
            try:
                cuts.update(
                    x.lineno - 1
                    for x in ast.parse(body).body
                    if isinstance(
                        x, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
                    )
                )
            except (SyntaxError, ValueError):
                pass
        if path.suffix == ".md":
            cuts.update(i for i, l in enumerate(lines) if l.startswith("#"))
        bounds = sorted(cuts)
        for a, b in zip(bounds, bounds[1:]):
            for start in range(a, b, 40):
                block = lines[start : min(start + 40, b)]
                text = "\n".join(
                    "[redacted]" if PRIVATE.search(l) else l[:2000] for l in block
                )
                if text.strip():
                    yield label, start + 1, text
