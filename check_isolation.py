"""Fail if training/validation/export sources resolve back into the deployment repository."""

import ast
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APP = "Tennis" + "-Ball"
CODE = {".py", ".sh", ".yaml", ".yml", ".toml", ".ini", ".bat", ".ps1"}
IMPORTS = (
    "web",
    "engine",
    "rally_engine",
    "utils.court",
    "utils.events",
    "utils.trajectory",
    "models.court",
    "models.ball",
    "models.action",
    "models.events",
    "models.joint_net",
    "models.event_heatmap_tcn_infer",
    "models.wasb_tennis_detector_infer",
)
EXTERNAL = re.compile(
    r"(?:^|[/\\'\" ])"
    + re.escape(APP)
    + r"(?:[/\\]|['\"]\s*/)|\b(?:COURT_V2_ROOT|TENNIS_BALL_ROOT)\b"
)


def inspect_file(p):
    text = p.read_text(encoding="utf-8-sig", errors="replace")
    for i, line in enumerate(text.splitlines(), 1):
        if EXTERNAL.search(line) and not line.strip().startswith("#"):
            yield i, "application path"
    if p.suffix != ".py":
        return
    tree = ast.parse(text, filename=str(p))
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        if isinstance(node, ast.ImportFrom) and node.level:
            continue
        for alias in node.names:
            name = (
                f"{node.module}.{alias.name}"
                if isinstance(node, ast.ImportFrom)
                else alias.name
            )
            if any(name == m or name.startswith(m + ".") for m in IMPORTS):
                yield node.lineno, name


def main():
    errors = files = links = 0
    for base, dirs, names in os.walk(ROOT):
        dirs[:] = [
            d for d in dirs if d not in {".git", "__pycache__", ".ruff_cache", "tmp"}
        ]
        parent = Path(base)
        for name in names + dirs:
            p = parent / name
            if p.is_symlink():
                links += 1
                if APP in p.resolve().parts or APP in Path(os.readlink(p)).parts:
                    print(p.relative_to(ROOT), "link to deployment")
                    errors += 1
            elif name in dirs or "runs" in p.relative_to(ROOT).parts:
                continue
            elif p == Path(__file__).resolve():
                continue
            elif p.suffix in CODE or name in {"court", "wasb"}:
                files += 1
                for line, reason in inspect_file(p):
                    print(f"{p.relative_to(ROOT)}:{line} {reason}")
                    errors += 1
    print(f"{files} files, {links} links, {errors} findings")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
