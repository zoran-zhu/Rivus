#!/usr/bin/env python3
"""Check changed Rivus Markdown docs: relative links, stale symbols, and TODOs.

Usage::

    python3 .agents/skills/docs/check.py            # docs changed against base
    python3 .agents/skills/docs/check.py FILE ...
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import route  # noqa: E402

CODE_SPAN_RE = re.compile(r"`[^`]*`")
LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
TODO_RE = re.compile(r"\b(?:TODO|TBD|FIXME)\b")
STALE_NAMES = (
    "RivusEngine",
    "ReceiveRingTarget",
    "PDTransferBuffer",
    "PDLayerProgress",
    "RailPacer",
    "DefaultRatePolicy",
    "ComputeAwareRatePolicy",
    "MooncakeTransport",
    "MooncakeConfig",
    "MooncakeControlClient",
    "MooncakeBackend",
    "mooncake_control",
    "RIVUS_WITH_MOONCAKE",
)
STALE_RE = re.compile(r"\b(?:" + "|".join(STALE_NAMES) + r")\b")


def check_file(path: str) -> list[route.Finding]:
    full_path = route.REPO_ROOT / path
    if not full_path.is_file() or full_path.suffix != ".md":
        return []
    findings: list[route.Finding] = []
    in_fence = False
    for lineno, line in enumerate(
        full_path.read_text(encoding="utf-8").splitlines(), 1
    ):
        stripped = line.lstrip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
            continue
        if m := STALE_RE.search(line):
            findings.append(
                route.Finding(
                    "major",
                    path,
                    lineno,
                    "docs/stale-name",
                    f"stale identifier '{m.group(0)}' — use the current public name",
                )
            )
        if not in_fence:
            if m := TODO_RE.search(line):
                findings.append(
                    route.Finding(
                        "minor",
                        path,
                        lineno,
                        "docs/no-todo",
                        f"unfinished '{m.group(0)}' marker in documentation",
                    )
                )
            for match in LINK_RE.finditer(CODE_SPAN_RE.sub("", line)):
                target = match.group(1).strip().split()[0]
                if (
                    not target
                    or target.startswith("#")
                    or "://" in target
                    or target.startswith("mailto:")
                ):
                    continue
                target_path = target.split("#", 1)[0]
                if not target_path:
                    continue
                resolved = (full_path.parent / target_path).resolve()
                if not resolved.exists():
                    findings.append(
                        route.Finding(
                            "major",
                            path,
                            lineno,
                            "docs/broken-link",
                            f"relative link target does not exist: {target}",
                        )
                    )
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = route.check_parser("Check changed Rivus Markdown documentation.")
    args = parser.parse_args(argv)
    selection = route.select("docs", args)
    paths = [c.path for c in selection.changes if c.status != "D"]
    if not paths:
        print("docs: no changed files")
        return 0

    findings: list[route.Finding] = []
    for path in paths:
        findings.extend(check_file(path))
    return route.report("docs", selection.relevant(findings))


if __name__ == "__main__":
    raise SystemExit(main())
