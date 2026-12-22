#!/usr/bin/env python3
"""Check changed Rivus code: formatting, lint, package layout, and boundary rules.

Usage::

    python3 .agents/skills/code/check.py            # files changed against base
    python3 .agents/skills/code/check.py FILE ...
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import route  # noqa: E402

PY_FORBIDDEN_RE = re.compile(r"^\s*(?:from|import)\s+(?:sglang|vllm)\b")
CPP_FORBIDDEN_RE = re.compile(r'#\s*include\s*[<"](?:sgl_kernel|tvm/ffi)/')
CPP_CORE_CUDA_TORCH_RE = re.compile(
    r'#\s*include\s*[<"](?:torch/|ATen/|c10/|cuda(?:_runtime(?:_api)?|_fp16|_bf16)?\.h)'
)
CPP_CORE_BACKEND_OR_BINDING_RE = re.compile(
    r'#\s*include\s*[<"](?:rivus/backends/|pybind11/)'
)
CUDA_EXTS = {".cu", ".cuh"}
CPP_EXTS = {".h", ".hpp", ".c", ".cc", ".cpp", ".cu", ".cuh"}


def check_ruff(py_paths: list[str]) -> list[route.Finding]:
    if not py_paths:
        return []
    if not shutil.which("ruff"):
        print("skipped: ruff is not installed (pip install ruff)")
        return []
    findings: list[route.Finding] = []
    check = subprocess.run(
        ["ruff", "check", "--output-format=concise", *py_paths],
        cwd=route.REPO_ROOT,
        capture_output=True,
        text=True,
    )
    if check.returncode != 0:
        print(check.stdout + check.stderr)
        findings.append(
            route.Finding(
                "major",
                py_paths[0],
                None,
                "code/ruff",
                "ruff check failed on changed Python files (see output above)",
            )
        )
    fmt = subprocess.run(
        ["ruff", "format", "--check", *py_paths],
        cwd=route.REPO_ROOT,
        capture_output=True,
        text=True,
    )
    if fmt.returncode != 0:
        print(fmt.stdout + fmt.stderr)
        findings.append(
            route.Finding(
                "major",
                py_paths[0],
                None,
                "code/ruff",
                "ruff format --check failed (run `ruff format`)",
            )
        )
    return findings


def check_clang_format(cpp_paths: list[str]) -> list[route.Finding]:
    if not cpp_paths:
        return []
    if not shutil.which("clang-format"):
        print("skipped: clang-format is not installed")
        return []
    findings: list[route.Finding] = []
    for path in cpp_paths:
        result = subprocess.run(
            ["clang-format", "--dry-run", "--Werror", path],
            cwd=route.REPO_ROOT,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            findings.append(
                route.Finding(
                    "minor",
                    path,
                    None,
                    "code/clang-format",
                    "formatting differs from clang-format",
                )
            )
    return findings


def check_boundaries(paths: list[str]) -> list[route.Finding]:
    findings: list[route.Finding] = []
    for path in paths:
        if path.startswith("python/rivus/") and path.endswith(".py"):
            lines = (route.REPO_ROOT / path).read_text(encoding="utf-8").splitlines()
            for lineno, line in enumerate(lines, 1):
                if PY_FORBIDDEN_RE.search(line):
                    findings.append(
                        route.Finding(
                            "critical",
                            path,
                            lineno,
                            "code/boundary",
                            "core python/rivus/ must not import inference engines (move integration to examples/)",
                        )
                    )
        elif path.startswith(("include/", "src/")) and Path(path).suffix in CPP_EXTS:
            p = Path(path)
            is_cuda_kernel = path.startswith("src/kernels/cuda/")
            is_ascend_kernel = path.startswith("src/kernels/ascend/")
            is_device_kernel = is_cuda_kernel or is_ascend_kernel
            is_core_cpp = path.startswith("src/core/") or (
                path.startswith("include/rivus/")
                and not path.startswith("include/rivus/backends/")
            )
            if p.suffix in CUDA_EXTS and not is_cuda_kernel:
                findings.append(
                    route.Finding(
                        "critical",
                        path,
                        None,
                        "code/boundary",
                        "CUDA sources must live under src/kernels/cuda/ (never inside include/, src/core/, or src/backends/)",
                    )
                )
            lines = (route.REPO_ROOT / path).read_text(encoding="utf-8").splitlines()
            for lineno, line in enumerate(lines, 1):
                if CPP_FORBIDDEN_RE.search(line):
                    findings.append(
                        route.Finding(
                            "critical",
                            path,
                            lineno,
                            "code/boundary",
                            "include/ and src/ must not include sgl_kernel or tvm/ffi headers",
                        )
                    )
                elif not is_device_kernel and CPP_CORE_CUDA_TORCH_RE.search(line):
                    findings.append(
                        route.Finding(
                            "critical",
                            path,
                            lineno,
                            "code/boundary",
                            "non-kernel include/ and src/ must remain pure C++20 (keep PyTorch/CUDA includes under src/kernels/)",
                        )
                    )
                elif is_core_cpp and CPP_CORE_BACKEND_OR_BINDING_RE.search(line):
                    findings.append(
                        route.Finding(
                            "critical",
                            path,
                            lineno,
                            "code/boundary",
                            "core headers and src/core/ must not include optional backends or pybind11",
                        )
                    )
    return findings


def check_python_init() -> list[route.Finding]:
    pkg_root = route.REPO_ROOT / "python" / "rivus"
    if not pkg_root.is_dir():
        return []
    findings: list[route.Finding] = []
    for directory in sorted({p.parent for p in pkg_root.rglob("*.py")}):
        if directory.name == "__pycache__":
            continue
        if not (directory / "__init__.py").exists():
            rel = directory.relative_to(route.REPO_ROOT).as_posix()
            findings.append(
                route.Finding(
                    "major",
                    rel,
                    None,
                    "code/init",
                    "directory under python/rivus/ has Python files but no __init__.py",
                )
            )
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = route.check_parser("Check changed Rivus code.")
    args = parser.parse_args(argv)
    selection = route.select("code", args)
    paths = [c.path for c in selection.changes if c.status != "D"]
    if not paths:
        print("code: no changed files")
        return 0

    existing = [p for p in paths if (route.REPO_ROOT / p).is_file()]
    py_paths = [p for p in existing if p.endswith(".py")]
    cpp_paths = [p for p in existing if Path(p).suffix in CPP_EXTS]

    findings: list[route.Finding] = []
    findings.extend(check_ruff(py_paths))
    findings.extend(check_clang_format(cpp_paths))
    findings.extend(check_boundaries(existing))
    findings.extend(check_python_init())
    return route.report("code", selection.relevant(findings))


if __name__ == "__main__":
    raise SystemExit(main())
