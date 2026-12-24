# Project skills

This directory is the single source for Rivus's project skills. Codex, Cursor, and Gemini CLI discover `.agents/skills/` directly; Claude Code discovers the same directories if symlinked under `.claude/skills/`. Repository-wide agent guidance lives in [AGENTS.md](../../AGENTS.md).

## Area skills and workflow skills

An area skill owns part of the repository. It tells an agent what to read before changing those files and checks the change afterwards, so the same rules hold when writing and reviewing.

| Skill | Owns |
|---|---|
| [code](code/SKILL.md) | `include/`, `src/`, `python/`, `tests/`, `examples/`, `benchmarks/`, `.github/`, `CMakeLists.txt`, `setup.py`, `pyproject.toml` |
| [docs](docs/SKILL.md) | `docs/`, `README.md` |

A workflow skill acts on a pull request and uses the area skills.

| Skill | Does |
|---|---|
| [create-pr](create-pr/SKILL.md) | writes and lints a PR title and description after the area checks pass |
| [review-pr](review-pr/SKILL.md) | reviews a PR, runs the check of every area it touches, and optionally posts a GitHub review |
| [code-aesthetic-review](code-aesthetic-review/SKILL.md) | audits code style, naming consistency, redundant logic, and module boundaries against classic standards and Rivus patterns |
| [bench-dataplane](bench-dataplane/SKILL.md) | runs Rivus's lightweight, platform-agnostic 1-node/2-node core data-plane benchmark comparing Pure L1 vs Rivus across standard shapes and sharding modes |

## The area skill contract

Every area skill has the same shape so `route.py`, `create-pr`, and `review-pr` work with any of them:

- **`paths:`** in the frontmatter is a YAML block list of repo-relative globs the skill owns (`*` within one directory, `**` across directories).
- **Write** says what to read before editing and points to design/architecture rules.
- **Check** is `check.py`, run as `python3 .agents/skills/<area>/check.py [--base REF] [--all-lines] [FILE ...]`. With no files it checks the area's changed and untracked files against `--base`.

## Findings

Every check prints one finding per line, most severe first, followed by a summary line:

```text
<severity> <path>[:<line>] <rule>: <message>
```

Severities:
- **critical**: wrong results, crash, deadlock, data/memory corruption, DMA use-after-free, or broken build.
- **major**: violation of an architecture boundary or area rule, or missing test/doc update for a public change.
- **minor**: local polish such as naming, formatting, or wording.

A check exits 1 when it reports a `critical` or `major` finding.

## Route a change

```bash
python3 .agents/skills/route.py list    # touched areas, SKILL.md to read, and their files
python3 .agents/skills/route.py check   # run each touched area's check
```
