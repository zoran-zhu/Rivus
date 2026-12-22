---
name: create-pr
description: Open a GitHub pull request for Rivus, or fix an existing one — checks the PR title against Conventional Commits, writes a concise description, and lints both before pushing. Use when asked to create/open/submit a PR, write or rewrite a PR description, or fix a PR title or body.
---

# Create a PR

Write the title and description, then **run the linter before posting**:

```bash
python3 .agents/skills/create-pr/lint_pr.py lint \
    --title "feat(core): add bounds check for source addresses" \
    --body-file /tmp/pr-body.md
```

Exit code 1 means at least one ERROR — fix it and re-run.

## 1. Gather facts before writing

Read the actual diff instead of relying on memory:

```bash
git log --oneline origin/main..HEAD
git diff --stat origin/main...HEAD
```

Then run the area checks on every area the branch touches:

```bash
python3 .agents/skills/route.py check
```

## 2. Title

```text
<type>(<scope>): <description>
```

- **type**: `feat`, `fix`, `docs`, `style`, `refactor`, `test`, `chore`, `perf`, `build`, `ci`, `revert`.
- **scope**: component touched — e.g. `core`, `backends`, `kernels`, `transport`, `store`, `rate-policy`, `pd`, `examples`, `docs`, `build`. Optional; drop it rather than inventing a vague one.
- **description**: ≤ 50 characters, imperative, lowercase start, plain ASCII, no trailing period.

## 3. Body

Generate a clean skeleton:

```bash
python3 .agents/skills/create-pr/lint_pr.py template > /tmp/pr-body.md
```

Fill in all six headings (`Description`, `Motivation and Context`, `How has this been tested?`, `Additional information`, `Types of changes`, `Checklist:`). Include the exact test commands and outcomes (e.g. `ctest`, `pytest`, microbench numbers, `python3 .agents/skills/route.py check`).

## 4. Lint, then create

```bash
python3 .agents/skills/create-pr/lint_pr.py lint \
    --title "$TITLE" --body-file /tmp/pr-body.md
gh pr create --base main --title "$TITLE" --body-file /tmp/pr-body.md
```
