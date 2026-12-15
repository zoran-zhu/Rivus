---
name: review-pr
description: Reviews a Rivus pull request for correctness, memory/DMA safety, architecture boundaries, and code quality against AGENTS.md and code/patterns.md, runs area checks and tests, reports concise deduplicated findings with evidence, and optionally posts one GitHub review.
---

# Review a PR

Produce one concise, deduplicated review matching `lint_review.py template` plus `### Inline comments` and `## Check summary (not posted)`. Never edit or push the PR branch; post to GitHub only when the user asks ([posting.md](posting.md)).

Area checks live in [code](../code/SKILL.md) and [docs](../docs/SKILL.md). Read [code/patterns.md](../code/patterns.md) and [reference.md](reference.md) before step 3.

## 1. Set up

```bash
N=<PR number>
git fetch origin main "pull/$N/head:pr-$N"
BASE="origin/main"; PR_HEAD="pr-$N"
SKILLS="$(git rev-parse --show-toplevel)/.agents/skills"

gh pr view "$N" --json title,body,author,headRefOid,commits,files
gh pr checks "$N"
git log --oneline "$BASE..$PR_HEAD"
git diff --stat "$BASE...$PR_HEAD"
```

Check out `$PR_HEAD` in a separate worktree for running checks and tests.

## 2. Design & boundary pass first

Read the PR goal, diff stat, and changed files directly before running scripts:
- Check adherence to [AGENTS.md](../../../AGENTS.md) and [code/patterns.md](../code/patterns.md): single-rank core, zero upstream Mooncake patches, zero inference-engine imports in core, clean resource ownership, and layer-agnostic CUDA kernels.
- Note design findings before running automated checks so scripts do not anchor judgment.

## 3. Run automated checks and tests

```bash
python3 "$SKILLS/review-pr/preflight.py" --base "$BASE"
python3 "$SKILLS/route.py" list --base "$BASE"
python3 "$SKILLS/route.py" check --base "$BASE"
python3 "$SKILLS/create-pr/lint_pr.py" lint --pr "$N"
```

Run C++ unit tests (`ctest`), Python tests (`pytest`), and any affected microbenchmarks when hardware is available.

## 4. Audit through five core invariants

1. **Contract & consumer graph**: `git grep` the entire repo for every renamed/removed API, struct field, env var, or kernel symbol to catch broken untouched consumers or stale docs.
2. **DMA, CUDA stream & memory lifecycle**: trace allocation, registration, transfer, drain, cancellation, and error paths. Verify no buffer is freed or reused before gather workers, RDMA batches, and CUDA kernels finish.
3. **Hostile inputs & failure paths**: test boundary inputs (0 pages, misaligned sizes, epoch mismatch, remote abort, out-of-bounds `SourcePages` address, `tp_group=None` vs `tp_sharded`).
4. **Symmetry across parallel paths**: verify `RivusTransport` / `RivusStore`, Prefix / PD, `tp_sharded` / `replicated`, and C++ / Python bindings agree on layout and error handling.
5. **Non-vacuous checks**: verify area scripts actually matched the changed files and tests fail without the fix.

## 5. Skeptical verification & classification

Treat every candidate finding as a false positive until proven by code trace or test output. Drop candidates below 80% confidence, deduplicate findings sharing one root cause, and classify severities per [README.md § Findings](../README.md#findings).

## 6. Report and post

Format using `python3 "$SKILLS/review-pr/lint_review.py" template`. Stop after reporting unless the user explicitly asks to post to GitHub ([posting.md](posting.md)).
