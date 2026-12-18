# Posting a PR Review to GitHub

Only run this when the user explicitly asks to post or update a GitHub review.

1. Generate the main-comment skeleton and write the review JSON payload:
   ```bash
   python3 .agents/skills/review-pr/lint_review.py template
   ```
   ```json
   {
     "event": "COMMENT",
     "body": "**Approve** · no findings · head `1234567` · base `main@abcdef0`\n\nReady to merge.\n\n### Reproduction\n\n- Result: **Passed** — ctest 6/6 and pytest passed.\n- Setup: local CPU + GPU dev machine.\n\n### Findings\n\nNo findings.\n",
     "comments": [
       {"path": "python/rivus/transport.py", "line": 42, "body": "<inline comment>"},
       {"path": "csrc/runtime/transport_runtime.cpp", "start_line": 10, "line": 12, "body": "<inline comment>"}
     ]
   }
   ```
2. Lint against the live PR diff before posting:
   ```bash
   python3 .agents/skills/review-pr/lint_review.py lint --repo <owner/repo> --pr "$N" /tmp/review.json
   ```
3. Post (or update an existing review body):
   ```bash
   python3 .agents/skills/review-pr/lint_review.py post --repo <owner/repo> --pr "$N" /tmp/review.json
   ```

Each inline comment should be self-contained: state the concrete problem, why it matters, a suggested fix, and the exact line/command evidence.
