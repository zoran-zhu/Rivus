# Posting a PR Review to GitHub

Only run this when the user explicitly asks to post or update a GitHub review.

1. Write the review JSON payload:
   ```json
   {
     "event": "COMMENT",
     "body": "### Verdict\n...",
     "comments": [
       {"path": "python/rivus/transport.py", "line": 42, "body": "<inline comment>"},
       {"path": "cpp/src/transport_runtime.cpp", "start_line": 10, "line": 12, "body": "<inline comment>"}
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
