---
name: docs
description: "Rivus Markdown documentation in docs/ and README.md: read before writing or editing docs, then check links, accuracy, and consistency."
paths:
  - docs/**
  - README.md
---

# Docs

Rivus documentation is written in plain Markdown under `docs/` and `README.md`.

## Write

1. Verify every class name, method signature, file path, flag, and command against the actual code.
2. Keep prose concise and concrete: state the conclusion or contract first, then explain how components interact.
3. Keep all relative Markdown links valid and avoid leaving unresolved `TODO`/`TBD`/`FIXME` markers in published docs.
4. Run the check below after editing.

## Check

```bash
python3 .agents/skills/docs/check.py              # docs changed against base
python3 .agents/skills/docs/check.py FILE ...
```

| Rule | Severity | Reports |
|---|---|---|
| `docs/broken-link` | major | a relative Markdown link `[text](target)` whose target file does not exist |
| `docs/stale-name` | major | retired pre-rename identifiers (`RivelCache`, `RivusEngine`, `ReceiveRingTarget`, `PDTransferBuffer`, `PDLayerProgress`, `RailPacer`) |
| `docs/no-todo` | minor | unfinished `TODO`, `TBD`, or `FIXME` markers in changed lines |

Then review changed pages manually:
- [ ] Every documented API signature, struct field, and CLI/build command matches the repository.
- [ ] Code examples and diagrams match the current implementation.
