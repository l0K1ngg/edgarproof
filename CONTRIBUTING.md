# Contributing

Thanks for helping. Bug reports with a minimal reproduction, new golden-set questions with
verbatim evidence, and ablations are especially welcome.

## Setup

```bash
uv sync --all-groups --all-extras
uv run pre-commit install
make check        # ruff format --check, ruff check, mypy --strict, pytest (fully offline)
```

## Ground rules

- Tests never touch the network: a socket guard enforces it. Use `FakeLLM` (scripted by
  prompt marker), `HashEmbedding` and the fixture filing in `tests/fixtures/`.
- Keep `mypy --strict` and ruff clean. Public functions get type hints and a docstring.
- Every retrieval or agent change that could affect quality should come with a before/after
  run of `edgarproof eval retrieval` (and `edgarproof eval generation` when it touches the agent),
  including negative results.
- Golden-set entries must quote the filing **verbatim**. `eval/build_golden.py` fails if a
  quote cannot be located. Never paraphrase gold evidence.
- Use conventional commit messages (`feat:`, `fix:`, `docs:`...) and update `CHANGELOG.md`.
