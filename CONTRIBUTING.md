# Contributing to LLM Hardware Match

Thank you for your interest in contributing to LLM Hardware Match!

## Development Setup

```bash
git clone https://github.com/gitstq/llm-hardware-match.git
cd llm-hardware-match
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Running Tests

```bash
pytest tests/ -v --cov=llm_hardware_match
```

## Code Style

We use `ruff` for linting and `mypy` for type checking:

```bash
ruff check src/
mypy src/llm_hardware_match/
```

## Commit Convention

Please follow [Conventional Commits](https://www.conventionalcommits.org/):

- `feat:` New feature
- `fix:` Bug fix
- `docs:` Documentation changes
- `test:` Test changes
- `refactor:` Code refactoring
- `perf:` Performance improvements

## Pull Request Process

1. Ensure tests pass
2. Update documentation if needed
3. Follow code style guidelines
4. Describe your changes clearly in the PR
