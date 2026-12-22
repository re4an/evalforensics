# Contributing

Thanks for helping make evaluation claims more honest.

## Ground rules
- **Zero runtime dependencies.** Standard library only, Python >= 3.10.
- **Every statistical method** needs: a docstring with the formula, a
  methodology entry (assumptions + when it misleads + reference), and a
  test against a hand-computed or textbook value.
- **Deterministic.** Seed all randomness; no wall-clock or network input.
- **Honest limitations.** If a method approximates, say so in the output
  and the docs. No silent precision theatre.

## Development
```bash
PYTHONPATH=src python -m unittest discover -s tests
PYTHONPATH=src python simulations/coverage_study.py
PYTHONPATH=src python -m evalforensics.cli demo
```

## Pull requests
Keep them focused: one method or one fix per PR, with tests. Describe the
statistical change and cite the literature it follows.
