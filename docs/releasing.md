# Release checklist

Run these commands from a clean checkout:

```bash
python -m pip install -e '.[dev]'
python -m pytest -W error
python -m mypy
ruff check . && ruff format --check .
python -m build
python -m pip install --force-reinstall --target /tmp/pyac-wheel dist/*.whl
PYTHONPATH=/tmp/pyac-wheel python -c 'import pyac; print(pyac.__version__)'
```

Before a public PyPI release, the maintainer must also:

1. choose and add a `LICENSE` file and corresponding `project.license` metadata;
2. replace the short author name with the desired publication identity;
3. confirm the version and release notes;
4. test the oldest supported Python (3.11), not only the development version;
5. upload to TestPyPI and install the artifact in a fresh environment before
   publishing to PyPI.
