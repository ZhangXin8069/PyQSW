# Supplement

## Repository layout

- `pyqsw/` — package and CLI (with `einsum/` and `qsw/` modules).
- `cpp/` — Sunway SW64 native backend C sources (`cpp/einsum`, `cpp/qsw`).
- `pyqsw/testing/` — non-shipped tests.
- `docs/en/`, `docs/zh/` — bilingual Sphinx sources for Read the Docs.
- `skills/` — project skills (`form`, `pyqsw-env-switp`).
- `refer/git-rep/` — pinned public reference submodules.
- `logs/` — task logs and phase reports.

## Release and documentation configuration

The distribution is prepared with `pyproject.toml`, `setup.py`, and
`MANIFEST.in`. The two documentation sites are configured per language with
`docs/en/.readthedocs.yaml` and `docs/zh/.readthedocs.yaml`; the repository
root intentionally has no `.readthedocs.yaml`. The Read the Docs project uses
the `pyqsw` slug, and the Chinese translation is added in the Read the Docs
web interface.

## Version synchronization

When the release version changes, update `pyproject.toml`,
`pyqsw/__init__.py`, both `docs/en/conf.py` and `docs/zh/conf.py`, and the
version references in `overview.md` and `install.md`.

## License

MIT.
