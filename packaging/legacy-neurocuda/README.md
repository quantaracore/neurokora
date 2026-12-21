# neurocuda: legacy import name for neurokora

`neurocuda` was renamed **neurokora**. The implementation now lives in the `neurokora` package (`import neurokora as nc`).

This distribution is optional. It contains **no implementation**, only a small alias: after `pip install neurocuda`, `import neurocuda` returns the same
module object as `import neurokora` (and `neurocuda.<x>` is `neurokora.<x>`), so existing code, `isinstance` checks and pickles keep working.
It depends on a compatible `neurokora` and owns only the `neurocuda/` directory; `neurokora` works without it.

Upgrading from `neurocuda` 0.2.0 (the earlier, independent release): `pip install neurocuda==0.3.0rc4` replaces the old files and installs `neurokora`.
Do not use `pip install --pre`: it also allows pre-releases of every dependency. The migration guide and the list of known limitations:
https://github.com/quantaracore/neurokora/blob/master/docs/MIGRATION.md

Project: https://github.com/quantaracore/neurokora (experimental research software; MIT licence).

Neurokora is an open-source project of QuantaraCore Technologies LLP, maintained by Krishna Varma. MIT licence; see LICENSE and NOTICE.
