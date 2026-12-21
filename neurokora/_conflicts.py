"""Detect an old, independent ``neurocuda`` distribution installed next to neurokora.

neurocuda 0.2.0 (the release published before the rename) is a separate implementation. If it is still installed, ``import neurocuda`` loads
that old code and not neurokora, silently. neurokora cannot change that, but it can say so when it is imported.
"""
import warnings

_MESSAGE = (
    "An older, independent 'neurocuda' distribution ({version}) is installed next to neurokora. 'import neurocuda' loads that old code, "
    "not neurokora, and its models and files are not compatible with this release. "
    "To keep the old import name working with neurokora: pip install neurocuda==0.3.0rc4 (the compatibility package). "
    "To drop the old name: pip uninstall neurocuda. See docs/MIGRATION.md."
)


def _old_neurocuda_version():
    try:
        from importlib import metadata
        version = metadata.version("neurocuda")
    except Exception:  # not installed, or metadata unreadable: nothing to report
        return None
    parts = []
    for piece in version.split("."):
        digits = "".join(ch for ch in piece if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
        if not piece.isdigit():
            break
    return version if tuple(parts[:2]) < (0, 3) else None


def warn_if_old_neurocuda():
    """Warn (UserWarning) when neurocuda < 0.3 is installed. Never raises."""
    try:
        version = _old_neurocuda_version()
        if version is not None:
            warnings.warn(_MESSAGE.format(version=version), UserWarning, stacklevel=3)
    except Exception:
        pass
