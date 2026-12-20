"""Loading files written by neurocuda 0.2.0.

neurocuda 0.2.0 pickled its model classes under the top-level module name ``models`` (``models.IFNeuron`` and so on). That module does not exist
in neurokora, and neurokora does not create it, because a top-level ``models`` would shadow a user's own module. Files written by neurokora record
``neurokora.*`` paths and need nothing from this module.

``trusted_legacy_modules()`` makes the old name resolvable for the duration of a ``with`` block. Unpickling executes code: use it only for files
that you created yourself. A ``state_dict`` saved with ``torch.save(model.state_dict(), path)`` needs none of this
(``torch.load(path, weights_only=True)`` works and the parameter names are unchanged).
"""
import contextlib
import sys

_MISSING = object()


@contextlib.contextmanager
def trusted_legacy_modules():
    """Temporarily register ``neurokora.models`` as the module ``models`` so that neurocuda 0.2.0 pickles resolve."""
    from . import models

    previous = sys.modules.get("models", _MISSING)
    if previous is not _MISSING and previous is not models:
        raise RuntimeError("a different module named 'models' is already imported; refusing to replace it")
    sys.modules["models"] = models
    try:
        yield
    finally:
        if previous is _MISSING:
            sys.modules.pop("models", None)
        else:
            sys.modules["models"] = previous
