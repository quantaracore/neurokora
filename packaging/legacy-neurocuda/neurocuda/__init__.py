"""Legacy import name for neurokora (compatibility package; contains no implementation).

``import neurocuda`` returns the very same module object as ``import neurokora``, and ``neurocuda.<x>`` resolves to the existing ``neurokora.<x>``
module objects, so classes, ``isinstance`` checks, registries and pickles behave identically under both names. ``neurocuda.__name__`` is therefore
``"neurokora"``. This distribution owns the ``neurocuda/`` directory and nothing else; neurokora does not install it. No ``.pth`` file is used.
"""
import importlib
import importlib.abc
import importlib.util
import sys

_REAL, _ALIAS = "neurokora", "neurocuda"


class _AliasFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Maps neurocuda.<x> onto the already importable neurokora.<x> module object."""

    def __init__(self):
        self._real_specs = {}

    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(_ALIAS + "."):
            return importlib.util.spec_from_loader(fullname, self)
        return None

    def create_module(self, spec):
        module = importlib.import_module(_REAL + spec.name[len(_ALIAS):])
        self._real_specs[spec.name] = module.__spec__
        return module

    def exec_module(self, module):
        # The module object already exists and is fully initialised. The import system has just replaced its __spec__ by the alias
        # spec; put the real one back, so that __spec__.name and __spec__.parent keep agreeing with __name__ and __package__.
        real = self._real_specs.pop(module.__spec__.name, None)
        if real is not None:
            module.__spec__ = real


def _alias_loaded_submodules():
    """Register every already imported neurocuda.<x> under neurokora.<x>.

    Without this, the first ``import neurokora.finetune`` would go through the finder and the import system would then bind the module as
    attribute ``finetune`` of the package, replacing the exported function ``finetune`` (the same for ``verify``).
    """
    prefix = _REAL + "."
    for name, module in list(sys.modules.items()):
        if name.startswith(prefix) and module is not None:
            sys.modules.setdefault(_ALIAS + name[len(_REAL):], module)


if not any(isinstance(finder, _AliasFinder) for finder in sys.meta_path):
    sys.meta_path.insert(0, _AliasFinder())
sys.modules[_ALIAS] = importlib.import_module(_REAL)
_alias_loaded_submodules()
