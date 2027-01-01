"""Compatibility for archived experiments. New code imports crrl directly."""
from importlib import import_module
from importlib.abc import Loader, MetaPathFinder
from importlib.util import find_spec, spec_from_loader
import sys


class _LegacyImports(MetaPathFinder, Loader):
    """Share the original modules, including dataclasses and registries."""

    @staticmethod
    def _canonical(name):
        return 'crrl.' + name.removeprefix('crrlv2.')

    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith('crrlv2.'):
            spec = find_spec(self._canonical(fullname))
            if spec is not None:
                return spec_from_loader(fullname, self, origin=spec.origin,
                                        is_package=spec.submodule_search_locations is not None)

    def exec_module(self, module):
        name = module.__name__
        sys.modules[name] = import_module(self._canonical(name))

    def get_code(self, fullname):
        # Archived scripts also run python -m crrlv2.snapshot.
        spec = find_spec(self._canonical(fullname))
        return spec.loader.get_code(spec.name)


if __name__ == '__main__':
    from crrl.__main__ import main
    main()
else:
    sys.meta_path.insert(0, _LegacyImports())
    sys.modules[__name__] = import_module('crrl')
