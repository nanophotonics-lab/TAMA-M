"""The pure distribution can be imported without Meep installed."""

import subprocess
import sys
import textwrap


def run(code):
    subprocess.run([sys.executable, "-c", textwrap.dedent(code)], check=True)


def test_import_without_meep():
    run("""
        import importlib.abc
        import importlib.util
        import sys

        class BlockMeep(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] == 'meep':
                    raise ModuleNotFoundError('unavailable engine', name=fullname)

        sys.meta_path.insert(0, BlockMeep())
        import tama_m
        assert not {'tama', 'tama_meep', 'tama_meep_native'} & sys.modules.keys()
        assert not {'meep', 'numpy'} & sys.modules.keys()
        assert 'TDAObjective' in dir(tama_m)
        assert tama_m.native_sampler_available() is False
        assert not hasattr(tama_m, 'get_backend')
        assert 'get_backend' not in tama_m.__all__
        assert importlib.util.find_spec('tama_m.backends') is None
        try:
            tama_m.FieldTarget
        except ModuleNotFoundError as exc:
            assert exc.name == 'meep', exc
            assert 'requires pymeep' in str(exc), exc
        else:
            raise AssertionError('missing Meep must fail')
        try:
            tama_m.nonexistent_attribute
        except AttributeError:
            pass
        else:
            raise AssertionError('unknown attribute must fail')
        assert callable(tama_m.periodic_conic_filter)
        assert 'meep' not in sys.modules
        assert not {'tama', 'tama_meep', 'tama_meep_native'} & sys.modules.keys()
    """)


def test_unrelated_dependency_error_is_not_hidden():
    run("""
        import importlib.abc
        import sys

        class BlockNumpy(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == 'numpy':
                    raise ModuleNotFoundError('original dependency failure', name=fullname)

        sys.meta_path.insert(0, BlockNumpy())
        import tama_m
        try:
            tama_m.periodic_conic_filter
        except ModuleNotFoundError as exc:
            assert exc.name == 'numpy'
            assert str(exc) == 'original dependency failure'
        else:
            raise AssertionError('unrelated dependency error was hidden')
    """)


def test_native_sampler_import_guard_raises_clear_missing_extension_error():
    run("""
        import importlib
        import importlib.abc
        import sys

        class BlockNative(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] == 'tama_m_native':
                    raise ModuleNotFoundError('unavailable extension', name=fullname)

        sys.meta_path.insert(0, BlockNative())
        import tama_m
        assert tama_m.native_sampler_available() is False
        try:
            importlib.import_module('tama_m.native_sampler')
        except ImportError as exc:
            assert 'native sampler extension is not built' in str(exc)
            assert 'install tama-m-native' in str(exc).lower()
        else:
            raise AssertionError('missing native extension must fail')
        assert not {'tama', 'tama_meep', 'tama_meep_native'} & sys.modules.keys()
    """)
