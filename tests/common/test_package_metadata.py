import json
from importlib.metadata import (
    PackageNotFoundError,
    distribution,
    files,
    metadata,
    version,
)
from pathlib import Path

import pytest

import tama_m


def test_package_and_distribution_versions_match():
    assert tama_m.__version__ == version("tama-m")


@pytest.mark.parametrize("distribution", ["tama-m", "tama-m-native"])
def test_distribution_license(distribution):
    try:
        package_metadata = metadata(distribution)
    except PackageNotFoundError:
        if distribution == "tama-m-native":
            pytest.skip("The native sampler is an optional distribution")
        raise

    assert package_metadata["License-Expression"] == "GPL-3.0-or-later"
    assert set(package_metadata.get_all("License-File", [])) == {
        "LICENSE",
        "THIRD_PARTY_NOTICES.txt",
    }


def test_wheel_contains_direct_modules_and_license_files():
    package_dir = Path(tama_m.__file__).parent
    assert (package_dir / "py.typed").is_file()
    assert not (package_dir / "backends").exists()
    for name in (
        "tda_objective",
        "broadband_tda_objective",
        "near2far",
        "design_collection",
        "sampling_grid",
        "native_sampler",
    ):
        assert (package_dir / f"{name}.py").is_file()
    installed = distribution("tama-m")
    distribution_files = [str(path) for path in installed.files]
    direct_url = json.loads(installed.read_text("direct_url.json") or "{}")
    if not direct_url.get("dir_info", {}).get("editable", False):
        assert "tama_m/__init__.py" in distribution_files
    assert not any(
        path.startswith(("tama/", "tama_meep/")) for path in distribution_files
    )
    assert any(path.endswith("/licenses/LICENSE") for path in distribution_files)
    assert any(
        path.endswith("/licenses/THIRD_PARTY_NOTICES.txt")
        for path in distribution_files
    )
    assert not any(path.endswith((".so", ".pyd")) for path in distribution_files)


def test_native_wheel_contains_only_renamed_package():
    try:
        distribution_files = [str(path) for path in files("tama-m-native")]
    except PackageNotFoundError:
        pytest.skip("The native sampler is an optional distribution")

    assert "tama_m_native/__init__.py" in distribution_files
    assert not any(path.startswith("tama_meep_native/") for path in distribution_files)


def test_native_dependency_is_optional():
    assert metadata("tama-m").get_all("Provides-Extra") == ["meep"]
    requirements = metadata("tama-m").get_all("Requires-Dist")
    native_requirement = f"tama-m-native=={version('tama-m')};"
    assert any(
        requirement.startswith(native_requirement) for requirement in requirements
    )
    for requirement in requirements:
        if requirement.startswith("tama-m-native"):
            assert "extra ==" in requirement
