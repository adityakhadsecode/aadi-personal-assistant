import json

from aadi_brain.agent.hermes_install import find_hermes


def make_install(tmp_path, *, stamp=None, pyproject_version="0.0.0"):
    home = tmp_path / "hermes"
    src = home / "hermes-agent"
    src.mkdir(parents=True)
    (src / "run_agent.py").write_text("", encoding="utf-8")
    (src / "pyproject.toml").write_text(f'[project]\nversion = "{pyproject_version}"\n', encoding="utf-8")
    py = home / "tools" / "python-3.14.9+20261021-win32-x64" / "python.exe"
    py.parent.mkdir(parents=True)
    py.write_bytes(b"")
    if stamp is not None:
        (src / "install-stamp.json").write_text(json.dumps(stamp), encoding="utf-8")
    return home


def test_version_comes_from_install_stamp(tmp_path):
    home = make_install(tmp_path, stamp={"baseVersion": "0.23.6", "displayVersion": "0.23.6"})
    found = find_hermes(home)
    assert found is not None
    assert found.version == "0.23.6"
    assert found.python.name == "python.exe"


def test_placeholder_pyproject_version_is_ignored(tmp_path):
    assert find_hermes(make_install(tmp_path)).version is None
    assert find_hermes(make_install(tmp_path / "b", pyproject_version="0.20.4")).version == "0.20.4"


def test_missing_install(tmp_path):
    assert find_hermes(tmp_path / "nothing") is None
