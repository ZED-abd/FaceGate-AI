"""Smoke tests confirming package imports and app.py syntax without CV/TF runtime."""

from __future__ import annotations

from pathlib import Path
import py_compile

import facegate


def test_package_exports_available() -> None:
    assert hasattr(facegate, "AppConfig")
    assert hasattr(facegate, "match_embedding")
    assert hasattr(facegate, "sanitize_person_name")


def test_app_py_compiles_cleanly() -> None:
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    py_compile.compile(str(app_path), doraise=True)
