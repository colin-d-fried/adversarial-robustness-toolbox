"""Minimal shim retained for backward compatibility.

All project metadata and configuration now lives in ``pyproject.toml``
(PEP 621). Keep this file so that legacy tooling which invokes
``python setup.py`` continues to work.
"""

from setuptools import setup

setup()
