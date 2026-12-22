"""Setuptools entry point for the placeholder ``pyqsw`` distribution.

All PEP 621 metadata lives in ``pyproject.toml``.  This file only declares
package discovery and excludes the non-shipped testing tree, mirroring the
PyQCU packaging conventions.
"""

from setuptools import find_packages, setup

setup(
    packages=find_packages(
        include=["pyqsw", "pyqsw.*"],
        exclude=["pyqsw.testing", "pyqsw.testing.*"],
    ),
    zip_safe=False,
)
