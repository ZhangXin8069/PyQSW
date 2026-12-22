"""Sphinx configuration for the English PyQSW site.

This file deliberately avoids importing pyqsw: the site documents the public
placeholder package interfaces and can be built before the package is
installed.
"""

project = "PyQSW"
copyright = "2026, ZhangXin8069"
author = "ZhangXin8069"

version = "0.0"
release = "0.0.1"

extensions = ["myst_parser"]
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
master_doc = "index"

html_theme = "sphinx_rtd_theme"
exclude_patterns = ["_build"]
