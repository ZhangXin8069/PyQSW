"""Sphinx configuration for the Chinese PyQSW site.

This file deliberately avoids importing pyqsw: the site documents the public
placeholder package interfaces and can be built before the package is
installed.
"""

project = "PyQSW（中文文档）"
copyright = "2026, ZhangXin8069"
author = "ZhangXin8069"

version = "0.0"
release = "0.0.1"

extensions = ["myst_parser"]
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
master_doc = "index"
language = "zh_CN"
html_search_language = "zh"

html_theme = "sphinx_rtd_theme"
exclude_patterns = ["_build"]
