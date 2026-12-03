"""Sphinx configuration for the Otter documentation."""

from __future__ import annotations

from inspect import Parameter, signature
from pathlib import Path
import os
import posixpath
import re
import sys

from docutils import nodes
from sphinx_gallery.sorting import FileNameSortKey

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = PROJECT_ROOT / "src"
PACKAGE_ROOT = SOURCE_ROOT / "otter"

# Always document this checkout, even when another editable Otter install is
# active in the Sphinx environment.
sys.path[:0] = [str(SOURCE_ROOT), str(PROJECT_ROOT)]

project = "Otter"
author = "Chongbing Qu (瞿崇兵), Julian Lütgert, and Dominik Kraus"
copyright = "2026, Chongbing Qu (瞿崇兵)"

from otter import __version__
from otter.electronic import FullExternalConfig

release = __version__
version = release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_gallery.gen_gallery",
    "sphinxcontrib.bibtex",
]

source_suffix = {".rst": "restructuredtext"}
root_doc = "index"
language = "en"
templates_path = ["_templates"]
exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    "sg_execution_times.rst",
    "**/sg_execution_times.rst",
]

autosummary_generate = True
autosummary_context = {
    "aa_parameters": [
        (
            p.name,
            p.annotation,
            None if p.default is Parameter.empty else repr(p.default),
        )
        for p in signature(FullExternalConfig).parameters.values()
    ],
}
autoclass_content = "both"
autodoc_default_options = {
    "show-inheritance": True,
}

napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_use_param = True
napoleon_use_rtype = False

# Sphinx-Gallery's documented sorting key is a callable class and is therefore
# intentionally not serialised into Sphinx's environment cache.
suppress_warnings = ["config.cache"]


sphinx_gallery_conf = {
    "examples_dirs": ["../../examples/runners", "../../benchmarks/runners/gallery"],
    "gallery_dirs": ["gen_examples", "benchmarks/gen_benchmarks"],
    "filename_pattern": r"plot_",
    "reference_url": {"otter": None},
    "within_subsection_order": FileNameSortKey,
    "backreferences_dir": "gen_modules/backreferences",
    "doc_module": ("otter",),
    "remove_config_comments": True,
    # Downloaded scripts calculate from physical inputs by default. Building
    # documentation must not launch AA/MD jobs or require numerical archives.
    # Reviewed figures and terminal output are presentation-only RST assets.
    "plot_gallery": False,
    "min_reported_time": float("inf"),
}

bibtex_bibfiles = [str(PACKAGE_ROOT / "literature.bib")]
bibtex_default_style = "unsrt"
bibtex_reference_style = "author_year"

html_theme = "sphinx_rtd_theme"
html_title = f"Otter {release} documentation"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_additional_pages = {
    "gen_examples/plot_carbon_resonance_dos": "moved_benchmark.html",
}
html_theme_options = {
    "collapse_navigation": False,
    "navigation_depth": 4,
    "sticky_navigation": True,
}


# Stable external type links also work in offline documentation builds.
_ARRAY = "https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html"
_MAPPING = (
    "https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping"
)
_TYPE_URLS = {
    "pathlib.Path": "https://docs.python.org/3/library/pathlib.html#pathlib.Path",
    "collections.abc.Sequence": "https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence",
    "collections.abc.Iterator": "https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterator",
    "ndarray": _ARRAY,
    "numpy.ndarray": _ARRAY,
    "array_like": "https://numpy.org/doc/stable/glossary.html#term-array_like",
    "mapping": _MAPPING,
    "collections.abc.Mapping": _MAPPING,
}


def link_external_type(app, env, node, content):
    if node.get("refdomain") == "py" and node["reftype"] == "class":
        url = _TYPE_URLS.get(node["reftarget"])
        if url:
            return nodes.reference("", "", content, refuri=url, internal=False)
    return None


def link_source_to_documented_names(app, pagename, templatename, context, doctree):
    """Use the documented object anchor for viewcode links to re-exported functions."""
    if pagename.startswith(("gen_examples/plot_", "benchmarks/gen_benchmarks/plot_")):
        context["sourcename"] = ""
        return
    if not pagename.startswith("_modules/") or "body" not in context:
        return
    objects = list(app.env.domains.python_domain.get_objects())

    def resolve(match):
        page, fragment = match.groups()
        doc = posixpath.normpath(posixpath.join(posixpath.dirname(pagename), page))
        name = fragment.rsplit(".", 1)[-1]
        anchors = {anchor for fullname, _, _, docname, anchor, _ in objects
                   if docname + ".html" == doc and fullname.rsplit(".", 1)[-1] == name}
        if len(anchors) == 1:
            return f'<a class="viewcode-back" href="{page}#{anchors.pop()}">'
        return match.group()

    context["body"] = re.sub(r'<a class="viewcode-back" href="([^"#]+)#([^"]+)">',
                             resolve, context["body"])


def read_gallery_page(app, docname, source):
    """Render the scientific narrative and link the runner supplied by Sphinx-Gallery."""
    narratives = {
        "gen_examples": PROJECT_ROOT / "docs/examples",
        "benchmarks/gen_benchmarks": PROJECT_ROOT / "benchmarks/examples",
    }
    directory, _, name = docname.rpartition("/")
    if directory in narratives and name.startswith("plot_"):
        rst = narratives[directory] / f"{name}.rst"
        include = Path(os.path.relpath(rst, Path(app.srcdir) / directory)).as_posix()
        label = f"{docname.replace('/', '_')}.py"
        source[0] = f""".. _sphx_glr_{label}:

.. include:: {include}

.. _sphx_glr_download_{label}:

Reproduce this result
---------------------

.. container:: otter-runner-download

   :download:`Download reproduction script <{name}.py>`

.. code-block:: bash

   python {name}.py
"""
    elif docname == "user_guide/reproducing_galleries":
        rows = []
        for gallery, pages in narratives.items():
            app.env.note_dependency(pages)
            for page in sorted(pages.glob("plot_*.rst")):
                app.env.note_dependency(page)
                title = page.read_text(encoding="utf-8").splitlines()[0]
                target = f"/{gallery}/{page.stem}"
                rows.append(f"   * - :doc:`{title} <{target}>`\n"
                            f"     - :download:`Notebook <{target}.ipynb>`\n"
                            f"     - :download:`ZIP <{target}.zip>`")
        source[0] = source[0].replace(".. gallery-download-table", "\n".join(rows))


def setup(app):
    from tools.gallery_notebooks import prepare_downloads
    # Run after gallery/download generation, without executing any example.
    app.connect("source-read", read_gallery_page)
    app.connect("build-finished", prepare_downloads, priority=900)
    app.connect("missing-reference", link_external_type)
    app.connect("html-page-context", link_source_to_documented_names)
