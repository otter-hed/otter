"""Recorded gallery output updates without executing expensive source."""
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize(("script", "archive", "record"), [
    ("plot_bethkenhagen_et_al_2020_carbon_ionization",
     "carbon_ionization_levels", "example_scan"),
    ("plot_doppner_2023_be_ionization", "doppner_2023_be_ionization", "display_scan"),
])
def test_ionization_plot_refresh_reads_release_scan(
    script, archive, record, tmp_path, monkeypatch
):
    import json
    from otter.io import files
    from tools import render_recorded_gallery as renderer

    directory = renderer.ROOT / "benchmarks/baselines" / archive
    source = json.loads((directory / "manifest.json").read_text())[record]
    monkeypatch.setattr(renderer, "DESTINATION", tmp_path)

    class ScanRequested(Exception):
        pass

    def check_scan(path, *, sha256):
        assert path == directory / source["data_file"]
        assert sha256 == source["data_sha256"]
        raise ScanRequested

    monkeypatch.setattr(files, "load_npz", check_scan)
    with pytest.raises(ScanRequested):
        renderer.render_page(renderer.ROOT / "benchmarks/runners/gallery" / f"{script}.py")


def test_recorded_output_refreshes_without_solver_or_npz(tmp_path):
    pytest.importorskip("sphinx_gallery")
    pytest.importorskip("sphinx")
    import html as html_text
    import re
    from urllib.parse import unquote

    root = Path(__file__).resolve().parents[1]
    source, examples, build = tmp_path / "source", tmp_path / "examples/runners", tmp_path / "html"
    narrative = tmp_path / "docs/examples/plot_values.rst"
    for directory in (source, examples, narrative.parent):
        directory.mkdir(parents=True)
    (source / "conf.py").write_text(
        f"import sys\nsys.path[:0] = [{str(root)!r}, {str(root / 'src')!r}]\n"
        "from docs.source import conf as otter_docs\n"
        f"otter_docs.PROJECT_ROOT = otter_docs.Path({str(tmp_path)!r})\n"
        "extensions=['sphinx_gallery.gen_gallery']\nmaster_doc='index'\n"
        "sphinx_gallery_conf={'examples_dirs':'../examples/runners','gallery_dirs':'gen_examples',"
        "'plot_gallery':False,'download_all_examples':False}\n"
        "def setup(app):\n    app.connect('source-read', otter_docs.read_gallery_page)\n"
    )
    (source / "index.rst").write_text("Test\n====\n\n.. toctree::\n\n   gen_examples/index\n")
    (examples / "README.rst").write_text("Gallery\n=======\n")
    script = examples / "plot_values.py"
    script.write_text('"""Recorded result"""\nraise RuntimeError("solver must not run in docs")\n')
    for value in (1.0, 4.0):
        narrative.write_text(f"Recorded result\n===============\n\nRecorded value {value:.3f}.\n")
        result = subprocess.run([sys.executable, "-m", "sphinx", "-W", "-b", "html",
                                 str(source), str(build)], capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
        page = build / "gen_examples/plot_values.html"
        html = page.read_text()
        assert f"Recorded value {value:.3f}." in html
        assert "solver must not run" not in html
        blocks = [html_text.unescape(re.sub("<[^>]+>", "", block)).strip()
                  for block in re.findall(r"<pre>(.*?)</pre>", html, re.DOTALL)]
        assert blocks == ["python plot_values.py"]
        link, = re.findall(r'href="([^"]*/_downloads/[^"]*/plot_values.py)"', html)
        assert (page.parent / unquote(link)).read_bytes() == script.read_bytes()
    assert not list(tmp_path.rglob("*.npz"))
