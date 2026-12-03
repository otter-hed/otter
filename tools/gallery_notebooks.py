"""Build notebook launchers for the same file-backed gallery entry points.

Scientific functions must not be copied into an interactive ``__main__``:
spawn-based workers and producer file hashes require an actual Python file.
Notebook execution streams that file's output using the kernel interpreter.
"""
from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import zipfile


def run_script(root: Path, relative: str, *, cwd: Path | None = None) -> None:
    """Run a gallery script and forward failures and progress."""
    root = root.resolve()
    script = (root / relative).resolve()
    if not script.is_relative_to(root) or not script.is_file():
        raise FileNotFoundError(f"Missing gallery script: {relative}")
    with subprocess.Popen(
        [sys.executable, "-u", str(script)], cwd=cwd or root,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
        start_new_session=(os.name != "nt"),
    ) as process:
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
            status = process.wait()
        except BaseException:
            # An interrupted MD notebook must not leave its MPI job running.
            if os.name != "nt":
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            else:
                # Windows has no POSIX process groups. Target this child's
                # process tree, not just its Python parent (AA/MPI workers).
                try:
                    subprocess.run(
                        ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                        check=False, timeout=5,
                    )
                except (OSError, subprocess.TimeoutExpired):
                    process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                if os.name != "nt":
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
                process.wait()
            raise
    if status:
        raise subprocess.CalledProcessError(status, process.args)


def notebook_bytes(script: Path) -> bytes:
    """Expose the editable source and run it as a file for spawn-based workers."""
    cells = [
        {"cell_type": "markdown", "id": "instructions", "metadata": {},
         "source": "Run the cells with the Python kernel containing Otter. Edit the User input "
                   "section in the script cell. Results are saved in the working directory."},
    ]

    def code_cell(name, source):
        cells.append({"cell_type": "code", "id": name, "metadata": {},
                      "execution_count": None, "outputs": [], "source": source})

    code_cell("setup", "from pathlib import Path\nfrom tempfile import TemporaryDirectory\n"
              "workspace = TemporaryDirectory()\n"
              f"script_file = Path(workspace.name) / {script.name!r}")
    code_cell("example", '%%writefile "{script_file}"\n' + script.read_text(encoding="utf-8"))
    code_cell("run", "import os\nimport signal\nimport subprocess\nimport sys\n\n"
              + inspect.getsource(run_script)
              + "\nrun_script(script_file.parent, script_file.name, cwd=Path.cwd())")
    payload = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                   "name": "python3"}},
        "cells": cells,
    }
    return (json.dumps(payload, indent=2) + "\n").encode()


def prepare_downloads(app, exception) -> None:
    """Update generated notebooks and ZIPs after Sphinx-Gallery copies them."""
    if exception is not None or app.builder.format != "html":
        return
    root = Path(app.srcdir).resolve().parents[1]
    pages = [*(root / "examples/runners").glob("plot_*.py"),
             *(root / "benchmarks/runners/gallery").glob("plot_*.py")]
    destinations = [Path(app.srcdir) / "gen_examples",
                    Path(app.srcdir) / "benchmarks/gen_benchmarks",
                    Path(app.outdir) / "_downloads"]
    for source in pages:
        payload = notebook_bytes(source)
        for directory in destinations:
            for notebook in directory.rglob(source.stem + ".ipynb"):
                notebook.write_bytes(payload)
            for archive in directory.rglob("*.zip"):
                with zipfile.ZipFile(archive) as handle:
                    if source.stem + ".ipynb" not in handle.namelist():
                        continue
                    members = [(item, payload if item.filename == source.stem + ".ipynb"
                                else handle.read(item)) for item in handle.infolist()]
                with zipfile.ZipFile(archive, "w") as handle:
                    for item, data in members:
                        handle.writestr(item, data)
