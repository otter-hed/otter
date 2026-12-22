"""Check per-element progress without running long average-atom solves."""

from concurrent.futures import ProcessPoolExecutor
from io import StringIO
import multiprocessing
import os
from threading import Barrier, Event
from types import SimpleNamespace

import numpy as np
import pytest

from otter.electronic import _aa_progress as progress
from otter.electronic import ks_dft, mixture


class Terminal(StringIO):
    def isatty(self):
        return True


def _settings(backend="thread", verbose=True):
    return mixture.MixtureConfig(
        species=["C", "H", "O"],
        counts=[10, 8, 4],
        temperature_ev=10.0,
        rho_g_cc=2.3,
        species_parallel_backend=backend,
        species_parallel_jobs=3,
        aa_overrides={"show_scf_progress": verbose},
    )


def _aa_result(cfg, energy):
    r = np.linspace(0.001, 3, 16)
    return {
        "r": r, "v_full": -np.exp(-r), "mu": 0.1, "zbar": 1.0,
        "stage2_converged": True, "stage2_iters": 5,
        "bound_energy_ha": [[energy]], "bound_fd": [[0.5]],
        "bound_l_list": [0], "full_resonance_peaks": [],
    }


def test_parallel_terminal_keeps_finished_columns_during_retry(monkeypatch):
    join = Barrier(3, timeout=5)
    release_hydrogen = Event()

    class ObservedTerminal(Terminal):
        def write(self, value):
            if "-9.35000" in value and "-18.39000" in value and "Retry" in value:
                release_hydrogen.set()
            return super().write(value)

    screen = ObservedTerminal()
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setattr(
        progress, "get_terminal_size", lambda: os.terminal_size((120, 32)),
    )
    monkeypatch.setattr(progress.sys, "stdout", screen)

    def solve(cfg):
        element = mixture._symbol_key(cfg.element)
        join.wait()
        progress.aa_print("Full SCF stage 2", kind="stage")
        if element == "H":
            progress.aa_iteration(14, 2e-5, 3e-4)
            progress.aa_print("Retry | Full-B3 SCF did not converge", kind="retry")
            assert release_hydrogen.wait(5), "Completed species were not shown"
            progress.aa_print("Full SCF stage 2", kind="stage")
            progress.aa_iteration(2, 4e-6, 8e-7)
        else:
            progress.aa_iteration(4, 2e-7, 3e-8)
        result = _aa_result(cfg, {"C": -9.35, "H": -0.00007, "O": -18.39}[element])
        result["r_ws"] = cfg.r_ws_override_bohr
        if element == "C":
            result["full_resonance_peaks"] = [
                {"l": 1, "peak_ha": 0.0830447, "fwhm_ha": 0.0677836}
            ]
        return result

    monkeypatch.setattr(mixture, "solve_full_only", solve)
    evaluator = mixture._MixtureEvaluator(_settings())
    try:
        result = evaluator.evaluate(np.zeros(2))
    finally:
        evaluator.close()
    assert [aa["bound_energy_ha"][0][0] for aa in result["results"]] == [
        -9.35, -0.00007, -18.39,
    ]
    frames = screen.getvalue().split("\x1b[J")
    assert len(frames) >= 3
    assert any("-9.35000" in f and "-18.39000" in f and "Retry" in f for f in frames)
    for value in ("-9.35000", "-0.00007", "-18.39000", "8.000e-07",
                  "Full-B3 SCF did not converge"):
        assert value in frames[-1]
    rows = frames[-1].splitlines()
    assert "Last reported SCF steps" in rows[0]
    for label in ("Converged", "mu =", "R_WS =", "Zbar =", "Bound levels"):
        assert any(row.count(label) == 3 for row in rows)
    assert any("0.0830447" in row and "0.0677836" in row for row in rows)
    assert all(len(row) < 120 for row in rows)
    header = next(line for line in rows if line.startswith("C "))
    assert [column.strip() for column in header.split("|")] == ["C", "H", "O"]


@pytest.mark.parametrize("is_terminal", [False, True])
def test_redirected_or_narrow_output_labels_each_iteration(
    monkeypatch, is_terminal
):
    stream = Terminal() if is_terminal else StringIO()
    monkeypatch.setattr(progress.sys, "stdout", stream)
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setattr(
        progress, "get_terminal_size", lambda: os.terminal_size((55, 24)),
    )

    def solve(cfg):
        progress.aa_print("Full SCF stage 2", kind="stage")
        progress.aa_iteration(cfg.element, 1e-7, 2e-7)
        return _aa_result(cfg, -0.5)

    monkeypatch.setattr(mixture, "solve_full_only", solve)
    evaluator = mixture._MixtureEvaluator(_settings())
    try:
        evaluator.evaluate(np.zeros(2))
        evaluator.evaluate(np.zeros(2))
    finally:
        evaluator.close()
    report = stream.getvalue()
    assert "\x1b" not in report
    for name, z in (("C", 6), ("H", 1), ("O", 8)):
        rows = [line.split("] ", 1)[1].split() for line in report.splitlines()
                if line.startswith(f"[mixture Trial 1 | Full AA | {name}] ")]
        assert [str(z), "1.000e-07", "2.000e-07"] in rows
        assert any("-0.50000" in row for row in rows)
    assert "Trial 2" not in report


def _process_worker(cfg, send):
    with progress.route_aa_output(lambda kind, text: send((cfg.symbol, kind, text))):
        progress.aa_print("Full SCF stage 2", kind="stage")
        progress.aa_iteration(cfg.iteration, 1e-6, 2e-6)
        progress.aa_print("Converged", kind="result")
    return cfg.symbol


@pytest.mark.parametrize("live", [False, True])
def test_process_progress_transfers_only_output(monkeypatch, live):
    stream = Terminal() if live else StringIO()
    monkeypatch.setattr(progress.sys, "stdout", stream)
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setattr(
        progress, "get_terminal_size", lambda: os.terminal_size((100, 30)),
    )
    configs = [SimpleNamespace(symbol=el, iteration=i, show_scf_progress=True)
               for i, el in enumerate(("H", "C"), start=1)]
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context(
        "spawn",
    )) as pool, progress.mixture_aa_progress(
        "mixture Trial 1", ["H", "C"], configs, pool,
    ) as display:
        assert display.solve(_process_worker, configs, pool) == ["H", "C"]
    output = stream.getvalue()
    if live:
        final = output.split("\x1b[J")[-1].splitlines()
        assert [s.strip() for s in final[1].split("|")] == ["H", "C"]
        assert [s.strip() for s in final[2].split("|")] == ["Converged"] * 2
        assert [s.split()[0] for s in final[-1].split("|")] == ["1", "2"]
    else:
        for symbol in ("H", "C"):
            assert f"[mixture Trial 1 | {symbol}] Converged" in output


def test_solver_failure_stays_associated_with_species(monkeypatch, capsys):
    def fail(cfg):
        raise RuntimeError("AA failed")

    monkeypatch.setattr(mixture, "solve_full_only", fail)
    evaluator = mixture._MixtureEvaluator(_settings())
    try:
        with pytest.raises(RuntimeError, match="AA failed"):
            evaluator.evaluate(np.zeros(2))
    finally:
        evaluator.close()
    output = capsys.readouterr().out
    for name in ("C", "H", "O"):
        assert f"[mixture Trial 1 | Full AA | {name}] Failed | RuntimeError" in output


@pytest.mark.parametrize("mu_mode", ["neutral", "fixed"])
@pytest.mark.parametrize("live", [True, False])
def test_debug_full_keeps_iterations_and_diagnostics(monkeypatch, mu_mode, live):
    """Use the real Full reporting path, without a scattering calculation."""
    stream = Terminal() if live else StringIO()
    monkeypatch.setattr(progress.sys, "stdout", stream)
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setattr(
        progress, "get_terminal_size", lambda: os.terminal_size((180, 40)),
    )
    cfg = ks_dft.KSDTFConfig(
        Z=1, temperature=0.5, mu=0.0, mu_mode=mu_mode, r_ws=1.0, rmax=4.0,
        n_points=48, l_list=np.array([0]), n_states=1, continuum_model="ideal",
        mu_bounds=(-10.0, 10.0), max_iter=3, compute_external=False,
        dn_tol=1e-30, dv_tol=1e-30, verbose=True, debug=True,
    )
    with progress.mixture_aa_progress("Full AA", ["C", "H"], [cfg], None) as view:
        def send(kind, message):
            view.accept(("H", kind, message))

        with progress.route_aa_output(send):
            result = ks_dft.solve_ks_dft_is(cfg)

    last = result["history"][-1]
    frame = stream.getvalue().split("\x1b[J")[-1]
    assert f"{last['dn_rel']:.3e}" in frame
    assert f"{last['dv_rel']:.3e}" in frame
    assert "Q_bound" in frame and "cont_e_max" in frame
    if live:
        assert view.columns["H"].iteration.split()[0] == str(last["iter"])
        assert not view.columns["C"].iteration
    else:
        assert all(line.startswith("[Full AA | H]") for line in frame.splitlines())


@pytest.mark.parametrize("live", [True, False])
def test_rejected_retry_identifies_the_selected_result(monkeypatch, live):
    stream = Terminal() if live else StringIO()
    monkeypatch.setattr(progress.sys, "stdout", stream)
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setattr(
        progress, "get_terminal_size", lambda: os.terminal_size((150, 40)),
    )

    def solve(cfg):
        result = _aa_result(cfg, -1.0)
        if mixture._symbol_key(cfg.element) == "H":
            if cfg.bound_zero_tail_refine:
                progress.aa_iteration(15, 0.01, 0.1)
                progress.aa_print("Rejected attempt warning", kind="warning")
                result.update(stage2_converged=False, mu=0.456)
            else:
                result["history"] = [{"charge_bound": q} for q in (0, 1) * 4]
                result["mu"] = 0.123
        return result

    monkeypatch.setattr(mixture, "solve_full_only", solve)
    cfg = _settings()
    cfg.species_parallel_jobs = 1
    evaluator = mixture._MixtureEvaluator(cfg)
    try:
        hydrogen = evaluator.evaluate(np.zeros(2))["results"][1]
    finally:
        evaluator.close()
    assert hydrogen["mixture_threshold_refine_retry_attempted"]
    assert not hydrogen["mixture_threshold_refine_retry_selected"]
    assert hydrogen["mu"] == 0.123
    frame = stream.getvalue().split("\x1b[J")[-1]
    assert "Selected earlier AA result" in frame
    assert "0.12300000 Ha" in frame
    if live:
        assert "Rejected attempt warning" not in frame
        assert "0.45600000 Ha" not in frame and "1.000e-02" not in frame
    else:
        assert "Rejected attempt warning" in frame and "0.45600000 Ha" in frame
