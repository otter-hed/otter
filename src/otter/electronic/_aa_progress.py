"""Route detailed average-atom output to one mixture progress display."""

from __future__ import annotations

import os
import sys
import textwrap
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from multiprocessing import Manager
from queue import Empty, SimpleQueue
from shutil import get_terminal_size
from time import monotonic

_aa_output = ContextVar("aa_output", default=None)


@contextmanager
def route_aa_output(sink):
    """Set a worker-local output sink through nested SCF recovery attempts."""
    token = _aa_output.set(sink)
    try:
        yield
    finally:
        _aa_output.reset(token)


def aa_progress_active():
    return _aa_output.get() is not None


def aa_print(message="", *, kind="message"):
    """Print normally, or send a tagged message to the mixture display."""
    sink = _aa_output.get()
    if sink is None:
        print(message)
    else:
        sink(kind, message)


def aa_iteration(iteration, dn_rel, dv_rel):
    """Report the current SCF residuals at the solver's print interval."""
    sink = _aa_output.get()
    if sink is None:
        print(f"  {iteration:4d} | {dn_rel:9.3e} | {dv_rel:9.3e}")
    else:
        sink("iteration", f"{iteration:3d} {dn_rel:9.3e} {dv_rel:9.3e}")


@dataclass
class _Column:
    stage: str = "Waiting"
    iteration: str = ""
    retry: str = ""
    result: list[str] = field(default_factory=list)
    warning: str = ""
    details: list[str] = field(default_factory=list)
    started: float | None = None


class _MixtureAAProgress:
    def __init__(self, heading, symbols, events, stream):
        self.heading = heading
        self.columns = {symbol: _Column() for symbol in symbols}
        self.events = events
        self.stream = stream
        self.live = (
            stream.isatty() and os.getenv("TERM", "") != "dumb"
            and self._width(get_terminal_size().columns) >= 23
        )
        self._lines = 0
        self._last_draw = 0.0

    def _width(self, columns):
        # Leave one character unused to avoid terminal auto-wrap.
        available = columns - 1 - 3 * (len(self.columns) - 1)
        return available // len(self.columns)

    def accept(self, event, *, repaint=True):
        symbol, kind, message = event
        column = self.columns[symbol]
        if kind == "start":
            self.columns[symbol] = _Column(stage=message, started=monotonic())
        elif kind == "selected":
            # A rejected attempt must not lend its warnings or step to this state.
            self.columns[symbol] = _Column(retry=message)
        elif kind == "stage":
            column.stage = message
            column.iteration = ""
            column.details.clear()
        elif kind == "iteration":
            column.iteration = message
            column.details.clear()
        elif kind == "message" and column.iteration and self.live:
            column.details.extend(line.strip() for line in message.splitlines())
        elif kind == "retry":
            self.columns[symbol] = _Column(
                stage=column.stage, started=column.started, retry=message,
            )
        elif kind == "warning":
            column.warning = message
        elif kind == "result":
            column.result = message.splitlines()
            column.started = None

        if not self.live:
            for line in message.splitlines():
                if line.strip():
                    print(f"[{self.heading} | {symbol}] {line}",
                          file=self.stream, flush=True)
        elif repaint:
            self.draw()

    def draw(self, *, force=False, final=False):
        if not self.live:
            return
        now = monotonic()
        if not force and now - self._last_draw < 0.1:
            return
        self._last_draw = now

        terminal = get_terminal_size()
        width = self._width(terminal.columns)
        stacked = width < 23
        if stacked:
            width = max(terminal.columns - 1, 1)
        cells = []
        for symbol, column in self.columns.items():
            lines = [symbol]
            if column.result:
                lines.append(column.result[0])
            else:
                elapsed = ("" if column.started is None
                           else f" | {now - column.started:.1f} s")
                lines.append(column.stage + elapsed)
            if column.iteration:
                lines += [" it       d_n       d_v", column.iteration]
            lines.extend(column.result[1:])
            if column.retry:
                lines.append(column.retry.removeprefix("[AA] "))
            if column.warning:
                lines.append(column.warning)
            lines.extend(column.details)
            cells.append([
                part for line in lines
                for part in (textwrap.wrap(line, width, break_on_hyphens=False) or [""])
            ])

        if stacked:
            rows = [line for cell in cells for line in cell]
        else:
            rows = [
                " | ".join(
                    (cell[i] if i < len(cell) else "").ljust(width) for cell in cells
                ).rstrip()
                for i in range(max(map(len, cells)))
            ]
        heading = f"[{self.heading}]"
        if final and any(c.iteration for c in self.columns.values()):
            # A sampled step can precede convergence or the final TF polish.
            heading += "  Last reported SCF steps"
        rows[:0] = textwrap.wrap(heading, max(1, terminal.columns - 1))
        if not final and len(rows) >= terminal.lines:
            rows = rows[:max(1, terminal.lines - 2)] + ["..."]
        if self._lines:
            self.stream.write(f"\x1b[{self._lines}F\x1b[J")
        self.stream.write("\n".join(rows) + "\n")
        self.stream.flush()
        self._lines = len(rows)

    def drain(self):
        while True:
            try:
                event = self.events.get_nowait()
            except Empty:
                return
            self.accept(event, repaint=False)

    def solve(self, worker, configurations, executor):
        if executor is None:
            return [worker(cfg, self.accept) for cfg in configurations]
        futures = [executor.submit(worker, cfg, self.events.put)
                   for cfg in configurations]
        pending = set(futures)
        try:
            while pending:
                _, pending = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
                self.drain()
                self.draw()
            return [future.result() for future in futures]
        finally:
            self.drain()


@contextmanager
def mixture_aa_progress(heading, symbols, configurations, executor):
    """Use one display for the detailed output from a mixture AA stage."""
    flags = ("show_scf_progress", "show_summary", "debug", "verbose")
    if not any(getattr(cfg, flag, False) for cfg in configurations for flag in flags):
        yield None
        return

    @contextmanager
    def display(events):
        progress = _MixtureAAProgress(heading, symbols, events, sys.stdout)
        progress.draw(force=True)
        try:
            yield progress
        finally:
            progress.drain()
            progress.draw(force=True, final=True)

    if isinstance(executor, ProcessPoolExecutor):
        with Manager() as manager, display(manager.Queue()) as progress:
            yield progress
    else:
        with display(SimpleQueue()) as progress:
            yield progress
