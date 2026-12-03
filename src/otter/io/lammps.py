"""LAMMPS table and block-output I/O in metal units."""

from pathlib import Path

import numpy as np

from otter.numerics.constants import BOHR_TO_ANGSTROM, HA_TO_EV


def write_shifted_force_table(
    path: Path,
    r_bohr: np.ndarray,
    potential_ha: np.ndarray,
    *, r_max_bohr: float, section: str, description: str,
) -> tuple[int, float]:
    """Write a shifted-force table in metal units. Return its size and cutoff (Å)."""
    selected = (r_bohr >= 0.1) & (r_bohr <= r_max_bohr)
    radius = np.asarray(r_bohr[selected], dtype=float) * BOHR_TO_ANGSTROM
    energy = np.asarray(potential_ha[selected], dtype=float) * HA_TO_EV
    force = -np.gradient(energy, radius, edge_order=2)

    # Make both V and F continuous where the tabulated pair list ends.
    force_cutoff = force[-1]
    energy = energy - energy[-1] + (radius - radius[-1]) * force_cutoff
    force = force - force_cutoff
    with path.open("w", encoding="utf-8") as stream:
        stream.write(f"# {description}\n\n{section}\n")
        stream.write(f"N {radius.size}\n\n")
        for index, (r_value, v_value, f_value) in enumerate(
            zip(radius, energy, force),
            start=1,
        ):
            stream.write(
                f"{index} {r_value:.12e} {v_value:.12e} {f_value:.12e}\n"
            )
    return int(radius.size), float(radius[-1])


def read_rdf_blocks(path: Path, pair_count: int) -> tuple[np.ndarray, np.ndarray]:
    """Return radii in Bohr and RDF samples with axes (block, radius, pair)."""
    if pair_count < 1:
        raise ValueError("An RDF needs at least one pair.")
    rows = [
        line.split() for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    blocks: list[np.ndarray] = []
    cursor = 0
    while cursor < len(rows):
        size = int(rows[cursor][1])
        if size < 1 or cursor + size >= len(rows):
            raise ValueError("Invalid LAMMPS RDF block length.")
        block = np.asarray(rows[cursor + 1:cursor + 1 + size], dtype=float)
        if block.shape[1] < 2 + 2 * pair_count:
            raise ValueError("LAMMPS RDF block has too few pair columns.")
        blocks.append(block)
        cursor += size + 1
    if len(blocks) < 2:
        raise RuntimeError("LAMMPS produced fewer than two RDF blocks.")
    values = np.stack(blocks)
    g_columns = 2 + 2 * np.arange(pair_count)
    return values[0, :, 1] / BOHR_TO_ANGSTROM, values[:, :, g_columns]


def read_nve_thermo(path: Path, columns: int | None = None):
    """Read the production thermo block. Return column names, rows and log heading."""
    lines = path.read_text(encoding="utf-8").splitlines()
    headers = [index for index, line in enumerate(lines)
               if line.split()[:5] == ["Step", "Temp", "PotEng", "KinEng", "TotEng"]]
    if len(headers) < 2:
        raise RuntimeError("LAMMPS log does not contain the NVE thermo block.")
    header = lines[headers[-1]].split()
    if columns is not None:
        header = header[:columns]
    rows: list[list[float]] = []
    for line in lines[headers[-1] + 1:]:
        if line.startswith("Loop time"):
            break
        try:
            values = [float(value) for value in line.split()[: len(header)]]
        except ValueError:
            continue
        if len(values) == len(header) and (columns is None or len(values) == columns):
            rows.append(values)
    if len(rows) < 2:
        raise RuntimeError("LAMMPS NVE thermo block is incomplete.")
    return header, np.asarray(rows), lines


def read_nve_drift(path: Path) -> tuple[float, float, str]:
    """Return fractional energy drift, mean temperature (K) and the log heading."""
    _, rows, lines = read_nve_thermo(path, columns=7)
    drift = (rows[-1, 4] - rows[0, 4]) / abs(rows[0, 4])
    return float(drift), float(np.mean(rows[:, 1])), lines[0]


def read_trajectory(path: Path) -> tuple[np.ndarray, np.ndarray, float]:
    """Read cubic LAMMPS metal-unit frames with columns id [type] x y z.

    Return positions (frame, atom, xyz) in Bohr, one-based atom types in id
    order, and the fixed box length in Bohr. Untyped coordinates are one species.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    frames: list[np.ndarray] = []
    frame_types: np.ndarray | None = None
    atom_ids: np.ndarray | None = None
    box_length: float | None = None
    cursor = 0
    while cursor < len(lines):
        if cursor + 9 > len(lines) or lines[cursor] != "ITEM: TIMESTEP":
            raise RuntimeError("Unexpected LAMMPS trajectory block.")
        if lines[cursor + 2] != "ITEM: NUMBER OF ATOMS" or not lines[
            cursor + 4
        ].startswith("ITEM: BOX BOUNDS"):
            raise RuntimeError("Missing trajectory atom count or box bounds.")
        atoms = int(lines[cursor + 3])
        if atoms <= 0 or cursor + 9 + atoms > len(lines):
            raise RuntimeError("Incomplete trajectory atom block.")
        bounds = np.asarray(
            [[float(x) for x in lines[cursor + offset].split()] for offset in (5, 6, 7)]
        )
        if bounds.shape != (3, 2):
            raise RuntimeError("Direct S(k) requires orthogonal box bounds.")
        lengths = bounds[:, 1] - bounds[:, 0]
        if not (
            np.all(np.isfinite(lengths))
            and lengths[0] > 0
            and np.allclose(lengths, lengths[0], rtol=0.0, atol=1.0e-10)
        ):
            raise RuntimeError("Direct S(k) requires a cubic MD cell.")
        header = lines[cursor + 8]
        if header not in ("ITEM: ATOMS id type x y z", "ITEM: ATOMS id x y z"):
            raise RuntimeError("Unexpected trajectory atom columns.")
        values = np.asarray(
            [
                [float(x) for x in line.split()]
                for line in lines[cursor + 9 : cursor + 9 + atoms]
            ],
            dtype=float,
        )
        typed = "type" in header.split()
        if values.shape != (atoms, 5 if typed else 4) or not np.isfinite(values).all():
            raise RuntimeError("Invalid trajectory atom data.")
        values = values[np.argsort(values[:, 0])]
        ids = values[:, 0]
        if np.any(np.diff(ids) == 0) or not np.array_equal(ids, ids.astype(int)):
            raise RuntimeError("Trajectory atom identifiers must be unique integers.")
        if atom_ids is not None and not np.array_equal(atom_ids, ids):
            raise RuntimeError("Atom identifiers changed between trajectory frames.")
        atom_ids = ids
        current_types = values[:, 1].astype(int) if typed else np.ones(atoms, dtype=int)
        if frame_types is None:
            frame_types = current_types
        elif not np.array_equal(frame_types, current_types):
            raise RuntimeError("Atom types changed between trajectory frames.")
        frames.append(values[:, -3:] / BOHR_TO_ANGSTROM)
        current_length = float(lengths[0] / BOHR_TO_ANGSTROM)
        if box_length is not None and not np.isclose(
            current_length, box_length, rtol=0, atol=1e-9
        ):
            raise RuntimeError("Direct S(k) requires a fixed box length.")
        box_length = current_length
        cursor += 9 + atoms
    if len(frames) < 2 or frame_types is None or box_length is None:
        raise RuntimeError("LAMMPS produced fewer than two trajectory frames.")
    return np.stack(frames), frame_types, box_length
