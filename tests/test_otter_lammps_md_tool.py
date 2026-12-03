"""Fast, LAMMPS-free checks for the reusable Otter-to-MD driver."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from otter.ionic import md


def _potential(left: str, right: str, scale: float = 1.0):
    radius = np.linspace(0.05, 20.0, 256)
    return md.PairPotential(left, right, radius, scale * np.exp(-radius) / radius)


def _config(tmp_path: Path, species: tuple) -> object:
    return md.MDConfig(
        output_dir=tmp_path,
        species=species,
        ion_density_bohr3=0.02,
        ion_temperature_ev=5.0,
        timestep_ps=1.0e-5,
        thermostat_damp_ps=1.0e-3,
        table_points=64,
    )


def test_prepare_single_component_run(tmp_path: Path) -> None:
    config = _config(tmp_path, (md.MDSpecies("Be", 9.0121831, 32),))
    audit = md.prepare_lammps_run(config, [_potential("Be", "Be")])

    assert audit["atom_count"] == 32
    assert audit["type_counts"] == [32]
    assert max(abs(value) for value in audit["table_endpoint"].values()) < 1.0e-14
    input_text = (tmp_path / "in.otter_md").read_text(encoding="utf-8")
    assert "pair_coeff      1 1 pair_potentials.table V_BE_BE" in input_text
    assert "compute         rdf_all all rdf 500 1 1" in input_text
    assert "density time dt" in input_text
    assert "unfix           thermostat" in input_text
    assert "fix             integrator all nve" in input_text


def test_prepare_mixture_has_exact_counts_and_every_pair(tmp_path: Path) -> None:
    species = (
        md.MDSpecies("C", 12.011, 10),
        md.MDSpecies("H", 1.008, 20),
        md.MDSpecies("O", 15.999, 5),
    )
    potentials = [
        _potential("C", "C", 6.0),
        _potential("C", "H", 3.0),
        _potential("C", "O", 4.0),
        _potential("H", "H", 1.0),
        _potential("H", "O", 2.0),
        _potential("O", "O", 5.0),
    ]
    audit = md.prepare_lammps_run(_config(tmp_path, species), potentials)

    assert audit["type_counts"] == [10, 20, 5]
    atom_rows = (
        (tmp_path / "atoms.data")
        .read_text(encoding="utf-8")
        .split("Atoms # atomic\n\n", 1)[1]
        .splitlines()
    )
    assert [
        sum(row.split()[1] == str(kind) for row in atom_rows)
        for kind in (1, 2, 3)
    ] == [10, 20, 5]
    input_text = (tmp_path / "in.otter_md").read_text(encoding="utf-8")
    for pair in ("1 1", "1 2", "1 3", "2 2", "2 3", "3 3"):
        assert f"pair_coeff      {pair}" in input_text
    assert "compute         rdf_all all rdf 500 1 1 1 2 1 3 2 2 2 3 3 3" in input_text


def test_missing_mixture_cross_potential_is_rejected(tmp_path: Path) -> None:
    config = _config(
        tmp_path,
        (md.MDSpecies("C", 12.011, 10), md.MDSpecies("H", 1.008, 20)),
    )
    with pytest.raises(ValueError, match="coverage mismatch"):
        md.prepare_lammps_run(
            config,
            [_potential("C", "C"), _potential("H", "H")],
        )


def test_charged_species_use_analytic_coulomb_plus_tabulated_remainder(
    tmp_path: Path,
) -> None:
    species = (
        md.MDSpecies("C", 12.011, 10, 4.0),
        md.MDSpecies("H", 1.008, 20, 1.0),
    )
    config = _config(tmp_path, species)
    radius = np.linspace(0.05, 20.0, 512)
    potentials = [
        md.PairPotential("C", "C", radius, 16.0 / radius - 0.4),
        md.PairPotential("C", "H", radius, 4.0 / radius - 0.2),
        md.PairPotential("H", "H", radius, 1.0 / radius - 0.1),
    ]
    audit = md.prepare_lammps_run(config, potentials)

    data = (tmp_path / "atoms.data").read_text(encoding="utf-8")
    script = (tmp_path / "in.otter_md").read_text(encoding="utf-8")
    assert "Atoms # charge" in data
    assert "atom_style      charge" in script
    assert "pair_style      hybrid/overlay coul/cut" in script
    assert "pair_coeff      * * coul/cut" in script
    assert "pair_coeff      1 2 table pair_potentials.table V_C_H" in script
    assert max(abs(value) for value in audit["table_endpoint"].values()) < 1.0e-12


@pytest.mark.parametrize("charge", [0.0, 1.0])
def test_bitmap_tables_preserve_input_potential_and_particle_data(
    tmp_path: Path, charge: float,
) -> None:
    species = (md.MDSpecies("H", 1.008, 32, charge),)
    linear = _config(tmp_path / "linear", species)
    bitmap = replace(linear, output_dir=tmp_path / "bitmap", table_style="bitmap")
    potentials = [_potential("H", "H")]
    md.prepare_lammps_run(linear, potentials)
    md.prepare_lammps_run(bitmap, potentials)

    for name in ("atoms.data", "pair_potentials.table"):
        assert (linear.output_dir / name).read_bytes() == (
            bitmap.output_dir / name
        ).read_bytes()
    linear_input = (linear.output_dir / "in.otter_md").read_text()
    bitmap_input = (bitmap.output_dir / "in.otter_md").read_text()
    assert bitmap_input == linear_input.replace("table linear 64", "table bitmap 6")


@pytest.mark.parametrize("style,points,message", [
    ("spline", 64, "table_style"),
    ("bitmap", 63, "power of two"),
    ("bitmap", 64.5, "power of two"),
])
def test_invalid_table_controls_are_rejected(
    tmp_path: Path, style: str, points: int, message: str,
) -> None:
    config = replace(
        _config(tmp_path, (md.MDSpecies("H", 1.008, 32),)),
        table_style=style, table_points=points,
    )
    with pytest.raises(ValueError, match=message):
        md.prepare_lammps_run(config, [_potential("H", "H")])
    assert not (tmp_path / "atoms.data").exists()


@pytest.mark.parametrize("style", ["linear", "bitmap"])
def test_shifted_coulomb_table_matches_analytic_energy_and_force(
    tmp_path: Path, style: str,
) -> None:
    config = replace(
        _config(tmp_path, (md.MDSpecies("H", 1.008, 32, 1.0),)),
        table_style=style,
    )
    radius = np.linspace(0.05, 20.0, 256)
    md.prepare_lammps_run(config, [
        md.PairPotential("H", "H", radius, 1.0 / radius - 0.2),
    ])
    # Add the analytic Coulomb part back to the exported finite remainder.
    table = np.loadtxt(tmp_path / "pair_potentials.table", skiprows=5)
    r, energy, force = table[:, 1:].T
    coefficient = md.HA_TO_EV * md.BOHR_TO_ANGSTROM
    cutoff = r[-1]
    np.testing.assert_allclose(
        energy + coefficient / r,
        coefficient * (1.0 / r - 1.0 / cutoff + (r - cutoff) / cutoff**2),
        rtol=1e-11, atol=1e-11,
    )
    np.testing.assert_allclose(
        force + coefficient / r**2,
        coefficient * (1.0 / r**2 - 1.0 / cutoff**2),
        rtol=1e-11, atol=1e-11,
    )


def test_hh_core_continuation_preserves_tabulated_outer_potentials(tmp_path):
    species = (md.MDSpecies("C", 12., 10, 3.4), md.MDSpecies("H", 1., 20, 1.))
    config = replace(_config(tmp_path, species), table_points=1024)
    r = np.linspace(.05, 20., 512)
    pairs = [md.PairPotential(a.symbol, b.symbol, r,
                              a.charge_e * b.charge_e / r - np.exp(-r))
             for i, a in enumerate(species) for b in species[i:]]
    path = tmp_path / "pair_potentials.table"
    md.prepare_lammps_run(config, pairs)
    other, hh = path.read_text().split("V_H_H\n")
    old = np.loadtxt(hh.splitlines()[2:])
    pairs[-1] = replace(pairs[-1], screened_core_min_bohr=.01)
    md.prepare_lammps_run(config, pairs)
    same, hh = path.read_text().split("V_H_H\n")
    assert same == other
    table = np.loadtxt(hh.splitlines()[2:])
    assert int(hh.splitlines()[0].split()[1]) == len(table)
    np.testing.assert_array_equal(table[-len(old):, 1:], old[:, 1:])
    radius, energy, force = table[:len(table)-len(old)+1, 1:].T
    assert radius[0] == pytest.approx(.01 * md.BOHR_TO_ANGSTROM)
    np.testing.assert_allclose(force, force[-1] * radius / radius[-1])
    np.testing.assert_allclose(
        np.diff(energy), -.5 * (force[:-1] + force[1:]) * np.diff(radius),
        atol=1e-10,
    )


def test_otter_potential_matrix_conversion() -> None:
    radius = np.linspace(0.1, 2.0, 8)
    matrix = np.empty((2, 2, radius.size))
    matrix[0, 0] = 3.0 / radius
    matrix[0, 1] = matrix[1, 0] = 2.0 / radius
    matrix[1, 1] = 1.0 / radius
    pairs = md.pair_potentials_from_matrix(("C", "H"), radius, matrix)
    assert [(item.left, item.right) for item in pairs] == [
        ("C", "C"),
        ("C", "H"),
        ("H", "H"),
    ]


def test_extract_pair_potentials_from_prepared_qoz() -> None:
    radius = np.linspace(0.1, 2.0, 8)
    matrix = np.empty((2, 2, radius.size))
    matrix[0, 0] = 3.0 / radius
    matrix[0, 1] = matrix[1, 0] = 2.0 / radius
    matrix[1, 1] = 1.0 / radius
    prepared = SimpleNamespace(
        species=("C", "H"),
        r=radius,
        qoz=SimpleNamespace(vij_r=matrix),
    )

    pairs = md.pair_potentials_from_otter(prepared)

    assert [(item.left, item.right) for item in pairs] == [
        ("C", "C"),
        ("C", "H"),
        ("H", "H"),
    ]
    np.testing.assert_array_equal(pairs[1].potential_ha, matrix[0, 1])


def test_extract_pair_potentials_from_workflow_and_exported_state(
    tmp_path: Path,
) -> None:
    radius = np.linspace(0.1, 2.0, 8)
    matrix = (1.0 / radius)[None, None, :]
    workflow = {
        "ion": {"species": ["Be"], "r": radius, "vij_r": matrix[0, 0]}
    }
    export_path = tmp_path / "state.npz"
    np.savez(
        export_path,
        species_symbols=np.asarray(["Be"]),
        r_bohr=radius,
        vij_r=matrix,
    )

    workflow_pair = md.pair_potentials_from_otter(workflow)[0]
    with np.load(export_path) as exported:
        exported_pair = md.pair_potentials_from_otter(exported)[0]

    assert (workflow_pair.left, workflow_pair.right) == ("Be", "Be")
    np.testing.assert_array_equal(workflow_pair.potential_ha, matrix[0, 0])
    np.testing.assert_array_equal(exported_pair.potential_ha, matrix[0, 0])


def test_pair_potential_override_is_explicit() -> None:
    radius = np.linspace(0.1, 2.0, 8)
    native = (1.0 / radius)[None, None, :]
    override = (2.0 / radius)[None, None, :]
    prepared = SimpleNamespace(
        species=("Be",),
        r=radius,
        qoz=SimpleNamespace(vij_r=native),
    )

    pair = md.pair_potentials_from_otter(
        prepared,
        potential_matrix_ha=override,
    )[0]

    np.testing.assert_array_equal(pair.potential_ha, override[0, 0])


def test_parallel_structure_factor_matches_serial(tmp_path: Path) -> None:
    species = (md.MDSpecies("C", 12.011, 4), md.MDSpecies("H", 1.008, 4))
    rng = np.random.default_rng(7)
    positions = rng.random((3, 8, 3)) * 20.0
    types = np.asarray([1, 1, 1, 1, 2, 2, 2, 2])
    serial = md.MDConfig(
        **{
            **md.asdict(_config(tmp_path, species)),
            "output_dir": tmp_path,
            "species": species,
            "k_max_angstrom_inv": 2.0,
            "structure_factor_workers": 1,
        }
    )
    parallel = md.MDConfig(
        **{**md.asdict(serial), "output_dir": tmp_path, "species": species,
           "structure_factor_workers": 2}
    )
    serial_result = md._direct_structure_factors(positions, types, 20.0, serial)
    parallel_result = md._direct_structure_factors(positions, types, 20.0, parallel)
    for left, right in zip(serial_result, parallel_result):
        np.testing.assert_allclose(left, right, rtol=0.0, atol=0.0)


def test_completion_requires_the_end_of_the_nve_run(tmp_path: Path) -> None:
    for name in (
        "atoms.data",
        "pair_potentials.table",
        "in.otter_md",
        "rdf_blocks.dat",
        "trajectory.lammpstrj",
    ):
        (tmp_path / name).write_text("partial output\n", encoding="utf-8")
    artifacts = {
        name: md._sha256(tmp_path / name)
        for name in ("atoms.data", "pair_potentials.table", "in.otter_md")
    }
    (tmp_path / "run_metadata.json").write_text(
        md.json.dumps({"artifacts": artifacts}), encoding="utf-8"
    )
    log = tmp_path / "log.lammps"
    log.write_text("Loop time of 1.0 for the NVT segment\n", encoding="utf-8")
    assert not md._completed_lammps_run(tmp_path)
    log.write_text(
        "Loop time of 1.0 for the NVT segment\nTotal wall time: 0:00:02\n",
        encoding="utf-8",
    )
    assert md._completed_lammps_run(tmp_path)
    (tmp_path / "in.otter_md").write_text("changed input\n", encoding="utf-8")
    assert not md._completed_lammps_run(tmp_path)


def test_benchmark_table_and_multichannel_rdf(tmp_path):
    from otter.io.lammps import read_rdf_blocks, write_shifted_force_table
    from otter.numerics.constants import BOHR_TO_ANGSTROM, HA_TO_EV

    radius = np.linspace(.1, 2., 12)
    table = tmp_path / "pair.table"
    size, cutoff = write_shifted_force_table(table, radius, radius**2, r_max_bohr=2.,
                                             section="PAIR", description="quadratic")
    rows = np.loadtxt(table, skiprows=5)
    assert size == len(rows) and cutoff == pytest.approx(2 * BOHR_TO_ANGSTROM)
    np.testing.assert_allclose(rows[:, 2], (radius-2)**2 * HA_TO_EV, atol=1e-11)
    np.testing.assert_allclose(rows[:, 3], -2*(radius-2)*HA_TO_EV/BOHR_TO_ANGSTROM, atol=1e-11)

    rdf = tmp_path / "rdf"
    rdf.write_text("# two pairs\n0 2\n1 1 2 0 3 0\n2 2 4 0 5 0\n100 2\n1 1 6 0 7 0\n2 2 8 0 9 0\n")
    r, blocks = read_rdf_blocks(rdf, 2)
    np.testing.assert_allclose(r * BOHR_TO_ANGSTROM, [1., 2.])
    np.testing.assert_array_equal(blocks, [[[2, 3], [4, 5]], [[6, 7], [8, 9]]])
    rdf.write_text("0 -1\n")
    with pytest.raises(ValueError, match="block length"):
        read_rdf_blocks(rdf, 1)


@pytest.mark.parametrize("typed", [False, True])
def test_cubic_trajectory_and_first_reciprocal_shell(tmp_path, typed):
    from otter.io.lammps import read_trajectory
    from otter.ionic.structure_factor import static_structure_factors
    from otter.numerics.constants import BOHR_TO_ANGSTROM

    header = "id type x y z" if typed else "id x y z"
    rows = ["1 1 0 0 0", "2 2 1 0 0"] if typed else ["1 0 0 0", "2 1 0 0"]
    frames = []
    for step, atoms in enumerate((rows, rows[::-1])):
        frames.extend(["ITEM: TIMESTEP", str(step), "ITEM: NUMBER OF ATOMS", "2",
                       "ITEM: BOX BOUNDS pp pp pp", "0 2", "0 2", "0 2",
                       "ITEM: ATOMS " + header, *atoms])
    path = tmp_path / "trajectory.lammpstrj"
    path.write_text("\n".join(frames))
    positions, types, length = read_trajectory(path)
    np.testing.assert_array_equal(positions[0], positions[1])
    np.testing.assert_array_equal(types, [1, 2 if typed else 1])
    np.testing.assert_allclose(length, 2 / BOHR_TO_ANGSTROM)
    k0 = 2 * np.pi / length
    k, total, sem, partial, partial_sem, modes = static_structure_factors(
        positions, types, length, k_max_bohr_inv=1.1*k0, bin_width_bohr_inv=k0/2)
    # Half-box separation cancels the x mode. The y and z modes each give S=2.
    np.testing.assert_allclose(k, [k0])
    np.testing.assert_array_equal(modes, [3])
    np.testing.assert_allclose(total, [4/3])
    np.testing.assert_allclose(partial, [[1, 1/3, 1]] if typed else [[4/3]])
    np.testing.assert_array_equal(sem, 0)
    np.testing.assert_array_equal(partial_sem, 0)
