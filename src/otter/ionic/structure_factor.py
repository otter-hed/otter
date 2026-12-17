"""Static ionic structure factors sampled on periodic trajectories."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np


def rayleigh_weight(f_k: np.ndarray, q_k: np.ndarray, sii_k: np.ndarray) -> np.ndarray:
    """Return the static Rayleigh weight per ion for a single ion species.

    The ionic form factor and screening cloud (each in electrons per ion)
    and the dimensionless ion structure factor must be 1D arrays on the same
    wavenumber grid. The weight is the squared magnitude of the sum of the
    two scattering amplitudes multiplied by the static ion structure factor.
    It is reported in squared electron counts per ion.
    See Chapman et al. (2015), Eq. (2), with one ion species
    (doi:10.1038/ncomms7839).
    """
    f, q, sii = np.asarray(f_k), np.asarray(q_k), np.asarray(sii_k)
    if f.ndim != 1 or q.shape != f.shape or sii.shape != f.shape:
        raise ValueError("f_k, q_k and sii_k must share one wavenumber axis.")
    if not np.isrealobj(sii):
        raise ValueError("The static ion structure factor must be real.")
    form_factor = np.add(f, q, dtype=np.result_type(f, q, float))
    weight = np.abs(form_factor) ** 2 * sii
    if not np.all(np.isfinite(weight)) or np.any(weight < -1e-10):
        raise ValueError("The Rayleigh weight must be finite and non-negative.")
    return weight


def static_structure_factors(
    positions: np.ndarray,
    types: np.ndarray,
    box_length_bohr: float,
    *,
    k_max_bohr_inv: float,
    bin_width_bohr_inv: float,
    batch_size: int = 512,
    workers: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Calculate total and Ashcroft–Langreth partial static structure factors.

    At nonzero k, divide the cross spectrum of species a and b by
    ``sqrt(N_a*N_b)`` (:cite:t:`AshcroftLangreth1967`, Sec. II, p. 686).
    This gives the same normalization as the pair-correlation transform
    in :cite:t:`StarrettEtAl2014`, p. 033110-2, Eq. (10).

    Positions have axes (frame, atom, xyz) in Bohr in a fixed cubic box.
    Types are one-based consecutive integers. Average reciprocal half-space
    modes within each radial bin, then average over frames. The frame SEM uses
    the sample standard deviation divided by the square root of the frame count.
    Return mean k (Bohr⁻¹), total S and its frame SEM, partial S and its frame
    SEM (bin, upper-triangle species pair), and the number of modes per bin.
    """
    positions = np.asarray(positions, dtype=float)
    types = np.asarray(types)
    species = np.unique(types)
    if (
        positions.ndim != 3
        or positions.shape[-1] != 3
        or positions.shape[0] < 2
        or types.shape != (positions.shape[1],)
        or not np.isfinite(positions).all()
        or not species.size
        or not np.array_equal(species, np.arange(1, species.size + 1))
    ):
        raise ValueError("Expected at least two frames and consecutive species types.")
    if not (
        np.isfinite([box_length_bohr, k_max_bohr_inv, bin_width_bohr_inv]).all()
        and box_length_bohr > 0
        and k_max_bohr_inv > 0
        and bin_width_bohr_inv > 0
        and isinstance(batch_size, (int, np.integer))
        and isinstance(workers, (int, np.integer))
        and batch_size > 0
        and workers > 0
    ):
        raise ValueError(
            "Box, k range, bin width, batch size and workers must be positive."
        )
    fundamental = 2.0 * np.pi / box_length_bohr
    k_max = k_max_bohr_inv
    n_max = int(np.floor(k_max / fundamental))
    if n_max < 1:
        raise ValueError("The k range ends below the first periodic mode.")
    integers = np.arange(-n_max, n_max + 1, dtype=int)
    nx, ny, nz = np.meshgrid(integers, integers, integers, indexing="ij")
    triplets = np.column_stack((nx.ravel(), ny.ravel(), nz.ravel()))
    half = (
        (triplets[:, 0] > 0)
        | ((triplets[:, 0] == 0) & (triplets[:, 1] > 0))
        | ((triplets[:, 0] == 0) & (triplets[:, 1] == 0) & (triplets[:, 2] > 0))
    )
    triplets = triplets[half]
    magnitudes = fundamental * np.sqrt(np.sum(triplets**2, axis=1))
    keep = magnitudes <= k_max
    triplets, magnitudes = triplets[keep], magnitudes[keep]
    radial = np.floor(magnitudes / bin_width_bohr_inv).astype(int)
    bins = np.unique(radial)
    vector_bin = np.searchsorted(bins, radial)
    vectors_per_bin = np.bincount(vector_bin, minlength=bins.size)
    k_bin = np.bincount(vector_bin, weights=magnitudes) / vectors_per_bin
    vectors = fundamental * triplets.astype(float)
    pairs = [
        (a, b) for a in range(1, species.size + 1) for b in range(a, species.size + 1)
    ]
    counts = {
        kind: int(np.count_nonzero(types == kind))
        for kind in range(1, species.size + 1)
    }

    def analyse_frame(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        total_modes = np.empty(vectors.shape[0])
        partial_modes = np.empty((vectors.shape[0], len(pairs)))
        for start in range(0, vectors.shape[0], batch_size):
            stop = min(start + batch_size, vectors.shape[0])
            amplitudes = {
                kind: np.exp(1j * (frame[types == kind] @ vectors[start:stop].T)).sum(
                    axis=0
                )
                for kind in counts
            }
            total = sum(amplitudes.values())
            total_modes[start:stop] = np.abs(total) ** 2 / frame.shape[0]
            for pair_index, (left, right) in enumerate(pairs):
                product = amplitudes[left] * np.conjugate(amplitudes[right])
                partial_modes[start:stop, pair_index] = np.real(product) / np.sqrt(
                    counts[left] * counts[right]
                )
        total_by_bin = np.bincount(vector_bin, weights=total_modes) / vectors_per_bin
        partial_by_bin = np.empty((bins.size, len(pairs)))
        for pair_index in range(len(pairs)):
            partial_by_bin[:, pair_index] = (
                np.bincount(vector_bin, weights=partial_modes[:, pair_index])
                / vectors_per_bin
            )
        return total_by_bin, partial_by_bin

    workers = min(workers, positions.shape[0])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        analysed = list(pool.map(analyse_frame, positions))
    frame_total = np.stack([item[0] for item in analysed])
    frame_partial = np.stack([item[1] for item in analysed])
    sem_scale = np.sqrt(positions.shape[0])
    return (
        k_bin,
        np.mean(frame_total, axis=0),
        np.std(frame_total, axis=0, ddof=1) / sem_scale,
        np.mean(frame_partial, axis=0),
        np.std(frame_partial, axis=0, ddof=1) / sem_scale,
        vectors_per_bin,
    )
