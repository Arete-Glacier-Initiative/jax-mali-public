"""A calibration's measured generalized spectra, transcribed once for the unit CG rows.

A hand-shaped fixture (one eigenvalue far above the next over a geometric tail) can manufacture the
early loss of orthogonality the CG rows test for, and whether a real spectrum has that leading gap
depends on where it is taken. Two arms on the humboldt twin took the rank-20 ``1 + λ`` of
``H_mis v = λ T v``, the truth at 0.2 of the case's friction: at the prior (smooth: a mean ratio of
about 1.24 per rank, the top gap 2.3x) and at the field Newton–CG's fifth step reaches (a leading
gap of about 5.8x over a tail of 1.4x per rank). Both are here, so a row states which regime it
speaks for.

A transcription is a second copy of a measured array: `SPECTRA_BANK` keeps each arm's values as its
output wrote them, the line its run printed when it built them and its meta, and
`test_the_BANKED_spectra_are_their_twin_arms_own` holds each transcription to them.

Beyond rank 20 the decay continues at the twenty's own mean ratio down to 2, then a bulk on [1, 2]:
the prior-dominated directions, where ``M H`` is ~ the identity.
"""

import pathlib

import numpy as np

#: the arms' own record the transcription is held to: each factorisation's values as its output
#: wrote them, the line its run printed, and each arm's meta
SPECTRA_BANK = (
    pathlib.Path(__file__).resolve().parents[1] / "baselines" / "banked" / "spectra_twin.json"
)
#: (the probe run that took it, its `1 + lowrank_eigenvalues`, 5 significant digits)
SPECTRA: dict = {
    "prior": (
        "twin_lr_mu02_k0",
        (
            884.08,
            385.29,
            214.39,
            171.89,
            122.04,
            95.703,
            81.737,
            68.434,
            60.363,
            46.751,
            41.514,
            37.026,
            35.354,
            29.714,
            27.435,
            22.586,
            19.542,
            18.714,
            17.202,
            15.869,
        ),
    ),
    "late": (
        "twin_lr_mu02_k5",
        (
            2991600.0,
            519980.0,
            201830.0,
            168420.0,
            80401.0,
            61632.0,
            44045.0,
            33254.0,
            25306.0,
            22211.0,
            18196.0,
            14536.0,
            11962.0,
            9852.0,
            9215.1,
            7824.9,
            6550.7,
            6314.5,
            5852.0,
            4922.3,
        ),
    ),
}


def calibration_spectrum(which: str, n_bulk: int = 45) -> np.ndarray:
    """Extend a banked spectrum by a tail at its own mean ratio and a bulk on [1, 2].

    The banked twenty, then the tail at their own mean ratio down to 2, then the bulk.

    Args:
        which: The spectrum, a key of `SPECTRA`.
        n_bulk: The number of eigenvalues in the bulk.

    Returns:
        The eigenvalues, descending.
    """
    top = np.asarray(SPECTRA[which][1], dtype=float)
    ratio = (top[0] / top[-1]) ** (1.0 / (top.size - 1))
    tail = []
    v = top[-1] / ratio
    while v > 2.0:
        tail.append(v)
        v /= ratio
    return np.concatenate([top, tail, np.geomspace(2.0, 1.0, n_bulk)])


def calibration_operator(which: str, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build an operator whose M-weighted form has a banked spectrum.

    ``M^1/2 H M^1/2`` has the banked spectrum in a random basis, under a non-identity diagonal ``M``
    so the M inner product is a claim a row can fail.

    Args:
        which: The spectrum, a key of `SPECTRA`.
        seed: The seed of the random basis and of ``g``.

    Returns:
        ``H`` (symmetric), the diagonal of ``M``, and a random vector ``g``.
    """
    ev = calibration_spectrum(which)
    n = ev.size
    rs = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rs.standard_normal((n, n)))
    mdiag = np.geomspace(0.5, 2.0, n)
    msq = np.sqrt(mdiag)
    h = ((q * ev) @ q.T / msq[:, None]) / msq[None, :]
    return 0.5 * (h + h.T), mdiag, rs.standard_normal(n)
