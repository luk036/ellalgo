"""Regenerate the lowpass-filter figures of the survey (figure 4.4 and 4.5).

The continuous design is computed with the reference implementation
(`ellalgo`); the quantized design replaces every coefficient by the nearest
canonical-signed-digit number with at most ``NNZ`` non-zero digits and is then
re-evaluated exactly through the autocorrelation.  Both figures are therefore
reproducible from source rather than archived raster/vector snapshots.

Usage (from the paper/ directory):

    python figs/lowpass_design.py

Outputs `ellipsoid.files/lowpass.pdf` and `ellipsoid.files/csdlowpass.pdf`.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ellalgo import Ell, Options, cutting_plane_optim  # noqa: E402
from ellalgo.oracles.lowpass_oracle import create_lowpass_case  # noqa: E402
from ellalgo.oracles.spectral_fact import (  # noqa: E402
    inverse_spectral_fact,
    spectral_fact,
)

NDIM = 48
NNZ = 4
PASS_EDGE = 0.12  # fraction of pi
STOP_EDGE = 0.20
OUT = Path("ellipsoid.files")

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "lines.linewidth": 1.2,
        "figure.dpi": 120,
    }
)


def design(ndim: int = NDIM):
    """Solve the lowpass design and return (autocorrelation, iterations)."""
    omega = create_lowpass_case(ndim)
    ellip = Ell(40.0, np.zeros(ndim))
    ellip.helper.use_parallel_cut = True
    opts = Options()
    opts.max_iters = 50000
    opts.tolerance = 1e-14
    r, _gamma, iters = cutting_plane_optim(omega, ellip, omega.sp_sq, opts)
    return r, iters


def csd_pool(nnz: int, lo: int = -14, hi: int = 1) -> np.ndarray:
    """All dyadic rationals representable with at most ``nnz`` signed digits."""
    vals = {0.0}
    for _ in range(nnz):
        vals = {
            round(v + s * 2.0**e, 15)
            for v in vals
            for s in (1.0, -1.0)
            for e in range(lo, hi + 1)
        }
    return np.array(sorted(vals))


def quantize(h: np.ndarray, nnz: int = NNZ) -> np.ndarray:
    """Nearest CSD coefficient vector with at most ``nnz`` non-zero digits."""
    pool = csd_pool(nnz)
    return np.array([pool[np.abs(pool - v).argmin()] for v in h])


def response_db(r: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Squared-magnitude response in dB from the autocorrelation ``r``."""
    A = np.column_stack(
        [np.ones_like(w), 2 * np.cos(np.outer(w, np.arange(1, len(r))))]
    )
    return 10 * np.log10(np.maximum(A @ r, 1e-30))


def main() -> None:
    r, iters = design()
    h = spectral_fact(r)
    hcsd = quantize(h)
    rcsd = inverse_spectral_fact(hcsd)

    w = np.linspace(0, np.pi, 4096)
    db = response_db(r, w)
    dbcsd = response_db(rcsd, w)

    pass_band = w <= PASS_EDGE * np.pi
    stop_band = w >= STOP_EDGE * np.pi
    print(f"iters={iters}")
    print(
        f"continuous: passband [{db[pass_band].min():+.2f}, {db[pass_band].max():+.2f}] dB, "
        f"stopband peak {db[stop_band].max():+.2f} dB"
    )
    print(
        f"csd({NNZ}):  passband [{dbcsd[pass_band].min():+.2f}, {dbcsd[pass_band].max():+.2f}] dB, "
        f"stopband peak {dbcsd[stop_band].max():+.2f} dB"
    )

    # --- figure 4.4: the continuous design -----------------------------------
    fig, (ax_h, ax_m) = plt.subplots(1, 2, figsize=(6.6, 2.6), constrained_layout=True)

    k = np.arange(len(h))
    ax_h.plot(k, h, "o-", ms=2.5, color="#1565C0")
    ax_h.set_xlabel("tap index $k$")
    ax_h.set_ylabel("$h[k]$")
    ax_h.set_title("(a) impulse response")
    ax_h.grid(alpha=0.3)

    ax_m.plot(w / np.pi, np.maximum(db, -110), color="#1565C0")
    ax_m.axvspan(PASS_EDGE, STOP_EDGE, color="0.85", zorder=0)
    ax_m.axvline(PASS_EDGE, color="0.4", ls="--", lw=0.8)
    ax_m.axvline(STOP_EDGE, color="0.4", ls="--", lw=0.8)
    ax_m.set_xlim(0, 1)
    ax_m.set_ylim(-110, 5)
    ax_m.set_xlabel("normalized frequency $\\omega/\\pi$")
    ax_m.set_ylabel("$|H(\\omega)|$ (dB)")
    ax_m.set_title("(b) magnitude response")
    ax_m.grid(alpha=0.3)
    ax_m.text(
        0.35,
        -102,
        f"stopband peak {db[stop_band].max():.1f} dB",
        fontsize=8,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 2.0},
    )
    fig.savefig(OUT / "lowpass.pdf")
    plt.close(fig)

    # --- figure 4.5: continuous versus CSD-quantized -------------------------
    fig, (ax_h, ax_m) = plt.subplots(1, 2, figsize=(6.6, 2.6), constrained_layout=True)

    ax_h.plot(k, h, "o-", ms=2.5, color="#1565C0", label="continuous")
    ax_h.plot(k, hcsd, "s--", ms=2.5, color="#E65100", label=f"CSD, {NNZ} digits")
    ax_h.set_xlabel("tap index $k$")
    ax_h.set_ylabel("$h[k]$")
    ax_h.set_title("(a) impulse response")
    ax_h.legend(loc="upper right", frameon=False)
    ax_h.grid(alpha=0.3)

    ax_m.plot(w / np.pi, np.maximum(db, -110), color="#1565C0", label="continuous")
    ax_m.plot(
        w / np.pi,
        np.maximum(dbcsd, -110),
        "--",
        color="#E65100",
        label=f"CSD, {NNZ} digits",
    )
    ax_m.axvspan(PASS_EDGE, STOP_EDGE, color="0.85", zorder=0)
    ax_m.axvline(PASS_EDGE, color="0.4", ls="--", lw=0.8)
    ax_m.axvline(STOP_EDGE, color="0.4", ls="--", lw=0.8)
    ax_m.set_xlim(0, 1)
    ax_m.set_ylim(-110, 5)
    ax_m.set_xlabel("normalized frequency $\\omega/\\pi$")
    ax_m.set_ylabel("$|H(\\omega)|$ (dB)")
    ax_m.set_title("(b) magnitude response")
    ax_m.grid(alpha=0.3)
    fig.savefig(OUT / "csdlowpass.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
