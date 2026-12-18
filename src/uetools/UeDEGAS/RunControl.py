"""Runtime control of DEGAS2 runs: edits of the netCDF files between steps.

DEGAS2 keeps most run-control variables in the background file (``bk.nc``,
the ``so`` package written by ``defineback``/``boxgen``) rather than in any
text input. ``db.in`` has no keyword for, e.g., the number of flights of the
target-recycling sources that ``uedgeback`` creates (always 100 per group),
and the random seed is never read from text input at all. This module edits
those variables in place after the background step and before
``tallysetup``/``flighttest``.

BGK iteration controls are not stored in any netCDF file; they are compile-time
macros in ``flighttest.web``. The patched ``flighttest`` shipped with the
PLS-ERD image reads them from the environment instead, see
:func:`bgk_environment`.

Only ``scipy`` is required (``scipy.io.netcdf_file``, classic netCDF-3 format,
which is what DEGAS2 writes).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# Name of every editable variable in bk.nc, per kwarg. Group-indexed
# variables accept a scalar (all groups), a sequence (one per group), or a
# {group: value} dict with 1-based group numbers.
_GROUP_VARS = {
    "nflights": "source_num_flights",
    "checkpoints": "source_num_checkpoints",
    "scale": "source_scale_factor",
}
_SCALAR_VARS = {
    "spaced_seeds": "so_spaced_seeds",
    "seed_spacing": "so_seed_spacing",
}
# Variables UETOOLS exposes as kwargs; anything else raises.
RUNTIME_KWARGS = ("seed", *_SCALAR_VARS, *_GROUP_VARS)

# Upper bound of the decimal seed DEGAS2 accepts (``decimal_to_seed`` in
# random.web uses up to |ran_c| = 34 characters, stored as a fixed-width
# CHAR array in bk.nc).
_SEED_LEN = 34


def _open(bkfile, mode):
    from scipy.io import netcdf_file

    return netcdf_file(str(bkfile), mode, mmap=False)


def _group_values(value, ngroups, name):
    """Expand a scalar / sequence / {group: value} into a per-group array."""
    if isinstance(value, dict):
        out = {}
        for group, v in value.items():
            if not 1 <= int(group) <= ngroups:
                raise ValueError(
                    f"{name}: source group {group} out of range 1..{ngroups}"
                )
            out[int(group) - 1] = v
        return out
    if np.isscalar(value):
        return {i: value for i in range(ngroups)}
    value = list(value)
    if len(value) != ngroups:
        raise ValueError(
            f"{name}: got {len(value)} values for {ngroups} source groups"
        )
    return dict(enumerate(value))


def read_run_control(bkfile):
    """Return the current run-control settings stored in a ``bk.nc`` file.

    Returns
    -------
    dict
        ``seed`` (str), ``spaced_seeds`` (bool), ``seed_spacing`` (int),
        ``ngroups`` (int), and per-group arrays ``nflights``,
        ``checkpoints``, ``scale`` plus ``source_type``.
    """
    with _open(bkfile, "r") as f:
        v = f.variables
        out = {
            "seed": v["so_seed_decimal"][:].tobytes().decode().strip(),
            "spaced_seeds": bool(v["so_spaced_seeds"].getValue()),
            "seed_spacing": int(v["so_seed_spacing"].getValue()),
            "ngroups": int(v["so_grps"].getValue()),
        }
        for key, var in _GROUP_VARS.items():
            out[key] = np.array(v[var][:]).copy()
        out["source_type"] = np.array(v["source_type"][:]).copy()
    return out


def set_run_control(bkfile, verbose=True, **kwargs):
    """Edit run-control variables of a DEGAS2 background file in place.

    Must be called after ``defineback`` (or ``boxgen``) and before
    ``flighttest``; rerunning ``defineback`` resets all of these.

    Keyword arguments
    -----------------
    seed : int or str
        Decimal random seed (``so_seed_decimal``, DEGAS2 default ``'12'``).
        DEGAS2 is deterministic for a given seed, inputs and build.
    spaced_seeds : bool
        Give each source group its own random stream, spaced by
        ``seed_spacing`` (``so_spaced_seeds``). Makes one group's results
        independent of the flights of the others.
    seed_spacing : int
        Random-number spacing between groups when ``spaced_seeds`` is set
        (``so_seed_spacing``, default 1e8). Must exceed the number of random
        numbers used by any one group; DEGAS2 asserts
        ``nflights < seed_spacing``.
    nflights : int, sequence or {group: int}
        Monte-Carlo flights per source group (``source_num_flights``).
    checkpoints : int, sequence or {group: int}
        Checkpoint files written per group (``source_num_checkpoints``).
    scale : float, sequence or {group: float}
        Source-strength scale factor per group (``source_scale_factor``).

    Returns
    -------
    dict
        The settings after the edit, as from :func:`read_run_control`.
    """
    unknown = set(kwargs) - set(RUNTIME_KWARGS)
    if unknown:
        raise TypeError(
            f"Unknown DEGAS2 run-control kwarg(s): {', '.join(sorted(unknown))}. "
            f"Valid: {', '.join(RUNTIME_KWARGS)}"
        )
    kwargs = {k: v for k, v in kwargs.items() if v is not None}
    bkfile = Path(bkfile)
    if not bkfile.is_file():
        raise FileNotFoundError(
            f"{bkfile} not found: run the background step (defineback) first"
        )
    if not kwargs:
        return read_run_control(bkfile)

    with _open(bkfile, "a") as f:
        v = f.variables
        ngroups = int(v["so_grps"].getValue())

        if "seed" in kwargs:
            seed = str(kwargs["seed"]).strip()
            if not seed.isdigit():
                raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
            width = v["so_seed_decimal"].shape[0]
            if len(seed) > min(width, _SEED_LEN):
                raise ValueError(f"seed has more than {min(width, _SEED_LEN)} digits")
            v["so_seed_decimal"][:] = np.frombuffer(
                seed.ljust(width).encode(), dtype="S1"
            )

        if "spaced_seeds" in kwargs:
            v["so_spaced_seeds"].assignValue(1 if kwargs["spaced_seeds"] else 0)
        if "seed_spacing" in kwargs:
            spacing = int(kwargs["seed_spacing"])
            if spacing <= 0:
                raise ValueError("seed_spacing must be positive")
            v["so_seed_spacing"].assignValue(spacing)

        for key, var in _GROUP_VARS.items():
            if key not in kwargs:
                continue
            arr = np.array(v[var][:]).copy()
            for i, val in _group_values(kwargs[key], ngroups, key).items():
                if key in ("nflights", "checkpoints") and int(val) < 0:
                    raise ValueError(f"{key} must be >= 0")
                arr[i] = val
            v[var][:] = arr

        spaced = int(v["so_spaced_seeds"].getValue())
        spacing = int(v["so_seed_spacing"].getValue())
        if spaced and np.any(np.array(v["source_num_flights"][:]) >= spacing):
            raise ValueError(
                "nflights must stay below seed_spacing when spaced_seeds is set"
            )

    state = read_run_control(bkfile)
    if verbose:
        print(f"DEGAS2 run control set in {bkfile.name}: "
              + ", ".join(f"{k}={kwargs[k]}" for k in kwargs))
    return state


def bgk_environment(bgk_max=None, bgk_tol=None, bgk_tol_dens=None, bgk_tol_pres=None):
    """Environment variables for the BGK controls of the patched flighttest.

    ``bgk_tol`` sets both density and pressure tolerances; the specific
    ``bgk_tol_dens`` / ``bgk_tol_pres`` override it. ``None`` keeps the
    compiled defaults (5 iterations, 5e-5).
    """
    env = {}
    if bgk_max is not None:
        if int(bgk_max) < 0:
            raise ValueError("bgk_max must be >= 0")
        env["DEGAS2_BGK_MAX"] = str(int(bgk_max))
    dens = bgk_tol_dens if bgk_tol_dens is not None else bgk_tol
    pres = bgk_tol_pres if bgk_tol_pres is not None else bgk_tol
    if dens is not None:
        env["DEGAS2_BGK_CVG_DENS"] = f"{float(dens):.6e}"
    if pres is not None:
        env["DEGAS2_BGK_CVG_PRES"] = f"{float(pres):.6e}"
    return env
