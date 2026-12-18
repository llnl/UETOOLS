"""Neutral sources for the radial ion flux onto the UEDGE outer and PF boundaries.

DEGAS2's UEDGE coupling (``uedgeback``) only creates recycling sources for
the target ion fluxes. The ion flux leaving the UEDGE grid through the
outer (``iy = ny``) and private-flux (PF, ``iy = 0``) boundaries is not in
``uedata.u`` and is otherwise lost from the neutral particle balance. This
module turns it into DEGAS2 source groups on the same boundary faces.

``boundary='plasma'`` (UEDGE boundary = material wall)
    Model ``'recycle'``: ``plate`` sources (root species = the ion) on the
    wall strata 1 (outer) and 2 (PF). The ions strike the wall exactly as
    at the targets; reflection/desorption follows the TRIM-based PMI data.
    Incident energy from the sheath model, ``E = 3 Ti + (1/2 + phi) Te``
    with the face's boundary-cell Te/Ti and the Bohm speed for ``phi``.

``boundary='vessel'`` (vacuum regions tracked to the vessel)
    The UEDGE boundary is a transparent plasma/plasma interface, so the
    neutrals are launched from it into the UEDGE grid:

    ``'atoms'``      D atoms, cosine distribution, temperature ``temperature``
                     [K] (default: the wall temperature, 300 K)
    ``'atoms_ti'``   D atoms, cosine distribution, temperature = Ti of the
                     boundary cell (one source group per face)
    ``'molecules'``  D2 molecules (half the ion current), cosine,
                     temperature ``temperature`` [K] (default wall temperature)

    Launching from the face needs the PLS-ERD ``definegeometry2d`` patch
    (``aux_stratum <n> source``). Without it (``method='auto'`` detects
    this from ``dg.nc``) the same particles are released as volume sources
    (isotropic, same temperature) in the boundary cells instead.

Source strata (``vessel``): 6 = outer boundary (shared with the
``plasmavacuum`` diagnostic), 7 = PF boundary.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .Geometry import UedgeMesh

KB = 1.380649e-23        # J/K
QE = 1.602176634e-19     # J/eV
AMU = 1.66053906660e-27  # kg

MODELS = {"plasma": ("recycle",), "vessel": ("atoms", "atoms_ti", "molecules")}
REGIONS = ("outer", "pfr")
VESSEL_STRATA = {"outer": 6, "pfr": 7}
PLASMA_STRATA = {"outer": 1, "pfr": 2}
WALL_TEMPERATURE = 300.0  # K; definegeometry2d default wall temperature
SC_PLASMA_COL = 1        # sector_type_pointer column of sc_plasma (=2, 1-based)
UNSET = 10 ** 8


# --------------------------------------------------------------------------- settings
@dataclass
class RadialSourceSpec:
    """User settings for the radial-flux source (see module docstring)."""

    model: str = None
    regions: tuple = REGIONS
    temperature: float = None          # K, models 'atoms'/'molecules'
    method: str = "auto"               # 'auto' | 'surface' | 'volume' (vessel)
    flux: object = None                # None -> from the case (bbb.fniy)
    ion_index: int = 0                 # UEDGE ion species index of the root ion
    ion: str = "D+"
    atom: str = "D"
    molecule: str = "D2"
    ion_mass_amu: float = 2.014
    nflights: int = 1000               # total, distributed over the groups
    min_flights: int = 2

    @classmethod
    def from_arg(cls, arg, boundary):
        if arg is None or arg is False:
            return None
        if arg is True:
            arg = {}
        elif isinstance(arg, str):
            arg = {"model": arg}
        elif isinstance(arg, cls):
            arg = dict(arg.__dict__)
        spec = cls(**arg)
        if spec.model is None:
            spec.model = MODELS[boundary][0]
        if spec.model not in MODELS[boundary]:
            raise ValueError(f"radial_source model {spec.model!r} not available for "
                             f"boundary={boundary!r}; choose from {MODELS[boundary]}")
        if isinstance(spec.regions, str):
            spec.regions = (spec.regions,)
        bad = set(spec.regions) - set(REGIONS)
        if bad or not spec.regions:
            raise ValueError(f"radial_source regions must be a subset of {REGIONS}")
        if spec.method not in ("auto", "surface", "volume"):
            raise ValueError("radial_source method must be 'auto', 'surface' or 'volume'")
        if spec.temperature is not None and spec.model in ("atoms_ti", "recycle"):
            raise ValueError(f"temperature is not used by model {spec.model!r}")
        return spec

    @property
    def launch_temperature(self):
        return WALL_TEMPERATURE if self.temperature is None else float(self.temperature)


@dataclass
class Face:
    region: str          # 'outer' | 'pfr'
    ix: int              # UEDGE cell, 1-based (interior)
    iy: int              # UEDGE cell, 1-based (ny for outer, 1 for pfr)
    current: float       # ions/s leaving the grid through this face (>= 0)
    ti: float = 0.0      # J, boundary cell
    te: float = 0.0      # J
    stratum: int = None
    segment: int = None
    zone: int = None     # DEGAS2 zone of the UEDGE cell
    mismatch: float = None


@dataclass
class RadialSourcePlan:
    spec: RadialSourceSpec
    boundary: str
    faces: list = field(default_factory=list)
    method: str = None           # 'surface' | 'volume' | 'plate'
    groups: list = field(default_factory=list)  # [(label, nflights, current)]

    def total(self, region=None):
        return sum(f.current for f in self.faces if region in (None, f.region))


# --------------------------------------------------------------------------- data
def boundary_faces(mesh: UedgeMesh, regions=REGIONS):
    """[(region, ix 0-based, iy 0-based, node a, node b)] of the boundary faces."""
    out = []
    if "outer" in regions:
        north = mesh.north
        out += [("outer", ix, mesh.ny - 1, north[ix], north[ix + 1]) for ix in range(mesh.nx)]
    if "pfr" in regions:
        pfr, cells = mesh.pfr, mesh.pfr_cells
        out += [("pfr", ix, 0, pfr[j], pfr[j + 1]) for j, ix in enumerate(cells)]
    return out


def outflow_from_fniy(fniy, mesh: UedgeMesh, ion_index=0):
    """Outward ion currents [1/s] per boundary face from UEDGE ``bbb.fniy``.

    ``fniy`` includes the guard cells, shape ``(nx+2, ny+2[, nisp])``;
    ``fniy[ix, iy]`` is the flux through the north face of cell ``(ix, iy)``.
    Returns ``{'outer': (nx,), 'pfr': (len(pfr_cells),)}``, positive = out
    of the grid.
    """
    f = np.asarray(fniy, float)
    if f.ndim == 3:
        f = f[:, :, ion_index]
    if f.shape != (mesh.nx + 2, mesh.ny + 2):
        raise ValueError(f"fniy shape {f.shape} does not match the mesh "
                         f"({mesh.nx + 2}, {mesh.ny + 2})")
    outer = f[1:mesh.nx + 1, mesh.ny]
    pfr = -f[[ix + 1 for ix in mesh.pfr_cells], 0]
    return {"outer": outer, "pfr": pfr}


def read_uedata_plasma(fname, mesh: UedgeMesh):
    """``ti``, ``te`` [J] (shape ``(nx, ny)``) and the ion species count from ``uedata.u``."""
    from .Geometry import _floats

    lines = Path(fname).read_text().split("\n")
    start = next(i for i, line in enumerate(lines[:10])
                 if len(line.split()) == 3 and all(t.lstrip("-").isdigit() for t in line.split()))
    nxpt = int(lines[start].split()[2])
    vals = _floats(" ".join(lines[start + 1 + 2 * nxpt:]))
    nx, ny = mesh.nx, mesh.ny
    a = nx * ny
    # rm, zm, br, bz, bphi (5 vertices each); ni, vr, vz, vphi per species;
    # ti, te; per X-point: 2 x (4 ns + 2) ny boundary data + 2 ns ny fluxes.
    rest = len(vals) - 25 * a - 2 * a
    per_ns = 4 * a + nxpt * 10 * ny
    const = nxpt * 4 * ny
    ns = (rest - const) / per_ns
    if ns != int(ns) or ns < 1:
        raise ValueError(f"{fname}: cannot infer the species count ({ns})")
    ns = int(ns)
    o = 25 * a + 4 * ns * a
    ti = vals[o:o + a].reshape((nx, ny), order="F")
    te = vals[o + a:o + 2 * a].reshape((nx, ny), order="F")
    return ti, te, ns


def collect_faces(spec, mesh, flux, ti, te):
    """Faces with currents (negative = inflow -> 0, reported) and Te/Ti."""
    faces, clipped = [], {}
    for region, ix, iy, _, _ in boundary_faces(mesh, spec.regions):
        k = len([f for f in faces if f.region == region])
        cur = float(np.asarray(flux[region], float)[k])
        if cur < 0:
            clipped[region] = clipped.get(region, 0.0) + cur
            cur = 0.0
        faces.append(Face(region, ix + 1, iy + 1, cur, ti=float(ti[ix, iy]),
                          te=float(te[ix, iy])))
    for region, c in clipped.items():
        print(f"radial source: {region} boundary has net inflow {c:.3e} /s on some faces; "
              "those faces get no source")
    return faces


def resolve_flux(spec, mesh, case=None):
    """Per-face outward ion currents for the requested regions."""
    flux = spec.flux
    if flux is None:
        if case is None:
            raise ValueError("radial_source needs a UEDGE case (bbb.fniy) or flux=...")
        flux = case.get("fniy")
    if isinstance(flux, dict):
        out = {}
        for r in spec.regions:
            n = mesh.nx if r == "outer" else len(mesh.pfr_cells)
            v = np.asarray(flux[r], float).ravel()
            if v.size != n:
                raise ValueError(f"flux[{r!r}] needs {n} values, got {v.size}")
            out[r] = v
        return out
    return outflow_from_fniy(flux, mesh, spec.ion_index)


# --------------------------------------------------------------------------- geometry
def read_sectors(dg_nc):
    """Sector and zone arrays of ``dg.nc`` (sector k at index k; zone z at z-1)."""
    from scipy.io import netcdf_file

    with netcdf_file(str(dg_nc), "r", mmap=False) as g:
        v = {k: np.array(g.variables[k].data).copy() for k in (
            "strata", "sector_strata_segment", "sector_zone", "sector_points",
            "sector_type_pointer", "zone_index", "zone_type")}
    return v


def locate_faces(faces, dg_nc, strata, mesh, tol=1e-6):
    """Assign stratum/segment (plasma-type sectors facing the UEDGE cell) and zone.

    Returns the number of faces that found a source sector.
    """
    v = read_sectors(dg_nc)
    st, seg, sz, sp, stp = (v[k] for k in ("strata", "sector_strata_segment",
                                           "sector_zone", "sector_points",
                                           "sector_type_pointer"))
    zi = v["zone_index"]
    cell_zone = {}
    for z, (ix, iy) in enumerate(zi[:, :2], 1):
        if 0 < ix < UNSET and 0 < iy < UNSET:
            cell_zone[(int(ix), int(iy))] = z
    geo = {(r, ix): (a, b) for r, ix, _, a, b in boundary_faces(mesh)}
    found = 0
    for f in faces:
        f.zone = cell_zone.get((f.ix, f.iy))
        a, b = geo[(f.region, f.ix - 1)]
        mid = (a + b) / 2
        best = (np.inf, None)
        for k in np.where(st == strata[f.region])[0]:
            if not (0 < stp[k][SC_PLASMA_COL] < UNSET):
                continue
            if f.zone is not None and sz[k] != f.zone:
                continue
            m = 0.5 * (sp[k, 0, [0, 2]] + sp[k, 1, [0, 2]])
            d = float(np.hypot(*(m - mid)))
            if d < best[0]:
                best = (d, k)
        if best[1] is not None and best[0] < tol:
            f.stratum, f.segment, f.mismatch = int(st[best[1]]), int(seg[best[1]]), best[0]
            found += 1
        else:
            f.mismatch = best[0]
    return found


# --------------------------------------------------------------------------- db.in
def _flights(currents, total, minimum):
    c = np.asarray(currents, float)
    if c.sum() <= 0:
        return [minimum] * len(c)
    return [max(minimum, int(round(total * x / c.sum()))) for x in c]


def _rows(f, cols):
    """Row-format block: each label followed by its values, 8 per line."""
    out = []
    for label, vals in cols:
        out.append(f"#\n\t{label}\n#")
        for i in range(0, len(vals), 8):
            out.append(" ".join(vals[i:i + 8]))
    f.write("\n".join(out) + "\n")


def write_db_groups(rundir, plan, ion_species_index=2, electron_index=1):
    """Append the radial source groups to ``db.in``; writes the source files.

    ``ion_species_index``/``electron_index`` are the pr.input BACKGROUND
    positions of the root ion and of the electrons (``e D+`` -> 1, 2).
    """
    spec, rundir = plan.spec, Path(rundir)
    faces = [f for f in plan.faces if f.current > 0]
    blocks, plan.groups = [], []
    if plan.method == "plate":
        for region in spec.regions:
            fr = [f for f in faces if f.region == region]
            if not fr:
                continue
            fname = f"radial_{region}.src"
            mi = spec.ion_mass_amu * AMU
            cs = [np.sqrt((f.te + f.ti) / mi) for f in fr]
            with open(rundir / fname, "w") as fh:
                fh.write(f"# {region} boundary: ion current [1/s], boundary-cell Te/Ti [J],\n"
                         "# Bohm speed [m/s] for the sheath potential (UETOOLS)\n")
                _rows(fh, [("stratum", [str(f.stratum) for f in fr]),
                           ("segment", [str(f.segment) for f in fr]),
                           ("F", [f"{f.current:.6e}" for f in fr]),
                           (f"T({electron_index}) J", [f"{f.te:.6e}" for f in fr]),
                           (f"T({ion_species_index}) J", [f"{f.ti:.6e}" for f in fr]),
                           # speed magnitude only (sheath model); v1 alone would
                           # leave v2/v3 uninitialised in defineback
                           ("v_par", [f"{c:.6e}" for c in cs])])
            n = max(spec.min_flights, int(spec.nflights * sum(f.current for f in fr)
                                          / max(plan.total(), 1e-300)))
            blocks.append(_group("plate", "surface", spec.atom, spec.ion, n,
                                 [f"  source_file ./{fname} row"]))
            plan.groups.append((f"plate {region}", n, sum(f.current for f in fr)))
    elif plan.method == "surface":
        mol = spec.model == "molecules"
        sp = spec.molecule if mol else spec.atom
        scale = 0.5 if mol else 1.0
        if spec.model == "atoms_ti":
            nfl = _flights([f.current for f in faces], spec.nflights, spec.min_flights)
            for f, n in zip(faces, nfl):
                blocks.append(_group("puff", "surface", sp, sp, n, [
                    f"  source_puff_temp {f.ti / KB:.6e}",
                    f"  source_stratum {f.stratum}", f"  source_segment {f.segment}",
                    f"  source_strength {f.current:.6e}"],
                    comment=f"{f.region} face of UEDGE cell ({f.ix},{f.iy}), Ti = "
                            f"{f.ti / QE:.3g} eV"))
                plan.groups.append((f"{f.region} ix={f.ix}", n, f.current))
        else:
            for region in spec.regions:
                fr = [f for f in faces if f.region == region]
                if not fr:
                    continue
                fname = f"radial_{region}.src"
                with open(rundir / fname, "w") as fh:
                    fh.write(f"# {region} boundary: stratum segment current [1/s] (UETOOLS)\n")
                    for f in fr:
                        fh.write(f"{f.stratum} {f.segment} {scale * f.current:.6e}\n")
                cur = scale * sum(f.current for f in fr)
                n = max(spec.min_flights, int(spec.nflights * sum(f.current for f in fr)
                                              / max(plan.total(), 1e-300)))
                blocks.append(_group("puff", "surface", sp, sp, n, [
                    f"  source_puff_temp {spec.launch_temperature:g}",
                    f"  source_file ./{fname}"]))
                plan.groups.append((f"puff {region}", n, cur))
    elif plan.method == "volume":
        mol = spec.model == "molecules"
        sp = spec.molecule if mol else spec.atom
        scale = 0.5 if mol else 1.0
        missing = [f for f in faces if f.zone is None]
        if missing:
            raise RuntimeError(
                f"radial source: {len(missing)} boundary cells have no DEGAS2 zone of their "
                f"own (e.g. {missing[0].region} ix={missing[0].ix}, iy={missing[0].iy}). This "
                "build's definegeometry2d merges UEDGE row iy=1 with row iy=ny (zone "
                "numbering bug, fixed in PLS-ERD); use the PLS-ERD DEGAS2 build")
        for region in spec.regions:
            fr = [f for f in faces if f.region == region]
            if not fr:
                continue
            fname = f"radial_{region}_vol.src"
            temps = [f.ti if spec.model == "atoms_ti" else spec.launch_temperature * KB
                     for f in fr]
            with open(rundir / fname, "w") as fh:
                fh.write(f"# {region} boundary cells: zone, current [1/s], temperature [J] "
                         "(UETOOLS volume fallback)\n")
                _rows(fh, [("zone", [str(f.zone) for f in fr]),
                           ("F", [f"{scale * f.current:.6e}" for f in fr]),
                           ("T J", [f"{t:.6e}" for t in temps])])
            cur = scale * sum(f.current for f in fr)
            n = max(spec.min_flights, int(spec.nflights * sum(f.current for f in fr)
                                          / max(plan.total(), 1e-300)))
            blocks.append(_group("vol_source", "volume", sp, sp, n,
                                 [f"  source_file ./{fname} row"]))
            plan.groups.append((f"volume {region}", n, cur))
    else:
        raise ValueError(f"unknown method {plan.method!r}")
    text = (rundir / "db.in").read_text().rstrip("\n") + "\n\n"
    text += f"# ---- radial-flux source: model {spec.model}, method {plan.method} (UETOOLS)\n"
    text += "\n".join(blocks)
    (rundir / "db.in").write_text(text)
    return plan.groups


def _group(stype, geom, species, root, nflights, lines, comment=None):
    head = [f"# {comment}"] if comment else []
    return "\n".join(head + [
        "new_source_group", f"  source_type {stype}", f"  source_geom {geom}",
        f"  source_species {species}", f"  source_root_sp {root}",
        f"  source_nflights {int(nflights)}", "  specify_current", *lines,
        "end_source_group", ""])


# --------------------------------------------------------------------------- checks
SO_RECOMB = 3  # source_type code of recombination groups (sources.hweb)


def source_currents(bk_nc):
    """``(type, total current)`` per source group from ``bk.nc``."""
    from scipy.io import netcdf_file

    with netcdf_file(str(bk_nc), "r", mmap=False) as b:
        return (np.array(b.variables["source_type"].data).copy(),
                np.array(b.variables["source_total_current"].data).copy())


def radial_group_currents(bk_nc, ngroups):
    """Currents of the radial groups: db.in groups come after the UEDGE plate
    groups and before the recombination groups that defineback appends."""
    typ, cur = source_currents(bk_nc)
    end = len(typ)
    while end > 0 and typ[end - 1] == SO_RECOMB:
        end -= 1
    return cur[end - ngroups:end]


def summary(plan):
    lines = [f"radial source ({plan.boundary}, model {plan.spec.model}, method {plan.method}):"]
    for r in plan.spec.regions:
        fr = [f for f in plan.faces if f.region == r]
        lines.append(f"  {r:5s}: {len(fr)} faces, ion current {plan.total(r):.4e} /s")
    for label, n, cur in plan.groups[:6]:
        lines.append(f"  group {label}: {n} flights, {cur:.4e} /s")
    if len(plan.groups) > 6:
        lines.append(f"  ... {len(plan.groups)} groups in total")
    return "\n".join(lines)
