"""Vacuum neutral model (VNM): DEGAS2 inputs and tele-transport matrices.

Port of the ``4_vnm_pfr`` example (``make_vnm_inputs.py``,
``check_segments.py``, ``exit_matrix.py`` and ``pylib/degas2py/vnm.py``).
One D-atom surface puff is launched from every face of the UEDGE outer
boundary and of the private-flux (PF) boundary; atoms are followed through
the two vacuum regions (re-emitted as atoms by ``hdesorbc_atom``) until they
re-enter the UEDGE domain, which is the only sink. The exit currents give
the outer-wall (nx x nx) and PF (n_pf x n_pf) matrices UEDGE's VNM reads
(``bbb.cftelematrix[1]`` and ``[0]``). The outer-wall block is identical to
the outer-wall-only ``3_vnm`` setup, which therefore needs no separate
implementation.

The vessel indices that the example hard-codes (``NVESSEL=175``,
``PFWALL=(181, 193)``) are computed by :func:`Geometry.split_vessel` from
where the UEDGE targets meet the vessel.

Geometry (walls in the generated ``wallfile``)::

    wall 1  main-chamber vessel arc + UEDGE outer boundary (reversed) + closing point
    wall 2  inner target (top->bottom), PF boundary, outer target (bottom->top)
    wall 3  PF vessel arc, with graded points on the joins to the strike points
            and one corner-relief point at each strike point (see corner_relief)

    stratum 1  plasma (SOL vacuum)        stratum 2  solid (wall above the targets)
    stratum 3  exit   (UEDGE domain)      stratum 4  plasma (PF vacuum)
    stratum 5  solid  (below the targets and PF wall)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .Geometry import UedgeMesh, split_vessel, write_wallfile

EXIT_STRATUM = 3
DENSITY_TALLY = 11  # 'neutral density' in the VNM geometry (no diagnostics)
EXIT_TALLY = 9      # 'exit current'

DGIN = """symmetry cylindrical
wallfile {wallfile}
bounds {bounds}
end_prep
# ---- SOL vacuum + vessel wall: identical to 3_vnm ----
new_zone plasma
new_polygon
   stratum 1
   wall 1 0 {n1m2}
   print_polygon poly_1
   triangulate_to_zones
new_zone solid
new_polygon
   stratum 2
   material {material}
   recyc_coef {recyc}
   outer 0 1 2 3
   wall 1 0 {nv} reverse
   wall 1 {n1m2}
   print_polygon poly_2
   triangulate_polygon
# ---- UEDGE domain = exit: outer boundary, inner target, PFR boundary, outer target ----
new_zone exit
new_polygon
   stratum 3
   wall 1 {nv} {n1m2}
   wall 2 0 {n2m1}
   print_polygon poly_3
   triangulate_to_zones
# ---- PFR vacuum: PFR boundary + PF wall ----
new_zone plasma
new_polygon
   stratum 4
   wall 2 {k0} {k1}
   wall 3 0 {n3m1}
   print_polygon poly_4
   triangulate_to_zones
# ---- solid below the targets and PF wall ----
new_zone solid
new_polygon
   stratum 5
   material {material}
   recyc_coef {recyc}
   outer 3 0
   wall 1 {n1m2}
   wall 2 0 {k0}
   wall 3 0 {n3m1} reverse
   wall 2 {k1} {n2m1}
   wall 1 {nv}
   print_polygon poly_5
   triangulate_polygon
polygon_nc_file {polygons}
end
"""

# Dummy vacuum plasma: 1 eV, 1 m^-3 in every zone (def2dplasma format).
RBIN = "zone  T(1)  N(1)  T(2)  N(2)\n1     1.0   1.0   1.0   1.0\n"


# --------------------------------------------------------------------------- geometry
def graded(a, b, h0, ratio=1.3):
    """Points strictly between ``a`` and ``b`` on the straight segment a-b, first
    spacing ``h0`` at ``a``, each next spacing ``ratio`` times larger."""
    length = np.hypot(*(b - a))
    t, h, out = 0.0, h0, []
    while t + h + 0.5 * h * ratio < length:
        t += h
        out.append(a + (b - a) * t / length)
        h *= ratio
    return np.array(out).reshape(-1, 2)


def corner_relief(v, u, w, h=1e-4, extra=30.0):
    """Extra wall point opening the vacuum corner at a source-face end to 90+extra deg.

    DEGAS2 starts surface-source flights 10 nm along the face normal without
    checking the zone (sources.web). Where the vacuum corner at the end of a
    face is sharper than 90 deg, such a start point can lie in the adjoining
    solid and the flight never ends. ``v``: corner, ``u``: direction along the
    face, ``w``: direction along the adjoining wall. The point lies ``h`` from
    ``v``, (90 + extra) deg from the face, on the wall side.
    """
    u = u / np.hypot(*u)
    n = np.array([-u[1], u[0]])
    if np.dot(n, w) < 0:
        n = -n
    a = np.radians(extra)
    return v + h * (np.cos(a) * n - np.sin(a) * u)


@dataclass
class VnmGeometry:
    """Walls, polygon indices and source faces of the VNM_PFR geometry."""

    walls: list
    nvessel: int
    k0: int
    k1: int
    sol_faces: list = field(default_factory=list)   # [(cell ix 0-based, segment)]
    pfr_faces: list = field(default_factory=list)

    @property
    def groups(self):
        """[(region, cell ix 0-based, exit segment)] in source-group order."""
        return [("sol", ix, s) for ix, s in self.sol_faces] + [
            ("pfr", ix, s) for ix, s in self.pfr_faces
        ]


def build_geometry(mesh: UedgeMesh, vessel):
    """Walls and source faces from a UEDGE mesh and a clockwise vessel."""
    split = split_vessel(vessel, mesh)
    v = split.vessel
    nvessel = split.main[1] + 1           # main arc = nodes 0..nvessel-1
    north = mesh.north
    # wall 1: main-chamber arc, UEDGE outer boundary reversed, closing point
    w1 = np.vstack([v[:nvessel], north[::-1], v[:1]])
    # wall 2: inner target (top->bottom; without its top node, which is the
    # end of wall 1's outer boundary, and without the strike point, which
    # starts the PF chain), PF boundary, outer target (bottom->top, without
    # its end nodes)
    inner = mesh.inner_target[1:-1]
    pfr = mesh.pfr
    outer = mesh.outer_target[1:-1]
    w2 = np.vstack([inner, pfr, outer])
    # wall 3: PF vessel arc, joined to the strike points through graded
    # points and corner-relief notches (see corner_relief)
    pf = v[split.pf[0] : split.pf[1] + 1]
    s0, snx = pfr[0], pfr[-1]
    qo = corner_relief(snx, pfr[-2] - snx, pf[0] - snx)
    qi = corner_relief(s0, pfr[1] - s0, pf[-1] - s0)
    h0 = np.hypot(*(qo - snx))
    w3 = np.vstack([qo, graded(qo, pf[0], h0), pf, graded(qi, pf[-1], h0)[::-1], qi])

    k0 = len(inner)                  # index of the inner strike point in wall 2
    k1 = k0 + len(pfr) - 1           # index of the outer strike point
    # Exit-polygon segments: the polygon lists wall 1 nodes nvessel..n1-2
    # (outer boundary, outer-target end first), then wall 2. The side between
    # listed points s and s+1 (0-based) is segment s+1.
    nb = len(north) - 1
    sol = [(ix, nb - ix) for ix in range(nb)]
    # Exit polygon side order: nb outer-boundary sides, the side to the first
    # wall-2 node, len(inner) inner-target sides, then the first PFR side.
    first_pfr = nb + 1 + len(inner) + 1
    pfr_faces = [(ix, first_pfr + j) for j, ix in enumerate(mesh.pfr_cells)]
    return VnmGeometry(walls=[w1, w2, w3], nvessel=nvessel, k0=k0, k1=k1,
                       sol_faces=sol, pfr_faces=pfr_faces)


def showcase_faces(mesh: UedgeMesh, groups):
    """Default single-source density maps: outer-boundary faces next to both
    targets, at the top and at the outer midplane, plus one PF face per leg."""
    north = mesh.north
    mid = 0.5 * (north[1:] + north[:-1])
    n = len(mid)
    sol = sorted({2, int(np.argmax(mid[:, 1])) + 1, int(np.argmax(mid[:, 0])) + 1, n - 1})
    nsol = sum(1 for g in groups if g[0] == "sol")
    pfr_ix = [ix + 1 for r, ix, _ in groups if r == "pfr"]
    pf = [nsol + 1 + pfr_ix.index(ix)
          for ix in (pfr_ix[len(pfr_ix) // 4], pfr_ix[3 * len(pfr_ix) // 4])]
    return sol + pf


# --------------------------------------------------------------------------- inputs
def write_inputs(rundir, mesh: UedgeMesh, vessel, outdir, nflights=5000, strength=1e20,
                 density_groups=None, material="C", recyc_coef=1.0, bounds=None,
                 relative_to=None, wallname="walls_vnm_pfr.txt"):
    """Write the VNM_PFR DEGAS2 inputs into ``rundir``.

    Writes ``dg.in``, ``db.in``, ``rb.in``, ``opscript``, ``segments.txt``
    and the wall file. Paths inside the inputs are absolute unless
    ``relative_to`` is given (used to reproduce the example inputs).
    Returns the :class:`VnmGeometry`.
    """
    rundir, outdir = Path(rundir), Path(outdir)
    rundir.mkdir(parents=True, exist_ok=True)
    geo = build_geometry(mesh, vessel)
    write_wallfile(rundir / wallname, geo.walls, comments=True)

    def ref(p):
        p = Path(p)
        if relative_to is None:
            return p.as_posix()
        import os

        return "./" + os.path.relpath(p, relative_to)

    n1, n2, n3 = (len(w) for w in geo.walls)
    if bounds is None:
        bounds = "0.75 2.5  0.0 3.1" if relative_to is not None else _bounds(geo, mesh)
    elif not isinstance(bounds, str):
        bounds = " ".join(f"{b:.3f}" for b in bounds)
    (rundir / "dg.in").write_text(DGIN.format(
        wallfile=ref(rundir / wallname), bounds=bounds, n1m2=n1 - 2, nv=geo.nvessel,
        n2m1=n2 - 1, n3m1=n3 - 1, k0=geo.k0, k1=geo.k1, material=material,
        recyc=_fmt_recyc(recyc_coef), polygons=ref(outdir / "polygons.nc")))
    (rundir / "rb.in").write_text(RBIN)

    groups = geo.groups
    with open(rundir / "db.in", "w") as f:
        f.write(f"plasma_file {ref(rundir / 'rb.in')}\n\n")
        for region, ix, seg in groups:
            f.write(f"# {region} face of UEDGE cell ix={ix + 1}\n"
                    "new_source_group\n  source_type puff\n  source_geom surface\n"
                    "  source_species D\n  source_root_sp D\n"
                    f"  source_nflights {int(nflights)}\n  specify_current\n"
                    f"  source_stratum {EXIT_STRATUM}\n  source_segment {seg}\n"
                    f"  source_strength {strength:g}\nend_source_group\n\n")
    if density_groups is None:
        density_groups = showcase_faces(mesh, groups)
    write_opscript(rundir / "opscript", len(groups), density_groups)
    with open(rundir / "segments.txt", "w") as f:
        f.write("# group  region  uedge_ix  exit_segment\n")
        for g, (region, ix, seg) in enumerate(groups, 1):
            f.write(f"{g:4d}  {region:5s}  {ix + 1:3d}  {seg:4d}\n")
    return geo


def _fmt_recyc(r):
    return "1.0" if float(r) == 1.0 else repr(float(r))


def _bounds(geo, mesh):
    pts = np.vstack(geo.walls)
    lo, hi = pts.min(0) - 0.05, pts.max(0) + 0.05
    return f"{lo[0]:.3f} {hi[0]:.3f}  {lo[1]:.3f} {hi[1]:.3f}"


def write_opscript(fname, ngroups, density_groups, tallydir="tallies"):
    """outputbrowser script: exit current per group, plus neutral densities."""
    with open(fname, "w") as f:
        for g in range(1, ngroups + 1):
            f.write(f"  Tally           {EXIT_TALLY}\n"
                    f"  Group           {g}\n"
                    "  Rank 1 :      * +\n  Rank 2 :      * +\n  Order         1 2\n"
                    "  Dimension       1\n"
                    f"  File  {tallydir}/exit_group_{g}\n"
                    " --------------------------------------------------------\n")
        for g, name in [(0, "neutral_density")] + [
            (g, f"density_group_{g}") for g in density_groups
        ]:
            f.write(f"  Tally          {DENSITY_TALLY}\n"
                    f"  Group           {g}\n"
                    "  Rank 1 :      * +\n  Rank 2 :      * +\n  Order         1 2\n"
                    f"  File  {tallydir}/{name}\n"
                    " --------------------------------------------------------\n")


def read_segments(fname):
    """{'sol': (groups, segments), 'pfr': (groups, segments)} from segments.txt."""
    out = {"sol": ([], []), "pfr": ([], [])}
    for line in Path(fname).read_text().split("\n"):
        if not line.strip() or line.startswith("#"):
            continue
        g, region, _ix, seg = line.split()
        out[region][0].append(int(g))
        out[region][1].append(int(seg))
    return out


# --------------------------------------------------------------------------- checks
def check_segments(polygons_nc, mesh: UedgeMesh, segments_txt, tol=1e-6):
    """Verify every source group launches from its intended UEDGE face.

    The face midpoint must coincide with the midpoint of a side of an exit
    (stratum 3) polygon carrying that segment label. Returns the list of
    failing ``(group, region, ix, segment, distance)``; empty means all good.
    """
    from scipy.io import netcdf_file

    with netcdf_file(str(polygons_nc), "r", mmap=False) as f:
        v = {k: np.array(f.variables[k].data).copy() for k in (
            "g2_num_polygons", "g2_polygon_points", "g2_polygon_stratum",
            "g2_polygon_segment", "g2_polygon_xz")}
    sides = {}
    for i in range(int(np.ravel(v["g2_num_polygons"])[0])):
        if int(v["g2_polygon_stratum"][i]) != EXIT_STRATUM:
            continue
        npt = int(v["g2_polygon_points"][i])
        pts = v["g2_polygon_xz"][i, :npt, :]
        for k in range(npt):
            s = int(v["g2_polygon_segment"][i, k])
            sides.setdefault(s, []).append((pts[k] + pts[(k + 1) % npt]) / 2)
    north, pfr, cells = mesh.north, mesh.pfr, mesh.pfr_cells
    bad = []
    for line in Path(segments_txt).read_text().split("\n"):
        if not line.strip() or line.startswith("#"):
            continue
        g, region, ix, seg = line.split()
        ix, seg = int(ix) - 1, int(seg)
        if region == "sol":
            a, b = north[ix], north[ix + 1]
        else:
            j = cells.index(ix)
            a, b = pfr[j], pfr[j + 1]
        mid = (a + b) / 2
        d = min((np.hypot(*(m - mid)) for m in sides.get(seg, [])), default=np.inf)
        if d > tol:
            bad.append((int(g), region, ix + 1, seg, d))
    return bad


# --------------------------------------------------------------------------- matrices
DESCRIPTIONS = {
    "Mat": "Tele-transport matrix for D atoms (= Mat_D0; kept for UEDGE VNM input)",
    "Mat_D0": "D atoms returning as D atoms, per launched D atom",
    "Mat_D2": "D atoms returning as D2 molecules, molecules per launched D atom",
    "Mat_Dtot": "Mat_D0 + 2*Mat_D2: returning D atoms incl. those in D2",
}


def source_strengths(dbin):
    """``source_strength`` of every source group of a db.in, in group order."""
    return np.array([float(line.split()[1]) for line in Path(dbin).read_text().split("\n")
                     if line.strip().startswith("source_strength")])


def _read_exit_tally(fname):
    """Exit-current tally of one group: ({species: {diag row: value}}, {row: segment})."""
    from .Tallies import read_tally

    t = read_tally(fname)
    seg_of = dict(zip(t.sectors["diagnostic"].astype(int), t.sectors["segment"].astype(int)))
    return t, seg_of


def block_matrices(tally_dir, strengths, groups, segments, species=("D", "D2")):
    """Matrices for source ``groups`` (rows) and receiving exit ``segments`` (cols)."""
    col = {s: j for j, s in enumerate(segments)}
    mats = {sp: np.zeros((len(groups), len(segments))) for sp in species}
    for i, g in enumerate(groups):
        t, seg_of = _read_exit_tally(Path(tally_dir) / f"exit_group_{g}")
        for sp in species:
            rows, vals = t.by_species(sp)
            for r, x in zip(rows, vals):
                j = col.get(seg_of[r])
                if j is not None:
                    mats[sp][i, j] = x / strengths[g - 1]
    out = {"Mat_D0": mats["D"], "Mat_D2": mats["D2"]}
    out["Mat_Dtot"] = out["Mat_D0"] + 2 * out["Mat_D2"]
    return out


def exit_totals(tally_dir, strengths, groups, species=("D", "D2")):
    """Total normalised exit current (D + 2 D2) per group; 1 for a closed system."""
    tot = []
    for g in groups:
        t, _ = _read_exit_tally(Path(tally_dir) / f"exit_group_{g}")
        s = sum(t.by_species(sp)[1].sum() * (2 if sp == "D2" else 1) for sp in species)
        tot.append(s / strengths[g - 1])
    return np.array(tot)


def assemble_matrices(tally_dir, dbin, segments_txt, out_h5=None):
    """Outer-wall and PF matrices from the exit tallies; optionally write HDF5.

    Returns a dict with ``Mat_D0/D2/Dtot``, ``Mat`` (= ``Mat_D0``),
    ``Mat_pf_D0/D2/Dtot`` and diagnostics ``cross`` (largest outer<->PF
    element, must be 0) and ``total`` (return fraction per group).
    """
    strengths = source_strengths(dbin)
    seg = read_segments(segments_txt)
    (gs, ss), (gp, sp) = seg["sol"], seg["pfr"]
    sol = block_matrices(tally_dir, strengths, gs, ss)
    pfr = block_matrices(tally_dir, strengths, gp, sp)
    cross = max(block_matrices(tally_dir, strengths, gs, sp)["Mat_Dtot"].max(),
                block_matrices(tally_dir, strengths, gp, ss)["Mat_Dtot"].max())
    total = exit_totals(tally_dir, strengths, gs + gp)
    result = {**sol, "Mat": sol["Mat_D0"]}
    result.update({k.replace("Mat", "Mat_pf"): v for k, v in pfr.items()})
    if out_h5 is not None:
        import h5py

        with h5py.File(out_h5, "w") as f:
            for prefix, mats, what in (("Mat", sol, "outer wall"), ("Mat_pf", pfr, "PFR")):
                for k, v in mats.items():
                    d = f.create_dataset(k.replace("Mat", prefix), data=v)
                    d.attrs["description"] = (
                        f"{what}: {DESCRIPTIONS[k]} ({v.shape[0]}x{v.shape[1]}); "
                        "row = source, column = receiving")
            d = f.create_dataset("Mat", data=sol["Mat_D0"])
            d.attrs["description"] = DESCRIPTIONS["Mat"]
    result["cross"] = float(cross)
    result["total"] = total
    return result


def read_h5(fname):
    """All datasets of a transport-matrix file (old single-'Mat' files supported)."""
    import h5py

    with h5py.File(fname) as f:
        mats = {k: f[k][:] for k in f}
    if "Mat" in mats and "Mat_D0" not in mats:
        mats["Mat_D0"] = mats["Mat"]
        mats["Mat_D2"] = np.zeros_like(mats["Mat"])
        mats["Mat_Dtot"] = mats["Mat"]
    return mats
