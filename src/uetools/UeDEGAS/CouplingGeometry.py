"""DEGAS2 geometry (``dg.in``) for the UEDGE-DEGAS2 coupling.

Two layouts, selected by ``boundary``:

``"vessel"``  (the ``2_uedge_vacuum`` example)
    The vessel wall is the material boundary. The vacuum regions between
    the UEDGE mesh and the wall (main SOL and private flux) are tracked, as
    zones of type plasma so that ``bdy_*`` plasma can be assigned in
    ``rb.in``. A diagnostic surface on the UEDGE outer boundary scores the
    plasma <-> vacuum current (``total_pv_current``).

    stratum 1  plasma  SOL vacuum (UEDGE outer boundary + main vessel arc)
    stratum 2  plasma  PF vacuum (UEDGE PF boundary + PF vessel arc)
    stratum 3  solid   wall above the divertor (bounding box - main arc)
    stratum 4  solid   divertor plates and PF wall
    stratum 5  exit    core boundary
    stratum 6  aux     UEDGE outer boundary, for the ``plasmavacuum`` diagnostic
                       (and the radial-flux source, see :mod:`RadialSource`)
    stratum 7  aux     UEDGE PF boundary (only with the radial-flux source)

    With ``aux_source=True`` the auxiliary strata carry the PLS-ERD
    ``aux_stratum <n> source`` option: plasma-type sectors facing into the
    UEDGE cells, usable as ``defineback`` surface sources. An unpatched
    ``definegeometry2d`` ignores the extra token (the source sectors are
    then simply absent, which :mod:`RadialSource` detects).

``"plasma"``  (the ``1_uedge_novacuum`` example)
    The UEDGE mesh boundary is the material boundary: everything outside
    the mesh is solid, so neutrals see the same domain as UEDGE's fluid
    neutrals. No vessel file is used.

    stratum 1  solid  main-chamber wall on the UEDGE outer boundary
    stratum 2  solid  PF wall on the UEDGE PF boundary (closed by the strike-point line)
    stratum 3  solid  targets (bottom of the bounding box)
    stratum 4  exit   core boundary

DEGAS2 mesh indices: ``edge ix1 ix2 iy1 iy2`` uses node indices
``ix = 0..nx``, ``iy = 0..ny``; ``ixpt1``/``ixpt2`` are UEDGE's X-point
cells, so the core boundary is ``ixpt1+1 .. ixpt2`` and the PF boundary
``0..ixpt1`` and ``ixpt2+1..nx`` (joined through ``xcut``).
"""

from __future__ import annotations

from pathlib import Path

from .Geometry import UedgeMesh, split_vessel, write_wallfile

BOUNDARIES = ("vessel", "plasma")

# Tally numbers (from tally.input) shift by one for every diagnostic
# surface; the 'vessel' layout has one ('plasmavacuum'). These are the
# tallies the default outputbrowser script exports.
_TALLIES_BASE = {   # name: (tally number without diagnostics, ranks, write Order line)
    "current_incident_on_wall": (1, ("* +", "* +"), True),
    "current_emitted_from_wall": (2, ("* +", "* +"), True),
    "total_current_incident_on_wall": (3, ("*",), False),
    "total_current_emitted_from_wall": (4, ("*",), False),
    "energy_current_incident_on_wall": (5, ("* +", "* +"), True),
    "energy_current_emitted_from_wall": (6, ("* +", "* +"), True),
    "wall_energy_spectrum_isp45": (7, ("4 5", "* +", "* +"), True),
    "wall_angle_spectrum_isp45": (8, ("4 5", "* +", "* +"), True),
    "exit_current": (9, ("* +", "* +"), False),
    "total_exit_current": (10, ("*",), False),
    "neutral_density": (11, ("* +", "* +"), True),
    "neutral_pressure": (15, ("* +", "* +"), True),
    "ion_source_rate": (16, ("* +", "2 +"), True),
    "total_ion_source_rate_by_reaction": (17, ("*", "*"), True),
    "total_ion_source_rate": (19, ("*",), False),
}


def _fmt(x):
    return f"{float(x):.3f}"


def _recyc(r):
    r = float(r)
    return "1.0" if r == 1.0 else repr(r)


def bounds_of(mesh: UedgeMesh, vessel=None, pad=0.05):
    """Bounding box around mesh (and vessel) for the ``bounds`` keyword."""
    import numpy as np

    pts = [np.column_stack((mesh.rm[..., 1:].ravel(), mesh.zm[..., 1:].ravel()))]
    if vessel is not None:
        pts.append(np.asarray(vessel))
    pts = np.vstack(pts)
    lo, hi = pts.min(0) - pad, pts.max(0) + pad
    return (lo[0], hi[0], lo[1], hi[1])


def write_dgin(fname, mesh: UedgeMesh, uefile, polygons, boundary="vessel",
               wallfile=None, vessel=None, material="C", recyc_coef=1.0,
               core_recyc=None, bounds=None, diagnostic=True, print_polygons=True,
               aux_regions=(), aux_source=False):
    """Write ``dg.in`` for the coupling.

    Parameters
    ----------
    fname, uefile, polygons, wallfile:
        Output file, and the paths (as DEGAS2 will see them) of the UEDGE
        mesh file, the polygon output file and (``boundary='vessel'``) the
        wall file.
    vessel:
        Clockwise (N, 2) vessel, required for ``boundary='vessel'`` to locate
        the main-chamber and PF arcs. Must be the same points as in the wall
        file; :func:`write_vessel` writes both consistently.
    material, recyc_coef:
        Wall material (must be in pr.input MATERIALS) and recycling
        coefficient; either a single value or a dict with keys ``'wall'``,
        ``'targets'`` (and for ``'plasma'`` also ``'pfr'``).
    core_recyc:
        ``None`` keeps the core boundary an exit zone (absorbing).
    diagnostic:
        Add the plasma-vacuum diagnostic surface (``'vessel'`` only). It
        shifts the tally numbers of all zone tallies by one.
    aux_regions, aux_source:
        (``'vessel'`` only) boundaries (``'outer'``, ``'pfr'``) that get an
        auxiliary stratum (6, 7) for the radial-flux source, and whether to
        request the ``source`` sectors on them.
    """
    if boundary not in BOUNDARIES:
        raise ValueError(f"boundary must be one of {BOUNDARIES}, got {boundary!r}")
    if core_recyc is not None:
        raise NotImplementedError("Recycling core boundary not implemented")
    mat = material if isinstance(material, dict) else {}
    rec = recyc_coef if isinstance(recyc_coef, dict) else {}

    def m(key):
        return mat.get(key, material if not isinstance(material, dict) else "C")

    def r(key):
        return _recyc(rec.get(key, recyc_coef if not isinstance(recyc_coef, dict) else 1.0))

    nx, ny, i1, i2 = mesh.nx, mesh.ny, mesh.ixpt1, mesh.ixpt2
    pp = (lambda name: f"   print_polygon {name}\n") if print_polygons else (lambda name: "")
    if bounds is None:
        bounds = bounds_of(mesh, vessel)
    lines = ["symmetry cylindrical", f"uedge_mesh {uefile}"]

    if boundary == "vessel":
        if wallfile is None or vessel is None:
            raise ValueError("boundary='vessel' needs both wallfile and vessel")
        sp = split_vessel(vessel, mesh, roll=False)
        if sp.main[0] != 0:
            raise ValueError(
                "Vessel node 0 must start the main-chamber arc; write the wall file "
                "with write_vessel() (which rolls the vessel accordingly)"
            )
        a0, a1 = sp.main
        p0, p1 = sp.pf
        lines += [f"wallfile {wallfile}",
                  "bounds " + "  ".join(_fmt(b) for b in bounds), "end_prep", ""]
        src = " source" if aux_source else ""
        if diagnostic or "outer" in aux_regions:
            aux = ("# define auxiliary sector belonging to stratum 6\n"
                   f"      aux_stratum 6{src if 'outer' in aux_regions else ''}\n"
                   f"   edge * {ny} {ny} reverse\n"
                   "      end_aux_stratum\n")
        else:
            aux = f"   edge * {ny} {ny} reverse\n"
        pf_edges = (f"   edge 0 {i1} 0 0\n   edge {i2 + 1} {i2 + 1} 0 0 xcut\n"
                    f"   edge {i2 + 1} {nx} 0 0\n")
        if "pfr" in aux_regions:
            pf_edges = ("# auxiliary stratum 7: PF boundary (radial-flux source)\n"
                        f"      aux_stratum 7{src}\n" + pf_edges + "      end_aux_stratum\n")
        body = (
            "new_zone plasma\n# polygon for the vacuum in the SOL:\nnew_polygon\n   stratum 1\n"
            + aux + f"   wall 1 {a0} {a1}\n" + pp("poly_1") + "   triangulate_to_zones\n\n"
            "new_zone plasma\n# polygon for the vacuum in the PFR:\nnew_polygon\n   stratum 2\n"
            + pf_edges + f"   wall 1 {p0} {p1}\n"
            + pp("poly_2") + "   triangulate_to_zones\n\n"
            "new_zone solid\n# polygon for vessel wall above the divertor plates\n"
            f"new_polygon\n   stratum 3\n   material {m('wall')}\n   recyc_coef {r('wall')}\n"
            f"   outer 0 1 2 3\n   wall 1 {a0} {a1} reverse\n"
            + pp("poly_3") + "   triangulate_polygon\n\n"
            "# polygon for divertor plates and PF wall\n"
            f"new_polygon\n   stratum 4\n   material {m('targets')}\n   recyc_coef {r('targets')}\n"
            f"   outer 3 0\n   wall 1 {a0} {a0}\n   edge 0 0 * reverse\n"
            f"   wall 1 {p0} {p1} reverse\n   edge {nx} {nx} *\n   wall 1 {a1}\n"
            + pp("poly_4") + "   triangulate_polygon\n\n"
            "new_zone exit\n# polygon for core boundary\n"
            f"new_polygon\n   stratum 5\n   edge {i1 + 1} {i2} 0 0\n"
            + pp("poly_c") + "   triangulate_to_zones\n"
        )
        if diagnostic:
            body += ("\n# diagnostic based on the auxiliary stratum defined above\n"
                     "new_diagnostic plasmavacuum\n   stratum 6\nend_diagnostic\n")
    else:
        lines += ["bounds " + "  ".join(_fmt(b) for b in bounds), "end_prep", ""]
        body = (
            "new_zone solid\n"
            "# stratum 1: main-chamber wall on the UEDGE outer boundary\n"
            f"new_polygon\n   stratum 1\n   material {m('wall')}\n   recyc_coef {r('wall')}\n"
            f"   outer 0 1 2 3\n   edge * {ny} {ny} reverse\n"
            + pp("poly_1") + "   triangulate_polygon\n\n"
            "# stratum 2: PF wall below the PF boundary, closed by the strike-point line\n"
            f"new_polygon\n   stratum 2\n   material {m('pfr')}\n   recyc_coef {r('pfr')}\n"
            f"   edge 0 {i1} 0 0\n   edge {i2 + 1} {i2 + 1} 0 0 xcut\n   edge {i2 + 1} {nx} 0 0\n"
            + pp("poly_2") + "   triangulate_polygon\n\n"
            "# stratum 3: targets, bottom of the bounding box\n"
            f"new_polygon\n   stratum 3\n   material {m('targets')}\n   recyc_coef {r('targets')}\n"
            f"   outer 3 0\n   edge 0 0 * reverse\n   edge {nx} {nx} *\n"
            + pp("poly_3") + "   triangulate_polygon\n\n"
            "new_zone exit\n# stratum 4: core boundary (absorbing)\n"
            f"new_polygon\n   stratum 4\n   edge {i1 + 1} {i2} 0 0\n"
            + pp("poly_c") + "   triangulate_to_zones\n"
        )
    text = "\n".join(lines) + "\n" + body + f"\npolygon_nc_file {polygons}\n\nend\n"
    Path(fname).write_text(text)
    return text


def write_vessel(fname, vessel, mesh: UedgeMesh):
    """Write the wall file for ``boundary='vessel'``; returns the rolled vessel.

    The vessel is rolled so that node 0 starts the main-chamber arc, as
    :func:`write_dgin` requires.
    """
    sp = split_vessel(vessel, mesh, roll=True)
    write_wallfile(fname, [sp.vessel])
    return sp.vessel


def browser_script(fname, boundary="vessel", diagnostic=True, tallydir="tallies"):
    """outputbrowser script with the standard tallies, numbered for the layout."""
    shift = 1 if (boundary == "vessel" and diagnostic) else 0
    items = list(_TALLIES_BASE.items())
    if shift:
        # The diagnostic adds 'total pv current' as tally 11; later ones shift.
        items.insert(10, ("total_pv_current", (11, ("*",), False)))
    blocks = []
    for name, (num, ranks, order) in items:
        if shift and num >= 11 and name != "total_pv_current":
            num += 1
        b = [f"  Tally            {num}", "  Group             0"]
        b += [f"  Rank {k} :      {v}" for k, v in enumerate(ranks, 1)]
        if order:
            b.append("  Order " + "  ".join(str(k) for k in range(1, len(ranks) + 1)))
        b.append(f"  File {tallydir}/{name}")
        b.append(" --------------------------------------------------------")
        blocks.append("\n".join(b))
    Path(fname).write_text("\n".join(blocks) + "\n")
