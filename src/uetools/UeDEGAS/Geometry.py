"""UEDGE mesh / vessel geometry helpers for the DEGAS2 coupling and VNM setups.

Everything here works on plain arrays so it can be fed either from a live
UETOOLS ``Case`` (:meth:`UedgeMesh.from_case`) or from a ``uedata.u`` file
written by ``bbb.writemcnfile`` (:meth:`UedgeMesh.from_uedata`). The latter
makes the geometry reproducible without a UEDGE session and is what the
validation against the DEGAS2 example cases uses.

Index conventions
-----------------
``rm``/``zm`` are the *interior* cell arrays, shape ``(nx, ny, 5)``: UEDGE cell
``(ix, iy)`` with ``ix = 1..nx``, ``iy = 1..ny`` sits at index ``[ix-1, iy-1]``;
vertex 0 is the centre, 1 SW, 2 SE, 3 NW, 4 NE (``com.rm[1:-1, 1:-1]``).
``ixpt1``/``ixpt2`` are the UEDGE ``com.ixpt1[0]``/``com.ixpt2[0]`` values.
DEGAS2's ``uedge_mesh`` node indices run ``0..nx`` and ``0..ny``.

The vessel is a closed polygon, oriented clockwise and *not* repeating the
first point. :func:`split_vessel` cuts it at the four strike points into the
main-chamber arc, the outer-target arc, the private-flux (PF) arc and the
inner-target arc, which replaces the hand-picked vessel indices of the
DEGAS2 example inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

_FORTRAN_EXP = None


def _floats(text):
    """Parse Fortran-written numbers (D exponents, missing 'E' before 3-digit exponents)."""
    import re

    global _FORTRAN_EXP
    if _FORTRAN_EXP is None:
        _FORTRAN_EXP = re.compile(r"(?<=[0-9.])([+-]\d{3})\b")
    return np.array(_FORTRAN_EXP.sub(r"E\1", text.replace("D", "E")).split(), float)


# --------------------------------------------------------------------------- mesh
@dataclass
class UedgeMesh:
    """Single-null UEDGE mesh: interior ``rm``/``zm`` and the X-point indices."""

    nx: int
    ny: int
    ixpt1: int
    ixpt2: int
    rm: np.ndarray
    zm: np.ndarray

    @classmethod
    def from_case(cls, case):
        """Mesh of a loaded UETOOLS ``Case`` (strips the guard cells)."""
        geo = case.get("geometry")[0]
        geo = geo.decode("UTF-8") if isinstance(geo, bytes) else str(geo)
        if geo.strip().lower() != "snull":
            raise NotImplementedError(
                f"DEGAS2 geometry setup only implemented for 'snull', got '{geo.strip()}'"
            )
        rm = np.asarray(case.get("rm"))[1:-1, 1:-1]
        zm = np.asarray(case.get("zm"))[1:-1, 1:-1]
        return cls(
            nx=int(case.get("nx")),
            ny=int(case.get("ny")),
            ixpt1=int(np.ravel(case.get("ixpt1"))[0]),
            ixpt2=int(np.ravel(case.get("ixpt2"))[0]),
            rm=rm,
            zm=zm,
        )

    @classmethod
    def from_uedata(cls, fname):
        """Mesh from a ``uedata.u`` file (``bbb.writemcnfile``)."""
        lines = Path(fname).read_text().split("\n")
        # Line 1 is a free-form header (an EFIT id, or just " 1") written by
        # writemcnfile; the mesh header is the first line of exactly three
        # integers "nx ny nxpt", followed by the ixpt lines.
        start = None
        for i, line in enumerate(lines[:10]):
            tok = line.split()
            if len(tok) == 3 and all(t.lstrip("-").isdigit() for t in tok):
                start = i
                break
        if start is None:
            raise ValueError(f"{fname}: no 'nx ny nxpt' header line found")
        nx, ny = (int(v) for v in lines[start].split()[:2])
        ixpt = [int(v) for v in lines[start + 2].split()]
        n = nx * ny * 5
        vals, i = [], start + 3
        while sum(map(len, vals)) < 2 * n:
            vals.append(_floats(lines[i]))
            i += 1
        a = np.concatenate(vals)
        rm = a[:n].reshape((nx, ny, 5), order="F")
        zm = a[n : 2 * n].reshape((nx, ny, 5), order="F")
        return cls(nx=nx, ny=ny, ixpt1=ixpt[1], ixpt2=ixpt[3], rm=rm, zm=zm)

    # -- node chains ------------------------------------------------------
    def node(self, k, ix, iy):
        """Vertex ``k`` of interior cell ``(ix, iy)`` (0-based cell index)."""
        return np.array((self.rm[ix, iy, k], self.zm[ix, iy, k]))

    @property
    def north(self):
        """Outer (iy = ny) boundary, nx+1 nodes from the inner to the outer target."""
        ny = self.ny - 1
        pts = [self.node(3, ix, ny) for ix in range(self.nx)]
        return np.array(pts + [self.node(4, self.nx - 1, ny)])

    @property
    def inner_target(self):
        """Inner target nodes, top -> bottom (ny+1 nodes, NW of the top cell first)."""
        pts = [self.node(3, 0, self.ny - 1)]
        pts += [self.node(1, 0, iy) for iy in range(self.ny - 1, -1, -1)]
        return np.array(pts)

    @property
    def outer_target(self):
        """Outer target nodes, bottom -> top (ny+1 nodes)."""
        pts = [self.node(2, self.nx - 1, iy) for iy in range(self.ny)]
        return np.array(pts + [self.node(4, self.nx - 1, self.ny - 1)])

    @property
    def pfr_cells(self):
        """0-based poloidal indices of the cells facing the PF region."""
        return list(range(self.ixpt1)) + list(range(self.ixpt2, self.nx))

    @property
    def pfr(self):
        """PF boundary (iy = 0) nodes from the inner to the outer strike point,
        through the cut (each cell's SW node, closed by the last SE node)."""
        n1, n2 = self.ixpt1, self.ixpt2
        pts = [self.node(1, ix, 0) for ix in range(n1)] + [self.node(2, n1 - 1, 0)]
        pts += [self.node(1, ix, 0) for ix in range(n2 + 1, self.nx)]
        pts += [self.node(2, self.nx - 1, 0)]
        if not np.allclose(self.node(2, n1 - 1, 0), self.node(1, n2, 0)):
            raise ValueError("PFR cut nodes of the two divertor legs do not coincide")
        return np.array(pts)

    @property
    def strike_points(self):
        """Grid corners where the targets meet the outer/PF boundaries."""
        return {
            "inner_top": self.north[0],
            "outer_top": self.north[-1],
            "outer_pfr": self.pfr[-1],
            "inner_pfr": self.pfr[0],
        }

    def uedge_box(self, pad=0.25):
        """Bounding box of the mesh padded by ``pad`` metres."""
        r, z = self.rm[..., 1:].ravel(), self.zm[..., 1:].ravel()
        return [r.min() - pad, r.max() + pad, z.min() - pad, z.max() + pad]


# --------------------------------------------------------------------------- vessel
def read_wallfile(fname, which=1):
    """Wall ``which`` (1-based) of a DEGAS2 ``wallfile`` as an (N, 2) array."""
    tok = " ".join(
        line.split("#")[0] for line in Path(fname).read_text().split("\n")
    ).split()
    nw = int(tok[0])
    npts = [int(t) for t in tok[1 : 1 + nw]]
    xy = np.array(tok[1 + nw : 1 + nw + 2 * sum(npts)], float).reshape(-1, 2)
    start = sum(npts[: which - 1])
    return xy[start : start + npts[which - 1]]


def write_wallfile(fname, walls, comments=False):
    """Write a DEGAS2 ``wallfile`` with one or more walls (arrays of R, Z).

    The number format (``repr`` of each float) round-trips exactly.
    """
    walls = [np.asarray(w, float) for w in walls]
    with open(fname, "w") as f:
        f.write(f"{len(walls)}\n" + " ".join(str(len(w)) for w in walls) + "\n")
        for k, w in enumerate(walls, 1):
            if comments:
                f.write(f"# wall {k}\n")
            f.write("".join(f"{r} {z}\n" for r, z in w))


def orient_clockwise(points):
    """Return ``points`` (N, 2) ordered clockwise, without a repeated end point."""
    pts = np.asarray(points, float)
    if np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    area = 0.5 * np.sum(pts[:-1, 0] * pts[1:, 1] - pts[1:, 0] * pts[:-1, 1])
    area += 0.5 * (pts[-1, 0] * pts[0, 1] - pts[0, 0] * pts[-1, 1])
    return pts[::-1].copy() if area > 0 else pts.copy()


def load_vessel(vessel=None, case=None, dedupe=False):
    """Vessel polygon as a clockwise (N, 2) array.

    ``vessel`` may be ``None`` (use the case's ``xlim``/``ylim``), a path to a
    DEGAS2 wall file (first wall), or an (N, 2) array-like. Points are kept
    as given (DEGAS2 tolerates repeated points, and keeping them preserves
    the node numbering of user-supplied wall files); ``dedupe=True`` drops
    exactly repeated consecutive points, as needed for folded UEDGE limiter
    definitions.
    """
    if vessel is None:
        if case is None:
            raise ValueError("No vessel given and no case to read xlim/ylim from")
        pts = np.column_stack((np.asarray(case.get("xlim")), np.asarray(case.get("ylim"))))
    elif isinstance(vessel, (str, Path)):
        pts = read_wallfile(vessel)
    else:
        pts = np.asarray(vessel, float)
    if dedupe:
        keep = np.r_[True, np.any(np.diff(pts, axis=0) != 0, axis=1)]
        pts = pts[keep]
    return orient_clockwise(pts)


@dataclass
class VesselSplit:
    """The vessel cut at the four strike points.

    ``vessel`` is rolled so that index 0 is the first vessel node of the
    main-chamber arc. Index ranges are inclusive, in the rolled vessel.
    """

    vessel: np.ndarray
    main: tuple          # (first, last) node of the main-chamber arc
    pf: tuple            # (first, last) node of the PF arc
    outer_target: tuple  # nodes between outer_top and outer_pfr strike points
    inner_target: tuple  # nodes between inner_pfr and inner_top (wraps to the end)

    @property
    def nmain(self):
        return self.main[1] - self.main[0] + 1


def split_vessel(vessel, mesh, roll=True):
    """Cut a clockwise vessel at the strike points of ``mesh``.

    Each strike point is projected onto the vessel; a vessel node belongs to
    an arc when it lies strictly between the projections of the two strike
    points that bound the arc, going clockwise. Raises if the strike points
    are not met in the clockwise order expected for a lower single null
    (inner top, outer top, outer PF, inner PF).
    """
    from shapely import LinearRing, Point

    vessel = np.asarray(vessel, float)
    import warnings

    ring = LinearRing(vessel)
    length = ring.length
    # Arc-length position of every vessel node (node 0 at s = 0).
    seg = np.hypot(*np.diff(np.vstack([vessel, vessel[:1]]), axis=0).T)
    s_node = np.r_[0.0, np.cumsum(seg)[:-1]]
    sp = mesh.strike_points
    with warnings.catch_warnings():  # zero-length (repeated-point) segments
        warnings.simplefilter("ignore", RuntimeWarning)
        s = {k: ring.project(Point(p)) for k, p in sp.items()}
    far = {k: ring.distance(Point(p)) for k, p in sp.items()}
    gaps = np.diff(np.sort(s_node))
    gaps = gaps[gaps > 0]
    tol = 0.1 * min(gaps.min() if len(gaps) else 1.0, 1.0)
    for k, d in far.items():
        if d > 0.05:
            raise ValueError(
                f"Strike point '{k}' lies {d:.3f} m from the vessel; the UEDGE "
                "targets must end on the vessel wall"
            )

    def rel(x):  # clockwise distance from the inner-top strike point
        return (x - s["inner_top"]) % length

    order = ["inner_top", "outer_top", "outer_pfr", "inner_pfr"]
    pos = [rel(s[k]) for k in order]
    if not all(a < b for a, b in zip(pos, pos[1:])):
        raise ValueError(
            "Strike points are not in clockwise order inner-top -> outer-top -> "
            "outer-PF -> inner-PF along the vessel; check vessel orientation/geometry"
        )
    r_node = rel(s_node)

    def between(a, b):
        idx = np.where((r_node > a + tol) & (r_node < b - tol))[0]
        return idx[np.argsort(r_node[idx])]

    main = between(pos[0], pos[1])
    if len(main) == 0:
        raise ValueError("No vessel nodes on the main-chamber side of the targets")
    shift = int(main[0]) if roll else 0
    v = np.roll(vessel, -shift, axis=0)
    n = len(vessel)

    def rng(idx):
        idx = (np.asarray(idx) - shift) % n
        if len(idx) == 0:
            return None
        if np.any(np.diff(idx) != 1):
            # Arc wraps around the (rolled) index 0; only possible for the
            # inner-target arc, which is reported as (first, last) anyway.
            return (int(idx[0]), int(idx[-1]))
        return (int(idx[0]), int(idx[-1]))

    pf = between(pos[2], pos[3])
    if len(pf) == 0:
        raise ValueError("No vessel nodes on the PF side between the strike points")
    return VesselSplit(
        vessel=v,
        main=rng(main),
        pf=rng(pf),
        outer_target=rng(between(pos[1], pos[2])),
        inner_target=rng(between(pos[3], length)),
    )
