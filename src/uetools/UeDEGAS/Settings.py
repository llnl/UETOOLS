"""DEGAS2 settings as one dictionary per DEGAS2 file.

``settings`` is a dict whose keys name the DEGAS2 file (or file edit) that a
group of settings goes to; the values use DEGAS2's own keywords::

    settings = {
        # pr.input (problemsetup): sections by their DEGAS2 name
        "pr": {"REACTION": {"add": ["dd_neut"], "remove": ["h2pdis_n3"]},
               "MATERIALS": {"add": ["mo"]},
               "PMI": {"add": ["D_refl_strim_Mo"]}},
        # dg.in (definegeometry2d): polygon keywords per stratum, plus
        # top-level keywords under "global"
        "dg": {"wall": {"material": "mo", "recyc_coef": 0.99, "temperature": 400},
               4: {"recyc_coef": 1.0},
               "global": {"bounds": "0.75 2.5 0.0 3.1"}},
        # dg.nc after definegeometry2d (UETOOLS construct): wall/target
        # properties of every material surface inside an area
        "surfaces": [{"area": {"R": (1.6, 2.5), "Z": (0.0, 1.0)},
                      "recyc_coef": 0.9, "material": "mo", "temperature": 350}],
        # db.in (defineback): extra source groups, DEGAS2 keywords
        "db": [{"source_type": "puff", "source_geom": "surface",
                "source_species": "D2", "source_root_sp": "D2",
                "source_stratum": 3, "source_segment": 40,
                "source_strength": 1e21, "specify_current": True,
                "source_nflights": 1000}],
        # rb.in (uedgeback): keywords; bdy_* per stratum
        "rb": {"bdy_ti": {1: 1.0}, "bdy_te": {1: 1.0},
               "bdy_ni": {"D+": {1: 1e15}}},
        # bk.nc after defineback: run control (UETOOLS names or bk.nc names)
        "run_control": {"seed": 7, "source_num_flights": {1: 5000}},
        # environment of the pipeline (e.g. BGK controls of flighttest)
        "env": {"DEGAS2_BGK_MAX": 10},
    }

Stratum names in ``dg``/``surfaces``: ``boundary='vessel'``: ``wall`` (3),
``targets`` (4, targets + PF wall); ``boundary='plasma'``: ``wall`` (1),
``pfr`` (2), ``targets`` (3); VNM: ``wall`` (2), ``pfr`` (5). Integers are
stratum numbers.

Temperatures are in K (DEGAS2's ``dg.in`` unit). A material used anywhere
(``dg`` or ``surfaces``) is added to the ``pr.input`` MATERIALS together
with its default PMI (:data:`MATERIAL_PMI`) unless the user lists PMI for
it explicitly.

The friendly keyword arguments of the runners (``material``,
``recyc_coef``, ``seed``, ``nflights``, ``bgk``, ...) are shorthands that
fill the same dictionaries; explicit ``settings`` entries take precedence.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path

import numpy as np

FILES = ("pr", "dg", "surfaces", "db", "rb", "run_control", "env")

STRATA = {
    "vessel": {"wall": 3, "targets": 4},
    "plasma": {"wall": 1, "pfr": 2, "targets": 3},
    "vnm": {"wall": 2, "pfr": 5},
}

# Default PMI for D/D2 per material, in the style of the shipped pr.input
# (reflection + atom desorption + molecule desorption).
MATERIAL_PMI = {
    "C": ("dreflc", "hdesorbc", "h2desorbc"),
    "mo": ("D_refl_strim_Mo", "h_des_maxw_mo", "h2_des_maxw_mo"),
    "Fe": ("D_refl_trim_Fe", "h_des_maxw_fe", "h2_des_maxw_fe"),
    "Li": ("hdesorbLi", "h2_des_maxw_Li"),
    "LiOH": ("h_des_maxw_LiOH", "h2_des_maxw_LiOH"),
    "TiC": ("h_des_maxw_TiC", "h2_des_maxw_TiC"),
}

POLYGON_KEYWORDS = ("material", "temperature", "recyc_coef", "triangle_area")
# definegeometry2d defaults. Polygon properties are *inherited* by the
# following polygons, so a keyword set on one polygon is written with its
# default on every other polygon that does not set it.
POLYGON_DEFAULTS = {"temperature": 300.0, "recyc_coef": 1.0, "triangle_area": 1.0e-3}
SURFACE_PROPS = ("material", "recyc_coef", "temperature")
KB = 1.380649e-23


# --------------------------------------------------------------------------- merge
def validate(settings):
    if settings is None:
        return {}
    if not isinstance(settings, dict):
        raise TypeError("settings must be a dict keyed by DEGAS2 file: " + ", ".join(FILES))
    bad = set(settings) - set(FILES)
    if bad:
        raise ValueError(f"Unknown settings key(s) {sorted(bad)}; valid: {FILES}")
    s = copy.deepcopy(settings)
    if isinstance(s.get("surfaces"), dict):
        s["surfaces"] = [s["surfaces"]]
    if isinstance(s.get("db"), dict):
        s["db"] = [s["db"]]
    return s


def merge(base, override):
    """Recursive dict merge; lists are concatenated, scalars overridden."""
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge(out[k], v)
        elif isinstance(v, list) and isinstance(out.get(k), list):
            out[k] = out[k] + copy.deepcopy(v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def stratum_of(key, layout):
    if isinstance(key, (int, np.integer)):
        return int(key)
    if isinstance(key, str) and key.isdigit():
        return int(key)
    names = STRATA[layout]
    if key not in names:
        raise ValueError(f"Unknown stratum name {key!r} for {layout!r}; use {sorted(names)} "
                         "or a stratum number")
    return names[key]


def materials_used(settings):
    mats = []
    for key, props in (settings.get("dg") or {}).items():
        if key != "global" and isinstance(props, dict) and props.get("material"):
            mats.append(props["material"])
    for s in settings.get("surfaces") or []:
        if s.get("material"):
            mats.append(s["material"])
    return list(dict.fromkeys(mats))


# --------------------------------------------------------------------------- pr.input
def _as_add_remove(v):
    if isinstance(v, dict):
        bad = set(v) - {"add", "remove"}
        if bad:
            raise ValueError(f"pr section edits take 'add'/'remove', got {sorted(bad)}")
        return list(v.get("add", ())), list(v.get("remove", ()))
    return list(v), []


def apply_pr(text, pr, materials=()):
    """Edit a pr.input text: ``{SECTION: [names] | {'add': [...], 'remove': [...]}}``.

    ``materials`` (used in the geometry) are added to MATERIALS with their
    default PMI unless the PMI section already handles them.
    """
    from .Inputs import _SECTIONS, _entries, _parse_pr

    pr = {k.upper(): v for k, v in (pr or {}).items()}
    bad = set(pr) - set(_SECTIONS)
    if bad:
        raise ValueError(f"Unknown pr.input section(s) {sorted(bad)}; valid: {_SECTIONS}")
    head, sec, order = _parse_pr(text)
    edits = {s: _as_add_remove(v) for s, v in pr.items()}
    mat_add, mat_rm = edits.get("MATERIALS", ([], []))
    pmi_add, pmi_rm = edits.get("PMI", ([], []))
    have_mats = _entries(sec["MATERIALS"])
    for m in materials:
        if m not in have_mats and m not in mat_add:
            mat_add.append(m)
    have_pmi = set(_entries(sec["PMI"])) | set(pmi_add)
    for m in list(dict.fromkeys(list(materials) + mat_add)):
        defaults = MATERIAL_PMI.get(m)
        if defaults is None:
            if not pmi_add:
                print(f"Warning: no default PMI known for material {m!r}; add its PMI "
                      "under settings['pr']['PMI'] (otherwise it absorbs everything)")
            continue
        if not any(p in have_pmi for p in defaults):
            pmi_add += [p for p in defaults if p not in pmi_add]
    edits["MATERIALS"] = (mat_add, mat_rm)
    edits["PMI"] = (pmi_add, pmi_rm)

    for s, (add, rm) in edits.items():
        lines = sec[s]
        names = set(rm)
        if names:
            new = []
            for line in lines:
                t = line.strip()
                if t and not t.startswith("#"):
                    toks = t.split()
                    new += [f"#{g}" for g in toks if g in names]
                    keep = [g for g in toks if g not in names]
                    if keep:
                        new.append(" ".join(keep))
                    continue
                new.append(line)
            lines = new
        have = _entries(lines)
        if s in ("TEST", "BACKGROUND"):
            missing = [a for a in add if a not in have]
            if missing:
                for i, line in enumerate(lines):
                    if line.strip() and not line.strip().startswith("#"):
                        lines[i] = line.rstrip() + " " + " ".join(missing)
                        break
                else:
                    lines.append(" ".join(missing))
        else:
            # one entry per line, inserted after the last active entry
            last = max((i for i, line in enumerate(lines)
                        if line.strip() and not line.strip().startswith("#")), default=-1)
            new_entries = [a for a in add if a not in have]
            lines[last + 1:last + 1] = new_entries
        sec[s] = lines
    out = list(head)
    for s in order:
        out.append(s)
        out += sec[s]
    return "\n".join(out)


# --------------------------------------------------------------------------- dg.in
_BLOCK_END = re.compile(r"^\s*(new_polygon|new_zone|new_diagnostic|polygon_nc_file|end)\b")


def _fmt(v):
    if isinstance(v, bool):
        return ""
    if isinstance(v, (list, tuple)):
        return " ".join(_fmt(x) for x in v)
    if isinstance(v, float):
        return repr(v)
    return str(v)


def apply_dg(text, dg, layout):
    """Set polygon keywords per stratum and top-level keywords in a dg.in text."""
    dg = dict(dg or {})
    glob = dg.pop("global", {}) or {}
    per = {}
    for key, props in dg.items():
        if not isinstance(props, dict):
            raise ValueError(f"settings['dg'][{key!r}] must be a dict of polygon keywords")
        bad = set(props) - set(POLYGON_KEYWORDS)
        if bad:
            raise ValueError(f"Unsupported dg.in polygon keyword(s) {sorted(bad)}; "
                             f"valid: {POLYGON_KEYWORDS}")
        per.setdefault(stratum_of(key, layout), {}).update(props)
    lines = text.split("\n")
    # top-level keywords (before end_prep)
    if glob:
        end = next(i for i, line in enumerate(lines) if line.strip().startswith("end_prep"))
        for kw, val in glob.items():
            new = f"{kw} {_fmt(val)}".rstrip()
            idx = [i for i in range(end) if lines[i].split()[:1] == [kw]]
            if idx:
                lines[idx[0]] = new
            else:
                lines.insert(end, new)
                end += 1
    used = {kw for props in per.values() for kw in props}
    found = set()
    i = 0
    while i < len(lines):
        if lines[i].strip() != "new_polygon":
            i += 1
            continue
        j = i + 1
        while j < len(lines) and not _BLOCK_END.match(lines[j]):
            j += 1
        block = lines[i + 1:j]
        st = next((int(b.split()[1]) for b in block if b.split()[:1] == ["stratum"]), None)
        props = dict(per.get(st, {}))
        if st in per:
            found.add(st)
        for kw in used - set(props):
            have = any(b.split()[:1] == [kw] for b in block)
            if not have and kw in POLYGON_DEFAULTS and st is not None:
                props[kw] = POLYGON_DEFAULTS[kw]
        if props:
            for kw, val in props.items():
                new = f"   {kw} {_fmt(val)}"
                k = next((n for n, b in enumerate(block) if b.split()[:1] == [kw]), None)
                if k is not None:
                    if st in per and kw in per[st]:
                        block[k] = new
                else:
                    s = next(n for n, b in enumerate(block) if b.split()[:1] == ["stratum"])
                    block.insert(s + 1, new)
            lines[i + 1:j] = block
            j = i + 1 + len(block)
        i = j
    missing = set(per) - found
    if missing:
        raise ValueError(f"settings['dg']: no polygon with stratum {sorted(missing)} in dg.in")
    return "\n".join(lines)


# --------------------------------------------------------------------------- dg.nc
def _inside(area, pts):
    """Boolean mask of points (N, 2) inside ``area``."""
    if "polygon" in area:
        from matplotlib.path import Path as MPath

        return MPath(np.asarray(area["polygon"], float)).contains_points(pts)
    mask = np.ones(len(pts), bool)
    for k, col in (("R", 0), ("Z", 1)):
        if k in area:
            lo, hi = area[k]
            mask &= (pts[:, col] >= lo) & (pts[:, col] <= hi)
    return mask


def apply_surfaces(dg_nc, surfaces, layout, materials_nc=None, problem_materials=None,
                   verbose=True):
    """Edit material/recyc_coef/temperature of wall and target sectors in dg.nc.

    Each entry selects the material sectors whose midpoint lies in
    ``area`` (``{'R': (lo, hi), 'Z': (lo, hi)}`` or ``{'polygon': [[R, Z], ...]}``;
    omitted = everywhere) and, optionally, in ``strata`` (names or numbers).
    Entries are applied in order. Returns ``[(entry index, n sectors)]``.
    """
    from scipy.io import netcdf_file

    mat_index = None
    if any(s.get("material") for s in surfaces):
        if materials_nc is None:
            raise ValueError("materials catalog needed to set a material")
        with netcdf_file(str(materials_nc), "r", mmap=False) as m:
            syms = [b"".join(r).decode().strip() for r in m.variables["materials_sy"].data]
        mat_index = {s: i + 1 for i, s in enumerate(syms)}
    report = []
    with netcdf_file(str(dg_nc), "a", mmap=False) as g:
        v = g.variables
        strata = np.array(v["strata"].data)
        pts = np.array(v["sector_points"].data)
        mid = 0.5 * (pts[:, 0, :] + pts[:, 1, :])[:, [0, 2]]
        kinds = []
        for kind in ("target", "wall"):
            n = int(v[f"sc_{kind}_num"].getValue())
            if n > 0:
                kinds.append((kind, n))
        for e, s in enumerate(surfaces):
            bad = set(s) - set(SURFACE_PROPS) - {"area", "strata"}
            if bad:
                raise ValueError(f"settings['surfaces'][{e}]: unknown key(s) {sorted(bad)}")
            props = {k: s[k] for k in SURFACE_PROPS if k in s}
            if not props:
                raise ValueError(f"settings['surfaces'][{e}] sets nothing")
            if "recyc_coef" in props and not 0 <= float(props["recyc_coef"]) <= 1:
                raise ValueError("recyc_coef must be within [0, 1]")
            sel_strata = None
            if s.get("strata") is not None:
                st = s["strata"] if isinstance(s["strata"], (list, tuple)) else [s["strata"]]
                sel_strata = {stratum_of(x, layout) for x in st}
            if "material" in props:
                if props["material"] not in mat_index:
                    raise ValueError(f"material {props['material']!r} not in the materials "
                                     f"catalog {sorted(mat_index)}")
                if problem_materials is not None and props["material"] not in problem_materials:
                    raise ValueError(f"material {props['material']!r} not in pr.input MATERIALS")
            count = 0
            for kind, n in kinds:
                sec = np.array(v[f"{kind}_sector"].data)[1:n + 1]
                ok = _inside(s.get("area", {}), mid[sec])
                if sel_strata is not None:
                    ok &= np.isin(strata[sec], list(sel_strata))
                idx = np.where(ok)[0] + 1
                if not len(idx):
                    continue
                count += len(idx)
                if "recyc_coef" in props:
                    a = np.array(v[f"{kind}_recyc_coef"].data)
                    a[idx] = float(props["recyc_coef"])
                    v[f"{kind}_recyc_coef"][:] = a
                if "temperature" in props:
                    a = np.array(v[f"{kind}_temperature"].data)
                    a[idx] = float(props["temperature"]) * KB
                    v[f"{kind}_temperature"][:] = a
                if "material" in props:
                    a = np.array(v[f"{kind}_material"].data)
                    a[idx] = mat_index[props["material"]]
                    v[f"{kind}_material"][:] = a
            if count == 0:
                print(f"Warning: settings['surfaces'][{e}] selects no material surface")
            report.append((e, count))
            if verbose:
                print(f"surfaces[{e}]: {props} on {count} sectors")
    return report


def read_surfaces(dg_nc):
    """Midpoints, stratum and material properties of every material sector."""
    from scipy.io import netcdf_file

    out = []
    with netcdf_file(str(dg_nc), "r", mmap=False) as g:
        v = g.variables
        strata = np.array(v["strata"].data)
        pts = np.array(v["sector_points"].data)
        for kind in ("target", "wall"):
            n = int(v[f"sc_{kind}_num"].getValue())
            if n <= 0:
                continue
            sec = np.array(v[f"{kind}_sector"].data)[1:n + 1]
            for j, k in enumerate(sec, 1):
                m = 0.5 * (pts[k, 0] + pts[k, 1])
                out.append(dict(kind=kind, sector=int(k), stratum=int(strata[k]),
                                R=float(m[0]), Z=float(m[2]),
                                material=int(v[f"{kind}_material"].data[j]),
                                recyc_coef=float(v[f"{kind}_recyc_coef"].data[j]),
                                temperature=float(v[f"{kind}_temperature"].data[j]) / KB))
    return out


# --------------------------------------------------------------------------- db.in / rb.in
def db_group(group):
    """One ``new_source_group`` block from a dict of DEGAS2 keywords."""
    lines = ["new_source_group"]
    for kw, val in group.items():
        if isinstance(val, bool):
            if val:
                lines.append(f"  {kw}")
            continue
        lines.append(f"  {kw} {_fmt(val)}")
    lines.append("end_source_group")
    return "\n".join(lines) + "\n"


def apply_db(text, groups):
    if not groups:
        return text
    blocks = []
    for k, g in enumerate(groups):
        if "source_type" not in g or "source_species" not in g:
            raise ValueError(f"settings['db'][{k}] needs at least source_type and source_species")
        g = dict(g)
        g.setdefault("source_root_sp", g["source_species"])
        if g["source_type"] == "vol_source":
            g.setdefault("source_geom", "volume")
        else:
            g.setdefault("source_geom", "surface")
        blocks.append(db_group(g))
    return text.rstrip("\n") + "\n\n# ---- settings['db'] (UETOOLS)\n" + "\n".join(blocks)


RB_BDY = ("bdy_ni", "bdy_vr", "bdy_vz", "bdy_vphi", "bdy_ti", "bdy_te")


def apply_rb(text, rb):
    """Set rb.in keywords; ``bdy_*`` as ``{stratum: value}`` (``bdy_ti/te`` in eV)
    or ``{species: {stratum: value}}`` for the species-dependent ones."""
    if not rb:
        return text
    lines = [line for line in text.split("\n")]
    for kw, val in rb.items():
        if kw in RB_BDY:
            lines = [line for line in lines if line.split()[:1] != [kw]]
            if kw in ("bdy_ti", "bdy_te"):
                for st, x in val.items():
                    lines.append(f"{kw} {int(st)} {float(x):g}")
            else:
                for sp, per in val.items():
                    for st, x in per.items():
                        lines.append(f"{kw} {sp} {int(st)} {float(x):g}")
        else:
            new = f"{kw} {_fmt(val)}"
            idx = [i for i, line in enumerate(lines) if line.split()[:1] == [kw]]
            if idx:
                lines[idx[0]] = new
            else:
                lines.append(new)
    return "\n".join(line for line in lines if line.strip()) + "\n"


# --------------------------------------------------------------------------- bk.nc / env
RUN_CONTROL_ALIASES = {
    "so_seed_decimal": "seed",
    "so_spaced_seeds": "spaced_seeds",
    "so_seed_spacing": "seed_spacing",
    "source_num_flights": "nflights",
    "source_num_checkpoints": "checkpoints",
    "source_scale_factor": "scale",
}


def run_control_kwargs(rc):
    """Map bk.nc variable names to the RunControl kwargs."""
    out = {}
    for k, v in (rc or {}).items():
        out[RUN_CONTROL_ALIASES.get(k, k)] = v
    return out


def env_strings(env):
    return {str(k): str(v) for k, v in (env or {}).items()}


# --------------------------------------------------------------------------- file helpers
def edit_file(path, func, *args, **kwargs):
    path = Path(path)
    path.write_text(func(path.read_text(), *args, **kwargs))
