"""DEGAS2 text inputs: default templates, data catalogs, degas2.in, pr.input edits.

Default templates (shipped in ``UeDEGAS/data/templates``)
--------------------------------------------------------
``pr_coupling.input``  full D/D2 physics, PMI ``dreflc hdesorbc h2desorbc``
                       (the ``1_uedge_novacuum``/``2_uedge_vacuum`` examples)
``pr_vnm.input``       minimal atom-only physics, PMI ``hdesorbc_atom``
                       (the ``4_vnm_pfr`` example)
``pr_D_all_options.input``  every D/D2 reaction and PMI, commented, for users
``tally.input``        the standard tally set used by all examples

Extra data (``UeDEGAS/data/extra``)
-----------------------------------
DEGAS2's upstream catalogs (``pmi.input``, ``reactions.input``) lack some
entries the setups need, currently only ``hdesorbc_atom``. Rather than
patching the DEGAS2 install, :func:`write_catalogs` writes run-local copies
of the catalogs with the extra entries appended and points ``degas2.in`` at
them; the corresponding ``.nc`` files are copied next to them. This works
identically for the PLS-ERD container and for a native DEGAS2 build.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

PKG_DATA = Path(__file__).resolve().parent / "data"
TEMPLATES = PKG_DATA / "templates"
EXTRA = PKG_DATA / "extra"

# Catalog entries appended to the upstream pmi.input. Each pmi.input entry
# is four logical lines: description, "symbol equation", data file, type
# (see the header of DEGAS2's data/templates/pmi.input).
EXTRA_PMI = {
    "hdesorbc_atom": (
        "hdesorbc_atom H + C -> H",
        "hdesorbc_atom.nc",
        "desorption",
        "hydrogen desorption hack (atoms only; VNM setups)",
    ),
}

# Neutral-neutral BGK reactions for D/D2 and the background species they need.
BGK_REACTIONS = ("dd_neut", "dd2_neut", "d2d_neut", "d2d2_neut")
BGK_BACKGROUND = ("D", "D2")


def template(name):
    """Path of a shipped template; ``name`` with or without ``.input``."""
    name = name if name.endswith(".input") else f"{name}.input"
    path = TEMPLATES / name
    if not path.is_file():
        avail = ", ".join(p.name for p in sorted(TEMPLATES.glob("*.input")))
        raise FileNotFoundError(f"No DEGAS2 template '{name}'. Available: {avail}")
    return path


# --------------------------------------------------------------------------- catalogs
# All paths DEGAS2 opens are written relative to the input directory, which
# is the working directory of every DEGAS2 step. The DEGAS2 data tree is
# reached through a symlink ``DATA_LINK`` in that directory, pointing to
# ``<DEGAS2 root>/data`` as seen by the executables (/opt/degas2-trunk/data
# in the container, the native install otherwise). This keeps every path
# well below DEGAS2's 96-character Fortran limit and makes the run
# directory independent of where it is mounted.
DATA_LINK = "d2data"
CATALOG_DIR = "catalogs"


def link_data(infiles, degas2_data):
    """Create/refresh the ``d2data`` symlink in ``infiles`` -> ``degas2_data``.

    The target need not exist on the host (container-only install).
    """
    link = Path(infiles) / DATA_LINK
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(str(degas2_data), target_is_directory=True)
    return link


def write_catalogs(infiles, upstream_dir=None):
    """Write run-local ``pmi.input``/``reactions.input`` with the extra entries.

    The upstream catalogs are read from ``upstream_dir`` (a DEGAS2
    ``data/templates`` directory, entries in ``D2ROOT/data/...`` form) when
    readable, else from the copies shipped in ``UeDEGAS/data/extra`` (taken
    from the same DEGAS2 version as the PLS-ERD image). Data-file paths are
    rewritten to ``./d2data/...``; the extra ``.nc`` files are copied to
    ``./catalogs/``.

    Returns ``{'pmi_infile': ..., 'reaction_infile': ...}`` (relative paths).
    """
    infiles = Path(infiles)
    out = infiles / CATALOG_DIR
    out.mkdir(parents=True, exist_ok=True)
    result = {}
    for kind in ("pmi", "reactions"):
        src = Path(upstream_dir) / f"{kind}.input" if upstream_dir else None
        if src is None or not src.is_file():
            src = EXTRA / f"{kind}.input"
        text = src.read_text()
        text = text.replace("D2ROOT/data/", f"./{DATA_LINK}/")
        text = re.sub(r"(?m)^\.\./data/", f"./{DATA_LINK}/", text)
        if kind == "pmi":
            # Equation lines look like "hdesorbc H + C -> H + H2".
            present = set(re.findall(r"(?m)^(\S+)\s+\S+\s+\+\s+\S+\s+[-=]>", text))
            for sym, (eq, ncfile, ptype, desc) in EXTRA_PMI.items():
                if sym in present:
                    continue
                shutil.copy2(EXTRA / ncfile, out / ncfile)
                text = text.rstrip("\n") + (
                    f"\n\n{desc}\n{eq}\n./{CATALOG_DIR}/{ncfile}\n{ptype}\n"
                )
        (out / f"{kind}.input").write_text(text if text.endswith("\n") else text + "\n")
        key = "pmi_infile" if kind == "pmi" else "reaction_infile"
        result[key] = f"./{CATALOG_DIR}/{kind}.input"
    return result


# --------------------------------------------------------------------------- degas2.in
def write_degas2in(fname, outdir_rel="../degas2output", problem="pr", tally="tally",
                   geometry="dg", background="bk", output="degas2_output"):
    """Write ``degas2.in`` with paths relative to the input directory.

    Static catalogs (elements, species, materials) are read from the DEGAS2
    data tree; pmi/reactions from the run-local catalogs. All ``.nc`` index
    files ``datasetup`` writes go to ``./catalogs/``, so concurrent runs
    never rewrite a shared DEGAS2 data directory.
    """
    d, c, o = f"./{DATA_LINK}", f"./{CATALOG_DIR}", outdir_rel.rstrip("/")
    lines = []
    for key in ("elements", "species", "materials"):
        lines += [f"{key}_infile {d}/{key}.input", f"{key}file {c}/{key}.nc", ""]
    lines += [f"reaction_infile {c}/reactions.input", f"reactionfile {c}/reactions.nc", ""]
    lines += [f"pmi_infile {c}/pmi.input", f"pmifile {c}/pmi.nc", ""]
    lines += [
        f"problem_infile ./{problem}.input", f"problemfile {o}/{problem}.nc", "",
        f"tally_infile ./{tally}.input", f"tallyfile {o}/{tally}.nc", "",
        f"geometryfile {o}/{geometry}.nc", "",
        f"backgroundfile {o}/{background}.nc", "",
        f"outputfile {o}/{output}.nc", "",
    ]
    Path(fname).write_text("\n".join(lines))


# --------------------------------------------------------------------------- pr.input
_SECTIONS = ("TEST", "BACKGROUND", "REACTION", "MATERIALS", "PMI")


def _parse_pr(text):
    """Split pr.input into (header lines, {section: [lines]}, order)."""
    head, sections, order, cur = [], {}, [], None
    for line in text.split("\n"):
        key = line.strip()
        if key in _SECTIONS:
            cur = key
            sections[cur] = []
            order.append(cur)
            continue
        (sections[cur] if cur else head).append(line)
    return head, sections, order


def _entries(lines):
    """Active (uncommented) tokens of a section."""
    out = []
    for line in lines:
        s = line.strip()
        if s and not s.startswith("#"):
            out += s.split()
    return out


def configure_problem(text, bgk=False, extra_reactions=(), remove_reactions=(),
                      extra_pmi=(), remove_pmi=()):
    """Edit the active entries of a ``pr.input`` text.

    ``bgk=True`` adds the D/D2 neutral-neutral reactions and the ``D``/``D2``
    background species they collide with. Entries are added on their own
    lines (``problemsetup`` crashes on trailing comments) and removed by
    commenting out, so the file stays readable.
    """
    head, sec, order = _parse_pr(text)
    for s in _SECTIONS:
        if s not in sec:
            raise ValueError(f"pr.input has no {s} section")
    if not any(line.strip().startswith("$") for line in head):
        # problemsetup skips the first non-comment line; without one it hangs.
        head.insert(0, "$Id: generated by UETOOLS $")

    def add(section, names):
        have = _entries(sec[section])
        for n in names:
            if n not in have:
                sec[section].append(n)
                have.append(n)

    def remove(section, names):
        names = set(names)
        new = []
        for line in sec[section]:
            s = line.strip()
            if s and not s.startswith("#"):
                toks = s.split()
                keep = [t for t in toks if t not in names]
                gone = [t for t in toks if t in names]
                for g in gone:
                    new.append(f"#{g}")
                if keep:
                    new.append(" ".join(keep))
                continue
            new.append(line)
        sec[section] = new

    if bgk:
        bg = _entries(sec["BACKGROUND"])
        missing = [s for s in BGK_BACKGROUND if s not in bg]
        if missing:
            # Background species are listed on one line in DEGAS2 examples;
            # keep that style by extending the first active line.
            for i, line in enumerate(sec["BACKGROUND"]):
                if line.strip() and not line.strip().startswith("#"):
                    sec["BACKGROUND"][i] = line.rstrip() + " " + " ".join(missing)
                    break
        add("REACTION", BGK_REACTIONS)
    add("REACTION", extra_reactions)
    remove("REACTION", remove_reactions)
    add("PMI", extra_pmi)
    remove("PMI", remove_pmi)

    out = list(head)
    for s in order:
        out.append(s)
        out += sec[s]
    return "\n".join(out)


def has_bgk(text):
    """True if a pr.input text activates any BGK (``*_neut``) reaction."""
    _, sec, _ = _parse_pr(text)
    return any(r.endswith("_neut") for r in _entries(sec.get("REACTION", [])))


def stage_inputs(dest, inpath=None, pr_template="pr_coupling", tally_template="tally",
                 **problem_kwargs):
    """Copy ``pr.input``/``tally.input`` into ``dest``.

    Files from ``inpath`` (a user directory) take precedence; missing ones
    fall back to the shipped templates. Any other files in ``inpath`` are
    copied too, so user-supplied ``dg.in``/``db.in``/wall files are
    available to the setup. ``problem_kwargs`` go to
    :func:`configure_problem`.
    """
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    used = {}
    if inpath is not None:
        inpath = Path(inpath)
        if not inpath.is_dir():
            raise FileNotFoundError(f"DEGAS2 input directory {inpath} does not exist")
        shutil.copytree(inpath, dest, dirs_exist_ok=True)
    for name, tmpl in (("pr.input", pr_template), ("tally.input", tally_template)):
        if not (dest / name).is_file():
            shutil.copy2(template(tmpl), dest / name)
            used[name] = f"template {tmpl}"
        else:
            used[name] = f"user {inpath}"
    pr = dest / "pr.input"
    pr.write_text(configure_problem(pr.read_text(), **problem_kwargs))
    return used
