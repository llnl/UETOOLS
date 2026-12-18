"""DEGAS2 runs from UETOOLS: run directories, execution and run control.

Two front ends share :class:`DEGAS2Base`:

:class:`DEGAS2coupling`  UEDGE plasma -> DEGAS2 neutrals (``uedge`` build).
                         ``boundary='vessel'`` uses the vessel as material
                         boundary (vacuum regions tracked),
                         ``boundary='plasma'`` the UEDGE mesh boundary.
:class:`DEGAS2vnm`       vacuum neutral model, outer wall + PF region
                         (``default`` build) -> ``transport_matrix.h5``.

Run directory layout (``runpath``)::

    degas2infiles/   all inputs; the working directory of every DEGAS2 step
        degas2.in, pr.input, tally.input, dg.in, db.in, rb.in, wall file,
        browser script, catalogs/ (run-local pmi/reactions + .nc index),
        d2data -> <DEGAS2 root>/data, tallies/ (outputbrowser text files)
    degas2output/    pr.nc dg.nc bk.nc tally.nc polygons.nc degas2_output.nc

Every path written into the DEGAS2 inputs is relative to ``degas2infiles``,
so the run directory can be mounted anywhere (container) and paths stay
below DEGAS2's 96-character Fortran limit.

Executors
---------
``executor='docker'`` (default) runs the steps in the PLS-ERD image through
``pls_erd.Degas2Runner``. ``executor='native'`` runs a local DEGAS2 build:
pass ``degas2_bin`` (default build) and, for the coupling,
``degas2_bin_uedge`` (directory holding the uedge-build ``defineback``),
or set ``$DEGAS2_BIN`` / ``$DEGAS2_BIN_UEDGE``. Both executors drive the
same ``degas2-pipeline.sh``.

Settings
--------
``settings={'pr': {...}, 'dg': {...}, 'surfaces': [...], 'db': [...], 'rb': {...},
'run_control': {...}, 'env': {...}}`` - one dictionary per DEGAS2 file,
keyed by DEGAS2 keywords; see :mod:`uetools.UeDEGAS.Settings`. The friendly
kwargs below fill the same files; explicit ``settings`` entries win.

Run control
-----------
Keyword arguments ``seed``, ``nflights``, ``spaced_seeds``,
``seed_spacing``, ``checkpoints``, ``scale`` are applied to ``bk.nc``
between ``defineback`` and ``tallysetup``; ``bgk``/``bgk_max``/``bgk_tol``
(``bgk_tol_dens``/``bgk_tol_pres``) control neutral-neutral collisions.
See :mod:`uetools.UeDEGAS.RunControl`.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

from . import Inputs
from .RunControl import RUNTIME_KWARGS, bgk_environment, read_run_control, set_run_control

CONTAINER_DEGAS2_ROOT = "/opt/degas2-trunk"
STAGE1 = ("datasetup", "problemsetup", "geometry", "background")
STAGE2 = ("tallysetup", "flighttest", "postprocess")
BGK_KWARGS = ("bgk_max", "bgk_tol", "bgk_tol_dens", "bgk_tol_pres")


def _find_pipeline_script():
    """degas2-pipeline.sh of an installed/checked-out PLS-ERD, if any."""
    env = os.environ.get("DEGAS2_PIPELINE")
    if env:
        return Path(env)
    try:
        import pls_erd.runner as r

        return Path(r._DEFAULT_HOST_SCRIPT)
    except Exception:
        return None


class DEGAS2Base:
    """Shared run-directory, execution and run-control machinery."""

    build = "uedge"
    pr_template = "pr_coupling"

    def __init__(self, runpath, inpath=None, overwrite=False, executor="docker",
                 degas2_bin=None, degas2_bin_uedge=None, degas2_root=None,
                 image=None, mpi_np=0, bgk=False, settings=None, **kwargs):
        self.runpath = Path(runpath).absolute()
        self.runfilepath = self.runpath / "degas2infiles"
        self.outpath = self.runpath / "degas2output"
        self.inpath = Path(inpath).absolute() if inpath is not None else None
        if executor not in ("docker", "native"):
            raise ValueError("executor must be 'docker' or 'native'")
        self.executor = executor
        self.image = image
        self.mpi_np = mpi_np
        self.bgk = bgk
        self.degas2_bin = degas2_bin or os.environ.get("DEGAS2_BIN")
        self.degas2_bin_uedge = degas2_bin_uedge or os.environ.get("DEGAS2_BIN_UEDGE")
        if degas2_root is None:
            if executor == "docker":
                degas2_root = CONTAINER_DEGAS2_ROOT
            else:
                degas2_root = os.environ.get("DEGAS2_PATH") or (
                    str(Path(self.degas2_bin).parents[1]) if self.degas2_bin else None)
        if degas2_root is None:
            raise ValueError(
                "Native executor needs degas2_root (DEGAS2 source/install root with data/) "
                "or degas2_bin=<root>/build/bin"
            )
        self.degas2_root = str(degas2_root)
        from . import Settings

        self.settings = Settings.validate(settings)
        self.run_control = self._split_runtime(kwargs)
        self.run_control.update(Settings.run_control_kwargs(self.settings.get("run_control")))
        bad = set(self.run_control) - set(RUNTIME_KWARGS) - set(BGK_KWARGS)
        if bad:
            raise ValueError(f"settings['run_control']: unknown key(s) {sorted(bad)}")
        self.result = None
        self.logs = []

        if self.runpath.exists():
            if not overwrite:
                existing = [p for p in (self.runfilepath, self.outpath) if p.exists()]
                if existing:
                    raise FileExistsError(
                        f"{self.runpath} already holds a DEGAS2 run; pass overwrite=True"
                    )
            else:
                for p in (self.runfilepath, self.outpath):
                    if p.exists():
                        shutil.rmtree(p)
        self.runfilepath.mkdir(parents=True, exist_ok=True)
        self.outpath.mkdir(parents=True, exist_ok=True)

    # -- kwargs -----------------------------------------------------------
    def _split_runtime(self, kwargs):
        rc = {}
        for key in list(kwargs):
            if key in RUNTIME_KWARGS or key in BGK_KWARGS:
                rc[key] = kwargs.pop(key)
        if kwargs:
            raise TypeError(f"Unknown keyword argument(s): {', '.join(sorted(kwargs))}")
        return rc

    def update_run_control(self, **kwargs):
        """Change run-control settings for the next :meth:`run`."""
        self.run_control.update(self._split_runtime(kwargs))

    # -- common setup -----------------------------------------------------
    def _setup_common(self, problem_kwargs=None):
        """pr.input/tally.input (user dir or templates), catalogs, degas2.in."""
        from . import Settings

        problem_kwargs = dict(problem_kwargs or {})
        problem_kwargs.setdefault("bgk", self.bgk)
        self.inputs_used = Inputs.stage_inputs(
            self.runfilepath, self.inpath, pr_template=self.pr_template, **problem_kwargs)
        Settings.edit_file(self.runfilepath / "pr.input", Settings.apply_pr,
                           self.settings.get("pr"), Settings.materials_used(self.settings))
        Inputs.link_data(self.runfilepath, f"{self.degas2_root.rstrip('/')}/data")
        upstream = Path(self.degas2_root) / "data" / "templates"
        self.catalogs = Inputs.write_catalogs(
            self.runfilepath, upstream if upstream.is_dir() else None)
        Inputs.write_degas2in(self.runfilepath / "degas2.in",
                              outdir_rel=os.path.relpath(self.outpath, self.runfilepath))
        (self.runfilepath / "tallies").mkdir(exist_ok=True)
        self.bgk_active = Inputs.has_bgk((self.runfilepath / "pr.input").read_text())

    def pipeline_env(self):
        """Environment for degas2-pipeline.sh (file names, BGK controls)."""
        env = {"DEGAS2_DG_IN": "dg.in", "DEGAS2_DB_IN": "db.in",
               "DEGAS2_TALLYDIR": "tallies"}
        if getattr(self, "browser", None):
            env["DEGAS2_BROWSER"] = self.browser
        env.update(bgk_environment(**{k: self.run_control[k] for k in BGK_KWARGS
                                      if k in self.run_control}))
        from .Settings import env_strings

        env.update(env_strings(self.settings.get("env")))
        return env

    # -- execution --------------------------------------------------------
    def _execute(self, steps, stream=True, skip_postprocess=False):
        env = self.pipeline_env()
        if self.executor == "docker":
            from pls_erd import Degas2Runner

            runner = Degas2Runner(image=self.image)
            res = runner.run(self.runfilepath, mpi_np=self.mpi_np, stream=stream,
                             skip_postprocess=skip_postprocess, build=self.build,
                             steps=list(steps), env=env)
            self.logs.append(res.logs)
            return res.returncode
        script = _find_pipeline_script()
        if script is None or not script.is_file():
            raise FileNotFoundError(
                "degas2-pipeline.sh not found; install pls_erd or set $DEGAS2_PIPELINE")
        if not self.degas2_bin:
            raise ValueError("Native executor needs degas2_bin or $DEGAS2_BIN")
        full = dict(os.environ, **env)
        full.update({
            "DEGAS2_INFILES": str(self.runfilepath), "DEGAS2_OUTPUT": str(self.outpath),
            "DEGAS2_BUILD": self.build, "DEGAS2_STEPS": " ".join(steps),
            "DEGAS2_BIN": str(self.degas2_bin), "MPI_NP": str(int(self.mpi_np)),
            "SKIP_POSTPROCESS": "1" if skip_postprocess else "0",
        })
        if self.degas2_bin_uedge:
            full["DEGAS2_BIN_UEDGE"] = str(self.degas2_bin_uedge)
        elif self.build == "uedge":
            raise ValueError("Native coupling run needs degas2_bin_uedge "
                             "(uedge-build defineback) or $DEGAS2_BIN_UEDGE")
        proc = subprocess.run(["bash", str(script)], env=full, text=True,
                              capture_output=not stream)
        if not stream:
            self.logs.append(proc.stdout + proc.stderr)
        return proc.returncode

    def run(self, stream=True, skip_postprocess=False, **kwargs):
        """Run DEGAS2: geometry/background, run-control edits, flights.

        Keyword arguments update the run control (see module docstring).
        Returns the pipeline exit code (0 = success); also in ``.result``.
        """
        if kwargs:
            self.update_run_control(**kwargs)
        if not (self.runfilepath / "degas2.in").is_file():
            self.setup()
        rc = self._execute(("datasetup", "problemsetup", "geometry"), stream=stream)
        if rc == 0:
            self.after_geometry()
            rc = self._execute(("background",), stream=stream)
        if rc == 0:
            self.after_background()
        if rc != 0:
            self.result = rc
            return rc
        self.apply_run_control()
        rc = self._execute(STAGE2, stream=stream, skip_postprocess=skip_postprocess)
        self.result = rc
        if rc == 0:
            self.postprocess()
        return rc

    layout = "vessel"

    def after_geometry(self):
        """Hook after definegeometry2d: dg.nc surface edits (settings['surfaces'])."""
        self.apply_surfaces()

    def after_background(self):
        """Hook after defineback (before the bk.nc run-control edits)."""
        return None

    def apply_surfaces(self):
        from . import Settings
        from .Inputs import _entries, _parse_pr

        surf = self.settings.get("surfaces")
        if not surf:
            return None
        _, sec, _ = _parse_pr((self.runfilepath / "pr.input").read_text())
        self.surfaces_report = Settings.apply_surfaces(
            self.outpath / "dg.nc", surf, self.layout,
            materials_nc=self.runfilepath / "catalogs" / "materials.nc",
            problem_materials=_entries(sec["MATERIALS"]))
        return self.surfaces_report

    def surfaces(self):
        """Material/recycling/temperature of every material sector (from dg.nc)."""
        from .Settings import read_surfaces

        return read_surfaces(self.outpath / "dg.nc")

    def rerun_flights(self, stream=True, skip_postprocess=False, **kwargs):
        """Repeat only tallysetup/flighttest/postprocess with new run control.

        Reuses the geometry and background of the previous run; useful to
        change flights or seeds without redoing ``defineback``. For BGK runs
        ``bk.nc`` holds the last iteration's neutral background, so this
        continues the iteration.
        """
        if kwargs:
            self.update_run_control(**kwargs)
        self.apply_run_control()
        rc = self._execute(STAGE2, stream=stream, skip_postprocess=skip_postprocess)
        self.result = rc
        if rc == 0:
            self.postprocess()
        return rc

    def apply_run_control(self):
        """Write seed/flights/... into bk.nc (after defineback)."""
        nc_kwargs = {k: v for k, v in self.run_control.items() if k in RUNTIME_KWARGS}
        self.run_control_state = set_run_control(self.outpath / "bk.nc", **nc_kwargs)
        if any(k in self.run_control for k in BGK_KWARGS) and not self.bgk_active:
            print("Warning: BGK controls given but pr.input has no *_neut reaction; "
                  "pass bgk=True to add them")
        return self.run_control_state

    def run_control_settings(self):
        """Current settings in bk.nc (seed, nflights per group, ...)."""
        return read_run_control(self.outpath / "bk.nc")

    def postprocess(self):
        """Hook for subclasses (e.g. VNM matrix assembly)."""
        return None

    # -- output -----------------------------------------------------------
    @property
    def tallydir(self):
        return self.runfilepath / "tallies"

    def read_tally(self, name):
        """outputbrowser tally file ``tallies/<name>`` as a Tally object."""
        from .Tallies import read_tally

        return read_tally(self.tallydir / name)


class DEGAS2coupling(DEGAS2Base):
    """UEDGE -> DEGAS2 neutral transport on the UEDGE plasma.

    Parameters
    ----------
    case:
        Loaded UETOOLS ``Case`` (provides the mesh and writes ``uedata.u``),
        or ``None`` together with ``uedata=<path>`` to use an existing
        ``bbb.writemcnfile`` file.
    runpath:
        Run directory (created).
    boundary:
        ``'vessel'`` - vessel wall is the material boundary, vacuum regions
        tracked (2_uedge_vacuum); ``'plasma'`` - UEDGE mesh boundary is the
        material boundary (1_uedge_novacuum).
    inpath:
        Optional user directory. Its ``pr.input``/``tally.input`` replace
        the templates; a ``dg.in``/``db.in``/``rb.in`` there replaces the
        generated file (paths in it must be valid relative to
        ``degas2infiles`` or absolute).
    vessel:
        Wall file path or (N, 2) array; default the case's xlim/ylim.
    material, recyc_coef:
        Wall material and recycling coefficient (scalar or
        ``{'wall':..., 'targets':..., 'pfr':...}``).
    ion_species:
        Ion species list for rb.in (UEDGE order); default from the case.
    radial_source:
        Source the radial ion flux through the UEDGE outer and PF
        boundaries as neutrals (see :mod:`uetools.UeDEGAS.RadialSource`).
        ``None`` (default) = off; ``True`` = default model; a model name;
        or a dict of :class:`RadialSourceSpec` fields, e.g.
        ``{'model': 'molecules', 'temperature': 300, 'regions': ('outer',)}``.
        Models: ``'recycle'`` (plasma boundary: ions recycle on the wall,
        TRIM); ``'atoms'``, ``'atoms_ti'``, ``'molecules'`` (vessel
        boundary: launched from the boundary into the grid).
    """

    build = "uedge"
    pr_template = "pr_coupling"

    def __init__(self, case, runpath, boundary="vessel", inpath=None, vessel=None,
                 material="C", recyc_coef=1.0, uedata=None, ion_species=None,
                 diagnostic=True, bounds=None, radial_source=None, **kwargs):
        from .CouplingGeometry import BOUNDARIES

        if boundary not in BOUNDARIES:
            raise ValueError(f"boundary must be one of {BOUNDARIES}, got {boundary!r}")
        super().__init__(runpath, inpath=inpath, **kwargs)
        self.case = case
        self.boundary = boundary
        self.layout = boundary
        self.vessel_in = vessel
        self.material = material
        self.recyc_coef = recyc_coef
        self.uedata_in = uedata
        self.ion_species = ion_species
        self.diagnostic = diagnostic
        self.bounds = bounds
        if boundary == "plasma" and vessel is not None:
            print("Warning: boundary='plasma' ignores the vessel")
        from .RadialSource import RadialSourceSpec

        self.radial_spec = RadialSourceSpec.from_arg(radial_source, boundary)
        self.radial_plan = None

    def _ion_species(self):
        if self.ion_species is not None:
            return list(self.ion_species)
        if self.case is None:
            raise ValueError("ion_species required when no case is given")
        ions, _ = self.case.about.species_setup(True)
        out = []
        for sp in ions:
            if "D0" in sp.upper():
                continue
            out.append(sp.strip().replace("1", ""))
        return out

    def setup(self, **kwargs):
        """Write all DEGAS2 inputs."""
        from . import CouplingGeometry as CG
        from .Geometry import UedgeMesh, load_vessel

        self._setup_common(kwargs.pop("problem", None))
        rf = self.runfilepath
        # Plasma / mesh file
        if self.uedata_in is not None:
            shutil.copy2(self.uedata_in, rf / "uedata.u")
            mesh = UedgeMesh.from_uedata(rf / "uedata.u")
        else:
            from Forthon import packageobject

            runid = self.case.get("runid") or ""
            packageobject("bbb").__getattribute__("writemcnfile")(str(rf / "uedata.u"), runid)
            mesh = UedgeMesh.from_case(self.case)
        self.mesh = mesh
        user = {f: (rf / f).is_file() and self.inpath is not None
                and (self.inpath / f).is_file() for f in ("dg.in", "db.in", "rb.in")}
        if not user["rb.in"]:
            (rf / "rb.in").write_text(
                "uedge_file ./uedata.u\n"
                f"ion_species  {' '.join(self._ion_species())}\n"
                f"polygon_file {os.path.relpath(self.outpath, rf)}/polygons.nc\n")
        if not user["db.in"]:
            (rf / "db.in").write_text("plasma_file ./rb.in\n")
        if not user["dg.in"]:
            kw = {}
            if self.boundary == "vessel":
                vessel = load_vessel(self.vessel_in, case=self.case,
                                     dedupe=self.vessel_in is None)
                vessel = CG.write_vessel(rf / "vessel.dat", vessel, mesh)
                kw = dict(wallfile="./vessel.dat", vessel=vessel)
            rs = self.radial_spec
            if rs is not None and self.boundary == "vessel":
                kw.update(aux_regions=rs.regions, aux_source=rs.method != "volume")
            CG.write_dgin(rf / "dg.in", mesh, "./uedata.u",
                          f"{os.path.relpath(self.outpath, rf)}/polygons.nc",
                          boundary=self.boundary, material=self.material,
                          recyc_coef=self.recyc_coef, diagnostic=self.diagnostic,
                          bounds=self.bounds, **kw)
        elif self.radial_spec is not None:
            print("Warning: user dg.in; the radial source needs strata "
                  + ("6/7 with 'aux_stratum <n> source'" if self.boundary == "vessel"
                     else "1/2 on the UEDGE outer/PF boundaries"))

        if not (rf / "bscript").is_file():
            CG.browser_script(rf / "bscript", boundary=self.boundary,
                              diagnostic=self.diagnostic)
        self.browser = "bscript"
        self._apply_text_settings()
        if self.radial_spec is not None:
            self._db_base = (rf / "db.in").read_text()
        return self

    def _apply_text_settings(self):
        from . import Settings

        rf, st = self.runfilepath, self.settings
        if st.get("dg"):
            Settings.edit_file(rf / "dg.in", Settings.apply_dg, st["dg"], self.layout)
        if st.get("db"):
            Settings.edit_file(rf / "db.in", Settings.apply_db, st["db"])
        if st.get("rb"):
            Settings.edit_file(rf / "rb.in", Settings.apply_rb, st["rb"])


    # -- radial-flux source ---------------------------------------------
    def after_geometry(self):
        super().after_geometry()
        if self.radial_spec is not None:
            self.setup_radial_source()

    def after_background(self):
        if self.radial_spec is not None:
            self.check_radial_source()

    def setup_radial_source(self):
        """Locate the boundary faces in dg.nc and append the source groups to db.in."""
        from . import RadialSource as RS

        spec, rf = self.radial_spec, self.runfilepath
        flux = RS.resolve_flux(spec, self.mesh, self.case)
        ti, te, _ = RS.read_uedata_plasma(rf / "uedata.u", self.mesh)
        faces = RS.collect_faces(spec, self.mesh, flux, ti, te)
        plan = RS.RadialSourcePlan(spec, self.boundary, faces)
        strata = RS.VESSEL_STRATA if self.boundary == "vessel" else RS.PLASMA_STRATA
        active = [f for f in faces if f.current > 0]
        found = RS.locate_faces(faces, self.outpath / "dg.nc", strata, self.mesh)
        nfound = sum(1 for f in active if f.segment is not None)
        if self.boundary == "plasma":
            plan.method = "plate"
        elif spec.method == "volume":
            plan.method = "volume"
        elif nfound == len(active):
            plan.method = "surface"
        elif nfound == 0 and spec.method == "auto":
            print("radial source: definegeometry2d has no 'aux_stratum ... source' support "
                  "(PLS-ERD patch); falling back to volume sources in the boundary cells")
            plan.method = "volume"
        else:
            raise RuntimeError(
                f"radial source: only {nfound}/{len(active)} boundary faces have a source "
                f"sector (found {found}); check dg.in strata {sorted(strata.values())}")
        if plan.method in ("surface", "plate"):
            bad = [f for f in active if f.segment is None]
            if bad:
                raise RuntimeError(f"radial source: {len(bad)} faces without a source sector")
        (rf / "db.in").write_text(self._db_base)
        RS.write_db_groups(rf, plan)
        self.radial_plan = plan
        print(RS.summary(plan))
        return plan

    def check_radial_source(self, rtol=1e-6):
        """Source currents in bk.nc must equal the UEDGE radial ion current."""
        from . import RadialSource as RS

        plan = self.radial_plan
        n = len(plan.groups)
        got = float(np.sum(RS.radial_group_currents(self.outpath / "bk.nc", n)))
        want = float(sum(c for _, _, c in plan.groups))
        if abs(got - want) > rtol * max(abs(want), 1e-300):
            raise RuntimeError(f"radial source: bk.nc current {got:.6e} /s != {want:.6e} /s")
        print(f"radial source: {n} groups, {got:.4e} /s in bk.nc (matches UEDGE)")
        return got


class DEGAS2vnm(DEGAS2Base):
    """Vacuum neutral model, outer wall + PF region -> transport matrices.

    Parameters
    ----------
    case:
        Loaded UETOOLS ``Case`` (mesh), or ``None`` with ``uedata=<path>``.
    runpath:
        Run directory (created).
    vessel:
        Wall file path or (N, 2) array; default the case's xlim/ylim.
    nflights, strength:
        Flights and source strength [1/s] per boundary face. ``nflights``
        given here is written to db.in; ``run(nflights=...)`` overrides it
        in bk.nc.
    density_groups:
        Groups whose single-source density map is exported (default: faces
        near both targets, top, outer midplane, one PF face per leg).
    """

    build = "default"
    pr_template = "pr_vnm"
    layout = "vnm"

    def __init__(self, case, runpath, vessel=None, inpath=None, uedata=None,
                 nflights=5000, strength=1e20, density_groups=None, material="C",
                 recyc_coef=1.0, check=True, **kwargs):
        super().__init__(runpath, inpath=inpath, **kwargs)
        self.case = case
        self.vessel_in = vessel
        self.uedata_in = uedata
        self.nflights = nflights
        self.strength = strength
        self.density_groups = density_groups
        self.material = material
        self.recyc_coef = recyc_coef
        self.check = check
        self.matrices = None

    def setup(self, **kwargs):
        from . import Vnm
        from .Geometry import UedgeMesh, load_vessel

        self._setup_common(kwargs.pop("problem", None))
        if self.uedata_in is not None:
            mesh = UedgeMesh.from_uedata(self.uedata_in)
        else:
            mesh = UedgeMesh.from_case(self.case)
        self.mesh = mesh
        vessel = load_vessel(self.vessel_in, case=self.case, dedupe=self.vessel_in is None)
        self.geometry = Vnm.write_inputs(
            self.runfilepath, mesh, vessel, self.outpath, nflights=self.nflights,
            strength=self.strength, density_groups=self.density_groups,
            material=self.material, recyc_coef=self.recyc_coef,
            relative_to=self.runfilepath)
        from . import Settings

        st = self.settings
        if st.get("dg"):
            Settings.edit_file(self.runfilepath / "dg.in", Settings.apply_dg, st["dg"], "vnm")
        if st.get("db"):
            raise ValueError("settings['db'] is not supported for VNM (one group per face)")
        if st.get("rb"):
            raise ValueError("settings['rb'] is not supported for VNM (dummy plasma)")
        self.browser = "opscript"
        return self

    def run(self, stream=True, skip_postprocess=False, **kwargs):
        if kwargs:
            self.update_run_control(**kwargs)
        if not (self.runfilepath / "degas2.in").is_file():
            self.setup()
        rc = self._execute(("datasetup", "problemsetup", "geometry"), stream=stream)
        if rc == 0 and self.check:
            self.check_segments()
        if rc == 0:
            self.after_geometry()
            rc = self._execute(("background",), stream=stream)
        if rc != 0:
            self.result = rc
            return rc
        self.apply_run_control()
        rc = self._execute(STAGE2, stream=stream, skip_postprocess=skip_postprocess)
        self.result = rc
        if rc == 0:
            self.postprocess()
        return rc

    def check_segments(self):
        """Raise if any source group does not launch from its UEDGE face."""
        from . import Vnm

        bad = Vnm.check_segments(self.outpath / "polygons.nc", self.mesh,
                                 self.runfilepath / "segments.txt")
        if bad:
            lines = "\n".join(f"  group {g} ({r} ix={ix}): segment {s}, off by {d:.3g} m"
                              for g, r, ix, s, d in bad[:10])
            raise RuntimeError(f"{len(bad)} VNM source group(s) not on their face:\n{lines}")
        n = len(self.geometry.groups)
        print(f"{n}/{n} VNM source groups launch from the intended face")

    def postprocess(self):
        """Assemble outer-wall and PF matrices into degas2output/transport_matrix.h5."""
        from . import Vnm

        out = self.outpath / "transport_matrix.h5"
        self.matrices = Vnm.assemble_matrices(self.tallydir, self.runfilepath / "db.in",
                                              self.runfilepath / "segments.txt", out)
        m = self.matrices
        r0, rp = m["Mat_Dtot"].sum(1), m["Mat_pf_Dtot"].sum(1)
        print(f"VNM matrices -> {out}\n"
              f"  outer wall {m['Mat_D0'].shape}: row sums {r0.min():.4f}..{r0.max():.4f}\n"
              f"  PFR        {m['Mat_pf_D0'].shape}: row sums {rp.min():.4f}..{rp.max():.4f}\n"
              f"  outer<->PFR coupling {m['cross']:.3g} (must be 0)")
        if m["cross"] != 0:
            print("Warning: nonzero outer-wall <-> PFR coupling; check the geometry")
        return self.matrices
