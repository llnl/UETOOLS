# UeDEGAS — DEGAS2 neutrals for UEDGE cases

`uetools.UeDEGAS` sets up, runs and reads DEGAS2 Monte Carlo neutral
transport for a UEDGE case. It writes every DEGAS2 input from the case (grid,
plasma, vessel, sources). It runs the DEGAS2 pipeline in the PLS-ERD Docker
image or with a local build. It also lets you change run settings between the
pipeline steps.

Three kinds of run:

| Run | Entry point | Result |
|---|---|---|
| Coupling, vessel wall as material boundary | `Case.run_DEGAS2(path, boundary="vessel")` | tallies on the UEDGE grid and in the vacuum regions |
| Coupling, UEDGE boundary as material boundary | `Case.run_DEGAS2(path, boundary="plasma")` | tallies on the UEDGE grid |
| Vacuum neutral model (outer wall + private flux) | `Case.run_DEGAS2vnm(path)` | `transport_matrix.h5` for UEDGE's VNM |

Requirements:
- UEDGE and UETOOLS.
- Either the `degas2:latest` image from PLS-ERD (default executor) or a native
  DEGAS2 build.
- `scipy`; `shapely` for the vessel split; `h5py` for VNM.

The examples below use the `nomol-lores` case shipped with PLS-ERD. Start
Python in the case directory, since UEDGE reads its rate files from there:

```python
from uetools import Case
c = Case("input.yaml")
```

---

## 1. Coupling run

```python
d = c.run_DEGAS2("runs/base", boundary="vessel", nflights=1000, overwrite=True)
d.result                                          # 0 = success
nD = d.read_tally("neutral_density").zone_values("D")
wall = d.read_tally("current_incident_on_wall")
```

Step by step, to inspect or edit the inputs before running:

```python
d = c.add_DEGAS2runner(None, "runs/x", boundary="plasma", overwrite=True)
d.setup()                          # writes runs/x/degas2infiles/
d.run(nflights=200)                # geometry, background, flights, tallies
d.rerun_flights(nflights=5000, seed=7)   # reuse geometry/background
d.run_control_settings()           # seed, flights per source group, ...
```

The first argument of `add_DEGAS2runner` is an optional directory of your own
DEGAS2 inputs. Any `pr.input`, `tally.input`, `dg.in`, `db.in` or `rb.in`
found there replaces the generated file; without it, the shipped templates
are used.

### Run directory

```
runs/x/
  degas2infiles/   pr.input tally.input dg.in db.in rb.in uedata.u vessel.dat degas2.in
                   catalogs/ d2data -> DEGAS2 data, tallies/ (outputbrowser text files)
  degas2output/    pr.nc dg.nc polygons.nc bk.nc tally.nc degas2_output.nc
```

All paths inside the inputs are relative, so run directories can be moved
or mounted anywhere.

### Geometries

- `boundary="vessel"`: the vacuum regions between the UEDGE grid and the
  vessel are tracked. The vessel is split automatically at the strike points.
  - Strata: 1 SOL vacuum, 2 PF vacuum, 3 main wall, 4 targets + PF wall,
    5 core (absorbing).
  - Stratum 6 is the UEDGE outer boundary, used by the `total_pv_current`
    diagnostic.
- `boundary="plasma"`: the UEDGE boundary is the wall, as UEDGE's fluid
  neutrals see it.
  - Strata: 1 main wall, 2 PF wall, 3 targets, 4 core.

The vessel defaults to UEDGE `xlim/ylim`; pass `vessel="wallfile"` or an
`(N, 2)` array to use another one.

---

## 2. Run control (seed, flights, BGK)

These are applied to `bk.nc` after `defineback`, so they can change between
runs without regenerating the geometry:

```python
d = c.run_DEGAS2("runs/rc", nflights={1: 5000, 2: 5000}, seed=12345,
                 spaced_seeds=True, overwrite=True)
d.rerun_flights(nflights=20000)           # more statistics, same setup
```

| kwarg | meaning |
|---|---|
| `seed` | random seed (default 12); runs are deterministic per seed |
| `nflights` | flights per source group: int, list or `{group: n}` |
| `spaced_seeds`, `seed_spacing` | independent random stream per group |
| `checkpoints`, `scale` | per-group checkpoints / source scale factor |

Neutral–neutral collisions (BGK). `bgk=True` adds the D/D2 reactions to
`pr.input`. The iteration controls are read at run time by the patched
`flighttest`:

```python
d = c.run_DEGAS2("runs/bgk", bgk=True, bgk_max=10, bgk_tol=1e-4, overwrite=True)
```

---

## 3. Settings: one dictionary per DEGAS2 file

`settings=` gives direct access to every DEGAS2 input using DEGAS2's own
keywords. The kwargs above are shorthands that fill the same files;
explicit `settings` entries win.

| key | goes to | contents |
|---|---|---|
| `pr` | `pr.input` | sections `TEST`, `BACKGROUND`, `REACTION`, `MATERIALS`, `PMI`: a list (add) or `{"add": [...], "remove": [...]}` |
| `dg` | `dg.in` | polygon keywords (`material`, `recyc_coef`, `temperature` [K], `triangle_area`) per stratum; `"global"`: top-level keywords |
| `surfaces` | `dg.nc` (after `definegeometry2d`) | list of area-based edits of `material`, `recyc_coef`, `temperature` [K] |
| `db` | `db.in` | list of extra source groups |
| `rb` | `rb.in` | `bdy_ti`/`bdy_te` `{stratum: eV}`, `bdy_ni`/`bdy_v*` `{species: {stratum: value}}` |
| `run_control` | `bk.nc` | `so_seed_decimal`, `source_num_flights`, ... (or the kwarg names) |
| `env` | pipeline environment | e.g. `DEGAS2_BGK_MAX` |

Strata can be given by number or by name:

| layout | names |
|---|---|
| vessel | `wall` (3), `targets` (4) |
| plasma | `wall` (1), `pfr` (2), `targets` (3) |
| vnm | `wall` (2), `pfr` (5) |

### Uniform wall albedo and temperature

```python
d = c.run_DEGAS2("runs/albedo", settings={
    "dg": {"wall": {"recyc_coef": 0.95, "temperature": 400}}}, overwrite=True)
```

Polygon properties in `dg.in` carry over to later polygons. UeDEGAS writes
the default value on every other polygon, so only the named stratum changes.

### Albedo or material inside an area

`surfaces` entries select wall and target segments by their midpoint. They
apply in order, so later entries override earlier ones:

```python
settings = {"surfaces": [
    # molybdenum outer-midplane limiter region, albedo 0.8
    {"area": {"R": (1.6, 2.6), "Z": (0.0, 1.2)}, "material": "mo", "recyc_coef": 0.8},
    # hot divertor: targets below Z = 0.45 m at 500 K
    {"strata": ["targets"], "area": {"Z": (0.0, 0.45)}, "temperature": 500},
    # any polygon in (R, Z)
    {"area": {"polygon": [[1.0, 0.3], [1.4, 0.3], [1.4, 0.6], [1.0, 0.6]]},
     "recyc_coef": 0.0},                                   # fully absorbing
]}
d = c.run_DEGAS2("runs/areas", settings=settings, overwrite=True)
d.surfaces()        # every segment: kind, stratum, R, Z, material, recyc_coef, temperature
```

An entry without `area` applies everywhere, e.g. `{"recyc_coef": 0.5}`.

A material used in `dg` or `surfaces` is added to `pr.input` MATERIALS
together with its D/D2 PMI data (C, mo, Fe, Li, LiOH, TiC). DEGAS2 has no
D2 PMI data for W, so a W wall needs explicit `pr` PMI entries.

### Gas puff

```python
settings = {"db": [{
    "source_type": "puff", "source_species": "D2",
    "source_stratum": 3, "source_segment": 100,     # a main-wall segment
    "source_strength": 1e21, "specify_current": True,  # particles/s
    "source_puff_temp": 300, "source_nflights": 2000,
}]}
```

- `source_root_sp` defaults to the species and `source_geom` to `surface`
  (`volume` for `vol_source`).
- `True` values are written as bare flag keywords.
- Segment numbers follow the polygon point order in `dg.in`.
  `d.surfaces()` helps to find them.

### Physics and boundary plasma

```python
settings = {
    "pr": {"REACTION": {"add": ["dd_neut"], "remove": ["h2pdis_n3"]}},
    "rb": {"bdy_te": {1: 2.0}, "bdy_ti": {1: 2.0},       # vacuum-region plasma, eV
           "bdy_ni": {"D+": {1: 1e15}}},
    "env": {"DEGAS2_BGK_MAX": 3},
}
```

### From the CLI (PLS-ERD)

```yaml
settings:
  dg: {wall: {recyc_coef: 0.95}}
  surfaces:
    - {area: {R: [1.6, 2.6], Z: [0.0, 1.2]}, material: mo, recyc_coef: 0.8}
  db:
    - {source_type: puff, source_species: D2, source_stratum: 3, source_segment: 100,
       source_strength: 1.0e+21, specify_current: true}
```

---

## 4. Radial-flux sources

DEGAS2's UEDGE coupling only creates neutral sources from the target ion
fluxes and volume recombination. The ion flux leaving the UEDGE grid
through the outer and private-flux (PF) boundaries is otherwise lost. In
`nomol-lores` that is 1.3e22 /s through the outer boundary and 6.9e20 /s
through the PF boundary, compared with 5.8e22 /s to the targets.

`radial_source` launches it as neutrals on the same boundary faces. Face
strengths come from UEDGE `bbb.fniy`.

```python
# UEDGE boundary = wall: ions recycle there like at the targets (sheath energy, TRIM)
d = c.run_DEGAS2("runs/rad_plasma", boundary="plasma", radial_source="recycle",
                 overwrite=True)

# vessel: neutrals launched from the boundary into the UEDGE grid
d = c.run_DEGAS2("runs/rad_vessel", boundary="vessel", overwrite=True,
                 radial_source={"model": "molecules", "temperature": 300,
                                "regions": ("outer", "pfr"), "nflights": 2000})
```

| boundary | model | launched |
|---|---|---|
| `plasma` | `recycle` | ions onto the wall: sheath energy from boundary-cell Te/Ti, reflection/desorption from the PMI data |
| `vessel` | `atoms` | D atoms, cosine distribution into the grid, `temperature` [K] (default 300 = wall temperature) |
| `vessel` | `atoms_ti` | D atoms at the boundary-cell Ti, one source group per face |
| `vessel` | `molecules` | D2 (half the ion current), cosine, `temperature` [K] (default 300) |

Other options:
- `regions`: `outer`, `pfr`, or both.
- `nflights`: total over the radial groups, distributed by current.
- `flux`: per-face currents `{"outer": ..., "pfr": ...}` or an `fniy` array,
  instead of taking them from the case.
- `method` (vessel only): `auto`, `surface` or `volume`.

The vessel surface launch needs the PLS-ERD DEGAS2 build
(`aux_stratum <n> source`). With `method="auto"`, other builds fall back to
isotropic volume sources in the boundary cells.

After `defineback` the run checks two things:
- every outflowing face has exactly one source on the intended segment;
- the source current in `bk.nc` equals the UEDGE outflow.

A face with net inflow gets no source; this is reported.

---

## 5. Vacuum neutral model (VNM)

```python
v = c.run_DEGAS2vnm("runs/vnm", nflights=5000, overwrite=True)
v.matrices["Mat_Dtot"]       # outer wall, (nx, nx): atoms returning per launched atom
v.matrices["Mat_pf_Dtot"]    # private flux region
```

- One D-atom puff is launched from every UEDGE outer and PF face. The atoms
  are re-emitted as atoms at the walls and followed until they re-enter the
  grid.
- The matrices go to `degas2output/transport_matrix.h5`, with entries `Mat`,
  `Mat_D0`, `Mat_D2`, `Mat_Dtot` and the `Mat_pf_*` equivalents.
- Before the flights, the run checks that every source group launches from
  its intended face.
- Wall albedo for the VNM: `settings={"dg": {"wall": {"recyc_coef": 0.9}}}`;
  the matrix row sums then drop below one.

---

## 6. Executors

```python
# default: PLS-ERD Docker image (degas2:latest)
c.run_DEGAS2("runs/a", executor="docker", mpi_np=0)       # 0 = all cores

# native DEGAS2 build
c.run_DEGAS2("runs/b", executor="native", mpi_np=1,
             degas2_bin="/path/degas2/build/bin",
             degas2_bin_uedge="/path/degas2/build-uedge/bin",   # uedgeback defineback
             degas2_root="/path/degas2")
```

- `mpi_np=1` runs a serial `flighttest`: MPI `flighttest` needs at least
  2 ranks.
- The native executor needs `degas2-pipeline.sh` from PLS-ERD: install
  `pls_erd`, or set `$DEGAS2_PIPELINE`.

## Modules

| module | contents |
|---|---|
| `Runner` | `DEGAS2Base`, `DEGAS2coupling`, `DEGAS2vnm` |
| `Geometry` | UEDGE mesh / vessel readers, strike-point vessel split |
| `CouplingGeometry` | `dg.in` and outputbrowser scripts for the coupling |
| `Vnm` | VNM inputs, source check, matrix assembly |
| `Inputs` | templates, catalogs, `degas2.in`, `pr.input` edits |
| `RunControl` | `bk.nc` run-control edits, BGK environment |
| `Settings` | per-file settings dictionaries |
| `RadialSource` | radial-flux neutral sources |
| `Tallies` | outputbrowser tally reader |
