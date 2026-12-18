"""Reader for the ASCII tally files written by DEGAS2 outputbrowser.

Ported unchanged from DEGAS2_examples/pylib/degas2py/tally.py.
"""
import re
from pathlib import Path

import numpy as np

_SECTION = re.compile(r'^\s*(PROBLEM SPECIES:|TEST SPECIES:|SECTORS for diagnostic|ZONES:)')


def _isnum(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


class Tally:
    def __init__(self, fname):
        self.file = str(fname)
        lines = Path(fname).read_text().split('\n')
        self.name = next(l.strip().strip("':") for l in lines if l.strip())
        self.species, self.test_species = {}, {}     # problem_sp / test index -> symbol
        self.sectors, self.zones = None, None
        self.columns, self._tables = None, []
        # split the main part from the trailing sections
        cut = next((i for i, l in enumerate(lines) if _SECTION.match(l)), len(lines))
        self._parse_main(lines[:cut])
        self._parse_sections(lines[cut:])

    # ---------------------------------------------------------------- main part
    def _parse_main(self, lines):
        i, n = 0, len(lines)
        bin_ = None
        while i < n:
            s = lines[i].strip()
            if s.startswith('energy_bin') or s.startswith('angle_bin'):
                bin_ = int(s.split(':')[1])
            elif s.endswith('->'):                          # table layout
                colvar = s[:-2].strip()
                cols = [int(v) for v in lines[i + 1].split()]
                rowvar = lines[i + 2].strip()
                rows, vals = [], []
                i += 3
                while i < n and lines[i].split() and _isnum(lines[i].split()[0]):
                    t = lines[i].split()
                    rows.append(int(t[0])); vals.append([float(v) for v in t[1:]])
                    i += 1
                self._tables.append(dict(bin=bin_, colvar=colvar, rowvar=rowvar,
                                         cols=np.array(cols), rows=np.array(rows),
                                         values=np.array(vals)))
                continue
            elif s and not _isnum(s.split()[0]) and i + 1 < n and lines[i + 1].split() \
                    and _isnum(lines[i + 1].split()[0]) and self.columns is None \
                    and not s.startswith("'"):              # long layout header
                names = re.split(r'\s{2,}', s)
                data = []
                i += 1
                while i < n and lines[i].split() and _isnum(lines[i].split()[0]):
                    data.append([float(v) for v in lines[i].split()])
                    i += 1
                a = np.array(data)
                self.columns = {nm: a[:, k] for k, nm in enumerate(names[:a.shape[1]])}
                continue
            i += 1

    # ---------------------------------------------------------------- trailing sections
    def _parse_sections(self, lines):
        i, n = 0, len(lines)
        while i < n:
            s = lines[i].strip()
            if s.startswith('PROBLEM SPECIES:'):
                i += 1
                while i < n and not lines[i].strip().startswith('problem_sp'):
                    i += 1
                i += 1
                cls = None
                while i < n and not _SECTION.match(lines[i]):
                    t = lines[i].split()
                    if t and t[0].isdigit():
                        if not t[1].isdigit():          # class column present
                            cls = t[1]
                        self.species[int(t[0])] = t[-1]
                        if cls == 'test':               # "number" = test species index
                            self.test_species[int(t[-3])] = t[-1]
                    i += 1
                continue
            if s.startswith('TEST SPECIES:'):               # test  species no.  symbol
                i += 1
                while i < n and not _SECTION.match(lines[i]):
                    t = lines[i].split()
                    if len(t) == 3 and t[0].isdigit():
                        self.test_species[int(t[0])] = t[2]
                    i += 1
                continue
            if s.startswith('SECTORS for diagnostic') or s.startswith('ZONES:'):
                key = 'sectors' if s.startswith('SECTORS') else 'zones'
                i += 1
                while i < n and not (lines[i].split() and lines[i].split()[0] in
                                     ('diagnostic', 'zone')):
                    i += 1
                hdr = lines[i].replace('midpt:', '').replace('center:', '').split()
                data = []
                i += 1
                while i < n and lines[i].split() and _isnum(lines[i].split()[0]):
                    data.append([float(v) for v in lines[i].split()])
                    i += 1
                a = np.array(data)
                setattr(self, key, {h: a[:, k] for k, h in enumerate(hdr[:a.shape[1]])})
                continue
            i += 1

    # ---------------------------------------------------------------- access
    @property
    def bins(self):
        return [t['bin'] for t in self._tables]

    def table(self, bin=None):
        """The (only, or given energy/angle bin) table: dict with rows, cols, values
        (values[i, j] = row rows[i], column cols[j]), rowvar, colvar."""
        if not self._tables:
            raise ValueError(f'{self.file}: not a table-layout tally')
        if bin is None:
            return self._tables[0]
        return next(t for t in self._tables if t['bin'] == bin)

    def by_species(self, symbol, bin=None):
        """Column of a table-layout tally for one species symbol, e.g. 'D'."""
        t = self.table(bin)
        sp = next(k for k, v in self.species.items() if v == symbol)
        return t['rows'], t['values'][:, list(t['cols']).index(sp)]

    def zone_values(self, symbol, column='value'):
        """Long-layout zone tally (e.g. neutral density): array over zones
        (index 0 = zone 1) for one test species symbol, e.g. 'D'."""
        c = self.columns
        test = next(k for k, v in self.test_species.items() if v == symbol)
        m = c['test'] == test
        out = np.full(int(c['zone'].max()), np.nan)
        out[c['zone'][m].astype(int) - 1] = c[column][m]
        return out

    def __repr__(self):
        kind = 'table' if self._tables else 'long'
        return f"Tally('{self.name}', {kind}, file={self.file})"


def read_tally(fname):
    return Tally(fname)
