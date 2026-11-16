"""Atomic models for DFT tasks: a converged template structure plus a few defined edits."""

from __future__ import annotations

from collections import OrderedDict
import io
import json
from pathlib import Path
import re

import numpy as np


TEMPLATE_FILES = ("POSCAR", "INCAR", "KPOINTS")
CALCULATIONS = ("relax", "single_point")
ADSORBATES = ("O", "OH", "OOH", "O2")
METALS = {
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ru", "Rh", "Pd", "Ag", "Ir", "Pt", "Au",
    "Mo", "W", "Sn", "Sb", "Bi", "Y", "La", "Ce",
}

# INCAR keys a task may change. Everything else, including MAGMOM, comes from the template and the model.
ADJUSTABLE = {
    "ALGO", "NELM", "NELMIN", "NELMDL", "EDIFF", "EDIFFG", "NSW", "IBRION", "POTIM", "ISIF", "ISMEAR", "SIGMA",
    "ENCUT", "PREC", "LREAL", "ISYM", "LORBIT", "NEDOS", "EMIN", "EMAX", "LCHARG", "LWAVE", "LAECHG", "LELF",
    "AMIX", "BMIX", "AMIX_MAG", "BMIX_MAG", "MAXMIX", "LDIPOL", "IDIPOL",
}
_PLAIN_VALUE = re.compile(r"^[-+.\w]{1,24}$")

# Initial moments (μB) as set in the template calculations; every other element starts at 0.
INITIAL_MOMENTS = {"Mn": 5, "Fe": 4, "Co": 4, "Ni": 2, "Cu": 1, "F": 1, "Cl": 1, "Br": 1, "I": 1, "O": 2}

# Starting geometry only; relaxation sets the final values. Lengths in Å, angles in degrees.
METAL_O = {"O": 1.70, "OH": 1.88, "OOH": 1.93, "O2": 2.00}
O_H = 0.98
O_O = {"OOH": 1.43, "O2": 1.27}
METAL_O_X_ANGLE = {"OH": 109.0, "OOH": 117.0, "O2": 117.0}
O_O_H_ANGLE = 103.0
AXIAL_SCALE = 0.95  # times the sum of covalent radii
LIGAND_REACH = 2.6
MIN_SEPARATION = 0.9


def read_poscar(path: Path):
    from ase.io import read
    return read(path, format="vasp")


def metal_site(atoms) -> int:
    sites = [atom.index for atom in atoms if atom.symbol in METALS]
    if len(sites) != 1:
        raise ValueError(f"A template needs exactly one metal site, found {len(sites)}")
    return sites[0]


def _attached(atoms, start: int) -> set[int]:
    """An atom and every O or H bonded on to it, as in OH, OOH or O2; never the carbon sheet."""
    group, frontier = {start}, [start]
    while frontier:
        current = frontier.pop()
        for other in atoms:
            if other.index in group or other.symbol not in ("O", "H"):
                continue
            limit = 1.2 if "H" in (other.symbol, atoms[current].symbol) else 1.6
            if atoms.get_distance(current, other.index, mic=True) < limit:
                group.add(other.index)
                frontier.append(other.index)
    return group


def _ligands(atoms, metal: int) -> dict[int, list[int]]:
    """Atoms bound to the metal along the normal, grouped by side: +1 above the sheet, -1 below."""
    sides: dict[int, set[int]] = {1: set(), -1: set()}
    for atom in atoms:
        if atom.index == metal or atom.symbol in ("C", "N", "H"):
            continue
        vector = atoms.get_distance(metal, atom.index, mic=True, vector=True)
        if np.linalg.norm(vector) < LIGAND_REACH and abs(vector[2]) > 1.2:
            sides[1 if vector[2] > 0 else -1] |= _attached(atoms, atom.index)
    return {side: sorted(group) for side, group in sides.items()}


def _label(atoms, indices: list[int]) -> str | None:
    if not indices:
        return None
    symbols = [atoms[index].symbol for index in indices]
    heavy = "".join(symbol for symbol in symbols if symbol != "H")
    if heavy == "OO" and "H" not in symbols:
        return "O2"
    return heavy + "H" * symbols.count("H")


def describe(atoms) -> dict:
    """What a structure is: its metal, the ligand below the plane and anything adsorbed above it."""
    metal = metal_site(atoms)
    ligands = _ligands(atoms, metal)
    n_distances = sorted(atoms.get_distance(metal, atom.index, mic=True) for atom in atoms if atom.symbol == "N")[:4]
    return {
        "formula": atoms.get_chemical_formula(),
        "atoms": len(atoms),
        "metal": atoms[metal].symbol,
        "axial": _label(atoms, ligands[-1]),
        "adsorbate": _label(atoms, ligands[1]),
        "metal_n_mean": round(float(np.mean(n_distances)), 2) if n_distances else None,
        "cell": [round(float(length), 2) for length in atoms.cell.lengths()],
    }


def list_templates(dft_dir: Path) -> list[dict]:
    templates = []
    for folder in sorted((dft_dir / "templates").glob("*")):
        if not all((folder / name).exists() for name in TEMPLATE_FILES):
            continue
        meta = json.loads((folder / "template.json").read_text(encoding="utf-8")) if (folder / "template.json").exists() else {}
        templates.append({"name": folder.name, "description": meta.get("description", ""), **describe(read_poscar(folder / "POSCAR"))})
    return templates


def template_dir(dft_dir: Path, name: str) -> Path:
    folder = dft_dir / "templates" / name
    if "/" in name or "\\" in name or not all((folder / item).exists() for item in TEMPLATE_FILES):
        known = ", ".join(item["name"] for item in list_templates(dft_dir)) or "none"
        raise ValueError(f"Unknown template: {name}. Available: {known}")
    return folder


def _covalent(symbol: str) -> float:
    from ase.data import atomic_numbers, covalent_radii
    if symbol not in atomic_numbers:
        raise ValueError(f"Unknown element: {symbol}")
    return float(covalent_radii[atomic_numbers[symbol]])


def _direction(side: int, angle_from_normal: float) -> np.ndarray:
    """Unit vector in the xz plane, tilted from the outward normal by the given angle."""
    radians = np.radians(angle_from_normal)
    return np.array([np.sin(radians), 0.0, side * np.cos(radians)])


def _group(atoms, metal: int, side: int, kind: str) -> list[tuple[str, np.ndarray]]:
    """Atoms of a ligand or adsorbate on one side of the metal, starting from the atom bonded to it."""
    origin = atoms.positions[metal]
    if kind in ADSORBATES:
        first = origin + side * METAL_O[kind] * np.array([0.0, 0.0, 1.0])
        group = [("O", first)]
        if kind == "O":
            return group
        if kind == "OH":
            return group + [("H", first + O_H * _direction(side, 180.0 - METAL_O_X_ANGLE["OH"]))]
        second = first + O_O[kind] * _direction(side, 180.0 - METAL_O_X_ANGLE[kind])
        group.append(("O", second))
        if kind == "OOH":
            back = (first - second) / np.linalg.norm(first - second)
            candidates = []
            for sign in (1, -1):
                angle = np.radians(sign * O_O_H_ANGLE)
                rotated = np.array([
                    back[0] * np.cos(angle) + back[2] * np.sin(angle), 0.0,
                    -back[0] * np.sin(angle) + back[2] * np.cos(angle),
                ])
                candidates.append(second + O_H * rotated)
            group.append(("H", max(candidates, key=lambda position: side * position[2])))
        return group
    if kind == "OH":
        first = origin + side * AXIAL_SCALE * (_covalent(atoms[metal].symbol) + _covalent("O")) * np.array([0.0, 0.0, 1.0])
        return [("O", first), ("H", first + O_H * _direction(side, 180.0 - METAL_O_X_ANGLE["OH"]))]
    distance = AXIAL_SCALE * (_covalent(atoms[metal].symbol) + _covalent(kind))
    return [(kind, origin + side * distance * np.array([0.0, 0.0, 1.0]))]


def build(folder: Path, metal: str | None = None, axial: str | None = None, adsorbate: str | None = None):
    """The template with the requested edits. Returns the atoms and the index of the metal in them."""
    from ase import Atom

    atoms = read_poscar(folder / "POSCAR")
    species_order = list(OrderedDict.fromkeys(atoms.get_chemical_symbols()))
    site = metal_site(atoms)
    ligands = _ligands(atoms, site)

    if metal and metal != atoms[site].symbol:
        if metal not in METALS:
            raise ValueError(f"{metal} is not a supported metal centre")
        atoms[site].symbol = metal

    added: list[tuple[str, np.ndarray]] = []
    removed: set[int] = set()
    # A ligand or adsorbate the template already has keeps its converged geometry.
    if axial and axial != _label(atoms, ligands[-1]):
        removed |= set(ligands[-1])
        if axial.lower() != "none":
            added += _group(atoms, site, -1, axial)
    if adsorbate and adsorbate != _label(atoms, ligands[1]):
        removed |= set(ligands[1])
        if adsorbate.lower() != "none":
            if adsorbate not in ADSORBATES:
                raise ValueError(f"Adsorbate must be one of {', '.join(ADSORBATES)}")
            added += _group(atoms, site, 1, adsorbate)

    metal_symbol = atoms[site].symbol
    for index in sorted(removed, reverse=True):
        del atoms[index]
        if index < site:
            site -= 1
    for symbol, position in added:
        atoms.append(Atom(symbol, position))
    atoms.wrap()

    new = range(len(atoms) - len(added), len(atoms))
    for index in new:
        nearest = min(atoms.get_distance(index, other, mic=True) for other in range(len(atoms)) if other != index)
        if nearest < MIN_SEPARATION:
            raise ValueError(f"A new {atoms[index].symbol} atom would sit {nearest:.2f} Å from another atom")

    for symbol in atoms.get_chemical_symbols():
        if symbol not in species_order:
            species_order.append(symbol)
    order = sorted(range(len(atoms)), key=lambda index: (species_order.index(atoms[index].symbol), index))
    atoms = atoms[order]
    site = order.index(site)
    assert atoms[site].symbol == metal_symbol
    return atoms, site


def poscar_text(atoms, title: str) -> str:
    from ase.io import write
    buffer = io.StringIO()
    write(buffer, atoms, format="vasp", direct=True, sort=False)
    lines = buffer.getvalue().splitlines(keepends=True)
    return title.replace("\n", " ") + "\n" + "".join(lines[1:])


def moment_text(value: float) -> str:
    return f"{round(float(value), 2):g}"


def magmom(atoms, moments: dict | None = None) -> str:
    """MAGMOM in species blocks, the way the template INCARs write it. Given moments win over the defaults."""
    chosen = {**INITIAL_MOMENTS, **(moments or {})}
    blocks: list[list] = []
    for symbol in atoms.get_chemical_symbols():
        if blocks and blocks[-1][0] == symbol:
            blocks[-1][1] += 1
        else:
            blocks.append([symbol, 1])
    return " ".join(f"{count}*{moment_text(chosen.get(symbol, 0))}" for symbol, count in blocks)


def starting_moments(folder: Path, atoms, explicit: dict | None = None) -> tuple[dict, str]:
    """Initial moments per element: the person's or agent's explicit values, else the template's converged state.

    Starting a converged structure from the default high moments can leave the SCF in a metastable
    high-spin state, so the template's own converged moments come first.
    """
    from ase.data import atomic_numbers

    present = set(atoms.get_chemical_symbols())
    meta = json.loads((folder / "template.json").read_text(encoding="utf-8")) if (folder / "template.json").exists() else {}
    moments = {symbol: value for symbol, value in meta.get("converged_moments", {}).items() if symbol in present}
    source = "template's converged state" if moments else "defaults"
    for symbol, value in (explicit or {}).items():
        if symbol not in atomic_numbers or symbol not in present:
            raise ValueError(f"{symbol} is not an element of this model")
        if not isinstance(value, (int, float)) or isinstance(value, bool) or abs(value) > 10:
            raise ValueError(f"Initial moment for {symbol} must be a number between -10 and 10")
        moments[symbol] = float(value)
    if explicit:
        source = "set for this task"
    return moments, source


def parse_incar(text: str) -> OrderedDict:
    values: OrderedDict = OrderedDict()
    for line in text.splitlines():
        line = line.split("#", 1)[0].split("!", 1)[0].strip()
        if "=" in line:
            key, value = line.split("=", 1)
            values[key.strip().upper()] = value.strip()
    return values


def incar_changes(changes: dict | None) -> dict[str, str]:
    """Requested INCAR changes as VASP strings, refused unless the key is adjustable and the value is plain."""
    cleaned = {}
    for key, value in (changes or {}).items():
        key = str(key).strip().upper()
        if key not in ADJUSTABLE:
            raise ValueError(f"{key} cannot be changed for a task. Adjustable keys: {', '.join(sorted(ADJUSTABLE))}")
        text = (".TRUE." if value else ".FALSE.") if isinstance(value, bool) else str(value).strip()
        if not _PLAIN_VALUE.match(text):
            raise ValueError(f"Unusable value for {key}: {text!r}")
        cleaned[key] = text
    return cleaned


def incar_text(template_incar: str, atoms, calculation: str, changes: dict | None = None, moments: dict | None = None) -> str:
    if calculation not in CALCULATIONS:
        raise ValueError(f"Calculation must be one of {', '.join(CALCULATIONS)}")
    values = parse_incar(template_incar)
    values["MAGMOM"] = magmom(atoms, moments)
    if calculation == "single_point":
        values["NSW"] = "0"
        values["IBRION"] = "-1"
        for key in ("POTIM", "EDIFFG"):
            values.pop(key, None)
    values.update(incar_changes(changes))
    if calculation == "relax" and float(values.get("NSW", "0")) < 1:
        raise ValueError("A relaxation needs ionic steps: the template has none, so set NSW and IBRION")
    return "".join(f"{key} = {value}\n" for key, value in values.items())


def settings_summary(incar: str, kpoints: str) -> dict:
    values = parse_incar(incar)
    grid = kpoints.split("\n")[3].split()[:3] if len(kpoints.split("\n")) > 3 else []
    return {
        "functional": {"RP": "RPBE", "PE": "PBE", "PS": "PBEsol"}.get(values.get("GGA", "PE").upper(), values.get("GGA", "PBE")),
        "vdw": {"11": "D3", "12": "D3(BJ)"}.get(values.get("IVDW", ""), "none"),
        "encut_ev": values.get("ENCUT"),
        "ispin": values.get("ISPIN", "1"),
        "kpoints": "x".join(grid),
        "ionic_steps_max": values.get("NSW", "0"),
    }


def preview(atoms, path: Path, title: str) -> None:
    """Top and side views of the model."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ase.visualize.plot import plot_atoms

    figure, axes = plt.subplots(1, 2, figsize=(9, 4.2), gridspec_kw={"width_ratios": [1.3, 1]})
    plot_atoms(atoms, axes[0], rotation="0x,0y,0z", radii=0.45)
    plot_atoms(atoms, axes[1], rotation="-90x,0y,0z", radii=0.45)
    for axis, label in zip(axes, ("top", "side")):
        axis.set_title(label, fontsize=10)
        axis.set_axis_off()
    figure.suptitle(title, fontsize=12)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)
