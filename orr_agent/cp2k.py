"""Frontier orbitals with CP2K: a Gamma-point single point that writes the MOs.

The settings follow the Multimat-generated input the orbital figures were made with: RPBE + D3(BJ),
DZVP-MOLOPT-SR-GTH basis with GTH-PBE potentials, 400/35 Ry cutoffs, fully periodic, UKS with Kerker
mixing and 0.02 eV Gaussian smearing. On top of the molden file it writes the HOMO and LUMO of each spin
as cubes, and Mulliken and Hirshfeld charges. MAX_SCF is 500 instead of 128: with Kerker mixing at 0.1
the CoN4Cl single point needed 316 steps.
"""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np

HARTREE_EV = 27.211386
BOHR_ANGSTROM = 0.529177210903
INPUT_NAME = "orbitals.inp"
OUTPUT_NAME = "orbitals.out"
PROJECT = "orbitals"
ISOVALUE = 0.02
ELEMENT_COLOURS = {"C": "#8a8a8a", "N": "#3050f8", "Co": "#f090a0", "Cl": "#1ff01f", "O": "#ff0d0d", "H": "#ffffff",
                   "Fe": "#e06633", "Ni": "#50d050", "F": "#90e050", "Br": "#a62929", "I": "#940094", "S": "#ffff30"}

# Valence electrons of the GTH-PBE potentials; the basis name carries the same q.
VALENCE = {
    "H": 1, "B": 3, "C": 4, "N": 5, "O": 6, "F": 7, "P": 5, "S": 6, "Cl": 7, "Br": 7, "I": 7,
    "Mn": 15, "Fe": 16, "Co": 17, "Ni": 18, "Cu": 11, "Zn": 12,
}
# Initial magnetisation per kind, as in the original input.
MAGNETIZATION = {"Co": 3, "N": 0.6, "C": 0.4, "O": 0.8}

TEMPLATE = """&GLOBAL
  PROJECT {project}
  RUN_TYPE ENERGY
  PRINT_LEVEL MEDIUM
&END GLOBAL
&FORCE_EVAL
  METHOD QUICKSTEP
  &SUBSYS
    &CELL
      A {a}
      B {b}
      C {c}
      PERIODIC XYZ
    &END CELL
    &COORD
{coordinates}
    &END COORD
{kinds}
  &END SUBSYS
  &DFT
    BASIS_SET_FILE_NAME BASIS_MOLOPT
    POTENTIAL_FILE_NAME POTENTIAL
    SORT_BASIS EXP
    CHARGE 0
    MULTIPLICITY {multiplicity}
    UKS T
    &QS
      METHOD GPW
      EPS_DEFAULT 1E-12
    &END QS
    &MGRID
      CUTOFF 400
      REL_CUTOFF 35
      NGRIDS 5
    &END MGRID
    &POISSON
      PERIODIC XYZ
      PSOLVER PERIODIC
    &END POISSON
    &SCF
      EPS_SCF 1E-06
      MAX_SCF 500
      IGNORE_CONVERGENCE_FAILURE T
      ADDED_MOS 100
      &SMEAR
        METHOD GAUSSIAN
        SIGMA [eV] 0.02
      &END SMEAR
      &DIAGONALIZATION
        ALGORITHM STANDARD
      &END DIAGONALIZATION
      &MIXING
        METHOD KERKER_MIXING
        ALPHA 0.1
        ALPHA_MAG 1.6
        BETA 1.0
        BETA_MAG 1.0
      &END MIXING
      &PRINT
        &RESTART OFF
        &END RESTART
      &END PRINT
    &END SCF
    &PRINT
      &MO_MOLDEN ON
        NDIGITS 8
        WRITE_CELL T
      &END MO_MOLDEN
      &MO_CUBES
        NHOMO 1
        NLUMO 1
        WRITE_CUBE T
      &END MO_CUBES
      &MULLIKEN
        FILENAME dft_mulliken
      &END MULLIKEN
      &HIRSHFELD
        SHAPE_FUNCTION DENSITY
        FILENAME dft_hirshfeld
      &END HIRSHFELD
    &END PRINT
    &XC
      &XC_FUNCTIONAL
        &GGA_X_RPBE
        &END GGA_X_RPBE
        &GGA_C_PBE
        &END GGA_C_PBE
      &END XC_FUNCTIONAL
      &VDW_POTENTIAL
        POTENTIAL_TYPE PAIR_POTENTIAL
        &PAIR_POTENTIAL
          PARAMETER_FILE_NAME dftd3.dat
          TYPE DFTD3(BJ)
          REFERENCE_FUNCTIONAL RPBE
          CALCULATE_C9_TERM F
        &END PAIR_POTENTIAL
      &END VDW_POTENTIAL
    &END XC
  &END DFT
&END FORCE_EVAL
"""


def electrons(symbols: list[str]) -> int:
    missing = sorted({symbol for symbol in symbols if symbol not in VALENCE})
    if missing:
        raise ValueError(f"No GTH valence set for {', '.join(missing)}")
    return sum(VALENCE[symbol] for symbol in symbols)


def multiplicity(symbols: list[str], magnetisation: float) -> int:
    """Spin multiplicity from a converged total moment: the nearest number of unpaired electrons that the
    electron count allows, the higher one on a tie."""
    total = electrons(symbols)
    moment = abs(magnetisation)
    unpaired = min(range(total % 2, total + 1, 2), key=lambda count: (abs(count - moment), -count))
    return unpaired + 1


def orbital_input(atoms, spin_multiplicity: int, project: str = PROJECT) -> str:
    vectors = ["  ".join(f"{value:.10f}" for value in row) for row in atoms.cell]
    coordinates = "\n".join(
        f"      {atom.symbol:<3}{atom.position[0]:16.10f}{atom.position[1]:16.10f}{atom.position[2]:16.10f}" for atom in atoms
    )
    electrons(atoms.get_chemical_symbols())
    kinds = []
    for symbol in dict.fromkeys(atoms.get_chemical_symbols()):
        magnetization = f"      MAGNETIZATION {MAGNETIZATION[symbol]}\n" if symbol in MAGNETIZATION else ""
        kinds.append(
            f"    &KIND {symbol}\n      ELEMENT {symbol}\n{magnetization}"
            f"      BASIS_SET DZVP-MOLOPT-SR-GTH-q{VALENCE[symbol]}\n      POTENTIAL GTH-PBE-q{VALENCE[symbol]}\n    &END KIND"
        )
    return TEMPLATE.format(
        project=project, a=vectors[0], b=vectors[1], c=vectors[2], coordinates=coordinates,
        kinds="\n".join(kinds), multiplicity=spin_multiplicity,
    )


def frontier(molden: str) -> dict:
    """HOCO and LUCO per spin from a molden file (energies in hartree there, eV here)."""
    orbitals = re.findall(r"Ene=\s*(-?[\d.Ee+-]+)\s*\n\s*Spin=\s*(\w+)\s*\n\s*Occup=\s*([\d.Ee+-]+)", molden)
    result = {}
    for spin in ("Alpha", "Beta"):
        levels = [(float(energy) * HARTREE_EV, float(occupation)) for energy, label, occupation in orbitals if label == spin]
        occupied = [energy for energy, occupation in levels if occupation > 0.5]
        empty = [energy for energy, occupation in levels if occupation <= 0.5]
        if occupied and empty:
            hoco, luco = max(occupied), min(empty)
            result[spin.lower()] = {"hoco_ev": round(hoco, 3), "luco_ev": round(luco, 3), "gap_ev": round(luco - hoco, 3),
                                    "occupied": len(occupied)}
    return result


def converged(output: str) -> bool:
    """IGNORE_CONVERGENCE_FAILURE lets CP2K finish anyway, so convergence is read from the log."""
    return "SCF run converged" in output and "SCF run NOT converged" not in output


def summary(output: str, molden: str) -> dict:
    energy = re.findall(r"ENERGY\| Total FORCE_EVAL \( QS \) energy \[hartree\]\s+(-?[\d.]+)", output)
    steps = re.findall(r"SCF run converged in\s+(\d+) steps", output)
    return {
        "converged": converged(output),
        **({"energy_ev": round(float(energy[-1]) * HARTREE_EV, 5)} if energy else {}),
        **({"scf_steps": int(steps[-1])} if steps else {}),
        "frontier": frontier(molden),
    }


def multiplicity_from_input(text: str) -> int:
    found = re.search(r"MULTIPLICITY\s+(\d+)", text)
    return int(found.group(1)) if found else 1


def read_cube(path: Path) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray, np.ndarray]:
    """Values, voxel vectors (Å), atom symbols, atom positions (Å) and origin (Å) of a Gaussian cube file."""
    from ase.data import chemical_symbols

    lines = Path(path).read_text().splitlines()
    count, *origin = lines[2].split()
    count = abs(int(count))
    shape, axes = [], []
    for line in lines[3:6]:
        number, *vector = line.split()
        shape.append(int(number))
        axes.append([float(value) * BOHR_ANGSTROM for value in vector])
    symbols, positions = [], []
    for line in lines[6:6 + count]:
        number, _, *position = line.split()
        symbols.append(chemical_symbols[int(number)])
        positions.append([float(value) * BOHR_ANGSTROM for value in position])
    # CP2K writes fixed-width numbers, so a negative value can follow the previous one with no space between.
    numbers = re.findall(r"[-+]?\d*\.\d+(?:[EeDd][-+]?\d+)?", " ".join(lines[6 + count:]))
    values = np.array(numbers, dtype=float).reshape(shape)
    return values, np.array(axes), symbols, np.array(positions), np.array([float(value) * BOHR_ANGSTROM for value in origin])


def render_orbital(cube: Path, image: Path, title: str, isovalue: float = ISOVALUE) -> None:
    """Side view of one orbital: positive lobes blue, negative yellow, at ±isovalue as in the original figures.

    Both signs go into one surface so matplotlib sorts their faces by depth together; two separate
    surfaces would be drawn one over the other and hide the sign pattern.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import LightSource
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from PIL import Image, ImageDraw, ImageFont
    from skimage.measure import marching_cubes

    values, axes, symbols, positions, origin = read_cube(cube)
    polygons, colours = [], []
    for level, colour in ((isovalue, "#4f8ef0"), (-isovalue, "#f0d84a")):
        if not (values.max() > level if level > 0 else values.min() < level):
            continue
        vertices, faces, _, _ = marching_cubes(values, level)
        # Wind both surfaces outward from their lobe, so the light falls on both the same way.
        polygons.append((vertices @ axes + origin)[faces[:, ::-1] if level > 0 else faces])
        colours += [colour] * len(faces)
    figure = plt.figure(figsize=(8, 4))
    view = figure.add_axes((0, 0, 1, 1), projection="3d")
    if polygons:
        view.add_collection3d(Poly3DCollection(np.concatenate(polygons), facecolors=colours, edgecolor="none", linewidth=0,
                                               antialiased=False, shade=True, lightsource=LightSource(azdeg=200, altdeg=25)))
    for symbol in sorted(set(symbols)):
        chosen = positions[[index for index, item in enumerate(symbols) if item == symbol]]
        size = 90 if symbol in ("Co", "Fe", "Ni", "Mn", "Cu", "Zn") else 45 if symbol in ("Cl", "Br", "I", "O") else 22
        view.scatter(*chosen.T, s=size, c=ELEMENT_COLOURS.get(symbol, "#bbbbbb"), edgecolors="#444444", linewidths=0.4,
                     depthshade=False)
    low, high = positions.min(axis=0), positions.max(axis=0)
    centre = (low + high) / 2
    half = float(high[0] - low[0]) / 2 + 0.5
    view.set_xlim(centre[0] - half, centre[0] + half)
    view.set_ylim(centre[1] - half, centre[1] + half)
    view.set_zlim(centre[2] - 4, centre[2] + 4)
    view.set_box_aspect((2 * half, 2 * half, 8), zoom=1.45)
    view.view_init(elev=0, azim=-90)
    view.set_axis_off()
    figure.savefig(image, dpi=160)
    plt.close(figure)

    # A 3D axes keeps its whole box, so crop to what was drawn and put the title just above it.
    picture = Image.open(image).convert("RGB")
    drawn = np.argwhere(np.asarray(picture).min(axis=2) < 245)
    if drawn.size:
        (top, left), (bottom, right) = drawn.min(axis=0), drawn.max(axis=0)
        picture = picture.crop((max(0, left - 20), max(0, top - 10), min(picture.width, right + 21), min(picture.height, bottom + 15)))
    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 24)
    width = max(picture.width, int(ImageDraw.Draw(picture).textlength(title, font=font)) + 40)
    framed = Image.new("RGB", (width, picture.height + 50), "white")
    framed.paste(picture, ((width - picture.width) // 2, 50))
    draw = ImageDraw.Draw(framed)
    draw.text(((width - draw.textlength(title, font=font)) / 2, 13), title, font=font, fill="#1a1a1a")
    framed.save(image)


def cube_names(frontier_levels: dict) -> dict[str, str]:
    """The HOCO and LUCO cube of each spin, named the way CP2K writes them: PROJECT-WFN_<index>_<spin>-1_0.cube."""
    names = {}
    for spin_number, spin in ((1, "alpha"), (2, "beta")):
        level = frontier_levels.get(spin)
        if level:
            for label, index in (("hoco", level["occupied"]), ("luco", level["occupied"] + 1)):
                names[f"{spin}_{label}"] = f"{PROJECT}-WFN_{index:05d}_{spin_number}-1_0.cube"
    return names
