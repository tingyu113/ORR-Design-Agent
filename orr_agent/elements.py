"""Element sets and tabulated properties used to label and interpret factors."""

from __future__ import annotations


NON_METALS = {"H", "He", "B", "C", "N", "O", "F", "Ne", "Si", "P", "S", "Cl", "Ar", "Se", "Br", "Te", "I"}

ALL_SYMBOLS = set("""
H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr
Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm
Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po
""".split())

# Families are enumerated side by side so that no group is singled out.
METAL_FAMILIES = {
    "3d-metal": ("Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn"),
    "platinum-group": ("Ru", "Rh", "Pd", "Os", "Ir", "Pt"),
    "rare-earth": ("Y", "La", "Ce", "Pr", "Nd", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu"),
}
DOPANT_FAMILIES = {
    "group-13": ("B",),
    "group-15": ("P", "As"),
    "group-16": ("S", "Se", "Te"),
    "group-17": ("F", "Cl", "Br", "I"),
}

FAMILY_LABELS = {
    "3d-metal": "3d metal",
    "platinum-group": "Pt-group",
    "rare-earth": "Rare earth",
    "group-13": "Group 13",
    "group-15": "Group 15",
    "group-16": "Chalcogen",
    "group-17": "Halogen",
}

# Electronegativity as average valence electron binding energy (eV per electron),
# Rahm, Zeng & Hoffmann, J. Am. Chem. Soc. 2019, 141, 342-351, Figure 3.
# Cordero 2008 covalent radius (pm), Schwerdtfeger & Nagle 2018 static dipole polarizability (a.u.).
PROPERTIES = {
    "B": (11.4, 84, 20.5),
    "N": (16.9, 71, 7.4),
    "O": (18.6, 66, 5.3),
    "F": (23.3, 57, 3.74),
    "P": (12.8, 107, 25.0),
    "S": (13.6, 105, 19.4),
    "Cl": (16.3, 102, 14.6),
    "Se": (13.2, 120, 28.9),
    "Br": (15.2, 120, 21.0),
    "I": (13.4, 139, 32.9),
}


def element_properties(symbols: list[str]) -> dict:
    """Tabulated properties for the requested symbols; unknown ones map to None."""
    result = {}
    for symbol in symbols:
        row = PROPERTIES.get(symbol)
        result[symbol] = None if row is None else {
            "electronegativity_ev": row[0],
            "covalent_radius_pm": row[1],
            "polarizability_au": row[2],
        }
    return result
