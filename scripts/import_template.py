"""Copy a converged VASP calculation into a DFT template folder: CONTCAR as POSCAR, INCAR, KPOINTS.

Only these three small files are copied. If the calculation's OUTCAR is there, the converged moment of each
element is stored in template.json, so new tasks start from that spin state. Usage:
    python scripts/import_template.py SOURCE_DIR TARGET_DIR NAME "description"
    python scripts/import_template.py --moments SOURCE_DIR TEMPLATE_DIR   (add moments to an existing template)
"""

import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from orr_agent.compute import element_moments  # noqa: E402


def converged_moments(source: Path, structure: Path) -> dict:
    outcar = source / "OUTCAR"
    if not outcar.exists():
        return {}
    return element_moments(outcar.read_text(encoding="utf-8", errors="ignore"), structure.read_text(encoding="utf-8"))


def main() -> None:
    if sys.argv[1] == "--moments":
        source, folder = Path(sys.argv[2]), Path(sys.argv[3])
        meta = json.loads((folder / "template.json").read_text(encoding="utf-8"))
        meta["converged_moments"] = converged_moments(source, folder / "POSCAR")
        (folder / "template.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(folder, meta["converged_moments"])
        return
    source, target, name, description = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
    structure = source / "CONTCAR" if (source / "CONTCAR").exists() else source / "POSCAR"
    folder = target / name
    folder.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(structure, folder / "POSCAR")
    for item in ("INCAR", "KPOINTS"):
        shutil.copyfile(source / item, folder / item)
    meta = {
        "description": description, "source": str(source), "structure_from": structure.name,
        "converged_moments": converged_moments(source, structure),
    }
    (folder / "template.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(folder, meta["converged_moments"])


if __name__ == "__main__":
    main()
