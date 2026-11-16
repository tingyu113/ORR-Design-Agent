"""DFT tasks: models built from templates, a person's approval, and a runner that only runs approved work."""

import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import pytest

from orr_agent import compute, cp2k, dft, structures
from orr_agent.config import ROOT, load_settings
from orr_agent.tools import Toolbox


INCAR = """ISTART = 0
ALGO=Fast
ENCUT = 400
EDIFF = 1E-5
EDIFFG=-0.02
NSW=500
IBRION=2
POTIM=0.2
ISPIN = 2
IVDW = 12
NPAR=4
MAGMOM=42*0 4*0 1*4
GGA=RP
"""
KPOINTS = "K-Points\n 0\nGamma\n  1  1  1\n  0  0  0\n"
FAKE_VASP = """
import pathlib
import time
time.sleep(1.5)
poscar = pathlib.Path("POSCAR").read_text().splitlines()
count = sum(int(value) for value in poscar[6].split())
pathlib.Path("OSZICAR").write_text(
    "DAV:   1    -0.4E+03\\n   1 F= -.43000000E+03 E0= -.43000100E+03  d E =-.1E-03  mag=     1.0000\\n"
    "   2 F= -.44365163E+03 E0= -.44365160E+03  d E =-.4E-07  mag=     2.9998\\n")
table = "\\n".join(f"{index}  0.000  0.000  0.910  0.910" for index in range(1, count + 1))
pathlib.Path("OUTCAR").write_text(
    f" magnetization (x)\\n# of ion       s       p       d       tot\\n{table}\\n"
    " reached required accuracy - stopping structural energy minimisation\\n"
    "                         Elapsed time (sec):       71.041\\n")
pathlib.Path("CONTCAR").write_text("relaxed by fake\\n" + "\\n".join(poscar[1:]) + "\\n")
"""
FAKE_CP2K = """
import pathlib
import re
import time
time.sleep(1.5)
spin = int(re.search(r"MULTIPLICITY (\\d+)", pathlib.Path("orbitals.inp").read_text()).group(1))
pathlib.Path("orbitals.out").write_text(
    f" MULTIPLICITY {spin}\\n  *** SCF run converged in    12 steps ***\\n"
    " ENERGY| Total FORCE_EVAL ( QS ) energy [hartree]        -440.392679334534932\\n")
levels = [(-0.20, 1), (-0.15, 1), (-0.11, 1), (-0.07, 0), (-0.05, 0)]
molden = "[Molden Format]\\n[MO]\\n" + "".join(
    f" Sym= A\\n Ene= {energy}\\n Spin= {label}\\n Occup= {occupation}\\n 1 0.5\\n"
    for label in ("Alpha", "Beta") for energy, occupation in levels)
pathlib.Path("orbitals-MOS-1_0.molden").write_text(molden)
values = []
for i in range(8):
    for j in range(8):
        for k in range(8):
            values.append(0.5 * 2.718 ** -(((i - 3.5) ** 2 + (j - 3.5) ** 2 + (k - 5) ** 2) / 2)
                          - 0.5 * 2.718 ** -(((i - 3.5) ** 2 + (j - 3.5) ** 2 + (k - 2) ** 2) / 2))
body = "".join(f"{value:13.5E}" + ("\\n" if index % 6 == 5 else "") for index, value in enumerate(values))
header = "cube\\nfrom fake\\n    1    0.000000    0.000000    0.000000\\n" + "".join(
    f"    8 {' '.join('1.000000' if a == b else '0.000000' for b in range(3))}\\n" for a in range(3))
header += "   27   27.000000    3.500000    3.500000    3.500000\\n"
for index in (3, 4):
    for number in (1, 2):
        pathlib.Path(f"orbitals-WFN_{index:05d}_{number}-1_0.cube").write_text(header + body + "\\n")
"""


def write_template(root: Path, name: str, axial: str | None) -> Path:
    """A CoN4 site in a small graphene sheet, standing in for a converged template."""
    from ase import Atom
    from ase.build import graphene
    from ase.io import write

    sheet = graphene(formula="C2", a=2.46, size=(5, 5, 1), vacuum=7.5)
    centre = sheet.cell.sum(axis=0) / 2
    first = int(np.argmin(np.linalg.norm(sheet.positions[:, :2] - centre[:2], axis=1)))
    second = int(np.argsort(sheet.get_distances(first, range(len(sheet)), mic=True))[1])
    neighbours = {
        index for gone in (first, second)
        for index in np.nonzero(sheet.get_distances(gone, range(len(sheet)), mic=True) < 1.6)[0]
        if index not in (first, second)
    }
    midpoint = sheet.positions[first] + 0.5 * sheet.get_distance(first, second, mic=True, vector=True)
    for index in neighbours:
        sheet[index].symbol = "N"
    del sheet[[first, second]]
    sheet.append(Atom("Co", midpoint))
    if axial:
        sheet.append(Atom(axial, midpoint - np.array([0.0, 0.0, 2.2])))
    symbols = list(dict.fromkeys(["C", "N", "Co", *([axial] if axial else [])]))
    sheet = sheet[sorted(range(len(sheet)), key=lambda index: (symbols.index(sheet[index].symbol), index))]
    folder = root / "templates" / name
    folder.mkdir(parents=True)
    write(folder / "POSCAR", sheet, format="vasp", direct=True)
    (folder / "INCAR").write_text(INCAR, encoding="utf-8")
    (folder / "KPOINTS").write_text(KPOINTS, encoding="utf-8")
    (folder / "template.json").write_text(json.dumps({"description": f"test {name}"}), encoding="utf-8")
    return folder


@pytest.fixture
def dft_dir(tmp_path):
    root = tmp_path / "dft"
    write_template(root, "MN4", None)
    write_template(root, "MN4X", "Cl")
    return root


def built(dft_dir, name, **edits):
    atoms, site = structures.build(dft_dir / "templates" / name, **edits)
    return atoms, site, structures.describe(atoms)


def test_templates_are_listed_with_their_ligands(dft_dir):
    listed = {item["name"]: item for item in structures.list_templates(dft_dir)}
    assert listed["MN4"]["metal"] == "Co" and listed["MN4"]["axial"] is None
    assert listed["MN4X"]["axial"] == "Cl" and listed["MN4X"]["description"] == "test MN4X"


def test_adsorbates_go_above_and_ligands_below(dft_dir):
    atoms, site, described = built(dft_dir, "MN4X", adsorbate="OOH")
    assert (described["axial"], described["adsorbate"]) == ("Cl", "OOH")
    heights = {atoms[index].symbol: atoms.positions[index][2] - atoms.positions[site][2] for index in range(len(atoms))
               if atoms.get_distance(site, index, mic=True) < 2.6 and atoms[index].symbol in ("Cl", "O")}
    assert heights["Cl"] < 0 < heights["O"]
    assert list(dict.fromkeys(atoms.get_chemical_symbols())) == ["C", "N", "Co", "Cl", "O", "H"]
    assert structures.magmom(atoms).split() == ["44*0", "4*0", "1*4", "1*1", "2*2", "1*0"]


def test_a_kept_ligand_keeps_its_converged_position(dft_dir):
    template = structures.read_poscar(dft_dir / "templates" / "MN4X" / "POSCAR")
    atoms, _, _ = built(dft_dir, "MN4X", axial="Cl", adsorbate="OH")
    before = template.positions[[atom.index for atom in template if atom.symbol == "Cl"][0]]
    after = atoms.positions[[atom.index for atom in atoms if atom.symbol == "Cl"][0]]
    assert np.allclose(before, after)


def test_metal_can_be_replaced_and_ligand_removed(dft_dir):
    _, _, described = built(dft_dir, "MN4X", metal="Fe", axial="none")
    assert described["metal"] == "Fe" and described["axial"] is None and "Cl" not in described["formula"]


def test_impossible_requests_are_refused(dft_dir):
    with pytest.raises(ValueError):
        structures.template_dir(dft_dir, "missing")
    with pytest.raises(ValueError):
        built(dft_dir, "MN4", adsorbate="N2")
    with pytest.raises(ValueError):
        built(dft_dir, "MN4", metal="C")


def test_single_point_inputs_drop_the_ionic_settings(dft_dir):
    atoms, _, _ = built(dft_dir, "MN4", adsorbate="O")
    values = structures.parse_incar(structures.incar_text(INCAR, atoms, "single_point"))
    assert values["NSW"] == "0" and values["IBRION"] == "-1" and "EDIFFG" not in values and "POTIM" not in values
    assert values["MAGMOM"] == "44*0 4*0 1*4 1*2" and values["GGA"] == "RP"


def make_task(dft_dir, calculation="relax", batch_id="0000000a", depends_on=None):
    atoms, site, described = built(dft_dir, "MN4X", adsorbate="OH")
    return dft.create_task(
        dft_dir,
        {"calculation": calculation, "template": "MN4X", "edits": {"adsorbate": "OH"}, "label": described["formula"],
         "metal_index": site, "structure": described, "settings": {}, "batch_id": batch_id, "depends_on": depends_on},
        {"POSCAR": structures.poscar_text(atoms, "test"), "INCAR": structures.incar_text(INCAR, atoms, calculation), "KPOINTS": KPOINTS},
    )


def test_only_listed_incar_keys_can_change_and_values_stay_plain(dft_dir):
    atoms, _, _ = built(dft_dir, "MN4")
    values = structures.parse_incar(structures.incar_text(INCAR, atoms, "single_point", {"nelm": 200, "LCHARG": True, "ALGO": "Normal"}))
    assert (values["NELM"], values["LCHARG"], values["ALGO"]) == ("200", ".TRUE.", "Normal")
    for refused in ({"MAGMOM": "1*0"}, {"GGA": "PE"}, {"NELM": "200\nGGA = PE"}, {"ALGO": "a b"}):
        with pytest.raises(ValueError):
            structures.incar_text(INCAR, atoms, "single_point", refused)
    with pytest.raises(ValueError):
        structures.incar_text(INCAR.replace("NSW=500", "NSW=0"), atoms, "relax")
    relax = structures.parse_incar(structures.incar_text(INCAR.replace("NSW=500", "NSW=0"), atoms, "relax", {"NSW": 300}))
    assert relax["NSW"] == "300"


def test_models_start_from_the_templates_converged_moments_unless_told_otherwise(dft_dir):
    folder = dft_dir / "templates" / "MN4X"
    meta = json.loads((folder / "template.json").read_text())
    (folder / "template.json").write_text(json.dumps({**meta, "converged_moments": {"Co": 0.8, "Cl": 0.0}}))
    atoms, _, _ = built(dft_dir, "MN4X", adsorbate="O")
    moments, source = structures.starting_moments(folder, atoms)
    assert structures.magmom(atoms, moments) == "44*0 4*0 1*0.8 1*0 1*2" and source == "template's converged state"
    moments, source = structures.starting_moments(folder, atoms, {"Co": 3})
    assert structures.magmom(atoms, moments).split()[2] == "1*3" and source == "set for this task"
    for wrong in ({"Fe": 1}, {"Co": "high"}, {"Co": 20}):
        with pytest.raises(ValueError):
            structures.starting_moments(folder, atoms, wrong)


def test_converged_moments_are_read_per_element():
    poscar = "t\n1\n1 0 0\n0 1 0\n0 0 1\nC Co\n2 1\nDirect\n"
    outcar = (" magnetization (x)\n# of ion s p d tot\n----\n 1 0 0 0 0.010\n 2 0 0 0 0.030\n 3 0 0 0 0.840\n"
              "----\ntot 0 0 0 0.88\n")
    assert compute.element_moments(outcar, poscar) == {"C": 0.0, "Co": 0.8}
    assert compute.magmom_line(poscar, {"Co": 0.8}) == "MAGMOM = 2*0 1*0.8"


def test_a_batch_is_decided_together_and_rejection_reaches_later_steps(dft_dir):
    first = make_task(dft_dir, batch_id="0000000b")
    second = make_task(dft_dir, "single_point", batch_id="0000000b", depends_on=first["task_id"])
    other = make_task(dft_dir, batch_id="0000000c")
    approved = dft.decide_batch(dft_dir, "0000000b", "tester", approve=True)
    assert [entry["task_id"] for entry in approved] == [first["task_id"], second["task_id"]]
    assert dft.read_task(dft_dir, other["task_id"])["status"] == "awaiting_approval"
    with pytest.raises(ValueError):
        dft.decide_batch(dft_dir, "0000000b", "tester", approve=True)

    parent = make_task(dft_dir, batch_id="0000000d")
    child = make_task(dft_dir, "single_point", batch_id="0000000d", depends_on=parent["task_id"])
    dft.reject_task(dft_dir, parent["task_id"], "tester")
    assert dft.read_task(dft_dir, child["task_id"])["status"] == "rejected"
    orphan = make_task(dft_dir, "single_point", batch_id="0000000e", depends_on=parent["task_id"])
    with pytest.raises(ValueError):
        dft.approve_task(dft_dir, orphan["task_id"], "tester")


def test_a_task_runs_only_after_a_named_person_approves_it(dft_dir):
    entry = make_task(dft_dir)
    assert entry["status"] == "awaiting_approval"
    with pytest.raises(ValueError):
        dft.update_task(dft_dir, entry["task_id"], "running")
    with pytest.raises(ValueError):
        dft.approve_task(dft_dir, entry["task_id"], " ")
    approved = dft.approve_task(dft_dir, entry["task_id"], "tester")
    assert approved["status"] == "approved" and approved["approved_by"] == "tester"
    with pytest.raises(ValueError):
        dft.reject_task(dft_dir, entry["task_id"], "tester")
    with pytest.raises(ValueError):
        dft.read_task(dft_dir, "../escape")


def test_the_agent_has_no_tool_that_approves_or_starts_work():
    names = {schema["function"]["name"] for schema in Toolbox.schemas()}
    assert {"propose_dft_task", "list_dft_templates", "list_dft"} <= names
    assert not [name for name in names if any(word in name for word in ("approve", "reject", "submit", "start", "run"))]


@pytest.mark.skipif(not (ROOT / "data" / "raw").exists(), reason="raw data not present")
def test_planning_builds_models_and_leaves_them_waiting(dft_dir, tmp_path):
    base = load_settings()
    settings = type(base)(**{**base.__dict__, "dft_dir": dft_dir, "runs_dir": tmp_path / "runs"})
    box = Toolbox(settings, tmp_path / "run")
    result = box.call("propose_dft_task", {
        "question": "q", "rationale": "r", "calculation": "relax",
        "models": [{"template": "MN4X", "adsorbate": "OOH"}, {"template": "MN4", "axial": "Br"}],
    })
    assert result["status"] == "awaiting_approval" and len(box.tasks) == 2
    for task_id in box.tasks:
        folder = dft.task_dir(dft_dir, task_id)
        assert dft.read_task(dft_dir, task_id)["status"] == "awaiting_approval"
        assert all((folder / name).exists() for name in ("POSCAR", "INCAR", "KPOINTS", "preview.png"))
    assert "error" in box.call("propose_dft_task", {"question": "q", "rationale": "r", "calculation": "relax",
                                                    "models": [{"template": "missing"}]})


@pytest.mark.skipif(not (ROOT / "data" / "raw").exists(), reason="raw data not present")
def test_planning_chains_follow_up_steps_and_continues_from_tasks(dft_dir, tmp_path):
    base = load_settings()
    settings = type(base)(**{**base.__dict__, "dft_dir": dft_dir, "runs_dir": tmp_path / "runs"})
    box = Toolbox(settings, tmp_path / "run")
    result = box.call("propose_dft_task", {
        "question": "q", "rationale": "r", "calculation": "relax",
        "models": [{"template": "MN4X", "adsorbate": "OH", "incar": {"NELM": 150}}, {"template": "MN4"}],
        "then": [{"calculation": "single_point", "incar": {"LCHARG": True}}],
    })
    tasks = result["tasks"]
    assert len(tasks) == 4 and len({dft.read_task(dft_dir, task["task_id"])["batch_id"] for task in tasks}) == 1
    relax, single = tasks[0], tasks[1]
    assert relax["depends_on"] is None and single["depends_on"] == relax["task_id"]
    assert relax["moments_source"] == "defaults" and single["moments_source"] == f"the converged state of task {relax['task_id']}"
    assert relax["incar_changes"] == {"NELM": "150"} and single["incar_changes"] == {"LCHARG": ".TRUE."}
    assert not (dft.task_dir(dft_dir, single["task_id"]) / "preview.png").exists()

    again = box.call("propose_dft_task", {
        "question": "q", "rationale": "r", "calculation": "single_point",
        "models": [{"start_from": relax["task_id"], "incar": {"NELM": 300}}],
    })
    assert again["tasks"][0]["depends_on"] == relax["task_id"] and again["batch_id"] != result["batch_id"]
    assert "error" in box.call("propose_dft_task", {"question": "q", "rationale": "r", "calculation": "relax",
                                                    "models": [{"start_from": relax["task_id"], "metal": "Fe"}]})
    assert "error" in box.call("propose_dft_task", {"question": "q", "rationale": "r", "calculation": "relax",
                                                    "models": [{"template": "MN4", "incar": {"GGA": "PE"}}]})


@pytest.mark.skipif(not (ROOT / "data" / "raw").exists(), reason="raw data not present")
def test_status_can_be_read_for_one_batch_only(dft_dir, tmp_path):
    base = load_settings()
    settings = type(base)(**{**base.__dict__, "dft_dir": dft_dir, "runs_dir": tmp_path / "runs"})
    box = Toolbox(settings, tmp_path / "run")
    old = make_task(dft_dir, batch_id="0000000f")
    new = make_task(dft_dir, batch_id="0000001f")
    state = box.call("list_dft", {"batch_id": "0000001f"})
    assert [task["task_id"] for task in state["tasks"]] == [new["task_id"]] and "checked_at" in state
    assert [task["task_id"] for task in box.call("list_dft", {"task_ids": [old["task_id"]]})["tasks"]] == [old["task_id"]]
    assert len(box.call("list_dft", {})["tasks"]) == 2


def test_the_prompt_asks_for_fresh_status_every_time():
    from orr_agent.prompts import SYSTEM_PROMPT
    assert "call list_dft again before every answer about task status or results" in SYSTEM_PROMPT


def runner_for(dft_dir, tmp_path, gpus=()):
    potentials = tmp_path / "potentials"
    for element in ("C", "N", "Co", "Cl", "O", "H"):
        (potentials / element).mkdir(parents=True)
        (potentials / element / "POTCAR").write_text(f"POTCAR {element}\n", encoding="utf-8")
    fake = tmp_path / "fake_vasp.py"
    fake.write_text(FAKE_VASP, encoding="utf-8")
    fake_cp2k = tmp_path / "fake_cp2k.py"
    fake_cp2k.write_text(FAKE_CP2K, encoding="utf-8")
    config = compute.ComputeConfig(
        backend="local", host="", workdir=str(tmp_path / "remote"), setup="", vasp_command=f"{sys.executable} {fake}",
        potentials=str(potentials), gpus=tuple(gpus), gpu_build=True, cp2k_command=f"{sys.executable} {fake_cp2k}",
    )
    base = load_settings()
    settings = type(base)(**{**base.__dict__, "dft_dir": dft_dir})
    return compute.Runner(settings, config, compute.LocalBackend())


@pytest.mark.skipif(sys.platform == "win32", reason="the runner drives bash")
def test_the_runner_submits_only_approved_tasks_and_reads_results(dft_dir, tmp_path):
    waiting = make_task(dft_dir)
    approved = make_task(dft_dir)
    dft.approve_task(dft_dir, approved["task_id"], "tester")
    runner = runner_for(dft_dir, tmp_path)

    began = time.monotonic()
    runner.run_once()
    assert time.monotonic() - began < 1.2, "launching must not wait for VASP to finish"
    assert dft.read_task(dft_dir, waiting["task_id"])["status"] == "awaiting_approval"
    running = dft.read_task(dft_dir, approved["task_id"])
    assert running["status"] == "running"
    remote = Path(running["remote_dir"])
    assert (remote / "POTCAR").read_text().split("\n")[:-1] == [f"POTCAR {element}" for element in ("C", "N", "Co", "Cl", "O", "H")]
    assert "NPAR" not in (remote / "INCAR").read_text()

    for _ in range(100):
        if (remote / "end_time").exists():
            break
        time.sleep(0.1)
    assert (remote / "end_time").exists()
    runner.run_once()
    finished = dft.read_task(dft_dir, approved["task_id"])
    assert finished["status"] == "finished", finished
    assert finished["results"]["energy_ev"] == -443.6516 and finished["results"]["converged"]
    assert finished["results"]["metal_moment_mub"] == 0.91 and finished["results"]["ionic_steps"] == 2
    assert any(result["task_id"] == approved["task_id"] for result in dft.list_state(dft_dir)["results"])


def wait_for_end(remote: Path) -> None:
    for _ in range(100):
        if (remote / "end_time").exists():
            return
        time.sleep(0.1)
    raise AssertionError(f"no end_time in {remote}")


@pytest.mark.skipif(sys.platform == "win32", reason="the runner drives bash")
def test_a_follow_up_waits_then_starts_from_the_final_structure(dft_dir, tmp_path):
    parent = make_task(dft_dir)
    child = make_task(dft_dir, "single_point", depends_on=parent["task_id"])
    dft.decide_batch(dft_dir, "0000000a", "tester", approve=True)
    runner = runner_for(dft_dir, tmp_path)

    log = runner.run_once()
    assert dft.read_task(dft_dir, child["task_id"])["status"] == "approved"
    assert any("waiting for task" in line for line in log)
    wait_for_end(Path(dft.read_task(dft_dir, parent["task_id"])["remote_dir"]))

    runner.run_once()
    assert dft.read_task(dft_dir, parent["task_id"])["status"] == "finished"
    started = dft.read_task(dft_dir, child["task_id"])
    assert started["status"] == "running"
    assert (Path(started["remote_dir"]) / "POSCAR").read_text().startswith("relaxed by fake")
    assert dft.read_task(dft_dir, parent["task_id"])["results"]["moments"]["Co"] == 0.9
    magmom = [line for line in (Path(started["remote_dir"]) / "INCAR").read_text().splitlines() if line.startswith("MAGMOM")]
    assert magmom == ["MAGMOM = 44*0.9 4*0.9 1*0.9 1*0.9 1*0.9 1*0.9"]


@pytest.mark.skipif(sys.platform == "win32", reason="the runner drives bash")
def test_a_follow_up_of_a_failed_step_does_not_run(dft_dir, tmp_path):
    parent = make_task(dft_dir)
    child = make_task(dft_dir, "single_point", depends_on=parent["task_id"])
    dft.decide_batch(dft_dir, "0000000a", "tester", approve=True)
    dft.update_task(dft_dir, parent["task_id"], "failed", note="test")
    runner_for(dft_dir, tmp_path).run_once()
    stopped = dft.read_task(dft_dir, child["task_id"])
    assert stopped["status"] == "failed" and parent["task_id"] in stopped["note"]
    assert not (tmp_path / "remote" / child["task_id"]).exists()


@pytest.mark.skipif(sys.platform == "win32", reason="the runner drives bash")
def test_a_run_that_vanishes_is_marked_failed(dft_dir, tmp_path):
    entry = make_task(dft_dir)
    dft.approve_task(dft_dir, entry["task_id"], "tester")
    remote = tmp_path / "remote" / entry["task_id"]
    remote.mkdir(parents=True)
    (remote / "pid").write_text("999999\n")
    dft.update_task(dft_dir, entry["task_id"], "running", remote_dir=str(remote))
    runner_for(dft_dir, tmp_path).run_once()
    assert dft.read_task(dft_dir, entry["task_id"])["status"] == "failed"


@pytest.mark.skipif(sys.platform == "win32", reason="the runner drives bash")
def test_a_run_already_started_is_followed_not_started_twice(dft_dir, tmp_path):
    entry = make_task(dft_dir)
    dft.approve_task(dft_dir, entry["task_id"], "tester")
    remote = tmp_path / "remote" / entry["task_id"]
    remote.mkdir(parents=True)
    (remote / "start_time").write_text("1\n")
    (remote / "gpu_id").write_text("4\n")
    runner_for(dft_dir, tmp_path).run_once()
    followed = dft.read_task(dft_dir, entry["task_id"])
    assert followed["status"] == "running" and followed["remote_dir"] == str(remote) and followed["gpu"] == 4
    assert not (remote / "run.sh").exists()


class FakeGPUs:
    def run(self, command):
        return "0, 1121, 0\n3, 70, 0\n4, 70, 0\n5, 69, 0\n6, 1274, 92\n"


def test_only_idle_allowed_gpus_not_held_by_our_runs_are_used(dft_dir, tmp_path):
    runner = runner_for(dft_dir, tmp_path, gpus=(3, 4, 5, 6))
    runner.backend = FakeGPUs()
    entry = make_task(dft_dir)
    dft.approve_task(dft_dir, entry["task_id"], "tester")
    dft.update_task(dft_dir, entry["task_id"], "running", gpu=4, remote_dir="x")
    assert runner._free_gpus() == [3, 5]


def make_orbitals_task(dft_dir, depends_on=None, multiplicity=2, explicit=False, batch_id="0000000a"):
    atoms, site, described = built(dft_dir, "MN4X", adsorbate="OH")
    return dft.create_task(
        dft_dir,
        {"calculation": "orbitals", "engine": "cp2k", "template": "MN4X", "edits": {"adsorbate": "OH"},
         "label": described["formula"], "metal_index": site, "structure": described, "settings": {},
         "batch_id": batch_id, "depends_on": depends_on, "multiplicity": multiplicity, "explicit_multiplicity": explicit},
        {"POSCAR": structures.poscar_text(atoms, "test"), cp2k.INPUT_NAME: cp2k.orbital_input(atoms, multiplicity)},
    )


def write_cube(path: Path, values: np.ndarray) -> None:
    """A cube file in CP2K's layout: one Co atom in the middle, 1 bohr voxels, fixed-width values."""
    lines = ["cube", "test", "    1    0.000000    0.000000    0.000000"]
    for axis, count in enumerate(values.shape):
        lines.append(f"{count:5d}" + "".join(f"{1.0 if axis == other else 0.0:12.6f}" for other in range(3)))
    lines.append("   27   27.000000" + "".join(f"{count / 2:12.6f}" for count in values.shape))
    flat = values.ravel()
    lines += ["".join(f"{value:13.5E}" for value in flat[start:start + 6]) for start in range(0, flat.size, 6)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_the_cp2k_input_keeps_the_reference_settings(dft_dir):
    atoms, _, _ = built(dft_dir, "MN4X", adsorbate="OH")
    text = cp2k.orbital_input(atoms, 4)
    for setting in ("MULTIPLICITY 4", "UKS T", "&GGA_X_RPBE", "&GGA_C_PBE", "TYPE DFTD3(BJ)", "REFERENCE_FUNCTIONAL RPBE",
                    "CUTOFF 400", "REL_CUTOFF 35", "PERIODIC XYZ", "MAX_SCF 500", "METHOD KERKER_MIXING", "SIGMA [eV] 0.02",
                    "BASIS_SET DZVP-MOLOPT-SR-GTH-q17", "POTENTIAL GTH-PBE-q7", "MAGNETIZATION 3", "NHOMO 1", "NLUMO 1"):
        assert setting in text, setting
    coordinates = text.split("&COORD\n")[1].split("    &END COORD")[0].splitlines()
    assert len(coordinates) == len(atoms) and text.count("&KIND ") == 6
    assert cp2k.multiplicity_from_input(text) == 4


def test_multiplicity_is_the_nearest_spin_the_electron_count_allows():
    assert cp2k.electrons(["Co", "N", "N"]) == 27
    assert cp2k.multiplicity(["Co"], 0.0) == 2
    assert cp2k.multiplicity(["Co"], -2.9) == 4
    assert cp2k.multiplicity(["Co"], 1.9) == 2
    assert cp2k.multiplicity(["C", "C"], 0.9) == 1
    assert cp2k.multiplicity(["C", "C"], 1.0) == 3
    with pytest.raises(ValueError):
        cp2k.electrons(["U"])


def test_frontier_levels_convergence_and_cube_names_are_read():
    spins = (("Alpha", ((-0.2, 1.0), (-0.1, 1.0), (-0.05, 0.0))), ("Beta", ((-0.2, 1.0), (-0.08, 0.0))))
    molden = "[MO]\n" + "".join(f" Sym= A\n Ene= {energy}\n Spin= {spin}\n Occup= {occupation}\n"
                                for spin, levels in spins for energy, occupation in levels)
    levels = cp2k.frontier(molden)
    assert levels["alpha"] == {"hoco_ev": -2.721, "luco_ev": -1.361, "gap_ev": 1.361, "occupied": 2}
    assert levels["beta"] == {"hoco_ev": -5.442, "luco_ev": -2.177, "gap_ev": 3.265, "occupied": 1}
    assert cp2k.cube_names(levels) == {
        "alpha_hoco": "orbitals-WFN_00002_1-1_0.cube", "alpha_luco": "orbitals-WFN_00003_1-1_0.cube",
        "beta_hoco": "orbitals-WFN_00001_2-1_0.cube", "beta_luco": "orbitals-WFN_00002_2-1_0.cube",
    }
    done = " *** SCF run converged in   289 steps ***\n ENERGY| Total FORCE_EVAL ( QS ) energy [hartree]   -400.5\n"
    summary = cp2k.summary(done, molden)
    assert summary["converged"] and summary["scf_steps"] == 289 and summary["energy_ev"] == round(-400.5 * cp2k.HARTREE_EV, 5)
    assert not cp2k.converged(" *** SCF run NOT converged ***\n") and not cp2k.converged("")


def test_cube_values_that_run_together_are_read(tmp_path):
    cube = tmp_path / "orbital.cube"
    write_cube(cube, np.zeros((2, 2, 2)))
    header = cube.read_text().splitlines()[:7]
    # CP2K's fixed-width columns leave no space before a minus sign.
    cube.write_text("\n".join(header) + "\n  1.00000E-01-2.00000E-02  3.00000E-03-4.00000E-04\n"
                    "  5.00000E-05-6.00000E-01  7.00000E-01-8.00000E-01\n")
    values, axes, symbols, positions, origin = cp2k.read_cube(cube)
    assert values.shape == (2, 2, 2) and values[0, 0, 1] == -0.02 and values[1, 1, 1] == -0.8
    assert symbols == ["Co"] and np.allclose(axes, np.eye(3) * cp2k.BOHR_ANGSTROM) and np.allclose(origin, 0)
    assert np.allclose(positions, [[cp2k.BOHR_ANGSTROM] * 3])


def test_an_orbital_is_drawn_with_both_lobes(tmp_path):
    pytest.importorskip("skimage")
    grid = np.indices((10, 10, 10)).astype(float)

    def lobe(height):
        return np.exp(-((grid[0] - 4.5) ** 2 + (grid[1] - 4.5) ** 2 + (grid[2] - height) ** 2) / 2)

    write_cube(tmp_path / "orbital.cube", 0.5 * lobe(6.5) - 0.5 * lobe(2.5))
    cp2k.render_orbital(tmp_path / "orbital.cube", tmp_path / "orbital.png", "test HOCO")
    assert (tmp_path / "orbital.png").stat().st_size > 5000


def toolbox(dft_dir, tmp_path):
    base = load_settings()
    settings = type(base)(**{**base.__dict__, "dft_dir": dft_dir, "runs_dir": tmp_path / "runs"})
    return Toolbox(settings, tmp_path / "run")


@pytest.mark.skipif(not (ROOT / "data" / "raw").exists(), reason="raw data not present")
def test_planning_orbitals_makes_cp2k_tasks(dft_dir, tmp_path):
    box = toolbox(dft_dir, tmp_path)
    chained = box.call("propose_dft_task", {"question": "q", "rationale": "r", "calculation": "relax",
                                            "models": [{"template": "MN4X", "adsorbate": "OH"}],
                                            "then": [{"calculation": "orbitals"}]})
    relax, orbitals = chained["tasks"]
    assert orbitals["engine"] == "cp2k" and orbitals["depends_on"] == relax["task_id"]
    assert orbitals["multiplicity_source"] == f"the converged moment of task {relax['task_id']}"
    assert orbitals["settings"]["engine"] == "CP2K"
    folder = dft.task_dir(dft_dir, orbitals["task_id"])
    assert sorted(path.name for path in folder.iterdir()) == ["POSCAR", cp2k.INPUT_NAME, "task.json"]

    meta = dft_dir / "templates" / "MN4X" / "template.json"
    meta.write_text(json.dumps({**json.loads(meta.read_text()), "converged_moments": {"Co": 2.9}}))
    alone = box.call("propose_dft_task", {"question": "q", "rationale": "r", "calculation": "orbitals",
                                          "models": [{"template": "MN4"}, {"template": "MN4", "multiplicity": 4},
                                                     {"template": "MN4X"}]})
    lowest, chosen, converged = alone["tasks"]
    # MN4 has 213 valence electrons, so its lowest spin is a doublet.
    assert (lowest["multiplicity"], lowest["multiplicity_source"]) == (2, "the lowest spin the electron count allows")
    assert (chosen["multiplicity"], chosen["multiplicity_source"]) == (4, "set for this task")
    assert (converged["multiplicity"], converged["multiplicity_source"]) == (3, "the template's converged moments")
    assert (dft.task_dir(dft_dir, lowest["task_id"]) / "preview.png").exists()

    count = len(list((dft_dir / "tasks").iterdir()))
    planned = len(box.tasks)
    for wrong in (
        {"calculation": "orbitals", "models": [{"template": "MN4"}, {"template": "MN4", "multiplicity": 3}]},
        {"calculation": "orbitals", "models": [{"template": "MN4"}], "then": [{"calculation": "single_point"}]},
        {"calculation": "relax", "models": [{"template": "MN4"}], "then": [{"calculation": "orbitals", "incar": {"NELM": 200}}]},
        {"calculation": "single_point", "models": [{"start_from": orbitals["task_id"]}]},
    ):
        assert "error" in box.call("propose_dft_task", {"question": "q", "rationale": "r", **wrong}), wrong
    # A plan that fails part way leaves no task behind.
    assert len(list((dft_dir / "tasks").iterdir())) == count and len(box.tasks) == planned


@pytest.mark.skipif(not (ROOT / "data" / "raw").exists(), reason="raw data not present")
def test_finished_orbitals_are_shown_with_their_pictures(dft_dir, tmp_path):
    box = toolbox(dft_dir, tmp_path)
    vasp = make_task(dft_dir)
    entry = make_orbitals_task(dft_dir)
    assert "error" in box.call("show_orbitals", {"task_id": vasp["task_id"]})
    assert "error" in box.call("show_orbitals", {"task_id": entry["task_id"]})
    dft.approve_task(dft_dir, entry["task_id"], "tester")
    dft.update_task(dft_dir, entry["task_id"], "running", remote_dir="x")
    results = dft.task_dir(dft_dir, entry["task_id"]) / "results"
    results.mkdir()
    (results / "alpha_hoco.png").write_bytes(b"png")
    frontier = {"alpha": {"hoco_ev": -2.9, "luco_ev": -1.9, "gap_ev": 1.0, "occupied": 3}}
    dft.update_task(dft_dir, entry["task_id"], "finished",
                    results={"frontier": frontier, "energy_ev": -1.0, "images": {"alpha_hoco": "alpha_hoco.png"}})
    shown = box.call("show_orbitals", {"task_id": entry["task_id"]})
    assert shown["frontier"] == frontier and shown["images_shown"] == ["alpha_hoco"]
    assert box.figures == [{"png": str(results / "alpha_hoco.png")}]


@pytest.mark.skipif(sys.platform == "win32", reason="the runner drives bash")
def test_an_orbitals_step_runs_cp2k_on_the_final_structure_and_reads_the_orbitals(dft_dir, tmp_path):
    parent = make_task(dft_dir)
    child = make_orbitals_task(dft_dir, depends_on=parent["task_id"])
    dft.decide_batch(dft_dir, "0000000a", "tester", approve=True)
    runner = runner_for(dft_dir, tmp_path)
    runner.run_once()
    assert dft.read_task(dft_dir, child["task_id"])["status"] == "approved"
    wait_for_end(Path(dft.read_task(dft_dir, parent["task_id"])["remote_dir"]))

    runner.run_once()
    started = dft.read_task(dft_dir, child["task_id"])
    assert started["status"] == "running" and started["gpu"] is None
    remote = Path(started["remote_dir"])
    # The relaxation ended at 3 μB, so the orbitals run as a quartet rather than the planned doublet.
    assert started["multiplicity"] == 4 and "MULTIPLICITY 4" in (remote / cp2k.INPUT_NAME).read_text()
    assert not (remote / "POTCAR").exists()
    wait_for_end(remote)

    runner.run_once()
    finished = dft.read_task(dft_dir, child["task_id"])
    assert finished["status"] == "finished", finished
    results = finished["results"]
    level = {"hoco_ev": -2.993, "luco_ev": -1.905, "gap_ev": 1.088, "occupied": 3}
    assert results["frontier"] == {"alpha": level, "beta": level}
    assert (results["hoco_ev"], results["gap_ev"], results["scf_steps"]) == (-2.993, 1.088, 12) and results["converged"]
    assert results["energy_ev"] == round(-440.392679334534932 * cp2k.HARTREE_EV, 5)
    if importlib.util.find_spec("skimage"):
        assert sorted(results["images"]) == ["alpha_hoco", "alpha_luco", "beta_hoco", "beta_luco"]
        assert (dft.task_dir(dft_dir, child["task_id"]) / "results" / "beta_luco.png").stat().st_size > 5000
    else:
        assert results["image_errors"]


@pytest.mark.skipif(sys.platform == "win32", reason="the runner drives bash")
def test_a_set_multiplicity_is_kept_and_cp2k_runs_wait_for_a_slot(dft_dir, tmp_path):
    parent = make_task(dft_dir)
    dft.approve_task(dft_dir, parent["task_id"], "tester")
    dft.update_task(dft_dir, parent["task_id"], "running", remote_dir="x")
    folder = dft.task_dir(dft_dir, parent["task_id"])
    (folder / "results").mkdir()
    (folder / "results" / "CONTCAR").write_text((folder / "POSCAR").read_text())
    dft.update_task(dft_dir, parent["task_id"], "finished", results={"magnetisation_mub": 3.0})
    chosen = make_orbitals_task(dft_dir, depends_on=parent["task_id"], multiplicity=6, explicit=True)
    later = make_orbitals_task(dft_dir, depends_on=parent["task_id"])
    for entry in (chosen, later):
        dft.approve_task(dft_dir, entry["task_id"], "tester")
    log = runner_for(dft_dir, tmp_path).run_once()
    started = dft.read_task(dft_dir, chosen["task_id"])
    assert started["status"] == "running" and started["multiplicity"] == 6
    assert "MULTIPLICITY 6" in (Path(started["remote_dir"]) / cp2k.INPUT_NAME).read_text()
    assert dft.read_task(dft_dir, later["task_id"])["status"] == "approved"
    assert any("waiting for a free CP2K slot" in line for line in log)
    wait_for_end(Path(started["remote_dir"]))


def test_interpretation_sees_recorded_frontier_results_not_every_run(dft_dir):
    finished = make_task(dft_dir)
    dft.approve_task(dft_dir, finished["task_id"], "tester")
    dft.update_task(dft_dir, finished["task_id"], "running", remote_dir="x")
    dft.update_task(dft_dir, finished["task_id"], "finished", results={"energy_ev": -400.0, "converged": True})
    recorded = dft.record_result(dft_dir, "MN4X", -2.9, -2.0, "test")
    assert dft.recorded_results(dft_dir) == [recorded]
    assert len(dft.list_state(dft_dir)["results"]) == 2


def test_output_parsers_read_energy_moment_and_convergence():
    oszicar = "   1 F= -.43E+03 E0= -.43E+03  d E =-.1E-03  mag=  1.0\n   2 F= -.44365163E+03 E0= -.44365160E+03  d E =-.4E-07  mag=  0.9998\n"
    assert compute.parse_oszicar(oszicar) == {"ionic_steps": 2, "free_energy_ev": -443.65163, "energy_ev": -443.6516, "magnetisation_mub": 1.0}
    outcar = " magnetization (x)\n# of ion s p d tot\n1 0 0 0 0.0\n2 0 0 0.9 -0.910\n aborting loop because EDIFF is reached\n Elapsed time (sec): 71.0\n"
    assert compute.parse_outcar(outcar, "single_point", 1) == {"converged": True, "metal_moment_mub": -0.91, "elapsed_s": 71}
    assert compute.parse_outcar(outcar, "relax", 1)["converged"] is False
