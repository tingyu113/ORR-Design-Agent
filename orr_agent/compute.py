"""Run approved DFT tasks on a compute host, then read the results back.

VASP runs relaxations and single points on GPUs; CP2K runs frontier-orbital single points on CPUs. The
runner only ever picks up tasks a person has approved. It works through a backend: `ssh` runs commands
on a remote host with the system ssh and scp, `local` runs them on this machine. Everything host-specific
(where the programs live, how to load their environment, which GPUs may be used) comes from the
environment, so the same code runs against any installation.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess

from orr_agent import cp2k, dft
from orr_agent.config import ROOT, Settings, load_dotenv


INPUT_FILES = ("POSCAR", "INCAR", "KPOINTS")
RESULT_FILES = ("OSZICAR", "OUTCAR", "CONTCAR")
GPU_ONLY_DROPPED = ("NPAR", "NCORE")
RUN_SCRIPT = """#!/bin/bash
# Written by the ORR agent runner. Usage: ./run.sh [GPU_ID]
{setup}
cd "$(dirname "$0")"
echo $$ > pid
echo "$1" > gpu_id
export OMP_NUM_THREADS=1
if [ -n "$1" ]; then export CUDA_VISIBLE_DEVICES=$1; fi
date +%s > start_time
{command} > {log} 2>&1
echo $? > exit_code
date +%s > end_time
"""


@dataclass(frozen=True)
class ComputeConfig:
    backend: str
    host: str
    workdir: str
    setup: str
    vasp_command: str
    potentials: str
    gpus: tuple[int, ...]
    gpu_build: bool
    idle_memory_mib: int = 500
    idle_utilisation: int = 5
    cp2k_setup: str = ""
    cp2k_command: str = f"mpiexec -n 8 cp2k.psmp -i {cp2k.INPUT_NAME} -o {cp2k.OUTPUT_NAME}"
    cp2k_max_running: int = 1


def load_compute_config() -> ComputeConfig:
    load_dotenv(ROOT / ".env")
    gpus = os.getenv("ORR_COMPUTE_GPUS", "")
    return ComputeConfig(
        backend=os.getenv("ORR_COMPUTE_BACKEND", "none"),
        host=os.getenv("ORR_COMPUTE_HOST", ""),
        workdir=os.getenv("ORR_COMPUTE_WORKDIR", ""),
        setup=os.getenv("ORR_COMPUTE_SETUP", ""),
        vasp_command=os.getenv("ORR_VASP_COMMAND", "mpirun -np 1 vasp_std"),
        potentials=os.getenv("ORR_VASP_POTENTIALS", ""),
        gpus=tuple(int(item) for item in gpus.split(",") if item.strip()),
        gpu_build=os.getenv("ORR_VASP_GPU", "0") == "1",
        idle_memory_mib=int(os.getenv("ORR_GPU_IDLE_MEMORY_MIB", "500")),
        idle_utilisation=int(os.getenv("ORR_GPU_IDLE_UTILISATION", "5")),
        cp2k_setup=os.getenv("ORR_CP2K_SETUP", ""),
        cp2k_command=os.getenv("ORR_CP2K_COMMAND", f"mpiexec -n 8 cp2k.psmp -i {cp2k.INPUT_NAME} -o {cp2k.OUTPUT_NAME}"),
        cp2k_max_running=int(os.getenv("ORR_CP2K_MAX_RUNNING", "1")),
    )


class LocalBackend:
    def run(self, command: str) -> str:
        done = subprocess.run(["bash", "-c", command], capture_output=True, text=True, timeout=120)
        if done.returncode:
            raise RuntimeError(f"Command failed ({done.returncode}): {done.stderr.strip()[-400:]}")
        return done.stdout

    def upload(self, files: list[Path], remote_dir: str) -> None:
        for path in files:
            shutil.copy(path, Path(remote_dir) / path.name)

    def download(self, remote_path: str, local_path: Path) -> None:
        shutil.copy(remote_path, local_path)


class SSHBackend:
    """Uses the ssh client's own configuration, so the host may be an alias with keys and ports set there."""

    OPTIONS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=20"]

    def __init__(self, host: str):
        if not host:
            raise ValueError("ORR_COMPUTE_HOST is not set")
        self.host = host

    def _call(self, arguments: list[str], timeout: int = 300) -> str:
        done = subprocess.run(arguments, capture_output=True, text=True, timeout=timeout)
        if done.returncode:
            raise RuntimeError(f"{arguments[0]} failed ({done.returncode}): {done.stderr.strip()[-400:]}")
        return done.stdout

    def run(self, command: str) -> str:
        return self._call(["ssh", *self.OPTIONS, self.host, command], timeout=120)

    def upload(self, files: list[Path], remote_dir: str) -> None:
        self._call(["scp", "-q", *self.OPTIONS, *map(str, files), f"{self.host}:{remote_dir}/"])

    def download(self, remote_path: str, local_path: Path) -> None:
        self._call(["scp", "-q", *self.OPTIONS, f"{self.host}:{remote_path}", str(local_path)])


def make_backend(config: ComputeConfig):
    if config.backend == "ssh":
        return SSHBackend(config.host)
    if config.backend == "local":
        return LocalBackend()
    raise ValueError("No compute backend configured: set ORR_COMPUTE_BACKEND to ssh or local")


def parse_oszicar(text: str) -> dict:
    """Last ionic step: free energy F, energy E0 (sigma -> 0) and total magnetisation."""
    steps = [line for line in text.splitlines() if " F=" in line]
    if not steps:
        return {"ionic_steps": 0}
    last = steps[-1]
    values = {key: float(value) for key, value in re.findall(r"\b(F|E0|mag)=\s*(-?[\d.]+(?:E[-+]?\d+)?)", last)}
    return {
        "ionic_steps": len(steps),
        "free_energy_ev": round(values["F"], 5),
        "energy_ev": round(values["E0"], 5),
        **({"magnetisation_mub": round(values["mag"], 3)} if "mag" in values else {}),
    }


def parse_outcar(text: str, calculation: str, metal_index: int | None) -> dict:
    """Whether the run converged, the metal's moment from the last magnetisation table, and the wall time."""
    if calculation == "relax":
        converged = "reached required accuracy" in text
    else:
        converged = "aborting loop because EDIFF is reached" in text
    result: dict = {"converged": converged}
    tables = text.split("magnetization (x)")
    if metal_index is not None and len(tables) > 1:
        for line in tables[-1].splitlines():
            parts = line.split()
            if parts and parts[0] == str(metal_index + 1):
                result["metal_moment_mub"] = float(parts[-1])
                break
    elapsed = re.findall(r"Elapsed time \(sec\):\s+([\d.]+)", text)
    if elapsed:
        result["elapsed_s"] = round(float(elapsed[-1]))
    return result


def species_counts(poscar: str) -> list[tuple[str, int]]:
    lines = poscar.splitlines()
    return list(zip(lines[5].split(), (int(value) for value in lines[6].split())))


def element_moments(outcar: str, poscar: str) -> dict[str, float]:
    """Converged moment per element, the mean over its atoms in the last magnetisation table."""
    tables = outcar.split("magnetization (x)")
    if len(tables) < 2 or not poscar.strip():
        return {}
    per_atom = {}
    for line in tables[-1].splitlines():
        parts = line.split()
        if parts and parts[0] == "tot":
            break
        if len(parts) >= 3 and parts[0].isdigit():
            per_atom[int(parts[0])] = float(parts[-1])
    moments, index = {}, 1
    for symbol, count in species_counts(poscar):
        values = [per_atom.get(number, 0.0) for number in range(index, index + count)]
        index += count
        mean = sum(values) / count
        moments[symbol] = round(mean, 1) if abs(mean) >= 0.05 else 0.0
    return moments


def magmom_line(poscar: str, moments: dict[str, float]) -> str:
    return "MAGMOM = " + " ".join(f"{count}*{round(moments.get(symbol, 0.0), 2):g}" for symbol, count in species_counts(poscar))


def staged_incar(text: str, config: ComputeConfig) -> str:
    """The GPU build runs one band group per rank, so band-parallel settings are dropped there."""
    if not config.gpu_build:
        return text
    return "".join(
        line + "\n" for line in text.splitlines()
        if line.split("=", 1)[0].strip().upper() not in GPU_ONLY_DROPPED
    )


class Runner:
    def __init__(self, settings: Settings, config: ComputeConfig, backend=None):
        if not config.workdir or not config.potentials:
            raise ValueError("Set ORR_COMPUTE_WORKDIR and ORR_VASP_POTENTIALS before running tasks")
        self.settings = settings
        self.config = config
        self.backend = backend or make_backend(config)

    def run_once(self) -> list[str]:
        """Collect finished runs, then submit approved tasks while GPUs are free."""
        log = []
        work = [(self._collect, entry) for entry in dft.model_tasks(self.settings.dft_dir, "running")]
        work += [(self._submit, entry) for entry in dft.model_tasks(self.settings.dft_dir, "approved")]
        for step, entry in work:
            try:
                log.append(step(entry))
            except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
                # The host may be unreachable for a while; the task keeps its status and is retried.
                log.append(f"{entry['task_id']}: will retry, {type(exc).__name__}: {exc}")
        return [line for line in log if line]

    def _remote(self, task_id: str) -> str:
        return f"{self.config.workdir.rstrip('/')}/{task_id}"

    def _free_gpus(self) -> list[int] | None:
        """Idle GPUs from the allowed list that none of our running tasks holds; None means no GPU selection."""
        if not self.config.gpus:
            return None
        busy = {entry.get("gpu") for entry in dft.model_tasks(self.settings.dft_dir, "running")}
        query = self.backend.run("nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits")
        free = []
        for line in query.strip().splitlines():
            index, memory, utilisation = (int(value.strip()) for value in line.split(","))
            if (index in self.config.gpus and index not in busy
                    and memory < self.config.idle_memory_mib and utilisation < self.config.idle_utilisation):
                free.append(index)
        return free

    def _submit(self, entry: dict) -> str:
        task_id = entry["task_id"]
        remote = self._remote(task_id)
        quoted = shlex.quote(remote)
        # Also the reachability check: an unreachable host raises here and the task stays approved.
        probe = self.backend.run(f"test -e {quoted}/start_time && echo started=$(cat {quoted}/gpu_id 2>/dev/null) || true")
        if "started=" in probe:
            # An earlier pass launched it but did not hear back; follow it instead of starting it twice.
            recorded = probe.split("started=", 1)[1].strip()
            gpu = int(recorded) if recorded.isdigit() else None
            dft.update_task(self.settings.dft_dir, task_id, "running", gpu=gpu, remote_dir=remote,
                            backend=self.config.backend, host=self.config.host or "local")
            return f"{task_id}: already started in {remote}, now followed"

        start, parent = None, {}
        parent_id = entry.get("depends_on")
        if parent_id:
            parent = dft.read_task(self.settings.dft_dir, parent_id)
            if parent["status"] in ("failed", "rejected"):
                dft.update_task(self.settings.dft_dir, task_id, "failed", note=f"task {parent_id} did not finish, so this step did not run")
                return f"{task_id}: not run, task {parent_id} did not finish"
            if parent["status"] != "finished":
                return f"{task_id}: waiting for task {parent_id}"
            start = dft.task_dir(self.settings.dft_dir, parent_id) / "results" / "CONTCAR"
            if not start.exists() or not start.read_text(encoding="utf-8", errors="ignore").strip():
                dft.update_task(self.settings.dft_dir, task_id, "failed", note=f"task {parent_id} left no final structure")
                return f"{task_id}: not run, task {parent_id} left no final structure"
        if entry.get("engine") == "cp2k":
            return self._submit_cp2k(entry, remote, start, parent)

        free = self._free_gpus()
        if free == []:
            return f"{task_id}: waiting for a free GPU"
        gpu = free[0] if free else None
        folder = dft.task_dir(self.settings.dft_dir, task_id)
        stage = folder / "submitted"
        stage.mkdir(exist_ok=True)
        # A follow-up step starts from the final structure, and the converged moments, of the step before it.
        shutil.copy(start or folder / "POSCAR", stage / "POSCAR")
        shutil.copy(folder / "KPOINTS", stage / "KPOINTS")
        incar = staged_incar((folder / "INCAR").read_text(encoding="utf-8"), self.config)
        if parent_id and parent.get("results", {}).get("moments") and not entry.get("explicit_moments"):
            line = magmom_line((stage / "POSCAR").read_text(encoding="utf-8"), parent["results"]["moments"])
            incar = "".join((line if raw.split("=", 1)[0].strip().upper() == "MAGMOM" else raw) + "\n" for raw in incar.splitlines())
        (stage / "INCAR").write_text(incar, encoding="utf-8")
        (stage / "run.sh").write_text(RUN_SCRIPT.format(setup=self.config.setup, command=self.config.vasp_command, log="vasp.log"),
                                      encoding="utf-8")

        potentials = shlex.quote(self.config.potentials)
        try:
            self.backend.run(f"mkdir -p {shlex.quote(self.config.workdir)} && mkdir {quoted}")
            self.backend.upload([stage / name for name in (*INPUT_FILES, "run.sh")], remote)
            self.backend.run(
                f"cd {quoted} && sed -i 's/\\r$//' POSCAR INCAR KPOINTS run.sh && chmod +x run.sh"
                f" && for element in $(sed -n 6p POSCAR); do cat {potentials}/$element/POTCAR || exit 1; done > POTCAR"
            )
            # The subshell detaches the run, so the call returns at once instead of waiting for VASP.
            self.backend.run(f"cd {quoted} && (setsid nohup ./run.sh {gpu if gpu is not None else ''} > run.out 2>&1 < /dev/null &)")
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
            dft.update_task(self.settings.dft_dir, task_id, "failed", note=f"submission failed: {exc}")
            return f"{task_id}: submission failed: {exc}"
        dft.update_task(self.settings.dft_dir, task_id, "running", gpu=gpu, remote_dir=remote, backend=self.config.backend,
                        host=self.config.host or "local")
        return f"{task_id}: started{f' on GPU {gpu}' if gpu is not None else ''} in {remote}"

    def _submit_cp2k(self, entry: dict, remote: str, start: Path | None, parent: dict) -> str:
        """CP2K runs on CPUs, a fixed number at a time so a shared host keeps cores for others."""
        task_id = entry["task_id"]
        running = [task for task in dft.model_tasks(self.settings.dft_dir, "running") if task.get("engine") == "cp2k"]
        if len(running) >= self.config.cp2k_max_running:
            return f"{task_id}: waiting for a free CP2K slot"
        folder = dft.task_dir(self.settings.dft_dir, task_id)
        stage = folder / "submitted"
        stage.mkdir(exist_ok=True)
        text = (folder / cp2k.INPUT_NAME).read_text(encoding="utf-8")
        if start is not None:
            # After a VASP step: its final structure, and a multiplicity from its converged moment
            # unless one was set for this task.
            from ase.io import read
            atoms = read(start, format="vasp")
            if entry.get("explicit_multiplicity"):
                spin = int(entry["multiplicity"])
            else:
                magnetisation = parent.get("results", {}).get("magnetisation_mub", 0.0)
                spin = cp2k.multiplicity(atoms.get_chemical_symbols(), magnetisation)
            text = cp2k.orbital_input(atoms, spin)
        (stage / cp2k.INPUT_NAME).write_text(text, encoding="utf-8")
        (stage / "run.sh").write_text(RUN_SCRIPT.format(setup=self.config.cp2k_setup, command=self.config.cp2k_command, log="cp2k.log"),
                                      encoding="utf-8")
        quoted = shlex.quote(remote)
        try:
            self.backend.run(f"mkdir -p {shlex.quote(self.config.workdir)} && mkdir {quoted}")
            self.backend.upload([stage / cp2k.INPUT_NAME, stage / "run.sh"], remote)
            self.backend.run(f"cd {quoted} && sed -i 's/\\r$//' {cp2k.INPUT_NAME} run.sh && chmod +x run.sh")
            self.backend.run(f"cd {quoted} && (setsid nohup ./run.sh > run.out 2>&1 < /dev/null &)")
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
            dft.update_task(self.settings.dft_dir, task_id, "failed", note=f"submission failed: {exc}")
            return f"{task_id}: submission failed: {exc}"
        dft.update_task(self.settings.dft_dir, task_id, "running", gpu=None, remote_dir=remote, backend=self.config.backend,
                        host=self.config.host or "local", multiplicity=cp2k.multiplicity_from_input(text))
        return f"{task_id}: started CP2K in {remote}"

    def _collect_cp2k(self, entry: dict, remote: str, exit_code: str) -> str:
        task_id = entry["task_id"]
        folder = dft.task_dir(self.settings.dft_dir, task_id) / "results"
        folder.mkdir(exist_ok=True)
        fetched = {}
        for name in (cp2k.OUTPUT_NAME, f"{cp2k.PROJECT}-MOS-1_0.molden"):
            try:
                self.backend.download(f"{remote}/{name}", folder / name)
                fetched[name] = (folder / name).read_text(encoding="utf-8", errors="ignore")
            except (RuntimeError, OSError):
                fetched[name] = ""
        results = cp2k.summary(fetched[cp2k.OUTPUT_NAME], fetched[f"{cp2k.PROJECT}-MOS-1_0.molden"])
        alpha = results["frontier"].get("alpha", {})
        results.update({key: alpha[key] for key in ("hoco_ev", "luco_ev", "gap_ev") if key in alpha})
        images = {}
        for key, name in cp2k.cube_names(results["frontier"]).items():
            try:
                self.backend.download(f"{remote}/{name}", folder / name)
                spin, label = key.split("_")
                level = results["frontier"][spin][f"{label}_ev"]
                symbol = "α" if spin == "alpha" else "β"
                cp2k.render_orbital(folder / name, folder / f"{key}.png", f"{entry['label']} {label.upper()} ({symbol}) {level:.3f} eV")
                images[key] = f"{key}.png"
            except Exception as exc:  # an image is a convenience; the numbers stand without it
                results.setdefault("image_errors", []).append(f"{key}: {type(exc).__name__}: {exc}")
        results.update({"images": images, "exit_code": exit_code})
        ok = exit_code == "0" and results["converged"] and bool(alpha)
        note = "" if ok else ("SCF did not converge" if exit_code == "0" else f"CP2K exited with code {exit_code}")
        dft.update_task(self.settings.dft_dir, task_id, "finished" if ok else "failed", results=results,
                        **({"note": note} if note else {}))
        return f"{task_id}: {'finished' if ok else 'failed'} {results.get('frontier')}"

    def _collect(self, entry: dict) -> str:
        task_id = entry["task_id"]
        remote = entry["remote_dir"]
        status = self.backend.run(
            f"cd {shlex.quote(remote)} && echo exit=$(cat exit_code 2>/dev/null || echo none)"
            " && if [ -f end_time ]; then echo state=done; elif kill -0 $(cat pid 2>/dev/null) 2>/dev/null;"
            " then echo state=alive; else echo state=gone; fi"
        )
        fields = dict(item.split("=", 1) for item in status.split() if "=" in item)
        if fields.get("state") == "alive":
            return ""
        if fields.get("state") == "gone":
            dft.update_task(self.settings.dft_dir, task_id, "failed", note="the run stopped without finishing")
            return f"{task_id}: failed, the run stopped without finishing"
        exit_code = fields.get("exit", "none")
        if entry.get("engine") == "cp2k":
            return self._collect_cp2k(entry, remote, exit_code)
        folder = dft.task_dir(self.settings.dft_dir, task_id) / "results"
        folder.mkdir(exist_ok=True)
        fetched = {}
        for name in RESULT_FILES:
            try:
                self.backend.download(f"{remote}/{name}", folder / name)
                fetched[name] = (folder / name).read_text(encoding="utf-8", errors="ignore")
            except (RuntimeError, OSError):
                fetched[name] = ""
        results = {
            **parse_oszicar(fetched["OSZICAR"]),
            **parse_outcar(fetched["OUTCAR"], entry["calculation"], entry.get("metal_index")),
            "moments": element_moments(fetched["OUTCAR"], fetched["CONTCAR"]),
            "exit_code": exit_code,
        }
        ok = exit_code == "0" and results.get("converged") and "energy_ev" in results
        note = "" if ok else ("did not converge" if exit_code == "0" else f"VASP exited with code {exit_code}")
        dft.update_task(self.settings.dft_dir, task_id, "finished" if ok else "failed", results=results,
                        **({"note": note} if note else {}))
        return f"{task_id}: {'finished' if ok else 'failed'} {results}"
