# DFT tasks

How the agent plans calculations, how a person approves them, and how they run.

## From template to result

1. **Templates.** `data/dft/templates/<name>/` holds a converged structure (`POSCAR`) with the `INCAR`
   and `KPOINTS` it was computed with. `scripts/import_template.py` copies these three files from a
   finished calculation. Templates are research data and are not part of the repository.
2. **Plan and model.** Asked for calculations, the agent calls `propose_dft_task`. Each model is a
   template with optional edits: another metal on the site, a ligand below the metal (an element, OH,
   or none), and an adsorbate above it (O, OH, OOH, O2). The tool writes `POSCAR`, an `INCAR` with the
   template's settings and a new `MAGMOM`, `KPOINTS` and a preview image to `data/dft/tasks/<id>/`.
3. **Approve.** Every task waits as `awaiting_approval`. A person approves or rejects it with the buttons
   on its card in the interface, or with `python -m orr_agent approve <id>`. The agent has no tool that
   approves, starts or cancels a task.
4. **Run.** `python -m orr_agent runner` submits approved tasks and collects finished ones. With the
   `ssh` backend it copies the inputs to `ORR_COMPUTE_WORKDIR` on `ORR_COMPUTE_HOST`, builds `POTCAR` from
   `ORR_VASP_POTENTIALS`, picks an idle GPU from `ORR_COMPUTE_GPUS` and starts VASP detached. The `local`
   backend does the same on the machine it runs on. See `.env.example`.
5. **Results.** Energy, magnetisation, the metal's moment, convergence and wall time are read from
   `OSZICAR` and `OUTCAR`, stored with the task and returned by `list_dft`.

## Orchestration

- **INCAR changes.** A model or a follow-up step may change a fixed list of INCAR keys (`NELM`, `ALGO`,
  `EDIFF`, `NSW`, `ISMEAR`, `LCHARG`, ... see `structures.ADJUSTABLE`). Any other key, and any value that
  is not a plain token, is refused. The changes are shown on the task card.
- **Chains.** `then` adds follow-up steps to every model, for example a single point after a
  relaxation; `start_from` continues from an existing task. A follow-up waits until the step before it
  has finished, then starts from that step's `CONTCAR`. If the step before fails or is rejected, the
  follow-up does not run.
- **Batches.** Tasks planned in one call share a batch id. The interface offers Approve all and Reject
  all for the batch, and `python -m orr_agent approve --batch <id>` does the same. Rejecting a task also
  rejects the waiting steps that build on it.

## Frontier orbitals

- **`orbitals` steps run CP2K.** The input uses RPBE + D3(BJ), DZVP-MOLOPT-SR-GTH with GTH-PBE
  potentials, 400/35 Ry, fully periodic, UKS, Kerker mixing, 0.02 eV Gaussian smearing and MAX_SCF 500
  (the CoN4Cl single point needs 316 SCF steps). It writes a molden file, the HOMO and LUMO of each spin
  as cubes, and Mulliken and Hirshfeld charges.
- **Multiplicity** comes from the converged moment of the step before (or of the template), kept
  consistent with the electron count, or is set for the task.
- **Results.** HOCO, LUCO and gap per spin from the molden file, convergence from the CP2K log
  (the input ignores SCF failures, so the runner checks), and side-view pictures of each orbital at
  ±0.02 drawn from the cubes. `show_orbitals` puts the pictures in the answer.
- **Where it runs.** CP2K uses CPUs, `ORR_CP2K_MAX_RUNNING` at a time, with `ORR_CP2K_SETUP` and
  `ORR_CP2K_COMMAND` from `.env`. A CoN4 or CoN4Cl single point takes about five minutes on 32 cores.

VASP, CP2K data files and POTCAR files are licensed or third-party and are never stored in this repository.

## Commands

```bash
.venv/bin/python -m orr_agent tasks
.venv/bin/python -m orr_agent approve 1a2b3c4d --by name
.venv/bin/python -m orr_agent approve --batch 5e6f7a8b --by name
.venv/bin/python -m orr_agent runner --interval 120
```
