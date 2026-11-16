<p align="center">
  <img src="public/logo_light.png" alt="ORR Design Agent" width="460">
</p>

<p align="center">DigCat-assisted agent for data-guided design of ORR catalysts</p>

The ORR Design Agent answers questions about oxygen reduction reaction (ORR) catalysts from experimental
records. A language model chooses the tools, every statistic comes from deterministic code, no tool runs
arbitrary code, and every number, DOI and quote in an answer is checked against what the tools returned. When a question needs new
calculations, the agent plans DFT tasks, a person approves them, and they run with VASP on GPUs and CP2K
on CPUs.

<p align="center">
  <a href="https://github.com/tingyu113/ORR-Design-Agent/releases/tag/demo-videos">
    <img src="docs/demo.gif" alt="The agent answering which doping strategy can further improve ORR performance" width="560">
  </a>
</p>

<p align="center">
  <a href="https://github.com/tingyu113/ORR-Design-Agent/releases/tag/demo-videos">Watch the full demo videos</a>
</p>

## What It Provides

| Area | Capability |
|---|---|
| Data analysis | Every element, dopant family and structural feature tested the same way: paper-level rank tests, multiple-testing correction, bootstrap intervals and evidence grades |
| Literature | Passages and DOIs from a literature search server, quoted verbatim |
| DFT tasks | Models built from structure templates; VASP single points and relaxations on GPUs, CP2K frontier orbitals on CPUs |
| Human control | Every DFT task waits for a person to approve it; the agent has no tool that approves or starts one |
| Traceability | Every tool call and result is logged per answer; numbers, DOIs and quotes that no tool returned are flagged |

## How It Works

The agent combines several kinds of tools around one language model. The model sees 15 tools through
function calling; it decides which tool to call and with what arguments, and the tools do the work.

| Group | Tools | Where they run |
|---|---|---|
| Data analysis | `dataset_overview`, `query_records`, `audit_tiers`, `list_factors`, `scan_factors`, `compare_factor`, `focus_report`, `interpret_factor`, `element_properties` | Inside the agent, on the local data |
| Literature | `search_literature` | A literature search server, reached through the Model Context Protocol (MCP) |
| DFT | `list_dft_templates`, `propose_dft_task`, `list_dft`, `show_orbitals`, `record_dft_result` | Inside the agent; approved tasks are run by `python -m orr_agent runner` with VASP on GPUs and CP2K on CPUs |

The system prompt in `orr_agent/prompts.py` sets the rules the model follows: the same treatment for
every candidate factor, a check of any premise in the question, numbers taken only from tool output,
and human approval of every calculation. The tools are defined in `orr_agent/tools.py`, and the loop
that calls them and checks each answer is in `orr_agent/agent.py`.

The web interface is a [Chainlit](https://github.com/Chainlit/chainlit) app (`app.py`, Chainlit 2.11.1)
served from a Docker container. While the agent works it shows a one-line progress note, then the
answer with its tables and figures. Planned DFT tasks appear as cards with Approve and Reject buttons,
the only way a task is approved from the interface. Two chat profiles are offered: All Factors, and a
view focused on one topic (see [docs/methods.md](docs/methods.md)). The same agent is also available
from the command line (`python -m orr_agent ask`).

## Data

The experimental records come from a [DigCat](https://www.digcat.org) export and a hand-curated table;
the agent reads these files and does not connect to DigCat itself. The data are not included in this
repository. The agent expects them under `data/`:

- `data/raw/`: the source tables, read and never modified. `RAW_SOURCES` in `orr_agent/data.py` names them.
- `data/processed/`: rebuilt from `data/raw` by `python -m orr_agent build`.
- `data/evidence/`: verification results written by `python -m orr_agent verify`.
- `data/dft/`: DFT structure templates, tasks and recorded results.

## Requirements

- Python 3.12.
- Docker with Compose, for the web interface.
- An OpenAI-compatible model endpoint.
- For DFT tasks: VASP and CP2K on a compute host reached over ssh, or on the same machine.

## Install From Source

```bash
git clone https://github.com/tingyu113/ORR-Design-Agent.git
cd ORR-Design-Agent
python -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
```

Set the model endpoint in `.env`. To use a hosted API such as DeepSeek, copy `llm.env.example` to
`llm.env` and fill in the key. `llm.env` overrides `.env` and is kept out of git and the image.

## First Run

With the data in place, build the processed tables and ask a question:

```bash
.venv/bin/python -m orr_agent build
.venv/bin/python -m orr_agent ask "Which doping strategy can further improve ORR performance?"
```

Start the web interface:

```bash
GIT_COMMIT=$(git rev-parse --short HEAD) docker compose up -d --build
```

Then open <http://127.0.0.1:8096>. The interface listens on localhost only; from another computer,
forward the port with `ssh -L 8096:127.0.0.1:8096 <server>`. `compose.yaml` joins an external Docker
network, `research-mcp-net`, where the literature search server runs (`ORR_RAG_MCP_URL`). Create that
network, or remove it from `compose.yaml` if there is no such server.

## Common Commands

```bash
.venv/bin/python -m orr_agent scan --scope alkaline        # rank every candidate factor
.venv/bin/python -m orr_agent verify                       # check single-atom claims against record text
.venv/bin/python -m orr_agent tasks                        # DFT tasks and their status
.venv/bin/python -m orr_agent approve <task_id> --by <name>
.venv/bin/python -m orr_agent runner --interval 120        # submit approved tasks, collect results
docker compose logs -f --tail=100
docker compose down
```

## Documents

- [docs/methods.md](docs/methods.md): how a factor is judged, evidence tiers, neutrality and the checks on every answer.
- [docs/dft.md](docs/dft.md): structure templates, approval, the runner, task chains and frontier orbitals.

## Development Checks

```bash
PYTHONPATH=. .venv/bin/python -m pytest -q tests
```

Tests that need the data are skipped when `data/raw` is absent.
