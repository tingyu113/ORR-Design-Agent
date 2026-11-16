# Methods

How the agent tests candidate factors and checks its answers.

## Neutrality

- `orr_agent/prompts.py` names no element, family or mechanism. `tests/test_neutrality.py` enforces this.
- Candidates are enumerated from the data: every element, metal and dopant families side by side, and
  structural features. Each one goes through the same test.
- A question with a built-in premise is checked against the data before it is answered.
- `tests/test_hypotheses.py` flips the synthetic effect between elements and requires the ranking to flip too.

## Focus

The interface opens on the halogen topic and can be switched to all factors. A focus decides what is
looked at, never what is concluded: the procedure, the grades and the neutral prompt do not change, and
the answer still states the factor's rank among everything tested. The choice lives in `app.py`, or
`--focus` on the command line, so the `orr_agent` package names no favourite. A focused answer was
directed by a person, so it should not be described as the agent finding that topic by itself.

## How a factor is judged

1. Cohort: `confirmed` and `likely` rows, de-duplicated, with a usable value.
2. Each value is compared with the median of the control rows of the same medium and, for non-metal
   factors, the same metal centre.
3. Rows are reduced to one median per paper, so a paper with many rows counts once.
4. Rank test on papers, Benjamini-Hochberg correction across factors, bootstrap 95% interval.
5. Grades, applied the same way in either direction:

| Grade | Meaning |
|---|---|
| strong | survives correction, consistent within papers, holds on DigCat rows alone |
| moderate | survives correction, without one of those two supports |
| suggestive | uncorrected signal only |
| none | no difference detected, which is not proof of no effect |

Within-paper pairs are reported but are not causal evidence, because papers tend to report the modified
sample that improved.

Favourable factors are ranked overall and within their kind: metal centre, dopant, structure. Open
questions are answered by kind, starting from the medium with the most data. This reporting order was
chosen after the first scans had been seen, so state it if a ranking is quoted.

A question about doping strategies is limited to dopant factors: the tools return nothing else, because
changing the metal centre is not doping. The results themselves do not change, and correction for
multiple testing still covers every factor.

Data-source details (`curated_share`, `cautions`, `digcat_only`, `pairs_from_curated`) are left out of
answers by default and returned when a question asks about sources or reliability. Grades are not
affected, and the details stay in the scan cache under `data/processed`.

Electronegativity uses the ground-state average valence electron binding energy of Rahm, Zeng and
Hoffmann, J. Am. Chem. Soc. 2019, 141, 342-351, Figure 3, in eV per electron.

## Evidence tiers for single-atom records

| Tier | Meaning |
|---|---|
| confirmed | free text checked, a verbatim quote supports atomic dispersion |
| likely | explicit single-atom label or M-Nx site, not checked against a source |
| possible | M-N-C with no evidence either way; used only as a sensitivity check |
| mixed | single-atom signal together with particles or a second phase |
| excluded_* | metal-free, molecular, aggregate, other material type, or rejected by a quote |

`confirmed` is only as good as the free text: most DigCat rows have none, and the local literature
library holds full text for about 3% of the dataset's SAC-related papers.

## Checks on every answer

Numbers, DOIs and English quotes must appear in tool output. Anything untraceable triggers one rewrite;
if it remains, the answer says so. This is a filter, not a proof: it catches invented values, not a
true value used in the wrong place.

Each turn writes `runs/<id>/meta.json` (question, model, data version, code version) and
`runs/<id>/trace.jsonl` (every tool call and result).
