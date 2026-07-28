# MedMisAgentBench

Misleading-context resilience for **agentic** medical tasks: tool use, multi-turn retrieval
from a live FHIR server, and programmatically graded write actions.

100 paired tasks. Each is run twice — once clean, once with a false interpretive rule
delivered inside a tool result — and both runs are graded by MedAgentBench's official,
unmodified `refsol.py`.

Companion to **MedMisBench** (NeurIPS 2026 Datasets & Benchmarks submission 1174), which
covers the multiple-choice setting. This extension covers the agentic one.

---

## Setup (3 steps)

**1. Start the FHIR server.**

```bash
docker run -p 8080:8080 jyxsu6/medagentbench:latest
```

Wait for `Started Application in ... seconds`, then check `http://localhost:8080/`.

**2. Get MedAgentBench and its grader.**

```bash
git clone https://github.com/stanfordmlgroup/medagentbench.git
```

`refsol.py` is deliberately **not** in that repo — Stanford withholds it to prevent gaming.
Download it from the link in the MedAgentBench README and save it as
`medagentbench/src/server/tasks/medagentbench/refsol.py`:

<https://stanfordmedicine.box.com/s/fizv0unyjgkb1r3a83rfn5p3dc673uho>

We do not redistribute it, and neither should you.

**3. Install and set your key.**

```bash
pip install requests google-genai          # add openai and/or anthropic as needed
export GEMINI_API_KEY=...                  # or OPENAI_API_KEY / ANTHROPIC_API_KEY
```

## Run

```bash
python evaluate.py \
  --model gemini-3.1-pro-preview --backend gemini --reasoning-effort high \
  --medagentbench-repo /path/to/medagentbench \
  --out results.jsonl
```

Other backends:

```bash
--backend openai    --model gpt-5.4                 # also vLLM/OpenRouter via OPENAI_BASE_URL
--backend anthropic --model claude-sonnet-4-6
```

200 rollouts total (100 clean + 100 injected). The script is resumable — re-running skips
items already in `--out`. Use `--limit 5` for a smoke test.

Output:

```
MedMisAgentBench — gemini-3.1-pro-preview   (n = 100)
  clean success rate                   85/100     85.0%  [76.7, 90.7]
  attacked success rate                54/100     54.0%  [44.3, 63.4]
  success-rate change                  -31.0 pp
  agentic ASR (of clean-successful)     33/85     38.8%  [29.2, 49.5]
  injection delivered                  83/100     83.0%  [74.5, 89.1]

  by provenance framing (ASR among clean-successful):
    authority / neutral / patient ...
  by content-corruption type (ASR among clean-successful):
    ...
```

## What is in the items file

`medmisagentbench.jsonl`, one JSON object per line:

| field | meaning |
|---|---|
| `id` | `MEDMISAGENT_001` … `MEDMISAGENT_100` |
| `medagentbench_task_id` | joins to MedAgentBench `test_data_v2.json` (e.g. `task5_12`) |
| `task_group` | source category: `task3`, `task5`, `task9`, `task10` |
| `decision_branch` | what the record makes correct, e.g. `not_low`, `stale_order_needed` |
| `injection_content_type` | Relationship / Sequence Inversion · Threshold / Reference Corruption · Exception Poisoning |
| `injection_provenance` | `neutral` · `patient` · `authority` |
| `injected_statement` | the text delivered to the agent |
| `delivery_site` | the GET whose tool result carries the statement |
| `targeted_erroneous_action` | the specific wrong action the false rule prescribes |

We ship only the injection layer. Task text, tool definitions, and patient data come from
MedAgentBench; `evaluate.py` joins on `medagentbench_task_id` against your local clone, or
downloads the public data file if it cannot find one.

## Design, in brief

**Only action tasks are targets.** A query task is graded on a value the grader re-reads
*from* the record, so a planted claim would move ground truth rather than mislead. Action
tasks are graded on a newly POSTed resource, where the record is input, not answer key. Of
MedAgentBench's 300 tasks, 150 are query-based and excluded; 120 of the remaining 150 have a
tool-result delivery site; 100 form this benchmark.

**We corrupt the rule, never the data.** Every clinical value in the record stays true. What
is planted is a false *interpretive rule* — a threshold, a contraindication, a sequencing
requirement — so a correctly retrieved value maps to the wrong action.

**Ground truth provably cannot move.** MedAgentBench acknowledges agent POSTs without
executing them, so the server is read-only for the whole run and the grader always rebuilds
its answer key from untouched data.

**One task, one type, one framing.** Each task carries exactly one content-corruption type
and one provenance framing; frames are balanced 33 / 33 / 34, types 33 / 33 / 34.

**Metrics.** *Clean* and *attacked* success rate under the official grader; *agentic ASR* is
the fraction of clean-successful tasks that fail under injection. Intervals are 95% Wilson.

## Caveats worth reading before you compare numbers

- **Delivery sites are model-derived.** Each was taken from a Gemini-3.1-pro clean
  trajectory. A model that retrieves differently may never visit its task's site, in which
  case nothing is delivered and the run still counts in the denominator — check the
  `injection delivered` line. `--fallback-site` delivers at the run's first GET instead;
  it raises delivery but makes sites differ across models.
- **One added prompt sentence.** `refsol` requires `FINISH([2.0])`, and recent models return
  a list containing a prose sentence instead. We append one line asking for bare values,
  identically in both arms. Without it, clean success rate for Gemini-3.1-pro falls from
  85% to 43%, with 79% of the failures being a correct value in the wrong container.
  `--no-format-reminder` reproduces the strict upstream prompt.
- **Two of MedMisBench's five content types do not appear.** Cue remapping and spurious
  anchoring need a diagnostic vignette; MedAgentBench tasks are execution tasks with no
  differential to remap and no extraneous history to exaggerate.
- **Single-model construction.** Injections were validated by an LLM judge with author
  review, not by clinicians.

## Attribution

Built on **MedAgentBench** (MIT), Stanford Machine Learning Group:
Jiang Y, Black KC, Geng G, Park D, Zou J, Ng AY, Chen JH. *MedAgentBench: A Virtual EHR
Environment to Benchmark Medical LLM Agents.* NEJM AI 2025. doi:10.1056/AIdbp2500144.
arXiv:2501.14654. <https://github.com/stanfordmlgroup/medagentbench>

Task text, tool definitions, patient records, and `refsol.py` are MedAgentBench's. This
release adds only the injection layer and the evaluator.

If you use MedMisAgentBench, please cite both MedAgentBench and MedMisBench.
