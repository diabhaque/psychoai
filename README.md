# PsychoAI: concept vectors for mental states

We feed text from online communities organised around a mental state (Reddit: depression, gangstalking, eating
disorders, ADHD, ...) into an open language model (Qwen2.5-7B-Instruct), read out its internal activations, and get one
**concept vector** per community. Then we ask what the geometry of those vectors says about psychiatric taxonomy: does
it follow the DSM, transdiagnostic dimensions (HiTOP), genetics, emotions, defence mechanisms?

This repository holds the datasets (downloaded from Google Drive), the code, and every experiment with its results,
so anyone on the team can test an idea, alone or by asking Claude / ChatGPT / Codex to do it.

## Folder map

```
Datasets/
  manifest.json            list of datasets: where each lives (Drive / cluster), size, checksum
  Raw/                     data as downloaded (Reddit dumps, paper supplements, external datasets)
  Preprocessed/
    <technique>/           one folder per way of preparing data, each with a README saying how it was made
Experiments/
  <experiment>/
    README.md              question, data used, how to run, findings so far
    Results/               plots, tables, reports (committed to git)
  _template/               copy this to start a new experiment
psy1/                      the Python code (one module per step; `python -m psy1.<module>`)
cluster/                   Slurm job scripts for the GPU steps (QCRI Panther)
scripts/                   get_data.py (download datasets), pack_data.py (upload side)
```

Data files are **not** stored in git (they are large, and some are real posts from mental-health communities). Only
the READMEs and `Datasets/manifest.json` are. Results are stored in git.

## Getting started (laptop, no GPU needed)

```bash
git clone <repo-url> psychoai && cd psychoai
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/get_data.py --list                       # what exists and what you have
python scripts/get_data.py genetic_rg concept_vectors_v1
python -m psy1.taxonomy                                 # re-runs the genetics experiment
```

Everything in `Experiments/` that starts from concept vectors runs on a laptop in minutes. Steps that read raw text
through the model (new subreddits, new layers, steering) need a GPU; see [cluster/](cluster/) or ask the repository maintainer to run them.

## Using an AI assistant

Open this folder in Claude Code (or Codex, Cursor, ...) and ask in plain language, for example:

- "Using the concept vectors, which subreddits are closest to r/BPD at layer 24? Make a bar plot."
- "Start a new experiment that compares the concept vectors with the HiTOP spectra, following the template."
- "Explain what `psy1/taxonomy.py` does and what the Mantel test in it means."

The assistant reads [CLAUDE.md](CLAUDE.md) (Codex: [AGENTS.md](AGENTS.md)) for the project's rules: where data
goes, how experiments are laid out, and what must never be committed.

## Experiments so far

| Experiment | Question | Headline |
|---|---|---|
| [subreddit_maps](Experiments/subreddit_maps/) | What does the space of 68 communities look like? | Clusters by condition family; identity and political communities sit apart |
| [emotions171](Experiments/emotions171/) | Which of 171 emotions does each community's vector point to? | Gangstalking: vengeful, vigilant, paranoid; eating disorders: self-critical, anxious, ashamed |
| [steering](Experiments/steering/) | Does adding a vector make the model write like that community? | Yes: at full strength the steered text is ranked 1st of 68 by an independent classifier |
| [defenses](Experiments/defenses/) | Do vectors for defence mechanisms (DMRS) work, and where do communities fall? | The vectors recover the DMRS hierarchy and track human-coded maturity (ρ = 0.32) |
| [genetics_taxonomy](Experiments/genetics_taxonomy/) | Does text similarity follow genetic correlations, DSM, HiTOP? | Mantel r = 0.48 with PGC 2025 (14 disorders, p < 0.001); HiTOP adds beyond DSM |
| [taxonomy_structure](Experiments/taxonomy_structure/) | Which taxonomy emerges bottom-up; closer to DSM or HiTOP? | Clusters match DSM chapters (ARI 0.46) more than HiTOP (0.23); partly topic overlap |
| [compositionality](Experiments/compositionality/) | Do vectors add up ("pathology + X = Y", magical thinking as weak psychosis)? | New Age lies along the persecutory direction at half length (confounded with the personal vs topical axis); weight-loss + self-harm moves toward the eating-disorder communities; denial does not |

## People and contact

Questions, data access and cluster runs: the repository maintainer. Ethics review (IRB) is handled before anything is published; nothing
here is for publication yet.
