# <experiment name>

**Status:** idea / running / done (date)  ·  **Owner:** <name>

## Question
One or two sentences. What would we conclude if the answer is yes, and if it is no?

## Data
Which datasets (folder names in `Datasets/`), which model, kind (posts / comments / both), layer, which subreddits.
If you need a new preprocessing technique, make it a new folder in `Datasets/Preprocessed/` first.

## Method
Steps in plain language. The test and its null (similarity matrices: permutation / Mantel / QAP). Settings fixed in
advance, and any you vary (report all of them).

## How to run
```bash
python scripts/get_data.py <datasets>
python -m psy1.<module>
```

## Results
Files in `Results/` and what each shows.

## Findings
Numbers with n, effect size and p; what they mean; caveats; next steps.
