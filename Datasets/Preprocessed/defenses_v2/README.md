# defenses_v2: synthetic texts for defence mechanisms and styles

Made by `python -m psy1.defenses generate` then `select` (cluster, vLLM, Qwen2.5-7B-Instruct). 27 DMRS defences
(grouped by the 7 DMRS levels) plus 4 styles; first-person texts in three formats (story, message to a supportive
listener, online post) in which the narrator meets a difficulty and responds with the construct without naming it;
for non-mature defences the narrator does not see through it. Filtered for refusals, naming the construct, insight,
length and degenerate text; 240 texts per construct, plus neutral texts of the same topics. Definitions and prompts:
`psy1/defenses.py`. Synthetic text is used only for these constructs, never for conditions. Files: `raw_calls.jsonl`,
`texts.jsonl`. Cluster only.
