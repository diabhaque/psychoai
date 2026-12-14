# reddit_v1: sampled subreddit texts

Made by `python -m psy1.prepare` (and `--extra` for the 7 subreddits added for the genetics experiment) from
`Raw/reddit/`. Subreddits and their roles are listed in `psy1/config.py` (`SUBREDDITS`, `EXTRA`); counts per
subreddit are in [SUBREDDITS.md](SUBREDDITS.md) and `prepare_counts.json` (`extra_prepare_counts.json` for the extra ones).

Steps, per subreddit and kind (posts = title + body, comments = body):
1. Usable text: at least 30 words; removed/deleted texts, bots (author ending in "bot", AutoModerator), deleted
   authors and moderator-distinguished texts dropped.
2. Exact duplicates removed.
3. At most 5 texts per author.
4. Random sample of at most 2,000 (seed 0).

Files: `posts.jsonl` (68 original subreddits), `extra.jsonl` (alcohol, nicotine, opioid, Tourette communities). One
JSON object per line: `id`, `kind`, `subreddit`, `group`, `role`, `author`, `created_utc`, `link_id` (comments), `text`.

Known confounds (not yet handled): mixes first-person experience with posts about other people, news and politics
(e.g. r/transgender and r/veterans are dominated by political / institutional topics); no matching on length or date.
