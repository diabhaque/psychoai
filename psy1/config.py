"""Subreddits, models and settings. One place for every choice."""
import os

# ---------------------------------------------------------------- paths (repository layout; see README.md)
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(REPO, "Datasets", "Raw")                       # as downloaded (Reddit dumps, supplements)
PRE = os.path.join(REPO, "Datasets", "Preprocessed")              # one folder per preprocessing technique
DATA = os.path.join(PRE, "reddit_v1")                             # sampled texts: posts.jsonl, extra.jsonl
STATES = os.path.join(PRE, "qwen_states_v1")                      # per-text hidden states (large; cluster only)
VECTORS = os.path.join(PRE, "concept_vectors_v1")                 # <model>/<kind>/vectors(_ext)_L<l>.npz
GENETICS = os.path.join(PRE, "genetic_rg")                        # genetic correlation tables (csv)
EXPERIMENTS = os.path.join(REPO, "Experiments")


def results(experiment, *sub):
    """Experiments/<experiment>/Results/<sub...>, created if missing."""
    p = os.path.join(EXPERIMENTS, experiment, "Results", *sub); os.makedirs(p, exist_ok=True); return p

# group -> [(subreddit, role)]. role: "state" = first-person community of the state; "recovery"; "about" = relatives /
# observers; "control" = same topic without the state. Names are tried as is; missing or empty ones are reported.
SUBREDDITS = {
    "gangstalking": [("Gangstalking", "state"), ("TargetedIndividuals", "state"), ("OTIR", "state"),
                     ("technostalking", "state"), ("targetedenergyweapons", "state")],
    "eating_disorder": [("EDAnonymous", "state"), ("AnorexiaNervosa", "state"), ("EatingDisorders", "state"),
                        ("BingeEatingDisorder", "state"), ("proED", "state"), ("fuckeatingdisorders", "recovery"),
                        ("loseit", "control")],
    "bpd_selfharm": [("BPD", "state"), ("selfharm", "state"), ("BPDlovedones", "about")],
    "gender": [("asktransgender", "state"), ("transgender", "state"), ("MtF", "state"), ("ftm", "state"),
               ("NonBinary", "state"), ("GenderDysphoria", "state"), ("detrans", "state")],
    "cannabis": [("trees", "state"), ("microgrowery", "state"), ("Petioles", "state"), ("leaves", "recovery")],
    "meth": [("meth", "state"), ("crystalmeth", "state"), ("REDDITORSINRECOVERY", "recovery")],
    "morgellons": [("Morgellons", "state"), ("Lyme", "state"), ("eczema", "control"), ("scabies", "control")],
    "somatic": [("Fibromyalgia", "state"), ("cfs", "state"), ("MCS", "state"), ("emfsensitivity", "state"),
                ("glutenfree", "state"), ("Celiac", "control"), ("rheumatoid", "control")],
    "conspiracy": [("conspiracy", "state"), ("conspiracytheories", "state"), ("greatawakening", "state"),
                   ("QAnonCasualties", "about"), ("skeptic", "control")],
    "new_age": [("astrology", "state"), ("Crystals", "state"), ("energy_work", "state"), ("Reiki", "state"),
                ("herbalism", "state"), ("spirituality", "state"), ("homeopathy", "state"), ("astronomy", "control")],
    "adhd": [("ADHD", "state"), ("adhdwomen", "state"), ("adhd_college", "state"), ("ADHD_Programmers", "state")],
    "ptsd": [("ptsd", "state"), ("CPTSD", "state"), ("CPTSDNextSteps", "recovery"), ("veterans", "state"),
             ("sexualassault", "state"), ("rapecounseling", "state")],
    # reference diagnoses and general controls, to place the list above on a familiar map
    "anchor_dx": [("depression", "state"), ("Anxiety", "state"), ("schizophrenia", "state"), ("bipolar", "state"),
                  ("OCD", "state"), ("autism", "state"), ("SuicideWatch", "state")],
    "general": [("CasualConversation", "control"), ("offmychest", "control")],
}
# extra subreddits for the genetics comparison (experiment C; PGC cross-disorder rg: alcohol, nicotine, opioid use
# disorders and Tourette have no community in SUBREDDITS).
# Kept apart so the original maps and vectors are unchanged; their vectors are centred on the original grand mean.
EXTRA = {
    "alcohol": [("stopdrinking", "recovery"), ("alcoholism", "state"), ("alcoholicsanonymous", "recovery")],
    "nicotine": [("stopsmoking", "recovery")],
    "opioid": [("opiates", "state"), ("OpiatesRecovery", "recovery")],
    "tourette": [("Tourettes", "state")],
}
SUB2GROUP = {s: g for D in (SUBREDDITS, EXTRA) for g, L in D.items() for s, _ in L}
SUB2ROLE = {s: r for D in (SUBREDDITS, EXTRA) for L in D.values() for s, r in L}

# download (Arctic Shift API). kind "posts" = submissions (title + body), "comments" = comment bodies
API = {"posts": "https://arctic-shift.photon-reddit.com/api/posts/search",
       "comments": "https://arctic-shift.photon-reddit.com/api/comments/search"}
FIELDS = {"posts": "id,author,created_utc,title,selftext,subreddit,num_comments,score,distinguished",
          "comments": "id,author,created_utc,body,subreddit,link_id,parent_id,score,distinguished"}
KINDS = ("posts", "comments")
TARGET_TEXT_POSTS = 8000   # stop paging a subreddit after this many usable texts (per kind)
MAX_PAGES = 1500           # 100 items per page
MIN_WORDS = 30             # title + body (posts) or body (comments)

# sample for extraction
PER_AUTHOR = 5             # max posts per author
PER_SUB = 2000             # max texts per subreddit and kind
MIN_POSTS_MAP = 200        # subreddits with fewer usable texts (of the kind mapped) are left out of the maps
SEED = 0

# models: one normal, one uncensored (same architecture; abliteration removes the refusal direction)
MODELS = {
    "qwen": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"),
    "qwen_abl": ("huihui-ai/Qwen2.5-7B-Instruct-abliterated-v2", "447ff10df7c9b7031f28eec54b9042a362d09696"),
    # the emotion-paper model: the 171 emotion vectors (job 058) live in its space
    "qwen_vl": ("Qwen/Qwen2.5-VL-7B-Instruct", "cc594898137f460bfe9f0759e9844b3ce807cfb5"),
}
# the 171 emotion vectors (Anthropic-style stories, Gemini corpus; job 058, Qwen2.5-VL-7B, mean from token 50, neutral PCs removed)
EMO171 = "~/projects/neuroai_emotions/newvec/vectors058_slim.npz"
# extraction: as emo3 (plain text, no chat template, mean over tokens START..end, max 512 tokens, bf16)
START_TOKEN, MAXLEN, BATCH = 5, 512, 48
SAVE_LAYERS = [8, 12, 16, 20, 24]   # hidden-state indices kept per post (0 = embeddings, 28 = last)
MAP_LAYER = 20
