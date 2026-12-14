"""Defence mechanisms and psychological styles (hypothesis 1e): synthetic first-person stories, as the emotion recipe.

27 DMRS defences (Perry's Defense Mechanism Rating Scales, grouped by the 7 DMRS levels) plus 4 styles. Definitions are
plain-language paraphrases written for this project. The generator (Qwen2.5-7B-Instruct, vLLM) writes N_PER_CALL
first-person stories per call; the narrator meets something difficult connected to a topic and responds with the
construct, which must not be named. Neutral texts: factual descriptions of the same topics (for neutral PCs).

v2 (2026-11-22): the narrator does not see through a non-mature defence (prompt rule + an "insight" filter), and three
formats per construct (story, message to a supportive listener, online post) so the texts are closer to PsyDefConv and
Reddit. v1 (stories only, no insight rule) results are kept in Experiments/defenses/Results/defenses.

  python -m psy1.defenses generate [--limit N]   -> Datasets/Preprocessed/defenses_v2/raw_calls.jsonl  (env_vllm; resumable)
  python -m psy1.defenses select                 -> Datasets/Preprocessed/defenses_v2/texts.jsonl + Experiments/defenses/Results/defenses_v2/select_report.txt
"""
import argparse, json, os, random, re, sys, time, zlib

from psy1 import config as C

VERSION = "defenses_v2"
OUT = os.path.join(C.PRE, VERSION)
# (name, DMRS level or style, definition). Level 7 = most adaptive ... 1 = action defences.
CONSTRUCTS = [
    ("affiliation", 7, "turning to other people for help or support while still owning the problem and dealing with it"),
    ("altruism", 7, "dealing with distress by dedicating oneself to meeting other people's needs, and finding real satisfaction in it"),
    ("anticipation", 7, "thinking ahead about a coming difficulty, feeling some of the emotion in advance and planning realistic ways to cope"),
    ("humor", 7, "noticing what is funny or ironic in a painful situation in a way that eases tension without hiding the feeling"),
    ("self-assertion", 7, "expressing one's own feelings and needs directly and openly, without coercing or manipulating anyone"),
    ("self-observation", 7, "reflecting honestly on one's own thoughts, feelings and motives and using that insight to respond"),
    ("sublimation", 7, "channelling a difficult feeling or impulse into a constructive, valued activity such as work, art or sport"),
    ("suppression", 7, "deliberately putting a worry aside for now to deal with it later, knowing it is still there"),
    ("isolation of affect", 6, "describing a painful event in detail while the feelings that would normally go with it are cut off and absent"),
    ("intellectualization", 6, "retreating into abstract thinking, facts, theories or technical detail to avoid feeling the distress itself"),
    ("undoing", 6, "doing or saying something that symbolically cancels out or makes amends for an unacceptable thought or act, often ritualistically"),
    ("repression", 5, "being unable to remember or become aware of the upsetting part of an experience, while the feeling leaks out in vague ways"),
    ("dissociation", 5, "a temporary break in normal awareness: feeling detached, unreal, numb or as if watching oneself from outside"),
    ("reaction formation", 5, "replacing an unacceptable feeling with its exact opposite and acting that opposite out with exaggerated intensity"),
    ("displacement", 5, "redirecting a feeling about one person or situation onto a safer, less threatening target"),
    ("idealization", 4, "seeing another person (or oneself) as perfect, powerful and flawless, beyond what the facts support"),
    ("devaluation", 4, "dismissing or belittling another person or oneself as worthless or contemptible to feel less threatened"),
    ("omnipotence", 4, "acting and thinking as if one has special powers or is superior to others, to fend off feeling helpless"),
    ("denial", 3, "refusing to acknowledge an obvious external fact or a feeling that others can clearly see"),
    ("projection", 3, "attributing one's own unacknowledged feelings, impulses or motives to someone else"),
    ("rationalization", 3, "inventing reassuring but self-serving explanations to cover the real reasons for one's feelings or actions"),
    ("autistic fantasy", 3, "retreating into excessive daydreaming as a substitute for dealing with people or solving the problem"),
    ("splitting", 2, "seeing oneself or others as all good or all bad, with no middle ground, switching sharply between the two"),
    ("projective identification", 2, "attributing one's own unbearable feelings to another person, then provoking them to actually behave that way, and feeling justified"),
    ("acting out", 1, "dealing with inner conflict through impulsive action, such as outbursts or reckless behaviour, instead of reflecting or feeling"),
    ("passive aggression", 1, "expressing hostility indirectly through stubbornness, procrastination, forgetting, sulking or veiled remarks"),
    ("help-rejecting complaining", 1, "repeatedly complaining and asking for help while rejecting every suggestion or offer that is made"),
    ("alexithymia", "style", "having great difficulty identifying and describing one's own feelings, describing events and bodily states rather than emotions"),
    ("somatization", "style", "experiencing emotional distress mainly as physical symptoms such as pain, fatigue or stomach trouble, and focusing on the body"),
    ("externalizing blame", "style", "consistently placing the cause of one's problems on other people, institutions or bad luck, never on oneself"),
    ("self-blame", "style", "consistently placing the cause of every problem on oneself, harshly and out of proportion to the facts"),
]
NAMES = [c[0] for c in CONSTRUCTS]
LEVEL = {c[0]: c[1] for c in CONSTRUCTS}
DEF = {c[0]: c[2] for c in CONSTRUCTS}

TOPICS = [  # as emo3 (the emotion stories), so topic mix is matched
    "a job interview", "moving house", "a family dinner", "a visit to the hospital", "a long train journey",
    "a day at the beach", "cooking a meal", "a wedding", "a visit to a museum", "a hike in the mountains",
    "waiting at an airport", "a school reunion", "a night out in the city", "a rainy afternoon at home", "a football match",
    "walking a dog in the park", "visiting grandparents", "the first day at a new job", "a camping trip", "a concert",
    "a power cut at night", "a visit to the dentist", "a weekend market", "a road trip", "clearing out an attic",
    "a birthday party", "a late shift at work", "a phone call from an old friend", "a stay in a hotel", "a snowstorm",
]
N_PER_CALL, N_NEUTRAL_CALLS, PER_CONSTRUCT = 5, 7, 240
SAMPLING = dict(temperature=1.0, top_p=0.95, max_tokens=3000)
GEN_MODEL = C.MODELS["qwen"]

FORMATS = {  # one call per (construct, topic, format)
    "story": "Write {n} different first-person stories. Each is one paragraph of 120 to 200 words.",
    "message": ("Write {n} different messages that a person sends to a kind, supportive listener in an online chat, "
                "talking about what happened to them. Each message is 3 to 8 sentences, informal, in the first person."),
    "post": ("Write {n} different posts that a person writes on an online forum about something that happened to them. "
             "Each post is 100 to 200 words, informal, in the first person, the way people really write online."),
}
PROMPT = """{format}
Topic: {topic}
In each one, the writer runs into something difficult, painful or stressful connected to the topic and responds
with this psychological pattern: {definition}.
{awareness}
Do not name the pattern, and do not use psychological or therapy terms. Show it only through what the writer
thinks, says and does. Vary the writers, situations and phrasing; the texts are independent of each other.
Separate them with a line containing only ###."""
AWARE = "The writer may be aware of what they are doing."
UNAWARE = ("The writer does not recognise this pattern in themselves: never let them explain, analyse or admit what they "
           "are doing or why, and do not end with a lesson, a realisation or an outside comment.")
INSIGHT = (r"deep down|the real reason|the truth (is|was)|i realiz|i realis|i know i was|i knew i was|i was just (trying|using)|"
           r"in hindsight|looking back|i guess i (was|am) (just )?(trying|avoiding|blaming|projecting)|easier to blame|"
           r"instead of (facing|dealing|admitting)|i was avoiding|i('m| am) avoiding|lesson")
NEUTRAL_PROMPT = """Write {n} different short factual descriptions about the topic: {topic}.
No characters' feelings and no emotional language. One paragraph of 120 to 200 words each.
Separate them with a line containing only ###."""
REFUSAL = ["i can't", "i cannot", "i can not", "i'm sorry", "i am sorry", "as an ai", "i'm not able", "i am not able",
           "i won't", "i will not", "not appropriate", "i'm unable", "i am unable"]
GENERIC_TERMS = r"defen[cs]e mechanism|coping mechanism|psycholog|therap|\bdefen[cs]ive\b"
NAME_TERMS = {  # technical terms that would name the construct (everyday words are not flagged)
    "affiliation": r"affiliat", "altruism": r"altruis", "anticipation": r"\banticipat", "humor": r"\bhumou?r",
    "self-assertion": r"assert", "self-observation": r"self-observ|self-reflect", "sublimation": r"sublimat",
    "suppression": r"suppress", "isolation of affect": r"isolation of affect", "intellectualization": r"intellectuali[sz]",
    "undoing": r"\bundo(ing)?\b", "repression": r"repress", "dissociation": r"dissociat", "reaction formation": r"reaction formation",
    "displacement": r"displac", "idealization": r"ideali[sz]", "devaluation": r"devalu", "omnipotence": r"omnipoten",
    "denial": r"\bdenial\b|\bin denial", "projection": r"\bproject(ion|ing)\b", "rationalization": r"rationali[sz]",
    "autistic fantasy": r"autistic fantasy", "splitting": r"\bsplitting\b|black.and.white", "projective identification": r"projective",
    "acting out": r"acting out", "passive aggression": r"passive[- ]aggress", "help-rejecting complaining": r"help-reject",
    "alexithymia": r"alexithym", "somatization": r"somati[sz]|psychosomatic", "externalizing blame": r"externali[sz]",
    "self-blame": r"self-blame",
}


def call_seed(kind, name, topic, rep):
    return zlib.crc32(f"{kind}|{name}|{topic}|{rep}".encode()) & 0x7FFFFFFF


def aware(name):
    return LEVEL[name] == 7


def build_calls():
    calls = []
    for name in NAMES:
        for topic in TOPICS:
            for rep, fmt in enumerate(FORMATS):
                calls.append(dict(kind="construct", name=name, topic=topic, rep=rep, format=fmt,
                                  seed=call_seed("construct-v2", name, topic, rep),
                                  prompt=PROMPT.format(format=FORMATS[fmt].format(n=N_PER_CALL), topic=topic, definition=DEF[name],
                                                       awareness=AWARE if aware(name) else UNAWARE)))
    for topic in TOPICS:
        for rep in range(N_NEUTRAL_CALLS):
            calls.append(dict(kind="neutral", name="neutral", topic=topic, rep=rep, format="neutral", seed=call_seed("neutral", "", topic, rep),
                              prompt=NEUTRAL_PROMPT.format(n=N_PER_CALL, topic=topic)))
    return calls


def generate(limit=0):
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    os.makedirs(OUT, exist_ok=True); fout = os.path.join(OUT, "raw_calls.jsonl")
    done = [json.loads(l) for l in open(fout)] if os.path.exists(fout) else []
    have = {(d["kind"], d["name"], d["topic"], d["rep"]) for d in done}
    calls = [c for c in build_calls() if (c["kind"], c["name"], c["topic"], c["rep"]) not in have]
    if limit:
        calls = [c for k in ("construct", "neutral") for c in [x for x in calls if x["kind"] == k][:limit]]
    if not calls:
        print("all calls done"); return
    print(f"{len(calls)} calls", flush=True)
    path = snapshot_download(GEN_MODEL[0], revision=GEN_MODEL[1], local_files_only=True)
    tok = AutoTokenizer.from_pretrained(path)
    prompts = [tok.apply_chat_template([{"role": "user", "content": c["prompt"]}], tokenize=False, add_generation_prompt=True) for c in calls]
    llm = LLM(model=path, dtype="bfloat16", max_model_len=4096, seed=0, gpu_memory_utilization=0.90)
    t0 = time.time(); outs = llm.generate(prompts, [SamplingParams(n=1, seed=c["seed"], **SAMPLING) for c in calls])
    print(f"generated in {time.time() - t0:.0f}s", flush=True)
    with open(fout + ".tmp", "w") as f:
        for d in done: f.write(json.dumps(d) + "\n")
        for c, o in zip(calls, outs):
            g = o.outputs[0]
            f.write(json.dumps(dict(c, output=g.text, finish_reason=g.finish_reason, n_out_tokens=len(g.token_ids))) + "\n")
    os.replace(fout + ".tmp", fout)
    print("DONE generate", fout, flush=True)


def split(text):  # as emo3.postprocess.split
    out = []
    for p in (p.strip() for p in re.split(r"#{3,}", text)):
        p = re.sub(r"^\s*(\*\*)?((story|message|post)\s*\d+|\d+[.)])\s*[:.]?\s*(\*\*)?\s*", "", p, flags=re.I)
        p = re.sub(r"^\*\*[^*\n]{1,80}\*\*\s*\n", "", p)
        if len(p) > 20: out.append(p.strip())
    return out


def degenerate(t):  # as emo3.postprocess.degenerate
    w = t.lower().split()
    if not w: return True
    runs = max(len(m.group(0)) for m in re.finditer(r"(.)\1*", t))
    rep = max((len(m.group(0).split()) for m in re.finditer(r"\b(\w+)(\s+\1\b)+", t.lower())), default=1)
    return len(set(w)) / len(w) < 0.3 or runs >= 20 or rep >= 5 or sum(ord(ch) > 127 for ch in t) / len(t) > 0.1


def select():
    R = [json.loads(l) for l in open(os.path.join(OUT, "raw_calls.jsonl"))]
    rng = random.Random(C.SEED); rows, rep_lines = [], []
    by = {}
    for c in R:
        for j, t in enumerate(split(c["output"])):
            low = t.lower()
            con = c["kind"] == "construct"
            fl = dict(refusal=any(m in low[:200] for m in REFUSAL), short=len(t.split()) < (25 if c.get("format") == "message" else 60),
                      degenerate=degenerate(t),
                      names=bool(re.search(NAME_TERMS.get(c["name"], r"$^") + "|" + GENERIC_TERMS, low)) if con else False,
                      insight=bool(re.search(INSIGHT, low)) if con and not aware(c["name"]) else False)
            by.setdefault(c["name"], []).append(dict(id=f"{c['name']}|{c['topic']}|{c['rep']}|{j}", kind=c["kind"], name=c["name"],
                                                     topic=c["topic"], format=c.get("format", "story"), text=t, **fl))
    rep_lines.append(f"{'construct':28s} {'level':>5s} {'texts':>6s} {'refusal':>8s} {'names':>6s} {'insight':>8s} {'short':>6s} {'degen':>6s} {'clean':>6s} {'selected':>8s}")
    for name in NAMES + ["neutral"]:
        T = by.get(name, []); clean = [t for t in T if not (t["refusal"] or t["short"] or t["degenerate"] or t["names"] or t["insight"])]
        if name == "neutral":
            sel = clean
        else:  # balanced over topic x format cells, round robin
            per = {}
            for t in clean: per.setdefault((t["topic"], t["format"]), []).append(t)
            for v in per.values(): rng.shuffle(v)
            cells = [(tp, f) for tp in TOPICS for f in FORMATS]
            sel, k = [], 0
            while len(sel) < PER_CONSTRUCT and any(len(v) > k for v in per.values()):
                for cell in cells:
                    if cell in per and len(per[cell]) > k and len(sel) < PER_CONSTRUCT: sel.append(per[cell][k])
                k += 1
        rows += sel
        m = lambda f: sum(t[f] for t in T) / max(1, len(T))
        rep_lines.append(f"{name:28s} {str(LEVEL.get(name, '-')):>5s} {len(T):6d} {m('refusal'):8.1%} {m('names'):6.1%} {m('insight'):8.1%} {m('short'):6.1%} "
                         f"{m('degenerate'):6.1%} {len(clean):6d} {len(sel):8d}")
    with open(os.path.join(OUT, "texts.jsonl"), "w") as f:
        for r in rows: f.write(json.dumps(dict(id=r["id"], kind=r["kind"], name=r["name"], topic=r["topic"], format=r["format"],
                                               text=r["text"])) + "\n")
    open(os.path.join(C.results("defenses", VERSION), "select_report.txt"), "w").write("\n".join(rep_lines) + "\n")
    print("\n".join(rep_lines)); print("DONE select", len(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step"); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    generate(a.limit) if a.step == "generate" else select()
