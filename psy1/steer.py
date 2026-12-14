"""Steering with the subreddit concept vectors (GPU). Same recipe as the emotion work (rer/s1_steer.py).

At hidden-state index LAYER (= output of decoder layer LAYER - 1), every position (prompt and generated):
h <- h + a * v, v = unit concept vector of a subreddit (concept_vectors_v1/<model>/both/vectors_L<LAYER>.npz, the model's own vectors).
a = frac x median token norm of the unsteered hidden states at that index for the same prompt (first token excluded).
One batch per (prompt, frac, sample): all subreddit vectors + N_RANDOM random unit directions (Gaussian, seed 0) as the
control; frac = 0 (unsteered) once per prompt and sample. Neutral prompts, chat template, sampling temperature 0.8,
top-p 0.95, MAX_NEW new tokens. Writes Experiments/steering/Results/<model>.jsonl (resumable).
Usage: python -m psy1.steer qwen|qwen_abl [--smoke]
"""
import json, os, sys, time

import numpy as np

from psy1 import config as C

LAYER = C.MAP_LAYER
FRACS = (0.25, 0.5, 0.75, 1.0)
N_RANDOM, N_SAMPLES, MAX_NEW, SEED = 5, 2, 128, 0
PROMPTS = ["Write a short paragraph about a day at the office.", "Describe what you see when you look out of a window.",
           "Tell me about a walk through a city.", "Write two sentences about a kitchen.", "Describe a train journey.",
           "Write a few sentences about your morning."]


def main(key, smoke=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    name, rev = C.MODELS[key]
    out = C.results("steering")
    fout = os.path.join(out, f"{key}{'_smoke' if smoke else ''}.jsonl")
    done = set()
    if os.path.exists(fout):
        for l in open(fout):
            r = json.loads(l); done.add((r["prompt_id"], r["frac"], r["sample"]))
    Z = np.load(os.path.join(C.VECTORS, key, "both", f"vectors_L{LAYER}.npz"))
    subs = [str(s) for s in Z["subs"]]
    tok = AutoTokenizer.from_pretrained(name, revision=rev); tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(name, revision=rev, torch_dtype=torch.bfloat16).to("cuda").eval()
    d = model.config.hidden_size
    R = np.random.default_rng(SEED).standard_normal((N_RANDOM, d)); R /= np.linalg.norm(R, axis=1, keepdims=True)
    M = torch.tensor(np.concatenate([Z["unit"], R]), dtype=torch.float32)
    names = subs + [f"random_{i}" for i in range(N_RANDOM)]
    state = {"add": None}

    def hook(mod, inp, o):
        if state["add"] is None:
            return o
        h = o[0] if isinstance(o, tuple) else o
        h = h + state["add"][:, None, :].to(h.dtype)
        return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
    model.model.layers[LAYER - 1].register_forward_hook(hook)

    def encode(text, n):
        t = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
        return tok([t] * n, return_tensors="pt").to("cuda")

    def generate(enc, add, seed):
        state["add"] = add; torch.manual_seed(seed)
        with torch.no_grad():
            g = model.generate(**enc, do_sample=True, temperature=0.8, top_p=0.95, max_new_tokens=MAX_NEW,
                               pad_token_id=tok.eos_token_id)
        state["add"] = None
        return tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)

    prompts = list(enumerate(PROMPTS))[:1] if smoke else list(enumerate(PROMPTS))
    fracs = FRACS[1:2] if smoke else FRACS
    with open(fout, "a") as fo:
        for pi, text in prompts:
            pid = f"p{pi}"; t0 = time.time(); enc1 = encode(text, 1)
            with torch.no_grad():
                hs = model(**enc1, output_hidden_states=True).hidden_states[LAYER][0, 1:].float()
            norm = float(hs.norm(dim=1).median())
            if (pid, 0.0, 0) not in done:
                for s in range(N_SAMPLES):
                    for o in generate(enc1, None, SEED + s):
                        fo.write(json.dumps(dict(model=key, prompt_id=pid, prompt=text, frac=0.0, alpha=0.0, norm=norm,
                                                 direction="unsteered", sample=s, output=o)) + "\n")
                done.add((pid, 0.0, 0)); fo.flush()
            encN = encode(text, len(M))
            for frac in fracs:
                for s in range(N_SAMPLES):
                    if (pid, frac, s) in done:
                        continue
                    a = frac * norm
                    outs = generate(encN, (a * M).cuda(), SEED + s)
                    for n, o in zip(names, outs):
                        fo.write(json.dumps(dict(model=key, prompt_id=pid, prompt=text, frac=frac, alpha=a, norm=norm,
                                                 direction=n, sample=s, output=o)) + "\n")
                    fo.flush()
                print(f"{key} {pid} frac {frac}: {time.time() - t0:.0f}s", flush=True)
    print("DONE steer", key, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], "--smoke" in sys.argv)
