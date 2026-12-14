"""Step 2: residual-stream state per text (mean over tokens START_TOKEN..end, plain text, no chat template).

Saves Datasets/Preprocessed/qwen_states_v1/states_<model>_h.npy [N, len(SAVE_LAYERS), d] fp16 (row order = posts.jsonl) and
states_<model>.npz (ids, kind, subreddit, n_tokens, layers, model info). Usage: python -m psy1.extract qwen|qwen_abl|qwen_vl [--in texts.jsonl --tag name --start k]
  --in/--tag: another text file (rows with "id", "text"), states saved as states_<tag>_<model>(_h.npy|.npz);
  --start: first token position averaged (default config.START_TOKEN; texts shorter than that use all their tokens)
"""
import json, os, sys, time

import numpy as np

from psy1 import config as C


def main(key, inp=None, tag=None, start=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    name, rev = C.MODELS[key]
    R = [json.loads(l) for l in open(inp or os.path.join(C.DATA, "posts.jsonl"))]
    stem = f"states_{tag}_{key}" if tag else f"states_{key}"
    start = C.START_TOKEN if start is None else start
    texts = [r["text"] for r in R]
    tok = AutoTokenizer.from_pretrained(name, revision=rev); tok.padding_side = "right"
    if key == "qwen_vl":   # text only through the VL model, as in emo3 (its language model is what the 171 vectors read)
        from transformers import Qwen2_5_VLForConditionalGeneration
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(name, revision=rev, torch_dtype=torch.bfloat16).to("cuda").eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(name, revision=rev, torch_dtype=torch.bfloat16).to("cuda").eval()
    cfg = getattr(model.config, "text_config", None) or model.config
    os.makedirs(C.STATES, exist_ok=True); hpath = os.path.join(C.STATES, f"{stem}_h.npy")
    H = np.lib.format.open_memmap(hpath, "w+", np.float16, (len(R), len(C.SAVE_LAYERS), cfg.hidden_size))
    ntok = np.zeros(len(R), int); lay = list(C.SAVE_LAYERS)
    order = np.argsort([-len(t) for t in texts]); t0 = time.time()   # longest first: OOM shows up at once
    with torch.no_grad():
        for b in range(0, len(R), C.BATCH):
            ix = np.sort(order[b:b + C.BATCH])
            enc = tok([texts[i] for i in ix], return_tensors="pt", padding=True, truncation=True, max_length=C.MAXLEN,
                      add_special_tokens=False).to("cuda")
            hs = model(**enc, output_hidden_states=True).hidden_states
            m = enc.attention_mask.clone(); m[:, :start] = 0
            short = m.sum(1) == 0; m[short] = enc.attention_mask[short]      # shorter than `start`: use all tokens
            m = m.float()[..., None]
            H[ix] = torch.stack([(hs[l].float() * m).sum(1) / m.sum(1) for l in lay], 1).half().cpu().numpy()
            ntok[ix] = enc.attention_mask.sum(1).cpu().numpy()
            if b // C.BATCH % 200 == 0:
                print(f"{b + len(ix)}/{len(R)} | {time.time() - t0:.0f}s", flush=True)
    H.flush(); del H
    np.savez(os.path.join(C.STATES, f"{stem}.npz"), ids=np.array([r["id"] for r in R]), kind=np.array([r.get("kind", "") for r in R]),
             subreddit=np.array([r.get("subreddit", "") for r in R]), n_tokens=ntok, layers=np.array(lay),
             model=name, revision=rev, start_token=start, maxlen=C.MAXLEN, chat_template=False)
    print("DONE extract", key, len(R), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("key"); ap.add_argument("--in", dest="inp"); ap.add_argument("--tag")
    ap.add_argument("--start", type=int); a = ap.parse_args()
    main(a.key, a.inp, a.tag, a.start)
