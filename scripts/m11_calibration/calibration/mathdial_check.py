import json, re, sys, numpy as np, pandas as pd
rows = []
for f in [f"{sys.argv[1] if len(sys.argv) > 1 else 'mathdial/data'}/{s}.jsonl" for s in ("train", "test")]:
    for l in open(f):
        r = json.loads(l)
        ans = r["ground_truth"].strip().split("\n")[-1].strip()
        ans = re.sub(r"[^\d.]", "", ans.split()[-1]) if ans else ""
        turns = r["conversation"].split("|EOM|")
        moves = []
        for i, t in enumerate(turns):
            m = re.match(r"Teacher:\s*\((\w+)\)", t)
            if m:
                nxt = turns[i + 1] if i + 1 < len(turns) else ""
                hit = bool(ans) and re.search(rf"(?<![\d.]){re.escape(ans)}(?![\d])", nxt.split(":", 1)[-1]) is not None
                moves.append((m.group(1), hit, i + 1 < len(turns)))
        rows.append(dict(outcome=r["self-correctness"], moves=moves, n=len(moves),
                         first_telling=next((k for k, (mv, _, _) in enumerate(moves) if mv == "telling"), None)))
d = pd.DataFrame(rows)
print(len(d)); print(d.outcome.value_counts(normalize=True).round(3))
d["early_tell"] = d.first_telling.notna() & (d.first_telling <= 1)
d["any_tell"] = d.first_telling.notna()
d["solved_self"] = d.outcome == "Yes"
print(d.groupby("early_tell").solved_self.agg(["mean", "size"]).round(3))
print(d.groupby("any_tell").solved_self.agg(["mean", "size"]).round(3))
ev = pd.DataFrame([dict(move=m, hit=h) for ms in d.moves for m, h, has in ms if has])
print(ev.groupby("move").hit.agg(["mean", "size"]).round(3))
mix = pd.DataFrame([{k: sum(m == k for m, _, _ in ms) / max(len(ms), 1) for k in ["focus", "probing", "telling", "generic"]} for ms in d.moves])
print(pd.concat([mix, d.solved_self], axis=1).groupby("solved_self").mean().round(3))
