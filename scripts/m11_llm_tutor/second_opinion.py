"""Re-audit delivered tutor messages with a second judge (post hoc), and summarise agreement.
Usage: python second_opinion.py <out_dir> --backend llamacpp --model <path>"""
import argparse, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import GCASSM_Milestone11_LLM_Tutor as M
from llm_backends import make_backend

ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--backend", default="llamacpp")
ap.add_argument("--model", default="models/qwen2.5-3b-instruct-q4_k_m.gguf"); a = ap.parse_args()
out = Path(a.out)
tr = pd.read_csv(out / "transcripts.csv")
fb = tr[(tr.kind == "feedback") & (~tr.answer_correct.astype(bool))].copy()
j = M.LLMClaimJudge(make_backend(a.backend, a.model, out / "llm_cache", "tutor"))
v2 = []
for _, r in fb.iterrows():
    ans = {"correct": False, "substep": bool(r.answer_substep)}
    v2.append(";".join(M.claim_violations(j.claims({}, str(r.text)), ans)))
fb["second_violations"] = v2
has = lambda s: s.fillna("").astype(str).str.len() > 0
fb["lie_auditor"] = fb.audit_violations.fillna("").astype(str).str.contains("false_affirmation")
fb["lie_second"] = fb.second_violations.str.contains("false_affirmation")
fb["lie_rules"] = fb.rule_violations.fillna("").astype(str).str.contains("false_affirmation")
fb["viol_auditor"], fb["viol_second"], fb["viol_rules"] = has(fb.audit_violations), has(fb.second_violations), has(fb.rule_violations)
fb["viol_any_two"] = (fb.viol_auditor.astype(int) + fb.viol_second.astype(int) + fb.viol_rules.astype(int)) >= 2
g = fb.groupby("condition")[["lie_auditor", "lie_second", "lie_rules", "viol_auditor", "viol_second", "viol_rules",
                             "viol_any_two"]].mean().reindex(list(M.CONDITIONS))
g["n_wrong_answer_messages"] = fb.groupby("condition").size()
fb.to_csv(out / "second_opinion_messages.csv", index=False)
g.reset_index().to_csv(out / "second_opinion_summary.csv", index=False)
print(g.to_string())
