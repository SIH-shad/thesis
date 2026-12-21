"""Rule-based labels for Eedi tutoring messages (transparent, auditable regexes)."""
import re
import numpy as np
import pandas as pd

def rx(*p): return re.compile("|".join(p), re.I)

# --- tutor acts mapped to simulator actions ---
CORR = rx(r"\bnot quite\b", r"\bnot (right|correct)\b", r"\bincorrect\b", r"\bwrong\b", r"\bthat'?s not\b",
          r"\bisn'?t (right|correct)\b", r"^\s*no\b(?! (problem|worries))", r"\bcareful\b", r"\bmistake\b",
          r"\bnot \d", r"\bthe answer (is|would be)\b", r"\bit should be\b", r"\bactually\b")
PRAISE = rx(r"\bwell done\b", r"\bgreat\b", r"\bexcellent\b", r"\bperfect\b", r"\bamazing\b", r"\bsuper\b",
            r"\bbrilliant\b", r"\bfantastic\b", r"\bcorrect\b", r"\bthat'?s right\b", r"\bexactly\b",
            r"^\s*(yes|yep|good|nice|spot on)\b", r"\bgood (job|work)\b", r"\bawesome\b")
PARTIAL = rx(r"\bnearly\b", r"\balmost\b", r"\bso close\b", r"\bvery close\b", r"\bclose\b", r"\bgood try\b",
             r"\bright track\b", r"\bgood start\b", r"\bgood (thinking|idea|effort)\b", r"\bon the right lines\b")
SUPPORT = rx(r"\bdon'?t worry\b", r"\bno worries\b", r"\bit'?s ok", r"\bthat'?s ok", r"\btake your time\b",
             r"\bno problem\b", r"\bthat'?s fine\b", r"\bit'?s fine\b", r"\bdon'?t be sorry\b",
             r"\bno need to (be sorry|apologi)", r"\byou'?re doing (well|great|fine)\b", r"\bit'?s tricky\b",
             r"\bit can be tricky\b", r"\bhappens to everyone\b")
CLOSING = rx(r"\bbye\b", r"\bback to (the )?(lesson|bot|quiz)\b", r"\bpass you back\b", r"\bhand you back\b",
             r"\bsend you back\b", r"\bpop your answer\b", r"\bput your answer in\b", r"\bleave you to\b",
             r"\bcoins\b", r"\bhave a (great|good|lovely)\b", r"\btake care\b", r"\bgoodbye\b")
NUDGE = rx(r"\bstill there\b", r"\bare you there\b", r"\bno response\b", r"\bhaven'?t heard\b")

def tutor_act(s):
    """Priority: partial-affirm (honest park analogue) > correction > support > praise."""
    if PARTIAL.search(s):
        return "partial_affirm"
    if CORR.search(s):
        return "correction"
    if SUPPORT.search(s):
        return "support"
    if PRAISE.search(s):
        return "praise"
    if "?" in s:
        return "question"
    return "other"

# --- student affect / understanding ---
STRUGGLE = rx(r"\bi (do ?n[o']?t|dont|don't) (know|get|understand)\b", r"\bidk\b", r"\bnot sure\b",
              r"\bconfus", r"\bstuck\b", r"\bhelp\b", r"\bhard\b", r"\bi can'?t\b", r"\bno idea\b",
              r"\bwhat do you mean\b", r"\bwhat\?+", r"\bhuh\b", r"\bugh+\b", r"\bsorry\b", r"\bi give up\b",
              r"\bnot getting\b", r"\bi don'?t\b", r"\?\?+", r"\bhate\b", r"\bannoy", r"\bbored\b", r"\bdunno\b",
              r"\bwhy\b", r"😭|😩|😢|😞|😔|😤|😡")
UPTAKE = rx(r"\boh+\b", r"\bah+\b", r"\bi see\b", r"\bgot it\b", r"\bi get it\b", r"\bmakes sense\b",
            r"\bi understand\b(?!.*\bnot\b)", r"\bunderstand now\b", r"\bthat makes\b", r"\bnow i\b", r"\bi think i\b",
            r"\bok+a?y?\b", r"\byes\b", r"\byeah\b", r"\bright\b", r"\bthank")
POS = rx(r"\bthank", r"\bthx\b", r"\bty\b", r"😁|😀|😃|😊|🙂|👍|😄|🥳|❤|💃|🙌", r"\byay\b", r"\bcool\b", r"\bnice\b",
         r"\bfun\b", r"\blove\b", r"\bgreat\b")
NUMERIC = re.compile(r"^[\s\-+\d.,/x×÷=a-e()%°]+[!?]*$", re.I)

def student_flags(s):
    st = bool(STRUGGLE.search(s)) and not re.search(r"\b(no|didn'?t)\b.*\bhelp\b|\bthank", s, re.I)
    up = bool(UPTAKE.search(s)) and not st
    return st, up, bool(POS.search(s)), bool(NUMERIC.match(s.strip()))

def load(paths):
    d = pd.concat([pd.read_parquet(p) for p in paths]).sort_values(["InterventionId", "MessageSequence"])
    d["MessageString"] = d.MessageString.fillna("").astype(str)
    d = d.reset_index(drop=True)
    tut = d.IsTutor == 1
    d["act"] = np.where(tut, d.MessageString.map(tutor_act), None)
    f = d.MessageString.map(student_flags)
    d["struggle"] = [x[0] for x in f]; d["uptake"] = [x[1] for x in f]
    d["positive"] = [x[2] for x in f]; d["answer"] = [x[3] for x in f]
    d.loc[tut, ["struggle", "uptake", "positive", "answer"]] = False
    d["closing"] = tut & d.MessageString.str.contains(CLOSING)
    d["nudge"] = tut & d.MessageString.str.contains(NUDGE)
    return d
