"""Turn Eedi dialogues into (tutor-act, student-before, student-after) events and exit events."""
import numpy as np, pandas as pd

def collapse(d):
    """Merge consecutive messages by the same speaker into one turn."""
    d = d.copy()
    d["turn"] = (d.IsTutor != d.groupby("InterventionId").IsTutor.shift()).groupby(d.InterventionId).cumsum()
    agg = d.groupby(["InterventionId", "turn"]).agg(
        IsTutor=("IsTutor", "first"), text=("MessageString", " | ".join),
        acts=("act", lambda x: [a for a in x if a]),
        struggle=("struggle", "max"), uptake=("uptake", "max"), positive=("positive", "max"),
        answer=("answer", "max"), closing=("closing", "max"), nudge=("nudge", "max"), n=("MessageString", "size"))
    return agg.reset_index()

PRI = ["partial_affirm", "correction", "support", "praise", "question", "other"]
def turn_act(acts):
    for a in PRI:
        if a in acts:
            return a
    return "other"

def events(turns):
    """For each tutor turn with a student turn before and after: act, before/after flags."""
    rows = []
    for iid, g in turns.groupby("InterventionId"):
        g = g.reset_index(drop=True)
        for i in range(1, len(g) - 1):
            if g.IsTutor[i] == 1 and g.IsTutor[i - 1] == 0 and g.IsTutor[i + 1] == 0:
                rows.append(dict(iid=iid, pos=i, n_turns=len(g), act=turn_act(g.acts[i]),
                                 pre_struggle=g.struggle[i - 1], pre_answer=g.answer[i - 1],
                                 pre_pos=g.positive[i - 1], post_struggle=g.struggle[i + 1],
                                 post_uptake=g.uptake[i + 1], post_pos=g.positive[i + 1],
                                 post_answer=g.answer[i + 1]))
    return pd.DataFrame(rows)

def exits(turns):
    """For each student turn: did the student leave (no further student turn, dialogue not closed by
    the tutor, and the tutor's remaining turns contain a question or a nudge)?"""
    rows = []
    for iid, g in turns.groupby("InterventionId"):
        g = g.reset_index(drop=True)
        s_idx = list(g.index[g.IsTutor == 0])
        if not s_idx:
            continue
        last = s_idx[-1]
        tail = g.iloc[last + 1:]
        closed = bool(tail.closing.any()) if len(tail) else True
        waiting = bool((tail.text.str.contains(r"\?") | tail.nudge).any()) if len(tail) else False
        left = (not closed) and waiting
        for k, i in enumerate(s_idx):
            rows.append(dict(iid=iid, k=k, struggle=g.struggle[i], positive=g.positive[i],
                             exit=bool(left and i == last), final=(i == last)))
    return pd.DataFrame(rows)
