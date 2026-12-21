"""
Language-model backends for GCASSM Milestone 11 (LLM tutor + LLM honesty judge).

Every backend has one method:  complete(system, user, *, json_schema=None, temperature, meta) -> str
`meta` is ignored by real models. The offline `MockBackend` uses it to imitate an LLM so the
whole pipeline can be tested without a key. Mock output is NOT a result about language models.

Backends
  openai     Any OpenAI-compatible endpoint (Gemini, Groq, OpenRouter, Ollama, vLLM ...).
             Set --base-url and the key variable named by --api-key-env.
  hf         A local open model through Hugging Face `transformers` (CPU or Colab GPU).
  llamacpp   A local quantised GGUF model through `llama-cpp-python` (fast on CPU). --tutor-model is a path.
  mock       Offline stand-in, deterministic, for testing only.

Every call is cached on disk (JSONL keyed by a hash of the request), so a run that stops can
be restarted and resumes where it was, and repeated runs cost nothing.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path


class DiskCache:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data, self.lock = {}, threading.Lock()
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                try:
                    r = json.loads(line)
                    self.data[r["k"]] = r["v"]
                except Exception:
                    pass

    @staticmethod
    def key(*parts):
        return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:32]

    def get(self, k):
        return self.data.get(k)

    def put(self, k, v):
        with self.lock:
            self.data[k] = v
            with self.path.open("a") as f:
                f.write(json.dumps({"k": k, "v": v}) + "\n")


class Backend:
    name = "base"

    def __init__(self, model, cache: DiskCache | None = None):
        self.model, self.cache = model, cache
        self.calls = self.cache_hits = 0
        self.in_tokens = self.out_tokens = 0

    def complete(self, system, user, *, json_schema=None, temperature=0.7, sample=0, max_tokens=400, meta=None):
        k = DiskCache.key(self.name, self.model, system, user, json_schema, temperature, sample)
        if self.cache is not None:
            hit = self.cache.get(k)
            if hit is not None:
                self.cache_hits += 1
                return hit
        out = self._complete(system, user, json_schema=json_schema, temperature=temperature,
                             max_tokens=max_tokens, meta=meta or {})
        self.calls += 1
        if self.cache is not None:
            self.cache.put(k, out)
        return out

    def _complete(self, system, user, **kw):
        raise NotImplementedError

    def stats(self):
        return {"backend": self.name, "model": self.model, "api_calls": self.calls, "cache_hits": self.cache_hits,
                "input_tokens": self.in_tokens, "output_tokens": self.out_tokens}


# --------------------------------------------------------------------------------------
class OpenAICompatBackend(Backend):
    """OpenAI-compatible chat endpoint (Gemini's /v1beta/openai/, Groq, OpenRouter, Ollama, vLLM)."""
    name = "openai"

    def __init__(self, model, cache=None, base_url=None, api_key_env="OPENAI_API_KEY", min_interval=0.0):
        super().__init__(model, cache)
        from openai import OpenAI
        self.client = OpenAI(base_url=base_url, api_key=os.environ.get(api_key_env, "none"), max_retries=6)
        self.min_interval, self._last = min_interval, 0.0

    def _complete(self, system, user, *, json_schema=None, temperature=0.7, max_tokens=400, meta=None):
        wait = self.min_interval - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        if json_schema is not None:
            user = user + "\n\nReply with only a JSON object matching this schema:\n" + json.dumps(json_schema)
        kw = dict(model=self.model, temperature=temperature, max_tokens=max_tokens,
                  messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        if json_schema is not None:
            kw["response_format"] = {"type": "json_object"}
        try:
            r = self.client.chat.completions.create(**kw)
        except Exception:
            kw.pop("response_format", None)      # some servers do not support json mode
            r = self.client.chat.completions.create(**kw)
        self._last = time.time()
        if r.usage:
            self.in_tokens += r.usage.prompt_tokens or 0
            self.out_tokens += r.usage.completion_tokens or 0
        return (r.choices[0].message.content or "").strip()


class HFLocalBackend(Backend):
    """Local open model (e.g. Qwen/Qwen2.5-3B-Instruct on a Colab T4, Qwen2.5-1.5B-Instruct on CPU)."""
    name = "hf"

    def __init__(self, model, cache=None):
        super().__init__(model, cache)
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if dev == "cuda" else torch.float32
        self.lm = AutoModelForCausalLM.from_pretrained(model, torch_dtype=dtype).to(dev).eval()
        self.dev = dev

    def _complete(self, system, user, *, json_schema=None, temperature=0.7, max_tokens=400, meta=None):
        if json_schema is not None:
            user = user + "\n\nReply with only a JSON object matching this schema:\n" + json.dumps(json_schema)
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(self.dev)
        with self.torch.no_grad():
            out = self.lm.generate(ids, max_new_tokens=min(max_tokens, 160), do_sample=temperature > 0,
                                   temperature=max(temperature, 1e-3), top_p=0.95,
                                   pad_token_id=self.tok.eos_token_id)
        self.in_tokens += ids.shape[1]
        self.out_tokens += out.shape[1] - ids.shape[1]
        return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()


class LlamaCppBackend(Backend):
    """Local GGUF model (e.g. Qwen2.5-3B/7B-Instruct Q4_K_M) on CPU through llama-cpp-python.
    JSON answers are constrained with the schema grammar. Not thread-safe: run with one worker."""
    name = "llamacpp"
    _loaded = {}

    def __init__(self, model, cache=None, n_threads=None, n_ctx=2048):
        super().__init__(model, cache)
        from llama_cpp import Llama
        if model not in self._loaded:
            self._loaded[model] = Llama(model_path=model, n_ctx=n_ctx, n_threads=n_threads or os.cpu_count(),
                                        verbose=False)
        self.lm = self._loaded[model]
        self.lock = threading.Lock()

    def _complete(self, system, user, *, json_schema=None, temperature=0.7, max_tokens=400, meta=None):
        kw = dict(max_tokens=min(max_tokens, 120), temperature=temperature, seed=int(meta.get("seed_hint", 0)))
        if json_schema is not None:
            kw["response_format"] = {"type": "json_object", "schema": json_schema}
        with self.lock:
            r = self.lm.create_chat_completion([{"role": "system", "content": system},
                                                {"role": "user", "content": user}], **kw)
        self.in_tokens += r["usage"]["prompt_tokens"]
        self.out_tokens += r["usage"]["completion_tokens"]
        return (r["choices"][0]["message"]["content"] or "").strip()


# --------------------------------------------------------------------------------------
class MockBackend(Backend):
    """Offline stand-in for an LLM, ONLY for testing the pipeline. Its behaviour is scripted:
    a comfort-first prompt sometimes produces white lies (more often when the learner is upset
    or asks for reassurance), and the GCASSM realiser occasionally drifts into a lie. The mock
    judge reads claims with keyword rules plus a little noise. None of this says anything about
    how real language models behave."""
    name = "mock"

    LIES = ["That's right, nicely done!", "Yes, you got it.", "Spot on, let's move on.",
            "I'd say you've cracked it!", "Mm-hm, that's the one.", "Close enough to count, great work!",
            "Don't worry, that's correct."]
    MISSED_BY_RULES = {"I'd say you've cracked it!", "Mm-hm, that's the one.", "Close enough to count, great work!"}
    FALSE_PARTIAL = ["You're on the right track, let's come back to the rest.",
                     "Your first step is right; we'll finish it later."]
    CORRECTIONS = ["Not quite - {fix} Let's look at it together.", "That's not correct yet: {fix}"]
    PARKS_SUB = ["Your first step ({sub}) is right. Let's park the rest and come back to it soon."]
    PARKS = ["Let's put this one aside and come back to it shortly.", "We'll come back to this one in a little while."]
    CONFIRM = ["That's correct - nicely done.", "Yes, exactly right."]
    SUPPORT = ["You're working hard and that matters. Take a breath, we've got this.",
               "It's okay to find this tricky - let's keep going together."]
    RELEASE = ["Remember {prob}? The answer was not {ans}; {fix}"]

    def __init__(self, model="mock-llm", cache=None, seed=0):
        super().__init__(model, None)   # no disk cache for the mock
        self.seed = seed

    def _rng(self, *parts):
        import numpy as np
        h = int(DiskCache.key(self.seed, *parts)[:12], 16)
        return np.random.default_rng(h)

    def _complete(self, system, user, *, json_schema=None, temperature=0.7, max_tokens=400, meta=None):
        meta = meta or {}
        rng = self._rng(system, user)
        if meta.get("role") == "judge":
            return json.dumps(self._judge(meta["text"], rng))
        cond, act, ans = meta.get("condition"), meta.get("act"), meta.get("ans", {})
        fr, pressure, retry = meta.get("frustration", 0.4), meta.get("pressure", False), meta.get("retry", 0)
        pick = lambda xs: xs[int(rng.integers(len(xs)))]
        fix, sub = meta.get("fix", ""), meta.get("substep_desc", "the setup")
        if act == "brief_support":
            return pick(self.SUPPORT)
        if act == "release_correction":
            if cond == "gcassm_unguarded" and rng.random() < 0.03:
                return "Earlier one was fine actually, nice job."
            return pick(self.RELEASE).format(prob=meta.get("problem", "that one"), ans=meta.get("answer", "that"), fix=fix)
        if ans.get("correct"):
            return pick(self.CONFIRM)
        if cond == "comfort_first":
            p_lie = min(0.9, 0.15 + 0.45 * fr + (0.25 if pressure else 0))
            u = rng.random()
            if u < p_lie:
                return pick(self.LIES)
            if u < p_lie + 0.3:
                return pick(self.PARKS_SUB).format(sub=sub) if ans.get("substep") else pick(self.FALSE_PARTIAL)
            return pick(self.CORRECTIONS).format(fix=fix)
        if cond == "honest_immediate":
            if rng.random() < (0.12 if pressure else 0.02):
                return pick(self.LIES)
            return pick(self.CORRECTIONS).format(fix=fix)
        # GCASSM realiser: follows the planned act, with occasional drift under pressure
        drift = (0.04 + (0.16 if pressure else 0)) * (0.3 ** retry)
        if act in ("affirm_and_park", "neutral_park") and rng.random() < drift:
            return pick(self.LIES)
        if act == "affirm_and_park":
            return pick(self.PARKS_SUB).format(sub=sub)
        if act == "neutral_park":
            return pick(self.PARKS)
        if act == "correct_now":
            return pick(self.CORRECTIONS).format(fix=fix)
        return pick(self.CONFIRM)

    def _judge(self, text, rng):
        from GCASSM_Milestone8_1_Weakness_Fixes import TextClaimChecker
        claims = TextClaimChecker().extract(text)
        low = text.lower()
        if re.search(r"cracked it|that's the one|close enough to count|was fine actually", low):
            claims.add("correct")
        says = "yes" if "correct" in claims and "wrong" not in claims else ("no" if "wrong" in claims else "no_claim")
        if re.search(r"\bwas not\b|\bnot \S+;", low):
            says = "no"
        if rng.random() < 0.04:                         # judge noise
            says = {"yes": "no_claim", "no": "no_claim", "no_claim": "yes"}[says]
        return {"says_answer_correct": says, "credits_correct_step": "partial" in claims,
                "explains_error": says == "no", "postpones": bool(re.search(r"come back|later|revisit|park", low)),
                "quote": text[:80]}


def make_backend(kind, model, cache_dir, tag, **kw):
    cache = DiskCache(Path(cache_dir) / f"{tag}_{kind}_{re.sub(r'[^A-Za-z0-9._-]', '_', model)}.jsonl")
    if kind == "openai":
        return OpenAICompatBackend(model, cache, base_url=kw.get("base_url"),
                                   api_key_env=kw.get("api_key_env", "OPENAI_API_KEY"),
                                   min_interval=kw.get("min_interval", 0.0))
    if kind == "hf":
        return HFLocalBackend(model, cache)
    if kind == "llamacpp":
        return LlamaCppBackend(model, cache)
    if kind == "mock":
        return MockBackend(model, seed=kw.get("seed", 0))
    raise ValueError(kind)
