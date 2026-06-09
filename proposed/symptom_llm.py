# -*- coding: utf-8 -*-
"""
증상-유도 LLM (provider 교체 가능) → 8축 symptom evidence (§10.2).

지원 provider: gemini | ollama | groq
캐시 키에 provider+model 포함 → 나중에 Gemini만 바꿔 재생성 가능.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from proposed.symptom_axes import SYMPTOM_AXIS_NAMES, SymptomConfig, lexicon_symptom_evidence
from proposed.text_embeddings import participant_text_for_pid

PROVIDERS = ("gemini", "ollama", "groq")
DEFAULT_MODEL_BY_PROVIDER = {
    "gemini": "gemini-2.5-flash",
    "ollama": "llama3.2:3b",
    "groq": "llama-3.1-8b-instant",
}


@dataclass(frozen=True)
class LlmSymptomConfig:
    provider: str = "gemini"
    model: str = ""
    max_chars: int = 12000
    max_retries: int = 12
    sleep_base: float = 5.0
    temperature: float = 0.1
    fallback_lexicon: bool = True
    ollama_base_url: str = "http://127.0.0.1:11434"

    def resolved_model(self) -> str:
        if self.model:
            return self.model
        return DEFAULT_MODEL_BY_PROVIDER.get(self.provider, "gemini-2.0-flash")

    def cache_slug(self) -> str:
        safe = re.sub(r"[^a-zA-Z0-9._-]", "_", self.resolved_model())
        return f"{self.provider}__{safe}"


def _prompt(text: str, max_chars: int) -> str:
    axes = ", ".join(SYMPTOM_AXIS_NAMES)
    return f"""You are a clinical NLP assistant. Read the interview transcript (participant speech only).
Estimate evidence strength (0.0 = no evidence, 1.0 = strong evidence) for each depression symptom axis.

Axes: {axes}

Return ONLY valid JSON object with exactly these keys, each value a float in [0,1]:
{{"anhedonia":0.0,"low_mood":0.0,"fatigue":0.0,"sleep":0.0,"appetite":0.0,"worthlessness":0.0,"concentration":0.0,"psychomotor":0.0}}

Transcript:
{text[:max_chars]}
"""


def _parse_json_scores(raw: str, num_axes: int) -> np.ndarray:
    raw = raw.strip()
    m = re.search(r"\{[^{}]+\}", raw, flags=re.DOTALL)
    if not m:
        raise ValueError("no JSON object in LLM response")
    obj = json.loads(m.group(0))
    out = np.zeros((num_axes,), dtype=np.float32)
    for i, name in enumerate(SYMPTOM_AXIS_NAMES[:num_axes]):
        v = float(obj.get(name, 0.0))
        out[i] = float(np.clip(v, 0.0, 1.0))
    return out


def _quota_exhausted(err: Exception) -> bool:
    msg = str(err)
    return "429" in msg or "RESOURCE_EXHAUSTED" in msg or "quota" in msg.lower()


def _gemini_daily_quota_hit(err: Exception) -> bool:
    """무료 티어 모델당 일일 요청 한도(예: 20/일) 소진."""
    s = str(err)
    return "GenerateRequestsPerDay" in s or ("PerDay" in s and "FreeTier" in s)


def _retry_delay_seconds_gemini(err: Exception) -> float | None:
    m = re.search(r"retry in ([0-9.]+)s", str(err), flags=re.I)
    if m:
        return float(m.group(1))
    return None


def _http_json_post(url: str, payload: dict, headers: dict | None = None, timeout: int = 120) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _call_gemini(text: str, cfg: LlmSymptomConfig, api_key: str | None) -> np.ndarray:
    from google import genai
    from google.genai import types

    key = (api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    if not key:
        raise RuntimeError("GEMINI_API_KEY 없음")
    client = genai.Client(api_key=key)
    prompt = _prompt(text, cfg.max_chars)
    last_err: Exception | None = None
    for attempt in range(cfg.max_retries):
        try:
            resp = client.models.generate_content(
                model=cfg.resolved_model(),
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=cfg.temperature,
                    response_mime_type="application/json",
                ),
            )
            return _parse_json_scores((resp.text or "").strip(), len(SYMPTOM_AXIS_NAMES))
        except Exception as e:
            last_err = e
            if _gemini_daily_quota_hit(e):
                raise RuntimeError(
                    "Gemini 무료 티어 일일 호출 한도 도달(모델당 약 20회). "
                    "Google AI Studio에서 결제/할당량을 늘리거나, "
                    "`python proposed/prefill_gemini_symptom_cache.py`로 며칠에 나눠 캐시를 채운 뒤 학습하세요."
                ) from e
            delay = cfg.sleep_base * (attempt + 1)
            rd = _retry_delay_seconds_gemini(e)
            if rd is not None:
                delay = max(delay, rd + 2.0)
            if "503" in str(e) or "UNAVAILABLE" in str(e):
                delay = max(delay, 20.0 * (attempt + 1))
            time.sleep(delay)
    raise RuntimeError(f"Gemini failed: {last_err}")


def _call_ollama(text: str, cfg: LlmSymptomConfig) -> np.ndarray:
    url = f"{cfg.ollama_base_url.rstrip('/')}/api/generate"
    payload = {
        "model": cfg.resolved_model(),
        "prompt": _prompt(text, cfg.max_chars),
        "stream": False,
        "format": "json",
        "options": {"temperature": cfg.temperature},
    }
    last_err: Exception | None = None
    for attempt in range(cfg.max_retries):
        try:
            obj = _http_json_post(url, payload, timeout=180)
            raw = str(obj.get("response", "")).strip()
            return _parse_json_scores(raw, len(SYMPTOM_AXIS_NAMES))
        except Exception as e:
            last_err = e
            time.sleep(cfg.sleep_base * (attempt + 1))
    raise RuntimeError(f"Ollama failed: {last_err}")


def _call_groq(text: str, cfg: LlmSymptomConfig) -> np.ndarray:
    key = (os.environ.get("GROQ_API_KEY") or "").strip()
    if not key:
        raise RuntimeError("GROQ_API_KEY 없음 (https://console.groq.com 무료 키)")
    url = "https://api.groq.com/openai/v1/chat/completions"
    payload = {
        "model": cfg.resolved_model(),
        "temperature": cfg.temperature,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": "Return only valid JSON."},
            {"role": "user", "content": _prompt(text, cfg.max_chars)},
        ],
    }
    last_err: Exception | None = None
    for attempt in range(cfg.max_retries):
        try:
            obj = _http_json_post(url, payload, headers={"Authorization": f"Bearer {key}"}, timeout=120)
            raw = obj["choices"][0]["message"]["content"]
            return _parse_json_scores(str(raw).strip(), len(SYMPTOM_AXIS_NAMES))
        except Exception as e:
            last_err = e
            time.sleep(cfg.sleep_base * (attempt + 1))
    raise RuntimeError(f"Groq failed: {last_err}")


def _get_caller(cfg: LlmSymptomConfig) -> Callable[[str, LlmSymptomConfig, str | None], np.ndarray]:
    p = cfg.provider.lower()
    if p == "gemini":
        return lambda t, c, k: _call_gemini(t, c, k)
    if p == "ollama":
        return lambda t, c, k: _call_ollama(t, c)
    if p == "groq":
        return lambda t, c, k: _call_groq(t, c)
    raise ValueError(f"Unknown provider: {cfg.provider}. Use one of {PROVIDERS}")


def _pid_cache_path(cache_dir: Path, pid: int, slug: str) -> Path:
    return cache_dir / "llm_pid" / f"{pid}_{slug}.json"


def _load_pid_cache(path: Path, *, accept_fallback: bool = True) -> np.ndarray | None:
    if not path.exists():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        if not accept_fallback and obj.get("source") == "lexicon_fallback":
            return None
        vec = np.array([float(obj[name]) for name in SYMPTOM_AXIS_NAMES], dtype=np.float32)
        return np.clip(vec, 0.0, 1.0)
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None


def _save_pid_cache(path: Path, pid: int, vec: np.ndarray, cfg: LlmSymptomConfig, source: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {name: float(vec[i]) for i, name in enumerate(SYMPTOM_AXIS_NAMES)}
    payload.update(
        {
            "pid": int(pid),
            "provider": cfg.provider,
            "model": cfg.resolved_model(),
            "source": source,
        }
    )
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _cache_paths(cache_dir: Path, pids: list[int], cfg: LlmSymptomConfig) -> tuple[Path, Path]:
    h = hashlib.sha1()
    h.update(",".join(map(str, sorted(set(pids)))).encode())
    h.update(cfg.cache_slug().encode())
    h.update(str(cfg.fallback_lexicon).encode())
    key = h.hexdigest()[:16]
    return cache_dir / f"pid_symptom_llm_{key}.npy", cache_dir / f"pid_symptom_llm_{key}.json"


def build_pid_llm_symptom_vectors(
    pids: list[int],
    *,
    daic_root: Path,
    cache_dir: Path,
    cfg: LlmSymptomConfig | None = None,
    api_key: str | None = None,
    quiet: bool = False,
) -> dict[int, np.ndarray]:
    cfg = cfg or LlmSymptomConfig()
    if cfg.provider not in PROVIDERS:
        raise ValueError(f"provider must be one of {PROVIDERS}")

    cache_dir.mkdir(parents=True, exist_ok=True)
    uniq = sorted(set(int(p) for p in pids))
    slug = cfg.cache_slug()
    npy_path, meta_path = _cache_paths(cache_dir, uniq, cfg)

    if npy_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            meta.get("pids") == uniq
            and meta.get("provider") == cfg.provider
            and meta.get("model") == cfg.resolved_model()
        ):
            arr = np.load(npy_path)
            if arr.shape == (len(uniq), len(SYMPTOM_AXIS_NAMES)):
                return {pid: arr[i].astype(np.float32) for i, pid in enumerate(uniq)}

    call_llm = _get_caller(cfg)
    api_disabled = os.environ.get("SYMPTOM_LLM_SKIP_API", "").strip() in ("1", "true", "yes")

    llm_ok = lex_fallback = 0
    rows: list[np.ndarray] = []
    for i, pid in enumerate(uniq):
        pc = _pid_cache_path(cache_dir, pid, slug)
        cached = _load_pid_cache(pc, accept_fallback=cfg.fallback_lexicon)
        if cached is not None:
            rows.append(cached)
            continue

        text = participant_text_for_pid(pid, daic_root)
        if not text.strip():
            vec = np.zeros((len(SYMPTOM_AXIS_NAMES),), dtype=np.float32)
            _save_pid_cache(pc, pid, vec, cfg, "empty")
            rows.append(vec)
            continue

        if not quiet:
            print(
                f"[LLM symptom/{cfg.provider}] {i+1}/{len(uniq)} pid={pid} model={cfg.resolved_model()}",
                flush=True,
            )

        vec: np.ndarray | None = None
        source = cfg.provider
        if api_disabled and cfg.fallback_lexicon:
            vec = lexicon_symptom_evidence(text, SymptomConfig())
            source = "lexicon_fallback"
            lex_fallback += 1
        else:
            try:
                vec = call_llm(text, cfg, api_key)
                llm_ok += 1
            except Exception as e:
                if _quota_exhausted(e):
                    api_disabled = True
                if cfg.fallback_lexicon:
                    vec = lexicon_symptom_evidence(text, SymptomConfig())
                    source = "lexicon_fallback"
                    lex_fallback += 1
                else:
                    raise

        assert vec is not None
        _save_pid_cache(pc, pid, vec, cfg, source)
        rows.append(vec)
        if cfg.provider in ("groq", "gemini"):
            time.sleep(1.0 if cfg.provider == "gemini" else 0.3)

    arr = np.stack(rows, axis=0).astype(np.float32)
    np.save(npy_path, arr)
    meta_path.write_text(
        json.dumps(
            {
                "pids": uniq,
                "provider": cfg.provider,
                "model": cfg.resolved_model(),
                "axes": list(SYMPTOM_AXIS_NAMES),
                "llm_ok": llm_ok,
                "lexicon_fallback": lex_fallback,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    if not quiet and lex_fallback:
        print(f"[LLM symptom] WARNING: {lex_fallback}/{len(uniq)} lexicon fallback", flush=True)
    return {pid: arr[i] for i, pid in enumerate(uniq)}


def align_llm_symptom_for_samples(sample_pids: list[int], pid2vec: dict[int, np.ndarray]) -> np.ndarray:
    return np.stack([pid2vec[int(p)] for p in sample_pids], axis=0).astype(np.float32)
