"""Client LLM tương thích OpenAI — dùng chung cho DeepSeek (API ngoài) và Qwen local (vLLM).

- `chat()`  : streaming để đo TTFT (generator).
- `json()`  : đầu ra JSON, nhiệt độ 0 (router `llm`/`qwen`, bộ trích LLM, tóm tắt). Truyền `schema` thì vLLM ép đúng JSON Schema
              (structured output — model không thể trả nhãn ngoài danh sách); DeepSeek chỉ hỗ trợ `json_object` nên schema được
              đưa vào prompt và kiểm lại phía code. Có cache theo mã băm request (core/llm/cache.py).

Khác nhau giữa hai provider chỉ là cấu hình: base_url, khóa, model, cách tắt chế độ suy luận
(deepseek-v4-flash: `thinking: {type: disabled}`; Qwen3 trên vLLM: `chat_template_kwargs: {enable_thinking: false}`).
"""
import contextvars
import json
import time
from functools import wraps

from core import log as cclog
from core.config import settings

log = cclog.get("llm")
EXTERNAL = {"deepseek"}
# Danh sách usage theo lượt. Audit nền dùng danh sách riêng và gộp khi cập nhật trace.
USAGE = contextvars.ContextVar("llm_usage", default=None)
_STAGE = contextvars.ContextVar("llm_stage", default=None)


def usage_stage(stage):
    def decorate(fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            token = _STAGE.set(stage)
            try:
                return fn(*args, **kwargs)
            finally:
                _STAGE.reset(token)
        return wrapped
    return decorate


def _usage(u):
    if u is None:
        return None
    out = {"prompt_tokens": getattr(u, "prompt_tokens", None), "completion_tokens": getattr(u, "completion_tokens", None)}
    for k in ("prompt_cache_hit_tokens", "prompt_cache_miss_tokens"):
        if getattr(u, k, None) is not None:
            out[k] = getattr(u, k)
    return out


def _record(provider, model, kind, ms, usage, local_cache=False):
    sink = USAGE.get()
    if sink is not None:
        sink.append({"provider": provider, "model": model, "kind": kind,
                     "stage": _STAGE.get() or ("generate" if kind == "chat" else "unspecified"),
                     "ms": ms, "local_cache": local_cache, **(usage or {})})


def system_one_jev(client, *, state, questions, model):
    started = time.perf_counter()
    usage = None
    try:
        result = client.system_one(state=state, questions=questions, model=model)
        u = getattr(result, "usage", None)
        if u is not None:
            usage = {"prompt_tokens": getattr(u, "input_tokens", None),
                     "completion_tokens": getattr(u, "output_tokens", None)}
        return result
    finally:
        _record("jev", model, "system_one", int((time.perf_counter() - started) * 1000), usage)


class LLM:
    _clients = {}
    _rr = None

    def __init__(self, provider="deepseek", role=None):
        """role="extract": extractor / summarizer — dùng QWEN_EXTRACT_BASE_URL nếu có (L3), để không tranh GPU với generator."""
        self.provider = provider
        if provider == "deepseek":
            key, base, self.model = settings.deepseek_api_key, settings.deepseek_base_url, settings.deepseek_model
            if not key:
                raise RuntimeError("DEEPSEEK_API_KEY chưa đặt")
            self.extra = {"thinking": {"type": settings.deepseek_thinking}} if settings.deepseek_thinking in ("disabled", "enabled") else None
        elif provider == "qwen":
            key, base, self.model = settings.qwen_api_key, settings.qwen_base_url, settings.qwen_model
            if role == "extract" and settings.qwen_extract_base_url:
                base = settings.qwen_extract_base_url
            urls = [u.strip() for u in base.split(",") if u.strip()]
            if len(urls) > 1:
                import os
                if LLM._rr is None:
                    LLM._rr = os.getpid()
                LLM._rr += 1
                base = urls[LLM._rr % len(urls)]
            self.extra = {"chat_template_kwargs": {"enable_thinking": settings.qwen_thinking == "enabled"}}
        else:
            raise ValueError(f"provider LLM không hỗ trợ: {provider}")
        ck = (provider, base)
        if ck not in LLM._clients:
            from openai import OpenAI
            LLM._clients[ck] = OpenAI(api_key=key, base_url=base, timeout=settings.llm_timeout_s, max_retries=1)
        self.c = LLM._clients[ck]

    @property
    def external(self):
        return self.provider in EXTERNAL

    def chat(self, messages, max_tokens=None, temperature=None):
        t0 = time.perf_counter(); ttft = None; parts = []; usage = None
        log.debug("%s.chat model=%s prompt=%s", self.provider, self.model, json.dumps(messages, ensure_ascii=False)[:2000])
        try:
            stream = self.c.chat.completions.create(model=self.model, messages=messages, stream=True,
                                                    temperature=settings.llm_temperature if temperature is None else temperature,
                                                    max_tokens=max_tokens or settings.llm_max_tokens,
                                                    stream_options={"include_usage": True}, extra_body=self.extra)
            for chunk in stream:
                if getattr(chunk, "usage", None):
                    # đề xuất 08/11 mục 6.3.4: giữ số token cache tiền tố provider báo (DeepSeek), để đo trước khi kết luận tiết kiệm
                    usage = _usage(chunk.usage)
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta.content or ""
                if delta and ttft is None:
                    ttft = time.perf_counter()
                parts.append(delta)
        except Exception as e:
            _record(self.provider, self.model, "chat", int((time.perf_counter() - t0) * 1000), usage)
            log.error("%s.chat lỗi sau %dms: %s", self.provider, (time.perf_counter() - t0) * 1000, _api_error(e))
            raise
        t1 = time.perf_counter()
        log.debug("%s.chat %dms ttft=%dms usage=%s", self.provider, (t1 - t0) * 1000, ((ttft or t1) - t0) * 1000, usage)
        _record(self.provider, self.model, "chat", int((t1 - t0) * 1000), usage)
        return "".join(parts).strip(), int(((ttft or t1) - t0) * 1000), int((t1 - t0) * 1000), usage

    def json(self, prompt, max_tokens=300, schema=None, system="Chỉ trả về JSON hợp lệ.", timeout=None, cache=True,
             logprobs=False, top_logprobs=5, metadata=None, audit=False, audit_fallback=False):
        from core.llm import cache as llm_cache
        if schema is not None and (self.provider != "qwen" or audit_fallback):
            prompt += "\n\nJSON phải đúng schema sau:\n" + json.dumps(schema, ensure_ascii=False)
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        rf = {"type": "json_schema", "json_schema": {"name": "out", "schema": schema}} if schema is not None and self.provider == "qwen" and not audit_fallback \
            else {"type": "json_object"}
        key = llm_cache.make_key(self.model, msgs, max_tokens=max_tokens, response_format=rf, extra=self.extra,
                                 logprobs=bool(logprobs), top_logprobs=top_logprobs if logprobs else None) if cache else None
        if key:
            hit = llm_cache.get(key)
            if hit is not None:
                _record(self.provider, self.model, "json", 0, None, local_cache=True)
                if logprobs and isinstance(hit, dict) and "_llm_json_result" in hit:
                    if metadata is not None:
                        metadata.update(hit.get("_llm_json_metadata") or {})
                    return hit["_llm_json_result"]
                return hit
        t0 = time.perf_counter()
        options = {"timeout": timeout} if timeout else {}
        if audit:
            options["max_retries"] = 0
        c = self.c.with_options(**options) if options else self.c
        attempts = [(rf, msgs)]
        if rf["type"] == "json_schema" and not audit:
            attempts.append(({"type": "json_object"},
                             [msgs[0], {"role": "user", "content": prompt + "\n\nJSON (viết gọn trên một dòng) đúng schema:\n"
                                        + json.dumps(schema, ensure_ascii=False)}]))
        for i, (fmt, m) in enumerate(attempts):
            telemetry = None
            r = None
            request_start = time.perf_counter()
            if audit and metadata is not None:
                telemetry = {"format": fmt["type"]}
                metadata.setdefault("responses", []).append(telemetry)
            try:
                args = {"model": self.model, "temperature": 0, "max_tokens": max_tokens, "response_format": fmt,
                        "extra_body": self.extra, "messages": m}
                if logprobs:
                    args.update(logprobs=True, top_logprobs=top_logprobs)
                try:
                    r = c.chat.completions.create(**args)
                except Exception as e:
                    status = getattr(e, "status_code", None)
                    unsupported = status in (400, 404, 422) or "logprob" in str(e).lower()
                    if not logprobs or not unsupported:
                        raise
                    args.pop("logprobs", None); args.pop("top_logprobs", None)
                    r = c.chat.completions.create(**args)
                usage = _usage(getattr(r, "usage", None))
                _record(self.provider, self.model, "json", int((time.perf_counter() - request_start) * 1000), usage)
                out = r.choices[0].message.content or "{}"
                if telemetry is not None:
                    telemetry.update(finish_reason=getattr(r.choices[0], "finish_reason", None),
                                     usage=usage, characters=len(out))
                    if telemetry["finish_reason"] not in (None, "stop"):
                        raise ValueError("incomplete_model_output")
                if not audit:
                    log.debug("%s.json %dms → %s", self.provider, (time.perf_counter() - t0) * 1000, out[:500])
                d = json.loads(out)
                lp = _label_logprobs(out, getattr(getattr(r.choices[0], "logprobs", None), "content", None)) if logprobs else {}
                break
            except json.JSONDecodeError as e:
                if telemetry is not None:
                    telemetry.update(error="invalid_json", offset=e.pos)
                if i + 1 < len(attempts):
                    log.warning("%s.json: JSON hỏng (%s) → thử lại không ép schema", self.provider, str(e)[:80])
                    continue
                if not audit:
                    log.error("%s.json lỗi sau %dms: %s", self.provider, (time.perf_counter() - t0) * 1000, _api_error(e))
                raise
            except Exception as e:
                if telemetry is not None:
                    telemetry.update(error=str(e) if type(e) is ValueError and str(e) == "incomplete_model_output"
                                     else type(e).__name__, http_status=getattr(e, "status_code", None))
                if not audit:
                    log.error("%s.json lỗi sau %dms: %s", self.provider, (time.perf_counter() - t0) * 1000, _api_error(e))
                raise
            finally:
                if r is None:
                    _record(self.provider, self.model, "json", int((time.perf_counter() - request_start) * 1000), None)
                if telemetry is not None:
                    telemetry["ms"] = int((time.perf_counter() - request_start) * 1000)
        if metadata is not None and lp:
            metadata["label_logprobs"] = lp
        if key:
            llm_cache.put(key, self.model, {"_llm_json_result": d, "_llm_json_metadata": {"label_logprobs": lp}} if logprobs else d)
        return d


class DeepSeek(LLM):
    def __init__(self):
        super().__init__("deepseek")


def _api_error(e):
    status = getattr(e, "status_code", None) or getattr(getattr(e, "response", None), "status_code", None)
    return f"{type(e).__name__}" + (f" HTTP {status}" if status else "") + f": {str(e)[:300]}"


def _label_logprobs(text, tokens):
    if not tokens:
        return {}
    offsets, cursor = [], 0
    for item in tokens:
        token = getattr(item, "token", None) if not isinstance(item, dict) else item.get("token")
        lp = getattr(item, "logprob", None) if not isinstance(item, dict) else item.get("logprob")
        if token is None or lp is None:
            continue
        token = str(token)
        offsets.append((cursor, cursor + len(token), float(lp)))
        cursor += len(token)
    joined = "".join((getattr(x, "token", None) if not isinstance(x, dict) else x.get("token")) or "" for x in tokens)
    if joined != text:
        return {}
    import math
    out = {}
    for match in __import__("re").finditer(r'"([^"\\]{1,80})"', text):
        label = match.group(1)
        pos = match.start(1)
        token = next((lp for start, end, lp in offsets if start <= pos < end), None)
        if token is not None:
            out.setdefault(label, []).append(math.exp(token))
    return out
