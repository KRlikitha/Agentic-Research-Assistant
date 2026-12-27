"""Groq API client with robust JSON extraction/validation, OTPM pacing, and 429 backoff."""

import asyncio
from collections import deque
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
import logging
import random
import re
import time
from typing import Any, Callable, Deque, Dict, Optional, Sequence, Tuple

from groq import AsyncGroq, APIConnectionError, APIStatusError, AuthenticationError, RateLimitError

from app.config import Settings, get_settings
from app.errors import GroqAPIError, MissingAPIKeyError


logger = logging.getLogger(__name__)


class _JsonValidationFailure(Exception):
    """Internal signal that model output was malformed or failed schema validation."""

    def __init__(self, reason: str, raw_preview: str = "", finish_reason: Optional[str] = None):
        super().__init__(reason)
        self.reason = reason
        self.raw_preview = raw_preview
        self.finish_reason = finish_reason


def strip_thinking_tags(text: str) -> str:
    """Remove Qwen <think>...</think> reasoning blocks, including unclosed trailing blocks."""
    if not text:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    # Strip any unclosed <think>... block caused by max_tokens truncation
    cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    return cleaned.strip()


def _iter_fenced_blocks(text: str) -> list[str]:
    """Extract content from closed or unclosed markdown code fences."""
    blocks: list[str] = []
    for match in re.finditer(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE):
        content = match.group(1).strip()
        if content:
            blocks.append(content)
    # Handle an unclosed opening ```json fence (e.g. if trailing fence was cut off)
    open_match = re.search(r"```(?:json)?\s*(\{.*)$", text, flags=re.DOTALL | re.IGNORECASE)
    if open_match:
        candidate = open_match.group(1).strip()
        if candidate and candidate not in blocks:
            blocks.append(candidate)
    return blocks


def _decode_first_json_dict(text: str) -> Optional[Dict[str, Any]]:
    """Scan text with JSONDecoder.raw_decode starting at each '{' to isolate valid JSON objects."""
    decoder = json.JSONDecoder()
    idx = 0
    while True:
        brace_pos = text.find("{", idx)
        if brace_pos == -1:
            return None
        try:
            obj, _end = decoder.raw_decode(text, brace_pos)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        idx = brace_pos + 1


def extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Parse a JSON object from model output, handling fences, <think> tags, and surrounding prose."""
    if not raw_text or not str(raw_text).strip():
        raise GroqAPIError("Model returned an empty response when JSON output was expected.")

    had_think = "<think>" in raw_text.lower()
    cleaned = strip_thinking_tags(raw_text).lstrip("\ufeff").strip()
    if not cleaned:
        detail = (
            "Model spent output tokens inside an unclosed <think> block before producing JSON."
            if had_think
            else "Model returned whitespace only."
        )
        raise GroqAPIError(
            "Model returned an empty response when JSON output was expected.",
            details=detail,
        )

    # 1. Direct JSON parse
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # 2. Markdown code fences (closed or unclosed)
    for block in _iter_fenced_blocks(cleaned):
        try:
            parsed = json.loads(block)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            decoded = _decode_first_json_dict(block)
            if decoded is not None:
                return decoded

    # 3. Balanced JSON object scan ignoring leading/trailing explanatory prose
    decoded = _decode_first_json_dict(cleaned)
    if decoded is not None:
        return decoded

    # 4. Distinguish malformed/truncated JSON (has '{') from completely missing JSON
    preview = cleaned[:260].replace("\n", " ")
    if "{" in cleaned:
        raise GroqAPIError(
            "Failed to parse structured JSON from model response.",
            details=f"Malformed or truncated JSON object. Preview: {preview}",
        )

    raise GroqAPIError(
        "Model response did not contain a valid JSON object.",
        details=f"Response preview: {preview}",
    )


def _is_truncation_failure(reason: str, finish_reason: Optional[str]) -> bool:
    """Detect whether a JSON generation failure resulted from hitting completion token limits."""
    if finish_reason == "length":
        return True
    lower = (reason or "").lower()
    return any(
        marker in lower
        for marker in (
            "max completion tokens",
            "max_tokens",
            "truncated json",
            "unclosed <think>",
        )
    )


def _shorten_prompt_for_retry(user_prompt: str, max_chars: int) -> str:
    """Shorten a user prompt on a clean boundary for truncation retries."""
    text = (user_prompt or "").strip()
    if len(text) <= max_chars:
        return text
    cutoff = text.rfind("\n", 0, max_chars)
    if cutoff < int(max_chars * 0.5):
        cutoff = text.rfind(" ", 0, max_chars)
    if cutoff < int(max_chars * 0.5):
        cutoff = max_chars
    return text[:cutoff].rstrip() + "\n..."


def validate_json_schema(
    parsed: Dict[str, Any],
    required_keys: Optional[Sequence[str]] = None,
    schema_validator: Optional[Callable[[Dict[str, Any]], Tuple[bool, str]]] = None,
) -> Tuple[bool, str]:
    """Verify required keys and optional custom schema invariants on parsed JSON."""
    if not isinstance(parsed, dict):
        return False, "Parsed JSON root is not an object."
    if required_keys:
        missing = [k for k in required_keys if k not in parsed or parsed[k] is None]
        if missing:
            return False, f"Missing required JSON key(s): {', '.join(missing)}"
    if schema_validator is not None:
        ok, err = schema_validator(parsed)
        if not ok:
            return False, err or "Schema validation failed."
    return True, ""


def resolve_stage_max_tokens(llm: Any, stage: str, default: int) -> int:
    """Safely resolve max_tokens from an LLM client's Settings (or mock-friendly default)."""
    settings = getattr(llm, "settings", None)
    if settings is not None:
        stage_fn = getattr(settings, "stage_max_tokens", None)
        if callable(stage_fn):
            return int(stage_fn(stage))
        val = getattr(settings, "llm_max_output_tokens", None)
        if isinstance(val, int) and val > 0:
            return val
    return default


def parse_duration_seconds(raw_value: Optional[str]) -> Optional[float]:
    """Parse numeric seconds, Go-style duration (e.g. '1m12.5s', '500ms'), or HTTP-date."""
    if raw_value is None:
        return None
    text = str(raw_value).strip()
    if not text:
        return None

    try:
        return max(0.0, float(text))
    except ValueError:
        pass

    matches = re.findall(r"(\d+(?:\.\d+)?)\s*(ms|h|m|s)", text, flags=re.IGNORECASE)
    if matches:
        total = 0.0
        for num_str, unit in matches:
            num = float(num_str)
            u = unit.lower()
            if u == "ms":
                total += num / 1000.0
            elif u == "s":
                total += num
            elif u == "m":
                total += num * 60.0
            elif u == "h":
                total += num * 3600.0
        return max(0.0, total)

    try:
        dt = parsedate_to_datetime(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        return max(0.0, delta)
    except (TypeError, ValueError):
        return None


def _get_header_ci(headers: Any, name: str) -> Optional[str]:
    """Case-insensitive header lookup for httpx.Headers or plain dicts."""
    if not headers:
        return None
    target = name.lower()
    if hasattr(headers, "items"):
        for k, v in headers.items():
            if str(k).lower() == target:
                return str(v)
    return None


def _extract_error_message(exc: Exception) -> str:
    body = getattr(exc, "body", None)
    body_msg = ""
    if isinstance(body, dict):
        err_obj = body.get("error")
        if isinstance(err_obj, dict) and err_obj.get("message"):
            body_msg = str(err_obj["message"])
        elif body.get("message"):
            body_msg = str(body["message"])
    elif body is not None:
        body_msg = str(body)
    return (body_msg or getattr(exc, "message", "") or str(exc)).strip()


def _extract_error_code(exc: Exception) -> str:
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err_obj = body.get("error")
        if isinstance(err_obj, dict) and err_obj.get("code"):
            return str(err_obj["code"]).lower()
        if body.get("code"):
            return str(body["code"]).lower()
    return ""


def extract_rate_limit_info(exc: Exception) -> Tuple[Optional[float], str]:
    """Extract retry-after / reset window seconds and a clear reason from a Groq 429 error."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) if response is not None else None

    retry_after = parse_duration_seconds(_get_header_ci(headers, "retry-after"))
    retry_after_ms_raw = parse_duration_seconds(_get_header_ci(headers, "retry-after-ms"))
    retry_after_ms = (retry_after_ms_raw / 1000.0) if retry_after_ms_raw is not None else None
    reset_tokens = parse_duration_seconds(_get_header_ci(headers, "x-ratelimit-reset-tokens"))
    reset_requests = parse_duration_seconds(_get_header_ci(headers, "x-ratelimit-reset-requests"))

    raw_msg = _extract_error_message(exc)

    msg_wait: Optional[float] = None
    match = re.search(
        r"try again in\s+([0-9]+(?:\.[0-9]+)?\s*(?:ms|h|m|s)(?:\s*[0-9]+(?:\.[0-9]+)?\s*(?:ms|s))?)",
        raw_msg,
        flags=re.IGNORECASE,
    )
    if match:
        msg_wait = parse_duration_seconds(match.group(1))

    candidates = [v for v in (retry_after, retry_after_ms, msg_wait) if v is not None and v > 0]
    if not candidates:
        for hdr_val in (reset_tokens, reset_requests):
            if hdr_val is not None and 0 < hdr_val <= 300.0:
                candidates.append(hdr_val)

    wait_seconds = max(candidates) if candidates else None
    return wait_seconds, raw_msg


def _parse_otpm_usage(reason: str) -> Optional[Tuple[int, int, int]]:
    """Extract (limit, used, requested) if Groq reported an OTPM/TPM quota breakdown."""
    match = re.search(r"Limit\s+(\d+)\s*,\s*Used\s+(\d+)\s*,\s*Requested\s+(\d+)", reason)
    if match:
        return int(match.group(1)), int(match.group(2)), int(match.group(3))
    return None


class GroqLLMClient:
    """Async Groq client with controlled concurrency, OTPM pacing, 429 backoff, and JSON retries."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        on_rate_limit: Optional[Callable[[str], None]] = None,
    ):
        self.settings = settings or get_settings()
        self._client: Optional[AsyncGroq] = None
        self._on_rate_limit = on_rate_limit
        self._semaphores: Dict[int, asyncio.Semaphore] = {}
        self._cooldown_until: float = 0.0
        self._last_request_at: float = 0.0
        self._detected_otpm_limit: Optional[int] = None
        self._otpm_ledger: Deque[Tuple[float, int]] = deque()
        self._supports_reasoning_effort: bool = True
        self._supports_json_mode: bool = True

    def _get_client(self) -> AsyncGroq:
        if not self.settings.has_valid_groq_key:
            raise MissingAPIKeyError(
                "GROQ_API_KEY is missing or still set to a placeholder.",
                details="Set a valid GROQ_API_KEY in .env (obtained from https://console.groq.com/).",
            )
        if self._client is None:
            # Disable SDK internal retries so our window-aware 429 backoff controls all retries.
            self._client = AsyncGroq(
                api_key=self.settings.groq_api_key,
                timeout=float(self.settings.llm_request_timeout_seconds),
                max_retries=0,
            )
        return self._client

    def _get_semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        loop_id = id(loop)
        sem = self._semaphores.get(loop_id)
        if sem is None:
            concurrency = max(1, int(self.settings.llm_max_concurrency))
            sem = asyncio.Semaphore(concurrency)
            self._semaphores[loop_id] = sem
        return sem

    def _emit_rate_limit_notice(self, message: str) -> None:
        if self._on_rate_limit:
            try:
                self._on_rate_limit(message)
            except Exception:
                logger.debug("on_rate_limit callback raised an exception", exc_info=True)

    def _prune_otpm_ledger(self, now: float) -> int:
        cutoff = now - 60.5
        while self._otpm_ledger and self._otpm_ledger[0][0] < cutoff:
            self._otpm_ledger.popleft()
        return sum(tok for _, tok in self._otpm_ledger)

    def _record_otpm_tokens(self, tokens: int) -> None:
        if tokens > 0:
            now = time.monotonic()
            self._otpm_ledger.append((now, tokens))
            self._prune_otpm_ledger(now)

    def _compute_proactive_otpm_wait(self, now: float, requested_max_tokens: int) -> float:
        if not self._detected_otpm_limit or requested_max_tokens <= 0:
            return 0.0
        used = self._prune_otpm_ledger(now)
        if used + requested_max_tokens <= self._detected_otpm_limit:
            return 0.0
        # Wait until enough earlier entries age out of the 60s rolling window
        needed_to_free = (used + requested_max_tokens) - self._detected_otpm_limit
        freed = 0
        for ts, tok in self._otpm_ledger:
            freed += tok
            if freed >= needed_to_free:
                return max(0.0, (ts + 60.5) - now)
        return 0.0

    async def _wait_for_window_and_pacing(self, requested_max_tokens: int = 0) -> None:
        """Ensure any active 429 cooldown, OTPM budget window, and pacing interval have elapsed."""
        now = time.monotonic()
        cooldown_wait = max(0.0, self._cooldown_until - now)
        interval_wait = 0.0
        min_interval = max(0.0, float(self.settings.llm_min_request_interval_seconds))
        if self._last_request_at > 0 and min_interval > 0:
            interval_wait = max(0.0, (self._last_request_at + min_interval) - now)
        otpm_wait = self._compute_proactive_otpm_wait(now, requested_max_tokens)

        total_wait = max(cooldown_wait, interval_wait, otpm_wait)
        if total_wait > 0:
            if otpm_wait >= cooldown_wait and otpm_wait > interval_wait:
                logger.info(
                    "Proactively waiting %.2fs for Groq OTPM rolling window (%d limit) before sending max_tokens=%d.",
                    total_wait,
                    self._detected_otpm_limit or 0,
                    requested_max_tokens,
                )
            elif cooldown_wait > interval_wait:
                logger.info(
                    "Waiting %.2fs for Groq rate-limit cooldown window before sending request.",
                    total_wait,
                )
            await asyncio.sleep(total_wait)

    async def _call_chat_completion(self, stage_name: Optional[str] = None, **create_kwargs: Any) -> Any:
        """Execute chat.completions.create under concurrency control and 429 backoff."""
        client = self._get_client()
        semaphore = self._get_semaphore()
        max_retries = max(0, int(self.settings.llm_max_retries))
        base_delay = max(1.0, float(self.settings.llm_retry_base_delay_seconds))
        max_delay = max(base_delay, float(self.settings.llm_retry_max_delay_seconds))
        min_wait_floor = max(1.0, float(self.settings.llm_min_rate_limit_wait_seconds))
        requested_max = int(create_kwargs.get("max_tokens") or 0)

        for attempt in range(max_retries + 1):
            async with semaphore:
                await self._wait_for_window_and_pacing(requested_max_tokens=requested_max)
                try:
                    response = await client.chat.completions.create(**create_kwargs)
                    self._last_request_at = time.monotonic()
                    usage = getattr(response, "usage", None)
                    comp_tokens = getattr(usage, "completion_tokens", None)
                    if isinstance(comp_tokens, int) and comp_tokens > 0:
                        self._record_otpm_tokens(comp_tokens)
                    return response
                except AuthenticationError as exc:
                    self._last_request_at = time.monotonic()
                    raise MissingAPIKeyError(
                        "Groq API authentication failed. Verify your GROQ_API_KEY.",
                        details=str(exc),
                    ) from exc
                except RateLimitError as exc:
                    self._last_request_at = time.monotonic()
                    await self._handle_rate_limit_exception(
                        exc=exc,
                        attempt=attempt,
                        max_retries=max_retries,
                        base_delay=base_delay,
                        max_delay=max_delay,
                        min_wait_floor=min_wait_floor,
                        max_tokens=create_kwargs.get("max_tokens"),
                        stage_name=stage_name,
                    )
                except APIStatusError as exc:
                    self._last_request_at = time.monotonic()
                    if exc.status_code == 429:
                        await self._handle_rate_limit_exception(
                            exc=exc,
                            attempt=attempt,
                            max_retries=max_retries,
                            base_delay=base_delay,
                            max_delay=max_delay,
                            min_wait_floor=min_wait_floor,
                            max_tokens=create_kwargs.get("max_tokens"),
                            stage_name=stage_name,
                        )
                    elif exc.status_code == 400:
                        raise
                    else:
                        raise GroqAPIError(
                            f"Groq API returned HTTP {exc.status_code}.",
                            details=_extract_error_message(exc),
                        ) from exc
                except APIConnectionError as exc:
                    self._last_request_at = time.monotonic()
                    raise GroqAPIError(
                        "Unable to connect to the Groq API.",
                        details=str(exc),
                    ) from exc
                except GroqAPIError:
                    raise
                except Exception as exc:
                    self._last_request_at = time.monotonic()
                    raise GroqAPIError(
                        "Unexpected error while calling Groq API.",
                        details=str(exc),
                    ) from exc

        raise GroqAPIError("Groq API rate limit persisted after retries.")

    async def _handle_rate_limit_exception(
        self,
        exc: Exception,
        attempt: int,
        max_retries: int,
        base_delay: float,
        max_delay: float,
        min_wait_floor: float,
        max_tokens: Optional[int],
        stage_name: Optional[str] = None,
    ) -> None:
        """Compute window-respecting wait duration, log clearly, and sleep or raise."""
        retry_after_sec, reason = extract_rate_limit_info(exc)

        otpm_info = _parse_otpm_usage(reason)
        if otpm_info and "output tokens per minute" in reason.lower():
            limit_val, _used_val, _req_val = otpm_info
            if limit_val > 0:
                self._detected_otpm_limit = limit_val

        if retry_after_sec is not None and retry_after_sec > 180.0:
            msg = (
                f"Groq API rate limit requires waiting {retry_after_sec:.1f}s "
                f"(exceeds 180s retry threshold; likely daily token/request quota exhausted)."
            )
            logger.error("%s Reason: %s", msg, reason)
            raise GroqAPIError(msg, details=reason) from exc

        if attempt >= max_retries:
            retry_info = f"{retry_after_sec:.2f}s" if retry_after_sec is not None else "unavailable"
            stage_label = f" stage={stage_name}," if stage_name else ""
            msg = (
                f"Groq API rate limit (HTTP 429) persisted after {max_retries + 1} attempts "
                f"({stage_label} model={self.settings.groq_model}, max_tokens={max_tokens}, retry_after={retry_info}). "
                "Consider lowering LLM_MAX_OUTPUT_TOKENS or increasing LLM_MIN_REQUEST_INTERVAL_SECONDS."
            )
            logger.error("%s Reason: %s", msg, reason)
            raise GroqAPIError(msg, details=reason) from exc

        exp_delay = min(base_delay * (2 ** attempt), max_delay)
        if retry_after_sec is not None and retry_after_sec > 0:
            base_wait = max(retry_after_sec + 0.5, exp_delay)
        else:
            base_wait = max(exp_delay, min_wait_floor)

        wait_seconds = base_wait + random.uniform(0.15, 0.5)
        self._cooldown_until = max(self._cooldown_until, time.monotonic() + wait_seconds)

        retry_label = f"{retry_after_sec:.2f}s" if retry_after_sec is not None else "not provided"
        stage_prefix = f"[{stage_name}] " if stage_name else ""
        log_msg = (
            f"{stage_prefix}Groq HTTP 429 rate limit on model={self.settings.groq_model} "
            f"(attempt {attempt + 1}/{max_retries + 1}, max_tokens={max_tokens}, "
            f"retry_after={retry_label}). Waiting {wait_seconds:.2f}s for window reset. "
            f"Details: {reason[:240]}"
        )
        logger.warning(log_msg)
        self._emit_rate_limit_notice(
            f"{stage_prefix}Groq rate limit (HTTP 429) reached; waiting {wait_seconds:.1f}s before retry {attempt + 1}/{max_retries}."
        )
        await asyncio.sleep(wait_seconds)

    def _build_optional_reasoning_kwargs(self) -> Dict[str, Any]:
        effort = getattr(self.settings, "llm_reasoning_effort", None)
        if self._supports_reasoning_effort and effort:
            return {"reasoning_effort": str(effort)}
        return {}

    async def complete_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stage_name: Optional[str] = None,
    ) -> str:
        """Send a chat completion request to Groq and return cleaned text."""
        temp = self.settings.llm_temperature if temperature is None else temperature
        effective_max_tokens = (
            max_tokens if max_tokens is not None else int(self.settings.llm_max_output_tokens)
        )

        extra = self._build_optional_reasoning_kwargs()
        try:
            response = await self._call_chat_completion(
                stage_name=stage_name,
                model=self.settings.groq_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temp,
                max_tokens=effective_max_tokens,
                **extra,
            )
        except APIStatusError as exc:
            if exc.status_code == 400 and "reasoning_effort" in _extract_error_message(exc).lower() and extra:
                self._supports_reasoning_effort = False
                response = await self._call_chat_completion(
                    stage_name=stage_name,
                    model=self.settings.groq_model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=temp,
                    max_tokens=effective_max_tokens,
                )
            else:
                raise GroqAPIError(
                    f"Groq API returned HTTP {exc.status_code}.",
                    details=_extract_error_message(exc),
                ) from exc

        choices = getattr(response, "choices", None) or []
        if not choices or not getattr(choices[0].message, "content", None):
            raise GroqAPIError("Groq API returned an empty completion.")

        if getattr(choices[0], "finish_reason", None) == "length":
            logger.warning(
                "Groq text completion reached max_tokens=%d (model=%s, stage=%s).",
                effective_max_tokens,
                self.settings.groq_model,
                stage_name or "unknown",
            )

        return strip_thinking_tags(choices[0].message.content)

    def _next_truncation_max_tokens(self, current_max_tokens: int, stage_label: str) -> int:
        """Compute a bounded token-budget increase on truncation retry within Groq limits."""
        step = max(50, int(getattr(self.settings, "llm_truncation_retry_step_tokens", 150) or 150))
        base_cap = max(
            current_max_tokens,
            int(getattr(self.settings, "llm_truncation_retry_max_tokens", 650) or 650),
        )
        stage_lower = (stage_label or "").lower()
        if "ieee" in stage_lower:
            stage_cap = max(base_cap, 1150)
        elif "synth" in stage_lower:
            stage_cap = max(base_cap, 900)
        else:
            stage_cap = base_cap

        candidate = min(current_max_tokens + step, stage_cap)
        if self._detected_otpm_limit and self._detected_otpm_limit > 0:
            candidate = min(candidate, max(100, self._detected_otpm_limit))
        return max(current_max_tokens, candidate) if (
            not self._detected_otpm_limit or current_max_tokens <= self._detected_otpm_limit
        ) else candidate

    async def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        required_keys: Optional[Sequence[str]] = None,
        schema_validator: Optional[Callable[[Dict[str, Any]], Tuple[bool, str]]] = None,
        stage_name: Optional[str] = None,
        compact_user_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Request structured JSON output via Groq with schema validation and corrective retries."""
        temp = self.settings.llm_temperature if temperature is None else temperature
        effective_max_tokens = (
            max_tokens if max_tokens is not None else int(self.settings.llm_max_output_tokens)
        )
        max_json_retries = max(0, int(getattr(self.settings, "llm_json_max_retries", 2)))
        stage_label = stage_name or "unknown"

        strict_system = (
            f"{system_prompt}\n\n"
            "CRITICAL OUTPUT REQUIREMENT: Respond strictly with a single compact valid JSON object. "
            "Do not include <think> blocks, explanations, or markdown outside the JSON object."
        )

        active_user_prompt = user_prompt
        attempt_max_tokens = effective_max_tokens
        last_error: Optional[Exception] = None

        for json_attempt in range(max_json_retries + 1):
            call_finish_reason: Optional[str] = None
            try:
                raw_text, call_finish_reason = await self._invoke_json_or_text(
                    strict_system=strict_system,
                    user_prompt=active_user_prompt,
                    temperature=temp,
                    max_tokens=attempt_max_tokens,
                    stage_name=stage_label,
                )
                parsed = extract_json_object(raw_text)
                ok, val_err = validate_json_schema(
                    parsed,
                    required_keys=required_keys,
                    schema_validator=schema_validator,
                )
                if not ok:
                    raise _JsonValidationFailure(
                        reason=val_err,
                        raw_preview=raw_text[:200],
                        finish_reason=call_finish_reason,
                    )
                return parsed
            except _JsonValidationFailure as exc:
                last_error = GroqAPIError(
                    f"[{stage_label}] Model JSON output failed validation: {exc.reason}",
                    details=f"finish_reason={exc.finish_reason}, preview={exc.raw_preview}",
                )
                err_reason = exc.reason
                preview = exc.raw_preview
                finish_r = exc.finish_reason
            except GroqAPIError as exc:
                # Only retry JSON parsing / empty / truncation / json_validate_failed errors, not connection or 429 exhaustion
                msg_lower = f"{exc.message} {exc.details or ''}".lower()
                is_json_issue = any(
                    marker in msg_lower
                    for marker in (
                        "valid json",
                        "empty",
                        "parse structured json",
                        "json_validate_failed",
                        "truncated json",
                    )
                )
                if not is_json_issue:
                    raise
                last_error = GroqAPIError(
                    f"[{stage_label}] {exc.message}",
                    details=exc.details,
                )
                err_reason = f"{exc.message} ({exc.details or ''})".strip()
                preview = (exc.details or "")[:200]
                finish_r = call_finish_reason

            if json_attempt < max_json_retries:
                is_truncated = _is_truncation_failure(err_reason, finish_r)
                keys_hint = f" Required keys: {', '.join(required_keys)}." if required_keys else ""
                if is_truncated:
                    next_max_tokens = self._next_truncation_max_tokens(attempt_max_tokens, stage_label)
                    base_prompt = (
                        compact_user_prompt
                        if compact_user_prompt is not None
                        else _shorten_prompt_for_retry(
                            user_prompt,
                            max_chars=max(400, int(len(user_prompt) * 0.6)),
                        )
                    )
                    logger.warning(
                        "[%s] Truncated JSON on attempt %d/%d (finish_reason=%s, max_tokens=%d->%d, prompt_chars=%d->%d): %s | Preview: %s. Retrying with shorter corrective prompt.",
                        stage_label,
                        json_attempt + 1,
                        max_json_retries + 1,
                        finish_r,
                        attempt_max_tokens,
                        next_max_tokens,
                        len(active_user_prompt),
                        len(base_prompt),
                        err_reason,
                        preview.replace("\n", " "),
                    )
                    attempt_max_tokens = next_max_tokens
                    active_user_prompt = (
                        f"{base_prompt}\n\n"
                        f"CORRECTION REQUIRED: Previous output was truncated ({err_reason[:120]}). "
                        f"Return ONLY a single-line minified valid JSON object with no indentation.{keys_hint} "
                        f"Keep values concise so the JSON object closes cleanly within {attempt_max_tokens} tokens."
                    )
                else:
                    logger.warning(
                        "[%s] Malformed/invalid JSON on attempt %d/%d (finish_reason=%s, max_tokens=%d): %s | Preview: %s. Retrying with corrective prompt.",
                        stage_label,
                        json_attempt + 1,
                        max_json_retries + 1,
                        finish_r,
                        attempt_max_tokens,
                        err_reason,
                        preview.replace("\n", " "),
                    )
                    active_user_prompt = (
                        f"{user_prompt}\n\n"
                        f"CORRECTION REQUIRED: Your previous output was invalid ({err_reason[:160]}). "
                        f"Return ONLY a single compact, valid JSON object.{keys_hint} "
                        f"Keep values concise so the entire JSON object closes cleanly within {attempt_max_tokens} tokens."
                    )

        assert last_error is not None
        logger.error("[%s] JSON generation failed after %d attempt(s): %s", stage_label, max_json_retries + 1, last_error.message)
        raise last_error

    async def _invoke_json_or_text(
        self,
        strict_system: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
        stage_name: str,
    ) -> Tuple[str, Optional[str]]:
        """Call Groq preferring response_format=json_object and reasoning_effort='none', with safe 400 fallback."""
        extra = self._build_optional_reasoning_kwargs()
        if self._supports_json_mode:
            try:
                response = await self._call_chat_completion(
                    stage_name=stage_name,
                    model=self.settings.groq_model,
                    messages=[
                        {"role": "system", "content": strict_system},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                    response_format={"type": "json_object"},
                    **extra,
                )
            except APIStatusError as exc:
                err_msg = _extract_error_message(exc)
                err_code = _extract_error_code(exc)

                # Model does not support reasoning_effort: disable and retry in json_object mode
                if exc.status_code == 400 and "reasoning_effort" in err_msg.lower() and extra:
                    self._supports_reasoning_effort = False
                    return await self._invoke_json_or_text(
                        strict_system=strict_system,
                        user_prompt=user_prompt,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        stage_name=stage_name,
                    )

                # Groq's JSON validator rejected truncated/malformed generation -> trigger JSON corrective retry
                if exc.status_code == 400 and (
                    "json_validate_failed" in err_code or "failed to generate json" in err_msg.lower()
                ):
                    body = getattr(exc, "body", None)
                    failed_gen = ""
                    if isinstance(body, dict):
                        err_obj = body.get("error")
                        if isinstance(err_obj, dict):
                            failed_gen = str(err_obj.get("failed_generation") or "")
                    failed_stripped = failed_gen.strip()
                    looks_truncated = (
                        "max completion tokens" in (failed_gen + err_msg).lower()
                        or (failed_stripped.startswith("{") and not failed_stripped.endswith("}"))
                    )
                    raise _JsonValidationFailure(
                        reason=f"Groq json_validate_failed: {failed_gen or err_msg}",
                        raw_preview=failed_gen[:200],
                        finish_reason="length" if looks_truncated else None,
                    ) from exc

                # Model/endpoint rejects response_format=json_object entirely -> fall back to text mode
                if exc.status_code == 400:
                    self._supports_json_mode = False
                    raw_text = await self.complete_text(
                        system_prompt=strict_system,
                        user_prompt=user_prompt,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        stage_name=stage_name,
                    )
                    return raw_text, None

                raise GroqAPIError(
                    f"Groq API returned HTTP {exc.status_code}.",
                    details=err_msg,
                ) from exc
        else:
            raw_text = await self.complete_text(
                system_prompt=strict_system,
                user_prompt=user_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                stage_name=stage_name,
            )
            return raw_text, None

        choices = getattr(response, "choices", None) or []
        if not choices or not getattr(choices[0].message, "content", None):
            raise GroqAPIError("Groq API returned an empty JSON completion.")

        finish_reason = getattr(choices[0], "finish_reason", None)
        if finish_reason == "length":
            logger.warning(
                "[%s] Groq JSON completion hit max_tokens=%d (model=%s); attempting JSON parse.",
                stage_name,
                max_tokens,
                self.settings.groq_model,
            )
        return choices[0].message.content, finish_reason
