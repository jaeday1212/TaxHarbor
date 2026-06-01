import json
import re
import time
from pathlib import Path
from typing import Any

import requests
from requests.exceptions import ReadTimeout, RequestException

from src.v3_0_settings import settings
from src.v3_0_retriever import IRSRetriever
from src.schemas import RESPONSE_SCHEMA
from src.validator import validate_response
from src.citations import chunk_ids_to_doc_titles


# Substrings that mark an F-1 / nonresident-alien scenario in the user query.
# Detection is intentionally permissive: any one match flips the retriever
# into NR mode (boost 1040-NR / Pub 519 / 8843, demote Pub 17 / resident 1040).
_NR_SIGNALS = (
    "f-1", "f1 ", " f1,", " f1.", "f1 student", "f-1 student",
    "j-1", "j1 ", "j1 student", "j-1 student",
    "nonresident", "non-resident", "nra",
    "1042-s", "1042s",
    "opt", "cpt", "stem opt",
    "treaty", "tax treaty",
    "8843", "1040-nr", "1040nr",
    "scholarship", "fellowship",
    "teaching assistant", "research assistant",
    "international student", "foreign student",
    "visa", "student visa",
)

# Doc-slug substrings matched against title/product/doc_id/chunk_id in the
# retriever's haystack. Boosts pull NR-relevant docs up.
_NR_BOOSTS = (
    "1040-nr", "1040nr",
    "publication-519", "p519", "pub519",
    "8843", "8233",
    "schedule-nec", "schedule-oi", "schedule-a-1040nr",
)

# Exact doc_id matches that are dropped entirely from NR-mode retrieval.
# These are resident-filer docs that consistently mislead the model when the
# scenario is a nonresident F-1 student.
_NR_EXCLUDES = (
    "irs_2025_publication_17",
    "irs_2025_instruction_1040",
    "irs_2025_form_1040",
)

# Anchor docs that MUST appear in NR-mode context, in priority order.
# For each, we run a per-doc semantic search and prepend the best chunk.
_NR_ANCHOR_DOC_IDS: tuple[str, ...] = (
    "irs_2025_form_8843",
    "irs_2025_publication_519",
    "irs_2025_instruction_1040nr",
)

# Extra system-prompt rider injected only when NR mode is detected. Keeps the
# base prompt short for non-NR turns and gives the 3B model strong, specific
# guardrails for the nonresident path.
_NR_PROMPT_RIDER = (
    "\nNONRESIDENT MODE (the user mentioned F-1, J-1, NRA, OPT/CPT, 1042-S, treaty, "
    "8843, scholarship/fellowship, or international/foreign student):\n"
    "- The relevant federal forms are Form 1040-NR, Form 8843, and (if claiming a treaty) Form 8233.\n"
    "- The relevant publication is Publication 519 (U.S. Tax Guide for Aliens).\n"
    "- DO NOT recommend Form 1040 or Form 1040-SR. DO NOT cite Publication 17 or Instructions for Form 1040.\n"
    "- F-1 students who are exempt individuals must file Form 8843 even with zero U.S. income.\n"
    "- Only cite chunk IDs that are present in the [Chunk ID: ...] tags below.\n"
)


def _detect_nonresident(text: str) -> bool:
    t = (text or "").lower()
    return any(sig in t for sig in _NR_SIGNALS)


def _resolve_nr_mode(user_input: str, sticky: bool) -> bool:
    """True if nonresident-mode retrieval should apply to this turn.

    The retrieval corpus skews toward nonresident scenarios (F-1, J-1,
    treaty, OPT/CPT), so NR mode is the default. It only turns off when the
    user explicitly self-identifies as a U.S. citizen or resident alien.
    Once sticky is set, NR mode stays on for the session.
    """

    if sticky:
        return True
    text = (user_input or "").lower()
    resident_signals = (
        "u.s. citizen", "us citizen", "american citizen",
        "green card", "lawful permanent resident", "permanent resident",
        "resident alien", "i am a resident", "i'm a resident",
    )
    if any(s in text for s in resident_signals) and not _detect_nonresident(user_input):
        return False
    return True


def _inject_nr_anchors(
    retriever: "IRSRetriever",
    query: str,
    base_results: list[dict[str, Any]],
    top_k: int,
) -> list[dict[str, Any]]:
    """Force-include one chunk from each NR anchor doc, then dedupe.

    Anchors are placed first so the model sees them at the top of context.
    Final list is capped at top_k (preserving anchors).
    """

    seen: set[str] = set()
    out: list[dict[str, Any]] = []

    for doc_id in _NR_ANCHOR_DOC_IDS:
        hits = retriever.search_in_doc(query=query, doc_id=doc_id, k=1)
        for h in hits:
            cid = str(h.get("chunk_id"))
            if cid and cid not in seen:
                seen.add(cid)
                out.append(h)

    for r in base_results:
        cid = str(r.get("chunk_id"))
        if cid and cid not in seen:
            seen.add(cid)
            out.append(r)

    # Cap to top_k but keep all anchors that fit.
    return out[: max(top_k, len(_NR_ANCHOR_DOC_IDS))]


class ChatAgent:
    """Version 3.0 local RAG chat agent.

    Architecture mapping:
    1. Trigger: CLI calls run(user_input).
    2. Context Assembly: forced stateless FAISS retrieval before every LLM call.
    3. LLM Call: local Ollama /api/chat call using ephemeral context injection.
    4. Validation: strict JSON schema + exact retrieved chunk ID validation.
    5. Control Loop: max 3 self-correction attempts.
    6. Dashboard/Telemetry: every completed, failed, timed-out, or exhausted run is logged.
    7. Final Output: validated JSON dictionary returned to caller.
    """

    def __init__(self):
        self.retriever = IRSRetriever()

        # Permanent memory stores only dialogue summaries.
        # The fresh IRS context is never stored here; it is injected ephemerally per run.
        self.memory: list[dict[str, str]] = []

        # Once any turn is classified as nonresident, stay in NR mode for the
        # remainder of the session. Follow-ups like "do I need to file?" rarely
        # repeat the F-1/NRA keywords, so we must remember the prior context.
        self._nr_sticky: bool = False

        # Strictly reset on every run.
        self.retrieved_chunk_ids: set[str] = set()

        # Kept short and literal for llama3.2:3b. The validator rejects
        # placeholder chunk IDs, so the example must not include any.
        self.system_prompt = (
            "You are TaxHarbor, an IRS-grounded tax assistant for U.S. immigrants and Americans, "
            "with deep coverage of nonresident and F-1 scenarios.\n"
            "You MUST output only one raw JSON object. Do not use markdown. Do not explain outside JSON.\n"
            "Always use \"action\": \"answer\". Never request another search.\n"
            "Use only the IRS CONTEXT provided in the current user message.\n"
            "For source_chunk_ids, copy exact IDs from the [Chunk ID: ...] tags in the current context.\n"
            "Do not invent IRS rules, form requirements, refund amounts, tax owed, or filing conclusions.\n"
            "If facts are missing, put them in missing_information.\n"
            "If the context is insufficient, say so in the summary.\n\n"
            "Required JSON key order:\n"
            "action, reasoning, summary, tax_status, forms_needed, source_chunk_ids, missing_information\n\n"
            "Example shape only:\n"
            "{"
            "\"action\":\"answer\","
            "\"reasoning\":\"The retrieved IRS context says students may need Form 8843 and the user facts indicate F-1 presence. The answer is limited to the cited context.\","
            "\"summary\":\"Based on the retrieved IRS context, your likely federal nonresident filing path includes Form 8843. More facts may be needed before final filing.\","
            "\"tax_status\":\"Likely nonresident alien, subject to substantial presence/exempt-individual review\","
            "\"forms_needed\":[\"Form 8843\"],"
            "\"source_chunk_ids\":[\"copy_an_actual_current_context_chunk_id_here\"],"
            "\"missing_information\":[\"Confirm exact first year in F-1 status if not already provided\"]"
            "}\n\n"
            f"STRICT JSON SCHEMA:\n{json.dumps(RESPONSE_SCHEMA)}"
        )

    def _now_timestamp(self) -> str:
        return time.strftime("%Y-%m-%dT%H:%M:%S")

    def _log_trace(self, trace_data: list[dict[str, Any]], final_status: str | None = None) -> None:
        """Append one run trace to logs/runs.jsonl.

        The dashboard reads this file. We keep all validation retries inside the
        trace list so the dashboard can reconstruct the control loop.
        """

        trace_path = Path(settings.TRACE_PATH)
        trace_path.parent.mkdir(parents=True, exist_ok=True)

        success = any(
            t.get("event") == "finished" and t.get("status") == "valid"
            for t in trace_data
        )

        status = final_status or ("success" if success else "failed")

        record = {
            "timestamp": self._now_timestamp(),
            "status": status,
            "trace": trace_data,
        }

        with trace_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _trim_text(self, text: str, max_chars: int | None = None) -> str:
        if max_chars is None:
            max_chars = int(getattr(settings, "MAX_CHUNK_TEXT_CHARS", 2200))
        text = (text or "").strip()
        if len(text) <= max_chars:
            return text
        return text[:max_chars].rstrip() + " ... [truncated]"

    def _assemble_context(self, results: list[dict[str, Any]]) -> str:
        """Build compact context with exact chunk IDs visible to the model.

        Important: this uses chunk_id first, not doc_id. Chunk-level IDs are the
        IDs the validator should accept.
        """

        self.retrieved_chunk_ids.clear()

        if not results:
            return "No relevant IRS documents found."

        blocks: list[str] = []
        used_chars = 0
        max_chars = int(getattr(settings, "MAX_CONTEXT_CHARS", 7000))

        per_chunk_cap = int(getattr(settings, "MAX_CHUNK_TEXT_CHARS", 2200))

        for r in results:
            chunk_id = str(r.get("chunk_id") or r.get("doc_id") or "Unknown")
            self.retrieved_chunk_ids.add(chunk_id)

            text = self._trim_text(str(r.get("text", "")), max_chars=per_chunk_cap)

            block = (
                f"[Chunk ID: {chunk_id}]\n"
                f"Title: {r.get('title', 'Unknown')}\n"
                f"Product: {r.get('product_number', 'Unknown')}\n"
                f"Tax year: {r.get('tax_year', 'Unknown')}\n"
                f"Page: {r.get('page_start', 'Unknown')}\n"
                f"Text:\n{text}"
            )

            if used_chars + len(block) > max_chars:
                break

            blocks.append(block)
            used_chars += len(block)

        return "\n\n---\n\n".join(blocks) if blocks else "No relevant IRS documents found."

    def _recent_memory(self, max_messages: int = 6) -> list[dict[str, str]]:
        """Keep only recent dialogue so the 3B model is not overloaded."""

        if len(self.memory) <= max_messages:
            return list(self.memory)
        return self.memory[-max_messages:]

    def _build_messages(self, user_input: str, context_text: str) -> list[dict[str, str]]:
        """Create ephemeral prompt for one run.

        The retrieved IRS context exists only in this temporary message list.
        """

        sys_content = self.system_prompt
        if _resolve_nr_mode(user_input, self._nr_sticky):
            sys_content = sys_content + _NR_PROMPT_RIDER

        messages: list[dict[str, str]] = [{"role": "system", "content": sys_content}]
        messages.extend(self._recent_memory())

        messages.append(
            {
                "role": "user",
                "content": (
                    "IRS CONTEXT FOR THIS QUESTION:\n"
                    f"{context_text}\n\n"
                    "USER QUESTION:\n"
                    f"{user_input}\n\n"
                    "Return only the required JSON object. "
                    "Use exact source_chunk_ids from the [Chunk ID: ...] tags above."
                ),
            }
        )

        return messages

    def _ollama_chat(self, messages: list[dict[str, str]]) -> str:
        response = requests.post(
            f"{settings.OLLAMA_BASE_URL}/api/chat",
            json={
                "model": settings.MODEL_NAME,
                "messages": messages,
                "stream": False,
                "format": "json",
                "keep_alive": "30m",
                "options": {
                    "temperature": 0.0,
                    "num_predict": 900,
                    "num_ctx": 4096,
                },
            },
            timeout=240,
        )
        response.raise_for_status()
        return response.json().get("message", {}).get("content", "")

    def _ollama_stream(self, messages: list[dict[str, str]]):
        """Yield message.content deltas from Ollama as they arrive.

        Returns a generator of strings. Caller must accumulate to get full text.
        """

        with requests.post(
            f"{settings.OLLAMA_BASE_URL}/api/chat",
            json={
                "model": settings.MODEL_NAME,
                "messages": messages,
                "stream": True,
                "format": "json",
                "keep_alive": "30m",
                "options": {
                    "temperature": 0.0,
                    "num_predict": 900,
                    "num_ctx": 4096,
                },
            },
            timeout=240,
            stream=True,
        ) as response:
            response.raise_for_status()
            for raw_line in response.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                try:
                    payload = json.loads(raw_line)
                except json.JSONDecodeError:
                    continue
                delta = (payload.get("message") or {}).get("content", "")
                if delta:
                    yield delta
                if payload.get("done"):
                    return

    def _store_memory(self, user_input: str, parsed_data: dict[str, Any]) -> None:
        """Store validated dialogue only.

        We store the validated JSON, not the raw failed attempts.
        """

        self.memory.append({"role": "user", "content": user_input})
        self.memory.append({"role": "assistant", "content": json.dumps(parsed_data, ensure_ascii=False)})

        # Hard cap memory so local 3B inference stays stable.
        if len(self.memory) > 12:
            self.memory = self.memory[-12:]

    def run(self, user_input: str) -> dict[str, Any] | str:
        start_time = time.time()
        loop_trace: list[dict[str, Any]] = []

        # Short-circuit: trivial / off-topic / greeting messages.
        # These cannot be answered with IRS citations, so return a friendly
        # nudge instead of running the validation loop into max-retries.
        cleaned = (user_input or "").strip().lower()
        smalltalk = {
            "hi", "hello", "hey", "yo", "sup", "hola", "good morning",
            "good evening", "good afternoon", "thanks", "thank you", "ty",
            "ok", "okay", "cool", "test", "ping",
        }
        if len(cleaned) < 4 or cleaned in smalltalk:
            return (
                "Hi! I'm TaxHarbor. I answer U.S. federal tax questions for "
                "immigrants and Americans using 2025 IRS sources. "
                "Try asking something like \"Do I need to file if I had no U.S. income?\" "
                "or \"I got a W-2 and a 1042-S, which form do I file?\""
            )

        # ------------------------------------------------------------
        # Box 2: Stateless Retrieval
        # ------------------------------------------------------------
        self.retrieved_chunk_ids.clear()

        nr_mode = _resolve_nr_mode(user_input, self._nr_sticky)
        if nr_mode:
            self._nr_sticky = True
        boosts = list(_NR_BOOSTS) if nr_mode else None
        excludes = list(_NR_EXCLUDES) if nr_mode else None

        try:
            results = self.retriever.search(
                query=user_input,
                k=settings.TOP_K,
                product_boosts=boosts,
                product_excludes=excludes,
            )
        except Exception as exc:
            loop_trace.append(
                {
                    "step": 0,
                    "event": "retrieval_failed",
                    "status": "failed",
                    "error": str(exc),
                    "total_latency_s": round(time.time() - start_time, 2),
                }
            )
            self._log_trace(loop_trace, final_status="failed")
            return f"Retrieval Error: {str(exc)}"

        if nr_mode:
            results = _inject_nr_anchors(
                self.retriever, user_input, results, top_k=settings.TOP_K
            )

        context_text = self._assemble_context(results)

        loop_trace.append(
            {
                "step": 0,
                "event": "context_assembled",
                "mode": "validated",
                "nonresident_mode": nr_mode,
                "chunk_count": len(results),
                "retrieved_chunk_ids": sorted(self.retrieved_chunk_ids),
            }
        )

        # ------------------------------------------------------------
        # Box 3: Ephemeral Context Injection
        # ------------------------------------------------------------
        ephemeral_messages = self._build_messages(user_input, context_text)

        # ------------------------------------------------------------
        # Box 5: Agentic validation/retry loop
        # ------------------------------------------------------------
        max_iterations = 3

        for iteration in range(max_iterations):
            step_num = iteration + 1

            try:
                llm_output = self._ollama_chat(ephemeral_messages)

                loop_trace.append(
                    {
                        "step": step_num,
                        "event": "llm_output_received",
                        "raw_output_chars": len(llm_output or ""),
                    }
                )

                validation = validate_response(llm_output, self.retrieved_chunk_ids)

                if not validation["ok"]:
                    print(
                        f"  [Validator Debug] Loop {step_num} Failed: {validation['error']}",
                        flush=True,
                    )

                    loop_trace.append(
                        {
                            "step": step_num,
                            "event": "validation_failed",
                            "status": "retry",
                            "error": validation["error"],
                        }
                    )

                    allowed_ids = ", ".join(sorted(self.retrieved_chunk_ids)) or "none"

                    # Keep retry instruction short and mechanical for the 3B model.
                    error_feedback = (
                        "Your previous JSON failed validation.\n"
                        f"Validation error: {validation['error']}\n"
                        "Return a corrected JSON object only.\n"
                        "Use action='answer'.\n"
                        "Include all required keys.\n"
                        f"Use only these source_chunk_ids: {allowed_ids}\n"
                        "Do not use placeholder IDs."
                    )

                    ephemeral_messages.append({"role": "assistant", "content": llm_output})
                    ephemeral_messages.append({"role": "user", "content": error_feedback})
                    continue

                parsed_data = validation["parsed"]

                self._store_memory(user_input, parsed_data)

                loop_trace.append(
                    {
                        "step": step_num,
                        "event": "finished",
                        "status": "valid",
                        "total_latency_s": round(time.time() - start_time, 2),
                    }
                )

                self._log_trace(loop_trace, final_status="success")
                return parsed_data

            except ReadTimeout:
                loop_trace.append(
                    {
                        "step": step_num,
                        "event": "llm_timeout",
                        "status": "failed",
                        "error": "Local LLM timed out.",
                        "total_latency_s": round(time.time() - start_time, 2),
                    }
                )
                self._log_trace(loop_trace, final_status="failed")
                return "Agent Error: Local LLM timed out."

            except RequestException as exc:
                loop_trace.append(
                    {
                        "step": step_num,
                        "event": "ollama_request_failed",
                        "status": "failed",
                        "error": str(exc),
                        "total_latency_s": round(time.time() - start_time, 2),
                    }
                )
                self._log_trace(loop_trace, final_status="failed")
                return f"Agent Error: Ollama request failed: {str(exc)}"

            except Exception as exc:
                loop_trace.append(
                    {
                        "step": step_num,
                        "event": "agent_logic_error",
                        "status": "failed",
                        "error": str(exc),
                        "total_latency_s": round(time.time() - start_time, 2),
                    }
                )
                self._log_trace(loop_trace, final_status="failed")
                return f"Agent Logic Error: {str(exc)}"

        # ------------------------------------------------------------
        # Graceful failure after max retries
        # ------------------------------------------------------------
        loop_trace.append(
            {
                "step": max_iterations,
                "event": "max_retries_exceeded",
                "status": "failed",
                "total_latency_s": round(time.time() - start_time, 2),
            }
        )

        self._log_trace(loop_trace, final_status="failed")
        return "Graceful failure: Maximum self-correction loops reached."

    # ------------------------------------------------------------------
    # Simple streaming path: plain-text answer, no validation loop, no memory.
    # ------------------------------------------------------------------
    def run_stream(self, user_input: str):
        """Yield plain-text answer chunks for the UI with low TTFT.

        Pipeline:
          1. Smalltalk short-circuit.
          2. Box 2: Stateless retrieval.
          3. Box 3: Plain-text streamed Ollama call. User sees tokens as they
             arrive (low TTFT) - no validation gate before first token.
          4. Box 4: Lightweight post-stream grounding check. Verifies the
             response mentions at least one retrieved chunk ID OR explicitly
             states the context was insufficient. This is fast, deterministic,
             and runs AFTER the user has already seen the answer.
          5. Box 6: Trace logged with mode="stream", ttft_s, and a
             validation_warning event if grounding check fails.

        Trade-off vs CLI run(): stream mode prioritizes perceived latency
        (TTFT) over schema-strict correctness. CLI run() prioritizes
        schema-strict correctness over TTFT. Same retriever, same model,
        different control policy per consumer.
        """

        start_time = time.time()
        loop_trace: list[dict[str, Any]] = []

        # ---- Smalltalk short-circuit ----
        cleaned = (user_input or "").strip().lower()
        smalltalk = {
            "hi", "hello", "hey", "yo", "sup", "hola", "good morning",
            "good evening", "good afternoon", "thanks", "thank you", "ty",
            "ok", "okay", "cool", "test", "ping",
        }
        if len(cleaned) < 4 or cleaned in smalltalk:
            yield (
                "Hi! I'm TaxHarbor. I answer U.S. federal tax questions for "
                "immigrants and Americans using 2025 IRS sources. "
                "Try asking something like \"Do I need to file if I had no U.S. income?\" "
                "or \"I got a W-2 and a 1042-S, which form do I file?\""
            )
            loop_trace.append(
                {
                    "step": 0,
                    "event": "smalltalk_shortcircuit",
                    "mode": "stream",
                    "total_latency_s": round(time.time() - start_time, 2),
                }
            )
            self._log_trace(loop_trace, final_status="success")
            return

        # ---- Box 2: Retrieval ----
        nr_mode = _resolve_nr_mode(user_input, self._nr_sticky)
        if nr_mode:
            self._nr_sticky = True
        boosts = list(_NR_BOOSTS) if nr_mode else None
        excludes = list(_NR_EXCLUDES) if nr_mode else None

        try:
            results = self.retriever.search(
                query=user_input,
                k=settings.TOP_K,
                product_boosts=boosts,
                product_excludes=excludes,
            )
        except Exception as exc:  # noqa: BLE001
            loop_trace.append(
                {
                    "step": 0,
                    "event": "retrieval_failed",
                    "mode": "stream",
                    "status": "failed",
                    "error": str(exc),
                    "total_latency_s": round(time.time() - start_time, 2),
                }
            )
            self._log_trace(loop_trace, final_status="failed")
            yield f"Retrieval Error: {exc}"
            return

        if nr_mode:
            results = _inject_nr_anchors(
                self.retriever, user_input, results, top_k=settings.TOP_K
            )

        self.retrieved_chunk_ids.clear()
        context_text = self._assemble_context(results)
        cited_ids = sorted(self.retrieved_chunk_ids)
        loop_trace.append(
            {
                "step": 0,
                "event": "context_assembled",
                "mode": "stream",
                "nonresident_mode": nr_mode,
                "chunk_count": len(results),
                "retrieved_chunk_ids": cited_ids,
            }
        )

        # ---- Box 3: Streamed plain-text answer ----
        system_prompt = (
            "You are TaxHarbor, an IRS-grounded tax assistant for U.S. "
            "immigrants and Americans, with deep coverage of nonresident and "
            "F-1 scenarios. Answer in plain English using ONLY the IRS "
            "CONTEXT provided. Be concise and accurate. Never invent rules "
            "or amounts. If the context is insufficient, say so plainly. "
            "When you cite a fact, mention the chunk ID it came from in "
            "parentheses, e.g. (irs_2025_publication_519_p050_c001).\n\n"
            "FORMAT RULES (strict):\n"
            "- Output plain text only. No markdown formatting whatsoever.\n"
            "- Do NOT use **bold**, *italics*, _underscores_, `backticks`, code fences, "
            "headers (#), block quotes (>), tables, or horizontal rules (---).\n"
            "- Do NOT use markdown bullet lists. If you list items, use plain "
            "sentences or numbered lines like '1. item'.\n"
            "- Write as if for a plain-text terminal."
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    f"IRS CONTEXT:\n{context_text}\n\n"
                    f"QUESTION:\n{user_input}"
                ),
            },
        ]

        ttft_s: float | None = None
        full_response_parts: list[str] = []

        try:
            with requests.post(
                f"{settings.OLLAMA_BASE_URL}/api/chat",
                json={
                    "model": settings.MODEL_NAME,
                    "messages": messages,
                    "stream": True,
                    "options": {
                        "temperature": 0.0,
                        "num_predict": 700,
                        "num_ctx": 4096,
                    },
                },
                timeout=240,
                stream=True,
            ) as response:
                response.raise_for_status()
                for raw_line in response.iter_lines(decode_unicode=True):
                    if not raw_line:
                        continue
                    try:
                        payload = json.loads(raw_line)
                    except json.JSONDecodeError:
                        continue
                    delta = (payload.get("message") or {}).get("content", "")
                    if delta:
                        if ttft_s is None:
                            ttft_s = round(time.time() - start_time, 3)
                        full_response_parts.append(delta)
                        yield self._strip_markdown(delta)
                    if payload.get("done"):
                        break
        except RequestException as exc:
            loop_trace.append(
                {
                    "step": 1,
                    "event": "ollama_request_failed",
                    "mode": "stream",
                    "status": "failed",
                    "error": str(exc),
                    "total_latency_s": round(time.time() - start_time, 2),
                }
            )
            self._log_trace(loop_trace, final_status="failed")
            yield f"\n\nAgent Error: Ollama request failed: {exc}"
            return

        # ---- Box 4: Lightweight post-stream grounding check ----
        full_response = "".join(full_response_parts)
        grounding = self._check_grounding(full_response, cited_ids)

        if not grounding["ok"]:
            loop_trace.append(
                {
                    "step": 1,
                    "event": "validation_warning",
                    "mode": "stream",
                    "warning": grounding["reason"],
                }
            )
            # Grounding warning is recorded in the trace (and surfaced in the
            # dashboard), but intentionally NOT streamed to the chat UI to
            # avoid alarming users with internal QA signal.

        # Only show a source pointer for lookup-style questions where the
        # retriever returned chunks AND the model actually used the context.
        # Non-lookup turns (small talk, follow ups answered from prior
        # context, or graceful "I don't understand / context is insufficient"
        # declines) get no Sources footer at all - citing IRS docs on a
        # non-answer is misleading.
        declined = grounding.get("reason") == "model declined gracefully"
        # Allowlist: only attach Sources when the response actually reads
        # like a grounded tax answer (mentions a form/pub, a tax concept,
        # or a dollar/percent figure). This prevents the footer from
        # appearing on clarification prompts, smalltalk fallthroughs, or
        # any other non-answer that slipped past the decline detector.
        looks_like_answer = bool(
            re.search(
                r"(form\s*\d|pub(?:lication)?\s*\d|schedule\s+[a-z0-9]|"
                r"1040(?:-nr)?|8843|w[- ]?2|w[- ]?4|1099|i?tin|ssn|"
                r"resident\s+alien|nonresident|substantial\s+presence|"
                r"exempt\s+individual|tax\s+treaty|filing\s+status|"
                r"standard\s+deduction|itemized|withhold|fica|"
                r"effectively\s+connected|fdap|tax\s+return|"
                r"income\s+tax|tax\s+guide|file\s+a\s+(?:u\.?s\.?\s+)?return|"
                r"required\s+to\s+file|not\s+required\s+to\s+file|"
                r"\$\s?\d|\d{1,3}\s?%)",
                full_response,
                re.IGNORECASE,
            )
        )
        if cited_ids and not declined and looks_like_answer:
            doc_titles = chunk_ids_to_doc_titles(cited_ids)
            yield "\n\nSources: " + "; ".join(doc_titles)

        wall_clock = round(time.time() - start_time, 3)
        loop_trace.append(
            {
                "step": 1,
                "event": "finished",
                "mode": "stream",
                "status": "valid" if grounding["ok"] else "warning",
                "response_chars": len(full_response),
                "ttft_s": ttft_s,
                "total_latency_s": ttft_s,
                "wall_clock_s": wall_clock,
            }
        )
        self._log_trace(loop_trace, final_status="success")

    # Stripping is applied per delta. Markdown tokens that span deltas (e.g.,
    # the model emits "**" then "bold" then "**" in three chunks) are still
    # cleaned because we strip the marker characters wherever they appear.
    _MD_INLINE_RE = re.compile(r"(\*\*|__|`+|~~)")
    _MD_LINE_PREFIX_RE = re.compile(r"^\s{0,3}(?:#{1,6}\s+|>\s+|[-*+]\s+|\d+\.\s+)", re.MULTILINE)
    _MD_HRULE_RE = re.compile(r"^\s*(?:-{3,}|\*{3,}|_{3,})\s*$", re.MULTILINE)

    @classmethod
    def _strip_markdown(cls, text: str) -> str:
        """Remove common markdown markers so plain text reaches the UI.

        Cheap, regex-only, streaming-safe (operates on each delta in
        isolation). Preserves wording, punctuation, and parentheses (so chunk
        IDs in (parens) still survive). Does not try to be a full markdown
        parser.
        """

        if not text:
            return text
        out = cls._MD_HRULE_RE.sub("", text)
        out = cls._MD_LINE_PREFIX_RE.sub("", out)
        out = cls._MD_INLINE_RE.sub("", out)
        # Remove single-character emphasis only when it clearly wraps a word,
        # to avoid eating asterisks/underscores in normal prose.
        out = re.sub(r"(?<![A-Za-z0-9])[*_]([^*_\n]+?)[*_](?![A-Za-z0-9])", r"\1", out)
        return out

    @staticmethod
    def _check_grounding(response_text: str, cited_ids: list[str]) -> dict[str, Any]:
        """Lightweight, deterministic grounding check for streamed answers.

        Passes if either:
          - the response mentions at least one of the retrieved chunk IDs, OR
          - the response explicitly acknowledges insufficient context.

        Fails (with a reason) otherwise. Intentionally cheap so it adds
        ~0ms to wall-clock latency and never blocks streaming.
        """

        text = (response_text or "").lower()

        if not text.strip():
            return {"ok": False, "reason": "Empty response."}

        insufficient_phrases = [
            "insufficient context",
            "not enough information",
            "context is insufficient",
            "context doesn't seem sufficient",
            "context does not seem sufficient",
            "context doesn't appear sufficient",
            "context does not appear sufficient",
            "doesn't seem sufficient",
            "does not seem sufficient",
            "cannot answer",
            "can't answer",
            "i don't have",
            "i do not have",
            "not provided in the context",
            "not in the provided",
            "no relevant",
            "i'm not sure i can help",
            "not sure i can help",
            "don't understand the input",
            "do not understand the input",
            "please rephrase",
            "could you please provide more information",
            "could you clarify",
            "could you please clarify",
            "provide more information or clarify",
        ]
        if any(p in text for p in insufficient_phrases):
            return {"ok": True, "reason": "model declined gracefully"}

        if cited_ids and any(cid.lower() in text for cid in cited_ids):
            return {"ok": True, "reason": "response cites at least one retrieved chunk"}

        return {
            "ok": False,
            "reason": (
                "Response does not cite any retrieved IRS chunk and does not "
                "acknowledge missing context."
            ),
        }
