"""A model-driven agent: a tool-using language model drives a CaseSession.

It uses the official Anthropic Python SDK (`pip install conductor[agent]`). By default it talks to a
local model served by Ollama, which accepts the same Messages API at http://localhost:11434, so it
runs free and offline and no case data leaves the machine. The same code talks to Claude with
base_url=None and an API key in the ANTHROPIC_API_KEY environment variable.

The loop is written out by hand (not the SDK's tool runner) because the session does its own budget,
checks and logging, and because a local server may not support the runner's beta features. The
session enforces every safety rule, so the model can't do more harm than the tools allow.
"""

from __future__ import annotations

import json
import time

from conductor.agent.session import TOOLS, CaseSession

OLLAMA_URL = "http://localhost:11434"

# Local models the lab has approved. Lab policy: no models from Chinese developers (Qwen, DeepSeek, GLM,
# Kimi, ...), so this is an allowlist rather than a blocklist: a fine-tune of a blocked model can carry any
# name. Only official Ollama library names are listed; community re-uploads ("user/model") are refused.
APPROVED_LOCAL_MODELS = ("inkling-2-mini",)  # Thinking Machines (US), Apache 2.0
DEFAULT_MODEL = "inkling-2-mini"


def check_local_model(model: str) -> str | None:
    """None if `model` (an Ollama name, with or without a :tag) is approved, else the reason it is not."""
    if model.split(":", 1)[0].lower() in APPROVED_LOCAL_MODELS:
        return None
    return (f"model {model!r} is not on the approved list ({', '.join(APPROVED_LOCAL_MODELS)}). Lab policy: "
            "no models from Chinese developers, and official Ollama library models only. To approve another "
            "model, add it to APPROVED_LOCAL_MODELS in conductor/agent/model.py.")

SYSTEM = """You review automatic quality-control (QC) findings on a CT angiography vessel mask (the \
common carotid arteries and the aortic arch branches). QC found problems; some it is unsure about. Your job: \
look at the evidence with the tools, fix what is clearly fixable on the draft, and finish with one decision.

Finding kinds: gap = the mask misses a piece of vessel that the CT shows (bridge it); occlusion = the CT is \
dark in the break, the artery may really be blocked (never fill it); stray_piece = a blob that is not part of \
the vessel (delete it); missing_branch = an expected artery is absent (add it from the anatomy map).

How to read look_at_break: brightness is a fraction of the vessel next to the break. About 1.0 = contrast \
flows through, a gap. Below 0.5 = dark, possibly blocked. In between is uncertain. The anatomy_path follows \
the artery as an anatomy model drew it and is better than the straight line when the vessel curves.

Rules:
- Work only through the tools. Edits change a draft; run check_draft after editing.
- Before acting on a finding with doubts, look at it (look_at_break for a gap, look_at_location otherwise).
  An unsure gap may only be bridged where that look shows it clearly bright (median at least 0.7x, no
  stretch below 0.5); the tools refuse anything else.
- When a tool refuses, read why and do what it says: if it asks you to look first, look, then try again on
  the path the look shows clearly bright (the straight line or the anatomy path, whichever qualifies).
  A refusal is not a reason to give up.
- A wrong repair is worse than asking a person. Finish with needs_person only after you have looked and
  the evidence is still not clear, or the tools refuse every clear option.
- Never try to fill an occlusion or a dark break; finish with possible_occlusion when that is what is left.
- Finish as 'repaired' only after a check_draft that found nothing left.
- Be brief. Call finish exactly once, with a two or three sentence summary that cites the numbers."""


def model_agent(session: CaseSession, client, model: str, max_turns: int = 20, max_tokens: int = 4096,
                reminders: int = 2) -> dict:
    """Let `model` drive the session until it finishes (or runs out of turns). Returns usage numbers."""
    findings = session.call("list_findings")
    messages = [{"role": "user", "content": "QC findings for this case:\n" + json.dumps(findings, indent=1)
                 + "\n\nInvestigate the unsure ones, repair what is clear, then call finish."}]
    usage = {"model_calls": 0, "input_tokens": 0, "output_tokens": 0, "no_tool_turns": 0, "seconds": 0.0}
    t0 = time.time()
    for _ in range(max_turns):
        response = client.messages.create(model=model, max_tokens=max_tokens, system=SYSTEM, tools=TOOLS,
                                          messages=messages)
        usage["model_calls"] += 1
        usage["input_tokens"] += getattr(response.usage, "input_tokens", 0) or 0
        usage["output_tokens"] += getattr(response.usage, "output_tokens", 0) or 0
        messages.append({"role": "assistant", "content": response.content})
        calls = [b for b in response.content if b.type == "tool_use"]
        if not calls:  # the model stopped without finishing: remind it, a limited number of times
            usage["no_tool_turns"] += 1
            if usage["no_tool_turns"] > reminders:
                break
            messages.append({"role": "user", "content": "Please continue with the tools, and end by calling finish."})
            continue
        results = []
        for block in calls:
            result = session.call(block.name, dict(block.input or {}))
            results.append({"type": "tool_result", "tool_use_id": block.id, "content": json.dumps(result, default=str),
                            **({"is_error": True} if "error" in result else {})})
        messages.append({"role": "user", "content": results})
        if session.decision is not None:
            break
    usage["seconds"] = round(time.time() - t0, 1)
    return usage


def make_client(base_url: str | None = OLLAMA_URL):
    """An Anthropic SDK client: a local Ollama server by default, or Claude with base_url=None."""
    import anthropic

    if base_url is None:
        return anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
    return anthropic.Anthropic(base_url=base_url, api_key="ollama")  # Ollama needs a key, but ignores it
