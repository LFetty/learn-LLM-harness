#!/usr/bin/env python3
"""researcher — a deliberately tiny DEEP RESEARCH agent for self-hosted models.

This is the teaching sibling of `minion` (a tiny coding agent). The agent loop
is identical — model -> tool call -> observation -> repeat. The only things that
change to turn "coding agent" into "research agent" are:

  1. The TOOLS. Instead of read_file/write_file/run_bash we give it two web
     primitives:  web_search(query)  and  fetch_url(url).
  2. The CONTROL FLOW. A coding agent stops when the code runs. A research
     agent needs a shape: PLAN -> RESEARCH each sub-question -> SYNTHESIZE.
     That plan/synthesize scaffold is what makes research "deep" rather than
     a single search.

One file, two deps (`openai`, `tavily-python`). Points at any OpenAI-compatible
endpoint (vLLM / llama.cpp / SGLang), exactly like minion.

  pip install openai tavily-python
  export MINION_BASE_URL=http://localhost:8080/v1   # your served model
  export MINION_MODEL=your-model-name
  export MINION_API_KEY=sk-noop                     # local servers ignore it
  export TAVILY_API_KEY=tvly-...                    # free tier: 1000/mo, no card
  python researcher.py "your research question here"

If you omit the question on the CLI it will prompt for one.

NOTE FOR STUDENTS: this is intentionally ~350 lines and single-agent. Real
deep-research systems (e.g. OpenAI/Anthropic/Perplexity) add: parallel
sub-agents with isolated contexts, citation tracking, reflection/critique
passes, and source dedup/ranking. The skeleton here is the part that's the
same everywhere.
"""

import json
import os
import sys
import time

from openai import OpenAI, APIConnectionError

# tavily-python wraps the HTTP API; you could just as easily use requests.
try:
    from tavily import TavilyClient
except ImportError:
    print("Missing dep. Run: pip install tavily-python")
    sys.exit(1)

# --- config -----------------------------------------------------------------
client = OpenAI(
    base_url=os.environ.get("MINION_BASE_URL", "http://localhost:8080/v1"),
    api_key=os.environ.get("MINION_API_KEY", "sk-noop"),
)


def resolve_model():
    """MINION_MODEL if set, else ask the server what it's serving (same as minion)."""
    if os.environ.get("MINION_MODEL"):
        return os.environ["MINION_MODEL"]
    try:
        return client.models.list().data[0].id
    except Exception:
        return "local-model"


MODEL = resolve_model()

_tavily_key = os.environ.get("TAVILY_API_KEY")
if not _tavily_key:
    print("Set TAVILY_API_KEY (free at tavily.com — 1000 searches/mo, no card).")
    sys.exit(1)
tavily = TavilyClient(api_key=_tavily_key)

# --- ANSI (same palette as minion, trimmed) ---------------------------------
DIM, CYAN, GREEN, YELLOW, RED, BOLD, RESET = (
    "\033[2m", "\033[36m", "\033[32m", "\033[33m", "\033[31m", "\033[1m", "\033[0m",
)

# --- tools ------------------------------------------------------------------
# Two web primitives. This is THE difference from minion's local file tools.
# Notice the shape is identical: a plain function that returns a string the
# model will read back as an "observation".

def web_search(query, max_results=5, **_):
    """Search the web. Returns a compact, model-friendly list of hits."""
    try:
        resp = tavily.search(query=query, max_results=max_results,
                             search_depth="basic")  # 1 credit/call on free tier
    except Exception as e:
        return f"ERROR: search failed: {type(e).__name__}: {e}"
    hits = resp.get("results", [])
    if not hits:
        return "No results."
    lines = []
    for i, h in enumerate(hits, 1):
        # title + url + the short snippet Tavily extracts (already LLM-clean)
        snippet = (h.get("content") or "").strip().replace("\n", " ")
        if len(snippet) > 300:
            snippet = snippet[:300] + "..."
        lines.append(f"[{i}] {h.get('title','(no title)')}\n    {h.get('url','')}\n    {snippet}")
    return "\n".join(lines)


def fetch_url(url, **_):
    """Pull the cleaned text of one page. Lets the model read past the snippet."""
    try:
        resp = tavily.extract(urls=[url])  # extraction; ~1 credit per 5 urls
    except Exception as e:
        return f"ERROR: fetch failed: {type(e).__name__}: {e}"
    results = resp.get("results", [])
    if not results:
        return f"ERROR: could not extract {url}"
    text = (results[0].get("raw_content") or "").strip()
    # Truncate hard — one page can otherwise blow the whole context window.
    # (The model still gets enough to judge relevance and pull facts.)
    if len(text) > 6000:
        text = text[:6000] + f"\n... [truncated, {len(text)-6000} more chars]"
    return text or "ERROR: empty page"


DISPATCH = {"web_search": web_search, "fetch_url": fetch_url}

TOOLS = [
    {"type": "function", "function": {
        "name": "web_search",
        "description": "Search the web for a query. Returns titles, URLs, and snippets.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"},
            "max_results": {"type": "integer"}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "fetch_url",
        "description": "Fetch the full cleaned text of a single web page by URL.",
        "parameters": {"type": "object", "properties": {
            "url": {"type": "string"}}, "required": ["url"]}}},
]

# The text-fallback contract, same as minion: models without native tool
# calling can emit <tool_call>{...}</tool_call> and we'll parse it out.
RESEARCH_SYSTEM = """You are a research agent. You answer a sub-question by using web tools.
Use web_search to find sources, then fetch_url to read the promising ones before concluding.
Take one concrete step at a time. Prefer primary/original sources over aggregators.
Always note which URL a fact came from.

If your runtime does NOT support native tool calls, emit a call as text exactly like:
<tool_call>{"name": "web_search", "arguments": {"query": "..."}}</tool_call>
Emit nothing after a tool call; wait for the Observation. When the sub-question is
answered, reply in plain prose with the finding and its source URLs."""

# --- text-fallback parsing (verbatim from minion) ---------------------------
import re
TOOL_TAG = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def parse_text_calls(content):
    calls = []
    for m in TOOL_TAG.finditer(content or ""):
        try:
            obj = json.loads(m.group(1))
            calls.append((obj["name"], obj.get("arguments", {})))
        except (json.JSONDecodeError, KeyError):
            pass
    return calls


def run_tool(name, args):
    fn = DISPATCH.get(name)
    if not fn:
        return f"ERROR: unknown tool {name}"
    preview = json.dumps(args)
    if len(preview) > 120:
        preview = preview[:117] + "..."
    print(f"{CYAN}  ┌─ {name}{RESET} {DIM}{preview}{RESET}")
    try:
        result = fn(**args)
    except Exception as e:
        result = f"ERROR: {type(e).__name__}: {e}"
    shown = result if len(result) < 600 else result[:600] + f"\n  ... [{len(result)-600} more chars]"
    for line in shown.splitlines():
        print(f"{CYAN}  │ {RESET}{DIM}{line}{RESET}")
    print(f"{CYAN}  └─{RESET}")
    return result


# --- one model turn (non-streaming, for simplicity) -------------------------
# minion streams token-by-token with a fancy spinner; here we keep it blocking
# so the research *control flow* is the only thing students have to track.
# Returns (final_text, made_tool_calls).

def model_turn(messages):
    try:
        resp = client.chat.completions.create(
            model=MODEL, messages=messages, tools=TOOLS, stream=False)
    except APIConnectionError:
        print(f"{RED}  ✗ can't reach {client.base_url} — is the model server up?{RESET}")
        return "", False
    except Exception:
        # server may reject tools= → retry text-protocol fallback (minion does this too)
        try:
            resp = client.chat.completions.create(
                model=MODEL, messages=messages, stream=False)
        except Exception as e:
            print(f"{RED}  ✗ API error: {type(e).__name__}: {e}{RESET}")
            return "", False

    msg = resp.choices[0].message
    text = msg.content or ""

    # native tool-call path
    if msg.tool_calls:
        messages.append({"role": "assistant", "content": text or None,
                         "tool_calls": [
                             {"id": tc.id, "type": "function",
                              "function": {"name": tc.function.name,
                                           "arguments": tc.function.arguments}}
                             for tc in msg.tool_calls]})
        for tc in msg.tool_calls:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            messages.append({"role": "tool", "tool_call_id": tc.id,
                             "content": run_tool(tc.function.name, args)})
        return text, True

    # text-fallback path
    calls = parse_text_calls(text)
    if calls:
        messages.append({"role": "assistant", "content": text})
        obs = [f"Observation ({n}): {run_tool(n, a)}" for n, a in calls]
        messages.append({"role": "user", "content": "\n".join(obs)})
        return text, True

    # no tools → this is the model's final prose answer for this turn
    messages.append({"role": "assistant", "content": text})
    return text, False


def run_research_loop(seed_messages, max_steps=8, label=""):
    """The minion-style agent loop: keep turning until the model stops calling
    tools (or we hit the step budget). Returns the final assistant text."""
    messages = seed_messages
    final = ""
    for step in range(max_steps):
        text, used_tools = model_turn(messages)
        if text.strip():
            final = text
        if not used_tools:
            break  # model gave a prose answer with no tool call → done
        print(f"{DIM}  · {label} step {step+1}/{max_steps} done{RESET}")
    return final


# ============================================================================
# THE DEEP-RESEARCH SCAFFOLD
# This is the part minion does NOT have. Three phases:
#   PLAN      — break the big question into sub-questions
#   RESEARCH  — run the agent loop once per sub-question
#   SYNTHESIZE — fold the findings into one cited answer
# ============================================================================

def plan(question, max_subq=4):
    """Ask the model to decompose the question into sub-questions (JSON list)."""
    prompt = (
        "Break the user's research question into 2-4 focused sub-questions that, "
        "answered together, fully address it. Respond with ONLY a JSON array of "
        f'strings, e.g. ["...", "..."]. Question: {question}')
    try:
        resp = client.chat.completions.create(
            model=MODEL, messages=[{"role": "user", "content": prompt}], stream=False)
        text = (resp.choices[0].message.content or "").strip()
    except Exception as e:
        print(f"{RED}  ✗ planning failed: {e}; falling back to single question{RESET}")
        return [question]
    # defensive parse — pull the first JSON array out of whatever it returned
    m = re.search(r"\[.*\]", text, re.DOTALL)
    if m:
        try:
            subs = json.loads(m.group(0))
            subs = [str(s) for s in subs if str(s).strip()][:max_subq]
            if subs:
                return subs
        except json.JSONDecodeError:
            pass
    return [question]  # fall back: treat the whole thing as one sub-question


def research_subquestion(subq):
    """Run the agent loop on ONE sub-question with its own fresh message list.
    Fresh context per sub-question = the (single-agent) version of the
    'isolated sub-agent' pattern real systems use."""
    seed = [
        {"role": "system", "content": RESEARCH_SYSTEM},
        {"role": "user", "content": f"Research this sub-question and report findings with sources:\n{subq}"},
    ]
    return run_research_loop(seed, max_steps=6, label="research")


def synthesize(question, findings):
    """Fold all sub-question findings into one final, cited answer."""
    blob = "\n\n".join(f"### Sub-question: {sq}\n{fa}" for sq, fa in findings)
    prompt = (
        "Using ONLY the research findings below, write a clear, well-structured "
        "answer to the user's original question. Cite source URLs inline. If the "
        "findings conflict or are incomplete, say so honestly.\n\n"
        f"ORIGINAL QUESTION: {question}\n\nFINDINGS:\n{blob}")
    try:
        resp = client.chat.completions.create(
            model=MODEL, messages=[{"role": "user", "content": prompt}], stream=False)
        return (resp.choices[0].message.content or "").strip()
    except Exception as e:
        return f"(synthesis failed: {e})\n\nRaw findings:\n{blob}"


def deep_research(question):
    print(f"\n{BOLD}Research question:{RESET} {question}\n")

    print(f"{YELLOW}━━ PHASE 1: PLAN ━━{RESET}")
    subqs = plan(question)
    for i, sq in enumerate(subqs, 1):
        print(f"  {i}. {sq}")

    print(f"\n{YELLOW}━━ PHASE 2: RESEARCH ━━{RESET}")
    findings = []
    for i, sq in enumerate(subqs, 1):
        print(f"\n{BOLD}Sub-question {i}/{len(subqs)}:{RESET} {sq}")
        answer = research_subquestion(sq)
        findings.append((sq, answer))

    print(f"\n{YELLOW}━━ PHASE 3: SYNTHESIZE ━━{RESET}")
    report = synthesize(question, findings)
    print(f"\n{GREEN}{BOLD}═══ FINAL REPORT ═══{RESET}\n")
    print(report)
    print()
    return report


def main():
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
    else:
        question = input("Research question: ").strip()
    if not question:
        print("No question given.")
        return
    t0 = time.time()
    deep_research(question)
    print(f"{DIM}done in {time.time()-t0:.1f}s · model={MODEL}{RESET}")


if __name__ == "__main__":
    main()
