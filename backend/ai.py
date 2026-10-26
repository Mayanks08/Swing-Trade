"""AI qualitative layer (text only). Numbers are never produced here.

Best-effort: if the LLM fails or is slow, callers keep the deterministic text.
Calls the Anthropic Messages API directly; disabled when ANTHROPIC_API_KEY is unset.
"""

import os

import httpx

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")
AI_MODEL = os.environ.get("AI_MODEL", "claude-sonnet-5-5")

SYSTEM = (
    "You are a disciplined Indian equity swing-trading analyst. "
    "You ONLY write short qualitative explanations. You never invent numbers; "
    "use only the numbers given to you. Be concise, factual, no hype, no advice to 'buy now'."
)


async def why_selected(setup: dict) -> list[str] | None:
    if not ANTHROPIC_API_KEY:
        return None
    try:
        facts = (
            f"Stock {setup['symbol']} ({setup['name']}), sector {setup['sector']}. "
            f"CMP {setup['cmp']}, 20EMA {setup['ema20']}, extension {setup['extension']}%, gap {setup['gap']}%, "
            f"RSI {setup['rsi14']}, R:R 1:{setup['rr']}, entry {setup['entry_low']}-{setup['entry_high']}, "
            f"SL {setup['stop_loss']}, T1 {setup['t1']}, T2 {setup['t2']}. "
            f"Market regime {setup['regime']}, sector strength {setup['sector_strength']}, "
            f"reversal risk {setup['reversal_risk']}, route {setup['route']}, status {setup['final_status']}."
        )
        prompt = (
            facts
            + " Write exactly 3 short bullet lines (max 14 words each) explaining why this setup is validated. "
            "Return only the 3 lines, no numbering, no preface."
        )
        async with httpx.AsyncClient(timeout=20) as client:
            r = await client.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": ANTHROPIC_API_KEY,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={
                    "model": AI_MODEL,
                    "max_tokens": 300,
                    "system": SYSTEM,
                    "messages": [{"role": "user", "content": prompt}],
                },
            )
        r.raise_for_status()
        resp = "".join(b.get("text", "") for b in r.json().get("content", []))
        lines = [l.strip("-• ").strip() for l in str(resp).splitlines() if l.strip()]
        lines = [l for l in lines if len(l) > 3][:4]
        return lines or None
    except Exception:
        return None


async def enrich_setups(setups: list[dict]) -> None:
    for s in setups:
        lines = await why_selected(s)
        if lines:
            s["why_selected"] = lines
            s["why_source"] = "ai"
