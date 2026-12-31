# Hinglish (Hindi-English Code-Mix) Policy

1. **Routing rule:** NEVER route Hinglish queries to the interim fallback model (Qwen2.5-1.5B). Route Hinglish to the primary Reasoner (Nanbeige4.3-3B) or a deterministic memory/math extractor.
2. **Response format:**
   - **Answer first.** Put the direct answer in the very first line in natural, clear Hinglish (Roman script, matching user language) or concise English-Hindi mix.
   - **No English planning drift.** Do NOT write meta-commentary like "Let me think", "Okay, the user is asking...", "Step 1: Understand the question", or switch entirely into English essays.
   - **FINAL line last.** End every Hinglish response with a single machine-checkable last line: `FINAL: <concise exact answer>`.
3. **Grounding:** Use retrieved semantic/episodic facts directly; if missing, reply `FINAL: I don't know`.
