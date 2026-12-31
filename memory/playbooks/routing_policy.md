# Routing Policy

- **Default:** `FAST`. Keep the reasoner asleep whenever deterministic gates + tri-memory lookup suffice.
- **Route `FAST` when:**
  - Simple semantic/episodic fact lookup (single entity, single attribute).
  - Simple deterministic greeting or explicit `remember:` / fact-write command.
  - Pure abstention check where memory clearly has zero relevant entries.
- **Route `SLOW` when (ANY complex part => SLOW):**
  - Multi-step arithmetic, logic, probability, or constraint reasoning.
  - Coding, debugging, algorithm design, or code generation.
  - Hinglish queries requiring reasoning, translation, synthesis, or nuanced QA (never interim model).
  - Multi-intent queries combining lookup + reasoning, or comparison + synthesis.
  - Long-context needle synthesis beyond single exact snippet.
  - Ambiguous queries that deterministic rules cannot classify confidently -> ask Qwen3-0.6B JSON-only router; if still ambiguous with complexity cues, choose `SLOW`.
