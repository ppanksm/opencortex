# Unknown & Hallucination Gate Policy

- Trigger abstention (`I don't know`) when:
  1. The query asks for a private, local, or entity-specific fact (e.g., someone's address, secret code, internal port, project codename, server password, unpublished date) that is NOT present in semantic memory, episodic memory, or the user prompt.
  2. The query asks about a clearly fictional or unrecorded item with no supporting memory evidence.
  3. Retrieved memory similarity is below threshold AND no deterministic derivation applies.
- When abstaining, keep the answer short and explicit: start with `I don't know` and briefly name what fact is missing.
- Never guess numbers, passwords, names, or URLs.
