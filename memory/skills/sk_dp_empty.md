# Empty string and empty list DP guard

- **ID:** `sk_dp_empty`
- **Domain:** `coding`
- **Triggers:** word_break, segment, empty string, word_dict, dp
- **Source:** `pi_cod_02_postmortem` (2026-12-28T10:16:33+00:00)

Initialize dp[0] = True and handle empty string/empty dictionary cleanly before looping. Include assert fn("", []) and assert fn("", ["a"]) in tests.
