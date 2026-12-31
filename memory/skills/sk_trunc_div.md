# Truncate division toward zero

- **ID:** `sk_trunc_div`
- **Domain:** `coding`
- **Triggers:** truncat, toward zero, postfix, rpn, division
- **Source:** `pi_cod_01_postmortem` (2026-12-28T10:16:33+00:00)

In Python, // floors toward -infinity (-7 // 2 == -4). To truncate toward zero, ALWAYS use int(a / b) so -7/2 == -3 and 7/-2 == -3.
