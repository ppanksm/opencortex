# Hinglish discount final price

- **ID:** `sk_hinglish_discount`
- **Domain:** `hinglish`
- **Triggers:** discount, kitne, final, rupaye, sale, bache
- **Source:** `hv2_01_postmortem` (2026-12-28T10:16:33+00:00)

When a Hinglish query asks final payable price after X% discount, compute price * (1 - X/100) via CALC or PYTHON — do NOT return the discount amount alone.
