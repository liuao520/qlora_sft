# Jeopardy Answer Generation — V2 Optimization Report

> Generated: 20260512_133126 | Method: Improved Instruction + BootstrapFewShot

---

## Instruction Changes

V1 instruction was generic: "Think step by step, identify keywords, recall answer".

V2 instruction adds:

- Explicit Jeopardy convention rules (concise forms, articles, apostrophes, abbreviations)

- "Match the most commonly accepted short form" directive

- Preserve apostrophes in standard spelling

- Use abbreviations when that is the standard form


## Results Comparison

| Phase | accuracy | partial_match | effective_score |
|-------|----------|---------------|-----------------|
| v1_zero_shot | 0.645 | 0.195 | 0.743 |
| v2_zero_shot | 0.665 | 0.150 | 0.740 |
| v2_bootstrap_6demos | 0.675 | 0.180 | 0.765 |
| v2_bootstrap_8demos | 0.670 | 0.185 | 0.762 |

## Conclusion

- **Best phase**: v2_bootstrap_6demos
- **Best effective_score**: 0.765 (v1 was 0.743, delta: +0.022)
- **Best accuracy**: 0.675 (v1 was 0.645)