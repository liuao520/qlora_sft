# Jeopardy Answer Generation — Prompt Optimization Report

> Generated: 20260511_202125 | Method: DSPy MIPROv2 | Model: ep-20260113115920-pmp69

---

## 1. Dataset Overview

| Item | Value |
|------|-------|
| Task | Jeopardy Answer Generation |
| Total examples | 5499 |
| Unique answers | 4768 |
| Held-out test | 500 |
| Task definition | You will be given a trivia clue, and the category it belongs to. You should answ... |

### Data Splits

| Split | Count |
|-------|-------|
| train | 3849 |
| val | 824 |
| test | 826 |
| held_out_test | 500 |

## 2. Optimization Pipeline

```

Phase 0: Zero-shot baseline → Phase 1: BootstrapFewShot → Phase 2: MIPROv2 → Phase 3: Test evaluation

  (original prompt)            (few-shot bootstrapping)       (instruction+demo search)   (final evaluation)

```


## 3. Metrics Comparison

### Validation Set

| Phase | accuracy | partial_match | effective_score |
|-------|----------|---------------|-----------------|
| zero_shot | 0.645 | 0.195 | 0.743 |
| baseline_bootstrap | 0.640 | 0.185 | 0.733 |
| miprov2_optimized | 0.645 | 0.195 | 0.743 |

### Held-out Test Set

| accuracy | partial_match | effective_score |
|----------|---------------|-----------------|
| 0.000 | 0.000 | 0.000 |

### Zero-shot → MIPROv2 Improvement

| Metric | Zero-shot | MIPROv2 | Delta |
|--------|-----------|---------|-------|
| accuracy | 0.645 | 0.645 | +0.000 |
| partial_match_rate | 0.195 | 0.195 | +0.000 |
| effective_score | 0.743 | 0.743 | +0.000 |

## 4. Prompt Evolution

### Phase 0: zero_shot [None]

**System Instructions:**

```
You are a Jeopardy! trivia expert. Given a category and a clue,
provide the best answer that fits the category and is described by the clue.

Think step by step:
1. Identify the key information and constraints in the clue
2. Consider what category the answer belongs to
3. Recall the specific person, place, thing, or concept that matches
4. Give your answer in all lowercase letters
```

**Few-shot examples:** None


### Phase 1: baseline_bootstrap [BootstrapFewShot]

**System Instructions:**

```
You are a Jeopardy! trivia expert. Given a category and a clue,
provide the best answer that fits the category and is described by the clue.

Think step by step:
1. Identify the key information and constraints in the clue
2. Consider what category the answer belongs to
3. Recall the specific person, place, thing, or concept that matches
4. Give your answer in all lowercase letters
```

**Few-shot examples (4):**

- **Example 1** [shot]: Category: WEIGHTS & MEASURES 
Clue: 1.5 ounces is equal to a jigger or one of these units--but Bartender, a little extra...
- **Example 2** [ray allen]: Category: FISHY SPORTSMEN 
Clue: This former UConn guard got a change of scenery in 2007 & won a championship ring with ...
- **Example 3** [eric clapton]: Category: ROCK OF AGELESS 
Clue: He's lasted long enough to be inducted into the Rock & Roll Hall of Fame 3 times, the f...
- **Example 4** [black sabbath]: Category: ROCK'S FRONTMEN & WOMEN 
Clue: Ozzy Osbourne...

### Phase 2: miprov2_optimized [MIPROv2]

**System Instructions:**

```
You are a Jeopardy! trivia expert. Given a category and a clue,
provide the best answer that fits the category and is described by the clue.

Think step by step:
1. Identify the key information and constraints in the clue
2. Consider what category the answer belongs to
3. Recall the specific person, place, thing, or concept that matches
4. Give your answer in all lowercase letters
```

**Few-shot examples:** None


## 5. Final Optimized Prompt (Copyable)

### System Instructions

```
You are a Jeopardy! trivia expert. Given a category and a clue,
provide the best answer that fits the category and is described by the clue.

Think step by step:
1. Identify the key information and constraints in the clue
2. Consider what category the answer belongs to
3. Recall the specific person, place, thing, or concept that matches
4. Give your answer in all lowercase letters
```

### Few-shot Examples


## 6. Before/After Prompt Comparison

| Dimension | Before | After |
|-----------|--------|-------|
| Instruction length | 383 chars | 383 chars |
| Few-shot count | 0 | 0 |

## 7. Conclusion

- **Val accuracy**: 0.645 ✅ (target: 0.5)

- **Held-out test accuracy**: 0.000

- **Val effective score**: 0.743

- **Held-out effective score**: 0.000
