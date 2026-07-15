"""DSPy Signature, Module, and Metric for Jeopardy answer generation.

Task: Given a Category and Clue, generate the correct answer in lowercase.
This is an open-ended generation task, not classification — metrics use
normalized string matching (exact + containment).
"""

import dspy


class JeopardyAnswerSignature(dspy.Signature):
    """You are a Jeopardy! champion. Given a category and a clue, provide the
    exact answer that belongs in the category and is described by the clue.

    Critical rules for your answer:
    - Use ALL LOWERCASE letters only
    - Match the Jeopardy convention: give the most common, concise form of the
      answer (e.g., "nascar" not "the national association for stock car auto racing")
    - Preserve articles like "the" or "a" ONLY when they are part of the standard
      name (e.g., "the white house", "a midsummer night's dream")
    - Preserve apostrophes as they appear in standard spelling (e.g., "o'leander",
      "hadrian's wall", "st. peter's")
    - Use abbreviations if that is the standard form (e.g., "j.s. bach" not
      "johann sebastian bach", "fdr" not "franklin delano roosevelt")
    - Give the EXACT answer, not a description or elaboration

    Think step by step:
    1. Parse the clue: what specific entity, fact, or concept is being asked for?
    2. Use the category as a constraint: does your candidate answer fit this category?
    3. Recall the precise answer — use the most commonly accepted short form
    4. Format: all lowercase, no trailing punctuation, keep apostrophes"""

    clue: str = dspy.InputField(desc="The Jeopardy clue describing the answer")
    reasoning: str = dspy.OutputField(desc="Step-by-step reasoning to derive the answer")
    answer: str = dspy.OutputField(desc="The exact answer in all lowercase letters, matching Jeopardy conventions")


class JeopardyClassifier(dspy.Module):
    """CoT answer generator for Jeopardy trivia."""

    def __init__(self, use_cot: bool = True):
        super().__init__()
        if use_cot:
            self.predictor = dspy.ChainOfThought(JeopardyAnswerSignature)
        else:
            class FlatSignature(dspy.Signature):
                """Given a category and clue, provide the answer in lowercase."""
                clue: str = dspy.InputField()
                answer: str = dspy.OutputField(desc="Answer in all lowercase letters")

            self.predictor = dspy.Predict(FlatSignature)
        self.use_cot = use_cot

    def forward(self, clue: str) -> dspy.Prediction:
        result = self.predictor(clue=clue)
        answer = result.answer.strip().lower()
        # Remove common wrapping punctuation/quotes
        for ch in ['"', "'", ".", "!", "?", "(", ")"]:
            answer = answer.strip(ch)
        return dspy.Prediction(
            reasoning=result.get("reasoning", ""),
            answer=answer,
        )


def normalize_answer(ans: str) -> str:
    """Normalize answer for comparison: lowercase, strip punctuation, unify apostrophes."""
    ans = ans.strip().lower()
    # Unify apostrophe variants
    ans = ans.replace("’", "'").replace("`", "'")
    # Remove leading/trailing quotes
    ans = ans.strip("\"'")
    # Remove trailing punctuation (but keep apostrophes and hyphens mid-word)
    ans = ans.rstrip(".,!?;:")
    return ans.strip()


def answer_metric(example: dspy.Example, prediction: dspy.Prediction, trace=None) -> float:
    """Metric for Jeopardy answer generation.

    Scoring:
    - 1.0: exact match after normalization
    - 0.5: prediction contains the true answer OR true answer contains prediction
    - 0.0: no match
    """
    true_ans = normalize_answer(example.answer)
    pred_ans = normalize_answer(prediction.answer)

    if not true_ans or not pred_ans:
        return 0.0

    if true_ans == pred_ans:
        return 1.0

    # Containment check — handles partial answers like "nascar" vs "nascar cup"
    if true_ans in pred_ans or pred_ans in true_ans:
        return 0.5

    # Check if key words overlap (for multi-word answers)
    true_words = set(true_ans.split())
    pred_words = set(pred_ans.split())
    if true_words and pred_words:
        overlap = true_words & pred_words
        ratio = len(overlap) / max(len(true_words), len(pred_words))
        if ratio >= 0.7:
            return 0.3

    return 0.0


def compute_metrics(examples: list[dspy.Example], predictions: list[dspy.Prediction]) -> dict:
    """Compute accuracy metrics for Jeopardy answer generation."""
    exact = 0
    partial = 0
    total = len(examples)

    for ex, pred in zip(examples, predictions):
        score = answer_metric(ex, pred)
        if score >= 1.0:
            exact += 1
        elif score > 0:
            partial += 1

    return {
        "accuracy": exact / total if total else 0.0,
        "partial_match_rate": partial / total if total else 0.0,
        "effective_score": (exact + 0.5 * partial) / total if total else 0.0,
        "total": total,
        "exact_matches": exact,
        "partial_matches": partial,
    }
