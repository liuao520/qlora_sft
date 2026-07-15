"""DSPy Signature, Module, and Metric for sentiment classification."""

import dspy
from config import LABELS, TARGET_NEG_RECALL


class SentimentSignature(dspy.Signature):
    """你是一个专业的舆情监测分析助手。根据文章信息，判断文章的情感调性。

    按以下步骤思考：
    1. 提取文章中的关键词和情感词
    2. 判断关键词与监测对象的关联程度
    3. 根据情感词和上下文推断整体情感倾向
    4. 给出最终分类
    """

    article: str = dspy.InputField(desc="待分析的文章内容，包含标题和正文")
    reasoning: str = dspy.OutputField(desc="逐步推理过程：关键词提取→关联判断→情感推断")
    sentiment: str = dspy.OutputField(desc="情感分类结果，必须是：正面、负面、中性 之一")


class SentimentClassifier(dspy.Module):
    """CoT sentiment classifier with configurable signature."""

    def __init__(self, use_cot: bool = True):
        super().__init__()
        if use_cot:
            self.predictor = dspy.ChainOfThought(SentimentSignature)
        else:
            # Flat signature without CoT for baseline comparison
            class FlatSignature(dspy.Signature):
                """根据文章内容判断情感调性，输出：正面、负面、中性"""
                article: str = dspy.InputField()
                sentiment: str = dspy.OutputField(desc="正面、负面、中性 之一")

            self.predictor = dspy.Predict(FlatSignature)
        self.use_cot = use_cot

    def forward(self, article: str) -> dspy.Prediction:
        result = self.predictor(article=article)
        sentiment = result.sentiment.strip()
        # Normalize output
        for label in LABELS:
            if label in sentiment:
                sentiment = label
                break
        else:
            sentiment = "中性"  # fallback
        return dspy.Prediction(
            reasoning=result.get("reasoning", ""),
            sentiment=sentiment,
        )


def sentiment_metric(example: dspy.Example, prediction: dspy.Prediction, trace=None) -> float:
    """Weighted metric: 2x weight on negative samples to optimize neg_recall."""
    true_label = example.sentiment.strip()
    pred_label = prediction.sentiment.strip()

    if true_label == pred_label:
        return 2.0 if true_label == "负面" else 1.0
    return 0.0


def compute_metrics(examples: list[dspy.Example], predictions: list[dspy.Prediction]) -> dict:
    """Compute accuracy, macro_f1, per-class recall."""
    from sklearn.metrics import accuracy_score, f1_score, classification_report

    y_true = [e.sentiment.strip() for e in examples]
    y_pred = [p.sentiment.strip() for p in predictions]

    report = classification_report(
        y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0
    )

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
        "neg_recall": report.get("负面", {}).get("recall", 0.0),
        "pos_recall": report.get("正面", {}).get("recall", 0.0),
        "neu_recall": report.get("中性", {}).get("recall", 0.0),
        "per_class": report,
    }
