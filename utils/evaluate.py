from rouge_score import rouge_scorer
import pandas as pd


def evaluate(predictions, references):

    scorer = rouge_scorer.RougeScorer(
        ['rouge1', 'rouge2', 'rougeL'],
        use_stemmer=True
    )

    scores = []

    for pred, ref in zip(predictions, references):

        score = scorer.score(ref, pred)

        scores.append(score['rougeL'].fmeasure)

    avg = sum(scores) / len(scores)

    print("Average ROUGE-L:", avg)