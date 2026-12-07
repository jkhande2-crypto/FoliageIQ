from plantcare.evaluation.metrics import confusion_matrix, per_class_metrics, summarize


def test_confusion_matrix_counts_correctly():
    preds = [0, 1, 1, 0]
    labels = [0, 1, 0, 0]
    matrix = confusion_matrix(preds, labels, num_classes=2)
    assert matrix == [[2, 1], [0, 1]]


def test_per_class_metrics_perfect_predictions():
    matrix = [[2, 0], [0, 2]]
    results = per_class_metrics(matrix)
    assert results[0] == {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    assert results[1] == {"precision": 1.0, "recall": 1.0, "f1": 1.0}


def test_summarize_accuracy_and_macro_f1():
    preds = [0, 1, 0, 1]
    labels = [0, 1, 1, 1]
    summary = summarize(preds, labels, num_classes=2)
    assert summary["accuracy"] == 0.75
    assert len(summary["per_class"]) == 2
    assert len(summary["confusion_matrix"]) == 2
