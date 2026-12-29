from eval.eval_retrieval import best_threshold, calibrate, evaluate, threshold_grid
from kb.indexer import index_vault


def test_hit_and_mrr(vault, store):
    index_vault(vault, store)
    cases = [
        {"query": "грубий помел зерна для френч-пресу", "expected": ["Напої/Кава.md"]},
        {"query": "закваску годують борошном", "expected": ["Немає/Такої.md"]},
        {"query": "квантова хромодинаміка", "expected": []},
    ]
    report = evaluate(store, cases, k=4)
    assert (report["hit_at_k"], report["mrr"]) == (0.5, 0.5)  # запит поза базою не враховано


def row(best, expected=None):
    return {
        "expected": ["а.md"] if expected else [],
        "best_distance": best,
        "expected_distance": expected,
    }


def test_calibration():
    rows = [row(0.20, 0.20), row(0.25, 0.33), row(0.50)]
    table = calibrate(rows, [0.2, 0.4, 0.6])
    assert [r["false_rejects"] for r in table] == [1, 0, 0]
    assert [r["false_accepts"] for r in table] == [0, 0, 1]
    assert 0.33 < best_threshold(calibrate(rows, threshold_grid(rows))) < 0.50
