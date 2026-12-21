import numpy as np

from capstone3 import metrics as M


def test_perfect_prediction():
    t = [0, 0, 1, 1, 1, 2]
    r = M.evaluate_segmentation([t], [t])
    assert r["boundary_f1_exact"] == 1.0
    assert r["pk"] == 0.0 and r["windowdiff"] == 0.0
    assert r["pairwise_f1"] == 1.0 and r["ari"] == 1.0 and r["visit_exact_match"] == 1.0


def test_off_by_one_boundary():
    t = [0, 0, 0, 1, 1, 1]
    p = [0, 0, 1, 1, 1, 1]          # boundary one page early
    tg, pg = M.labels_to_gaps(t), M.labels_to_gaps(p)
    assert M.boundary_f1([tg], [pg], tol=0)["f1"] == 0.0
    assert M.boundary_f1([tg], [pg], tol=1)["f1"] == 1.0
    assert M.visit_exact_match([t], [p]) == 0.0


def test_greedy_matching_is_one_to_one():
    tg = np.array([0, 1, 0, 0])
    pg = np.array([1, 1, 0, 0])     # two predictions near one true boundary
    tp, fp, fn = M.boundary_counts(tg, pg, tol=1)
    assert (tp, fp, fn) == (1, 1, 0)


def test_no_boundaries_predicted():
    t = [0, 0, 1, 1]
    p = [0, 0, 0, 0]
    assert M.boundary_f1([M.labels_to_gaps(t)], [M.labels_to_gaps(p)])["recall"] == 0.0
    assert M.pk(t, p) > 0 and M.windowdiff(t, p) > 0


def test_pairwise_and_spans():
    t = [0, 0, 1, 1]
    p = [0, 1, 1, 1]
    a, b, c = M.pairwise_counts(t, p)   # true same pairs: (0,1),(2,3); pred same: (1,2),(1,3),(2,3)
    assert (a, b, c) == (1, 2, 1)
    assert M.labels_to_spans(t) == {(0, 1), (2, 3)}


def test_roundtrip_gaps_labels():
    t = np.array([0, 0, 1, 2, 2])
    assert (M.gaps_to_labels(M.labels_to_gaps(t)) == t).all()
