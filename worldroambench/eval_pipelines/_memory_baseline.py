"""Density-normalized Memory scoring."""

def jaccard_score(w, c):
    return min(1.0, w / (c + 1e-10))

def f1_score(a, b):
    return 2.0 * a * b / (a + b + 1e-10)
