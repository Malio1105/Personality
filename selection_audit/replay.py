"""CPU replay of a fixed-policy Jester transfer. Only aggregate output."""
import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path
from statistics import NormalDist
from zipfile import ZipFile

import numpy as np

GAUGE = np.array([5, 7, 8, 13, 15, 16, 17, 18, 19, 20]) - 1
OTHER = np.setdiff1d(np.arange(100), GAUGE)
DIGESTS = ("cb7841756ded125b15f3d95c9f8241224065e96354c132a46ae4214deeab7615",
           "4d312fd824d8c8cb2c9c952a7b1fb7c00d1f5fd3ece370f7285aa701d371748b")


def load(path, index):
    import xlrd
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGESTS[index]:
        raise ValueError("Expected the original archive for shard %d" % (index + 1))
    with ZipFile(path) as archive:
        name, = [n for n in archive.namelist() if n.lower().endswith(".xls")
                 and not n.startswith("__MACOSX")]
        book = xlrd.open_workbook(file_contents=archive.read(name), on_demand=True)
    try:
        sheet = book.sheet_by_index(0)
        a = np.array([sheet.row_values(i) for i in range(sheet.nrows)], float)
    finally:
        book.release_resources()
    if a.shape != ((24983, 23500)[index], 101):
        raise ValueError("Unexpected shape")
    y = a[:, 1:]
    observed = y != 99
    if (not np.isfinite(y).all() or (abs(y[observed]) > 10).any()
            or not np.array_equal(observed.sum(1), a[:, 0])):
        raise ValueError("Unexpected ratings or counts")
    return y


def update(x, factors, mu):
    """Batched ridge solves. An observed rating equal to mu still counts."""
    seen = (x != 0).astype(float)
    design = factors.copy()
    design[:, 0] = 1
    width = design.shape[1]
    grams = (design[:, :, None] * design[:, None, :]).reshape(len(design), -1)
    lhs = (seen @ grams).reshape(len(x), width, width)
    diag = np.arange(1, width)
    lhs[:, diag, diag] += 1 + .04 * seen.sum(1, keepdims=True)
    lhs[:, 0, 0] += 10
    rhs = ((x - mu - factors[:, 0]) * seen) @ design
    return np.linalg.solve(lhs, rhs[..., None])[..., 0]


def predict(source, histories):
    if histories.shape[1] != len(OTHER):
        raise ValueError("Only non-gauge histories are allowed")
    x = np.where(source == 99, 0., source / 5 + 3)
    mu = x[x > 0].mean()
    fold = np.where(histories == 99, 0., histories / 5 + 3)
    terms, biases = [], []
    for seed in (71, 72, 73):
        q = np.random.default_rng(seed).normal(0, .1, (100, 17)).astype("f").astype(float)
        q[:, 0] = 0
        for _ in range(10):
            u = update(x, q, mu)
            q = update(x.T, u, mu)
        v = update(fold, q[OTHER], mu)
        terms.append(v[:, 1:] @ q[GAUGE, 1:].T)
        biases.append(q[GAUGE, 0] + mu)
    return np.mean(terms, axis=0), np.mean(biases, axis=0)


def score(label, vote):
    """Matched accuracy and matched minus off-diagonal accuracy, with deletions."""
    n = len(label)
    if n < 3:
        raise ValueError("A deletion must leave two distinct donors")
    signed = 2. * label - 1.
    pred = 2. * vote - 1.
    product = signed * pred

    def estimate(k, a, b, c):
        return np.stack((.5 + c / (2*k), (c - a*b/k) / (2*(k-1))), axis=-1)

    a, b, c = signed.sum(), pred.sum(), product.sum()
    return estimate(n, a, b, c), estimate(n-1, a-signed, b-pred, c-product)


def evaluate(y, interaction, bias):
    rows = []
    deletes = np.zeros((len(y), 2))
    scores = [interaction + alpha*bias for alpha in (.3, 1.5)]
    tasks = 0
    for i, j in combinations(range(len(GAUGE)), 2):
        ok = y[:, i] != y[:, j]
        tasks += int(ok.sum())
        label = y[ok, i] > y[ok, j]
        if len(label) < 100:
            raise ValueError("Pair too small")
        models = [score(label, .5 + .5*np.sign(s[ok, i]-s[ok, j])) for s in scores]
        (a, da), (b, db) = models
        rows.append([a, b])
        deletes[ok] += (da - db)[:, ::-1] * [1, -1]
        deletes[~ok] += (a - b)[::-1] * [1, -1]
    deletes /= len(rows)
    se = np.sqrt((len(y)-1) * deletes.var(axis=0))
    data = np.array(rows)
    delta = (data[:, 0] - data[:, 1])[:, ::-1] * [1, -1]
    center = delta.mean(0)
    half = NormalDist().inv_cdf(.9875) * se
    return dict(users=len(y), decisions=tasks, both_positive=int((delta > 0).all(1).sum()),
                accuracy_gap_AB=data.mean(0).tolist(), contrasts=center.tolist(),
                intervals_975=np.column_stack((center-half, center+half)).tolist())


def run(source, target):
    history = target[:, OTHER]
    term, bias = predict(source, history)
    seen = {tuple(row) for row in source[:, OTHER]}
    fresh = np.ones(len(target), bool)
    for i, row in enumerate(history):
        key = tuple(row)
        fresh[i] = key not in seen
        seen.add(key)
    y = target[:, GAUGE]
    keep = fresh & ((history != 99).sum(1) >= 5) & (y != 99).all(1)
    return evaluate(y[keep], term[keep], bias)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    result = run(load(args.source, 0), load(args.target, 1))
    print(json.dumps(result, indent=2, allow_nan=False))
