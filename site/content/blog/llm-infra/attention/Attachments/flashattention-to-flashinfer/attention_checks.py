"""CPU examples for From FlashAttention to FlashInfer. Run with Python 3 and NumPy.

All scores are finite. Natural logs throughout. These examples test arithmetic,
not the scheduling or performance of any GPU kernel.
"""
import platform
import numpy as np


def product(a, b):
    # Use the same NumPy contraction path for large and small tiles.
    return np.einsum("ik,kj->ij", a, b, optimize=False)


def full(scores, values):
    w = np.exp(scores - scores.max(axis=1, keepdims=True))
    return product(w / w.sum(axis=1, keepdims=True), values)


def tiled(scores, values, width, rescale=True):
    rows = len(scores)
    m = np.full((rows, 1), -np.inf, dtype=scores.dtype)
    z = np.zeros_like(m)
    u = np.zeros((rows, values.shape[1]), dtype=scores.dtype)
    for start in range(0, scores.shape[1], width):
        block = scores[:, start:start + width]
        new = np.maximum(m, block.max(axis=1, keepdims=True))
        alpha = np.exp(m - new) if rescale else 1
        w = np.exp(block - new)
        u = alpha * u + product(w, values[start:start + width])
        z = alpha * z + w.sum(axis=1, keepdims=True)
        m = new
    return u / z


def error(a, b):
    return float(np.max(np.abs(a - b)))


def e2():
    rng = np.random.default_rng(0)
    # The input starts after QK. Higher logit variance makes a late max visible.
    s = rng.normal(0, 3, (64, 4096))
    v = rng.normal(size=(4096, 64))
    ref = full(s, v)
    sf, vf = s.astype('f'), v.astype('f')
    print("E2  full FP32", error(full(sf, vf), ref))
    print("width, FP64, FP32, skipped rescale FP64")
    for width in (16, 32, 64, 128, 256, 512, 1024, 2048, 4096):
        a = error(tiled(s, v, width), ref)
        b = error(tiled(sf, vf, width), ref)
        c = error(tiled(s, v, width, False), ref)
        print(width, a, b, c)
        assert a < 1e-12 and b < 1e-4
        assert c > 1e-3 if width < s.shape[1] else c < 1e-12


def bf16_code(y):
    # For positive normal inputs in this experiment, round the significand
    # directly to 8 significant bits, ties to even. Carry into the exponent
    # is implicit in the integer addition.
    fraction, exponent = np.frexp(y.astype('d'))
    return (exponent + 125) * 128 + np.rint(fraction * 256).astype('i')


def e6():
    rng = np.random.default_rng(0)
    x = rng.uniform(-16, 0, 2_000_000).astype('f')
    n = np.floor(x).astype('i')
    f = x - n.astype('f')
    target = np.exp2(x.astype('d'))
    code = bf16_code(target)
    print("E6  degree, max relative error, BF16 match %, within one code %")
    for degree in (2, 3, 4, 5):
        fit = np.polynomial.Chebyshev.interpolate(np.exp2, degree, domain=[0, 1])
        coeff = fit.convert(kind=np.polynomial.Polynomial).coef.astype('f')
        a = np.full_like(f, coeff[-1])
        for c in coeff[-2::-1]:
            a = a * f + c
        y = np.ldexp(a, n)
        distance = np.abs(bf16_code(y) - code)
        print(degree, np.max(np.abs(y / target - 1)), 100 * np.mean(distance == 0),
              100 * np.mean(distance <= 1))
        assert np.all(y > 0) and np.all(np.isfinite(y))


def state(s, v):
    m = s.max(axis=1, keepdims=True)
    w = np.exp(s - m)
    z = w.sum(axis=1, keepdims=True)
    return product(w, v) / z, m + np.log(z)


def merge(a, b):
    x, p = a
    y, q = b
    m = np.maximum(p, q)
    r, t = np.exp(p - m), np.exp(q - m)
    return (r * x + t * y) / (r + t), m + np.log(r + t)


def reduce_states(parts, tree=False):
    if tree:
        while len(parts) > 1:
            parts = [merge(a, b) for a, b in zip(parts[::2], parts[1::2])] + (
                parts[-1:] if len(parts) % 2 else [])
        return parts[0]
    acc = parts[0]
    for part in parts[1:]:
        acc = merge(acc, part)
    return acc


def e8():
    rng = np.random.default_rng(0)
    errors = []
    for _ in range(200):
        q = rng.normal(size=(8, 64))
        k, v = rng.normal(size=(2, 2048, 64))
        s = product(q, k.T) / 8
        ref = full(s, v)
        cuts = np.sort(rng.choice(np.arange(1, 2048), rng.integers(1, 32), replace=False))
        pieces = [state(s[:, i], v[i]) for i in np.split(rng.permutation(2048), cuts)]
        chain = error(reduce_states(pieces)[0], ref)
        tree = error(reduce_states(pieces, tree=True)[0], ref)
        # One shared KV prefix, eight DIFFERENT queries and eight private tails.
        prefix = state(s[:, :-64], v[:-64])
        private = []
        for i in range(len(q)):
            tail_k, tail_v = rng.normal(size=(2, 64, 64))
            tail_s = product(q[i:i + 1], tail_k.T) / 8
            part = tuple(field[i:i + 1] for field in prefix)
            result = merge(part, state(tail_s, tail_v))[0]
            direct = full(np.hstack((s[i:i + 1, :-64], tail_s)), np.vstack((v[:-64], tail_v)))
            private.append(error(result, direct))
        errors.append([chain, tree, max(private)])
    print("E8  chain, tree, shared KV")
    print("median", np.median(errors, axis=0), "worst", np.max(errors, axis=0))
    assert np.max(errors) < 1e-12


def changed(a, b):
    return 100 * np.mean(a.view('uint32') != b.view('uint32'))


def e11():
    rng = np.random.default_rng(0)
    s = rng.normal(size=(256, 8192)).astype('f')
    v = rng.normal(size=(8192, 128)).astype('f')
    reference = full(s.astype('d'), v.astype('d'))
    single = state(s, v)[0]
    print("E11  splits, changed % vs one split, max error vs FP64")
    for splits in (1, 2, 4, 8, 16, 32):
        parts = [state(a, b) for a, b in zip(np.hsplit(s, splits), np.vsplit(v, splits))]
        out = reduce_states(parts)[0]
        print(splits, changed(out, single), error(out, reference))
        assert error(out, reference) < 1e-5
        if splits == 16:
            chunks, fixed = parts, out
    print("changed % vs ordered 16-way merge: index order, arrival order, max error vs FP64")
    for _ in range(8):
        arrivals = [(i, chunks[i]) for i in rng.permutation(16)]
        ordered = reduce_states([p for _, p in sorted(arrivals)])[0]
        unordered = reduce_states([p for _, p in arrivals])[0]
        print(changed(ordered, fixed), changed(unordered, fixed), error(unordered, reference))
        assert changed(ordered, fixed) == 0 and error(unordered, reference) < 1e-5


if __name__ == "__main__":
    print(platform.machine(), platform.python_version(), np.__version__)
    e2()
    e6()
    e8()
    e11()
