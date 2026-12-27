"""Executable semantics for selected Fab examples. Uses Python floats as a high precision oracle."""
from math import exp, fsum, sqrt
from random import Random
import unittest


def dense(q, keys, values):
    scores = [fsum(a*b for a, b in zip(q, k)) / sqrt(len(q)) for k in keys]
    if not scores:
        return [0.] * len(q)
    peak = max(scores)
    weights = [exp(s - peak) for s in scores]
    return [fsum(w*v for w, v in zip(weights, column)) / fsum(weights)
            for column in zip(*values)]


def online(q, keys, values, block=3):
    peak, mass, acc = -float('inf'), 0., [0.] * len(q)
    for start in range(0, len(keys), block):
        scores = [sum(a*b for a, b in zip(q, k)) / sqrt(len(q))
                  for k in keys[start:start+block]]
        next_peak = max(peak, max(scores))
        scale = exp(peak - next_peak)
        weights = [exp(s - next_peak) for s in scores]
        mass = scale*mass + sum(weights)
        for d in range(len(q)):
            acc[d] = scale*acc[d] + sum(w*values[start+i][d] for i, w in enumerate(weights))
        peak = next_peak
    return [x/mass for x in acc] if mass else acc


def forward(q, k, v, cache, capacity, algorithm):
    past = len(cache)
    if past + len(q) > capacity:
        raise ValueError("capacity")
    history = cache + list(zip(k, v))
    output = []
    for t, heads in enumerate(q):
        visible = history[:past+t+1]
        groups = len(visible[0][0])
        if len(heads) % groups:
            raise ValueError("head grouping")
        for h, row in enumerate(heads):
            g = h // (len(heads) // groups)
            output.extend(algorithm(row, [a[g] for a, _ in visible], [b[g] for _, b in visible]))
    return output, history


def pack(column):
    data = bytearray((len(column)+1)//2)
    for i, value in enumerate(column):
        if not -8 <= value <= 7:
            raise ValueError("q4")
        data[i//2] |= (value & 15) << (4*(i % 2))
    return data


def packed_dot(row, data, scales):
    total = 0.
    for k, x in enumerate(row):
        code = (data[k//2] >> (4*(k % 2))) & 15
        total += x * (((code ^ 8) - 8) * scales[k//32])
    return total


class Semantics(unittest.TestCase):
    def test_prefill_chunk_decode(self):
        rng = Random(42)
        def tensor(heads):
            return [[[rng.uniform(-5, 5) for _ in range(8)] for _ in range(heads)]
                    for _ in range(11)]
        for groups in (1, 2, 6):
            q, k, v = tensor(6), tensor(groups), tensor(groups)
            expected, state = forward(q, k, v, [], 11, dense)
            self.assertEqual(expected[:48], [x for h in range(6) for x in v[0][h*groups//6]])
            for chunks in ([11], [1]*11, [4, 0, 5, 2]):
                result, cache = [], []
                for size in chunks:
                    s = slice(len(cache), len(cache)+size)
                    out, cache = forward(q[s], k[s], v[s], cache, 11, online)
                    result.extend(out)
                self.assertEqual(cache, state)
                self.assertEqual(len(result), len(expected))
                for a, b in zip(result, expected):
                    self.assertAlmostEqual(a, b, places=11)

    def test_mask_and_rescale(self):
        self.assertEqual(online([1.], [], []), [0.])
        self.assertEqual(online([1.], [[-1000.], [1000.]], [[1.], [2.]], block=1), [2.])

    def test_invalid_request(self):
        cache = []
        with self.assertRaisesRegex(ValueError, "capacity"):
            forward([[[1]]], [[[1]]], [[[2]]], cache, 0, dense)
        self.assertEqual(cache, [])
        with self.assertRaisesRegex(ValueError, "grouping"):
            forward([[[1]]*3], [[[1]]*2], [[[2]]*2], cache, 1, dense)

    def test_quantized_linear(self):
        self.assertEqual(pack([-8, 7, -1]), bytes([0x78, 0x0f]))
        rng = Random(5)
        for size in (0, 1, 31, 32, 33, 65, 257):
            row = [rng.uniform(-1, 1) for _ in range(size)]
            column = [rng.randrange(-8, 8) for _ in row]
            scales = [rng.random() for _ in range((size+31)//32)]
            expected = fsum(x*w*scales[i//32] for i, (x, w) in enumerate(zip(row, column)))
            self.assertAlmostEqual(packed_dot(row, pack(column), scales), expected, places=11)


if __name__ == '__main__':
    unittest.main()
