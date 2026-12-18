"""Forward identities only. All factors are supplied explicitly."""
import unittest
from experiments.control_fields import extension
from src.trsd import expand, measure


def evaluate(q, n, terms):
    rows = [[1]*n**3, [1]+[0]*(n**3-1)]
    if q == 16:
        return extension(terms, rows, n)
    t = expand(n, q, terms)
    return t, measure(n, q, rows, t)


class ForwardIdentities(unittest.TestCase):
    def test_equal_factors_do_not_determine_tensor(self):
        for n in (4, 5):
            e, f = [1]+[0]*(n-1), [0, 1]+[0]*(n-2)
            for q in (16, 251):
                minus = e if q == 16 else [250]+[0]*(n-1)
                a = [(e, e, e), (minus, e, e)]
                b = [(e, e, e), (f, f, e)]
                self.assertEqual(evaluate(q, n, a), ([0]*n**3, [0, 0]))
                padding = a * (n-1)
                for pair in (a, b):
                    self.assertEqual(evaluate(q, n, pair + padding), evaluate(q, n, pair))
                t, y = evaluate(q, n, b)
                self.assertEqual([i for i, x in enumerate(t) if x], [0, n*n+n])
                self.assertEqual(y, [0 if q == 16 else 2, 1])

    def test_permutation_and_scaling(self):
        for n in (4, 5):
            e, f = [1]+[0]*(n-1), [0, 1]+[0]*(n-2)
            for q, inverse in ((16, 9), (251, 126)):
                for r in range(n, 2*n+2):
                    with self.subTest(n=n, q=q, terms=r):
                        terms = [(e, f, e)] + [(f, e, f)]*(r-1)
                        scaled = [([2]+e[1:], [0,inverse]+f[2:], e)] + terms[1:]
                        self.assertEqual(evaluate(q, n, terms), evaluate(q, n, scaled[::-1]))

    def test_sage_fixture(self):
        a, b, c = [1,0,0], [0,1,0], [0,0,1]
        t, y = evaluate(251, 3, [(a,a,a), (b,b,b), (c,c,c), (a,b,c)])
        self.assertEqual(t, [int(i in (0, 5, 13, 26)) for i in range(27)])
        self.assertEqual(y, [4, 1])
