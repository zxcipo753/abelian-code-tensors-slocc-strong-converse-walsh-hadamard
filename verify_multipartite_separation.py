"""Deterministic finite witnesses for the multipartite separation results in the accompanying manuscript."""
from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, product
from math import comb, gcd, isqrt
import json


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def quotient(x, y):
    return F(x, y)


def add_term(table, key, value):
    total = table.get(key, 0) + value
    if total:
        table[key] = total
    else:
        table.pop(key, None)


def matching(q, edges):
    out = {}
    for digits in product(range(q), repeat=len(edges)):
        key = [0] * (len(edges) * 2)
        for (i, j), a in zip(edges, digits):
            key[i] = key[j] = a
        out[tuple(key)] = 1
    return out


def cycle(r):
    return (tuple((2*i, 2*i+1) for i in range(r)),
            tuple((2*i+1, (2*i+2) % (2*r)) for i in range(r)),
            tuple((i, i+r) for i in range(r)))


def mix(left, right, u, v):
    out = {key: u*x for key, x in left.items() if u*x}
    for key, value in right.items():
        add_term(out, key, v*value)
    return out


def transpose(t):
    return {(a, c, b, d) + e: val for (a, b, c, d, *rest), val in t.items()
            for e in [tuple(rest)]}


def split(t, extras):
    factor = 1 << extras
    return {(a//factor, b, c, d) + tuple((a >> j) & 1 for j in range(extras)): x
            for (a, b, c, d), x in t.items()}


def selected(key, cols):
    return tuple(key[i] for i in cols)


def complement(k, cols):
    return tuple(i for i in range(k) if i not in cols)


def volume(dims, cols):
    n = 1
    for i in cols:
        n *= dims[i]
    return n


def cuts(k):
    for mask in range(1, 1 << k, 2):
        if mask != (1 << k)-1:
            yield tuple(i for i in range(k) if (mask >> i) & 1)


def flatten(t, rows, cols):
    matrix = defaultdict(dict)
    for word, value in t.items():
        matrix[selected(word, rows)][selected(word, cols)] = value
    return matrix


def rank(t, dims, side):
    other = complement(len(dims), side)
    if volume(dims, side) > volume(dims, other):
        side, other = other, side
    pivots = {}
    for row in flatten(t, side, other).values():
        while row:
            col = min(row)
            if col not in pivots:
                pivots[col] = row
                break
            base = pivots[col]
            a, b = base[col], row[col]
            g = gcd(a, b)
            row = mix(row, base, a//g, -(b//g))
    return len(pivots)


def gram(t, k, side):
    groups = flatten(t, complement(k, side), side)
    out = {}
    for col in groups.values():
        for i, x in col.items():
            for j, y in col.items():
                add_term(out, (i, j), x*y)
    return out


def norm(t):
    return sum(x*x for x in t.values())


def uniform(t, dims):
    n = norm(t)
    for i, size in enumerate(dims):
        if not n or n % size:
            return False
        if gram(t, len(dims), (i,)) != {((a,), (a,)): n//size for a in range(size)}:
            return False
    return True


def eigenlists(q, u, v):
    plus, minus = q*(q+1)//2, q*(q-1)//2
    return [[(q*u+v)**2] + [v*v]*(q*q-1),
            [(u+v)**2]*plus + [(u-v)**2]*minus,
            [(u+q*v)**2] + [u*u]*(q*q-1)]


def gram_formula(t, q, u, v, idx, side):
    # Full matrix, including positions of the off-diagonal entries.
    actual = gram(t, 4, side)
    expected = {}
    for i, j in product(range(q), repeat=2):
        row = (i, j)
        if idx == 1:
            add_term(expected, (row, row), u*u+v*v)
            add_term(expected, (row, (j, i)), 2*u*v)
        else:
            a, b = (u, v) if idx == 0 else (v, u)
            add_term(expected, (row, row), b*b)
            if i == j:
                for z in range(q):
                    add_term(expected, (row, (z, z)), q*a*a+2*a*b)
    return actual == expected


def gaussian_gram(q, den, re, im):
    # Integer real and imaginary parts of the one-party and two-party Grams.
    a, b, c = [matching(q, e) for e in cycle(2)]
    for h, swap in [(a, False), (c, True)]:
        real = mix(h, b, den, re)
        imag = mix({}, b, 0, im)
        total = q*q*(den*den+re*re+im*im)+2*q*den*re
        for side in cuts(4):
            if len(side) == 3:
                side = complement(4, side)
            realg = mix(gram(real, 4, side), gram(imag, 4, side), 1, 1)
            cross = {}
            p = flatten(real, complement(4, side), side)
            w = flatten(imag, complement(4, side), side)
            for col in p.keys() & w.keys():
                for i, x in p[col].items():
                    for j, y in w[col].items():
                        add_term(cross, (i, j), x*y)
                        add_term(cross, (j, i), -x*y)
            check(not cross, "imaginary Gram")
            if len(side) == 1:
                check(realg == {((i,), (i,)): total//q for i in range(q)}, "Gaussian single")
            elif len(side) == 2:
                idx = side[1]-1
                if swap and idx < 2:
                    idx = 1-idx
                direct = {}
                for i, j in product(range(q), repeat=2):
                    row = (i, j)
                    if idx == 1:
                        add_term(direct, (row, row), den**2+re**2+im**2)
                        add_term(direct, (row, (j, i)), 2*den*re)
                    else:
                        base, top = ((re**2+im**2, den**2) if idx == 0
                                     else (den**2, re**2+im**2))
                        add_term(direct, (row, row), base)
                        if i == j:
                            for z in range(q):
                                add_term(direct, (row, (z, z)), q*top+2*den*re)
                check(realg == direct, "Gaussian balanced")
        for i in range(4):
            side = (i,)
            check(mix(gram(real, 4, side), gram(imag, 4, side), 1, 1)
                  == {((j,), (j,)): total//q for j in range(q)}, "all Gaussian singles")


def test_four():
    count = 0
    distinct = set()
    for q in (2, 3, 4, 5, 6, 8):
        a, b, c = [matching(q, e) for e in cycle(2)]
        for u, v in [(1, 0), (1, 1), (1, -1), (1, -q), (q, -1),
                     (2, 1), (1, 2), (3, 4), (2, -1), (1, 32)]:
            x, y = mix(a, b, u, v), mix(c, b, u, v)
            check(transpose(x) == y, "involution")
            spec = eigenlists(q, u, v)
            for name, t, order in [("X", x, [0, 1, 2]), ("Y", y, [1, 0, 2])]:
                check(uniform(t, [q]*4), "real Gram")
                check(norm(t) == q*q*(u*u+v*v)+2*q*u*v, "norm")
                for side in cuts(4):
                    want = q
                    if len(side) == 2:
                        idx = order[side[1]-1]
                        want = sum(z != 0 for z in spec[idx])
                        check(gram_formula(t, q, u, v, idx, side), "balanced Gram")
                        check(sum(spec[idx]) == norm(t), "trace")
                    check(rank(t, [q]*4, side) == want, "rank")
                    count += 1
                    distinct.add((q, u, v, name, side))
        for coeff in [(1, 0, 1), (2, -1, 3), (3, 2, -5)]:
            gaussian_gram(q, *coeff)
    # At q=2 the pairs (q,-1) and (2,-1) give the same two tensors.
    check((count, len(distinct)) == (840, 826), "four-party cut coverage")
    return dict(four_cut_checks=count, distinct_four_cut_checks=len(distinct))


def test_split():
    report = {}
    for k in range(4, 9):
        extra = k-4
        q = 1 << (extra+1)
        dims = [2, q, q, q]+[2]*extra
        a, b, c = [split(matching(q, e), extra) for e in cycle(2)]
        count = 0
        for u, v in [(1, 2), (2, 1)]:
            x, y = mix(a, b, u, v), mix(c, b, u, v)
            check(transpose(x) == y, "split permutation")
            for t in (x, y):
                check(uniform(t, dims), "split single")
                for side in cuts(k):
                    other = complement(k, side)
                    check(rank(t, dims, side) == min(volume(dims, side), volume(dims, other)),
                          "split full cut")
                    count += 1
        check(count == 4*((1 << (k-1))-1), "split coverage")
        report[k] = dict(q=q, dimensions=dims, checks=count)
    return report


def binrow(n, p):
    return [comb(n, j)*p**j*(1-p)**(n-j) for j in range(n+1)]


def tensor_product(t, s):
    return {i+j: x*y for i, x in t.items() for j, y in s.items()}


def dot(t, s):
    return sum(x*s.get(i, 0) for i, x in t.items())


def words_and_tails():
    trials = 0
    for q in (2, 3, 4, 6):
        for u, v in [(1, 1), (1, 2), (2, 1)]:
            weights = [[v*v*q*q, u*v*q], [u*v*q, u*u*q*q]]
            mass = sum(map(sum, weights))
            p = F(sum(weights[1]), mass)
            for n in range(1, 6):
                w = list(product(range(2), repeat=n))
                joint = Counter()
                for first in w:
                    for second in w:
                        z = 1
                        for i, j in zip(first, second):
                            z *= weights[i][j]
                        joint[sum(first), sum(second)] += z
                row = binrow(n, p)
                check(sum(joint.values()) == mass**n and sum(row) == 1, "joint mass")
                for j in range(n+1):
                    check(sum(joint[j, h] for h in range(n+1)) == mass**n*row[j], "first word")
                    discarded = sum(t for (l, h), t in joint.items() if min(l, h) > j)
                    check(discarded <= mass**n*sum(row[j+1:]), "tail inequality")
                trials += 1
    # Expand two-copy discarded tensors entry by entry, also with a negative phase.
    for q in (2, 3, 4):
        a, b, c = [matching(q, e) for e in cycle(2)]
        for u, v in [(1, 2), (1, -1), (q, -1), (1, 1)]:
            y = mix(c, b, u, v)
            left, right = mix(c, b, u*q, -u), mix({}, b, 0, q*v+u)
            check(not dot(left, right) and mix(left, right, 1, 1) == mix({}, y, 0, q),
                  "orthogonal expansion")
            p = F(norm(left), norm(left)+norm(right))
            check(p == F((q*q-1)*u*u, norm(y)), "orthogonal frequency")
            truncated = {}
            for i, j in [(0, 0), (1, 0), (0, 1)]:
                truncated = mix(truncated, tensor_product([right, left][i], [right, left][j]), 1, 1)
            full = tensor_product(y, y)
            check(F(norm(mix(full, truncated, q*q, -1)), norm(full)*q**4) == p*p, "orthogonal loss")
            x = mix(a, b, u, v)
            residual = mix(y, x, norm(x), -dot(x, y))
            check(dot(residual, x) == 0 and
                  F(norm(residual), norm(x)**3) == 1-F(dot(x, y), norm(x))**2, "source residual")
    return trials


def describe_box(key, d, r):
    bins = tuple(x//d for x in key)
    _, b, c = cycle(r)
    good_b = all(bins[i] == bins[j] for i, j in b)
    good_c = all(bins[i] == bins[j] for i, j in c)
    if good_b != good_c:
        return ("B" if good_b else "C", tuple((x*d, (x+1)*d) for x in bins))
    return ("R", tuple((x, x+1) for x in key))


def boxes(q, bins, r, u, v):
    d = q//bins
    a, b, c = [matching(q, e) for e in cycle(r)]
    y = mix(c, b, u, v)
    overlap = dot(b, c)
    components = r//2 if r % 2 == 0 else 1
    check(overlap == q**components, "cycle components")
    check(uniform(y, [q]*(2*r)), "cyclic Gram")
    if r > 2:
        x = mix(a, b, u, v)
        check(rank(x, [q]*(2*r), tuple(range(r))) < q**r, "cyclic obstruction")
    outcomes = set(describe_box(z, d, r) for z in product(range(q), repeat=2*r))
    visited = set()
    totals = Counter()
    blocks = Counter()
    zeros = 0
    for label, box in sorted(outcomes):
        z = 0
        for key in product(*(range(i, j) for i, j in box)):
            check(key not in visited, "overlap of boxes")
            visited.add(key)
            entry = y.get(key, 0)
            if label != "R":
                small = tuple(t % d for t in key)
                wires = cycle(r)[1 if label == "B" else 2]
                desired = (v if label == "B" else u) if all(small[i] == small[j] for i, j in wires) else 0
                check(entry == desired, "reindexed branch")
            z += entry*entry
        if label == "R":
            check(z == y.get(tuple(i for i, j in box), 0)**2, "refined branch")
        else:
            check(z == d**r*(v*v if label == "B" else u*u), "wire norm")
        totals[label] += z
        blocks[label] += 1
        zeros += int(z == 0)
    check(len(visited) == q**(2*r) and sum(totals.values()) == norm(y), "resolution")
    check(blocks["C"] == blocks["B"] == bins**r-bins**components, "branch counts")
    # Each exclusive box replaces d**(2*r) singleton outcomes by one.
    exclusive = 2*(bins**r-bins**components)
    check(len(outcomes) == q**(2*r)-exclusive*(d**(2*r)-1), "projection count")
    check(zeros > 0, "zero branches")
    p, h = F(totals["C"], norm(y)), F(totals["B"], norm(y))
    check(p == F((bins**r-bins**components)*d**r*u*u, norm(y)) and
          h == F((bins**r-bins**components)*d**r*v*v, norm(y)), "bucket probabilities")
    dist = {(0, 0): F(1)}
    for n in range(1, 7):
        updated = defaultdict(F)
        for (j, l), w in dist.items():
            for dx, dy, prob in [(1, 0, p), (0, 1, h), (0, 0, 1-p-h)]:
                updated[j+dx, l+dy] += w*prob
        dist = updated
        for (j, l), w in dist.items():
            check(w == comb(n, j)*comb(n-j, l)*p**j*h**l*(1-p-h)**(n-j-l), "two counts")
        check(sum(dist.values()) == 1, "typical mass")
        for prob, idx in [(p, 0), (h, 1)]:
            row = binrow(n, prob)
            check(all(sum(w for t, w in dist.items() if t[idx] == j) == row[j]
                      for j in range(n+1)), "typical marginals")
    return dict(basis_assignments=len(visited), projection_outcomes=len(outcomes))


def bucket_suite():
    counts = Counter()
    for q, b in [(4, 2), (6, 2), (6, 3), (8, 4)]:
        for u, v in [(1, 2), (1, 1), (1, -1), (2, 1)]:
            counts.update(boxes(q, b, 2, u, v))
    for r in (3, 4):
        counts.update(boxes(4, 2, r, 1, 2))
    check(counts == dict(basis_assignments=97408, projection_outcomes=86852), "projection coverage")
    return counts


def quad(sq):
    # Squares of the four sides, followed by the squares of both diagonals.
    a, b, c, d, e, f = sq
    w = e*f-a*c-b*d
    return e+f <= a+b+c+d and (w <= 0 or w*w <= 4*a*b*c*d)


def distances(points, metric):
    return tuple(metric(points[i], points[j]) for i, j in
                 ((0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 3)))


def euclidean(x, y):
    return sum((a-b)**2 for a, b in zip(x, y))


def star(x, y):
    return ((x[1]-y[1]) if x[0] == y[0] else x[1]+y[1])**2


def polygon_points(r):
    if r % 2:
        return [(0, 0)]*r+[(1, 0)]*r
    half = [(r-1, 0), (0, 1)]+[(1-r, 0)]*(r-2)
    return half+[(-x, -y) for x, y in half]


def check_polygon(r):
    pts = polygon_points(r)
    a, b, c = cycle(r)
    def costs(edges):
        return [euclidean(pts[i], pts[j]) for i, j in edges]
    u, v, w = costs(a), costs(b), costs(c)
    if r % 2:
        return sum(u) == sum(v) == 1 and w == [1]*r
    target = (r-1)**2+1
    return (sorted(u) == sorted(v) == [0]*(r-2)+[target]*2
            and sorted(w) == [4]+[4*(r-1)**2]*(r-1)
            and sum(isqrt(t) for t in w) == 2*target)


def geometry():
    n = 0
    for points, metric in [(list(product(range(3), repeat=2)), euclidean),
                           ([(0, 0)]+list(product(range(3), (1, 3))), star)]:
        for t in product(points, repeat=4):
            check(quad(distances(t, metric)), "Ptolemy or squared diagonals")
            n += 1
    for r in range(2, 25):
        check(check_polygon(r), "extremal polygon")
        for i in range(1, r):
            check(i*i+(r-i)**2 <= (r-1)**2+1, "increment split")
    return n


def cheb(d, x, h=1):
    # h**d T_d(x/h) has an integer recurrence for integer x and h.
    t, u = 1, x
    for _ in range(d):
        t, u = u, 2*x*u-h*h*t
    return t


def filter_value(n, b, d, k):
    z = F(1)
    for i in range(1, b+1):
        z *= F(i-k, i)
    return z*quotient(cheb(d, F(n+b-2*k, n-b)), cheb(d, F(n+b, n-b)))


def check_prescribed_filter(n, b, d):
    # Enclose the positive numerator in (33) using binary logs and ln 2.
    # Squaring then certifies the ceiling without rounding a square root.
    low, high = log_bounds(F(n, b))
    lo = b+(b+1+b*low)*LN[0]
    hi = b+(b+1+b*high)*LN[1]
    check(4*b*(d-1)**2 < n*lo**2 <= n*hi**2 <= 4*b*d**2, "prescribed degree")

    # The common factor (n-b)**d cancels. For k>0 the absolute value
    # of the product preceding the Chebyshev quotient is comb(k-1,b).
    denominator = cheb(d, n+b, n-b)
    check(denominator > 0 and filter_value(n, b, d, 0) == 1, "prescribed normalization")
    for k in range(1, n+1):
        numerator = comb(k-1, b)*abs(cheb(d, n+b-2*k, n-b))
        check(2**b*numerator <= denominator and (k > b or numerator == 0),
              "prescribed suppression")


def filters():
    selected = [(40, 1, 20), (80, 2, 42), (120, 4, 73)]
    for n, b, d in selected:
        check(filter_value(n, b, d, 0) == 1, "filter normalization")
        for k in range(1, n+1):
            value = abs(filter_value(n, b, d, k))
            check(value <= F(1, 2**b) and (k > b or value == 0), "filter rejection")
        check(sum(comb(n, i) for i in range(n+1)) == 2**n, "full binomial sum")

    prescribed = [(40, 1, 20), (80, 2, 37), (120, 4, 58), (400, 1, 84)]
    checks = 0
    for n, b, d in prescribed:
        check_prescribed_filter(n, b, d)
        degree = d+b
        if 2*degree <= n:
            # Clear the entropy denominator in (34) before comparing.
            scale = degree**degree*(n-degree)**(n-degree)
            for B in (1, 4, 16**8):
                count = sum(comb(n, j)*B**j for j in range(degree+1))
                check(scale*count <= n**n*B**degree, "truncated product-map bound")
                checks += 1
    check(checks == 6, "truncated product-map coverage")
    return dict(chebyshev_cases=dict(selected=selected, prescribed=prescribed),
                truncated_product_map_checks=checks)


SCALE = 1 << 104
ROOT = isqrt(2*SCALE*SCALE)
SL = F(ROOT, SCALE)
SH = F(ROOT+1, SCALE)


def ceilratio(x, y):
    return -((-x)//y)


def ln_unit(x):
    # ln x for 1 <= x <= 2. Floor each positive term at fixed precision.
    check(1 <= x <= 2, "log domain")
    w = quotient(x-1, x+1)
    a, b = w.numerator, w.denominator
    p, t = a, b
    total = 0
    for j in range(1, 83, 2):
        total += (2*SCALE*p)//(j*t)
        p, t = p*a*a, t*b*b
    check(2*SCALE*9 < 83*8*3**83, "log tail")
    return F(total, SCALE), F(total+42, SCALE)


LN = ln_unit(F(2))


def log_bounds(x):
    x = F(x)
    check(x > 0, "positive logarithm")
    e = x.numerator.bit_length()-x.denominator.bit_length()
    y = x*F(2)**(-e)
    if y < 1:
        e -= 1
        y *= 2
    # Shorten the mantissa with directed rounding.
    a = (y.numerator*SCALE)//y.denominator
    lo = ln_unit(F(a, SCALE))[0]
    hi = ln_unit(F(a+1, SCALE))[1]
    return e+quotient(lo, LN[1]), e+quotient(hi, LN[0])


def exp_pair(x):
    # Bound exp(x) on [0,1] using the first 34 terms and a geometric tail.
    check(0 <= x <= 1, "exp domain")
    a, b = x.numerator, x.denominator
    p, t, acc, fac = 1, 1, 0, 1
    for j in range(1, 35):
        acc += (SCALE*p)//t
        p, t, fac = p*a, t*b*j, fac*j
    check(fac > 2*SCALE, "exp tail")
    return F(acc, SCALE), F(acc+35, SCALE)


def exp_two(x):
    e = x.numerator//x.denominator
    return (F(2)**e*exp_pair((x-e)*LN[0])[0], F(2)**e*exp_pair((x-e)*LN[1])[1])


def entropy(p):
    check(0 <= p <= 1, "frequency")
    if p >= F(1, 2):
        return F(1), F(1)
    if not p:
        return F(0), F(0)
    a, b = log_bounds(p)
    c, d = log_bounds(1-p)
    return -p*b-(1-p)*d, -p*a-(1-p)*c


def reciprocal(p):
    l, h = p
    check(0 < l <= h, "positive interval")
    return quotient(1, h), quotient(1, l)


def plain(L, x):
    q = 2**L
    nrm = 1+x*x+F(2, q)*x
    p = quotient(1+F(1, q)*x, nrm)
    return tuple(quotient(L-1, L*(1+(s-1)*p)+2) for s in (SH, SL))


@lru_cache(None)
def ceilings(L):
    lo = exp_two((1-SH)*L)[0]
    hi = exp_two((1-SL)*L)[1]
    dmin = SL*L+log_bounds(1-hi)[0]
    dmax = SH*L+log_bounds(1-lo)[1]
    return (tuple(quotient(L+1, s*(L-1)) for s in (SH, SL)),
            (quotient(L+1, dmax), quotient(L+1, dmin)))


LOG3 = log_bounds(3)


def improved(L, x):
    q = 2**L
    nrm = 1+x*x+F(2, q)*x
    p = quotient(1-F(1, q*q), nrm)
    z = 1-quotient(x*x+F(1, q)*(2*x+1), nrm)**2
    hp, hz = entropy(p), entropy(z)
    a, b = [], []
    for j, s in enumerate((SL, SH)):
        a.append(quotient(L*(1+(s-1)*p)+F(3, 2)*hp[j], L-1))
        b.append(1+(quotient(s*L, L-1)-1)*z+
                 F(3, 2*(L-1))*(hz[j]+z*LOG3[j]))
    return reciprocal(a), reciprocal(b)


def compare(upper, lower):
    if upper[1] < lower[0]:
        return True
    check(lower[1] < upper[0], "undecided comparison")
    return False


def scaled(z):
    lo, hi = z
    check(lo <= hi and (hi-lo)*10**16 < 1, "interval width")
    return [lo.numerator*10**9//lo.denominator, ceilratio(hi.numerator*10**9, hi.denominator)]


def gaps():
    table = {}
    expected = [(F(1, 2), 75, 52), (F(1), 30, 21), (F(2), 18, 12),
                (F(3), 16, 9), (F(4), 16, 8), (F(8), 15, 5),
                (F(16), 15, 5), (F(32), 15, 4), (F(64), 15, 4)]
    check(SL**2 < 2 < SH**2, "sqrt enclosure")
    for x, basic, sharp in expected:
        for L in range(2, basic+1):
            u, v = ceilings(L)
            lower = plain(L, x)
            check(compare(u, lower) == (L == basic), "first plain gap")
            if L <= sharp:
                aa, bb = improved(L, x)
                best = tuple(max(i, j) for i, j in zip(aa, bb))
                check(compare(v, best) == (L == sharp), "first sharpened gap")
                if L == sharp:
                    witness = [sharp, scaled(v), scaled(best)]
        limit = tuple(quotient(1+x*x, s+x*x) for s in (SH, SL))
        check(limit[0] > quotient(1, SL), "limiting gap")
        table[str(x)] = dict(basic=[basic, scaled(u), scaled(lower)],
                             sharp=witness, limit=scaled(limit))
    check(3*SH < 3+LOG3[0] and 4*SL > 4+LOG3[1],
          "first nontrivial square bound")
    for L in range(2, 15):
        check(SH*(L-1)**2 < (L+1)*(L+2), "uniform plain obstruction")
    return table


def split_bounds():
    table = {}
    for k in range(5, 9):
        h = 2
        for L in range(2, 151):
            den = L-2*(k-4)*h-1
            if den <= 0:
                continue
            q = 2**L
            p = F(q*q-1, 5*q*q+4*q)
            ent = entropy(p)
            lower = reciprocal(tuple(max(quotient(L*(1+(s-1)*p)+F(3, 2)*ent[j], den),
                                         1+quotient(ent[j], h)) for j, s in enumerate((SL, SH))))
            upper = ceilings(L)[1]
            if compare(upper, lower):
                table[k] = [L, h, scaled(upper), scaled(lower)]
                break
        check(k in table, "split finite gap")
    return table


def limits():
    # Pairs (a,b) encode a+b*sqrt(2). These are identities of leading
    # coefficients. The analytic convergence argument is in the text.
    def mul(x, y):
        return x[0]*y[0]+2*x[1]*y[1], x[0]*y[1]+x[1]*y[0]
    check(mul((0, F(1, 2)), (0, 1)) == (1, 0), "exact limit")
    count = 0
    for t in [F(1, 4), F(1), F(2), F(4), F(5), F(16), F(1024)]:
        price = (quotient(t, 1+t), quotient(1, 1+t))
        rate = (quotient(t*(1+t), t*t-2), quotient(-(1+t), t*t-2))
        check(mul(price, rate) == (1, 0), "approximate limit")
        if t == 1:
            check(rate == (-2, 2), "unit coefficient")
        if t == 4:
            check(rate == (F(10, 7), F(-5, 14)), "coefficient two")
        for r in range(2, 17):
            square = r*r if r % 2 else (r-1)**2+1
            check(square > 1 and t > 0 and t*(square-1)+2*square > 0
                  and (t*(square-1)+2*square)**2 > 4*square, "polygon gap")
            count += 1
    return count


def restricted(t, keep):
    return {w: x for w, x in t.items() if all(i in s for i, s in zip(w, keep))}


def isolated_pair(t, i, j):
    return {(w[i], w[j]): x for w, x in t.items() if all(w[l] == 0 for l in range(4)
                                                          if l not in (i, j))}


def signs_and_selections():
    count = 0
    for q in (4, 6, 8):
        low, high = range(q//2), range(q//2, q)
        a, b, c = [matching(q, e) for e in cycle(2)]
        x, y = mix(a, b, 1, 2), mix(c, b, 1, 2)
        for t, pure, mask in [(x, a, [low, low, high, high]),
                              (x, mix({}, b, 0, 2), [low, high, high, low]),
                              (y, c, [low, high, low, high])]:
            check(restricted(t, mask) == restricted(pure, mask) and
                  len(restricted(t, mask)) == (q//2)**2, "isolation")
        for t, expected in [(x, 1), (y, q)]:
            check(rank(isolated_pair(t, 0, 2), [q, q], (0,)) == expected, "slice witness")
        for m in range(1, 5):
            # Impose equality of incident wire values at all cycle vertices.
            diag = Counter()
            for z in product(range(m), repeat=4):
                if all(z[i] == z[(i+1) % 4] for i in range(4)):
                    diag[z] += 1
            check(diag == Counter({(i,)*4: 1 for i in range(m)}), "selector")
        count += 1
    return count


def concentration():
    cases = 0
    for n, p, eps in [(80, F(1, 3), F(1, 4)), (100, F(1, 5), F(1, 8)),
                      (96, F(1, 2), F(1, 6)), (73, F(15, 88), F(1, 5))]:
        row = binrow(n, p)
        ex = 2*n*eps**2
        rate = quotient(-ex, LN[0])
        bound = exp_two(rate)[0]
        check(sum(row) == 1, "concentration normalization")
        for sign in (-1, 1):
            tail = sum(mass for j, mass in enumerate(row) if sign*(F(j, n)-p) >= eps)
            check(tail <= bound, "one-sided exponential tail")
            cases += 1
    for xs in product(range(3), repeat=3):
        for ys in product(range(3), repeat=3):
            check(sum(a*b for a, b in zip(xs, ys))**2 <=
                  sum(a*a for a in xs)*sum(b*b for b in ys), "Cauchy-Schwarz")
    return cases


def negative_controls():
    names = []

    def reject(name, false_claim):
        check(not false_claim, "surviving mutation "+name)
        check(name not in names, "duplicate control")
        names.append(name)

    a, b, c = [matching(4, e) for e in cycle(2)]
    x, y = mix(a, b, 1, 2), mix(c, b, 1, 2)
    dims = [4]*4
    m = mix(a, b, 1, 1)
    reject("lambda_one_full", rank(m, dims, (0, 2)) == 16)
    reject("lambda_one_label_blind", rank(m, dims, (0, 2)) == rank(transpose(m), dims, (0, 2)))
    reject("minus_one_symmetric_survives", rank(mix(a, b, 1, -1), dims, (0, 2)) == 10)
    reject("minus_q_invertible", rank(mix(a, b, 1, -4), dims, (0, 1)) == 16)
    reject("minus_reciprocal_unaffected", rank(mix(a, b, 4, -1), dims, (0, 3)) == 16)
    reject("zero_coefficient_full", rank(a, dims, (0, 1)) == 16)
    reject("wire_norm_instead_of_square", norm(b) == 4)
    reject("wrong_transposition", transpose(x) == mix(c, b, 2, 1))
    reject("labelled_spectra_equal", sorted(eigenlists(4, 1, 2)[0]) == sorted(eigenlists(4, 1, 2)[1]))
    reject("common_cut_wrong_update", gram_formula(y, 4, 1, 2, 0, (0, 3)))
    reject("uniform_after_single_entry_bias", uniform(mix(x, {(0,)*4: 1}, 1, 1), dims))
    reject("all_slices_rank_two", rank(isolated_pair(y, 0, 2), [4, 4], (0,)) <= 2)
    reject("pure_projection_keeps_X_crossing", rank(isolated_pair(x, 0, 2), [4, 4], (0,)) == 4)
    reject("overlapping_alphabets_isolate", restricted(x, [range(2)]*4) == restricted(a, [range(2)]*4))
    reject("missing_scalar_on_B", restricted(x, [range(2), range(2, 4), range(2, 4), range(2)])
           == restricted(b, [range(2), range(2, 4), range(2, 4), range(2)]))
    reject("independent_selectors_diagonal", len(list(product(range(2), repeat=4))) == 2)
    reject("round_blocks_down", (7//3)*3 >= 7)
    reject("fixed_selector_all_words", 2**3 >= 2**9)
    reject("one_selector_wire_covers_cycle", rank(b, dims, (0, 3)) >= 4)
    reject("orthogonal_matching_words", dot(b, c) == 0)
    reject("missing_interference", norm(y) == norm(c)+4*norm(b))
    reject("negative_pair_measure", dot(b, mix({}, c, 0, -1)) >= 0)
    reject("complex_norm_uses_square", norm(c)+norm(b) == norm(c)-norm(b))
    reject("orthogonal_frequency_equals_pair", F(15, norm(y)) == F(dot(y, c), norm(y)))
    reject("discard_is_single_tail", norm(c) == norm(c)+2*dot(b, c))
    reject("joint_mass_factorizes", norm(c)*norm(y) == (norm(c)+2*dot(b, c))**2)
    reject("wrong_gram_schmidt_sign", dot(b, mix(c, b, 4, 1)) == 0)
    reject("zero_residual_for_swapped_state", dot(x, y)**2 == norm(x)*norm(y))
    reject("binomial_no_multiplicity", binrow(5, F(1, 3))[2] == F(8, 243))
    reject("middle_bin_is_crossing", describe_box((0, 0, 0, 0), 2, 2)[0] == "C")
    reject("bin_swap_B_for_C", describe_box((0, 2, 0, 2), 2, 2)[0] == "B")
    reject("drop_refinement", describe_box((0, 1, 1, 0), 2, 2)[1][0] == (0, 2))
    reject("drop_zero_outcomes", all(w in y for w in product(range(4), repeat=4)))
    reject("branch_weight_linear", norm(restricted(y, [range(2), range(2, 4), range(2, 4), range(2)]))
           == 2*2**2)
    reject("same_bin_interference_absent", y[(0,)*4]**2 == 1+4)
    reject("wrong_branch_size", len(restricted(y, [range(2), range(2, 4)]*2)) == 4**2)
    reject("overlapping_boxes_orthogonal", set(range(3)).isdisjoint(range(2, 4)))
    reject("atypical_mass_equals_amplitude", F(1, 16) == F(1, 4))
    reject("use_cosine_as_fidelity", F(3, 5) == F(3, 5)**2)
    reject("all_cut_costs_vanish", max(eigenlists(4, 1, 2)[1]) == 0)
    reject("square_as_l1_cycle", quad((1, 1, 1, 1, 4, 4)))
    reject("Ptolemy_omitted", quad((1, 1, 1, 9, 6, 6)))
    reject("midpoint_inequality_omitted", quad((1, 1, 1, 1, 4, 1)))
    reject("diagonal_constant_one", 2*SL <= 2)
    reject("regular_hexagon_maximizes", sum(euclidean(polygon_points(3)[i], polygon_points(3)[i+3]) for i in range(3)) <= 2)
    reject("even_antipodes_reach_r", check_polygon(4) and (4-1)**2+1 == 4**2)
    reject("cyclic_six_full", rank(mix(matching(2, cycle(3)[0]), matching(2, cycle(3)[1]), 1, 2),
                                  [2]*6, (0, 1, 2)) == 8)
    reject("cyclic_eight_one_component", dot(matching(2, cycle(4)[1]), matching(2, cycle(4)[2])) == 2)
    reject("split_copies_index", rank(split(a, 1), [2, 4, 4, 4, 2], (0, 4)) <= 2)
    reject("split_unreduced_first_party", uniform(split(x, 1), [4, 4, 4, 4, 2]))
    reject("split_unit_exception_disappears", rank(split(m, 1), [2, 4, 4, 4, 2], (1, 3)) == 16)
    reject("Chebyshev_without_normalization", cheb(8, F(5, 4)) == 1)
    reject("low_order_filter_sufficient", abs(filter_value(40, 1, 1, 40)) <= F(1, 2))
    reject("no_binomial_support_factor", sum(comb(20, i) for i in range(3)) == 3)
    reject("wrong_original_threshold", compare(ceilings(17)[0], plain(17, F(2))))
    reject("wrong_sharp_threshold", compare(ceilings(11)[1], improved(11, F(2))[0]))
    reject("dimension_eight_certified", ceilings(3)[1][0] < 1)
    reject("rounded_sqrt_two_up_as_lower", F(1415, 1000)**2 <= 2)
    reject("incorrect_decimal_lambda_two", F(923497, 10**6) < quotient(5, 4+SL))
    reject("entropy_of_half_zero", entropy(F(1, 2))[0] == 0)
    reject("negative_log_positive", log_bounds(F(3, 4))[0] > 0)
    check(len(names) >= 40, "negative control coverage")
    return sorted(names)


def main():
    report = dict(status="PASS", concentration_checks=concentration(), split=test_split(),
                  ordered_pair_trials=words_and_tails(), geometry_cases=geometry(), gap_units=10**9,
                  four_gaps=gaps(), split_gaps=split_bounds(), exact_limit_cases=limits(),
                  extraction_cases=signs_and_selections(), negative_controls=negative_controls())
    report.update(test_four())
    report.update(bucket_suite())
    report.update(filters())
    report["negative_count"] = len(report["negative_controls"])
    print(json.dumps(report, sort_keys=True, separators=(",", ":"), ensure_ascii=True))


if __name__ == "__main__":
    main()
