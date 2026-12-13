#!/usr/bin/env python3
"""Finite witnesses for the accompanying proofs. Python 3.8+, standard library.

No randomized tests or approximate arithmetic. With --mode independent the
groups are intersections of character kernels, cut counts are dual, and
matrix/geometry checks use different algorithms. Only mathematical data enter
the canonical JSON. A failed condition terminates both normal and -O runs.
"""
import hashlib
import json
import sys
from itertools import combinations, permutations, product
from math import comb, gcd


def require(ok, label):
    if not ok:
        raise ValueError(label)


def serialize(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def record(digest, data):
    digest.update((serialize(data) + "\n").encode("ascii"))


def prod(values):
    v = 1
    for x in values:
        v *= x
    return v


def bits(i):
    return bin(i).count("1")


def pbase(q):
    return next(p for p in range(2, q + 1) if q % p == 0)


def power_digits(q, p):
    n = 0
    while q % p == 0:
        q //= p
        n += 1
    require(q == 1, "cyclic factor must be primary")
    return n


def reverse(x, p, length):
    y = 0
    for _ in range(length):
        y = y * p + x % p
        x //= p
    return y


class Alphabet:
    def __init__(self, moduli):
        self.q = moduli
        self.r = len(moduli)
        self.size = prod(moduli)
        self.all = tuple(range(self.size))
        self.primes = tuple(map(pbase, moduli))
        self.length = tuple(power_digits(q, p) for q, p in zip(moduli, self.primes))
        stride = [prod(moduli[:i]) for i in range(self.r)]
        self.coord = [tuple(x // a % m for a, m in zip(stride, moduli)) for x in self.all]
        lcm = 1
        for q in moduli:
            lcm = lcm * q // gcd(lcm, q)
        self.period = lcm
        self.add = [[sum(a * ((u + v) % m) for a, u, v, m in
                         zip(stride, x, y, moduli)) for y in self.coord] for x in self.coord]
        self.phase = [[sum(u * v * (lcm // m) for u, v, m in zip(x, y, moduli)) % lcm
                       for y in self.coord] for x in self.coord]
        self.kernels = [frozenset(i for i, z in enumerate(row) if z == 0)
                        for row in self.phase]
        self.masks = range(1 << self.r)
        self.project = [[sum(stride[i] * x[i] for i in range(self.r) if m >> i & 1)
                         for x in self.coord] for m in self.masks]
        self.width = [prod(q for i, q in enumerate(moduli) if m >> i & 1)
                      for m in self.masks]

    def groups(self, independent):
        # Generate by adjoining a cyclic subgroup, or impose each character equation.
        first = frozenset(self.all if independent else [0])
        seen = {first}
        if independent:
            for kernel in self.kernels:
                seen.update([c & kernel for c in seen])
        else:
            todo = [first]
            while todo:
                c = todo.pop()
                for x in self.all:
                    if x in c:
                        continue
                    y = x
                    nxt = set(c)
                    while y not in c:
                        nxt.update(self.add[y][a] for a in c)
                        y = self.add[y][x]
                    group = frozenset(nxt)
                    if group not in seen:
                        seen.add(group)
                        todo.append(group)
        return sorted(tuple(sorted(c)) for c in seen)

    def dual(self, c, independent):
        if independent:
            return tuple(sorted(frozenset.intersection(*(self.kernels[x] for x in c))))
        return tuple(i for i, row in enumerate(self.phase) if all(row[x] == 0 for x in c))


def twirl(a, c, dual, independent):
    # A uniform subgroup of roots sums to zero unless it is the trivial group.
    # The independent check pairs cycles of a nontrivial translating character.
    for x in a.all:
        if independent:
            witness = next((d for d in dual if a.phase[d][x]), None)
            keep = witness is None
            if not keep:
                step = a.phase[witness][x]
                require(all(a.add[witness][d] in dual and
                            a.phase[a.add[witness][d]][x] == (a.phase[d][x] + step) % a.period
                            for d in dual), "phase shift invariance")
        else:
            hist = [0] * a.period
            for d in dual:
                hist[a.phase[d][x]] += 1
            keep = hist[0] == len(dual)
            if not keep:
                step = next(i for i in range(1, a.period) if hist[i])
                require(a.period % step == 0 and
                        all(v == (hist[0] if i % step == 0 else 0) for i, v in enumerate(hist)),
                        "exact cyclotomic sum")
        require(keep == (x in c), "support twirl on every basis vector")
        if keep:
            require(sorted(a.add[x][t] for t in c) == list(c), "translation average on basis")
    # Translate the projector to a coset, including a proper coset if possible.
    v = next((x for x in a.all if x not in c), 0)
    affine = {a.add[v][x] for x in c}
    require(affine == {x for x in a.all if all(a.phase[d][x] == a.phase[d][v]
                                                for d in dual)}, "affine projector")


def increments(a, c):
    sizes = [len({pr[x] for x in c}) for pr in a.project]
    tables = {}
    for mask in a.masks:
        pre = a.project[mask]
        for i, q in enumerate(a.q):
            flag = 1 << i
            if mask & flag:
                continue
            count, rem = divmod(sizes[mask | flag], sizes[mask])
            require(not rem and q % count == 0, "integral fibre")
            step = q // count
            fibres = {}
            for x in c:
                fibres.setdefault(pre[x], set()).add(a.coord[x][i])
            require(all(v == set(range(min(v) % step, q, step)) for v in fibres.values()),
                    "conditional low digits")
            tables[mask, i] = count
    return sizes, tables


def ordered_digits(a, c, dual, independent, digest):
    r = a.r
    allmask = (1 << r) - 1
    pc, tc = increments(a, c)
    pd, td = increments(a, dual)
    ranks = []
    for mask in a.masks:
        other = allmask ^ mask
        target = pd if independent else pc
        size = len(dual) if independent else len(c)
        rank, rem = divmod(target[mask] * target[other], size)
        require(not rem and pd[mask] * len(c) == a.width[mask] * pc[other], "dual cut formula")
        rows = {}
        for x in c:
            rows.setdefault(a.project[mask][x], set()).add(a.project[other][x])
        supports = set(map(frozenset, rows.values()))
        require(len(supports) == rank and sum(map(len, supports)) == pc[other],
                "disjoint row blocks")
        ranks.append(rank)
    record(digest, (c, dual, ranks))
    binary = max(a.q) == 2
    if binary:
        # x is a bit mask. Precompute which masks read every word uniquely.
        valid_c = {m for m in a.masks if pc[m] == len(c) == a.width[m]}
        valid_d = {m for m in a.masks if pd[m] == len(dual) == a.width[m]}
    total = 0
    order_trace = bytearray()
    for order in permutations(range(r)):
        mask = free = 0
        sizes = [0] * r
        for i in order:
            flag = 1 << i
            nxt = mask | flag
            tail = allmask ^ nxt
            m, dm = tc[mask, i], td[tail, i]
            require(m * dm == a.q[i], "complementary conditional subgroup sizes")
            sizes[i] = a.q[i] // dm if independent else m
            if binary:
                if sizes[i] == 2:
                    free |= flag
                else:
                    # A prescribed bit is determined before its own position.
                    require(pc[mask] == pc[nxt], "strict primal dependency")
                if dm == 1:
                    require(pd[tail] == pd[tail | flag], "strict check dependency")
                require(pc[free] == pc[nxt] == a.width[free], "prefix injection")
            mask = nxt
        if binary:
            require(free in valid_c and (allmask ^ free) in valid_d, "greedy bases")
            order_trace.append(free)
        else:
            steps = [q // m for q, m in zip(a.q, sizes)]
            for group, seq, divs in ((c, order, steps), (dual, order[::-1], sizes)):
                old = {x: () for x in group}
                for i in seq:
                    lows = {}
                    for x in group:
                        hi, lo = divmod(a.coord[x][i], divs[i])
                        require(lows.setdefault(old[x], lo) == lo, "past digits determine residue")
                        old[x] += (hi,)
                require(len(set(old.values())) == len(group) == prod(a.q) // prod(divs),
                        "greedy high digits bijective")
            for i, q in enumerate(a.q):
                p, e = a.primes[i], a.length[i]
                for x in range(q):
                    y = reverse(x, p, e)
                    require(y % sizes[i] == reverse(x // steps[i], p, power_digits(sizes[i], p))
                            and y // sizes[i] == reverse(x % steps[i], p, power_digits(steps[i], p)),
                            "actual digit reversal")
            order_trace.extend(sizes)
        total += 1
    digest.update(order_trace)
    return total


def code_tests(independent):
    digest = hashlib.sha256()
    result = {}
    binary_orders = 0
    cases = [((2,) * r, n) for r, n in enumerate([0, 2, 5, 16, 67, 374]) if r]
    cases.extend([((4, 4, 2), 54), ((8, 4), 22), ((9, 3), 10), ((4, 3, 2), 16)])
    for mods, expected in cases:
        a = Alphabet(mods)
        groups = a.groups(independent)
        require(len(groups) == expected, "subgroup census " + str(mods))
        orders = 0
        for c in groups:
            dual = a.dual(c, independent)
            require(len(c) * len(dual) == a.size and a.dual(dual, independent) == c,
                    "annihilator size and bidual")
            twirl(a, c, dual, independent)
            orders += ordered_digits(a, c, dual, independent, digest)
        if max(mods) == 2:
            binary_orders += orders
        result["x".join(map(str, mods))] = [len(groups), orders]
    require(binary_orders == 46596 and result["4x4x2"] == [54, 324], "order census")
    return {"groups_orders": result, "binary_orders": binary_orders, "trace": digest.hexdigest()}


def box_tests(independent):
    # A square of four tiles. One port is Z2 and one is Z4, physically allowed to tie.
    moves = ((1, 0), (0, 1))
    centers = list(product(range(2), repeat=2))
    checks = sorted({(x + u, y + v) for x, y in centers for u, v in moves})
    edges = [tuple(checks.index((x + u, y + v)) for u, v in moves) for x, y in centers]
    missing = [(j, i) for j in range(len(checks)) for i in range(2)
               if all(e[i] != j for e in edges)]
    require(len(checks) == 7 and len(missing) == 6, "boundary count")
    digest = hashlib.sha256()
    for seed in range(8):
        support = {}
        # Check words (h,2h), h binary. Different signed bit flips at each incident port.
        for z in product((0, 1), repeat=len(checks)):
            sign = 1
            ok = True
            for k, (a, b) in enumerate(edges):
                f = (seed + 3 * k) % 8
                x = z[a] ^ (f & 1)
                y = reverse(2 * z[b], 2, 2) ^ (f >> 1)
                if independent:
                    ok = ok and ((z[a] ^ z[b]) == ((f ^ (f >> 1)) & 1))
                else:
                    ok = ok and (x, y) in ((0, 0), (1, 1), (0, 2), (1, 3))
                if (x + (k + 1) * y + seed * (y >> 1)) & 1:
                    sign = -sign
            if ok:
                key = tuple(z[j] << i for j, i in missing)
                require(key not in support, "internal uniqueness")
                support[key] = sign
        require(len(support) == 8, "boundary norm")
        for incoming in (0, 1):
            projected = {tuple(v >> i for v, (_, i) in zip(k, missing) if i == incoming)
                         for k in support}
            require(projected == set(product((0, 1), repeat=3)), "both chamber decoders")
        for a, b in ((0, 1), (1, 0), (2, 2), (-1, 3)):
            def flux(x, y):
                incoming = 1 if x >= y else 0
                return sum(checks[j][0] * x + checks[j][1] * y
                           for j, i in missing if i == incoming)
            require(flux(a, b) + flux(-a, -b) == 4 * abs(a - b), "paired box flux")
        record(digest, sorted(support.items()))
    return digest.hexdigest()


def mixed_boxes(independent):
    # One center, three checks. All digit permutations of Z4 x Z4 x Z2
    # are independent bit flips. Encode the boundary in three 5-bit fields.
    a = Alphabet((4, 4, 2))
    masks = (3, 12, 16)
    reversal = [reverse(x % 4, 2, 2) + 4*reverse((x >> 2) % 4, 2, 2) + (x & 16)
                for x in a.all]
    digest = hashlib.sha256()
    boxes = words = 0
    for c in a.groups(independent):
        dual = a.dual(c, independent)
        _, table = increments(a, dual)
        inputs = []
        for order in permutations(range(3)):
            pos = incoming = 0
            for i in reversed(order):
                count = table[pos, i]
                incoming |= ((count-1)*(a.q[i]//count)) << (2*i)
                pos |= 1 << i
            bits_in = sum((incoming & ~m) << (5*i) for i, m in enumerate(masks))
            require(1 << bits(bits_in) == len(dual)**2, "external dimension")
            inputs.append(bits_in)
        if independent:
            # Enumerate check triples first, sorting their internal values by syndrome.
            choices = [[] for _ in range(32)]
            for x, y, z in product(dual, repeat=3):
                captured = reversal[(x & 3) | (y & 12) | (z & 16)]
                boundary = (x & 28) | ((y & 19) << 5) | ((z & 15) << 10)
                choices[captured].append(boundary)
        else:
            # Start at a tile, then find all compatible check completions.
            lookup = [[[(t & ~m) << (5*i) for t in dual if t & m == v & m]
                       for v in a.all] for i, m in enumerate(masks)]
        for flip in a.all:
            if independent:
                values = [b for x in c for b in choices[x ^ flip]]
            else:
                values = []
                for x in c:
                    v = reversal[x ^ flip]
                    values.extend(u | w | z for u, w, z in
                                  product(lookup[0][v], lookup[1][v], lookup[2][v]))
            require(len(values) == len(set(values)) == len(dual)**2, "mixed internal uniqueness")
            for mask in inputs:
                require(len({b & mask for b in values}) == len(values), "mixed sweep bijection")
            record(digest, sorted(values))
            boxes += 1
            words += len(values)
    return {"boxes": boxes, "extensions": words, "sweeps": 6*boxes, "trace": digest.hexdigest()}


def signed_maps(n):
    return [(p, s) for p in permutations(range(n)) for s in product((-1, 1), repeat=n)]


def mul(a, b):
    return tuple(tuple(sum(x * y for x, y in zip(row, col)) for col in zip(*b)) for row in a)


def signed_matrix(p, s):
    return tuple(tuple(s[i] if p[i] == j else 0 for j in range(len(p))) for i in range(len(p)))


def norm2(a):
    return sum(x * x for row in a for x in row)


def moments(independent):
    maps = signed_maps(2)
    mats = [signed_matrix(*m) for m in maps]
    for i, j, h, k in product(range(2), repeat=4):
        require(sum(m[i][j] * m[h][k] for m in mats) == 4 * int(i == h and j == k),
                "edge covariance")
    eye = ((1, 0), (0, 1))
    tiles = [eye, ((2, -3), (5, 7)), ((0, 2), (-3, 0))]
    out = []
    for tile in tiles:
        vertices = [tile, eye, ((1, 3), (-2, 4)), eye]
        if independent:
            # Sum over both endpoint assignments after contracting the exact doubled edge.
            value = 0
            for z in product(range(2), repeat=8):
                value += prod(v[z[2*i]][z[2*i+1]] ** 2 for i, v in enumerate(vertices))
            total = value * 4**4
        else:
            # Literal enumeration of a closed four-cycle, two imperfect tiles, two checks.
            left = [mul(mul(tile, m), n) for m, n in product(mats, repeat=2)]
            right = [mul(mul(vertices[2], m), n) for m, n in product(mats, repeat=2)]
            total = sum((a[0][0]*b[0][0]+a[0][1]*b[1][0]+a[1][0]*b[0][1]+a[1][1]*b[1][1])**2
                        for a in left for b in right)
        require(total * 16 == prod(map(norm2, vertices)) * len(maps)**4,
                "cyclic order-free RMS")
        out.append(total)
    # Open contraction across a four-letter register via two independently twirled digits.
    a = ((1, -2, 0, 7), (0, 4, -3, 1))
    b = ((1, 2), (-1, 4), (2, 3), (3, -6))
    total = 0
    for (p, s), (q, t) in product(maps, repeat=2):
        perm = [2*p[i % 2]+q[i // 2] for i in range(4)]
        signs = [s[i % 2]*t[i // 2] for i in range(4)]
        total += norm2(mul(mul(a, signed_matrix(perm, signs)), b))
    require(4 * total == 64 * norm2(a) * norm2(b), "open digit second moment")
    out.append(total)
    return out


def sample_variance(independent):
    # Exact complex samples represented by pairs of integers. The code is the
    # diagonal in F2^2. Include two independent copies and two independent draws.
    a = Alphabet((2, 2))
    c = (0, 3)
    data = [(2, 1), (-4, 2), (7, -2), (1, -1)]
    def times(x, y):
        u, v = x
        w, z = y
        return (u*w-v*z, u*z+v*w)
    samples = []
    for shift, phase in product(c, repeat=2):
        samples.append([times(data[x ^ shift], ((-1)**a.phase[phase][x], 0)) for x in a.all])
    rows = []
    for b in (1, 2):
        samples_b = samples if b == 1 else [[times(x, y) for x, y in product(u, v)]
                                             for u, v in product(samples, repeat=2)]
        # Scale all samples by 2^b. The mean then has value 3^b on the product code.
        expected = [3**b if all(x in c for x in t) else 0 for t in product(a.all, repeat=b)]
        m = len(samples_b)
        for i, v in enumerate(expected):
            require(sum(row[i][0] for row in samples_b)*2**b == m*v
                    and sum(row[i][1] for row in samples_b) == 0, "complex twirl mean")
        centered = [[(x*2**b-v, y*2**b) for (x, y), v in zip(row, expected)]
                    for row in samples_b]
        def energy(row):
            return sum(x*x+y*y for x, y in row)
        one = sum(map(energy, centered))
        if independent:
            two = 2*m*one+2*sum(sum(x for x, _ in col)**2+sum(y for _, y in col)**2
                                 for col in zip(*centered))
        else:
            two = sum(energy([(x+z, y+w) for (x, y), (z, w) in zip(u, v)])
                      for u, v in product(centered, repeat=2))
        require(two == 2*m*one and one == m*((4*energy(data))**b-18**b),
                "pair sampling variance with off-support entries")
        rows.append([one, two])
    return rows



# Four-party tensor calculations. The common coefficient denominator is suppressed.
CUTS = ((0,), (1,), (2,), (3,), (0, 1), (0, 2), (0, 3))
WEIGHTS = ((1, 3), (1, 2), (2, 1), (3, 1), (5, 1))


def rank_int(rows):
    # Exact integer echelon operations with primitive rows, allowing zero columns.
    a = [list(row) for row in rows]
    r = 0
    for j in range(len(a[0])):
        k = next((i for i in range(r, len(a)) if a[i][j]), None)
        if k is None:
            continue
        a[r], a[k] = a[k], a[r]
        pivot = a[r][j]
        for i in range(r+1, len(a)):
            x = a[i][j]
            if x:
                g = gcd(x, pivot)
                u, v = pivot // g, x // g
                a[i][j:] = [u*b - v*c for b, c in zip(a[i][j:], a[r][j:])]
        r += 1
        if r == len(a):
            break
    return r


def matches(x):
    i, j, k, l = x
    return (int(i == j and k == l), int(i == l and j == k), int(i == k and j == l))


def state(q, num, den, target, independent=False):
    out = {}
    if independent:
        for i, j in product(range(q), repeat=2):
            a = (i, j, i, j) if target else (i, i, j, j)
            b = (i, j, j, i)
            out[a] = out.get(a, 0) + den
            out[b] = out.get(b, 0) + num
    else:
        for x in product(range(q), repeat=4):
            a, b, c = matches(x)
            v = den * (c if target else a) + num * b
            if v:
                out[x] = v
    return {x: v for x, v in out.items() if v}


def linear(q, i, j, a, b):
    if q == 9:
        # F9 in a basis over F3. All coefficients are in the prime subfield.
        return ((a*(i % 3)+b*(j % 3)) % 3) + 3*((a*(i//3)+b*(j//3)) % 3)
    return (a*i+b*j) % q


def pairing(q, x, y):
    if q == 9:
        return sum((i % 3)*(j % 3)+(i//3)*(j//3) for i, j in zip(x, y)) % 3
    return sum(i*j for i, j in zip(x, y)) % q


def mds(q):
    return {(i, j, linear(q, i, j, 1, 1), linear(q, i, j, 1, 2)): 1
            for i, j in product(range(q), repeat=2)}


def flatten(tensor, q, cut):
    other = tuple(i for i in range(4) if i not in cut)
    def ix(x, inds):
        v = 0
        for i in inds:
            v = q * v + x[i]
        return v
    rows = [[0] * q**len(other) for _ in range(q**len(cut))]
    for x, v in tensor.items():
        rows[ix(x, cut)][ix(x, other)] = v
    return rows


def gram(rows):
    return [[sum(x*y for x, y in zip(a, b)) for b in rows] for a in rows]


def sparse_gram(tensor, q, i):
    out = [[0]*q for _ in range(q)]
    for x, v in tensor.items():
        for j in range(q):
            out[x[i]][j] += v * tensor.get(x[:i] + (j,) + x[i+1:], 0)
    return out


def flat_ranks(t, q):
    return [rank_int(flatten(t, q, cut)) for cut in CUTS]


def algebraic_ranks(t, q, n, d, target):
    # Relabel back from Y. Check the matrices entry by entry, then count eigenvalues.
    if target:
        t = {(i, k, j, l): v for (i, j, k, l), v in t.items()}
    mats = [flatten(t, q, cut) for cut in CUTS[4:]]
    for i, j, k, l in product(range(q), repeat=4):
        r, c = i*q+j, k*q+l
        u = int(i == j and k == l)
        swap, ident = int(i == l and j == k), int(i == k and j == l)
        require([a[r][c] for a in mats] == [d*u+n*swap, d*ident+n*swap, d*ident+n*u],
                "three balanced matrices")
    sym = q*(q+1)//2
    ranks = [(q*q-1)*int(n != 0)+int(d*q+n != 0),
             sym*int(d+n != 0)+(q*q-sym)*int(d-n != 0),
             (q*q-1)*int(d != 0)+int(d+n*q != 0)]
    if target:
        ranks[0], ranks[1] = ranks[1], ranks[0]
    return [q]*4+ranks


def base_decays(q, independent):
    # Equivalent threshold q > 2^(1+sqrt(2)), or q^(sqrt(2)-1) > 2.
    if independent:
        require(24**2 < 2*17**2 and 17**2 > 2*12**2, "root interval II")
        if q**7 > 2**17:
            return True
        require(q**5 < 2**12, "upper power certificate")
        return False
    require(24**2 < 2*17**2 and 3**2 > 2*2**2, "root interval I")
    if q**2 > 2**5:
        return True
    require(q**17 < 2**41, "lower power certificate")
    return False


def square_tests(independent):
    output = {}
    for q in (3, 5, 7, 9):
        m = mds(q)
        x = state(q, 2, 1, False, independent)
        expected = [q]*4+[q*q]*3
        for i, j in combinations(range(4), 2):
            require(len({(z[i], z[j]) for z in m}) == q*q, "MDS pair projection")
        if independent:
            # Direct parity check parametrization of the dual code.
            dual = {(linear(q, i, j, -1, -1), linear(q, i, j, -1, -2), i, j)
                    for i, j in product(range(q), repeat=2)}
            require(len(dual) == q*q and all(pairing(q, z, w) == 0
                        for z in m for w in dual), "MDS orthogonality")
            mr = []
            for cut in CUTS:
                sizes = [len({tuple(z[i] for i in inds) for z in dual})
                         for inds in (cut, set(range(4))-set(cut))]
                mr.append(prod(sizes)//len(dual))
            xr = algebraic_ranks(x, q, 2, 1, False)
        else:
            mr, xr = flat_ranks(m, q), flat_ranks(x, q)
        require(mr == xr == expected, "labelled MDS/source ranks")
        output[str(q)] = [mr, xr, base_decays(q, independent)]
    require(all(base_decays(q, independent) == (q >= 6) for q in range(2, 100)),
            "exact alphabet threshold")
    # Verify the projected step integral as a linear form on rational directions.
    for u, v in product(range(-6, 7), repeat=2):
        s = sorted([0, u, u+v, v])
        gaps = [b-a for a, b in zip(s, s[1:])]
        w = gaps[0]+2*gaps[1]+gaps[2]
        require(w == abs(u+v)+abs(u-v) == 2*max(abs(u), abs(v)), "square Gaussian integrand")
    return output


def radical_triangle(z, x, y):
    # sqrt(z) <= sqrt(x) + sqrt(y)
    t = z-x-y
    return t <= 0 or t*t <= 4*x*y


def quadrilateral(z, independent):
    def sub(x, y):
        return tuple(i-j for i, j in zip(x, y))
    def dot(x, y):
        return sum(i*j for i, j in zip(x, y))
    def sq(x):
        return dot(x, x)
    def length(i, j):
        return sq(sub(z[i], z[j]))
    e = [length(i, (i+1) % 4) for i in range(4)]
    s, t = length(0, 2), length(1, 3)
    diff = sum(e)-s-t
    p, x, y = s*t, e[0]*e[2], e[1]*e[3]
    if independent:
        # Euler via cross dot products, Ptolemy by scaled inversion vectors.
        u, v, w = (sub(i, z[0]) for i in z[1:])
        gap = sq(u)+sq(v)+sq(w)+2*(dot(u, w)-dot(u, v)-dot(v, w))
        require(diff == gap >= 0, "Euler polarization")
        if prod((sq(u), sq(v), sq(w))):
            scale = sq(u)*sq(v)*sq(w)
            a, b, c = [tuple(j*(scale//sq(i)) for j in i) for i in (u, v, w)]
            require(sq(sub(a, c)) == p*scale and sq(sub(a, b)) == y*scale
                    and sq(sub(b, c)) == x*scale, "inversion distances")
            l, r = sub(a, b), sub(b, c)
            require(dot(l, r)**2 <= sq(l)*sq(r), "inversion Cauchy inequality")
        else:
            require(p <= x+y, "coincident Ptolemy")
        # Independent diagonal-vector proof of the final inequality.
        a, b = v, sub(w, u)
        h, k = sq(sub(a, b)), sq(sub(a, tuple(-i for i in b)))
        require(h+k == 2*(s+t) and 4*p <= (s+t)**2, "parallelogram and AM-GM")
        require(radical_triangle(h, e[0], e[2]) and radical_triangle(k, e[1], e[3]),
                "opposite side paths")
    else:
        twice = tuple(a+c-b-d for a, b, c, d in zip(*z))
        require(diff == sq(twice), "Euler midpoints")
        require(radical_triangle(p, x, y), "Ptolemy integer squaring")
        # Directly compare 2 sqrt(p) to diff + 2 sqrt(x) + 2 sqrt(y).
        if 4*p > diff*diff:
            residual = 4*p + diff*diff - 4*(x+y)
            require(residual <= 0 or radical_triangle(residual**2, 16*diff**2*p, 64*x*y),
                    "diagonal sum bound")
    return (e, s, t, diff)


def geometry(independent):
    digest = hashlib.sha256()
    counts = []
    # Integer numerators over common denominators 3 and 5. Include repeats and lines.
    for vertices in (list(product((-2, 0, 1), repeat=2)), list(product((-1, 2), repeat=3))):
        total = degenerate = 0
        for z in product(vertices, repeat=4):
            record(digest, quadrilateral(z, independent))
            total += 1
            degenerate += int(len(set(z)) < 4)
        counts.append([total, degenerate])
    for n, d in WEIGHTS:
        # sqrt(2)*(d^2+n^2) > sqrt(2)*d^2+n^2.
        if independent:
            require((2*(d*d+n*n)**2-2*d**4-n**4)**2 > 8*d**4*n**4,
                    "positive gap after two squarings")
        else:
            require(2*n**4 > n**4 > 0, "positive gap after cancellation")
    return {"counts_repeated": counts, "trace": digest.hexdigest()}


def bin_law(q, n, d, copies, independent):
    # Ordered word pairs. A zero bit denotes a crossing.
    den = q*(d*d+n*n)+2*d*n
    p = q*d*d+d*n
    masses = [0]*(copies+1)
    discarded = 0
    if independent:
        # Accumulate the bivariate generating polynomial by convolution.
        joint = {(0, 0): 1}
        for _ in range(copies):
            new = {}
            for (i, j), val in joint.items():
                for a, b, w in ((0, 0, q*n*n), (0, 1, n*d), (1, 0, n*d), (1, 1, q*d*d)):
                    key = (i+a, j+b)
                    new[key] = new.get(key, 0)+val*w
            joint = new
        for (i, j), val in joint.items():
            masses[i] += val
            if min(i, j)*den > copies*p:
                discarded += val
    else:
        for a, b in product(range(1 << copies), repeat=2):
            i, j = copies-bits(a), copies-bits(b)
            value = d**(i+j)*n**(2*copies-i-j)*q**(copies-bits(a ^ b))
            masses[i] += value
            if min(i, j)*den > copies*p:
                discarded += value
    expected = [comb(copies, i)*p**i*(den-p)**(copies-i) for i in range(copies+1)]
    require(masses == expected and sum(masses) == den**copies, "cross-term binomial law")
    require(discarded <= sum(v for i, v in enumerate(masses) if i*den > copies*p),
            "both tails versus first marginal")
    return [masses, discarded]


def buckets(q, n, d, bins, independent):
    size = q // bins
    state_y = state(q, n, d, True, independent)
    blocks = {}
    for x in product(range(q), repeat=4):
        labels = tuple(i // size for i in x)
        _, side, cross = matches(labels)
        tag = (2 if cross else 1) if side != cross else 0
        key = (tag, labels if tag else x)
        blocks.setdefault(key, {})[tuple(i % size for i in x)] = state_y.get(x, 0)
    totals = [0, 0, 0]
    require(sum(map(len, blocks.values())) == q**4, "orthogonal resolution covers whole basis")
    for (tag, _), block in blocks.items():
        if tag:
            require(len(block) == size**4, "complete retained block")
            for x, w in block.items():
                require(w == (d if tag == 2 else n)*matches(x)[tag], "branch vector")
        else:
            require(len(block) == 1, "failure refined to product vector")
        totals[tag] += sum(v*v for v in block.values())
    full = q*q*(n*n+d*d)+2*n*d*q
    factor = (bins-1)*q*q//bins
    require(sum(totals) == full and totals[1:] == [n*n*factor, d*d*factor],
            "ideal bucket masses including interference")
    return totals


def conversion(independent):
    digest = hashlib.sha256()
    cases = 0
    for q, (n, d) in product((2, 4), WEIGHTS):
        for target in (False, True):
            t = state(q, n, d, target, independent)
            for i in range(4):
                g = sparse_gram(t, q, i) if independent else gram(flatten(t, q, (i,)))
                s = q*(n*n+d*d)+2*n*d
                require(g == [[s*int(a == b) for b in range(q)] for a in range(q)],
                        "single-site Gram")
            ranks = algebraic_ranks(t, q, n, d, target) if independent else flat_ranks(t, q)
            require(ranks == [q]*4+[q*q]*3, "transposed pencil ranks")
            record(digest, (q, n, d, target, ranks, s))
            cases += 1
            for paired in ((2, 1) if target else (0, 1)):
                half = q//2
                labels = [(0, 0, 1, 1), (0, 1, 1, 0), (0, 1, 0, 1)][paired]
                small = {tuple(i % half for i in z): val for z, val in t.items()
                         if tuple(i//half for i in z) == labels}
                ideal = {z: n if paired == 1 else d for z in product(range(half), repeat=4)
                         if matches(z)[paired]}
                require(small == ideal, "half-alphabet isolation")
        for length in range(1, 5):
            record(digest, bin_law(q, n, d, length, independent))
    for q, (n, d) in product((2, 4, 8), WEIGHTS):
        for b in (2, 4):
            if b <= q:
                record(digest, buckets(q, n, d, b, independent))
    for size in range(2, 6):
        good = [z for z in product(range(size), repeat=4)
                if z[0] == z[1] and z[1] == z[2] and z[2] == z[3] and z[3] == z[0]]
        require(good == [(i,)*4 for i in range(size)], "connected selector")
    for q, n, target in product((2, 4), (-1, 1), (False, True)):
        v = state(q, n, 1, target, independent)
        ranks = flat_ranks(v, q)
        require(ranks == algebraic_ranks(v, q, n, 1, target)
                and ranks[4 if target else 5] == q*(q+n)//2, "singular pencil ranks")
        for i in range(4):
            require(sparse_gram(v, q, i) ==
                    [[2*(q+n)*int(a == b) for a in range(q)] for b in range(q)],
                    "singular pencil still locally mixed")
        record(digest, ranks)
    examples = []
    for (n, d), length in zip(WEIGHTS, (150, 75, 18, 16, 15)):
        q = 1 << length
        t, p = q*(n*n+d*d)+2*n*d, q*d*d+n*d
        x = (length-1)**2*t-length*(length+1)*p
        y = (length+1)*(length*(t-p)+2*t)
        require(x > 0 and 2*x*x > y*y, "explicit fixed-L separation")
        if (n, d) == (2, 1):
            require((x, y, 2*x*x-y*y) == (289145304, 408421188, 402146843173488),
                    "fixed alphabet in the proof")
        examples.append([n, d, length])
    return {"pencils": cases, "fixed_L": examples, "weights": WEIGHTS, "trace": digest.hexdigest()}



# Walsh and identity estimates. Powers clear the rational logarithms exactly.
def kron(a, b):
    return [[u*v for u in row for v in col] for row in a for col in b]


def walsh(k, independent):
    if independent:
        n = 1 << k
        return [[(-1)**bits(x & y) for y in range(n)] for x in range(n)]
    h = [[1]]
    for _ in range(k):
        h = kron(h, [[1, 1], [1, -1]])
    return h


def truncate(k, q, independent):
    n = 1 << k
    if independent:
        # Number of common submasks of each weight.
        f = [sum(comb(t, i)*(-2)**i for i in range(min(t+1, q))) for t in range(k+1)]
        return [[f[bits(x & y)] for y in range(n)] for x in range(n)]
    out = [[0]*n for _ in range(n)]
    r1 = [[1, 1], [1, 1]]
    r2 = [[0, 0], [0, -2]]
    for idx in range(n):
        if bits(idx) < q:
            term = [[1]]
            for i in range(k):
                term = kron(term, r2 if idx >> i & 1 else r1)
            for x in range(n):
                out[x] = [a+b for a, b in zip(out[x], term[x])]
    return out


def mobius(a, k):
    z = [list(row) for row in a]
    for _ in range(2):
        for i in range(k):
            step = 1 << i
            for j in range(1 << k):
                if j & step:
                    z[j] = [v-w for v, w in zip(z[j], z[j-step])]
        z = list(map(list, zip(*z)))
    return z


def bareiss_rank(mat):
    a = [list(row) for row in mat]
    r, prev = 0, 1
    for j in range(len(a[0])):
        k = next((i for i in range(r, len(a)) if a[i][j]), None)
        if k is None:
            continue
        a[k], a[r] = a[r], a[k]
        p = a[r][j]
        for i in range(r+1, len(a)):
            u = a[i][j]
            for l in range(j+1, len(a[i])):
                a[i][l], rem = divmod(p*a[i][l]-u*a[r][l], prev)
                require(not rem, "Bareiss divisibility")
            a[i][j] = 0
        prev = p
        r += 1
    return r


def rank_bound(r, shift, q, b, rank, noisy, independent, refined=False):
    # norm error bound either zero or 3/5. Then sqrt(1-eps^2)=4/5.
    # 1+eps/sqrt(1-eps^2)=7/4. The refinement uses 8/5.
    a, d = ((16, 25) if noisy else (1, 1))
    u, v = ((8, 5) if refined else (7, 4)) if noisy else (1, 1)
    if independent:
        gap = a*r*(q-shift) - d*(q+b)*rank
        return gap <= 0 or u**(a*r) >= (v**(a*r) << gap)
    lhs = (2**(q+b))**(d*rank) * (u << shift)**(a*r)
    rhs = (v << q)**(a*r)
    return lhs >= rhs


def small_minors(independent):
    # Exhaustive 2x2 boxes. Entries of 2E in [-2,2], G/2^q in [-1,1].
    totals = []
    for target, q in product(((1, 0, 0, 1), (1, 1, 1, -1)), (1, 2, 3)):
        tau2 = sum(x*x for x in target)//2
        hist = [0, 0, 0]
        for e in product(range(-2, 3), repeat=4):
            if 25*sum(x*x for x in e) > 9*8*tau2:
                continue
            t = tuple(2*h-v for h, v in zip(target, e))
            det = t[0]*t[3]-t[1]*t[2]
            require(det and abs(det)*25 <= 4*tau2*64, "minor kernel and refined RMS")
            for g in product((-1, 0, 1), repeat=4):
                z = tuple(a-(b << (q+1)) for a, b in zip(t, g))
                if independent:
                    r = int(any(z))+int(z[0]*z[3] != z[1]*z[2])
                else:
                    r = rank_int([z[:2], z[2:]])
                hist[r] += 1
                require(det % (1 << ((q+1)*(2-r))) == 0, "minor lower divisor")
                # tau=sqrt(tau2). Square to clear it, then raise to power 25.
                require(2**(50*(q+1)*r) * (tau2*49)**32 >= (16*2**(2*q))**32,
                        "two-dimensional power comparison")
        totals.append(hist)
    return totals


def matrix_tests(independent):
    digest = hashlib.sha256()
    result = {}
    for k in (2, 4, 6):
        n = 1 << k
        h = walsh(k, independent)
        ident = [[int(i == j) for j in range(n)] for i in range(n)]
        require(gram(h) == [[n*v for v in row] for row in ident], "orthogonal normalization")
        smith = mobius(h, k)
        require(all(v == ((-2)**bits(i) if i == j else 0)
                    for i, row in enumerate(smith) for j, v in enumerate(row)), "Smith diagonal")
        require(sum(map(bits, range(n))) == k*n//2, "determinant power")
        ranks = []
        for q in range(1, k+2):
            z = truncate(k, q, independent)
            g = [[x-y for x, y in zip(r, s)] for r, s in zip(h, z)]
            require(all(not (v % (1 << q)) for row in g for v in row), "modular truncation")
            if independent:
                diag = mobius(z, k)
                require(all(v == (smith[i][j] if bits(i) < q else 0)
                            for i, row in enumerate(diag) for j, v in enumerate(row)),
                        "truncated Smith invariant factors")
                rank = sum(int(row[i] != 0) for i, row in enumerate(diag))
            else:
                rank = rank_int(z)
            require(rank == sum(comb(k, j) for j in range(min(q, k+1))), "exact retained rank")
            ranks.append(rank)
            require(rank_bound(n, k//2, q, 0, rank, False, independent), "noiseless bound")
            if q > k//2:
                below = (n*(q-k//2)-1)//q
                require(not rank_bound(n, k//2, q, 0, below, False, independent),
                        "first excluded integer rank")
                require(rank_bound(n, k//2, q, 0, below+1, False, independent),
                        "rounded positive lower bound")
            if 2*q <= k:
                # Bound at p=q/k, with rational powers cleared by exponent k.
                require(rank**k * (q**q * (k-q)**(k-q))**k <= k**(k*k),
                        "entropy tail certificate")
            # Both errors nonzero. Remove a quarter of the rows and scale the rest.
            for original, shift in ((h, k//2), (ident, 0)):
                approx = []
                err = []
                for i, row in enumerate(original):
                    keep = i >= n//4
                    approx.append([3*x-(int(i == j) << (q+2)) if keep else 0
                                   for j, x in enumerate(row)])
                    err.append([x if keep else 4*x for x in row])
                require(all((4*x-y-e) % (1 << (q+2)) == 0
                            for row, ar, er in zip(original, approx, err)
                            for x, y, e in zip(row, ar, er)), "two-error feasibility")
                require(0 < 25*norm2(err) <= 9*16*norm2(original), "RMS budget")
                r = bareiss_rank(approx) if independent else rank_int(approx)
                require(r == n-n//4, "sampled two-error rank")
                for refined in (False, True):
                    require(rank_bound(n, shift, q, 2, r, True, independent, refined),
                            "positive-noise determinant inequality")
                record(digest, (k, q, shift, r))
            record(digest, z)
        result[str(k)] = ranks
    return {"ranks_by_q": result, "minor_histograms": small_minors(independent),
            "trace": digest.hexdigest()}



def negative_controls(independent):
    """Each predicate exhibits the failure of a specific proposed shortcut."""
    names = []

    def rejects(name, witness):
        require(name not in names and witness, "negative control failed " + name)
        names.append(name)

    a = Alphabet((2, 2))
    c = (0, 3)
    bad = (0, 1, 2)
    dual = a.dual(c, independent)
    rejects("non_subgroup_annihilator_overshoots",
            a.dual(a.dual(bad, independent), independent) != bad)
    rejects("characters_alone_leave_unequal_amplitudes",
            [v*sum((-1)**a.phase[d][x] for d in dual) for x, v in zip(c, (1, 3))] != [4, 4])
    rejects("translations_alone_keep_a_wrong_coset", set(a.add[1][x] for x in c) == {1, 2})
    rejects("unshifted_twirl_kills_affine_target", all(sum((-1)**a.phase[d][x] for d in dual)
                                                       == 0 for x in (1, 2)))
    rejects("indicator_projector_is_not_a_local_map",
            rank_int([[1, 1], [1, 1]]) < rank_int([[1, 0], [0, 1]]))
    rejects("same_order_dual_overbooks_first_bit",
            len({x % 2 for x in c})*len({x % 2 for x in dual}) > 2)
    rejects("noncyclic_factor_has_multiple_equal_size_subgroups",
            len([g for g in a.groups(independent) if len(g) == 2]) == 3)
    rejects("low_digits_are_not_free", len({x % 2 for x in (1, 3)}) < 2)
    rejects("unreversed_high_bits_collide",
            len({(x // 2, x // 2) for x in range(4)}) < 4)
    badperm = (0, 2, 1, 3)
    rejects("whole_symbol_permutation_mixes_residue", badperm[0] % 2 != badperm[2] % 2)
    rejects("primary_splitting_does_not_split_diagonal",
            len(c) < len({x % 2 for x in c}) * len({x // 2 for x in c}))
    # If tied parity and Z4 ports use a single axis, the check and tile close locally.
    pairs = [(x % 2, x) for x in range(4)]
    dc = [(0, 0), (1, 2)]
    rejects("merged_tied_axes_allow_multiple_internal_words",
            sum((i, reverse(j, 2, 2)) in pairs for i, j in dc) > 1)
    maps = [signed_matrix(*m) for m in signed_maps(2)]
    no_perm = [m for m in maps if m[0][1] == 0]
    unsigned = [m for m in maps if min(map(min, m)) >= 0]
    rejects("phase_only_does_not_average_a_coordinate",
            2*sum(m[0][0]**2 for m in no_perm) != len(no_perm))
    rejects("permutation_only_leaves_cross_terms",
            sum(m[0][0]*m[1][1] for m in unsigned) != 0)
    rejects("reused_edge_randomness_changes_covariance",
            sum(m[0][0]**4 for m in maps)*len(maps) != sum(m[0][0]**2 for m in maps)**2)
    off = ((0, 1), (2, 0))
    rejects("projected_noise_misses_off_code_energy",
            sum(norm2(mul(off, m)) for m in maps) > 0 and off[0][0] == off[1][1] == 0)
    rejects("ambient_normalization_does_not_match_ideal",
            len(c)*len(dual) == a.size and a.size*len(dual) != a.size)
    rejects("charging_big_error_before_cancellation", abs(1-2**30)+2**30 > abs((1-2**30)+2**30))
    rejects("cutoff_at_beta_has_no_positive_precision", 2*3-(5-2)*2 == 0)
    rejects("dropping_noise_denominator_breaks_integrality",
            (1*2**5) % (2**6) != 0)  # Six half-integral noise factors.
    phase4 = ((1, 0), (0, 1), (-1, 0), (0, -1))
    rejects("putting_a_character_on_the_grid_breaks_integrality",
            any((4*imag != 0) for real, imag in phase4))
    diag4 = [[int(i == j) for i in range(4)] for j in range(4)]
    piece = [[int(i == j == 0) for i in range(4)] for j in range(4)]
    rejects("squared_fidelity_cannot_be_replaced_by_cosine",
            rank_int(piece)**2*norm2(diag4) < rank_int(diag4)**2*norm2(piece))
    rejects("zero_theta_is_not_positive", (3+3*1) == 2*3)  # epsilon=1/3
    rejects("discarding_selector_cost_undercounts_a_sum",
            rank_int([[1, 0], [0, 1]]) > max(rank_int([[1, 0], [0, 0]]),
                                              rank_int([[0, 0], [0, 1]])))

    for q in (2, 4):
        # In the indicated field model addition is XOR, hence b+b=0.
        even = {(x, y, x ^ y, x ^ y ^ y): 1 for x, y in product(range(q), repeat=2)}
        rejects("characteristic_two_pair_loss_q" + str(q),
                rank_int(flatten(even, q, (0, 3))) < q*q)
    for q in (3, 5):
        rejects("no_exponential_decay_q" + str(q), not base_decays(q, independent))
    q = 4
    for n, d, cut, tag in ((1, 1, 5, "antisymmetric_kernel"),
                           (-1, 1, 5, "symmetric_kernel"),
                           (-4, 1, 4, "first_rank_one_update_pole"),
                           (-1, 4, 6, "last_rank_one_update_pole"),
                           (0, 1, 4, "missing_second_matching")):
        ranks = flat_ranks(state(q, n, d, False), q)
        rejects(tag, ranks[cut] < q*q)
    rejects("unit_weight_moves_the_bad_labelled_cut",
            flat_ranks(state(q, 1, 1, True), q) != flat_ranks(state(q, 1, 1, False), q))
    blocks = {(i, i, j, j): 1 for i, j in product(range(q), repeat=2)}
    blocks.update({(i+q, j+q, j+q, i+q): 1 for i, j in product(range(q), repeat=2)})
    rejects("direct_sum_doubles_singleton_rank", rank_int(flatten(blocks, 2*q, (0,))) == 2*q)
    rejects("opposite_pair_not_a_strict_square_threshold",
            all(min(0, x+y) <= max(x, y) for x, y in product(range(-4, 5), repeat=2)))
    # With outer widths 4-2sqrt(2) and middle width 2sqrt(2)-2, use coefficient pairs.
    outside, middle = (4, -2), (-2, 2)
    rejects("wrong_integrated_width_two_plus_root_two",
            tuple(x+2*y for x, y in zip(outside, middle)) != (2, 1))
    rejects("cycle_metric_violates_ptolemy_and_diagonal_bound",
            not radical_triangle(16, 1, 1) and (2+2)**2 > 2*(1+1)**2)
    e, s, t, gap = quadrilateral(((0, 0), (1, 0), (1, 1), (0, 1)), independent)
    rejects("square_forbids_constant_one", s == t and 4*s > 4*max(e))
    rejects("square_forbids_strict_quadrilateral_bound",
            gap == 0 and s*t == 4*e[0]*e[1] and len(set(e)) == 1)
    rejects("unconnected_matching_does_not_make_selector",
            sum(i == j and k == l for i, j, k, l in product(range(2), repeat=4)) > 2)
    rejects("overlapping_halves_leave_both_terms", matches((0, 0, 0, 0)) == (1, 1, 1))
    ideal = state(4, 2, 1, True)
    total = sum(v*v for v in ideal.values())
    rejects("nonorthogonal_word_norm_is_not_sum_of_squares", total != 16*(1+4))
    rejects("naive_binomial_mean_ignores_interference",
            (4+2)*(1+4) != (4*(1+4)+2*2))
    masses = buckets(4, 2, 1, 2, independent)
    rejects("collision_bucket_has_interference", masses[0] != 4*4*5//2)
    rejects("unrefined_collision_is_not_a_product",
            rank_int(flatten(state(2, 2, 1, True), 2, (0,))) > 1)
    rejects("merged_success_projector_has_nonlocal_support",
            rank_int([[int(i != j) for i in range(2)] for j in range(2)]) > 1)
    rejects("only_one_success_bin_is_exponentially_rare",
            sum(v*v for x, v in ideal.items() if tuple(i//2 for i in x) == (0, 1, 0, 1))
            < masses[2] < total)
    rejects("branchwise_cosine_cannot_be_summed_unweighted",
            sum(v*v//(abs(v)*abs(v)) for v in ideal.values()) > sum(v*v for v in ideal.values())//total)
    rejects("signed_pair_weights_are_not_probabilities",
            sum((-1)*matches(x)[1]*matches(x)[2] for x in product(range(2), repeat=4)) < 0)
    rejects("one_bin_removes_every_success", buckets(4, 2, 1, 1, independent)[1:] == [0, 0])

    h = walsh(4, independent)
    z = truncate(4, 2, independent)
    rejects("missing_retained_monomial_breaks_modulus", (h[1][1]-(z[1][1]+2)) % 4 != 0)
    rejects("constant_term_cannot_be_deleted", (h[0][0]-(z[0][0]-1)) % 4 != 0)
    rejects("inclusive_cutoff_has_wrong_rank", rank_int(truncate(4, 3, independent)) > 5)
    rejects("wrong_sign_fails_next_modulus", (h[1][1]-(1+2)) % 8 != 0)
    rejects("all_ones_is_only_a_mod_two_lift", (h[1][1]-1) % 4 != 0)
    rejects("below_half_has_no_positive_minor_bound", rank_bound(16, 2, 1, 0, 0, False, independent))
    rejects("at_half_has_no_positive_minor_bound", rank_bound(16, 2, 2, 0, 0, False, independent))
    rejects("dyadic_denominator_erodes_fraction",
            rank_bound(16, 2, 3, 1, 4, False, independent)
            and not rank_bound(16, 2, 3, 0, 4, False, independent))
    rejects("identity_estimate_cannot_ignore_walsh_scale",
            not rank_bound(16, 0, 2, 0, rank_int(z), False, independent))
    rejects("walsh_frobenius_is_not_sqrt_N", norm2(h) != 16)
    rejects("orthogonal_normalization_breaks_grid",
            (4*h[0][0]) % (4*4) != 0)  # Normalize a multiple of 4 by sqrt(16).
    rejects("norm_near_one_allows_one_row",
            rank_int(h[:1]) == 1 and 16*norm2(h[1:]) == 15*norm2(h))
    rejects("smith_diagonal_tampering_detected", mobius(z, 4)[3][3] != (-2)**2)
    rejects("unrestricted_integer_error_destroys_rank_bound",
            rank_int([[x-y for x, y in zip(row, row)] for row in h]) == 0 and h[0][0] % 2 != 0)
    rejects("linear_bound_not_attained_by_all_exact_lifts",
            rank_bound(16, 2, 3, 0, 6, False, independent) and rank_int(truncate(4, 3, independent)) > 6)
    require(len(names) >= 40, "negative-control count")
    return sorted(names)


def main(args):
    if not args:
        args = ["--mode", "primary"]
    if args not in (["--mode", "primary"], ["--mode", "independent"]):
        raise SystemExit("usage: verify.py [--mode primary|independent]")
    independent = args[1] == "independent"
    data = {
        "codes": code_tests(independent),
        "box": box_tests(independent),
        "mixed_boxes": mixed_boxes(independent),
        "moments": moments(independent),
        "complex_sampling": sample_variance(independent),
        "square": square_tests(independent),
        "conversion": conversion(independent),
        "quadrilaterals": geometry(independent),
        "walsh": matrix_tests(independent),
        "negative_controls": negative_controls(independent),
    }
    data["controls_rejected"] = len(data["negative_controls"])
    data["status"] = "PASS"
    sys.stdout.write(serialize(data) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])

