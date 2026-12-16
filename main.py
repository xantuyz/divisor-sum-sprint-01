"""Divisor Sum Sprint: sigma(X) for up to 128 integers below 2^62.

Reads the single /input/<id>.in file (MAKEFUN_INPUT_DIR overrides the
directory, as grade-local hands it over that way) and writes one answer
per line to the matching /output/<id>.out.

Method, tuned for the hidden mix (primes, smooth numbers, prime powers,
a few hard semiprimes):
  * small factors up to 127 are stripped with two primorial gcds
    (C-speed) instead of trial-dividing by every prime;
  * perfect squares are split by isqrt and cubes by a float cube root
    that is then verified exactly, so prime powers never reach rho;
  * primality is deterministic Miller-Rabin: bases 2, 7, 61 below 2^32
    and the seven bases known to decide every number below 2^64 above
    that, so strong pseudoprimes to small base sets are still caught;
  * remaining composites go to Pollard's rho with Brent's cycle search,
    gcd batched over 256 steps and the difference product reduced
    modulo n every 8 steps (measured faster than reducing every step
    or only at the batch end).  The polynomial constant and start are
    derived from n, so the x^2 + 1 from 2 failure cases do not apply,
    and a failed attempt retries with the next constant;
  * sigma is multiplicative over the factorisation, and repeated X
    values are answered from a cache.
"""

from math import gcd, isqrt
from os import environ, listdir

# Primes in two chunks; each chunk's product is one gcd against n.
SMALL_A = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47)
SMALL_B = (53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109,
           113, 127)


def _product(values):
    result = 1
    for value in values:
        result *= value
    return result


PRIMORIAL_A = _product(SMALL_A)
PRIMORIAL_B = _product(SMALL_B)

# Deterministic Miller-Rabin bases: 2, 7, 61 decide n < 2^32; the seven
# bases decide every n < 2^64 (our range ends below 2^62).
BASES_SMALL = (2, 7, 61)
BASES_LARGE = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)


def is_prime(n):
    if n & 1 == 0:
        return n == 2
    bases = BASES_SMALL if n < 4294967296 else BASES_LARGE
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    for a in bases:
        a %= n
        if a == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def rho(n):
    """Return a nontrivial factor of composite n (Brent's rho)."""
    c = 1 + n % 997
    while True:
        y = 2 + n % 1009
        r = 1
        q = 1
        g = 1
        x = y
        ys = y
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                m = r - k
                if m > 256:
                    m = 256
                # Difference product, reduced every 8 steps so the
                # accumulator stays a few hundred bits wide.  The
                # 8-step block is unrolled: measured a few percent
                # faster than an inner range loop on hard semiprimes.
                steps = m
                while steps >= 8:
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    y = (y * y + c) % n
                    q *= x - y
                    q %= n
                    steps -= 8
                for _ in range(steps):
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                g = gcd(q, n)
                k += m
            r <<= 1
        if g == n:
            # The batch caught both factors (or the cycle closed):
            # replay the last batch one step at a time.
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = gcd(x - ys, n)
        if g != n:
            return g
        c += 1  # this polynomial closed without a factor; try the next


def factor_into(n, factors, mult):
    """Add the prime factorisation of n to dict `factors`, with every
    exponent scaled by `mult` (for roots of perfect powers)."""
    for primes, primorial in ((SMALL_A, PRIMORIAL_A),
                              (SMALL_B, PRIMORIAL_B)):
        if n == 1:
            return
        g = gcd(n, primorial)
        if g > 1:
            for p in primes:
                if g % p == 0:
                    e = 0
                    while n % p == 0:
                        n //= p
                        e += 1
                    factors[p] = factors.get(p, 0) + e * mult
    if n == 1:
        return
    root = isqrt(n)
    if root * root == n:
        factor_into(root, factors, mult * 2)
        return
    if is_prime(n):
        factors[n] = factors.get(n, 0) + mult
        return
    # Cube check: float root is within a step or two below 2^62, and
    # the result is only trusted after exact verification.
    root = round(n ** (1.0 / 3.0))
    while (root + 1) ** 3 <= n:
        root += 1
    while root ** 3 > n:
        root -= 1
    if root ** 3 == n:
        factor_into(root, factors, mult * 3)
        return
    d = rho(n)
    factor_into(d, factors, mult)
    factor_into(n // d, factors, mult)


def sigma(x):
    factors = {}
    factor_into(x, factors, 1)
    result = 1
    for p, e in factors.items():
        if e == 1:
            result *= p + 1
        else:
            result *= (p ** (e + 1) - 1) // (p - 1)
    return result


def main():
    input_dir = environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = ""
    for entry in listdir(input_dir):
        if entry.endswith(".in"):
            name = entry
            break
    with open(input_dir + "/" + name, "rb") as handle:
        data = handle.read().split()
    count = int(data[0]) if data else 0
    cache = {}
    answers = []
    for token in data[1:1 + count]:
        x = int(token)
        answer = cache.get(x)
        if answer is None:
            answer = sigma(x)
            cache[x] = answer
        answers.append(str(answer))
    with open(output_dir + "/" + name[:-3] + ".out", "w") as handle:
        handle.write("\n".join(answers) + "\n")


main()
