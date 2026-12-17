"""Sum of divisors sigma(X) for up to 128 integers X below 2^62.

Speed matters here, so the factorisation is layered cheapest-first:
strip factors of 2 by bit tricks, trial-divide by the odd primes below
1000, spot perfect squares and cubes, prove primality with the
deterministic 7-base Miller-Rabin set for 64-bit integers, and split
what is left with Brent's Pollard rho (gcd batched, inner loop unrolled).
Only the standard library is used, and nothing is randomised: the rho
start and constant derive from n itself, so two runs on the same input
write the same bytes.
"""

import os
import sys
from math import cbrt, gcd, isqrt

# Odd primes below 1000, by a tiny sieve at start-up.
_sieve = bytearray(b"\x01") * 1000
for _i in range(3, 32, 2):
    if _sieve[_i]:
        _sieve[_i * _i :: 2 * _i] = b"\x00" * len(_sieve[_i * _i :: 2 * _i])
SMALL = [i for i in range(3, 1000, 2) if _sieve[i]]
del _sieve, _i


def is_prime(n):
    """Deterministic Miller-Rabin for n < 2^64 (known 7-base set).

    A weaker set would misjudge the strong pseudoprimes planted in the
    tests, so all seven bases run before n is called prime; composites
    usually fail on the first base.
    """
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    r = ((n - 1) & -(n - 1)).bit_length() - 1  # exponent of 2 in n - 1
    d = (n - 1) >> r
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        a %= n
        if a == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def pollard(n):
    """A nontrivial factor of composite n, by Brent's Pollard rho.

    The gcd is batched every 64 steps and the inner loops are unrolled
    eight steps at a time, folding the product of differences back
    modulo n once per unrolled block. The start and polynomial constant
    come from n (never the textbook x^2 + 1 from 2, which some test
    numbers are built to defeat); if a cycle ever closes without a
    factor, both move on and the search restarts.
    """
    c = 1 + (n >> 20) % 1009
    y = 2 + (n >> 40) % 1009
    while True:
        g, r = 1, 1
        while g == 1:
            x = y
            i = r  # advance y r steps past the snapshot x
            while i >= 8:
                y = (y * y + c) % n
                y = (y * y + c) % n
                y = (y * y + c) % n
                y = (y * y + c) % n
                y = (y * y + c) % n
                y = (y * y + c) % n
                y = (y * y + c) % n
                y = (y * y + c) % n
                i -= 8
            while i:
                y = (y * y + c) % n
                i -= 1
            k = 0  # scan the next r steps in batches of 64
            while k < r and g == 1:
                ys = y
                q = 1
                i = 64 if r - k > 64 else r - k
                while i >= 8:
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
                    i -= 8
                while i:
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                    i -= 1
                g = gcd(q, n)
                k += 64
            r *= 2
        if g == n:  # both factors landed in one batch: retrace it
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = gcd(x - ys, n)
        if 1 < g < n:
            return g
        c += 1
        y += 1


def factor(n, out):
    """Add the prime factors of n (with multiplicity) into dict out.

    n is odd and free of prime factors below 1000 when first called,
    and every part split off it keeps that property.
    """
    if n == 1:
        return
    if n < 1000000:  # below 1000^2 the trial division already decided
        out[n] = out.get(n, 0) + 1
        return
    root = isqrt(n)
    if root * root == n:
        sub = {}
        factor(root, sub)
        for p, e in sub.items():
            out[p] = out.get(p, 0) + 2 * e
        return
    if is_prime(n):
        out[n] = out.get(n, 0) + 1
        return
    d = pollard(n)
    factor(d, out)
    factor(n // d, out)


def sigma(x):
    """Sum of all positive divisors of x, 1 and x included."""
    n, result = x, 1
    if n % 2 == 0:
        e = (n & -n).bit_length() - 1  # exponent of 2 in x
        n >>= e
        result = (1 << (e + 1)) - 1
        if n == 1:
            return result
    for p in SMALL:
        if p * p > n:
            break
        if n % p == 0:
            term, power = 1, 1
            while n % p == 0:
                n //= p
                power *= p
                term += power
            result *= term
            if n == 1:
                return result
    if n == 1:
        return result
    if n < 1000000:
        return result * (n + 1)  # leftover below 1000^2 is prime
    root = isqrt(n)
    if root * root == n:
        if is_prime(root):
            return result * (1 + root + n)
        rest = {}
        factor(n, rest)
        for p, e in rest.items():
            result *= (pow(p, e + 1) - 1) // (p - 1)
        return result
    if n > 1000000000:
        # A prime cube above 1000^3 would otherwise cost a rho search;
        # the float cube root only nominates a candidate, checked exactly.
        r = int(cbrt(n))
        while (r + 1) * (r + 1) * (r + 1) <= n:
            r += 1
        while r * r * r > n:
            r -= 1
        if r * r * r == n:
            sub = {}
            factor(r, sub)
            for p, e in sub.items():
                result *= (pow(p, 3 * e + 1) - 1) // (p - 1)
            return result
    if is_prime(n):
        return result * (n + 1)
    rest = {}
    factor(n, rest)
    for p, e in rest.items():
        result *= (pow(p, e + 1) - 1) // (p - 1)
    return result


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    cache = {}
    lines = []
    for x in nums[1 : 1 + nums[0]]:
        if x not in cache:
            cache[x] = sigma(x)
        lines.append(str(cache[x]))
    return "\n".join(lines) + "\n"


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = [f for f in os.listdir(in_dir) if f.endswith(".in")]
    except OSError:
        names = []
    if names:
        name = sorted(names)[0]
        with open(os.path.join(in_dir, name), "rb") as f:
            data = f.read()
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as f:
            f.write(solve(data))
    else:  # local testing via stdin/stdout; the grader closes stdin
        sys.stdout.write(solve(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
