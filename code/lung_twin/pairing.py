from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from itertools import product
from math import comb, prod
from statistics import mean

import numpy as np
from scipy.stats import binomtest

Event = tuple[bool, bool]
Cells = tuple[int, int, int, int]


@dataclass(frozen=True)
class Bounds:
    lo: int
    hi: int

    def __post_init__(self) -> None:
        if not 0 <= self.lo <= self.hi:
            raise ValueError("Infeasible joint interval")

    @property
    def width(self) -> int:
        return self.hi - self.lo

    def fractions(self, n: int) -> dict[str, object]:
        if n < self.hi or n <= 0:
            raise ValueError("Invalid population")
        return {
            "counts": [self.lo, self.hi],
            "percent": [100 * self.lo / n, 100 * self.hi / n],
            "width_pp": 100 * self.width / n,
        }

    def extend(self, unmeasured: int, responders: int) -> Bounds:
        if not 0 <= responders <= unmeasured:
            raise ValueError("Missing group must contain all additional candidates")
        return Bounds(self.lo, self.hi + responders)


@dataclass(frozen=True)
class Margins:
    n: int
    a: int
    b: int

    def __post_init__(self) -> None:
        if not 0 <= min(self.a, self.b) <= max(self.a, self.b) <= self.n:
            raise ValueError("Incompatible totals")

    @property
    def bounds(self) -> Bounds:
        return Bounds(max(0, self.a + self.b - self.n), min(self.a, self.b))

    def feasible(self) -> Iterator[Cells]:
        for x in range(self.bounds.lo, self.bounds.hi + 1):
            yield x, self.a - x, self.b - x, self.n - self.a - self.b + x

    def worst(self, budget: int) -> int:
        if not 0 <= budget <= self.n:
            raise ValueError("Budget outside roster")
        small = min(self.a, self.n - self.a)
        return min(self.bounds.width, max(0, small - budget))

    def after(self, verified: Cells) -> Bounds:
        j, left, right, other = verified
        if min(verified) < 0:
            raise ValueError("Invalid checked subset")
        residual = Margins(self.n - sum(verified), self.a - left - j, self.b - right - j)
        edges = residual.bounds
        return Bounds(j + edges.lo, j + edges.hi)


def count(pairs: Iterable[Event]) -> Cells:
    frequencies = Counter(pairs)
    return (
        frequencies[True, True],
        frequencies[True, False],
        frequencies[False, True],
        frequencies[False, False],
    )


def margins(c: Cells) -> Margins:
    if min(c) < 0:
        raise ValueError("Negative cell")
    return Margins(sum(c), c[0] + c[1], c[0] + c[2])


def describe(pairs: Sequence[Event]) -> dict[str, object]:
    table = count(pairs)
    m = margins(table)
    if not m.n:
        raise ValueError("Empty pairing roster")
    return {
        "n": m.n,
        "first": m.a,
        "second": m.b,
        "both": table[0],
        "cells": table,
        "unlinked": m.bounds.fractions(m.n),
    }


def catalogue(pairs: Sequence[Event]) -> dict[str, object]:
    table = count(pairs)
    m = margins(table)
    ci = binomtest(table[0], m.n).proportion_ci(method="exact")
    probabilities = {}
    for j, left, right, neither in m.feasible():
        ways = comb(m.a, j) * comb(m.n - m.a, right)
        probabilities[j] = Fraction(ways, comb(m.n, m.b))
    if sum(probabilities.values()) != 1:
        raise ArithmeticError("Lost permutation mass")
    return {
        **describe(pairs),
        "clopper_pearson": [ci.low, ci.high],
        "random_count": m.a * m.b / m.n,
        "tables": list(m.feasible()),
        "random_probabilities": [float(x) for x in probabilities.values()],
    }


def by_stratum(keys: Sequence[int], events: Sequence[Event], pool: int = 1) -> dict[str, object]:
    groups: dict[int | None, list[Event]] = defaultdict(list)
    sizes = Counter(keys)
    for key, pair in zip(keys, events, strict=True):
        groups[key if sizes[key] >= pool else None].append(pair)
    pieces = [margins(count(rows)).bounds for rows in groups.values()]
    combined = Bounds(sum(x.lo for x in pieces), sum(x.hi for x in pieces))
    return {
        "groups": len(groups),
        "singletons": sum(len(g) == 1 for g in groups.values()),
        **combined.fractions(len(events)),
    }


class LinkReview:
    def __init__(self, labels: Sequence[bool], total: int):
        self.labels = tuple(labels)
        self.roster = Margins(len(labels), sum(labels), total)
        self.known: dict[int, Event] = {}

    @property
    def interval(self) -> Bounds:
        return self.roster.after(count(self.known.values()))

    def check(self, index: int, answer: bool) -> Bounds:
        if index in self.known or not 0 <= index < len(self.labels):
            raise ValueError("Invalid or repeated link")
        if type(answer) is not bool:
            raise ValueError("Expected a binary verification")
        candidate = (self.labels[index], answer)
        feasible = self.roster.after(count([*self.known.values(), candidate]))
        self.known[index] = candidate
        return feasible

    def target(self, budget: int, reveal: Callable[[int], bool]) -> Bounds:
        if not 0 <= budget <= self.roster.n - len(self.known):
            raise ValueError("Insufficient unchecked rows")
        remaining = [i for i in range(self.roster.n) if i not in self.known]
        first = sum(self.labels[i] for i in remaining) * 2 <= len(remaining)
        order = sorted(remaining, key=lambda i: self.labels[i] != first)
        for index in order[:budget]:
            if not self.interval.width:
                break
            self.check(index, reveal(index))
        return self.interval


def compositions(capacity: Cells, total: int) -> Iterator[Cells]:
    both, a, b, none = capacity
    for j in range(max(0, total - a - b - none), min(both, total) + 1):
        rest = total - j
        for x in range(max(0, rest - b - none), min(a, rest) + 1):
            for y in range(max(0, rest - x - none), min(b, rest - x) + 1):
                yield j, x, y, rest - x - y


def uniform_width(cells: Cells, k: int) -> Fraction:
    n = sum(cells)
    if not 0 <= k <= n or not n:
        raise ValueError("Invalid sample size")
    mass = weighted = 0
    for z in compositions(cells, n - k):
        multiplicity = prod(comb(c, v) for c, v in zip(cells, z, strict=True))
        mass += multiplicity
        weighted += multiplicity * margins(z).bounds.width
    if mass != comb(n, k):
        raise ArithmeticError("Subset enumeration incomplete")
    return Fraction(100 * weighted, n * mass)


def compare_checks(
    pairs: Sequence[Event], budgets: Sequence[int], seeds: range
) -> dict[str, object]:
    cells = count(pairs)
    m = margins(cells)
    if not budgets or not seeds or min(budgets) < 0 or max(budgets) > m.n:
        raise ValueError("Invalid checking plan")
    orders = [np.random.default_rng(seed).permutation(m.n) for seed in seeds]
    review = LinkReview([a for a, b in pairs], m.b)
    recovered = review.target(min(m.a, m.n - m.a), lambda i: pairs[i][1])
    rows = []
    for k in budgets:
        widths = [m.after(count(pairs[i] for i in order[:k])).width for order in orders]
        rows.append(
            {
                "k": k,
                "maximum": m.worst(k),
                "targeted_pp": 100 * m.worst(k) / m.n,
                "uniform_pp": float(uniform_width(cells, k)),
                "orders_pp": 100 * mean(widths) / m.n,
            }
        )
    return {
        "budget": rows,
        "verified": len(review.known),
        "low_in_verified": sum(b for a, b in review.known.values()),
        "identified": recovered.lo if not recovered.width else None,
    }


@cache
def game(n: int, a: int, b: int, k: int) -> int:
    if k == 0:
        return min(a, n - a, b, n - b)
    choices = [i for i, size in enumerate((n - a, a)) if size]
    replies = [j for j, size in enumerate((n - b, b)) if size]
    return min(max(game(n - 1, a - i, b - j, k - 1) for j in replies) for i in choices)


def exhaustive(limit: int = 20) -> dict[str, int]:
    states = disagreements = 0
    for n in range(1, limit + 1):
        for a, b, k in product(range(n + 1), repeat=3):
            states += 1
            disagreements += int(game(n, a, b, k) != Margins(n, a, b).worst(k))
    return {"states": states, "disagreements": disagreements}
