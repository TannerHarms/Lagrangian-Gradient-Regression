"""Truncated-polynomial (jet) algebra, for composing local fits whole.

Composition is what LGR does over a horizon --- :math:`F = F_{N-1}\\cdots F_0`
--- and composing only the Jacobians discards everything a higher-order fit
was paid for in degrees of freedom and conditioning. The chain rule for jets,

.. math::

    J^p_{x_0}(f_1 \\circ f_0) = J^p_{f_0(x_0)} f_1 \\circ J^p_{x_0} f_0
    \\pmod{\\deg > p},

says the discarded terms compose too. This module implements that as truncated
polynomial *substitution*, which is the same mathematics as Faa di Bruno but
far harder to get wrong: no symmetrisation is ever written out by hand, and
the truncation is closed --- composing jets mod degree ``p+1`` is exact at
degree ``p`` and never asks for a term the fit did not produce.

What this does **not** buy is a better ``F``. The degree-1 part of a composed
jet is ``F_1 F_0`` however you compute it, because first derivatives compose
using only first derivatives. What it buys is the composed *higher* tensors,
which were previously not computed at all.

Two conventions matter and both are easy to get backwards.

**Anchoring.** A fitted local map has no constant term: it sends the reference
tracer's displacement ``0`` to ``0``. Every polynomial here is therefore
anchored, which is what makes the truncation work --- a degree-``m`` monomial
in the outer map contributes only to degrees ``>= m`` in the composition.

**Scaling.** :func:`~lgr.regression.batched.batched_polynomial_deformation`
returns coefficients in scaled coordinates ``xi = dx0 / h``, so a coefficient
on a degree-``d`` monomial carries a factor ``h^-d``. Consecutive steps have
different ``h``, so :func:`descale` is not optional before composing.
"""

from __future__ import annotations

import itertools
import math
from functools import lru_cache

import numpy as np

from lgr.regression.batched import polynomial_terms

__all__ = [
    "jet_terms",
    "identity_jet",
    "descale",
    "multiply",
    "compose",
    "evaluate",
    "from_derivatives",
    "to_derivatives",
]


@lru_cache(maxsize=None)
def jet_terms(dim: int, order: int) -> tuple[tuple[int, ...], ...]:
    """Monomial exponents of an anchored jet, degree-ascending.

    The same ordering the polynomial regression uses, so a fit's coefficient
    array indexes straight into it.
    """

    return polynomial_terms(dim, order)


@lru_cache(maxsize=None)
def _product_groups(dim: int, order: int) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """For each output term, the ``(a, b)`` input pairs whose product hits it.

    Precomputed once per ``(dim, order)``: the structure is fixed, only the
    coefficients change from particle to particle. Pairs whose product exceeds
    ``order`` are dropped here, which is where the truncation happens.
    """

    terms = jet_terms(dim, order)
    index = {term: i for i, term in enumerate(terms)}
    groups: list[list[tuple[int, int]]] = [[] for _ in terms]
    for a, term_a in enumerate(terms):
        for b, term_b in enumerate(terms):
            product = tuple(x + y for x, y in zip(term_a, term_b))
            if sum(product) <= order:
                groups[index[product]].append((a, b))
    return tuple(
        (np.array([p[0] for p in group], dtype=int),
         np.array([p[1] for p in group], dtype=int))
        for group in groups
    )


def identity_jet(n: int, dim: int, order: int) -> np.ndarray:
    """The jet of the identity map: ``F = I``, every higher tensor zero.

    Shape ``(n, n_terms, dim)`` --- the accumulator a composition starts from.
    """

    terms = jet_terms(dim, order)
    jet = np.zeros((n, len(terms), dim))
    for axis in range(dim):
        unit = tuple(1 if i == axis else 0 for i in range(dim))
        jet[:, terms.index(unit), axis] = 1.0
    return jet


def descale(coefficients: np.ndarray, length_scale: np.ndarray,
            dim: int, order: int) -> np.ndarray:
    """Scaled-coordinate fit coefficients to physical units.

    The fit reads ``dx1 = sum_a c_a (dx0/h)^a``, so the physical coefficient on
    a degree-``d`` monomial is ``c_a / h^d``. Without this, composing two steps
    with different ``h`` silently mixes coordinate systems --- and because the
    degree-1 block is the only one where a single ``1/h`` would be right, the
    error would be invisible in ``F`` and wrong in everything above it.
    """

    degrees = np.array([sum(term) for term in jet_terms(dim, order)], dtype=float)
    h = np.asarray(length_scale, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.asarray(coefficients, dtype=float) / h[:, None, None] ** degrees[None, :, None]


def multiply(a: np.ndarray, b: np.ndarray, dim: int, order: int) -> np.ndarray:
    """Truncated product of two anchored scalar polynomials, batched.

    ``a`` and ``b`` are ``(..., n_terms)``; terms above ``order`` are dropped.
    """

    groups = _product_groups(dim, order)
    out = np.zeros(a.shape[:-1] + (len(groups),), dtype=float)
    for c, (ia, ib) in enumerate(groups):
        if ia.size:
            out[..., c] = np.sum(a[..., ia] * b[..., ib], axis=-1)
    return out


def compose(outer: np.ndarray, inner: np.ndarray, dim: int, order: int) -> np.ndarray:
    """``outer . inner`` as jets: substitute, expand, truncate.

    Both are ``(n, n_terms, dim)`` in **physical** units (see :func:`descale`).
    For a composition over a horizon, ``inner`` is what has been accumulated so
    far and ``outer`` is the new step --- the same order as ``F_step @ F``.

    The outer jet must be anchored at the inner jet's image. In LGR it is, for
    free: every step is fitted on the relative map centred at the reference
    tracer's own position at that time, which is exactly where the chain rule
    wants it. No re-centring, no interpolation.
    """

    terms = jet_terms(dim, order)
    outer = np.asarray(outer, dtype=float)
    inner = np.asarray(inner, dtype=float)
    if outer.shape != inner.shape:
        raise ValueError(f"jet shapes differ: {outer.shape} vs {inner.shape}")
    if outer.shape[1] != len(terms):
        raise ValueError(
            f"expected {len(terms)} terms for dim={dim}, order={order}; "
            f"got {outer.shape[1]}"
        )

    # The inner map's components, each a polynomial in the original coordinate.
    components = [inner[:, :, axis] for axis in range(dim)]

    cache: dict[tuple[int, ...], np.ndarray] = {}

    def monomial(alpha: tuple[int, ...]) -> np.ndarray:
        """``inner^alpha`` expanded and truncated, memoised across terms."""

        cached = cache.get(alpha)
        if cached is not None:
            return cached
        axis = next(i for i, power in enumerate(alpha) if power > 0)
        reduced = list(alpha)
        reduced[axis] -= 1
        reduced_key = tuple(reduced)
        if sum(reduced_key) == 0:
            value = components[axis]
        else:
            value = multiply(monomial(reduced_key), components[axis], dim, order)
        cache[alpha] = value
        return value

    out = np.zeros_like(outer)
    for j, alpha in enumerate(terms):
        # Anchored, so every alpha has |alpha| >= 1 and contributes only at
        # degree >= |alpha|. That is why a finite jet composes into a finite
        # jet with nothing missing below the truncation.
        out += monomial(alpha)[:, :, None] * outer[:, None, j, :]
    return out


def evaluate(coefficients: np.ndarray, points: np.ndarray,
             dim: int, order: int) -> np.ndarray:
    """Evaluate a jet as a polynomial: where the fit says a displacement lands.

    ``coefficients`` is ``(n, n_terms, dim)`` in physical units, ``points`` is
    ``(n, k, dim)`` of displacements from each reference tracer. Returns
    ``(n, k, dim)``. Useful for out-of-sample prediction, and it is how the
    composition tests check themselves: a composed jet must agree with the
    two maps applied in turn.
    """

    terms = jet_terms(dim, order)
    points = np.asarray(points, dtype=float)
    basis = np.stack(
        [np.prod(points ** np.array(term, dtype=float), axis=-1) for term in terms],
        axis=-1,
    )                                         # (n, k, n_terms)
    return np.einsum("nkp,npd->nkd", basis, np.asarray(coefficients, dtype=float))


def from_derivatives(tensors: dict[int, np.ndarray], dim: int,
                     order: int) -> np.ndarray:
    """Jet coefficients from derivative tensors --- the inverse of
    :func:`to_derivatives`.

    ``c_alpha = D^alpha f(0) / alpha!``. Needed because not every estimator
    produces coefficients: a GP's local model is a kernel expansion, not a
    polynomial, so its jet is obtained by differentiating the posterior mean
    and converting here, rather than by reading a coefficient vector.

    ``tensors`` maps degree to an array shaped ``(n, dim, dim, ..., dim)`` with
    that many trailing derivative axes, symmetric in them.
    """

    terms = jet_terms(dim, order)
    first = tensors[1]
    out = np.zeros((first.shape[0], len(terms), dim))
    for index, alpha in enumerate(terms):
        degree = sum(alpha)
        tensor = tensors.get(degree)
        if tensor is None:
            raise KeyError(f"no degree-{degree} tensor supplied for order {order}")
        # Any index tuple with these exponents reads the same entry -- the
        # tensor is symmetric in its derivative axes.
        indices = tuple(axis for axis, power in enumerate(alpha)
                        for _ in range(power))
        factor = math.prod(math.factorial(power) for power in alpha)
        out[:, index, :] = tensor[(slice(None), slice(None)) + indices] / factor
    return out


def to_derivatives(coefficients: np.ndarray, dim: int, order: int,
                   *, max_order: int | None = None) -> dict[int, np.ndarray]:
    """Derivative tensors at the origin from jet coefficients.

    Taylor gives ``f(z) = sum_a (D^a f(0) / a!) z^a``, so ``D^a f(0) = a! c_a``.
    The returned tensor for degree ``m`` has shape ``(n, dim, dim, ..., dim)``
    with ``m`` trailing derivative axes and is symmetric in them by
    construction --- entry ``(i_1..i_m)`` reads the single coefficient for
    ``alpha = sum_j e_{i_j}``, scaled by ``alpha!``.

    Returns ``{1: F, 2: H, 3: T, ...}``.
    """

    terms = jet_terms(dim, order)
    index = {term: i for i, term in enumerate(terms)}
    coefficients = np.asarray(coefficients, dtype=float)
    top = order if max_order is None else min(int(max_order), order)

    out: dict[int, np.ndarray] = {}
    for degree in range(1, top + 1):
        tensor = np.zeros((coefficients.shape[0], dim) + (dim,) * degree)
        for indices in itertools.product(range(dim), repeat=degree):
            alpha = [0] * dim
            for axis in indices:
                alpha[axis] += 1
            alpha_key = tuple(alpha)
            factor = math.prod(math.factorial(power) for power in alpha_key)
            tensor[(slice(None), slice(None)) + indices] = (
                factor * coefficients[:, index[alpha_key], :]
            )
        out[degree] = tensor
    return out
