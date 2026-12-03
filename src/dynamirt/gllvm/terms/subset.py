from dataclasses import dataclass
from typing import Callable, Sequence

import jax.numpy as jnp
import numpy as np

from ..context import ModelContext


def _resolve_indices(
    n_targets: int,
    include: Sequence[int] | np.ndarray | None,
    exclude: Sequence[int] | np.ndarray | None,
) -> np.ndarray:
    if (include is None) == (exclude is None):
        raise ValueError("Specify exactly one of `include` or `exclude`.")

    spec = include if include is not None else exclude
    arr = np.asarray(spec)
    if arr.ndim != 1:
        raise ValueError("Subset specification must be 1D.")

    if arr.size == 0:
        if include is not None:
            raise ValueError("Subset must leave at least one active target.")
        return np.arange(n_targets, dtype=int)

    if arr.dtype == bool:
        if arr.shape[0] != n_targets:
            raise ValueError(
                f"Boolean mask length ({arr.shape[0]}) must match n_targets ({n_targets})."
            )
        mask = arr if include is not None else ~arr
        indices = np.flatnonzero(mask)
    elif np.issubdtype(arr.dtype, np.integer):
        if np.any((arr < 0) | (arr >= n_targets)):
            raise ValueError(f"Indices must be in [0, {n_targets}).")
        if len(np.unique(arr)) != len(arr):
            raise ValueError("Indices must not contain duplicates.")
        if include is not None:
            indices = np.sort(arr.astype(int))
        else:
            mask = np.ones(n_targets, dtype=bool)
            mask[arr] = False
            indices = np.flatnonzero(mask)
    else:
        raise ValueError("Subset specification must be integer indices or a boolean mask.")

    if indices.size == 0:
        raise ValueError("Subset must leave at least one active target.")
    return indices


@dataclass(frozen=True)
class Subset:
    """Wrap a term so it applies only to a subset of items or latent dimensions.

    Excluded targets (such as DIF anchor items or static latent dimensions)
    receive an exact zero contribution and no parameters are allocated for them.
    The inner term is called with ``n_active`` targets; its internal sites index
    the sorted active subset, while the recorded ``contribution`` has the full
    shape ``(n_obs, n_targets)``.

    Attributes:
        term: Any term callable exposing a ``name`` attribute (e.g. ``Linear``,
            ``GRW``, ``AR1``, ``GP``, ``HSGP``, ``CustomTerm``).
        include: 1D integer indices or boolean mask of targets to include.
            Mutually exclusive with ``exclude``.
        exclude: 1D integer indices or boolean mask of targets to exclude
            (fixed to zero). Mutually exclusive with ``include``.
    """

    term: Callable
    include: Sequence[int] | np.ndarray | None = None
    exclude: Sequence[int] | np.ndarray | None = None

    def __post_init__(self):
        if (self.include is None) == (self.exclude is None):
            raise ValueError("Specify exactly one of `include` or `exclude`.")

    @property
    def name(self) -> str:
        return self.term.name

    def __call__(self, ctx: ModelContext, n_targets: int):
        active = _resolve_indices(n_targets, self.include, self.exclude)
        n_active = int(active.size)
        sub = jnp.asarray(self.term(ctx, n_active))
        if sub.ndim != 2 or sub.shape[0] != ctx.n_obs or sub.shape[1] not in (1, n_active):
            raise ValueError(
                f"Subset term {self.name!r} returned {sub.shape}; "
                f"expected ({ctx.n_obs}, {n_active}) or ({ctx.n_obs}, 1)."
            )
        sub = jnp.broadcast_to(sub, (ctx.n_obs, n_active))
        return jnp.zeros((ctx.n_obs, n_targets), dtype=sub.dtype).at[:, active].set(sub)
