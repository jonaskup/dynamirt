from dataclasses import dataclass
from typing import Literal, Sequence

from ..context import ModelContext
from ..parameters import Param

import numpyro
import numpyro.distributions as dist

import jax.numpy as jnp

# remove corr = both path

@dataclass(frozen=True)
class Linear:
    
    """Linear term ``X @ coef`` for a gllvm regression.

    Contributes an array of shape (n_obs, n_target) where n_target is the
    number of response variables (full-rank predictor) or the number of
    latent dimensions (reduced-rank predictor).
    
    The assembled coefficient tensor is stored locally as ``coef`` 
    and its input draw as ``coef.raw``.

    Attributes:
        name: Term identifier. The model scopes local sites under
            ``latent.<name>`` or ``item.<name>``.
        predictors: Covariate name or sequence of names to regress on.
            Defaults to ``"one_"`` which specifies an intercept.
        group_by: Optional integer-coded grouping covariate; its size must
            be declared in index_sizes. A separate coefficient vector is drawn per level. Defaults to
            None (single level).
        constraint: ``"reference_coding"`` fixes group code zero's
            coefficients to zero. Defaults to None.
        corr: Axis along which to introduce LKJ-Cholesky correlations
            among coefficients. ``"predictors"`` correlates across
            covariates, ``"variables"`` across response variables or
            latent dimensions, ``"both"`` across both jointly. When the
            correlated axis has size > 1, records ``correlation_cholesky``
            and deterministic ``correlation``. Defaults to None.
        coef: ``Param`` controlling the prior and pooling behaviour of
            the raw coefficients. Defaults to Normal(0, 1) sampled
            independently per group and per variable.
    """
    
    name: str
    predictors: str | Sequence[str] = "one_"
    group_by: str | None = None
    
    # todo: sum to zero
    constraint: Literal[None, "reference_coding"] = None

    corr: Literal[None, "predictors", "variables", "both"] = None
    coef: Param = Param(dist.Normal(0.0, 1.0), by_group="free", by_variable="free")

    def __call__(self, ctx: ModelContext, n_vars: int):
        # n_vars is either n_var or n_latents depending on whether Linear is called for eta or u regression

        # raise when group_by would become no-op
        if self.group_by is not None and self.coef.by_group == "shared":
            raise ValueError("group_by is set but coef is shared across groups")

        X = ctx.design(self.predictors)
        n_predictors = X.shape[1]

        idx, n_groups = ctx.index(self.group_by)
                   
        # parameter per 'stacked glm' or single parameter broadcast over glm stack
        # if not by_variable is "shared" this is another entry point for latent variables that are not subject to the loadings matrix
        n_target = 1 if self.coef.by_variable == "shared" else n_vars

        # sampling one fewer level for reference coding
        n_free = n_groups - 1 if self.constraint == "reference_coding" else n_groups
        
        # sample the raw parameter, then correlate, then apply partial pooling
        coef = self.coef.sample_raw("coef.raw", n_free, n_target, (n_predictors,))

        # b = group_by-level, v = variable/latent, o = over
        L = None
        if self.corr == "predictors" and n_predictors > 1:
            L = numpyro.sample("correlation_cholesky", dist.LKJCholesky(n_predictors, 1))
            coef = jnp.einsum("bvo,po->bvp", coef, L)
        elif self.corr == "variables" and n_target > 1:
            L = numpyro.sample("correlation_cholesky", dist.LKJCholesky(n_target, 1))
            coef = jnp.einsum("bvo,wv->bwo", coef, L)
        elif self.corr == "both" and n_target * n_predictors > 1:
            m = n_target * n_predictors
            L = numpyro.sample("correlation_cholesky", dist.LKJCholesky(m, 1))
            b = coef.shape[0]
            coef = (coef.reshape(b, m) @ L.T).reshape(b, n_target, n_predictors)

        if L is not None:
            numpyro.deterministic("correlation", L @ L.T)
            
        coef = self.coef.apply_partial_pooling("coef", coef, n_free, n_target, (n_predictors,))
        coef = jnp.broadcast_to(coef, (n_free, n_target, n_predictors))

        if self.constraint == "reference_coding":
            coef = jnp.pad(coef, ((1, 0), (0, 0), (0, 0)))

        coef = numpyro.deterministic("coef", coef) # (n_groups, n_target, n_predictors)
        # n = n_obs, o = over, v = variable/latent
        return jnp.einsum("no,nvo->nv", X, coef[idx]) # (n_obs, n_var)
