from typing import Callable

import jax
from jax.typing import ArrayLike
import jax.numpy as jnp

import numpyro
import numpyro.distributions as dist 

from .context import ModelContext


def Bernoulli() -> Callable:
    """Family factory for binary responses using a logit link.

    Returns:
        A family function with signature
            ``family(eta, ctx) -> dist.Bernoulli`` where eta is the
            linear predictor on the logit scale.
    """
    def family(eta: ArrayLike, ctx: ModelContext):
        return dist.Bernoulli(logits=eta)
    family.n_cat = 2
    return family

def Gaussian(sigma_prior: dist.Distribution | None=None) -> Callable:
    """Family factory for continuous responses with a Gaussian likelihood.

    A per-variable standard deviation sigma is sampled from `sigma_prior`.

    Args:
        sigma_prior: Prior on the observation-level standard deviation.
            Expanded to shape (1, n_var). Defaults to HalfNormal(1) if None.

    Returns:
        A family function with signature
            ``family(eta, ctx) -> dist.Normal`` where eta is the
            conditional mean.
    """
    sigma_prior = dist.HalfNormal(1) if sigma_prior is None else sigma_prior
    
    def family(eta: ArrayLike, ctx: ModelContext):
        sigma = numpyro.sample("sigma", sigma_prior.expand((1, ctx.n_var)).to_event(2))
        return dist.Normal(eta, sigma)
    return family

def NegBinom(conc_prior: dist.Distribution | None=None) -> Callable:
    """Family factory for overdispersed count responses using a log link.

    A per-variable concentration (inverse overdispersion) parameter is
    sampled from `conc_prior`.

    Args:
        conc_prior: Prior on the concentration parameter. Expanded to
            shape (1, n_var). Defaults to HalfNormal(1) if None.

    Returns:
        A family function with signature
            ``family(eta, ctx) -> dist.NegativeBinomial2`` where eta is
            the linear predictor on the log scale.
    """
    
    conc_prior = dist.HalfNormal(1) if conc_prior is None else conc_prior

    def family(eta: ArrayLike, ctx: ModelContext):
        conc = numpyro.sample("concentration", conc_prior.expand((1, ctx.n_var)).to_event(2))
        return dist.NegativeBinomial2(jnp.exp(eta), conc)
    return family


def Poisson() -> Callable:
    """Family factory for count responses using a log link.

    Returns:
        A family function with signature
            ``family(eta, ctx) -> dist.Poisson`` where eta is the
            linear predictor on the log scale.
    """
    def family(eta: ArrayLike, ctx: ModelContext):
        return dist.Poisson(rate=jnp.exp(eta))
    return family


def Gamma(conc_prior: dist.Distribution | None=None) -> Callable:
    """Family factory for positive continuous responses using a log link.

    Parameterized by conditional mean ``mu = exp(eta)`` and a per-variable
    concentration (shape) parameter sampled from `conc_prior`, with
    ``rate = concentration / mu``.

    Args:
        conc_prior: Prior on the concentration (shape) parameter. Expanded to
            shape (1, n_var). Defaults to HalfNormal(1) if None.

    Returns:
        A family function with signature
            ``family(eta, ctx) -> dist.Gamma`` where eta is the
            linear predictor on the log scale.
    """
    conc_prior = dist.HalfNormal(1) if conc_prior is None else conc_prior

    def family(eta: ArrayLike, ctx: ModelContext):
        conc = numpyro.sample("concentration", conc_prior.expand((1, ctx.n_var)).to_event(2))
        return dist.Gamma(concentration=conc, rate=conc / jnp.exp(eta))
    return family


def Beta(conc_prior: dist.Distribution | None=None) -> Callable:
    """Family factory for unit-interval (0, 1) responses using a logit link.

    Parameterized by conditional mean ``mu = sigmoid(eta)`` and a per-variable
    concentration (precision) parameter sampled from `conc_prior`.

    Args:
        conc_prior: Prior on the concentration (precision) parameter. Expanded
            to shape (1, n_var). Defaults to HalfNormal(1) if None.

    Returns:
        A family function with signature
            ``family(eta, ctx) -> dist.BetaProportion`` where eta is the
            linear predictor on the logit scale.
    """
    conc_prior = dist.HalfNormal(1) if conc_prior is None else conc_prior

    def family(eta: ArrayLike, ctx: ModelContext):
        conc = numpyro.sample("concentration", conc_prior.expand((1, ctx.n_var)).to_event(2))
        return dist.BetaProportion(mean=jax.nn.sigmoid(eta), concentration=conc)
    return family