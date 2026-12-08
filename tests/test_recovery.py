"""Minimal slow parameter-recovery checks using SVI."""

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest
from numpyro.optim import Adam
from tinygp import kernels

from dynamirt import AR1, GLLVM, GP, GRW, HSGP, Linear, Param, dynamirt, fit_svi
from dynamirt.gllvm.families import Gaussian

jax.config.update("jax_enable_x64", True)


def _simulate_irt(family, n_obs=250, n_items=15, n_cat=4, seed=0):
    rng = np.random.default_rng(seed)
    theta = rng.normal(0.0, 1.0, size=n_obs)
    loadings = rng.uniform(0.8, 1.8, size=n_items)
    eta = np.outer(theta, loadings)

    if family in ("2PL", "4PL"):
        intercepts = rng.normal(0.0, 1.0, size=n_items)
        probs = 1.0 / (1.0 + np.exp(-(eta + intercepts)))
        if family == "4PL":
            la = rng.uniform(0.05, 0.15, size=n_items)
            ua = rng.uniform(0.88, 0.96, size=n_items)
            probs = la + (ua - la) * probs
        responses = rng.binomial(1, probs).astype(float)
        return responses, theta

    if family == "GRM":
        base = np.linspace(-1.5, 1.5, n_cat - 1)
        cutpoints = base + rng.normal(0.0, 0.4, size=(n_items, 1))
        cum = 1.0 / (1.0 + np.exp(-(cutpoints[None, :, :] - eta[:, :, None])))
        probs = np.diff(
            np.concatenate([np.zeros((n_obs, n_items, 1)), cum, np.ones((n_obs, n_items, 1))], axis=-1),
            axis=-1,
        )
    elif family == "GPCM":
        steps = rng.normal(0.0, 0.8, size=(n_items, n_cat - 1))
        logits = np.cumsum(
            np.pad(eta[:, :, None] - steps[None, :, :], ((0, 0), (0, 0), (1, 0))),
            axis=-1,
        )
        logits -= logits.max(axis=-1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=-1, keepdims=True)
    else:
        raise ValueError(f"Unsupported family: {family}")

    u = rng.random((n_obs, n_items, 1))
    responses = (u > np.cumsum(probs, axis=-1)).sum(axis=-1).astype(float)
    return responses, theta


@pytest.mark.slow
@pytest.mark.parametrize("family", ["2PL", "4PL", "GRM", "GPCM"])
def test_irt_theta_recovery(family):
    n_cat = 4
    responses, true_theta = _simulate_irt(family, n_cat=n_cat)
    kwargs = {"model_type_kwargs": {"n_cat": n_cat}} if family in ("GRM", "GPCM") else {}
    model = dynamirt(family, **kwargs)

    result = fit_svi(
        model,
        responses,
        optim=Adam(1e-2),
        num_steps=2500,
        run_kwargs={"progress_bar": False},
    )
    assert jnp.isfinite(result.inference.result.losses).all()

    est_theta = result.to_idata(num_samples=200).posterior["theta"].mean("sample").values[:, 0]
    corr = np.corrcoef(true_theta, est_theta)[0, 1]
    assert corr > 0.85


@pytest.mark.slow
@pytest.mark.parametrize(
    "term, min_corr",
    [
        (Linear("trend", "t_", group_by="g"), 0.8),
        (GRW("trend", order_by="t", group_by="g", scale=Param(dist.HalfNormal(0.2))), 0.8),
        (AR1("trend", order_by="t", group_by="g", scale=Param(dist.HalfNormal(0.2))), 0.4),
        (HSGP("trend", "t_", kernel="Matern", nu=1.5, ell=2.0, m=15, group_by="g"), 0.8),
        (
            GP(
                "trend",
                "t_",
                kernel=lambda p: p["amp"] ** 2 * kernels.Matern52(p["length"]),
                params={"amp": Param(1.0), "length": Param(dist.InverseGamma(5, 5))},
                group_by="g",
            ),
            0.8,
        ),
    ],
    ids=["linear", "grw", "ar1", "hsgp", "gp"],
)
def test_longitudinal_term_recovery(term, min_corr):
    n_time, n_groups, n_var = 50, 2, 5
    rng = np.random.default_rng(0)
    time = np.tile(np.arange(n_time), n_groups)
    covariates = {
        "g": np.repeat(np.arange(n_groups), n_time),
        "t": time,
        "t_": time / (n_time - 1) * 2 - 1,
    }
    true_trend = np.array([1.5, -1.0])[covariates["g"]] * covariates["t_"]
    intercept = rng.normal(0.0, 1.0, n_var)
    loadings = rng.uniform(0.6, 1.4, n_var)
    responses = intercept + np.outer(true_trend, loadings) + rng.normal(0.0, 0.5, (n_time * n_groups, n_var))

    model = GLLVM(
        n_latent=1,
        family=Gaussian(),
        index_sizes={"g": n_groups, "t": n_time},
        item_terms=[Linear("intercept", "one_")],
        latent_terms=[Linear("baseline", "one_", group_by="g"), term],
    )
    result = fit_svi(
        model,
        responses,
        covariates=covariates,
        optim=Adam(1e-2),
        num_steps=3000,
        run_kwargs={"progress_bar": False},
    )
    assert jnp.isfinite(result.inference.result.losses).all()

    post = result.to_idata(num_samples=100).posterior
    est_theta = post["theta"].mean("sample").values[:, 0]
    corr = abs(np.corrcoef(true_trend, est_theta)[0, 1])
    assert corr > min_corr
