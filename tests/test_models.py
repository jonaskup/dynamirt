"""Fast model specification, composition, and gradient tests."""

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from numpyro import handlers
from numpyro.infer.util import initialize_model
from tinygp import kernels

from dynamirt import (
    AR1,
    Confirmatory,
    CustomTerm,
    Fixed,
    GLLVM,
    GP,
    GRW,
    HSGP,
    Linear,
    ModelContext,
    Param,
    Pool,
    Sparsity,
    Subset,
    dynamirt,
)
from dynamirt.gllvm.families import Bernoulli, Beta, Gamma, Gaussian, NegBinom, Poisson

jax.config.update("jax_enable_x64", True)


def _check_init(model, responses, covariates=None):
    init = initialize_model(
        jax.random.PRNGKey(0),
        model,
        model_kwargs={"responses": responses, "covariates": {} if covariates is None else covariates},
    )
    assert jnp.isfinite(init.param_info.potential_energy)
    assert all(
        jnp.isfinite(g).all() for g in jax.tree_util.tree_leaves(init.param_info.z_grad)
    )
    return init


@pytest.mark.parametrize("family", ["1PL", "2PL", "3PL", "4PL", "GRM", "PCM", "GPCM"])
def test_irt_families_log_density_and_gradients(family):
    is_ordinal = family in ("GRM", "PCM", "GPCM")
    kwargs = {"model_type_kwargs": {"n_cat": 3}} if is_ordinal else {}
    responses = np.array(
        [[0.0, 1.0, np.nan], [1.0, 2.0 if is_ordinal else 0.0, 1.0], [np.nan, 0.0, 1.0]]
    )
    _check_init(dynamirt(family, **kwargs), responses)


@pytest.mark.parametrize("family", ["GRM", "PCM", "GPCM"])
def test_unequal_ordinal_categories_and_padding(family):
    model = dynamirt(family, model_type_kwargs={"n_cat": [2, 4]})
    responses = np.array([[0.0, 3.0], [1.0, np.nan], [np.nan, 0.0]])
    init = _check_init(model, responses)
    probs = np.asarray(init.model_trace["Y"]["fn"].base_dist.probs)
    np.testing.assert_array_equal(probs[:, 0, 2:], 0.0)


@pytest.mark.parametrize(
    "family, responses",
    [
        (Gaussian(), np.array([[0.2, -1.1, 0.5], [1.3, np.nan, -0.4], [-0.2, 0.8, 0.1]])),
        (Bernoulli(), np.array([[0.0, 1.0, np.nan], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])),
        (NegBinom(), np.array([[0.0, 3.0, np.nan], [2.0, 1.0, 0.0], [4.0, 0.0, 1.0]])),
        (Poisson(), np.array([[0.0, 3.0, np.nan], [2.0, 1.0, 0.0], [4.0, 0.0, 1.0]])),
        (Gamma(), np.array([[0.5, 2.3, np.nan], [1.1, 0.4, 3.2], [np.nan, 1.8, 0.9]])),
        (Beta(), np.array([[0.2, 0.7, np.nan], [0.5, 0.1, 0.9], [np.nan, 0.4, 0.6]])),
    ],
)
def test_gllvm_families_log_density_and_gradients(family, responses):
    model = GLLVM(
        n_latent=2,
        family=family,
        latent_terms=[Linear("latent", "one_", group_by="obs_")],
        item_terms=[Linear("intercept", "one_")],
    )
    _check_init(model, responses)


def test_stacked_terms_compose():
    responses = np.array([[0.2, -1.1, 0.5], [1.3, np.nan, -0.4], [-0.2, 0.8, 0.1]])
    covariates = {
        "g": np.array([0, 2, 2]),  # unused group levels 1 and 3
        "t": np.array([0, 2, 5]),  # missing discrete time steps
        "x": np.array([-0.6, 0.1, 0.7]),
    }

    def custom_fn(ctx, n_targets):
        w = numpyro.sample("w", dist.Normal(0, 1).expand((n_targets,)).to_event(1))
        return ctx.covariates["x"][:, None] * w

    model = GLLVM(
        n_latent=2,
        family=Gaussian(),
        index_sizes={"g": 4, "t": 6},
        latent_terms=[
            Linear("group", "one_", group_by="g", coef=Param(dist.Normal(0, 1), by_group=Pool(), by_variable="free")),
            GRW("rw", order_by="t", group_by="g"),
            AR1("ar", order_by="t", group_by="g"),
            HSGP("hsgp", "x", kernel="Matern", ell=2.0, m=6, group_by="g"),
            GP(
                "gp",
                "x",
                kernel=lambda p: p["amp"] ** 2 * kernels.Matern52(p["length"]),
                params={"amp": Param(1.0), "length": Param(dist.InverseGamma(5, 5))},
                group_by="g",
            ),
            CustomTerm("custom", custom_fn),
        ],
        item_terms=[
            Linear("intercept", "one_"),
            Subset(Linear("dif", "x", corr="variables"), exclude=[0]),
        ],
    )
    _check_init(model, responses, covariates)


def test_loading_constraints_and_sparsity():
    responses = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0]])

    fixed_trace = handlers.trace(handlers.seed(dynamirt("1PL"), 0)).get_trace(responses, {})
    np.testing.assert_array_equal(fixed_trace["loadings"]["value"], np.ones((3, 1)))

    Q = [[1, 0], [1, 1], [0, 1]]
    pos = [[1, 0], [0, 0], [0, 1]]
    conf_trace = handlers.trace(
        handlers.seed(dynamirt("2PL", n_latent=2, loadings=Confirmatory(Q, positive=pos)), 0)
    ).get_trace(responses, {})
    L = np.asarray(conf_trace["loadings"]["value"])
    assert L[0, 1] == 0.0 and L[2, 0] == 0.0
    assert L[0, 0] > 0.0 and L[2, 1] > 0.0

    _check_init(dynamirt("2PL", n_latent=2, loadings=Sparsity()), responses)


def test_trace_namespaces_and_subset_zeroing():
    model = dynamirt(
        "2PL",
        n_latent=2,
        latent_terms=[Linear("shared", "x")],
        item_terms=[Subset(Linear("shared", "x"), exclude=[0])],
        include_residuals=True,
        corr=True,
    )
    responses = np.zeros((3, 3))
    covariates = {"x": np.array([-1.0, 0.0, 1.0])}
    tr = handlers.trace(handlers.seed(model, 0)).get_trace(responses, covariates)

    assert {"theta", "loadings", "Y", "measurement.intercept"} <= set(tr)
    assert "latent.shared.contribution" in tr
    assert "item.shared.contribution" in tr
    np.testing.assert_array_equal(tr["item.shared.contribution"]["value"][:, 0], 0.0)


def test_posterior_reuse_on_subset_indices():
    # Grouped DIF with reference_coding evaluated on a subset of groups
    model = dynamirt(
        "1PL",
        index_sizes={"g": 4},
        item_terms=[Linear("dif", group_by="g", constraint="reference_coding")],
    )
    full = handlers.trace(handlers.seed(model, 0)).get_trace(
        np.zeros((4, 2)), {"g": np.arange(4)}
    )
    draws = {
        k: v["value"]
        for k, v in full.items()
        if v["type"] == "sample" and k.startswith("item.dif.")
    }
    sub = handlers.trace(handlers.seed(handlers.substitute(model, draws), 1)).get_trace(
        np.zeros((2, 2)), {"g": np.array([2, 0])}
    )
    np.testing.assert_allclose(
        sub["item.dif.contribution"]["value"],
        np.asarray(full["item.dif.contribution"]["value"])[[2, 0]],
    )
    np.testing.assert_array_equal(sub["item.dif.contribution"]["value"][1], 0.0)

    # Discrete-time terms preserve missing grid steps when evaluated on a subset of times
    full_ctx = ModelContext(
        None,
        {"g": np.repeat(np.arange(3), 4), "t": np.tile(np.arange(4), 3)},
        12,
        1,
        1,
        {"g": 3, "t": 4},
    )
    sub_ctx = ModelContext(None, {"g": 2, "t": [0, 2]}, 2, 1, 1, {"g": 3, "t": 4})
    for term in (
        GRW("path", "t", group_by="g", scale=Param(1.0)),
        AR1("path", "t", group_by="g", scale=Param(1.0), phi=Param(0.5)),
    ):
        tr = handlers.trace(handlers.seed(term, 0)).get_trace(full_ctx, 1)
        term_draws = {k: v["value"] for k, v in tr.items() if v["type"] == "sample"}
        actual = handlers.seed(handlers.substitute(term, term_draws), 1)(sub_ctx, 1)
        np.testing.assert_allclose(actual, tr["state"]["value"][[0, 2], 2])
