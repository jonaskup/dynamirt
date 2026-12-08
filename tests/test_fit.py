"""Fast smoke tests for fit_svi, fit_mcmc, and ArviZ conversion."""

import numpy as np

from dynamirt import Linear, dynamirt, fit_mcmc, fit_svi


def test_fit_svi_smoke_and_to_idata():
    responses = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [1.0, 1.0, np.nan], [0.0, 0.0, 1.0]])
    covariates = {"g": np.array([0, 0, 1, 1]), "t": np.array([0.0, 1.0, 0.0, 1.0])}
    model = dynamirt(
        "2PL",
        index_sizes={"g": 2},
        latent_terms=[Linear("group", "one_", group_by="g")],
        include_residuals=True,
    )
    result = fit_svi(
        model,
        responses,
        covariates=covariates,
        num_steps=2,
        run_kwargs={"progress_bar": False},
    )
    idata = result.to_idata(num_samples=4)
    post = idata.posterior

    assert post["theta"].dims == ("sample", "obs", "latent")
    assert post["theta"].shape == (4, 4, 1)
    assert post["loadings"].dims == ("sample", "item", "latent")
    assert post["loadings"].shape == (4, 3, 1)
    np.testing.assert_array_equal(post.coords["g"].values, covariates["g"])
    np.testing.assert_array_equal(post.coords["t"].values, covariates["t"])


def test_fit_mcmc_smoke_and_to_idata():
    responses = np.array([[0.0, 2.0], [1.0, 1.0], [2.0, 0.0], [1.0, np.nan]])
    model = dynamirt("GRM", model_type_kwargs={"n_cat": 3})
    result = fit_mcmc(
        model,
        responses,
        mcmc_kwargs={
            "num_warmup": 2,
            "num_samples": 2,
            "num_chains": 1,
            "progress_bar": False,
        },
    )
    idata = result.to_idata()
    post = idata.posterior

    assert post["theta"].dims == ("chain", "draw", "obs", "latent")
    assert post["theta"].shape == (1, 2, 4, 1)
    assert post["loadings"].dims == ("chain", "draw", "item", "latent")
    assert post["loadings"].shape == (1, 2, 2, 1)
