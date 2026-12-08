from .gllvm.model import gllvm
from .gllvm.terms.linear import Linear

from .gllvm.loadings import Full, Fixed

from ._families import _dichotomous, _grm, _partial_credit

from functools import partial
import numpyro.distributions as dist

from typing import Sequence, Callable, Literal, Mapping

_DICHOTOMOUS = ["1PL", "2PL", "3PL", "4PL"]

def dynamirt(
    model_type: Literal["1PL", "2PL", "3PL", "4PL", "GRM", "PCM", "GPCM"]="2PL",
    n_latent: int =1,
    loadings: Callable | None =None,
    latent_terms: Sequence[Callable] | None =None,
    item_terms: Sequence[Callable] | None =None,
    include_residuals: bool | None =None,
    corr: bool = False,
    model_type_kwargs: dict | None =None,
    index_sizes: Mapping[str, int] | None =None,
    ) -> Callable:
    
    """
    Build a MIRT model with optionally time evolving latent traits.

    Args:
        model_type: IRT response family. Dichotomous options:
            ``"1PL"``, ``"2PL"``, ``"3PL"``, ``"4PL"``. Polytomous
            options: ``"GRM"`` (graded response model),
            ``"PCM"`` (partial credit model),
            ``"GPCM"`` (generalised partial credit model).
            Defaults to ``"2PL"``.
        n_latent: Dimensionality of the latent trait space. Defaults
            to 1.
        loadings: Loading-matrix factory (e.g. ``Fixed()``,
            ``Full()``, ``Confirmatory(Q)``). Omitted loadings use
            ``Full(LogNormal(0, 0.5))`` for one latent dimension and ``Full()``
            otherwise. Positive defaults assume consistently coded items.
            ``"1PL"`` and ``"PCM"`` force ``Fixed()``.
        latent_terms: Sequence of latent-regression term callables (e.g.
            time-series terms, covariate effects on theta). If None
            and ``include_residuals`` is not explicitly False, an
            i.i.d. residual term is added automatically. Sites are scoped under
            ``latent.<term.name>``; the row-aligned output is ``contribution``.
        item_terms: Sequence of full-rank regression term callables added
            alongside the item intercepts to model differential item
            functioning. Defaults to None. Sites are scoped under
            ``item.<term.name>``; the row-aligned output is ``contribution``.
        include_residuals: Whether to append an i.i.d. residual latent
            term. Defaults to True when ``latent_terms`` is None,
            False otherwise.
        corr: If True and residuals are included, an LKJ-Cholesky
            correlation structure is estimated across latent
            dimensions (recorded as ``latent.residuals.correlation``
            and ``latent.residuals.correlation_cholesky`` when
            ``n_latent > 1``). Defaults to False.
        model_type_kwargs: Extra keyword arguments forwarded to the
            IRT family constructor for `model_type`. For polytomous models,
            ``n_cat`` is required. It is an integer or a sequence of counts 
            in item-column order. Dichotomous models accept ``intercept_prior``
            (default Normal(0, 2)); PCM/GPCM accept ``step_prior``
            (default Normal(0, 2)).
        index_sizes: Fixed sizes for integer-coded grouping and discrete-time
            covariates, e.g. {"clinic": 12, "time": 20}. Required for named
            group_by/order_by axes; ``obs_`` is supplied automatically.
        
    Returns:
        A numpyro function with signature ``model(responses, covariates, ...)``
        ready for use with ``fit_mcmc`` or ``fit_svi``.
        
    Raises:
        ValueError: If ``loadings`` is provided for ``"1PL"`` or
            ``"PCM"`` (these fix all loadings to 1).
        ValueError: If no latent terms would be active (both
            ``latent_terms`` and ``include_residuals`` are empty/False).
        ValueError: If ``model_type`` is not recognised.
    """
    
    # ----------------- validation and setting defaults -----------------
    if model_type in ["1PL", "PCM"]:
        if loadings is not None:
            raise ValueError("1PL/PCM fixes the loadings. drop `loadings` or use 2PL/GPCM.")
        loadings = Fixed()
    
    if loadings is None:
        loadings = Full(dist.LogNormal(0, 0.5)) if n_latent == 1 else Full()
    
    latent_contribution = [] if latent_terms is None else list(latent_terms)
    item_terms = [] if item_terms is None else list(item_terms)
    model_type_kwargs = {} if model_type_kwargs is None else dict(model_type_kwargs)
    
    # by default do not include residuals when latent_terms is explicitly modeled.
    if include_residuals is None:
        include_residuals = not latent_contribution

    if not include_residuals and not latent_contribution:
        raise ValueError("No latent terms: set include_residuals=True or pass latent_terms.")

    # ----------------- model construction -----------------
    if include_residuals:
        # do not estimate correlation between latents by default
        latent_contribution.append(Linear("residuals", predictors="one_", group_by="obs_", corr="variables" if corr else None))
        
    if model_type in _DICHOTOMOUS:
        full_rank = [*item_terms]
        family_fn = _dichotomous(model_type, **model_type_kwargs)
    elif model_type == "GRM":
        full_rank = [*item_terms]
        family_fn = _grm(**model_type_kwargs)
    elif model_type in ["PCM", "GPCM"]:
        # polytomous models create their own intercepts in their family_fn
        full_rank = [*item_terms]
        family_fn = _partial_credit(**model_type_kwargs)
    else:
        raise ValueError(f"Unknown model type {model_type}")    
    
    model = partial(
        gllvm,
        n_latent=n_latent,
        full_rank_regression=full_rank,
        latent_regression=latent_contribution,
        loadings=loadings,
        family=family_fn,
        latent_site_name="theta",
        index_sizes={} if index_sizes is None else dict(index_sizes),
    )

    # ----------------- state for downstream analysis/ArviZ -----------------
    model._dynamirt_dims = {
        "theta": ["obs", "latent"],
        "loadings": ["item", "latent"],
        "Y": ["obs", "item"],
        **({"measurement.intercept": ["item"]} if model_type in _DICHOTOMOUS else {}),
        **{f"latent.{term.name}.contribution": ["obs", "latent"] for term in latent_contribution},
        **{f"item.{term.name}.contribution": ["obs", "item"] for term in full_rank},
    }
    
    # could be removed and recovered from partial keywords?
    model._dynamirt_n_latent = n_latent
    # Category counts for item-response curves.
    model._dynamirt_n_cat = 2 if model_type in _DICHOTOMOUS else model_type_kwargs["n_cat"]
    
    return model
