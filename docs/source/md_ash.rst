Magnitude-and-direction adaptive shrinkage
==========================================

Magnitude-and-direction adaptive shrinkage (MD-ASH) fits a conditional prior for noisy effect estimates. Covariates can
change effect magnitude, direction, or both. The observation model is
``betahat[i] ~ Normal(beta[i], sebetahat[i]**2)``.

The prior has a point mass at zero and paired negative and positive half-normal
components. Each pair has a fixed half-normal scale.
The solver estimates their weights through two linear covariate models.
All posterior moments and predictive log densities retain the full mixture.

Model
-----

Let :math:`i` index observations and :math:`k=1,\ldots,K` index pairs of
half-normal components with scales :math:`a_k`. Write :math:`a_0=0` for the point
mass. Supplied ``scale`` contains :math:`[0,a_1,\ldots,a_K]`.
Each :math:`a_k` is the standard deviation of a normal distribution before
truncation. The variance of either half-normal component is :math:`a_k^2(1-2/\pi)`.

For standardized magnitude covariates :math:`x_i` and fitted slopes
:math:`b`, proportional odds defines

.. math::

   F_{ik}=\operatorname{logistic}(c_k-x_i^T b),\quad k=0,\ldots,K-1,

   q_{i0}=F_{i0},\quad q_{ik}=F_{ik}-F_{i,k-1}\ (0<k<K),\quad
   q_{iK}=1-F_{i,K-1}.

The :math:`K` fitted cutpoints :math:`c_k` are ordered. Larger
:math:`x_i^T b` moves weight toward pairs with larger half-normal scales.

For standardized direction covariates :math:`z_i` and fitted slopes :math:`d`,

.. math::

   r_{ik}=\operatorname{logistic}(\alpha_k+z_i^T d),\quad
   \pi_{ik}^{+}=q_{ik}r_{ik},\quad
   \pi_{ik}^{-}=q_{ik}(1-r_{ik}).

The prior weights are :math:`q_{i0}` at zero and :math:`\pi_{ik}^{-},
\pi_{ik}^{+}` on each half-normal pair. Returned components have order
``zero, negative_a1, positive_a1, negative_a2, positive_a2, ...``.

Let :math:`p_m` and :math:`p_d` count active magnitude and direction covariates.
Both models fit :math:`K` ordered cutpoints and :math:`p_m+p_d` slopes.

* The full model (``sign_intercept="component"``) fits one direction intercept
  per pair, for :math:`2K+p_m+p_d` parameters. Without covariates it has the
  same prior family as the `ashr half-normal mixture <https://github.com/stephens999/ashr/blob/master/R/ash.R#L398-L414>`_
  with mode zero, a point mass, and the same grid.
* The default (``sign_intercept="shared"``) fits one direction intercept for
  all pairs, for :math:`K+1+p_m+p_d` parameters. At fixed direction covariates,
  the positive fraction is the same in every pair.

Both models can fit a nonzero prior mean without covariates. If every direction
logit is zero, the prior becomes the symmetric normal-mixture PO-LC-ASH model.

Inputs and penalties
--------------------

``covariate_roles`` accepts ``"magnitude"``, ``"direction"``, ``"both"``,
or one such value per input column. The default is magnitude.
A column with role ``"both"`` has separate magnitude and direction slopes.

Prepare missing covariates externally. Estimate imputation means from the
source rows used for fitting. Add missing indicators and apply the same
preparation to prediction rows. The solver requires finite input columns.
It standardizes each active column internally, including missing indicators.
It saves those means and standard deviations for prediction and continuation.
Constant training columns remain inactive.

Supply each covariate in the form required by its role. For example, to
model magnitude using the absolute value of a covariate ``z``, supply
``abs(z)`` for magnitude and ``z`` for direction.

The default point-mass penalty is 10. The slope prior is Student-t with
5 degrees of freedom and coefficient-prior scale 1. These settings match
PO-LC-ASH. Cutpoints and direction intercepts do not receive the slope penalty.
``coefficient_prior_scale=None`` disables that penalty. These penalties do
not guarantee conservative or calibrated posterior probabilities.

Fit and predict
---------------

Use ``cebmf_torch.cebnm.md_ash_posterior_means`` on eligible source rows.
Use ``cebmf_torch.cebnm.predict_md_ash`` on the full prediction population.
For a row without a source observation, the posterior equals its conditional
prior. Pass ``observed=False`` for that row, or omit source arrays for a
prior-only prediction. Do not replace missing source effects with observed
zeroes.

Both functions use CPU float64. MD-ASH does not currently support GPU fitting.
The fit returns posterior means, second moments, standard deviations,
prior weights, separate likelihood and penalty losses, and ``model_param``.
Prediction also returns component posterior weights and probabilities of positive, negative, and zero effects.

In this example, 42 of 50 genes have source observations. The model learns
from those 42 and returns a posterior for all 50. For an independent target
estimate, supply its standard error to obtain the log predictive density.

.. code-block:: python

   import torch
   from cebmf_torch.cebnm import md_ash_posterior_means, predict_md_ash

   rng = torch.Generator().manual_seed(12)
   X = torch.linspace(-1, 1, 50, dtype=torch.float64)[:, None]
   se = torch.ones_like(X[:, 0])
   y = X[:, 0] + torch.randn(50, generator=rng, dtype=se.dtype)
   y[-8:] = float("nan")
   observed = torch.isfinite(y)
   fit = md_ash_posterior_means(X[observed], y[observed], se[observed], covariate_roles="both")
   posterior = predict_md_ash(X, y, se, model_param=fit.model_param)
   print(posterior.post_mean, posterior.prob_zero)

   target = X[:, 0] + torch.randn(50, generator=rng, dtype=se.dtype)
   score = predict_md_ash(X, y, se, target=target, target_se=se, model_param=fit.model_param)
   print(score.log_predictive.mean())

Prior and posterior weights have shape ``(n, 2*K+1)``. Use ``fit.pi_np`` for
prior weights on fitting rows and ``posterior.posterior_weights`` for updated
weights on prediction rows. Score only rows with a finite target and a positive,
finite target standard error. Each score uses the full posterior mixture.

Saved fits
----------

Keep ``fit.model_param`` for prediction or a later fit. It stores the grid,
covariate roles, standardization, coefficients, penalties, and diagnostics.
A continuation inherits these settings. A new grid, covariate role or intercept
mode requires a fresh fit. With saved state, ``max_iter=0`` evaluates the
objective on the supplied data. See ``optimization["previous_fit"]`` for
diagnostics from the last optimization.

On changed observations, the solver compares the saved starting weights with
an interior start and their reflections about zero. It fits the best start once.
The interior start mixes 1% equal component weights into the starting prior.
The fitted weights can approach zero. The gradient check assesses the local
optimizer endpoint.

Validation
----------

Tests compare the half-normal likelihoods and moments with independent
integration and saved ashr references. They check symmetric normal-mixture
reduction, missing-source prediction, both direction-intercept options, and
saved-state replay.

One numerical limit concerns posterior weights under a fixed prior. Give
equal weight to zero and :math:`-|U|`, with :math:`U\sim N(0,1)`. For
:math:`\hat\beta=1` and :math:`s=10^{-11}`, rounding gives a posterior
probability of 0.5 for a negative effect. The analytic value is about
:math:`8\times10^{-23}`. This stress test uses a prior with no positive component.
