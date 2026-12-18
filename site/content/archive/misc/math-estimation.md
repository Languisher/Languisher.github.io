---
url: /blog/misc/math-estimation/
title: Parameter Estimation and Statistical Identification
content_lang: en
date: '2026-05-14T18:52:04.089Z'
author: Nan Lin
draft: false
tags:
- Course Notes
- Mathematics
categories:
- course-notes
show_toc: true
aliases:
- /posts/math-estimation/
- /en/posts/math-estimation/
abbrlink: math-estimation
description: Suppose I observe a sample from a normal distribution with unknown mean and variance.
---

Suppose I observe a sample from a normal distribution with unknown mean and variance. Which functions of the sample should I use to estimate them? How much would the answers change if I repeated the experiment?

More generally, assume a family of distributions indexed by a parameter

```math
\theta \in \Theta \subset \mathbb{R}^p
```

An estimator is a function of the observations.

```math
\hat{\theta}_n = F(X_1,\dots,X_n)
```

Before choosing one, check **identifiability**. If two parameter values give exactly the same observation law, even unlimited data cannot distinguish them without an additional constraint.

## A review of random variables

### Expectations, variances and covariances

For a discrete variable, weight each possible value by its probability. For a variable with density, integrate instead.

```math
\mathbb E[g(X)]=
\begin{cases}
\sum_x g(x)\Pr(X=x)&\text{discrete},\\
\int g(x) f_X(x)\,dx&\text{with a density}.
\end{cases}
```

Assume the required moments exist. Variance measures average squared distance from the mean.

```math
\mathrm{Var}(X)  =
\mathbb{E}\left[(X-\mathbb{E}[X])^2\right]  =
\mathbb{E}[X^2]-\mathbb{E}[X]^2
```

A shift does not change it, and scaling multiplies it by the square of the scale factor.

```math
\mathrm{Var}(aX+b)=a^2\mathrm{Var}(X)
```

For two variables, the extra term in the variance of a sum records how they move together.

```math
\mathrm{Var}(X+Y)  =
\mathrm{Var}(X)+\mathrm{Var}(Y)+2\mathrm{Cov}(X,Y)
```

```math
\mathrm{Cov}(X,Y)
  =
\mathbb{E}[XY]-\mathbb{E}[X]\mathbb{E}[Y]
```

Independence implies zero covariance when the moments exist. The converse fails in general. For example, a symmetric standard normal variable and its square are uncorrelated but dependent.

For a random column vector, collect the pairwise covariances in a matrix.

```math
\mathrm{Cov}(X)
  =
\mathbb{E}\left[(X-\mathbb{E}[X])(X-\mathbb{E}[X])^T\right]
```

Its trace is the total variance $\mathbb E\|X-\mathbb E X\|^2$. The diagonal alone loses the dependence between coordinates.

### Common distributions

The uniform distribution on $[a,b]$ with $a<b$ has constant density.

```math
f_X(x)=\frac{1}{b-a}\mathbf{1}_{[a,b]}(x)
```

```math
\mathbb{E}[X]=\frac{a+b}{2},
\qquad
\mathrm{Var}(X)=\frac{(b-a)^2}{12}
```

For an exponential waiting time with rate $\lambda>0$, the density is $\lambda e^{-\lambda x}$ on $x\ge0$ and zero elsewhere.

```math
\mathbb{E}[X]=\frac{1}{\lambda},
\qquad
\mathrm{Var}(X)=\frac{1}{\lambda^2}
```

For a normal variable with mean $m$ and standard deviation $\sigma>0$,

```math
f_X(x)=\frac{1}{\sigma\sqrt{2\pi}}\exp\left(-\frac{(x-m)^2}{2\sigma^2}\right).
```

In $d$ dimensions with a positive definite covariance matrix $\Sigma$, the normal density becomes

```math
f_X(x)=\frac{\exp[-(x-\mu)^\top\Sigma^{-1}(x-\mu)/2]}
{(2\pi)^{d/2}\sqrt{\det\Sigma}}.
```

The quadratic form in the exponent is the squared Mahalanobis distance. A deviation along a high-variance direction costs less than the same displacement along a tightly concentrated one.

## Frequentist estimation

Treat $\theta$ as fixed. Repeated samples make the estimator random. A realized estimate is the number we obtain after observing a particular sample.

### Bias, consistency and risk

```math
B(\hat{\theta}_n,\theta)
  =
\mathbb{E}[\hat{\theta}_n]-\theta
```

An estimator is unbiased when its expectation equals the target for every admissible parameter. Consistency in probability asks that for each $\varepsilon>0$,

```math
\lim_{n\to+\infty}
\mathbb{P}(|\hat{\theta}_n-\theta|>\varepsilon)=0
```

These properties answer different questions. Using only $X_1$ to estimate an IID population mean is unbiased, but its uncertainty does not shrink as more data arrive.

For a scalar parameter, add and subtract the estimator's expectation inside the squared error. The cross term has zero expectation, giving

```math
\operatorname{MSE}_\theta(\hat\theta_n)=
\mathbb E_\theta[(\hat\theta_n-\theta)^2]
=\operatorname{Var}_\theta(\hat\theta_n)+B(\hat\theta_n,\theta)^2.
```

A small bias can be worthwhile if it substantially reduces variance.

### Empirical estimates

For independent, identically distributed observations with finite variance, the sample mean is unbiased and its variance falls as $1/n$.

```math
\overline{X}_n
=
\frac{1}{n}\sum_{i=1}^n X_i
```

```math
\mathbb{E}[\overline{X}_n]=\mathbb{E}[X], \quad \mathrm{Var}(\overline{X}_n)
  =
\frac{\mathrm{Var}(X)}{n}
```

The empirical variance uses that same fitted mean.

```math
V_n  =
\frac{1}{n}\sum_{i=1}^n (X_i-\overline{X}_n)^2
```

Its expectation is $(n-1)\operatorname{Var}(X)/n$. For $n>1$ the unbiased correction is

```math
\widetilde{V}_n
  =
\frac{n}{n-1}V_n
  =
\frac{1}{n-1}\sum_{i=1}^n (X_i-\overline{X}_n)^2
```

### Method of moments

Choose population moments that identify the unknown parameters.

```math
m_k(\theta)=\mathbb{E}_\theta[X^k]
```

Replace them with sample moments.

```math
\hat{m}_k
 =
\frac{1}{n}\sum_{i=1}^n X_i^k
```

Then solve the resulting equations.

```math
m_k(\hat{\theta}_n)=\hat{m}_k
```

More generally we can match $\mathbb E_\theta[g(X)]$ to the sample average of $g(X_i)$. For the exponential family above, matching the first moment gives $\hat\lambda=1/\bar X_n$. For a Gaussian, matching the first two raw moments gives $\hat m=\bar X_n$ and $\hat\sigma^2=V_n$.

### Maximum likelihood

Once we have the data, regard their joint density or mass as a function of $\theta$. Under IID sampling it factors.

```math
L_n(\theta;x_1,\dots,x_n)
  =
f_\theta(x_1,\dots,x_n)
  =
\prod_{i=1}^n f_\theta(x_i)
```

Taking logarithms converts the product to a sum while preserving the maximizers.

```math
\ell_n(\theta)
  =
\log L_n(\theta)
  =
\sum_{i=1}^n \log f_\theta(x_i)
```

```math
\hat{\theta}
  =
\arg\max_{\theta\in\Theta}
\ell_n(\theta)
```

A differentiable interior optimum satisfies the score equation.

```math
\frac{\partial \ell_n(\theta)}{\partial \theta}=0
```

Also check boundaries, parameter-dependent support and whether the stationary point is a maximum. For a uniform sample on $[0,\theta]$, likelihood decreases above the largest observation and vanishes below it. The maximum occurs at the sample maximum.

### Fisher information and the Cramér–Rao bound

The score is $U_n=\nabla_\theta\ell_n$. Under regularity conditions allowing differentiation under the integral and with fixed support, its expectation is zero and

```math
I_n(\theta)=\mathbb E_\theta[U_nU_n^\top]=-\mathbb E_\theta[\nabla_\theta^2\ell_n].
```

Information adds for independent observations. Under the same regularity assumptions, an unbiased estimator of $\theta$ with nonsingular information satisfies

```math
\operatorname{Cov}_\theta(\hat\theta_n)\succeq I_n(\theta)^{-1}.
```

The difference is positive semidefinite. To see the bound, differentiate the unbiasedness identity to obtain $\mathbb E[(\hat\theta_n-\theta)U_n^\top]=I_p$. Expand the covariance of $\hat\theta_n-\theta-I_n^{-1}U_n$. Equality holds when the residual vanishes almost surely. The uniform example above violates the fixed-support assumption.

## Bayesian estimation

Give the parameter a prior distribution $\pi$ and condition it on observed data $z$.

```math
\pi(\theta\mid z)=\frac{f(z\mid\theta)\pi(\theta)}
{\int_\Theta f(z\mid u)\pi(u)\,du}.
```

The denominator is the marginal density of the observations. It can be omitted when comparing parameter values for fixed data.

### Invariance, Jeffreys priors and conjugacy

For a location parameter, translation invariance suggests a constant density. For a positive scale parameter, invariance under changes of units gives $\pi(\theta)=a\pi(a\theta)$ for $a>0$, suggesting $1/\theta$. Both can be improper on unbounded domains. Verify that the posterior normalizes before using it.

Jeffreys' rule uses $\pi_J(\theta)\propto\sqrt{\det I(\theta)}$. The information matrix supplies the change-of-variables factor needed to describe the same prior measure in different smooth coordinates.

A conjugate prior stays within the same distribution family after updating. With a $\operatorname{Beta}(a,b)$ prior and $s$ successes in $n$ independent Bernoulli trials, the posterior is $\operatorname{Beta}(a+s,b+n-s)$.

### Choosing a point estimate

For loss $C(\theta,a)$, choose the action that minimizes posterior expected loss.

```math
a^*(z)=\arg\min_a\int_\Theta C(\theta,a)\pi(\theta\mid z)\,d\theta.
```

Squared error gives the posterior mean. Absolute error for a scalar gives a posterior median. For the Bernoulli example the posterior mean is $(a+s)/(a+b+n)$.

### Maximum a posteriori estimation

```math
\hat{\theta}_{MAP}
  =
\arg\max_\theta f(\theta|z)
```

```math
\hat{\theta}_{MAP}
  =
\arg\max_\theta
f(z|\theta)\pi(\theta)
```

A MAP estimate maximizes posterior density. A flat prior on the parameter domain gives the same maximizers as likelihood. For continuous parameters a density mode can change under reparameterization, so specify the coordinates.

## Mixtures and hidden populations

Introduce a latent label $Z$ among $K$ components.

```math
\mathbb{P}(Z=j)=p_j,
\qquad
\sum_{j=1}^K p_j=1
```

Conditionally on $Z=j$, draw from $f_j$. Marginalizing the label gives

```math
f(x)
  =
\sum_{j=1}^K p_j f_j(x)
```

For IID observations, the log-likelihood contains a sum inside each logarithm.

```math
\ell(\theta)
  =
\sum_{i=1}^n
\log
\left(
\sum_{j=1}^K p_j f_j(x_i;\theta)
\right)
```

### Expectation maximization

The E-step computes the posterior assignment probabilities under the current parameters.

```math
\tilde{p}_{i,j}^{(m)}
  =
\mathbb{P}(Z_i=j|X_i=x_i,\theta_m)
  =
\frac{
f_j(x_i;\theta_m)p_j^{(m)}
}{
\sum_{k=1}^K f_k(x_i;\theta_m)p_k^{(m)}
}
```

The M-step fits the complete-data model using those responsibilities as weights.

```math
\theta_{m+1}\in\arg\max_\theta\sum_i\sum_j
\tilde p_{i,j}^{(m)}\big[\log p_j+\log f_j(x_i;\theta)\big].
```

For example, the new mixture weight is the average responsibility for that component. A Gaussian component mean is the responsibility-weighted sample mean. An exact EM iteration cannot decrease the observed likelihood, but initialization can lead to different stationary points. Permuting component labels leaves the mixture density unchanged.

## Linear Gaussian observations

```math
Z_k=H_k\theta+B_k,
\qquad
k=1,\dots,N
```

Suppose the independent noise vectors have known means and positive definite covariances.

```math
B_k\sim \mathcal{N}(m_k,R_k)
```

For a fixed parameter,

```math
Z_k\sim \mathcal{N}(H_k\theta+m_k,R_k)
```

### Weighted least squares and Gauss–Markov

Subtract $m_k$ and minimize the sum of squared residuals weighted by $R_k^{-1}$. Differentiation yields the normal equations.

```math
\left(
\sum_{k=1}^N H_k^TR_k^{-1}H_k
\right)
\hat{\theta}_N
  =
\sum_{k=1}^N
H_k^TR_k^{-1}(Z_k-m_k)
```

When the information matrix has full rank, the unique solution is

```math
\hat{\theta}_N
  =
\left(
\sum_{k=1}^N H_k^TR_k^{-1}H_k
\right)^{-1}
\sum_{k=1}^N
H_k^TR_k^{-1}(Z_k-m_k)
```

With the stated first and second moments, this is the best linear unbiased estimator. Gaussian noise also makes it the maximum-likelihood estimator. In code, solve a linear system instead of explicitly computing the inverse.

### Recursive least squares

Let $Q_k$ be the accumulated information $\sum_{i=1}^k H_i^\top R_i^{-1}H_i$. Once it is invertible, write $P_k=Q_k^{-1}$. A new measurement has **innovation**

```math
Z_{k+1}-m_{k+1}-H_{k+1}\hat{\theta}_{k}
```

Its covariance and the gain follow from the previous uncertainty.

```math
S_{k+1}
  =
H_{k+1}P_kH_{k+1}^T+R_{k+1}
```

```math
K_{k+1}
  =
P_kH_{k+1}^TS_{k+1}^{-1}
```

Apply the correction and update the covariance.

```math
\hat{\theta}_{k+1}
  =
\hat{\theta}_k
+
K_{k+1}
\left(
Z_{k+1}-m_{k+1}-H_{k+1}\hat{\theta}_{k}
\right)
```

```math
P_{k+1}
  =
P_k-K_{k+1}H_{k+1}P_k
```

The matrix inversion lemma gives these equations from the batch normal equations. The only new solve has the dimension of the incoming observation.

### Exponential forgetting

If the target drifts, downweight old observations by $\lambda^{N-k}$ for $0<\lambda\le1$.

```math
\left(
\sum_{k=1}^N
\lambda^{N-k}
H_k^TR_k^{-1}H_k
\right)
\hat{\theta}_N
  =
\sum_{k=1}^N
\lambda^{N-k}
H_k^TR_k^{-1}(Z_k-m_k)
```

In the recursion, replace $P_k$ by $P_k/\lambda$ **before** calculating the innovation covariance and gain. This also changes the final covariance update.

```math
P_{k+1}
  =
\frac{1}{\lambda}
\left(
P_k-K_{k+1}H_{k+1}P_k
\right)
```

At $\lambda=1$ the ordinary recursion returns. A smaller value gives recent measurements more influence.

### A Gaussian prior as an additional observation

```math
\theta\sim \mathcal{N}(m_\theta,R_\theta)
```

```math
Z_k|\theta
\sim
\mathcal{N}(H_k\theta+m_k,R_k)
```

Stack the observations and let $R_{1:N}$ be block diagonal. Completing the square adds prior precision to data precision.

```math
\left(
R_\theta^{-1}
+
H_{1:N}^TR_{1:N}^{-1}H_{1:N}
\right)
\hat{\theta}_N
  =
R_\theta^{-1}m_\theta
+
H_{1:N}^TR_{1:N}^{-1}(Z_{1:N}-m_{1:N})
```

The inverse of the matrix on the left is the posterior covariance. Solving this system gives the posterior mean, which is also the mode for this Gaussian posterior. Equivalently start the recursion at

```math
\hat{\theta}_{0}=m_\theta,
\qquad
P_0=R_\theta
```

The prior supplies information before the first measurement. With a positive definite prior covariance the recursion can start even when the first few observations do not identify every coordinate.

## Related reading

- [Original course derivation (PDF)](/media/posts/misc/Attachments/Cours%204%20%E6%8E%A8%E5%AF%BC.pdf)
