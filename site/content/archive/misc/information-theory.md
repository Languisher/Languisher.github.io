---
url: /blog/misc/information-theory/
title: Information Theory, Compression and Error-Correcting Codes
content_lang: en
date: '2026-05-14T20:58:32.531Z'
author: Nan Lin
draft: false
tags:
- Course Notes
- Information Theory
categories:
- course-notes
show_toc: true
aliases:
- /posts/information-theory/
- /en/posts/information-theory/
abbrlink: information-theory
description: An unlikely observation tells us more than an event we already expected.
---

An unlikely observation tells us more than an event we already expected. Information theory turns this observation into a measure of uncertainty. The same measure helps explain how far we can compress a source and how reliably we can transmit it through noise.

## Information, entropy and mutual information

### Information in one outcome

For an outcome with positive probability $p(x)$, its information in bits is

```math
h(x)=\log_2 \frac{1}{p(x)}.
```

An outcome of probability $1/8$ carries three bits. A certain outcome carries zero. Independence makes joint probabilities multiply, so their information adds.

```math
\log_2 \frac{1}{p(x,y)}=\log_2 \frac{1}{p(x)p(y)}=\log_2 \frac{1}{p(x)}+\log_2 \frac{1}{p(y)}.
```

### Entropy

Average over the possible outcomes.

```math
H(X)=\mathbb{E}[h(X)] = \sum_{i=1}^{N_x} p(x_i)\log_2\frac{1}{p(x_i)}.
```

Take $0\log 0=0$ by continuity. A finite alphabet of size $N_x$ has maximum entropy $\log_2 N_x$, attained by the uniform distribution. A biased coin is less uncertain than a fair one.

### Joint and conditional entropy

Joint entropy is the average information in a pair.

```math
H(X,Y)=\sum_{i=1}^{N_x}\sum_{j=1}^{N_y}p(x_i,y_j)\log_2\frac{1}{p(x_i,y_j)}.
```

If the observer already knows $Y$, the remaining uncertainty about $X$ is

```math
H(X\mid Y)=\sum_{i=1}^{N_x}\sum_{j=1}^{N_y}p(x_i,y_j)\log_2\frac{1}{p(x_i\mid y_j)}.
```

Substitute $p(x,y)=p(x\mid y)p(y)$ to get the chain rule.

```math
H(X,Y)=H(X)+H(Y\mid X)=H(Y)+H(X\mid Y).
```

### Mutual information

The average reduction in uncertainty is symmetric.

```math
I(X;Y)=H(X)-H(X\mid Y)=H(Y)-H(Y\mid X).
```

Expanding the entropies shows which probabilities matter.

```math
I(X;Y)=\sum_{i=1}^{N_x}\sum_{j=1}^{N_y}p(x_i,y_j)\log_2\frac{p(x_i,y_j)}{p(x_i)p(y_j)}.
```

This is the KL divergence from the joint law to the product of its marginals. It is nonnegative and vanishes exactly under independence. The joint entropy counts the shared information only once.

```math
H(X,Y)=H(X)+H(Y)-I(X;Y).
```

### Relative entropy

```math
D_{\rm KL}(p\Vert q)=\mathbb E_p\!\left[\log_2\frac{p(X)}{q(X)}\right]
=\sum_{x:p(x)>0}p(x)\log_2\frac{p(x)}{q(x)}.
```

If $q$ assigns zero probability to an outcome with positive $p$ mass, the divergence is infinite. In general exchanging the two arguments changes the answer. For densities replace the sum by $\int p(x)\log_2[p(x)/q(x)]\,dx$.

### Differential entropy

For continuous variables with densities, provided the integrals exist,

```math
\begin{aligned}
h(X)&=-\int p(x)\log_2p(x)\,dx,\\
h(X,Y)&=-\iint p(x,y)\log_2p(x,y)\,dx\,dy,\\
h(X\mid Y)&=-\iint p(x,y)\log_2p(x\mid y)\,dx\,dy,\\
I(X;Y)&=\iint p(x,y)\log_2\frac{p(x,y)}{p(x)p(y)}\,dx\,dy.
\end{aligned}
```

Differential entropy depends on the units and may be negative. A uniform variable on an interval of length $1/2$ has entropy $-1$ bit. Mutual information remains nonnegative.

## Applications

### Perfect secrecy

For plaintext $X$ and ciphertext $C$, perfect secrecy means observing the ciphertext leaves the distribution of the plaintext unchanged. For finite alphabets,

```math
H(X\mid C)=H(X).
```

```math
I(X;C)=0.
```

If an $n$-symbol message uses an alphabet of size $N_x$, its redundancy per symbol is $r=\log_2 N_x-H(X_1,\ldots,X_n)/n$. A classical random-cipher heuristic estimates the unicity distance by $H(K)/r$ when $r>0$, where $K$ is the key. This is a model-dependent estimate, not a guarantee of unique recovery.

### Removing redundancy

A binary prefix code lets the decoder recognize each codeword without looking ahead. Its lengths must satisfy Kraft's inequality.

```math
\sum_{i=1}^M 2^{-l_i}\leq 1,
```

Conversely a collection of positive integer lengths satisfying this inequality admits a prefix code. The expected length for source $S$ is

```math
L=\sum_{c\in S}p(c)l(c).
```

For a uniquely decodable binary code,

```math
L\geq H(S).
```

### Shannon, Shannon–Fano and Huffman coding

Shannon's construction chooses lengths by rounding information up to whole bits.

```math
l_i=\left\lceil \log_2\frac{1}{p_i}\right\rceil.
```

These lengths satisfy Kraft's inequality and give $H(S)\le L<H(S)+1$. Shannon–Fano coding recursively divides a probability-ordered list into groups of nearly equal total mass. That split need not minimize the expected length.

Huffman coding builds a tree from the bottom up. Repeatedly merge the two least likely nodes and assign a bit to each branch. The resulting binary prefix code minimizes average length for the given symbol probabilities. For probabilities $1/2,1/4,1/8,1/8$, one solution is `0`, `10`, `110` and `111`. Its expected length is 1.75 bits, exactly the entropy.

Block coding reduces the rounding penalty to less than $1/n$ bit per symbol. For a stationary finite-alphabet source, the optimal expected length $L(n)$ of a prefix code for an $n$-symbol block satisfies

```math
\lim_{n\to\infty}\frac{L(n)}{n}=\widehat{H}(S).
```

The entropy rate can also be expressed as a limit of conditional entropies.

```math
\widehat{H}(S)=\lim_{n\to\infty}H(S_n\mid S_1,\dots,S_{n-1}).
```

### Adding redundancy for a noisy channel

A channel code introduces structure so that small transmission errors can be detected or corrected. With equally likely codewords on a binary symmetric channel with crossover probability below one half, maximum likelihood chooses a nearest codeword in Hamming distance.

```math
d(x,y)=|\{i:x_i\ne y_i\}|,\qquad
\hat c\in\arg\min_{c\in C}d(r,c).
```

For a discrete memoryless channel with no input constraint, capacity in bits per channel use is

```math
C=\max_{p(x)} I(X;Y).
```

At rates below capacity one can make error probability arbitrarily small with sufficiently long, suitably chosen codes. A particular short code still has a finite correction radius.

## Linear block codes

### Generator matrices

An $[n,k]$ linear code over a finite field $A$ is a $k$-dimensional subspace of $A^n$. Choose basis vectors $g_1,\ldots,g_k$ and stack them as the rows of $G$. Then

```math
G\in A^{k\times n},\qquad c=aG=\sum_{i=1}^k a_i g_i.
```

There are $|A|^k$ codewords and the rate is $k/n$.

### Weight and minimum distance

The weight $w(c)$ counts nonzero coordinates. Because the difference of codewords is a codeword,

```math
d_{\min}=\min_{c\in C\setminus\{0\}}w(c).
```

A code detects up to $d_{\min}-1$ errors and uniquely corrects up to $\lfloor(d_{\min}-1)/2\rfloor$. Beyond this radius, decoding regions can overlap.

### Parity checks and syndromes

Choose a full-rank parity-check matrix $H$ with $n-k$ rows and $GH^\top=0$. A vector belongs to the code exactly when $cH^\top=0$. For a received vector $r=c+e$, compute the syndrome $s=rH^\top$.

```math
\underline rH^T=(\underline c+\underline e)H^T=\underline cH^T+\underline eH^T=\underline eH^T.
```

The syndrome depends only on the error. A zero syndrome means the received word passes the checks. An error that is itself a nonzero codeword will go undetected.

### Hamming codes

A binary Hamming code with $R$ check bits uses each nonzero binary column of length $R$ exactly once. It has $n=2^R-1$ positions. For $R=3$ we can order the columns as

```math
100,010,001,110,101,011,111.
```

A single flipped bit gives the corresponding column as the syndrome. Thus a syndrome of `101` points to position five in this ordering. The $[7,4,3]$ code corrects one error.

### Systematic encoding

A systematic encoder copies the message into the first $k$ coordinates and appends parity. A convenient matrix pair is

```math
G=[I_k\mid P],\qquad H=[-P^\top\mid I_{n-k}].
```

Multiplying $GH^\top$ gives $-P+P=0$. Over the binary field the minus sign has no effect.

### Cosets and decoding

All words with the same syndrome form a coset $\ell+C=\{\ell+c:c\in C\}$. Choose a minimum-weight representative $\ell$ for each syndrome. For a binary linear code there are $2^{n-k}$ such cosets. A table decoder computes the syndrome, looks up the corresponding leader and returns $r-\ell$. Ties require a decoding convention.

## Finite fields and algebraic codes

### Groups, rings and fields

A group has an associative operation, an identity and inverses. A ring adds multiplication with distributivity over its additive group. In a field, nonzero elements form a commutative group under multiplication. For a prime $p$, the integers modulo $p$ form the field $GF(p)$.

### Polynomial arithmetic

Write a polynomial over the field as

```math
P(X)=a_0+a_1X+\cdots+a_nX^n.
```

For $B\ne0$, polynomial division gives

```math
A(X)=B(X)Q(X)+R(X),\qquad \deg R<\deg B.
```

The remainder is unique, with the zero remainder allowed. Taking remainders modulo an irreducible polynomial $F$ of degree $r$ gives the field $GF(p)[X]/(F)$ with $p^r$ elements. Two polynomials represent the same element exactly when $F$ divides their difference.

### Constructing GF(16)

Use the primitive polynomial $\Pi(X)=X^4+X+1$ over $GF(2)$ and let $\alpha$ be the residue class of $X$. Since $\Pi(\alpha)=0$ and addition equals subtraction,

```math
\alpha^4=1+\alpha.
```

Every element has a unique four-bit representation.

```math
(a_0,a_1,a_2,a_3)\leftrightarrow a_0+a_1\alpha+a_2\alpha^2+a_3\alpha^3.
```

For example $\alpha^5=\alpha^2+\alpha$. The nonzero powers run through all 15 nonzero elements before $\alpha^{15}=1$.

### Locating two binary errors

Label position $p+1$ by $\alpha^p$ for $0\le p<15$. Use parity checks with columns $(\alpha^p,\alpha^{3p})^\top$ over the extension field. Two distinct bit flips at labels $I,J$ yield

```math
S_1=I+J,\qquad S_3=I^3+J^3.
```

In characteristic two, $S_1^3=S_3+IJ S_1$. Since the labels are distinct, $S_1\ne0$ and we recover $IJ=(S_1^3+S_3)/S_1$. The two labels are the roots of

```math
P(X)=(X-I)(X-J)=X^2-S_1X+IJ.
```

For roots $\alpha^{p_1},\alpha^{p_2}$ flip positions $p_1+1,p_2+1$. The assumption of two distinct errors matters. Zero and single errors need their own cases.

## The structure of a Galois field

### Multiplicative orders

The nonzero elements of $GF(p^r)$ form a cyclic group of order $p^r-1$. Each nonzero element satisfies

```math
\gamma^{p^r-1}=1.
```

Its order is the smallest positive $s$ with $\gamma^s=1$. An element of order $p^r-1$ is primitive. Its powers generate every nonzero element. An irreducible polynomial defines a field, but its root need not be primitive.

### Conjugates and minimal polynomials

The Frobenius map $x\mapsto x^p$ preserves both multiplication and addition.

```math
(\alpha+\beta)^{p^n}=\alpha^{p^n}+\beta^{p^n}.
```

Iterating the map on $\beta$ gives its conjugates. Let $e$ be the smallest positive integer such that $\beta^{p^e}=\beta$. Then $e$ divides $r$ and the minimal polynomial over the base field is

```math
\Phi_\beta(X)=\prod_{i=0}^{e-1}(X-\beta^{p^i}).
```

Frobenius permutes these roots and fixes the coefficients. This explains why requiring a binary polynomial to vanish at one extension-field element automatically gives other roots.

## Cyclic codes

### Shifts as polynomial products

The binary code with words `000`, `110`, `011` and `101` is closed under cyclic shifts. Represent a length-$n$ word by

```math
b(X)=b_0+b_1X+\cdots+b_{n-1}X^{n-1}.
```

Multiplication by $X$ modulo $X^n-1$ moves the last coefficient into the constant term. A linear code closed under this operation is an ideal in $K[X]/(X^n-1)$.

### Generator and check polynomials

Every such code has a unique monic generator $g$ dividing $X^n-1$. If $\deg g=r$, the code has dimension $k=n-r$ and a basis

```math
g(X),Xg(X),\dots,X^{k-1}g(X)
```

Write $X^n-1=g(X)h(X)$. For every codeword $c$, the product $ch$ vanishes modulo $X^n-1$. Conversely, this divisibility condition implies $g$ divides $c$.

### Systematic cyclic encoding

Represent the information symbols by

```math
i(X)=i_0+i_1X+\cdots+i_{k-1}X^{k-1}.
```

Multiplying by $X^{n-k}$ leaves space for the check symbols. Compute

```math
r(X)=X^{n-k}i(X)\bmod g(X),
\qquad \deg r<n-k.
```

Set $c(X)=X^{n-k}i(X)-r(X)$. This is divisible by $g$. In a binary field we can add the remainder instead.

For the length-seven example, take

```math
g(X)=X^3+X+1,
```

```math
i(X)=1+X^2+X^3,
```

Reducing $X^3+X^5+X^6$ with $X^3=X+1$ gives

```math
X^3i(X)\bmod g(X)=1.
```

Thus $c(X)=1+X^3+X^5+X^6$. Reading coefficients from lowest degree to highest gives `1001011`. Reversing the display convention reverses the printed bit string.

### Factoring the modulus

When $n$ is coprime to $p$, choose an extension with $n\mid p^\ell-1$. If $\alpha$ generates the nonzero elements, put $\beta=\alpha^{(p^\ell-1)/n}$. Its order is $n$, so

```math
X^n-1=\prod_{i=0}^{n-1}(X-\beta^i)
```

Grouping conjugate roots recovers factors over the base field.

## BCH codes

### Consecutive roots

For a narrow-sense binary BCH code, let $\alpha$ now denote an element of order $n$. Choose $2t$ consecutive roots beginning at $\alpha$. If $f_i$ is the minimal polynomial of $\alpha^i$ over the binary field, take

```math
g(X)=\mathrm{lcm}(f_1(X),f_2(X),\dots,f_{2t}(X)),
```

The BCH bound gives minimum distance at least $2t+1$. Some roots have the same minimal polynomial, so the least common multiple avoids counting factors twice.

### Parity checks and syndromes

The extension-field check matrix evaluates a received polynomial at the selected roots.

```math
H_0=
\begin{pmatrix}
1&\alpha&\alpha^2&\cdots&\alpha^{n-1}\\
1&\alpha^2&(\alpha^2)^2&\cdots&(\alpha^2)^{n-1}\\
\vdots&\vdots&\vdots&\ddots&\vdots\\
1&\alpha^{2t}&(\alpha^{2t})^2&\cdots&(\alpha^{2t})^{n-1}
\end{pmatrix}.
```

```math
R(X)=r_0+r_1X+\cdots+r_{n-1}X^{n-1},
```

```math
s_i=R(\alpha^i)=\sum_{j=0}^{n-1}r_j\alpha^{ij}.
```

Every codeword vanishes there. Therefore

```math
s_i=R(\alpha^i)=C(\alpha^i)+E(\alpha^i)=E(\alpha^i).
```

For binary coefficients, squaring gives $s_{2i}=s_i^2$ wherever the indices apply.

### Error locations

Suppose $\nu\le t$ distinct bits flipped at zero-based indices $j_1,\ldots,j_\nu$. Write $\beta_l=\alpha^{j_l}$. Then

```math
E(X)=X^{j_1}+\cdots+X^{j_\nu},
```

```math
s_i=\beta_1^i+\beta_2^i+\cdots+\beta_\nu^i,
\qquad i=1,\dots,2t.
```

Use a locator polynomial whose roots are the labels themselves.

```math
\sigma(X)=\prod_{l=1}^{\nu}(X-\beta_l)
=X^\nu+\sigma_1X^{\nu-1}+\cdots+\sigma_\nu.
```

Multiply $\sigma(\beta_l)=0$ by $\beta_l^i$ and sum over all errors. This produces the recurrence

```math
s_{i+\nu}+\sigma_1s_{i+\nu-1}+\cdots+\sigma_\nu s_i=0,\qquad
1\le i\le2t-\nu.
```

When $\nu$ is unknown, find the shortest recurrence consistent with the syndromes, for example by Berlekamp–Massey. Test the powers of $\alpha$ for roots and verify the corrected syndrome. A reciprocal locator convention instead tests inverse powers. See [MIT's supplementary BCH notes](https://math.mit.edu/~djk/18.310/Lecture-Notes/Notes-BCH-Codes.html).

## Reed–Solomon codes

A primitive cyclic Reed–Solomon code over $GF(2^m)$ can use $n=2^m-1$ symbols and $2t$ consecutive roots. The coefficients now belong to the extension field. A symbol error can have any nonzero magnitude, so finding the locations is only the first step.

For distinct nonzero location labels $\beta_1,\ldots,\beta_\nu$ and unknown magnitudes $Y_1,\ldots,Y_\nu$, a narrow-sense code gives

```math
\begin{cases}
Y_1\beta_1+Y_2\beta_2+\cdots+Y_\nu\beta_\nu=s_1, \\
Y_1\beta_1^2+Y_2\beta_2^2+\cdots+Y_\nu\beta_\nu^2=s_2,\\
\vdots\\
Y_1\beta_1^\nu+Y_2\beta_2^\nu+\cdots+Y_\nu\beta_\nu^\nu=s_\nu.
\end{cases}
```

The coefficient matrix is a Vandermonde matrix times an invertible diagonal matrix. Solve for the magnitudes, subtract the resulting error polynomial and check the syndromes again.

Several corrupted bits in one symbol count as one symbol error. This makes Reed–Solomon codes useful for burst errors when the corrupted bits occupy only a few symbols, as in storage and QR codes.
