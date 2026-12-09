# ArcMark: Mathematical Specification

This document gives a precise mathematical description of the ArcMark watermarking scheme. For background and intuition see the README; for the information-theoretic capacity analysis see the paper.

## Notation

| Symbol | Meaning |
|--------|---------|
| $\mathcal{X} = [1:N]$ | Token vocabulary of size $N$ |
| $\Delta_\mathcal{X}$ | Probability simplex over $\mathcal{X}$ |
| $Q_{X_t} = P_{X_t \mid X_{1:t-1}}$ | LLM next-token distribution at time $t$ |
| $M \in \{0,1\}^k$ | Message to embed ($k$ bits) |
| $n$ | Number of watermarked tokens (codeword length) |
| $\mathcal{F} = \{0, \dots, p-1\}$ | Codeword symbol alphabet of size $p$ |
| $\mathcal{R} = \{0, \dots, r-1\}$ | Side-information key alphabet of size $r$ |
| $a \oplus b = (a + b) \bmod p$ | Modular addition in $\mathcal{F}$ |
| $S_t = (V_t, \Pi_t)$ | Shared secret at time $t$: key value + permutation |
| $\phi$ | Fixed angle offset (shared parameter) |

## Distortion-Free Constraint

ArcMark guarantees that watermarking does not change the LLM's output distribution on average over the shared secret:

$$\mathbb{E}_{S_t}\!\left[Q_{X_t \mid S_t, M=m}\right] = Q_{X_t}, \qquad \forall\, m \in \{0,1\}^k,\ t \in [1:n].$$

## Stage 1: Message Encoding

### Random linear code

The $k$-bit message $m$ is mapped to a length-$n$ codeword over $\mathcal{F}$:

$$C_m = m \cdot G, \qquad G \in \mathcal{F}^{k \times n}$$

where $G$ is a random generator matrix with entries drawn i.i.d. uniformly from $\mathcal{F}$. Arithmetic is modular: all operations are taken mod $p$. The matrix $G$ is shared between watermarker and decoder.

The codeword $C_m = [C_m(1), \dots, C_m(n)]$ has one symbol per token position. Each symbol $C_m(t) \in \mathcal{F}$ carries information about the *entire* message $m$.

### Shared secret

At each time $t$, the watermarker and decoder share:

- $V_t \sim \text{uniform}(\mathcal{R})$: a random key
- $\Pi_t$: a random permutation of token indices $\{0, \dots, N-1\}$

Both are derived deterministically from a shared seed. Two modes are supported:

- **Hash mode** (production): $V_t$ and $\Pi_t$ are derived via SHA-256 from the previously generated tokens and a secret key.
- **Fixed mode** (debug): $V_t$ and $\Pi_t$ are drawn from a seeded PRNG, independent of generated tokens.

### Angle representations

Tokens, codeword symbols, and keys are mapped to angles on the unit circle:

$$\text{token } i \;\mapsto\; \frac{2\pi\, i}{N}, \qquad \text{symbol } i \;\mapsto\; \frac{2\pi\, i}{p}, \qquad \text{key } i \;\mapsto\; \frac{2\pi\, i}{r}.$$

### Channel input angle

The watermarker combines the codeword symbol and shared key to form the channel input angle at time $t$:

$$z_t = \left(\frac{2\pi\, C_m(t)}{p} + \frac{2\pi\, v_t}{r} + \phi\right) \bmod 2\pi$$

where $v_t$ is the realization of $V_t$. This angle determines which tokens are favored during embedding.

## Stage 2: Message Embedding

### Angular distance

The circular distance between two angles $\theta_1, \theta_2 \in [0, 2\pi)$ is:

$$d(\theta_1, \theta_2) = \min\!\left\{|\theta_1 - \theta_2|,\; 2\pi - |\theta_1 - \theta_2|\right\}.$$

This is the shortest arc length on the unit circle and satisfies $d \in [0, \pi]$.

### Optimal transport problem

At each time $t$, the watermarker solves for a joint distribution $Q^*_{X_t, Z_t}$ that couples the token distribution $Q_{X_t}$ with a uniform distribution over all possible $z_t$ values, minimizing expected angular distance:

$$Q^*_{X_t \mid Z_t} = \arg\min_{Q_{X_t \mid Z_t}} \; \mathbb{E}_{X_t, Z_t}\!\left[d\!\left(\frac{2\pi \cdot \Pi_t(X_t)}{N},\; Z_t\right)\right], \quad \text{s.t. } \mathbb{E}_{Z_t}\!\left[Q_{X_t \mid Z_t}\right] = Q_{X_t}.$$

The marginal constraint ensures the distortion-free property.

### Cost matrix

The OT problem is discretized with cost matrix $\mathtt{C} \in \mathbb{R}^{N \times r}$:

$$\mathtt{C}_{i,j} = d\!\left(\frac{2\pi \cdot \Pi_t(i)}{N},\; \left(\frac{2\pi\, C_m(t)}{p} + \frac{2\pi\, j}{r} + \phi\right) \bmod 2\pi\right)$$

for $(i, j) \in [0:N{-}1] \times [0:r{-}1]$. The rows correspond to tokens (permuted), the columns to all possible key values.

### Vocabulary restriction

In practice, only the top-$k$ tokens by probability are retained. Let $\mathcal{T} \subseteq \mathcal{X}$ be the restricted set with $|\mathcal{T}| = k'$. The probabilities are renormalized over $\mathcal{T}$ and the cost matrix is reduced to $\mathtt{C} \in \mathbb{R}^{k' \times r}$.

### Sinkhorn algorithm

The OT problem is solved via the Sinkhorn algorithm with entropic regularization parameter $\epsilon > 0$:

$$Q^*_{X_t, Z_t} = \text{Sinkhorn}\!\left(Q_{X_t},\; \text{uniform}(r),\; \mathtt{C},\; \epsilon\right).$$

This returns the optimal joint distribution (coupling).

### Conditional extraction

Given the realized key value $v_t$ (which determines $z_t$), the watermarked token distribution is extracted from the coupling:

$$Q^*_{X_t \mid Z_t = z_t} = r \cdot Q^*_{X_t, Z_t}(X_t, z_t)$$

using $P(Z_t = z_t) = 1/r$ since $V_t$ is uniform over $\mathcal{R}$.

### Token sampling

The watermarker samples the token at time $t$:

$$X_t \sim Q^*_{X_t \mid Z_t = z_t}.$$

## Stage 3: Message Decoding

Given the observed token-key sequence $\{(x_t, s_t)\}_{t=1}^n$ where $s_t = (v_t, \Pi_t)$:

### Step 1: Recover estimated codeword angles

For each position $t$, the decoder computes the permuted token angle and removes the shared randomness:

$$\hat{C}(t) = \left(\frac{2\pi \cdot \Pi_t(x_t)}{N} - \frac{2\pi\, v_t}{r}\right) \bmod 2\pi.$$

This inverts the channel input construction: if the token $x_t$ were perfectly aligned with $z_t$, then $\hat{C}(t)$ would equal $2\pi\, C_m(t)/p + \phi$.

### Step 2: Score all candidate messages

For each candidate message $m \in \{0,1\}^k$, the decoder:

1. Computes the codeword $C_m = m \cdot G$ (same generator matrix as the encoder).

2. Forms the angular codeword representation:

$$C_m^{\text{ang}}(t) = \frac{2\pi\, C_m(t)}{p} + \phi, \qquad t = 1, \dots, n.$$

3. Computes the total distance score:

$$D_m = \sum_{t=1}^{n} f\!\left(d\!\left(\hat{C}(t),\; C_m^{\text{ang}}(t)\right)\right)$$

where $f$ is a non-decreasing scoring function.

### Step 3: Minimum distance decoding

$$\hat{M} = \arg\min_{m \in \{0,1\}^k} D_m.$$

Note: The offset $\phi$ appears in both $\hat{C}(t)$ and $C_m^{\text{ang}}(t)$, so it cancels in the distance computation $d(\hat{C}(t), C_m^{\text{ang}}(t))$.

### Scoring functions

Two scoring functions are supported:

| Name | Definition | Notes |
|------|-----------|-------|
| **Linear** | $f(d) = d$ | Default. Simple weighted distance. |
| **Log** | $f(d) = -\log\!\left(1 - \dfrac{d}{d_{\max}}\right)$, where $d_{\max} = \pi - \dfrac{\pi}{2N}$ | Capacity-achieving for binary token distributions. Equivalent to maximum-likelihood decoding in that setting. |

## Parameter Summary

| Parameter | Symbol | Code name | Typical values |
|-----------|--------|-----------|----------------|
| Vocabulary size | $N$ | `vocab_size` | Model-dependent (e.g. 32000, 50257) |
| Message bits | $k$ | `k_bits` or `num_messages = 2^k` | 3, 8, 16 |
| Codeword length | $n$ | `codeword_length` | 50--200 |
| Alphabet size | $p$ | `alphabet_size` | Typically $p = |\mathcal{M}|$ (number of messages) |
| Number of keys | $r$ | `num_keys` | Typically $r = 4 |\mathcal{M}|$ or 256 |
| Angle offset | $\phi$ | `phi` | 0.0 (default) or $\pi/(2N)$ (capacity-achieving) |
| Regularization | $\epsilon$ | `sinkhorn_reg` | 0.05 |
| Top-$k$ restriction | — | `top_k` | 50 |
| Context width | $h$ | `context_width` | 3 (hash mode) |
| Scoring function | $f$ | `scoring` | `"linear"` or `"log"` |
| Code seed | — | `seed` (in `RandomLinearCode.build`) | Any integer (shared) |
| Key seed | — | `seed` (in `ArcMarkLogitsProcessor`) | Any integer (shared) |

## Correspondence to Code Modules

| Stage | Module | Key functions |
|-------|--------|---------------|
| Encoding | `coding.py` | `RandomLinearCode.build()`, `.encode()` |
| Key generation | `keygen.py` | `compute_key()`, `compute_keys_from_tokens()`, `generate_fixed_key_sequence()` |
| Angle geometry | `geometry.py` | `token_angles()`, `side_info_angles()`, `random_permutation()`, `build_cost_matrix()`, `circular_dist()` |
| OT embedding | `sinkhorn.py` | `solve_arcmark_ot()`, `solve_ot()`, `restrict_vocab()`, `extract_conditional()` |
| HF integration | `processor.py` | `ArcMarkLogitsProcessor` |
| Symbol decoding | `symbol_decoder.py` | `decode_symbol_angle()`, `decode_symbol_angles()` |
| Message decoding | `message_decoder.py` | `score_all_messages()`, `decode_message()`, `decode_with_code()` |
