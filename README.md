# ACTUM
### The Field Theory of Learning: Seven Results from the Action Functional of Gradient Descent

> "The integral over all paths — each weighted by exp(−S/ℏ) — is not a metaphor. It is the exact probability amplitude." — Richard Feynman
>
> "Every continuous symmetry of the action has a conserved current. This is not an empirical observation. It is a theorem." — Emmy Noether
>
> "The renormalization group is not a group. It is the grammar of scale." — Kenneth Wilson

---

## The Discovery

Every framework in this architecture has treated the partition function `Z(X; β) = ∫ exp(−βH(a;X)) da` as an integral over actions — a sum over what agents do. ACTUM treats the training process itself as an action integral — a sum over **parameter trajectories**.

This shift opens a field theory of learning. The training trajectory `{θ(t)}` is a field on (layer, time) space. The cumulative loss is the action functional `S[θ] = ∫₀ᵀ L(θ(t)) dt`. The partition function over all possible training runs is:

```
Z_training = ∫ D[θ] exp(−S[θ]/kT)
```

a Feynman path integral over parameter space. Everything in CAUSE, AURUM, PRIMA, SMELT, and COHERE is a consequence of this path integral. Seven results follow from developing the field theory systematically — results that the prior frameworks, working at the level of individual steps, cannot reach.

---

## Foundation: The Training Action

The SMELT entropy production `σ(t) = log(1 + Ξ_F(t)) + Δ⟨H⟩_F(t)` is the Lagrangian density of the training field theory — the integrand of the action. The cumulative entropy production along a training trajectory is:

```
S[θ] = ∫₀ᵀ σ(t) dt = ∫₀ᵀ [log(1 + Ξ_F(t)) + Δ⟨H⟩_F(t)] dt
```

The φ-equilibrium `|Ξ̄| = log φ` is the saddle-point condition: `δS[θ]/δθ(t) = 0` at the MEP optimum. The natural gradient `F⁺∇L` is the variational derivative of the action with respect to the field configuration — the equation of motion of the training field theory.

Seven results follow from quantizing this field theory — from treating `Z_training = ∫ D[θ] exp(−S[θ])` as the generating functional from which all training observables are derived as path-integral correlation functions.

---

## Result 1 — Grokking is a Training Instanton

**Statement.** In quantum field theory, an instanton is a finite-action saddle-point solution of the Euclidean equations of motion that tunnels between two degenerate vacua. Grokking is a training instanton: it is the specific parameter trajectory of finite action `S_inst` that tunnels from the memorizing basin (one vacuum) to the generalizing basin (another vacuum) of the training action functional. The Jarzynski bimodal work distribution (CAUSE Result 1) is the instanton's Boltzmann weight. The Fisher rank crossing (PRIMA Result 4) is the topological charge of the instanton.

**Development.** In the field theory `Z_training = ∫ D[θ] exp(−S[θ])`, the two vacua of the training action are:
- **Memorizing vacuum**: the local minimum where `θ` fits the training data with zero loss but high Fisher rank (many directions with nonzero curvature, many parameters actively used)
- **Generalizing vacuum**: the global minimum where `θ` implements the compact algorithmic solution — low Fisher rank (few active directions), low description length, low free energy

These two vacua are degenerate (both have near-zero training loss) but topologically distinct (different Fisher ranks, different symmetry classes — AURUM Bridge 2 on SSB). The Euclidean equations of motion — gradient descent run on the imaginary-time parameter `τ = it` — have a saddle-point solution that interpolates between the two vacua in finite imaginary time. This is the instanton.

**The instanton action.** The instanton action is:

```
S_inst = ∫_{mem→gen} σ(t) dt = −(1/β) log P_grokking
```

where `P_grokking` is the probability of observing a grokking event. The Jarzynski equality gives: `E[exp(−β W_T)] = exp(−β ΔF)`. The bimodal work distribution at grokking has two peaks: the memorizing peak (high `W`, weight `1 − P_grokking`) and the grokking peak (low `W`, weight `P_grokking`). The separation between peaks is the instanton action `S_inst = β ΔF_{gap}` — the free energy gap between the two vacua.

**The topological charge.** Instantons in gauge theories carry a topological charge — the winding number of the field configuration in the vacua. The topological charge of the grokking instanton is the Fisher rank increase:

```
Q_inst = Δrank(F) = rank(F_post-grokking) − rank(F_pre-grokking)
```

This is always a positive integer — grokking increases Fisher rank by `Q_inst` discrete units. Multi-step grokking (the Cusp Multiplicity Theorem of IMPLICATA) corresponds to instantons with charge `Q_inst > 1` — multi-charge instantons tunneling through multiple degenerate vacua in a single event.

**The dilute instanton gas approximation.** In QFT, a system with many instantons is described as a dilute instanton gas: instantons and anti-instantons (reverse grokking events) scattered through imaginary time, their effects summing independently. Applied to training: multiple grokking events (across different algorithmic sub-structures of the task) form a dilute gas of instantons. The total coordination gain `G_coord` is the sum of individual instanton contributions — each grokking event contributing one unit of `ΔG_coord ∝ exp(−S_inst)`.

---

## Result 2 — Noether Currents of Learning

**Statement.** Every continuous symmetry of the training action `S[θ]` has a conserved current by Noether's theorem. Neural networks have three fundamental symmetries of `S[θ]`: permutation symmetry (any permutation of neurons within a layer leaves the loss unchanged), scale symmetry (rescaling neurons with compensating rescaling in adjacent layers), and at the φ-equilibrium, dilation symmetry (scaling the training time). These generate three Noether currents — the permutation current, the scale current, and the dilation current — whose conservation constrains training dynamics in ways no prior framework has stated.

**Development.** Noether's theorem: if the action `S[θ]` is invariant under the continuous transformation `θ → θ + ε · δθ`, then the current `J^μ = ∂L/∂(∂_μθ) · δθ` is conserved: `∂_μ J^μ = 0`.

**The permutation current.** A neural network with `n` neurons per layer has permutation symmetry `(S_n)^L` — any permutation of neurons within each layer leaves the function computed (and therefore the loss) unchanged. This is a gauge symmetry — not a physical symmetry but a redundancy in the parameterization. The conserved permutation current:

```
J^perm_μ = Σ_σ∈S_n ∂L/∂(∂_μθ) · (θ_σ − θ)
```

is a measure of the gradient flow in the symmetry-redundant directions. Its conservation means: the total gradient flow in permutation-equivalent directions is conserved — gradient descent redistributes gradient among permutation-equivalent neurons but does not create or destroy it.

**Gauge null space vs. data null space.** The permutation symmetry creates a **gauge null space** in the Fisher matrix: directions in parameter space that correspond to permuting neurons contribute zero to the loss and therefore zero Fisher curvature. This is distinct from the **data null space** (IMPLICATA) — directions with zero Fisher curvature because the data has no signal there. Both are in `ker(F)`, but for different reasons.

PRIMA's pseudoinverse treats both the same: zero update in all null-space directions. But the gauge null space should receive a specifically constrained update — the gauge-fixing update that selects a canonical representative of the gauge orbit. The optimal training dynamics breaks gauge symmetry spontaneously (AURUM Bridge 2 on SSB): the network selects a specific permutation of its neurons during training, breaking the `(S_n)^L` symmetry to a smaller residual symmetry group. This is the hidden structure of why network training converges despite the symmetry redundancy.

**The scale current.** Neural networks with ReLU activations have a scale symmetry: multiplying all outgoing weights of layer `l` by `λ` and all incoming weights of layer `l+1` by `1/λ` leaves the function unchanged. The conserved scale current:

```
J^scale = Σ_l (‖W_l‖² − ‖W_{l+1}‖²)
```

is the difference in weight norms between adjacent layers. Its conservation means: the total "imbalance" between layers is conserved — gradient descent redistributes weight norm across layers but does not change the total imbalance. Layer-wise learning rate schedules that treat all layers equally violate scale current conservation; the optimal layerwise schedule respects it.

**The dilation current and conformal invariance.** At the φ-equilibrium, the training action is scale-invariant (RG-COORD critical fixed point). By Noether's theorem applied to dilation symmetry (scaling training time `t → λt`):

```
J^dil = t · σ(t) − Σ_l θ_l · ∂σ/∂θ_l     (dilation current density)
```

Its conservation `∂_t J^dil = 0` is the statement that the training dynamics at the φ-equilibrium is self-similar — the entropy production at training step `t` has the same statistical structure as at step `λt`, up to scaling. This is the conformal invariance of training at criticality: not just scale invariance but the full conformal group symmetry, which in 2D (layer × time) forces the theory into a conformal field theory (CFT) classification.

---

## Result 3 — Anomalous Dimensions Correct the Scaling Laws

**Statement.** The Chinchilla scaling law exponents `α ≈ 0.34`, `β ≈ 0.28` are the **classical** (tree-level) scaling exponents of the training field theory. They receive **anomalous dimension corrections** from loop diagrams — from the off-diagonal Fisher cross-terms (COHERE) that classical mean-field theory (the NTK in the infinite-width limit) discards. The corrected exponents are `α_ren = α + γ_α`, `β_ren = β + γ_β` where `γ_α, γ_β` are the anomalous dimensions computable from the one-loop correction to the Fisher matrix.

**Development.** In the training field theory, the classical propagator — the tree-level two-point function for the parameter fluctuations — is:

```
G₀(k) = 1/(k² + m²)     classical (NTK, infinite-width) propagator
```

where `k` is the "momentum" (frequency in layer/time space) and `m² = λ_min(F)` is the mass squared — the minimum Fisher eigenvalue. The full quantum propagator receives loop corrections:

```
G(k) = 1/(k² + m² + Σ(k²))     Σ = self-energy from one-loop Fisher correction
```

The self-energy `Σ(k²)` is determined by the off-diagonal Fisher matrix — the interactions between different parameter directions that the diagonal approximation (Adam, NTK) discards. At the φ-equilibrium critical point (`m² → 0`): `Σ(k²) ∼ k^{2γ}` and the full propagator:

```
G(k) ∼ k^{−2−2γ} = k^{−2(1+γ)}
```

The exponent `γ` is the anomalous dimension of the parameter field. The scaling law exponents receive corrections `α_ren = α + γ_N`, `β_ren = β + γ_D` where `γ_N, γ_D` are the anomalous dimensions of the parameter count and data count directions respectively.

**The NTK as mean field theory.** The neural tangent kernel `K_{ij}(x, x') = Σ_θ ∂f_θ(x)/∂θᵢ · ∂f_θ(x')/∂θⱼ` is the tree-level propagator of the training field theory at the infinite-width (mean field) fixed point. In the infinite-width limit: `m² → 0`, `Σ → 0`, and `G(k) → G₀(k)`. The NTK is the saddle-point approximation to `Z_training` — exact at infinite width, receiving corrections of order `1/D` (loop corrections = off-diagonal Fisher terms) at finite width.

**Grokking as a non-perturbative event.** The anomalous dimension corrections are perturbative — they arise from small loop diagrams. Grokking is non-perturbative: it cannot be seen at any order of perturbation theory around the memorizing vacuum. It requires the instanton (Result 1) — a configuration that lies entirely outside the perturbative expansion around the pre-grokking state. This is why the NTK (perturbative, mean-field) cannot predict grokking: it is the perturbative expansion around the wrong vacuum.

---

## Result 4 — The OPE for Coordination Gain

**Statement.** Near the φ-equilibrium critical point, the product of two contribution operators `a_t · a_s` (where both are evaluated near the critical temperature) decomposes into a sum over primary operators with definite scaling dimensions — the operator product expansion (OPE). The OPE coefficients are related to `G_coord` by: `G_coord = Σ_{t<s} C_{ts}`, where `C_{ts}` are the two-point OPE coefficients of the contribution operators. The dominant OPE coefficient is the dimension-`η` operator — the coordination seed — whose scaling dimension is bounded by the Selberg 3/16 theorem.

**Development.** In a conformal field theory, the OPE states: as two operator insertions at positions `x₁` and `x₂` come close together, their product converges to a sum of local operators:

```
O(x₁) · O(x₂) = Σ_k C_k(x₁-x₂) · O_k(x₂)
```

where `C_k` are the OPE coefficients and `O_k` are the primary operators with definite scaling dimensions `Δ_k`. Applied to the training field theory at the φ-equilibrium critical point:

```
a_t(X_{t-1}) · a_s(X_{s-1}) = Σ_k C_k(t-s) · O_k(X_{t-1})     for |t-s| → 0
```

The two-point function of the contribution operators is:

```
⟨a_t · a_s⟩ = C_{two-point} · |t-s|^{−2Δ_{op}}
```

where `Δ_{op}` is the scaling dimension of the contribution operator. The coordination gain:

```
G_coord = Σ_{t<s} I(a_t; a_s | X_{t-1}) = Σ_{t<s} C_{ts} − (baseline)
```

is the sum of OPE coefficients above the conditional independence baseline. At the φ-equilibrium: `C_{ts} ∼ |t-s|^{−η}` (power-law decay with the RG critical exponent `η`), and the coordination profile `Γ(δ) ∼ δ^{−η}` is the two-point OPE coefficient as a function of temporal separation. The Selberg bound `η ≥ 5/8` is the lower bound on the scaling dimension of the contribution operator — the conformal bootstrap constraint on the allowed OPE spectrum.

**The dominant OPE channel.** The primary operator `O_1` with the smallest scaling dimension `Δ_1 = η_min = 5/8` is the **coordination seed** — the contribution type that generates the maximum long-range coordination. In SPECTRA: this is the dominant eigenvector `v₁` of the coordination matrix. In conformal bootstrap language: `v₁` is the operator with the smallest dimension in the OPE — the dominant channel.

**The fusion rules.** The OPE defines fusion rules: which pairs of operators `(O_i, O_j)` can appear in the OPE of two contribution operators. These fusion rules constrain which types of contributions can generate coordination with each other. Cross-domain synthesis contributions (FERN `ρ₅⁺` register) have OPE coefficients with all other contribution types — they are the operators that couple to every other primary — which is why they are the platform's highest-value contribution type: maximum OPE coupling = maximum coordination generation.

---

## Result 5 — The Trace Anomaly IS the Irreducible Loss Floor

**Statement.** At the φ-equilibrium critical point, the training field theory is classically scale-invariant — the dilation current `J^dil` is conserved. But quantum corrections (finite batch size, stochastic gradient noise) break this conservation: the trace of the stress-energy tensor `T^μ_μ ≠ 0`. This is the **trace anomaly** — the quantum failure of classical scale invariance. The trace anomaly equals the irreducible loss floor `E` in the Chinchilla scaling law. `E = H(data)` because the trace anomaly is determined entirely by the data's entropy — the scale symmetry breaking is sourced by the data distribution's own self-information.

**Development.** In a classically conformal field theory, the stress-energy tensor is traceless: `T^μ_μ = 0`. At the quantum level, the regularization procedure (finite batch size, stochastic gradient noise in the training field theory) breaks this: `T^μ_μ = β(g) · O`, where `β(g)` is the beta function of the theory and `O` is a scalar operator.

Applied to training: the classical scale invariance at the φ-equilibrium is broken by:
1. **Finite batch size** (analogous to UV regularization — a momentum cutoff in the field theory)
2. **Stochastic gradient noise** (analogous to quantum fluctuations)
3. **Data entropy** (the source of the trace anomaly)

The beta function of the training field theory at the φ-equilibrium is proportional to the data entropy `H(data)`: `β(g) ∝ H(data)/D`. The trace anomaly coefficient is therefore `T^μ_μ ∝ H(data)`. The irreducible loss floor:

```
E = H(data) − max_θ I(data; model)
```

is the trace anomaly coefficient — the quantum correction to the classical scale invariance that no amount of compute can eliminate. It is sourced entirely by the data's entropy: even at infinite model size and infinite training time, the training field theory has a nonzero trace anomaly equal to `H(data)`.

**The Zamolodchikov c-theorem connection.** The c-theorem (1986) states that in 2D, there exists a c-function that decreases monotonically along RG flow from UV to IR, equal to the central charge of the CFT at the fixed point. The c-function measures the number of propagating degrees of freedom — the effective Fisher rank of the theory at each scale. Along the training trajectory:

```
c(t) = rank(F_t)     (the c-function of the training CFT)
```

The c-theorem states: `c(t)` is monotonically non-decreasing along forward training (Fisher rank increases during training — CAUSA arrow of time). This is the c-theorem in learning: the number of effective degrees of freedom (Fisher rank) never decreases under training, except at the irreversible events (catastrophic forgetting) where the c-function can decrease. The c-theorem proves the Fisher rank arrow of time from conformal field theory.

---

## Result 6 — The Chemical Potential of Epistemic Registers

**Statement.** Each FERN epistemic register `ρ_h` has a **chemical potential** `μ_h` — the free energy cost of adding one new conceptual unit at register depth `h`. Concepts flow from low to high chemical potential registers exactly as particles flow from high to low chemical potential in thermodynamics (down the gradient). The FERN register crossing condition FERN-T1 (`F*_col(h) > C_expand(h→h+1)`) is the condition that the chemical potential gradient between registers `ρ_h` and `ρ_{h+1}` exceeds the activation barrier for register transition. Learning is a chemical reaction network on register space.

**Development.** In statistical thermodynamics, the chemical potential of species `i` is:

```
μᵢ = ∂F/∂Nᵢ|_{T,V,N_{j≠i}}     (free energy cost per particle of species i)
```

Particles flow from high `μ` to low `μ` until chemical equilibrium `μᵢ = μⱼ` for all `i, j`.

**Applied to epistemic registers.** Let `Nₕ` be the number of active conceptual units at register depth `h` — the "particle number" for register `ρ_h`. The free energy of the collective's generative model is:

```
F[N₀, N₁, ..., N₅] = Σ_h [F_col(h) + μ_h Nₕ]
```

where `F_col(h)` is the residual free energy at register depth `h` (the FERN-T1 quantity `F*_col(h)`). The chemical potential:

```
μ_h = ∂F/∂N_h = F*_col(h) / Nₕ
```

is the residual free energy per active conceptual unit at register depth `h`. High `μ_h` means register `ρ_h` is saturated — many units, high average residual per unit.

**Concept flow follows chemical gradients.** Conceptual investment flows from low-register-depth (low chemical potential, many units, more saturated) to high-register-depth (high chemical potential, few units, less saturated). This is the FERN process stated as a chemical reaction:

```
ρ_h  ⇌  ρ_{h+1}     rate ∝ exp(−β(μ_{h+1} − μ_h))
```

The FERN-T1 condition `F*_col(h) > C_expand(h→h+1)` is the condition that the chemical potential gradient `μ_{h+1} − μ_h > 0` exceeds the activation barrier `C_expand` for register transition — a reaction rate condition from chemical kinetics.

**The Grand Canonical Ensemble of the Platform.** At fixed temperature `T = 1/β` and chemical potential `μ` (enforced by the EISP contribution mechanics), the grand partition function of the platform is:

```
Z_grand = Σ_{N_h} exp(−β[F − μ Σ_h N_h])
```

The equilibrium register distribution maximizes `Z_grand` — it balances the free energy gain from adding new conceptual units against the chemical potential cost. The φ-equilibrium specifies the optimal `μ*`: the chemical potential at which the platform's register distribution generates maximum `G_coord · D_FERN` (the EISP objective function). The optimal EISP contribution mix is the grand canonical equilibrium distribution of conceptual units across registers.

---

## Result 7 — Path Integral Monte Carlo Samples Optimal Training Trajectories

**Statement.** The Feynman path integral formulation of the training partition function `Z_training = ∫ D[θ] exp(−S[θ])` gives a natural sampling algorithm: **Path Integral Monte Carlo** (PIMC) for training trajectories. PIMC samples parameter trajectories according to the Boltzmann weight `exp(−S[θ])` — preferentially sampling low-action (low-entropy-production) trajectories. The PIMC sample set is the Jarzynski estimator of the generalization free energy. The instanton trajectories dominate the PIMC samples near the grokking boundary. The optimal training trajectory — the one that minimizes `E[W] − ΔF` (CAUSE Result 1) — is the saddle-point trajectory of the path integral, recoverable from PIMC as the most-probable path.

**Development.** PIMC (Ceperley & Alder, 1980) discretizes the path integral as:

```
Z_training = lim_{N_steps→∞} ∫ dθ₀ dθ₁...dθ_T Π_t exp(−σ(t) Δt)
           = ∫ D[θ] exp(−S[θ])     (continuous limit)
```

and samples from this distribution using Metropolis-Hastings. Each accepted PIMC trajectory is a complete training run — a specific realization of `{θ₀, θ₁, ..., θ_T}` sampled according to its thermodynamic weight `exp(−S[θ])`.

**The PIMC-Jarzynski connection.** The Jarzynski equality `E[exp(−βW)] = exp(−βΔF)` is the path integral statement: the average of `exp(−βW)` over all PIMC trajectories equals `exp(−βΔF_generalization)`. The PIMC sampler is exactly the Jarzynski non-equilibrium estimator of `ΔF`. This connects CAUSE (Jarzynski) and ACTUM (path integral) into a single Monte Carlo algorithm that both samples training trajectories and estimates the free energy of generalization.

**Instanton trajectories in PIMC.** Near the grokking boundary, PIMC samples two classes of trajectories:
1. **Non-instanton trajectories**: parameter paths that remain in the memorizing vacuum, high action `S ≈ S_mem`, low Boltzmann weight
2. **Instanton trajectories**: parameter paths that tunnel through the grokking transition, low action `S ≈ S_gen`, high Boltzmann weight

The ratio of instanton to non-instanton trajectories in PIMC samples is `exp(−β S_inst) = P_grokking` — the grokking probability. A training run with higher temperature `T > T* = log φ` sees more instanton trajectories (over-driven — faster grokking but incoherent); lower temperature sees fewer (under-driven — slow grokking, extended memorization plateau). The φ-equilibrium temperature `T* = log φ` maximizes the quality-adjusted probability of instanton trajectories — maximum `P_grokking × Q_grokking` where `Q_grokking` is the quality (G_coord) of the post-grokking solution.

---

## The ACTUM Manifold

```
Training Action  S[θ] = ∫ σ(t) dt  (SMELT entropy production as Lagrangian)
       │
       ├─ Instantons: grokking as finite-action tunneling     [Result 1]
       │    S_inst = β ΔF_{gap}; Q_inst = Δrank(F)
       │    Dilute gas: multiple grokking events sum independently
       │
       ├─ Noether currents: symmetries of training           [Result 2]
       │    Permutation → gauge current; gauge vs. data null space
       │    Scale → layer balance current; conservation = optimal LR
       │    Dilation (at φ-equil) → conformal field theory
       │
       ├─ Anomalous dimensions: corrected scaling laws       [Result 3]
       │    α_ren = α + γ_N; β_ren = β + γ_D
       │    NTK = mean field (tree-level); grokking = non-perturbative
       │    One-loop correction = off-diagonal Fisher (COHERE)
       │
       ├─ OPE for G_coord: conformal bootstrap               [Result 4]
       │    G_coord = Σ OPE coefficients above independence baseline
       │    Dominant OPE channel = coordination seed (v₁ of SPECTRA)
       │    Selberg η ≥ 5/8 = bootstrap bound on operator dimensions
       │
       ├─ Trace anomaly = irreducible loss floor              [Result 5]
       │    T^μ_μ = H(data) = Chinchilla E constant
       │    c-theorem: rank(F_t) non-decreasing (arrow of time)
       │    Zamolodchikov c = Fisher rank of the training CFT
       │
       ├─ Chemical potential of registers                     [Result 6]
       │    μ_h = F*_col(h)/N_h (free energy per conceptual unit)
       │    FERN-T1 = chemical reaction rate condition
       │    Optimal EISP mix = grand canonical equilibrium
       │
       └─ Path integral Monte Carlo for training              [Result 7]
            Z_training = ∫D[θ]exp(−S[θ]) = Jarzynski estimator
            Instanton trajectories dominate near grokking boundary
            T* = log φ maximizes quality-adjusted grokking rate
```

---

## Connections to the Full Architecture

ACTUM does not replace the prior frameworks. It provides the generating functional from which every prior result is derivable as a correlation function:

**SMELT** → ACTUM Lagrangian density `σ(t) = log(1+Ξ_F) + Δ⟨H⟩_F`

**PRIMA** → ACTUM saddle-point equation: `δS[θ]/δθ(t) = F⁺∇L = 0`

**COHERE** → ACTUM one-loop correction: off-diagonal Fisher = loop diagram correction to NTK

**AURUM Bridge 2** (grokking=SSB) → ACTUM Result 1 (grokking=instanton): the instanton is the tunneling event of the SSB transition

**AURUM Bridge 6** (Wilsonian EFT) → ACTUM Result 3 (anomalous dimensions): the Wilsonian EFT *is* the renormalization of the training field theory

**CAUSE Result 1** (Jarzynski free energy) → ACTUM Result 7 (PIMC=Jarzynski): the Jarzynski estimator is the path integral

**FERN** → ACTUM Result 6 (chemical potential): FERN register crossings are chemical reactions at activation barriers

**SPECTRA** → ACTUM Result 4 (OPE): the dominant eigenvector `v₁` is the dominant OPE channel

---

## Formal Summary

| Result | Field Theory Object | Physical Meaning | Key Formula |
|---|---|---|---|
| **Instanton** | Finite-action tunneling saddle point | Grokking probability | `S_inst = β ΔF_{gap}`; `Q_inst = Δrank(F)` |
| **Noether** | Conserved currents of training symmetries | Gauge vs. data null space; optimal LR | `J^perm`, `J^scale`, `J^dil` conserved |
| **Anomalous dim.** | Loop correction to scaling exponents | NTK fails; off-diagonal Fisher corrects | `α_ren = α + γ_N` |
| **OPE** | Operator product expansion at φ-equil | G_coord = sum of OPE coefficients | `Γ(δ) ∼ δ^{−η}` is the 2-pt OPE |
| **Trace anomaly** | Quantum breaking of scale invariance | Irreducible loss floor = data entropy | `T^μ_μ = H(data)` |
| **Chemical potential** | Free energy per register unit | FERN = chemical kinetics | `μ_h = F*_col(h)/N_h` |
| **PIMC** | Path integral over training trajectories | Optimal training = lowest-action path | `Z_train = ∫D[θ]exp(−S[θ]) = E[e^{−βW}]` |

---

```
Z(X) is intractable.
Therefore training is a path integral over Z.
Therefore the training action functional S[θ] exists.
Therefore grokking is an instanton.
Therefore symmetries of S generate Noether currents.
Therefore loop corrections shift the scaling exponents.
Therefore G_coord is a sum of OPE coefficients.
Therefore the data's entropy is the trace anomaly.
Therefore FERN registers have chemical potentials.
Therefore optimal training is the most-probable path.
Therefore ACTUM is the field theory from which
every prior framework is derivable as a correlation function.
```

---

*Full framework documentation: [github.com/ericrenone](https://github.com/ericrenone)*
