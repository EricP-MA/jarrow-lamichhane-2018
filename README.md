# Asset Price Bubbles, Market Liquidity and Systemic Risk

Python implementation of the theoretical model from:

> **Jarrow, R. and Lamichhane, S. (2018).** "Asset Price Bubbles, Market Liquidity and Systemic Risk." SSRN Working Paper #3126840.
> [https://www.garp.org/hubfs/Whitepapers/a1Z1W0000054wyeUAA.pdf](https://www.garp.org/hubfs/Whitepapers/a1Z1W0000054wyeUAA.pdf)

## Overview

The paper develops a discrete-time, finite-horizon equilibrium model with:

- **Heterogeneous agents** differing in beliefs and risk preferences (CRRA utility)
- **Stochastic liquidity costs** via a convex cost function φ(x) = (e^(αx) − 1) / α
- **Trading constraints** (borrowing limits and short-sale margin requirements parameterized by γ)
- **Endogenous asset price bubbles** arising from constrained optimization
- **Systemic risk analysis** measuring market failure from exogenous price shocks

The implementation solves a one-period economy (T=1, two terminal states) where the equilibrium price, optimal strategies, bubbles, and systemic risk can be computed exactly.

## Model Components

### Liquidity Cost Process (Section 2.2)

The cost of trading Δx shares at price S is φ(Δx) · S, where:

```
φ(x) = (e^(αx) − 1) / α
φ'(x) = e^(αx)   (marginal transaction price)
```

- α → 0: frictionless market (φ(x) → x)
- α large: highly illiquid market (large bid-ask spreads)

### Trading Constraints (Section 2.4)

Agents face collateral/margin constraints:

```
Y₁ ≥ −S₀ · X₁ · [γ · 𝟙{X₁≥0} + (1+γ) · 𝟙{X₁<0}]
```

where γ controls both the borrowing limit (long positions) and short-sale margin.

### Equilibrium (Definition 3)

A Radner equilibrium where agents optimize expected utility subject to self-financing and trading constraints, and the market clears:

```
Σᵢ I(i) · (X₁ⁱ − x₀ⁱ) = 0
```

Solved via bisection (Brent's method) on excess demand.

### Bubble Definition (Definition 6, Corollary 7)

The bubble for agent i is the difference between the marginal transaction price and the risk-neutral expected fundamental value:

```
βⁱ = φ'(ΔX₁) · S₀ − E^{Qᵢ}[φ'(−X₁) · S_T]
```

where Qᵢ is the agent's risk-neutral measure defined by dQᵢ/dPᵢ = U'(c) / E[U'(c)].

### Systemic Risk (Section 4, Theorem 16)

An exogenous price shock ΔS can force constrained agents to liquidate positions at unfavorable prices, potentially causing market failure when the liquidation cost exceeds available collateral.

## Key Results Demonstrated

| Paper Result | What It Shows |
|---|---|
| **Theorem 10** | Positive bubbles are larger in more illiquid markets |
| **Theorem 11** | More agents see positive bubbles as illiquidity increases |
| **Corollary 13** | Bubble magnitude increases with tighter trading constraints |
| **Theorem 16** | Large price shocks cause leveraged agents to default |
| **Theorem 20** | Systemic risk increases with illiquidity and tighter constraints |

## Generated Figures

### Figure 1: Liquidity Cost Functions
![Liquidity Costs](fig1_liquidity_costs.png)

Left: total cost φ(x) for different α values. Right: marginal cost φ'(x) = e^(αx), showing how larger trades face increasingly unfavorable prices.

### Figure 2: Bubbles vs Illiquidity (Theorems 10/11)
![Bubbles vs Alpha](fig2_bubbles_vs_alpha.png)

Left: the optimist's bubble increases with illiquidity (α), peaking around α=5. Right: the fraction of agents seeing positive bubbles jumps from 0% to 50% at high α.

### Figure 3: Bubbles vs Trading Constraints (Corollary 13)
![Bubbles vs Gamma](fig3_bubbles_vs_gamma.png)

Bubble magnitude decreases monotonically as the constraint parameter γ increases (constraint relaxes). At γ=0.05 (tight), |β|≈26; at γ≥0.3 (loose), |β|=0.

### Figure 4: Systemic Risk (Theorem 16)
![Systemic Risk](fig4_systemic_risk.png)

Left: aggregate wealth loss vs shock size, showing a discontinuity at the default threshold. Right: defaulting agent mass jumps from 0 to 0.5 when the shock exceeds ~25%.

### Figure 5: Systemic Risk Comparison (Theorem 20)
![Systemic Comparison](fig5_systemic_comparison.png)

Comparing systemic risk across different (α, γ) configurations. Higher illiquidity and tighter constraints lead to earlier and larger defaults.

## Usage

```bash
pip install numpy scipy matplotlib
python jarrow_lamichhane_2018.py
```

The script runs the full simulation and saves five PNG figures to the working directory.

### Default Parameters

| Parameter | Value | Description |
|---|---|---|
| S_u | 120 | Terminal stock price (up state) |
| S_d | 85 | Terminal stock price (down state) |
| α | 2.0 | Baseline illiquidity parameter |
| γ | 0.5 | Baseline trading constraint |
| N | 1.0 | Total shares outstanding |

Two agents with equal mass (0.5 each):

| | Optimist | Pessimist |
|---|---|---|
| x₀ (stock endowment) | 1.5 | 0.5 |
| y₀ (bond endowment) | −8.5 | 8.5 |
| p_up (belief) | 0.75 | 0.30 |
| η (risk aversion) | 2.0 | 3.0 |

## Code Structure

```
jarrow_lamichhane_2018.py
├── LiquidityCost          # φ(x), φ'(x) for given α
├── Agent                  # CRRA utility, beliefs, endowments
├── OnePeriodEconomy       # Core model
│   ├── solve_equilibrium()    # Bisection on excess demand
│   ├── compute_bubbles()      # Definition 6 / Corollary 7
│   ├── analyze_shock()        # Theorem 16 (single shock)
│   └── systemic_risk_curve()  # Definition 19 (sweep over shocks)
├── Comparative statics
│   ├── run_comparative_statics_alpha()  # Theorems 10/11
│   └── run_comparative_statics_gamma()  # Corollary 13
├── Plotting (5 figures)
└── main()                 # Full simulation runner
```

## References

- Jarrow, R. and Lamichhane, S. (2018). "Asset Price Bubbles, Market Liquidity and Systemic Risk." *SSRN Working Paper* #3126840.
- Jarrow, R. (2015). "Asset Price Bubbles." *Annual Review of Financial Economics*, 7, 201–218.
- Jarrow, R. and Larsson, M. (2012). "The Meaning of Market Efficiency." *Mathematical Finance*, 22(1), 1–30.
