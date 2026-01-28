"""
Implementation of Jarrow & Lamichhane (2018):
"Asset Price Bubbles, Market Liquidity and Systemic Risk"

Discrete-time equilibrium model with:
  - Heterogeneous agents (beliefs, preferences, endowments)
  - Stochastic liquidity cost process phi(x) = (exp(alpha*x)-1)/alpha
  - Trading constraints (borrowing + short-sale margin), parameter gamma
  - Endogenous asset price bubbles (Corollary 7)
  - Systemic risk analysis (Section 4, Theorem 16, Definition 19)

Reference: Jarrow, R. and Lamichhane, S. (2018), SSRN #3126840.
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Dict, Tuple
from scipy.optimize import minimize_scalar, brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.seterr(over="ignore", invalid="ignore")


# ===================================================================
# 1. Liquidity Cost Process  (Section 2.2, Example p.10, Figure 1)
# ===================================================================

@dataclass
class LiquidityCost:
    """
    phi_t(x) = (exp(alpha*x) - 1) / alpha   (eq on p.10)
    phi'(x) = exp(alpha*x)
    phi(0) = 0, phi'(0) = 1, phi strictly convex & increasing.
    alpha > 0 controls illiquidity; alpha -> 0 gives phi(x) = x (frictionless).
    """
    alpha: float = 1.0

    def phi(self, x):
        x = np.asarray(x, dtype=float)
        a = self.alpha
        if a < 1e-14:
            return x.copy()
        return (np.exp(a * x) - 1.0) / a

    def dphi(self, x):
        """phi'(x) = exp(alpha * x)"""
        return np.exp(self.alpha * np.asarray(x, dtype=float))


# ===================================================================
# 2. Agent Type  (Section 2.1, 2.5)
# ===================================================================

@dataclass
class Agent:
    """
    Heterogeneous agent type.
      mass   : I(i), population fraction (sum to 1)
      eta    : CRRA risk-aversion  U(c) = c^(1-eta)/(1-eta)
      p_up   : subjective probability of "up" move (beliefs P^i)
      x0, y0 : initial endowment in stock / mma
    """
    name: str
    mass: float
    eta: float        # CRRA parameter
    p_up: float       # subjective up-probability
    x0: float         # initial stock endowment
    y0: float         # initial mma endowment

    def U(self, c):
        c = np.maximum(np.asarray(c, dtype=float), 1e-30)
        eta = self.eta
        if abs(eta - 1.0) < 1e-10:
            return np.log(c)
        return c ** (1.0 - eta) / (1.0 - eta)

    def dU(self, c):
        c = np.maximum(np.asarray(c, dtype=float), 1e-30)
        return c ** (-self.eta)


# ===================================================================
# 3. One-Period Economy  (T = 1, two terminal states: up / down)
#    This is the core building block; all key results hold here.
# ===================================================================

class OnePeriodEconomy:
    """
    Single-period economy  t in {0, 1}.
    Two states at t=1: up (S_u) and down (S_d).
    Risky asset S_0 is the equilibrium price to be determined.
    Bond/mma is numeraire (price = 1 always).

    At T=1 the liquidating dividend is S_T = xi > 0  (Assumption p.7).
    All positions are liquidated at T; liquidity costs are incurred.

    Trading constraint (Assumption p.13):
      K_t = {X1 : Y1 >= -S0*X1*(gamma*1_{X1>=0} + (1+gamma)*1_{X1<0})}
    with Y1 = y0 - phi(X1 - x0)*S0   (self-financing, eq.2)
    """

    def __init__(self, agents: List[Agent], lcp: LiquidityCost,
                 gamma: float, S_u: float, S_d: float, N: float = 1.0):
        self.agents = agents
        self.lcp = lcp
        self.gamma = gamma
        self.S_u = S_u          # terminal price in up state
        self.S_d = S_d          # terminal price in down state
        self.N = N              # shares outstanding

        # Verify market clearing conditions
        assert abs(sum(a.mass for a in agents) - 1.0) < 1e-10
        assert abs(sum(a.mass * a.x0 for a in agents) - N) < 1e-8
        assert abs(sum(a.mass * a.y0 for a in agents)) < 1e-8

        self.S0 = None          # equilibrium price (to be solved)
        self.opt = {}           # agent -> optimal X1

    # ---------------------------------------------------------------
    # Agent's optimization  (eq. 5, Theorem 4)
    # ---------------------------------------------------------------

    def _terminal_consumption(self, agent: Agent, X1: float, S0: float):
        """
        Terminal consumption in each state (eq. 4 with T=1):
          Y_{T+1} = y0 - phi(-x0 - dX1)*S_T - phi(dX1)*S_0
        But for T=1:  dX1 = X1 - x0,  liquidation trade dX2 = -X1
          c = y0 - phi(X1-x0)*S0 - phi(-X1)*S_T
        where S_T in {S_u, S_d}.
        """
        lcp = self.lcp
        dX = X1 - agent.x0
        phi_buy = lcp.phi(dX)           # cost of initial trade
        phi_liq_u = lcp.phi(-X1)        # cost of liquidation in up state
        phi_liq_d = lcp.phi(-X1)        # same formula, different S_T

        c_u = agent.y0 - phi_buy * S0 - phi_liq_u * self.S_u
        c_d = agent.y0 - phi_buy * S0 - phi_liq_d * self.S_d
        return float(c_u), float(c_d)

    def _expected_utility(self, agent: Agent, X1: float, S0: float):
        """E^{P_i}[U_i(c)] = p_up * U(c_u) + (1-p_up) * U(c_d)"""
        c_u, c_d = self._terminal_consumption(agent, X1, S0)
        if c_u <= 0 or c_d <= 0:
            return -1e30
        return agent.p_up * agent.U(c_u) + (1.0 - agent.p_up) * agent.U(c_d)

    def _constraint_bound(self, agent: Agent, S0: float):
        """
        Feasible range for X1 given the trading constraint (eq. 3):
          Long side  (X1 >= 0):  Y1 >= -gamma * S0 * X1
          Short side (X1 <  0):  Y1 >= -(1+gamma) * S0 * X1
        where Y1 = y0 - phi(X1-x0)*S0

        Also requires positive terminal consumption in both states.
        """
        lcp = self.lcp
        gamma = self.gamma

        def constraint_slack(X1):
            """Trading constraint: must be >= 0 for feasibility."""
            dX = X1 - agent.x0
            Y1 = agent.y0 - float(lcp.phi(dX)) * S0
            if X1 >= 0:
                return Y1 + gamma * S0 * X1
            else:
                return Y1 + (1.0 + gamma) * S0 * X1

        def min_consumption(X1):
            c_u, c_d = self._terminal_consumption(agent, X1, S0)
            return min(c_u, c_d)

        def feasible(X1):
            return constraint_slack(X1) >= -1e-10 and min_consumption(X1) > 1e-10

        # --- Find upper bound (X_max) ---
        # Start from x0 (always feasible if endowment satisfies constraint)
        # and increase until infeasible
        X_hi = agent.x0
        step = 0.1
        for _ in range(200):
            if not feasible(X_hi + step):
                break
            X_hi += step
        # Refine with bisection
        if X_hi > agent.x0 + 1e-6:
            try:
                # Find where constraint_slack or consumption hits zero
                def neg_feas(X1):
                    return min(constraint_slack(X1), min_consumption(X1))
                X_max = brentq(neg_feas, agent.x0, X_hi + step,
                               xtol=1e-10, maxiter=200)
            except ValueError:
                X_max = X_hi
        else:
            X_max = agent.x0 + 0.01

        # --- Find lower bound (X_min) ---
        X_lo = agent.x0
        step = 0.1
        for _ in range(200):
            if not feasible(X_lo - step):
                break
            X_lo -= step
        if X_lo < agent.x0 - 1e-6:
            try:
                def neg_feas(X1):
                    return min(constraint_slack(X1), min_consumption(X1))
                X_min = brentq(neg_feas, X_lo - step, agent.x0,
                               xtol=1e-10, maxiter=200)
            except ValueError:
                X_min = X_lo
        else:
            X_min = agent.x0 - 0.01

        return X_min, X_max

    def _optimize_agent(self, agent: Agent, S0: float):
        """Find optimal X1 for a given agent at price S0."""
        lo, hi = self._constraint_bound(agent, S0)

        if hi - lo < 1e-12:
            return (lo + hi) / 2.0

        def neg_eu(X1):
            return -self._expected_utility(agent, X1, S0)

        result = minimize_scalar(neg_eu, bounds=(lo + 1e-10, hi - 1e-10),
                                 method="bounded",
                                 options={"xatol": 1e-10, "maxiter": 500})
        X1_opt = result.x

        # Check if constraint is binding
        dX = X1_opt - agent.x0
        Y1 = agent.y0 - self.lcp.phi(dX) * S0
        is_binding = False
        if X1_opt > 1e-8:
            slack = Y1 + self.gamma * S0 * X1_opt
            is_binding = slack < 1e-6
        elif X1_opt < -1e-8:
            slack = Y1 + (1.0 + self.gamma) * S0 * X1_opt
            is_binding = slack < 1e-6

        return X1_opt

    # ---------------------------------------------------------------
    # Equilibrium  (Definition 3, market clearing)
    # ---------------------------------------------------------------

    def solve_equilibrium(self, S0_init: float = None, tol: float = 1e-8,
                          verbose: bool = True) -> float:
        """
        Find equilibrium price S0 such that market clears:
          sum_i  I(i) * (X1^i - x0^i)  =  0    (eq. ii, Def 3)

        Uses bisection on excess demand.
        """
        if S0_init is None:
            S0_init = 0.5 * (self.S_u + self.S_d)

        def excess_demand(S0):
            if S0 <= 0:
                return 1e10
            ed = 0.0
            for agent in self.agents:
                X1 = self._optimize_agent(agent, S0)
                dX = X1 - agent.x0
                ed += agent.mass * dX
            return ed

        # Bracket the root
        S_lo, S_hi = 0.1, 2.0 * max(self.S_u, self.S_d)
        ed_lo = excess_demand(S_lo)
        ed_hi = excess_demand(S_hi)

        # Widen brackets if needed
        for _ in range(20):
            if ed_lo * ed_hi < 0:
                break
            S_lo *= 0.5
            S_hi *= 2.0
            ed_lo = excess_demand(S_lo)
            ed_hi = excess_demand(S_hi)

        try:
            S0_eq = brentq(excess_demand, S_lo, S_hi, xtol=tol, maxiter=200)
        except ValueError:
            if verbose:
                print("  Warning: bisection failed, using grid search")
            grid = np.linspace(S_lo, S_hi, 2000)
            eds = [excess_demand(s) for s in grid]
            idx = np.argmin(np.abs(eds))
            S0_eq = grid[idx]

        self.S0 = S0_eq

        # Store optimal strategies
        for agent in self.agents:
            X1 = self._optimize_agent(agent, S0_eq)
            dX = X1 - agent.x0
            Y1 = agent.y0 - self.lcp.phi(dX) * S0_eq
            c_u, c_d = self._terminal_consumption(agent, X1, S0_eq)

            self.opt[agent.name] = {
                "X1": X1,
                "dX": dX,
                "Y1": Y1,
                "c_u": c_u,
                "c_d": c_d,
                "W": X1 * S0_eq + Y1,
            }

        if verbose:
            ed = excess_demand(S0_eq)
            print(f"  Equilibrium S0 = {S0_eq:.4f}  (excess demand = {ed:.2e})")

        return S0_eq

    # ---------------------------------------------------------------
    # Bubble computation  (Section 3.1, Corollary 7, eq. 8)
    # ---------------------------------------------------------------

    def compute_bubbles(self) -> Dict:
        """
        For each agent i, compute:
          - Fundamental value  F^i = E^{Q_i}[phi'(-X1)*S_T]
          - Transaction price   P^i = phi'(dX)*S0
          - Bubble              beta^i = P^i - F^i

        Q_i measure:  dQ_i/dP_i = U'(c) / E^{P_i}[U'(c)]

        Also compute the shadow price formula (eq 8):
          beta^i = -kappa^i / (E[U'(c)] * phi'(dX))
        """
        S0 = self.S0
        lcp = self.lcp
        results = {}

        for agent in self.agents:
            o = self.opt[agent.name]
            X1, dX, c_u, c_d = o["X1"], o["dX"], o["c_u"], o["c_d"]

            # Marginal utilities
            dU_u = agent.dU(c_u)
            dU_d = agent.dU(c_d)
            E_dU = agent.p_up * dU_u + (1.0 - agent.p_up) * dU_d

            # Q_i probabilities
            q_u = agent.p_up * dU_u / E_dU
            q_d = (1.0 - agent.p_up) * dU_d / E_dU

            # Transaction price at t=0: phi'(dX) * S0
            phi_prime_0 = float(lcp.dphi(dX))
            tx_price = phi_prime_0 * S0

            # Terminal transaction prices: phi'(-X1) * S_T
            phi_prime_T = float(lcp.dphi(-X1))
            tx_T_u = phi_prime_T * self.S_u
            tx_T_d = phi_prime_T * self.S_d

            # Fundamental value: E^{Q_i}[phi'(-X1)*S_T]
            fundamental = q_u * tx_T_u + q_d * tx_T_d

            # Bubble (Definition 6)
            bubble = tx_price - fundamental

            # Shadow price kappa via first-order condition (eq 7)
            # kappa = -beta * E[U'(c)] * phi'(dX)
            kappa = -bubble * E_dU * phi_prime_0

            # Check if constraint is binding
            Y1 = o["Y1"]
            if X1 > 1e-8:
                slack = Y1 + self.gamma * S0 * X1
                binding = "borrowing" if slack < 1e-4 else "none"
            elif X1 < -1e-8:
                slack = Y1 + (1.0 + self.gamma) * S0 * X1
                binding = "short-sale" if slack < 1e-4 else "none"
            else:
                binding = "none"

            results[agent.name] = {
                "X1": X1, "dX": dX, "Y1": Y1,
                "tx_price": tx_price,
                "fundamental": fundamental,
                "bubble": bubble,
                "kappa": kappa,
                "binding": binding,
                "wealth": o["W"],
                "q_u": q_u, "q_d": q_d,
            }

        return results

    # ---------------------------------------------------------------
    # Systemic risk  (Section 4, Theorem 16, Corollary 17-18, Def 19)
    # ---------------------------------------------------------------

    def analyze_shock(self, delta_S: float) -> Dict:
        """
        Analyze exogenous price shock Delta_S at time 0.

        Theorem 16:
          Borrowing constrained (X1>0, beta<0, dS<0):
            min sale dX<0 satisfies (phi(dX) - gamma*dX) = gamma*(dS/(S0+dS))*X1
            Market failure if phi(dX) > gamma*dX  (no feasible solution)

          Short-sale constrained (X1<0, beta>0, dS>0):
            min purchase dX>0 satisfies (phi(dX)-(1+gamma)*dX) = (1+gamma)*(dS/(S0+dS))*X1
            Market failure if phi(dX) > (1+gamma)*dX
        """
        S0 = self.S0
        S_new = S0 + delta_S
        if S_new <= 0:
            return {"error": "Price goes negative"}

        lcp = self.lcp
        gamma = self.gamma
        agent_results = {}

        for agent in self.agents:
            o = self.opt[agent.name]
            X1, Y1 = o["X1"], o["Y1"]
            W_before = o["W"]

            # Check constraint after shock
            if X1 >= 0:
                slack_after = Y1 + gamma * S_new * X1
                violated = slack_after < -1e-10
            else:
                slack_after = Y1 + (1.0 + gamma) * S_new * X1
                violated = slack_after < -1e-10

            default = False
            trade_needed = 0.0
            W_after = X1 * S_new + Y1  # wealth at new price (mark-to-market)

            if violated:
                if X1 > 0 and delta_S < 0:
                    # Borrowing constrained: must sell (Theorem 16, Case 1)
                    rhs = gamma * (delta_S / S_new) * X1

                    def eq(dX):
                        return float(lcp.phi(dX)) - gamma * dX - rhs

                    try:
                        trade_needed = brentq(eq, -X1 - 1, -1e-10,
                                              xtol=1e-12, maxiter=200)
                        # Check feasibility
                        feasible = float(lcp.phi(trade_needed)) < gamma * trade_needed
                    except (ValueError, RuntimeError):
                        feasible = False

                    if not feasible:
                        default = True
                        # Forced liquidation (Corollary 17)
                        liq_proceeds = -float(lcp.phi(-X1)) * S_new
                        W_after = liq_proceeds + Y1
                    else:
                        new_X = X1 + trade_needed
                        new_Y = Y1 - float(lcp.phi(trade_needed)) * S_new
                        W_after = new_X * S_new + new_Y

                elif X1 < 0 and delta_S > 0:
                    # Short-sale constrained: must buy (Theorem 16, Case 2)
                    rhs = (1.0 + gamma) * (delta_S / S_new) * X1

                    def eq(dX):
                        return float(lcp.phi(dX)) - (1.0 + gamma) * dX - rhs

                    try:
                        trade_needed = brentq(eq, 1e-10, -X1 + 1,
                                              xtol=1e-12, maxiter=200)
                        feasible = float(lcp.phi(trade_needed)) < (1.0 + gamma) * trade_needed
                    except (ValueError, RuntimeError):
                        feasible = False

                    if not feasible:
                        default = True
                        buy_cost = float(lcp.phi(-X1)) * S_new
                        W_after = Y1 - buy_cost
                    else:
                        new_X = X1 + trade_needed
                        new_Y = Y1 - float(lcp.phi(trade_needed)) * S_new
                        W_after = new_X * S_new + new_Y
                else:
                    # Edge case
                    default = True

            wealth_loss = W_before - W_after

            agent_results[agent.name] = {
                "X1": X1, "Y1": Y1,
                "W_before": W_before,
                "W_after": W_after,
                "wealth_loss": wealth_loss,
                "violated": violated,
                "default": default,
                "trade_needed": trade_needed,
            }

        total_default_mass = sum(
            a.mass for a in self.agents if agent_results[a.name]["default"])
        total_wealth_loss = sum(
            a.mass * agent_results[a.name]["wealth_loss"] for a in self.agents)

        return {
            "delta_S": delta_S,
            "S0": S0,
            "S_new": S_new,
            "agent_results": agent_results,
            "market_failure": total_default_mass > 0,
            "default_mass": total_default_mass,
            "total_wealth_loss": total_wealth_loss,
        }

    def systemic_risk_curve(self, n_shocks: int = 200):
        """Wealth loss and default probability vs shock size."""
        S0 = self.S0
        shocks = np.linspace(-0.6 * S0, 0.6 * S0, n_shocks)
        losses, defaults = [], []
        for dS in shocks:
            if abs(dS) < 1e-10:
                losses.append(0.0)
                defaults.append(0.0)
                continue
            res = self.analyze_shock(dS)
            if "error" in res:
                losses.append(np.nan)
                defaults.append(np.nan)
                continue
            losses.append(res["total_wealth_loss"])
            defaults.append(res["default_mass"])
        return shocks, np.array(losses), np.array(defaults)


# ===================================================================
# 4. Comparative statics functions
# ===================================================================

def make_agents(x_opt: float = 1.0, x_pes: float = 1.0,
                y_opt: float = 0.0, y_pes: float = 0.0,
                p_opt: float = 0.7, p_pes: float = 0.3,
                eta_opt: float = 2.0, eta_pes: float = 3.0,
                N: float = 1.0):
    """
    Create two agent types (optimist / pessimist) with heterogeneous
    beliefs, preferences, and endowments.
    Market clearing requires:  0.5*x_opt + 0.5*x_pes = N
                               0.5*y_opt + 0.5*y_pes = 0
    Equal endowments (x0=N, y0=0) is the standard setup; heterogeneity
    comes purely from beliefs (p_up) and risk aversion (eta).
    """
    return [
        Agent("Optimist", mass=0.5, eta=eta_opt, p_up=p_opt, x0=x_opt, y0=y_opt),
        Agent("Pessimist", mass=0.5, eta=eta_pes, p_up=p_pes, x0=x_pes, y0=y_pes),
    ]


def run_comparative_statics_alpha(agents, S_u, S_d, gamma, alphas, N=1.0):
    """Theorem 10 & 11: bubbles vs illiquidity parameter alpha."""
    records = []
    for alpha in alphas:
        lcp = LiquidityCost(alpha=alpha)
        econ = OnePeriodEconomy(agents, lcp, gamma, S_u, S_d, N)
        econ.solve_equilibrium(verbose=False)
        bub = econ.compute_bubbles()
        records.append({"alpha": alpha, "S0": econ.S0, "bubbles": bub})
    return records


def run_comparative_statics_gamma(agents, S_u, S_d, alpha, gammas, N=1.0):
    """Corollary 13: bubble magnitude vs trading constraint gamma."""
    records = []
    for g in gammas:
        lcp = LiquidityCost(alpha=alpha)
        econ = OnePeriodEconomy(agents, lcp, g, S_u, S_d, N)
        econ.solve_equilibrium(verbose=False)
        bub = econ.compute_bubbles()
        records.append({"gamma": g, "S0": econ.S0, "bubbles": bub})
    return records


# ===================================================================
# 5. Plotting
# ===================================================================

def plot_liquidity_costs():
    """Reproduce Figure 1 from the paper."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    x = np.linspace(-0.25, 0.25, 500)
    alphas_plot = [0.01, 1.0, 5.0, 10.0]
    colors = ["black", "blue", "red", "magenta"]

    ax = axes[0]
    ax.plot(x, x, "k--", lw=1.2, label=r"$\varphi(x)=x$ (frictionless)")
    for a, c in zip(alphas_plot, colors):
        lcp = LiquidityCost(a)
        ax.plot(x, lcp.phi(x), color=c, lw=1.5, label=rf"$\alpha={a}$")
    ax.set_xlabel("Trade size $x$")
    ax.set_ylabel(r"$\varphi(x)$")
    ax.set_title("Liquidity Cost Functions (Fig. 1)")
    ax.legend()
    ax.grid(alpha=0.3)
    ax.axhline(0, color="gray", lw=0.5)
    ax.axvline(0, color="gray", lw=0.5)

    ax = axes[1]
    ax.axhline(1, color="k", ls="--", lw=1.2, label=r"$\varphi'(x)=1$")
    for a, c in zip(alphas_plot, colors):
        lcp = LiquidityCost(a)
        ax.plot(x, lcp.dphi(x), color=c, lw=1.5, label=rf"$\alpha={a}$")
    ax.set_xlabel("Trade size $x$")
    ax.set_ylabel(r"$\varphi'(x) = e^{\alpha x}$")
    ax.set_title("Marginal Liquidity Cost (Transaction Price)")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("fig1_liquidity_costs.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved fig1_liquidity_costs.png")


def plot_bubbles_vs_alpha(records, agents):
    """Theorem 10/11 visualization."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    alphas = [r["alpha"] for r in records]

    ax = axes[0]
    for agent in agents:
        vals = [r["bubbles"][agent.name]["bubble"] for r in records]
        ax.plot(alphas, vals, "o-", lw=2, ms=7, label=agent.name)
    ax.set_xlabel(r"Illiquidity $\alpha$")
    ax.set_ylabel(r"Bubble $\beta^i_0$")
    ax.set_title("Bubbles vs Illiquidity (Theorem 10)")
    ax.axhline(0, color="gray", lw=0.5)
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1]
    I_neg, I_pos = [], []
    for r in records:
        n, p = 0.0, 0.0
        for agent in agents:
            b = r["bubbles"][agent.name]["bubble"]
            if b < -1e-4:
                n += agent.mass
            elif b > 1e-4:
                p += agent.mass
        I_neg.append(n)
        I_pos.append(p)
    ax.plot(alphas, I_neg, "bs-", lw=2, ms=7, label=r"$\mathbb{I}^-_\beta$ (neg)")
    ax.plot(alphas, I_pos, "r^-", lw=2, ms=7, label=r"$\mathbb{I}^+_\beta$ (pos)")
    ax.set_xlabel(r"Illiquidity $\alpha$")
    ax.set_ylabel("Fraction of agents")
    ax.set_title("Agents Seeing Bubbles (Theorem 11)")
    ax.set_ylim(-0.05, 1.05)
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("fig2_bubbles_vs_alpha.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved fig2_bubbles_vs_alpha.png")


def plot_bubbles_vs_gamma(records, agents):
    """Corollary 13 visualization."""
    fig, ax = plt.subplots(figsize=(8, 5))
    gammas = [r["gamma"] for r in records]
    for agent in agents:
        vals = [abs(r["bubbles"][agent.name]["bubble"]) for r in records]
        ax.plot(gammas, vals, "o-", lw=2, ms=7, label=agent.name)
    ax.set_xlabel(r"Constraint parameter $\gamma$")
    ax.set_ylabel(r"$|\beta^i_0|$")
    ax.set_title("Bubble Magnitude vs Trading Constraints (Corollary 13)")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("fig3_bubbles_vs_gamma.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved fig3_bubbles_vs_gamma.png")


def plot_systemic_risk(econ: OnePeriodEconomy, label: str = ""):
    """Plot wealth loss and default mass vs shock size (Def 19, Thm 20)."""
    shocks, losses, defaults = econ.systemic_risk_curve()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    ax.plot(shocks, losses, "r-", lw=2)
    ax.set_xlabel(r"Price shock $\Delta S$")
    ax.set_ylabel("Aggregate wealth loss")
    ax.set_title(f"Wealth Loss vs Shock {label}")
    ax.axvline(0, color="gray", lw=0.5)
    ax.axhline(0, color="gray", lw=0.5)
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(shocks, defaults, "b-", lw=2)
    ax.set_xlabel(r"Price shock $\Delta S$")
    ax.set_ylabel("Defaulting agent mass")
    ax.set_title(f"Market Failure (Def. 19) {label}")
    ax.axvline(0, color="gray", lw=0.5)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("fig4_systemic_risk.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved fig4_systemic_risk.png")


def plot_systemic_risk_comparison(econs: Dict[str, OnePeriodEconomy]):
    """Theorem 20: compare systemic risk across regimes."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for label, econ in econs.items():
        shocks, losses, defaults = econ.systemic_risk_curve(n_shocks=150)
        axes[0].plot(shocks, losses, lw=2, label=label)
        axes[1].plot(shocks, defaults, lw=2, label=label)

    axes[0].set_xlabel(r"$\Delta S$")
    axes[0].set_ylabel("Wealth loss")
    axes[0].set_title("Wealth Loss Comparison (Theorem 20)")
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.3)
    axes[0].axvline(0, color="gray", lw=0.5)
    axes[0].axhline(0, color="gray", lw=0.5)

    axes[1].set_xlabel(r"$\Delta S$")
    axes[1].set_ylabel("Default mass")
    axes[1].set_title("Market Failure Comparison (Theorem 20)")
    axes[1].legend(fontsize=9)
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].grid(alpha=0.3)
    axes[1].axvline(0, color="gray", lw=0.5)

    plt.tight_layout()
    plt.savefig("fig5_systemic_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved fig5_systemic_comparison.png")


# ===================================================================
# 6. Main simulation
# ===================================================================

def main():
    print("=" * 72)
    print(" Jarrow & Lamichhane (2018)")
    print(" Asset Price Bubbles, Market Liquidity and Systemic Risk")
    print("=" * 72)

    # --- Parameters ---
    S_u = 120.0          # terminal price in up state (liquidating dividend)
    S_d = 85.0           # terminal price in down state
    N = 1.0              # total shares outstanding
    gamma = 0.5          # trading constraint parameter
    alpha = 2.0          # baseline illiquidity

    # Asymmetric endowments: optimist holds more stock, pessimist holds cash.
    # Market clearing: 0.5*1.5 + 0.5*0.5 = 1 = N;  0.5*(-8.5) + 0.5*(8.5) = 0
    # Feasibility: y_opt >= -gamma*S0*x_opt => S0 >= 8.5/(0.5*1.5) = 11.3
    agents = make_agents(
        x_opt=1.5, x_pes=0.5,       # optimist holds more stock
        y_opt=-8.5, y_pes=8.5,       # optimist borrowing, pessimist lending
        p_opt=0.75, p_pes=0.30,      # heterogeneous beliefs
        eta_opt=2.0, eta_pes=3.0,    # heterogeneous risk aversion
        N=N,
    )

    print(f"\nTerminal prices: S_u={S_u}, S_d={S_d}")
    print(f"Shares outstanding N={N}, gamma={gamma}, alpha={alpha}")
    for a in agents:
        print(f"  {a.name}: mass={a.mass}, eta={a.eta}, p_up={a.p_up}, "
              f"x0={a.x0}, y0={a.y0:.1f}")

    # ============================
    # Part 1: Liquidity Cost Plot
    # ============================
    print("\n--- Part 1: Liquidity Cost Functions ---")
    plot_liquidity_costs()

    # ============================
    # Part 2: Baseline Equilibrium
    # ============================
    print("\n--- Part 2: Baseline Equilibrium ---")
    lcp = LiquidityCost(alpha=alpha)
    econ = OnePeriodEconomy(agents, lcp, gamma, S_u, S_d, N)
    S0_eq = econ.solve_equilibrium()

    print(f"\n  Optimal strategies & positions:")
    for a in agents:
        o = econ.opt[a.name]
        print(f"    {a.name}: X1={o['X1']:.4f}, dX={o['dX']:.4f}, "
              f"Y1={o['Y1']:.2f}, W={o['W']:.2f}")

    # ============================
    # Part 3: Bubble Analysis
    # ============================
    print("\n--- Part 3: Bubble Analysis (Corollary 7) ---")
    bub = econ.compute_bubbles()
    for a in agents:
        b = bub[a.name]
        print(f"  {a.name}:")
        print(f"    Position X1 = {b['X1']:.4f}  (dX = {b['dX']:.4f})")
        print(f"    Transaction price  = {b['tx_price']:.4f}")
        print(f"    Fundamental value  = {b['fundamental']:.4f}")
        print(f"    Bubble beta^i      = {b['bubble']:.4f}")
        print(f"    Shadow price kappa = {b['kappa']:.4f}")
        print(f"    Binding constraint = {b['binding']}")
        print(f"    Wealth             = {b['wealth']:.2f}")

    # ============================
    # Part 4: Bubbles vs Illiquidity  (Theorems 10, 11)
    # ============================
    print("\n--- Part 4: Bubbles vs Illiquidity (Theorems 10/11) ---")
    alphas_range = [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
    alpha_records = run_comparative_statics_alpha(
        agents, S_u, S_d, gamma, alphas_range, N)

    hdr = f"  {'alpha':>6} | {'S0':>8} | "
    for a in agents:
        hdr += f"{a.name+' bubble':>16} | {a.name+' binding':>16} | "
    print(hdr)
    print("  " + "-" * len(hdr))
    for r in alpha_records:
        row = f"  {r['alpha']:>6.2f} | {r['S0']:>8.2f} | "
        for a in agents:
            b = r["bubbles"][a.name]
            row += f"{b['bubble']:>16.4f} | {b['binding']:>16} | "
        print(row)

    plot_bubbles_vs_alpha(alpha_records, agents)

    # ============================
    # Part 5: Bubbles vs gamma  (Corollary 13)
    # ============================
    print("\n--- Part 5: Bubbles vs Constraints (Corollary 13) ---")
    gammas_range = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
    gamma_records = run_comparative_statics_gamma(
        agents, S_u, S_d, alpha, gammas_range, N)

    hdr = f"  {'gamma':>6} | {'S0':>8} | "
    for a in agents:
        hdr += f"{a.name+' |beta|':>16} | {a.name+' binding':>16} | "
    print(hdr)
    print("  " + "-" * len(hdr))
    for r in gamma_records:
        row = f"  {r['gamma']:>6.2f} | {r['S0']:>8.2f} | "
        for a in agents:
            b = r["bubbles"][a.name]
            row += f"{abs(b['bubble']):>16.4f} | {b['binding']:>16} | "
        print(row)

    plot_bubbles_vs_gamma(gamma_records, agents)

    # ============================
    # Part 6: Systemic Risk  (Section 4)
    # ============================
    print("\n--- Part 6: Systemic Risk Analysis (Theorem 16) ---")
    for pct in [-0.05, -0.10, -0.20, -0.30, -0.40, -0.50, 0.05, 0.10, 0.20]:
        dS = pct * S0_eq
        res = econ.analyze_shock(dS)
        if "error" in res:
            continue
        print(f"\n  Shock {pct:+.0%}  (dS={dS:+.1f}, S_new={res['S_new']:.1f})")
        print(f"    Market failure: {res['market_failure']},  "
              f"default mass: {res['default_mass']:.2f},  "
              f"wealth loss: {res['total_wealth_loss']:.2f}")
        for a in agents:
            ar = res["agent_results"][a.name]
            print(f"      {a.name}: W_before={ar['W_before']:.2f} -> "
                  f"W_after={ar['W_after']:.2f}, "
                  f"violated={ar['violated']}, default={ar['default']}")

    plot_systemic_risk(econ, f"(alpha={alpha}, gamma={gamma})")

    # ============================
    # Part 7: Systemic Risk Comparison  (Theorem 20)
    # ============================
    print("\n--- Part 7: Systemic Risk Comparison (Theorem 20) ---")
    configs = {
        r"$\alpha$=1, $\gamma$=0.5": (1.0, 0.5),
        r"$\alpha$=5, $\gamma$=0.5": (5.0, 0.5),
        r"$\alpha$=10, $\gamma$=0.5": (10.0, 0.5),
        r"$\alpha$=2, $\gamma$=0.2": (2.0, 0.2),
        r"$\alpha$=2, $\gamma$=0.8": (2.0, 0.8),
    }
    econs = {}
    for label, (a_val, g_val) in configs.items():
        lcp_i = LiquidityCost(alpha=a_val)
        econ_i = OnePeriodEconomy(agents, lcp_i, g_val, S_u, S_d, N)
        econ_i.solve_equilibrium(verbose=False)
        econs[label] = econ_i
        print(f"  {label:30s}  S0={econ_i.S0:.2f}")

    plot_systemic_risk_comparison(econs)

    print("\n" + "=" * 72)
    print(" All figures saved (fig1-fig5).  Simulation complete.")
    print("=" * 72)


if __name__ == "__main__":
    main()
