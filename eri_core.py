import numpy as np
from numpy.linalg import inv, det
from scipy.linalg import cholesky
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# 1. Default Parameters (BTC 5-min)
# ─────────────────────────────────────────────────────────────

DEFAULT_PARAMS = {
    "theta_E_pct":  0.10,
    "Theta_H":      12.0,
    "Gamma":        0.50,
    "Theta_Z":      0.30,
    "omega_G":      0.50,
    "omega_sigma":  0.30,
    "omega_A":      0.20,
    "c0_ticks":     2,
    "tick_size":    0.50,
    "position_size":1.0,
    "rs_w":         12,
    "alpha_ukf":    1e-3,
    "beta_ukf":     2.0,
    "kappa_ukf":    0.0,
    "V_bar":        2.25e-6,
    "sigma_e2_ratio":0.10,
    "sigma_obs":    0.20,
    "rho_1":        -0.20,
    "rho_0":        +0.30,
    "a_bar":        0.10,
    "xi_bar":       0.15,
    "b_bar":        -6.50,
    "beta_pnl":     1.0,
    "q01":          0.005,
    "q10":          0.005,
    "alpha_ewma_moment": 0.0005,
    "r":            0.0,
    "dt":           5.0 / (252 * 390),
    "eta_max":      3.0,
    "cusum_tau_multiplier": 2.0,
    "ridge_lambda": 1e-4,
    "eps_g":        1e-8,
}

def build_regime_params(p):
    dt = p["dt"]
    V_bar = p["V_bar"]
    beta = p["beta_pnl"]
    s = {1: +1.0, 0: -1.0}
    params = {}
    for z in [0, 1]:
        sz = s[z]
        kappa_z = (np.log(2) / p["Theta_H"]) * np.exp(-sz * p["Theta_Z"])
        alpha_z = p["theta_E_pct"] * np.sqrt(V_bar * dt) / beta * sz
        a_z = p["a_bar"] * np.exp(-sz * p["Theta_Z"])
        xi_z = p["xi_bar"] * np.exp(-sz * p["Theta_Z"])
        b_z = p["b_bar"] + sz * p["Theta_Z"]
        rho_z = p["rho_1"] if z == 1 else p["rho_0"]
        params[z] = {
            "kappa": kappa_z,
            "alpha_eq": alpha_z,
            "a": a_z,
            "xi": xi_z,
            "b": b_z,
            "rho": rho_z,
        }
    return params

# ─────────────────────────────────────────────────────────────
# 2. Rogers-Satchell EWMA Volatility Estimator
# ─────────────────────────────────────────────────────────────

def rogers_satchell(O, H, L, C):
    lhc = np.log(H / C)
    lho = np.log(H / O)
    llc = np.log(L / C)
    llo = np.log(L / O)
    rs = lhc * lho + llc * llo
    return np.maximum(rs, 0.0)

class RSEWMAEstimator:
    def __init__(self, w=12, dt=None):
        self.lam = 1.0 - 2.0 / (w + 1)
        self.dt = dt
        self.iv_ewma = None

    def update(self, O, H, L, C):
        rs = rogers_satchell(O, H, L, C)
        if self.iv_ewma is None:
            self.iv_ewma = rs
        else:
            self.iv_ewma = (1 - self.lam) * rs + self.lam * self.iv_ewma
        sigma_hat = np.sqrt(max(self.iv_ewma, 1e-12) / self.dt)
        return sigma_hat, self.iv_ewma

    def reset(self, init_iv=None):
        self.iv_ewma = init_iv

# ─────────────────────────────────────────────────────────────
# 3. Unscented Kalman Filter (per regime) - NUMERICALLY STABLE
# ─────────────────────────────────────────────────────────────

class UKF:
    def __init__(self, regime, regime_params, p):
        self.z = regime
        self.rp = regime_params[regime]
        self.p = p
        self.dt = p["dt"]
        self.beta = p["beta_pnl"]
        self.sigma_e2 = p["V_bar"] * p["sigma_e2_ratio"]
        self.sigma_obs2 = p["sigma_obs"] ** 2
        # Lower bound for V = exp(Y) to avoid singular Q
        self.V_min = self.sigma_e2   # variance cannot be smaller than observation noise

        alpha_ukf = p["alpha_ukf"]
        beta_ukf = p["beta_ukf"]
        kappa_ukf = p["kappa_ukf"]
        n_dim = 2
        lam = alpha_ukf**2 * (n_dim + kappa_ukf) - n_dim
        self.lam = lam
        self.n = n_dim

        Wm = np.zeros(2 * n_dim + 1)
        Wc = np.zeros(2 * n_dim + 1)
        Wm[0] = lam / (n_dim + lam)
        Wc[0] = lam / (n_dim + lam) + (1 - alpha_ukf**2 + beta_ukf)
        for i in range(1, 2 * n_dim + 1):
            Wm[i] = 1.0 / (2 * (n_dim + lam))
            Wc[i] = 1.0 / (2 * (n_dim + lam))
        self.Wm = Wm
        self.Wc = Wc

        b_z = self.rp["b"]
        alpha_eq = self.rp["alpha_eq"]
        self.x_hat = np.array([alpha_eq, b_z])
        self.P = np.diag([self.sigma_e2 * 10, 0.5])

    def _sigma_points(self, x, P):
        n = self.n
        lam = self.lam
        # Ensure P is positive definite
        P_reg = P + 1e-10 * np.eye(n)
        try:
            L = cholesky((n + lam) * P_reg, lower=True)
        except Exception:
            # fallback: diagonal approximation (should never happen with regularization)
            L = np.diag(np.sqrt(np.diag((n + lam) * P_reg) + 1e-12))
        sigmas = np.zeros((2 * n + 1, n))
        sigmas[0] = x
        for i in range(n):
            sigmas[i + 1] = x + L[:, i]
            sigmas[n + i + 1] = x - L[:, i]
        return sigmas

    def _f(self, x):
        X, Y = x
        rp = self.rp
        dt = self.dt
        X_new = X + rp["kappa"] * (rp["alpha_eq"] - X) * dt
        Y_new = Y + rp["a"] * (rp["b"] - Y) * dt
        return np.array([X_new, Y_new])

    def _Q(self, Y_prev):
        # Lower bound for V to keep Q positive definite
        V_prev = max(np.exp(np.clip(Y_prev, -20, 20)), self.V_min)
        rp = self.rp
        dt = self.dt
        xi = rp["xi"]
        rho = rp["rho"]
        Q = dt * np.array([
            [V_prev,              rho * xi * np.sqrt(V_prev)],
            [rho * xi * np.sqrt(V_prev), xi**2]
        ])
        # Add tiny diagonal regularization to ensure positive definiteness
        Q += 1e-12 * np.eye(2)
        return Q

    def _h(self, x, q):
        X, Y = x
        return np.array([q * self.beta * X * self.dt, Y])

    def _R(self):
        return np.diag([self.sigma_e2 * self.dt, self.sigma_obs2])

    def update(self, obs, q):
        Y_prev = self.x_hat[1]
        Q = self._Q(Y_prev)
        R = self._R()

        sigmas = self._sigma_points(self.x_hat, self.P)

        # Prediction
        sigmas_f = np.array([self._f(s) for s in sigmas])
        x_pred = np.dot(self.Wm, sigmas_f)
        P_pred = Q.copy()
        for i in range(len(self.Wm)):
            d = sigmas_f[i] - x_pred
            P_pred += self.Wc[i] * np.outer(d, d)
        P_pred = 0.5 * (P_pred + P_pred.T) + 1e-10 * np.eye(2)

        # Observation using prior sigma points
        sigmas_h = np.array([self._h(sigmas[i], q) for i in range(len(sigmas))])
        o_pred = np.dot(self.Wm, sigmas_h)
        Poo = R.copy()
        Pxo = np.zeros((2, 2))
        for i in range(len(self.Wm)):
            do = sigmas_h[i] - o_pred
            dx = sigmas_f[i] - x_pred
            Poo += self.Wc[i] * np.outer(do, do)
            Pxo += self.Wc[i] * np.outer(dx, do)
        Poo = 0.5 * (Poo + Poo.T) + 1e-10 * np.eye(2)

        # Compute Kalman gain
        try:
            Poo_inv = inv(Poo)
        except Exception:
            Poo_inv = np.eye(2) / 1e-6
        K = Pxo @ Poo_inv
        innov = np.array(obs) - o_pred
        self.x_hat = x_pred + K @ innov
        self.P = P_pred - K @ Poo @ K.T
        self.P = 0.5 * (self.P + self.P.T) + 1e-10 * np.eye(2)

        # Log-likelihood
        try:
            sign, logdet = np.linalg.slogdet(Poo)
            log_lik = -0.5 * (logdet + innov @ Poo_inv @ innov + 2 * np.log(2 * np.pi))
        except Exception:
            log_lik = -1e6

        return self.x_hat.copy(), self.P.copy(), float(log_lik)

    def copy_state(self):
        return self.x_hat.copy(), self.P.copy()

    def set_state(self, x_hat, P):
        self.x_hat = x_hat.copy()
        self.P = P.copy()

# ─────────────────────────────────────────────────────────────
# 4. Hamilton Filter
# ─────────────────────────────────────────────────────────────

class HamiltonFilter:
    def __init__(self, p, regime_params):
        self.p = p
        self.q01 = p["q01"]
        self.q10 = p["q10"]
        self.dt = p["dt"]
        pi1 = self.q01 / (self.q01 + self.q10)
        self.pi = np.array([1.0 - pi1, pi1])

    def transition_matrix(self):
        q01, q10, dt = self.q01, self.q10, self.dt
        P = np.array([
            [1 - q01 * dt, q01 * dt],
            [q10 * dt,     1 - q10 * dt]
        ])
        return P

    def update(self, log_liks):
        P = self.transition_matrix()
        pi_pred = P.T @ self.pi
        liks = np.exp(np.clip(log_liks - np.max(log_liks), -500, 0))
        joint = liks * pi_pred
        total = joint.sum()
        if total < 1e-300:
            self.pi = pi_pred
        else:
            self.pi = joint / total
        self.pi = np.clip(self.pi, 1e-6, 1 - 1e-6)
        self.pi /= self.pi.sum()
        return self.pi.copy()

# ─────────────────────────────────────────────────────────────
# 5. Online Moment Adaptation
# ─────────────────────────────────────────────────────────────

class VolMomentAdapter:
    def __init__(self, p):
        self.alpha = p["alpha_ewma_moment"]
        b_bar = p["b_bar"]
        self.mu = {0: b_bar - p["Theta_Z"], 1: b_bar + p["Theta_Z"]}
        self.var = {0: 0.04, 1: 0.04}

    def update(self, log_sigma, pi1, drift_triggered=False):
        if drift_triggered:
            return
        pi0 = 1.0 - pi1
        alpha = self.alpha
        for z, wt in zip([0, 1], [pi0, pi1]):
            eff = alpha * wt
            diff = log_sigma - self.mu[z]
            self.mu[z] = (1 - eff) * self.mu[z] + eff * log_sigma
            self.var[z] = (1 - eff) * self.var[z] + eff * diff**2

    def get_std(self, z):
        return max(np.sqrt(self.var[z]), 0.10)

    def get_mu(self, z):
        return self.mu[z]

# ─────────────────────────────────────────────────────────────
# 6. CUSUM Drift Monitor
# ─────────────────────────────────────────────────────────────

class CUSUMMonitor:
    def __init__(self, tau=None, tau_multiplier=2.0):
        self.history = []
        self.tau = tau
        self.tau_multiplier = tau_multiplier
        self.cusum = 0.0
        self.warning = False
        self.halt = False

    def update(self, log_lik):
        self.history.append(log_lik)
        n = len(self.history)
        l50 = np.mean(self.history[max(0, n - 50):])
        l500 = np.mean(self.history[max(0, n - 500):])
        self.cusum = l50 - l500

        if self.tau is not None:
            self.warning = self.cusum < -self.tau
            self.halt = self.cusum < -2 * self.tau
        return self.cusum

    def calibrate_tau(self, cusum_train_history):
        self.tau = self.tau_multiplier * np.std(cusum_train_history)

    def get_state(self):
        return self.cusum, self.warning, self.halt

# ─────────────────────────────────────────────────────────────
# 7. Basis Functions
# ─────────────────────────────────────────────────────────────

def compute_basis(X_hat, Y_hat, pi1, g_n, z_sigma, a_star, eta_max=3.0):
    V_hat = np.exp(np.clip(Y_hat, -20, 20))
    eta_bar = np.clip(X_hat / np.sqrt(max(V_hat, 1e-12)), -eta_max, eta_max)
    phi = np.array([
        1.0,
        eta_bar,
        eta_bar**2,
        g_n,
        g_n**2,
        z_sigma,
        z_sigma**2,
        a_star,
        pi1,
        eta_bar * g_n,
        g_n * z_sigma,
        eta_bar * pi1,
    ])
    return phi

# ─────────────────────────────────────────────────────────────
# 8. ERI Live Pipeline
# ─────────────────────────────────────────────────────────────

class ERIState:
    def __init__(self):
        self.Pi = 0.0
        self.M = 0.0
        self.G = 0.0
        self.A = 0.0
        self.entry_close = None
        self.q = 0
        self.open = False

    def open_trade(self, close_price, q):
        self.entry_close = close_price
        self.q = q
        self.Pi = 0.0
        self.M = 0.0
        self.G = 0.0
        self.A = 0.0
        self.open = True

    def close_trade(self):
        self.open = False
        self.q = 0

    def update(self, O, H, L, C, C_prev, dt):
        if not self.open:
            return
        q = self.q
        self.Pi += q * (C - C_prev)
        self.A += dt
        if q == 1:
            intrabar_peak = self.Pi - q * (C - C_prev) + q * (H - C_prev)
        else:
            intrabar_peak = self.Pi - q * (C - C_prev) + q * (C_prev - L)
        self.M = max(self.M, intrabar_peak)
        self.G = max(self.M - self.Pi, 0.0)

class ERIEngine:
    def __init__(self, params=None):
        self.p = params or DEFAULT_PARAMS.copy()
        self.rp = build_regime_params(self.p)

        self.rs_est = RSEWMAEstimator(w=self.p["rs_w"], dt=self.p["dt"])
        self.ukf = {0: UKF(0, self.rp, self.p), 1: UKF(1, self.rp, self.p)}
        self.hamilton = HamiltonFilter(self.p, self.rp)
        self.vol_adapt = VolMomentAdapter(self.p)
        self.cusum = CUSUMMonitor(tau_multiplier=self.p["cusum_tau_multiplier"])

        self.betas = None
        self.bar_idx = 0

    def reset(self):
        self.rs_est.reset()
        self.ukf = {0: UKF(0, self.rp, self.p), 1: UKF(1, self.rp, self.p)}
        self.hamilton = HamiltonFilter(self.p, self.rp)
        self.vol_adapt = VolMomentAdapter(self.p)
        self.cusum = CUSUMMonitor(tau_multiplier=self.p["cusum_tau_multiplier"])
        self.bar_idx = 0

    def load_betas(self, betas):
        self.betas = betas


    def _get_betas(self, n):
        if self.betas is None:
            raise ValueError("Betas not loaded. Call load_betas() first.")
        if n in self.betas:
            return self.betas[n]
        keys = sorted(self.betas.keys())
        idx = np.searchsorted(keys, n, side="right") - 1
        idx = max(0, min(idx, len(keys) - 1))
        return self.betas[keys[idx]]

    def step(self, O, H, L, C, C_prev, trade_state: ERIState, q=None):
        dt = self.p["dt"]
        eps = self.p["eps_g"]
        n = self.bar_idx
        self.bar_idx += 1

        q_eff = q if q is not None else trade_state.q

        # Volatility
        sigma_hat, _ = self.rs_est.update(O, H, L, C)
        log_sigma = np.log(max(sigma_hat, 1e-12))

        # Update trade state
        if trade_state.open:
            trade_state.update(O, H, L, C, C_prev, dt)

        Pi = trade_state.Pi
        M = trade_state.M
        G = trade_state.G
        A = trade_state.A
        g_n = G / (M + eps) if M > eps else 0.0
        g_n = np.clip(g_n, 0.0, 1.0)

        # Observations
        delta_Pi_obs = q_eff * (C - C_prev)
        obs = [delta_Pi_obs, log_sigma]

        # UKF + Hamilton
        log_liks = np.zeros(2)
        x_hats = {}
        for z in [0, 1]:
            x_hat_z, P_z, ll_z = self.ukf[z].update(obs, q_eff)
            x_hats[z] = x_hat_z
            log_liks[z] = ll_z

        pi = self.hamilton.update(log_liks)
        pi1 = float(pi[1])

        X_hat = sum(pi[z] * x_hats[z][0] for z in [0, 1])
        Y_hat = sum(pi[z] * x_hats[z][1] for z in [0, 1])

        log_lik_combined = float(np.log(
            sum(np.exp(np.clip(log_liks[z] - np.max(log_liks), -500, 0)) * pi[z]
                for z in [0, 1])
        ) + np.max(log_liks))

        cusum_val = self.cusum.update(log_lik_combined)
        _, warning, halt = self.cusum.get_state()

        regime_est = 1 if pi1 > 0.5 else 0

        if not halt:
            self.vol_adapt.update(log_sigma, pi1, drift_triggered=warning)
        mu_z = self.vol_adapt.get_mu(regime_est)
        std_z = self.vol_adapt.get_std(regime_est)
        z_sigma = (log_sigma - mu_z) / std_z

        kappa_z = self.rp[regime_est]["kappa"]
        a_star = kappa_z * A

        wG, wS, wA = self.p["omega_G"], self.p["omega_sigma"], self.p["omega_A"]
        R_n = wG * g_n + wS * z_sigma + wA * a_star

        c0 = self.p["c0_ticks"] * self.p["tick_size"] * self.p["position_size"]
        Gamma = self.p["Gamma"]
        Lambda_n = Pi - c0 - Gamma * R_n

        phi = compute_basis(X_hat, Y_hat, pi1, g_n, z_sigma, a_star, self.p["eta_max"])

        betas = self._get_betas(n)
        r = self.p["r"]
        C_n = np.exp(-r * dt) * float(np.dot(betas, phi))

        ERI_n = C_n - Lambda_n

        # Pure exit condition: ERI <= 0
        exit_signal = (ERI_n <= 0.0) and trade_state.open

        return {
            "bar": n,
            "sigma_hat": sigma_hat,
            "log_sigma": log_sigma,
            "X_hat": X_hat,
            "Y_hat": Y_hat,
            "V_hat": np.exp(np.clip(Y_hat, -20, 20)),
            "pi1": pi1,
            "regime_est": regime_est,
            "log_lik": log_lik_combined,
            "cusum": cusum_val,
            "warning": warning,
            "halt": halt,
            "Pi": Pi,
            "M": M,
            "G": G,
            "A": A,
            "g_n": g_n,
            "z_sigma": z_sigma,
            "a_star": a_star,
            "R_n": R_n,
            "Lambda_n": Lambda_n,
            "phi": phi,
            "C_n": C_n,
            "ERI_n": ERI_n,
            "exit_signal": exit_signal,
        }

# ─────────────────────────────────────────────────────────────
# 9. Longstaff-Schwartz Training (FIXED: use all paths, not only Lambda>0)
# ─────────────────────────────────────────────────────────────

def train_ls_coefficients(p=None, N_paths=2000, T_bars=3000,
                           K_substeps=20, seed=42, verbose=True,
                           symmetric_q=True):
    from sklearn.linear_model import Ridge

    if p is None:
        p = DEFAULT_PARAMS.copy()
    rp = build_regime_params(p)

    np.random.seed(seed)
    dt = p["dt"]
    r = p["r"]
    eps = p["eps_g"]
    sigma_e = np.sqrt(p["V_bar"] * p["sigma_e2_ratio"])
    sigma_obs = p["sigma_obs"]
    beta_pnl = p["beta_pnl"]

    if verbose:
        print(f"[ERI Training] Simulating {N_paths} paths x {T_bars} bars x {K_substeps} substeps...")
        if symmetric_q:
            print("   Using symmetric q = ±1 (both long and short)")

    all_phi = np.zeros((T_bars, N_paths, 12))
    all_Lambda = np.zeros((T_bars, N_paths))

    for i in range(N_paths):
        if symmetric_q:
            q = 1 if np.random.rand() < 0.5 else -1
        else:
            q = 1

        pi1_stat = p["q01"] / (p["q01"] + p["q10"])
        Z = 1 if np.random.rand() < pi1_stat else 0
        X = rp[Z]["alpha_eq"] + np.random.randn() * sigma_e * 10
        Y = rp[Z]["b"] + np.random.randn() * 0.5

        Pi = 0.0
        M = 0.0
        A = 0.0
        S_entry = 100.0
        S_prev = S_entry

        ukf_path = {0: UKF(0, rp, p), 1: UKF(1, rp, p)}
        ham_path = HamiltonFilter(p, rp)
        vol_adapt = VolMomentAdapter(p)
        rs_est_path = RSEWMAEstimator(w=p["rs_w"], dt=dt)

        for n in range(T_bars):
            # Simulate intrabar
            delta_t_sub = dt / K_substeps
            mu_price = beta_pnl * X
            sigma_price = np.sqrt(np.exp(np.clip(Y, -20, 20)))

            S_k = S_prev
            highs = [S_k]; lows = [S_k]
            for _ in range(K_substeps):
                dS = mu_price * delta_t_sub + sigma_price * np.sqrt(delta_t_sub) * np.random.randn()
                S_k += dS
                highs.append(S_k); lows.append(S_k)

            O_n = S_prev
            H_n = max(highs)
            L_n = min(lows)
            C_n = S_k
            C_prev = S_prev

            # Update X, Y, Z
            rp_z = rp[Z]
            eps_X = np.random.randn()
            eps_Y = np.random.randn()
            rho = rp_z["rho"]
            eps_Y_corr = rho * eps_X + np.sqrt(max(1 - rho**2, 0)) * eps_Y

            X_new = X + rp_z["kappa"] * (rp_z["alpha_eq"] - X) * dt + np.sqrt(np.exp(np.clip(Y, -20, 20)) * dt) * eps_X
            Y_new = Y + rp_z["a"] * (rp_z["b"] - Y) * dt + rp_z["xi"] * np.sqrt(dt) * eps_Y_corr

            q01, q10 = p["q01"], p["q10"]
            if Z == 0:
                Z = 1 if np.random.rand() < q01 * dt else 0
            else:
                Z = 0 if np.random.rand() < q10 * dt else 1

            # Update PnL
            Pi += q * (C_n - C_prev)
            A += dt
            if q == 1:
                intrabar_peak = Pi - q * (C_n - C_prev) + q * (H_n - C_prev)
            else:
                intrabar_peak = Pi - q * (C_n - C_prev) + q * (C_prev - L_n)
            M = max(M, intrabar_peak)
            G = max(M - Pi, 0.0)
            g_n = G / (M + eps) if M > eps else 0.0
            g_n = np.clip(g_n, 0.0, 1.0)

            # Observations
            sigma_hat_true, _ = rs_est_path.update(O_n, H_n, L_n, C_n)
            e_sigma = np.random.randn() * sigma_obs
            log_sigma_obs = np.log(max(sigma_hat_true, 1e-12)) + e_sigma
            e_pi = np.random.randn() * sigma_e * np.sqrt(dt)
            delta_pi_obs = q * (C_n - C_prev) + e_pi

            # UKF + Hamilton
            obs = [delta_pi_obs, log_sigma_obs]
            log_liks_path = np.zeros(2)
            x_hats_path = {}
            for z in [0, 1]:
                xh, _, ll = ukf_path[z].update(obs, q)
                x_hats_path[z] = xh
                log_liks_path[z] = ll
            pi_path = ham_path.update(log_liks_path)
            pi1_path = float(pi_path[1])

            X_hat_p = sum(pi_path[z] * x_hats_path[z][0] for z in [0, 1])
            Y_hat_p = sum(pi_path[z] * x_hats_path[z][1] for z in [0, 1])

            vol_adapt.update(log_sigma_obs, pi1_path)
            reg_est = 1 if pi1_path > 0.5 else 0
            mu_z = vol_adapt.get_mu(reg_est)
            std_z = vol_adapt.get_std(reg_est)
            z_sigma = (log_sigma_obs - mu_z) / std_z

            kappa_z = rp[reg_est]["kappa"]
            a_star = kappa_z * A

            wG, wS, wA = p["omega_G"], p["omega_sigma"], p["omega_A"]
            R_n = wG * g_n + wS * z_sigma + wA * a_star
            c0 = p["c0_ticks"] * p["tick_size"] * p["position_size"]
            Lambda_n = Pi - c0 - p["Gamma"] * R_n

            phi = compute_basis(X_hat_p, Y_hat_p, pi1_path, g_n, z_sigma, a_star, p["eta_max"])

            all_phi[n, i] = phi
            all_Lambda[n, i] = Lambda_n

            X, Y = X_new, Y_new
            S_prev = C_n

    if verbose:
        print("[ERI Training] Running backward induction...")

    betas = {}
    Y_vals = all_Lambda[T_bars - 1].copy()

    for n in range(T_bars - 2, -1, -1):
        Lambda_n = all_Lambda[n]
        # FIX: Use all paths (not only Lambda_n > 0)
        # We still skip if number of paths is too small, but now it's all paths
        if N_paths < 20:
            betas[n] = np.zeros(12)
            Y_vals = np.maximum(Lambda_n, 0.0)
            continue

        phi_n = all_phi[n]          # shape (N_paths, 12)
        y_n = Y_vals                # shape (N_paths,)

        ridge = Ridge(alpha=p["ridge_lambda"], fit_intercept=False)
        ridge.fit(phi_n, y_n)
        beta_n = ridge.coef_

        C_hat = np.exp(-r * dt) * (all_phi[n] @ beta_n)
        Y_vals = np.maximum(Lambda_n, C_hat)
        betas[n] = beta_n

    if verbose:
        print("[ERI Training] Done.")
    return betas

# ─────────────────────────────────────────────────────────────
# 10. Convenience function (no deadzone)
# ─────────────────────────────────────────────────────────────

def compute_eri_series(df, betas, p=None, q=1, entry_bar=0):
    import pandas as pd
    if p is None:
        p = DEFAULT_PARAMS.copy()
    engine = ERIEngine(p)
    engine.reset()
    engine.load_betas(betas)

    trade = ERIState()
    records = []

    closes = df["close"].values
    highs = df["high"].values
    lows = df["low"].values
    opens = df["open"].values

    for n in range(1, len(df)):
        O, H, L, C = opens[n], highs[n], lows[n], closes[n]
        C_prev = closes[n - 1]

        if n == entry_bar:
            trade.open_trade(C_prev, q)

        result = engine.step(O, H, L, C, C_prev, trade, q=q)
        result["timestamp"] = df.index[n] if hasattr(df.index, "__getitem__") else n
        result["close"] = C
        records.append(result)

    results_df = pd.DataFrame(records)
    if "timestamp" in results_df.columns:
        results_df.set_index("timestamp", inplace=True)
    return results_df

if __name__ == "__main__":
    print("ERI Core v3.6 (Pure, no deadzone, fixed UKF, fixed training) loaded.")