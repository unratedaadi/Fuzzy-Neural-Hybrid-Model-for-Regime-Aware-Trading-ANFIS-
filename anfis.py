"""
ANFIS - Adaptive Neuro-Fuzzy Inference System (Sugeno, 5-layer)
Implemented from scratch in NumPy with hybrid learning:
  - Forward pass: fix premise (Gaussian MF centres/sigmas), solve consequent
    (linear Sugeno parameters) by ridge least-squares.
  - Backward pass: gradient descent (Adam) on premise parameters.

Architecture (Jang 1993):
  Layer 1: Fuzzification  - Gaussian membership functions
  Layer 2: Rule firing    - product (AND)
  Layer 3: Normalisation  - normalised firing strengths
  Layer 4: Consequent     - linear (first-order Sugeno) functions
  Layer 5: Aggregation    - weighted sum -> single output in [-1, +1]
           -1 = Bear, 0 = Sideways, +1 = Bull
"""
import numpy as np
import itertools

class ANFIS:
    def __init__(self, n_inputs=3, n_mf=3, lr=0.02, ridge=1e-3, seed=42):
        self.n_inputs = n_inputs
        self.n_mf = n_mf
        self.n_rules = n_mf ** n_inputs
        self.lr = lr
        self.ridge = ridge
        rng = np.random.default_rng(seed)
        # Premise: centres equally spaced in [0,1], sigma = 0.18
        centres_1d = np.linspace(0.2, 0.8, n_mf)  # e.g. 0.2, 0.5, 0.8
        self.centres = np.tile(centres_1d, (n_inputs, 1)).astype(float)  # [n_inputs, n_mf]
        # small jitter so inputs are not perfectly symmetric
        self.centres += rng.normal(0, 0.02, size=self.centres.shape)
        self.centres = np.clip(self.centres, 0.05, 0.95)
        self.sigmas = np.full((n_inputs, n_mf), 0.18, dtype=float)
        # Rule mapping: each rule picks one MF per input
        self.rules = np.array(list(itertools.product(range(n_mf), repeat=n_inputs)))  # [n_rules, n_inputs]
        # Consequent: [n_rules, n_inputs+1]  (bias + weights)
        self.theta = np.zeros((self.n_rules, n_inputs + 1))
        # Adam state for premise
        self._adam = {
            'c_m': np.zeros_like(self.centres), 'c_v': np.zeros_like(self.centres),
            's_m': np.zeros_like(self.sigmas),  's_v': np.zeros_like(self.sigmas),
            't': 0
        }
        self.history_ = {'loss': [], 'rmse': []}

    # ---------- forward helpers ----------
    def _memberships(self, X):
        """X: [N, n_inputs] in [0,1] -> mu: [N, n_inputs, n_mf]"""
        N = X.shape[0]
        mu = np.empty((N, self.n_inputs, self.n_mf))
        for i in range(self.n_inputs):
            diff = X[:, i:i+1] - self.centres[i][None, :]          # [N, n_mf]
            mu[:, i, :] = np.exp(-(diff ** 2) / (2 * self.sigmas[i][None, :] ** 2))
        return np.clip(mu, 1e-8, 1.0)

    def _forward(self, X, mu=None):
        """Returns y_pred, cache dict for backward pass."""
        if mu is None:
            mu = self._memberships(X)
        N = X.shape[0]
        # Layer 2: rule firing strengths w [N, n_rules]
        w = np.ones((N, self.n_rules))
        for r in range(self.n_rules):
            for i in range(self.n_inputs):
                w[:, r] *= mu[:, i, self.rules[r, i]]
        w = np.clip(w, 1e-12, None)
        S = w.sum(axis=1, keepdims=True)                            # [N,1]
        w_bar = w / S                                               # Layer 3
        # Layer 4: consequent f [N, n_rules]
        X_aug = np.hstack([np.ones((N, 1)), X])                    # [N, n_inputs+1]
        f = X_aug @ self.theta.T                                    # [N, n_rules]
        # Layer 5
        y = np.sum(w_bar * f, axis=1)                               # [N]
        cache = {'mu': mu, 'w': w, 'S': S, 'w_bar': w_bar, 'f': f, 'X_aug': X_aug}
        return y, cache

    def _solve_consequent(self, X, y_true, cache):
        """Ridge least-squares for theta given fixed premise."""
        w_bar = cache['w_bar']                                      # [N, R]
        X_aug = cache['X_aug']                                      # [N, D]
        N, R = w_bar.shape
        D = X_aug.shape[1]
        # Design matrix Phi [N, R*D]: Phi[n, r*D:(r+1)*D] = w_bar[n,r] * X_aug[n]
        Phi = (w_bar[:, :, None] * X_aug[:, None, :]).reshape(N, R * D)
        # Ridge: (Phi^T Phi + lambda I) theta_flat = Phi^T y
        A = Phi.T @ Phi + self.ridge * np.eye(R * D)
        b = Phi.T @ y_true
        try:
            theta_flat = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            theta_flat = np.linalg.lstsq(A, b, rcond=None)[0]
        self.theta = theta_flat.reshape(R, D)

    def _backward_premise(self, X, y_true, y_pred, cache):
        """Gradient of MSE wrt centres & sigmas (analytic backprop)."""
        mu, w, S, w_bar, f = cache['mu'], cache['w'], cache['S'], cache['w_bar'], cache['f']
        N = X.shape[0]
        e = y_pred - y_true                                         # [N]
        dL_dy = e / N                                               # d(MSE)/dy  (MSE = mean(e^2)/? use mean sq)
        # dL/dw_bar
        dL_dwb = dL_dy[:, None] * f                                 # [N,R]
        # dL/dw via normalisation
        # dL/dw_k = (dL/dwb_k - sum_r dL/dwb_r * wb_r) / S
        weighted = np.sum(dL_dwb * w_bar, axis=1, keepdims=True)    # [N,1]
        dL_dw = (dL_dwb - weighted) / S                             # [N,R]
        # dL/dmu [N, n_inputs, n_mf]
        dL_dmu = np.zeros_like(mu)
        for r in range(self.n_rules):
            for i in range(self.n_inputs):
                m = self.rules[r, i]
                # dw_r/dmu_{r,i,m} = w_r / mu
                dL_dmu[:, i, m] += dL_dw[:, r] * w[:, r] / mu[:, i, m]
        # Gradients wrt centres / sigmas
        grad_c = np.zeros_like(self.centres)
        grad_s = np.zeros_like(self.sigmas)
        for i in range(self.n_inputs):
            diff = X[:, i:i+1] - self.centres[i][None, :]          # [N, n_mf]
            sig = self.sigmas[i][None, :]
            dmu_dc = mu[:, i, :] * diff / (sig ** 2)
            dmu_ds = mu[:, i, :] * (diff ** 2) / (sig ** 3)
            grad_c[i] = np.sum(dL_dmu[:, i, :] * dmu_dc, axis=0)
            grad_s[i] = np.sum(dL_dmu[:, i, :] * dmu_ds, axis=0)
        return grad_c, grad_s

    def _adam_update(self, grad_c, grad_s, beta1=0.9, beta2=0.999, eps=1e-8):
        st = self._adam
        st['t'] += 1
        t = st['t']
        for grad, m_key, v_key, param in [
            (grad_c, 'c_m', 'c_v', 'centres'),
            (grad_s, 's_m', 's_v', 'sigmas'),
        ]:
            st[m_key] = beta1 * st[m_key] + (1 - beta1) * grad
            st[v_key] = beta2 * st[v_key] + (1 - beta2) * (grad ** 2)
            m_hat = st[m_key] / (1 - beta1 ** t)
            v_hat = st[v_key] / (1 - beta2 ** t)
            update = self.lr * m_hat / (np.sqrt(v_hat) + eps)
            setattr(self, param, getattr(self, param) - update)
        self.centres = np.clip(self.centres, 0.02, 0.98)
        self.sigmas = np.clip(self.sigmas, 0.05, 0.60)

    # ---------- public API ----------
    def fit(self, X, y, epochs=60, verbose=True):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        for ep in range(epochs):
            # forward with current premise
            y_pred, cache = self._forward(X)
            # solve consequent exactly (hybrid learning)
            self._solve_consequent(X, y, cache)
            # re-forward with new consequent for loss + backward
            y_pred, cache = self._forward(X)
            loss = np.mean((y_pred - y) ** 2)
            rmse = np.sqrt(loss)
            self.history_['loss'].append(loss)
            self.history_['rmse'].append(rmse)
            # backward premise update
            gc, gs = self._backward_premise(X, y, y_pred, cache)
            self._adam_update(gc, gs)
            if verbose and (ep % 10 == 0 or ep == epochs - 1):
                print(f"  epoch {ep+1:3d}/{epochs}  RMSE={rmse:.4f}  loss={loss:.4f}")
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        y, _ = self._forward(X)
        return np.clip(y, -1.2, 1.2)

    def regime_labels(self, y_pred):
        """Map continuous output to discrete regime."""
        out = np.full_like(y_pred, 'Sideways', dtype=object)
        out[y_pred > 0.33] = 'Bull'
        out[y_pred < -0.33] = 'Bear'
        return out

    def position_sizing(self, y_pred):
        """
        Dynamic position sizing from regime score:
          Bear (-1) -> 0.0 (flat), Sideways (0) -> 0.5, Bull (+1) -> 1.0
        Continuous mapping, clipped to [0,1] (long-only).
        """
        return np.clip(0.5 + 0.5 * y_pred, 0.0, 1.0)
