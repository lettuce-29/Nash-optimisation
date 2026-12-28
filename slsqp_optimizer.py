"""Résolution de F3 avec scipy.optimize.minimize(method='SLSQP')."""
import numpy as np
from scipy.optimize import minimize
from objective_function import f3, grad_f3, f2p, grad_f2p

def solve_nash(A, B, x0=None, y0=None, ftol=1e-12, maxiter=500, formulation="F3", callback=None):
    """callback(xk) est appelé à chaque itération (utile pour tracer la convergence)."""
    if formulation == "F2p":
        return _solve_f2p(A, B, x0, y0, ftol, maxiter, callback)
    m, n = A.shape
    x0 = np.full(m, 1 / m) if x0 is None else np.asarray(x0, float)
    y0 = np.full(n, 1 / n) if y0 is None else np.asarray(y0, float)
    # p0, q0 faisables : p0 >= max_i (Ay0)_i, q0 >= max_j (B'x0)_j
    z0 = np.concatenate([x0, y0, [np.max(A @ y0), np.max(B.T @ x0)]])

    N = m + n + 2
    # Contraintes d'égalité : sum(x)=1, sum(y)=1 (jacobiennes constantes)
    Jeq = np.zeros((2, N)); Jeq[0, :m] = 1; Jeq[1, m:m + n] = 1
    eq = {"type": "eq", "fun": lambda z: Jeq @ z - 1.0, "jac": lambda z: Jeq}
    # Contraintes d'inégalité (>= 0) : p - Ay >= 0 ; q - B'x >= 0
    Jin = np.zeros((m + n, N))
    Jin[:m, m:m + n] = -A;  Jin[:m, m + n] = 1
    Jin[m:, :m] = -B.T;     Jin[m:, m + n + 1] = 1
    def g(z):
        x, y, p, q = z[:m], z[m:m + n], z[m + n], z[m + n + 1]
        return np.concatenate([p - A @ y, q - B.T @ x])
    ineq = {"type": "ineq", "fun": g, "jac": lambda z: Jin}
    # Bornes : probabilités dans [0,1], p et q dans la plage des gains
    bounds = [(0, 1)] * (m + n) + [(A.min(), A.max()), (B.min(), B.max())]

    res = minimize(f3, z0, args=(A, B), jac=grad_f3, method="SLSQP",
                   bounds=bounds, constraints=[eq, ineq],
                   options={"ftol": ftol, "maxiter": maxiter}, callback=callback)
    return res, res.x[:m], res.x[m:m + n]


def _solve_f2p(A, B, x0, y0, ftol, maxiter, callback=None):
    """F2' : variables (x, y) ; contraintes = simplexes ; bornes [0,1]."""
    m, n = A.shape
    x0 = np.full(m, 1 / m) if x0 is None else np.asarray(x0, float)
    y0 = np.full(n, 1 / n) if y0 is None else np.asarray(y0, float)
    z0 = np.concatenate([x0, y0])
    Jeq = np.zeros((2, m + n)); Jeq[0, :m] = 1; Jeq[1, m:] = 1
    eq = {"type": "eq", "fun": lambda z: Jeq @ z - 1.0, "jac": lambda z: Jeq}
    res = minimize(f2p, z0, args=(A, B), jac=grad_f2p, method="SLSQP",
                   bounds=[(0, 1)] * (m + n), constraints=[eq],
                   options={"ftol": ftol, "maxiter": maxiter}, callback=callback)
    return res, res.x[:m], res.x[m:]


def normalize(x, y):
    """Ramène x, y dans le simplexe (supprime les -1e-17 dus aux arrondis)."""
    x, y = np.clip(x, 0, None), np.clip(y, 0, None)
    return x / x.sum(), y / y.sum()

def multistart(A, B, K=20, seed=0, formulation="F3", polish=False):
    """K départs aléatoires (Dirichlet) ; on garde le point de REGRET MINIMAL.
    Retourne (x, y, regret, liste des regrets de chaque départ)."""
    from equilibrium_validation import regrets, polish_support
    rng = np.random.default_rng(seed)
    m, n = A.shape
    best, allr = None, []
    for _ in range(K):
        x0, y0 = rng.dirichlet(np.ones(m)), rng.dirichlet(np.ones(n))
        res, x, y = solve_nash(A, B, x0, y0, formulation=formulation,
                               ftol=1e-12 if formulation == "F3" else 1e-18)
        x, y = normalize(x, y)
        r = max(regrets(A, B, x, y))
        if polish:
            x2, y2 = polish_support(A, B, x, y)
            r2 = max(regrets(A, B, x2, y2))
            if r2 < r:
                x, y, r = x2, y2, r2
        allr.append(r)
        if best is None or r < best[2]:
            best = (x, y, r)
    return best[0], best[1], best[2], allr


def biased(k, i):
    if k == 1: return np.ones(1)
    v = np.full(k, 0.1 / (k - 1)); v[i] = 0.9
    return v

def named_starts(m, n, seed=0):
    """Les 5 départs de référence, utilisés PAR main.py ET PAR visualization.py
    (donc les sorties texte et les images correspondent point par point)."""
    rng = np.random.default_rng(seed)
    return {
        "uniforme": (np.full(m, 1 / m), np.full(n, 1 / n)),
        "biais stratégie 1": (biased(m, 0), biased(n, 0)),
        "biais dernière stratégie": (biased(m, m - 1), biased(n, n - 1)),
        "aléatoire 1": (rng.dirichlet(np.ones(m)), rng.dirichlet(np.ones(n))),
        "aléatoire 2": (rng.dirichlet(np.ones(m)), rng.dirichlet(np.ones(n))),
    }