"""Validation INDÉPENDANTE d'un équilibre de Nash (ne dépend pas de l'optimiseur)."""
import numpy as np

def regrets(A, B, x, y):
    """r1 = max_i (Ay)_i - x'Ay ;  r2 = max_j (B'x)_j - x'By  (toujours >= 0)."""
    r1 = np.max(A @ y) - x @ A @ y
    r2 = np.max(B.T @ x) - x @ B @ y
    return r1, r2

def check_nash(A, B, x, y, eps=1e-6, tau=1e-6):
    """Retourne un dict de vérifications. is_nash = ε-équilibre de Nash."""
    r1, r2 = regrets(A, B, x, y)
    simplex_err = max(abs(x.sum() - 1), abs(y.sum() - 1))
    nonneg = min(x.min(), y.min())
    S1, S2 = np.where(x > tau)[0], np.where(y > tau)[0]
    # indifférence sur le support (écart max entre gains des stratégies utilisées)
    ind1 = np.ptp((A @ y)[S1]) if len(S1) > 1 else 0.0
    ind2 = np.ptp((B.T @ x)[S2]) if len(S2) > 1 else 0.0
    ok = (max(r1, r2) <= eps) and (simplex_err <= 1e-8) and (nonneg >= -1e-8)
    return dict(r1=r1, r2=r2, simplex_err=simplex_err, min_prob=nonneg,
                support1=S1.tolist(), support2=S2.tolist(),
                indiff1=ind1, indiff2=ind2, is_nash=bool(ok))


def polish_support(A, B, x, y, tau=1e-6):
    """POST-TRAITEMENT (hors SLSQP) : à partir du support numérique de (x, y),
    résout exactement les équations d'indifférence
        A[S1,S2] y_S2 = u1 · 1 ,  sum(y)=1      et      B[S1,S2]' x_S1 = u2 · 1 ,  sum(x)=1
    par moindres carrés. Si le résultat est un point du simplexe, on le renvoie ;
    sinon on renvoie (x, y) inchangés. Le résultat doit TOUJOURS être revalidé par les regrets."""
    n1, n2 = (x > tau).sum(), (y > tau).sum()
    S1, S2 = np.where(x > tau)[0], np.where(y > tau)[0]
    M1 = np.zeros((n1 + 1, n2 + 1)); M1[:n1, :n2] = A[np.ix_(S1, S2)]; M1[:n1, -1] = -1; M1[-1, :n2] = 1
    M2 = np.zeros((n2 + 1, n1 + 1)); M2[:n2, :n1] = B[np.ix_(S1, S2)].T; M2[:n2, -1] = -1; M2[-1, :n1] = 1
    r1 = np.zeros(n1 + 1); r1[-1] = 1
    r2 = np.zeros(n2 + 1); r2[-1] = 1
    ys = np.linalg.lstsq(M1, r1, rcond=None)[0][:n2]
    xs = np.linalg.lstsq(M2, r2, rcond=None)[0][:n1]
    if ys.min() < -1e-12 or xs.min() < -1e-12:
        return x, y
    x2, y2 = np.zeros_like(x), np.zeros_like(y)
    x2[S1], y2[S2] = np.clip(xs, 0, None), np.clip(ys, 0, None)
    return x2 / x2.sum(), y2 / y2.sum()