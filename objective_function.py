"""Fonctions objectif. z = (x, y, p, q), avec x in R^m, y in R^n."""
import numpy as np

def split(z, m, n):
    return z[:m], z[m:m + n], z[m + n], z[m + n + 1]

def f3(z, A, B):
    """F3 (Mangasarian-Stone) : p + q - x'(A+B)y  = regret total à p,q minimaux."""
    m, n = A.shape
    x, y, p, q = split(z, m, n)
    return p + q - x @ (A + B) @ y

def grad_f3(z, A, B):
    m, n = A.shape
    x, y, p, q = split(z, m, n)
    S = A + B
    return np.concatenate([-(S @ y), -(S.T @ x), [1.0, 1.0]])


def f2p(z, A, B):
    """F2' : somme des carrés des parties positives des regrets par stratégie.
    z = (x, y) seulement."""
    m, n = A.shape
    x, y = z[:m], z[m:]
    h = np.maximum(0.0, A @ y - x @ A @ y)
    k = np.maximum(0.0, B.T @ x - x @ B @ y)
    return h @ h + k @ k

def grad_f2p(z, A, B):
    m, n = A.shape
    x, y = z[:m], z[m:]
    h = np.maximum(0.0, A @ y - x @ A @ y)
    k = np.maximum(0.0, B.T @ x - x @ B @ y)
    gx = -2 * h.sum() * (A @ y) + 2 * (B @ k - k.sum() * (B @ y))
    gy = 2 * (A.T @ h - h.sum() * (A.T @ x)) - 2 * k.sum() * (B.T @ x)
    return np.concatenate([gx, gy])
