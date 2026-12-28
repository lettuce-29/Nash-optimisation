"""Jeux bimatriciels (A: gains joueur 1, B: gains joueur 2)."""
import numpy as np
a = np.array

GAMES = {
    # 2x2
    "coordination_2x2": (a([[4., 1.], [1., 3.]]), a([[3., 1.], [1., 4.]])),   # 2 purs + 1 mixte
    "matching_pennies": (a([[1., -1.], [-1., 1.]]), a([[-1., 1.], [1., -1.]])),  # mixte unique
    "dilemme_prisonnier": (a([[3., 0.], [5., 1.]]), a([[3., 5.], [0., 1.]])),   # pur unique
    # 3x3
    "pierre_feuille_ciseaux": (a([[0., -1., 1.], [1., 0., -1.], [-1., 1., 0.]]),
                               a([[0., 1., -1.], [-1., 0., 1.], [1., -1., 0.]])),  # mixte unique (1/3)
    "coordination_3x3": (np.diag([1., 2., 3.]), np.diag([1., 2., 3.])),          # 7 équilibres
    # rectangulaires
    "rect_2x3": (a([[3., 1., 0.], [0., 2., 4.]]), a([[2., 0., 1.], [1., 3., 0.]])),
    "rect_3x2": (a([[1., 0.], [0., 2.], [3., 1.]]), a([[2., 1.], [0., 3.], [1., 0.]])),
    # aucun équilibre PUR (mais un équilibre mixte existe toujours : théorème de Nash)
    "sans_pur_2x2": (a([[1., 0.], [0., 2.]]), a([[0., 3.], [1., 0.]])),   # mixte unique x=(1/4,3/4), y=(2/3,1/3)
    # stratégie dominée -> probabilité nulle à l'équilibre
    "dominee_3x2": (a([[4., 1.], [1., 3.], [0., 0.]]), a([[3., 1.], [1., 4.], [0., 0.]])),
}


def random_game(m, n, seed=0, zero_sum=False):
    """Jeu aléatoire m x n (gains uniformes dans [0,10]) — pour tester les grandes dimensions."""
    rng = np.random.default_rng(seed)
    A = rng.uniform(0, 10, (m, n))
    B = -A if zero_sum else rng.uniform(0, 10, (m, n))
    return A, B


# Jeu 5x5 aléatoire reproductible
_rng = np.random.default_rng(7)
GAMES["aleatoire_5x5"] = (_rng.integers(0, 10, (5, 5)).astype(float),
                          _rng.integers(0, 10, (5, 5)).astype(float))