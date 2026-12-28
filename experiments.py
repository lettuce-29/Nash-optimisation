"""Multi-départ : fréquence de succès, itérations, temps, équilibres distincts."""
import os, time, csv
import numpy as np
from games import GAMES, random_game
from slsqp_optimizer import solve_nash
from equilibrium_validation import check_nash
from terminal_ui import c, banner, section, table

def run(formulation, A, B, K=100, seed=0, eps=1e-5):
    rng = np.random.default_rng(seed)
    m, n = A.shape
    ok, its, times, eqs = 0, [], [], set()
    for _ in range(K):
        x0, y0 = rng.dirichlet(np.ones(m)), rng.dirichlet(np.ones(n))
        ftol = 1e-12 if formulation == "F3" else 1e-18
        t = time.perf_counter()
        res, x, y = solve_nash(A, B, x0, y0, ftol=ftol, formulation=formulation)
        times.append(time.perf_counter() - t); its.append(res.nit)
        x, y = np.clip(x, 0, None), np.clip(y, 0, None)
        x, y = x / x.sum(), y / y.sum()
        if check_nash(A, B, x, y, eps=eps)["is_nash"]:
            ok += 1
            eqs.add(tuple(np.round(np.concatenate([x, y]), 3) + 0.0))
    return ok / K, np.mean(its), 1000 * np.mean(times), eqs

def pct(sr):
    """Taux de succès coloré : vert = 100 %, jaune >= 80 %, rouge sinon."""
    return c(f"{sr:.0%}", "green" if sr >= 1 else "yellow" if sr >= .8 else "red", "bold")

def scaling(sizes=(5, 10, 20, 50, 100), K=20, zero_sum=False):
    """Grandes matrices : jeux aléatoires n x n. Succès / itérations / temps."""
    banner("Passage à l'échelle — jeux aléatoires n×n",
           f"{K} départs par taille · {'somme nulle' if zero_sum else 'somme générale'}")
    rows = []
    for n in sizes:
        A, B = random_game(n, n, seed=n, zero_sum=zero_sum)
        for form in ("F3", "F2p"):
            sr, it, ms, _ = run(form, A, B, K=K, seed=1)
            rows.append([f"{n}×{n}", form, pct(sr), f"{it:.1f}", f"{ms/1000:.2f}"])
    section("Résultats")
    table(["Taille", "Form.", "Succès", "Iter moy", "s / départ"], rows, ["<", "^", ">", ">", ">"])

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "scaling":
        scaling(zero_sum=(len(sys.argv) > 2 and sys.argv[2] == "zs")); sys.exit()
    banner("Expériences multi-départ — tous les jeux", "100 départs aléatoires par jeu et par formulation")
    rows, csv_rows = [], []
    for name, (A, B) in GAMES.items():
        for form in ("F3", "F2p"):
            sr, it, ms, eqs = run(form, A, B)
            rows.append([c(name, "bold") if form == "F3" else c(name, "gray"), form, pct(sr),
                         f"{it:.1f}", f"{ms:.2f}", len(eqs)])
            csv_rows.append([name, form, sr, it, ms, len(eqs)])
    section("Résultats")
    table(["Jeu", "Form.", "Succès", "Iter moy", "ms moy", "# éq."], rows, ["<", "^", ">", ">", ">", ">"])
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "multistart.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["jeu", "formulation", "succes", "it_moy", "ms_moy", "n_eq"]); w.writerows(csv_rows)
    print(c("\n  Résultats sauvegardés dans results/multistart.csv", "green"))