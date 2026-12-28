"""Lance SLSQP sur UN jeu avec plusieurs initialisations.
Usage :  python main.py                      -> jeu par défaut, F3
         python main.py rect_2x3             -> un autre jeu
         python main.py rect_2x3 F2p         -> autre formulation
"""
import sys
import numpy as np
from games import GAMES
from slsqp_optimizer import solve_nash, named_starts
from equilibrium_validation import check_nash
from terminal_ui import c, banner, section, badge, vec1, bar, regret_color, table

GAME = "rect_3x2"      # jeu par défaut (si lancé sans argument, ex. bouton Run de VS Code)
FORMULATION = "F3"     # "F3" ou "F2p"

def show_game(A, B):
    """Affiche les deux matrices de gains côte à côte."""
    section("Matrices de gains")
    m, n = A.shape
    cols = ["", *[f"s{j+1}" for j in range(n)]]
    rows = [[c(f"s{i+1}", "bold", "cyan"), *[f"{c(f'{A[i,j]:g}', 'green')}, {c(f'{B[i,j]:g}', 'magenta')}" for j in range(n)]]
            for i in range(m)]
    table(cols, rows, ["<"] + [">"] * n)
    print("  " + c("gain J1", "green") + c(" , ", "gray") + c("gain J2", "magenta"))

def main(game, formulation):
    if game not in GAMES:
        sys.exit(c(f"Jeu inconnu : {game}. ", "red", "bold") + f"Choix : {', '.join(GAMES)}")
    A, B = GAMES[game]
    m, n = A.shape
    starts = named_starts(m, n)          # mêmes 5 départs que dans visualization.py
    banner(f"Équilibre de Nash par optimisation — {game} ({m}×{n})",
           f"Formulation {formulation} · solveur SLSQP · {len(starts)} initialisations")
    show_game(A, B)

    rows, details, n_ok = [], [], 0
    for name, (x0, y0) in starts.items():
        res, x, y = solve_nash(A, B, x0, y0, formulation=formulation,
                               ftol=1e-12 if formulation == "F3" else 1e-18)
        xn = np.clip(x, 0, None) / np.clip(x, 0, None).sum()
        yn = np.clip(y, 0, None) / np.clip(y, 0, None).sum()
        v = check_nash(A, B, xn, yn, eps=1e-5)
        n_ok += v["is_nash"]
        sup = f"{[i+1 for i in v['support1']]} / {[j+1 for j in v['support2']]}"
        rows.append([name, c("oui", "green") if res.success else c("non", "red"), res.nit,
                     f"{res.fun:.1e}", regret_color(v["r1"]), regret_color(v["r2"]), sup, badge(v["is_nash"])])
        details.append((name, x, y, res, v))

    section("Résumé des exécutions")
    table(["Départ", "Conv.", "Iter", "f*", "Regret J1", "Regret J2", "Supports J1 / J2", "Verdict"],
          rows, ["<", "^", ">", ">", ">", ">", "<", "^"])

    section("Détail des équilibres trouvés")
    for name, x, y, res, v in details:
        print(f"\n {c('●', 'cyan')} {c(name, 'bold')}  {badge(v['is_nash'])}")
        for who, p in (("J1", x), ("J2", y)):
            cells = [f"{c(f's{i+1}', 'cyan')} {vec1(t)} {bar(t, 10)}" for i, t in enumerate(np.clip(p, 0, 1))]
            print(f"    {c(who, 'bold')}  " + "   ".join(cells))
        if formulation == "F3":          # p et q sont les 2 dernières variables de z
            p, q = res.x[m + n], res.x[m + n + 1]
            print(f"    gains   xAy = {c(f'{x @ A @ y:.4f}', 'green')}   xBy = {c(f'{x @ B @ y:.4f}', 'magenta')}"
                  f"   {c(f'(p={p:.4f}, q={q:.4f})', 'gray')}")

    col = "green" if n_ok == len(starts) else "yellow" if n_ok else "red"
    print("\n" + c(f"  Bilan : {n_ok}/{len(starts)} départs convergent vers un ε-équilibre de Nash", col, "bold"))

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else GAME,
         sys.argv[2] if len(sys.argv) > 2 else FORMULATION)