"""Graphiques Matplotlib ADAPTÉS AU JEU choisi. Les images vont dans results/<jeu>/.

Usage :
  python visualization.py                         -> jeu par défaut (GAME ci-dessous)
  python visualization.py rect_2x3                -> les graphiques de ce jeu
  python visualization.py rect_2x3 F2p            -> bassins calculés avec F2'
  python visualization.py random:8x8              -> jeu aléatoire 8x8 (graine 0) ; random:8x8:3 = graine 3
  python visualization.py tous                    -> tous les jeux de games.py
  python visualization.py scaling                 -> comparaison de tailles n x n (jeux aléatoires)
"""
import os, sys, time, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")                         # enregistre en PNG, sans ouvrir de fenêtre
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from games import GAMES, random_game
from slsqp_optimizer import solve_nash, normalize, multistart, named_starts
from equilibrium_validation import regrets, check_nash
from terminal_ui import c, banner, section, table

GAME = "rect_3x2"                    # jeu par défaut si on lance sans argument (bouton Run)
FORMULATION = "F3"                           # formulation utilisée pour les bassins et la solution
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
EPS = 1e-5                                    # seuil ε-Nash
FORMS = ("F3", "F2p")

def _ftol(form): return 1e-12 if form == "F3" else 1e-18

def get_game(name):
    """Retourne (nom_dossier, A, B). Accepte un jeu de games.py ou 'random:MxN[:graine]'."""
    if name.startswith("random:"):
        p = name[7:].split(":")
        m, n = map(int, p[0].lower().split("x"))
        seed = int(p[1]) if len(p) > 1 else 0
        A, B = random_game(m, n, seed=seed)
        return f"random_{m}x{n}_s{seed}", A, B
    if name not in GAMES:
        sys.exit(c(f"Jeu inconnu : {name}", "red", "bold") + f"\nChoix : {', '.join(GAMES)} ou random:MxN")
    A, B = GAMES[name]
    return name, A, B

def key_of(x, y, tau=1e-4):
    """Identifiant d'un équilibre = supports de x et de y (ex. 'x{1,2} y{2}')."""
    s = lambda v: "{" + ",".join(str(i + 1) for i in np.where(v > tau)[0]) + "}"
    return f"x{s(x)} y{s(y)}"

# ------------------------------------------------------------------ un départ -> résultat
def one_run(A, B, x0, y0, form):
    res, x, y = solve_nash(A, B, x0, y0, formulation=form, ftol=_ftol(form))
    x, y = normalize(x, y)
    v = check_nash(A, B, x, y, eps=EPS)
    return dict(x0=np.asarray(x0, float), y0=np.asarray(y0, float), x=x, y=y, nit=res.nit, regret=max(v["r1"], v["r2"]), nash=v["is_nash"],
                key=key_of(x, y) if v["is_nash"] else "échec (point local)")

def scan(A, B, form, K, seed=0):
    m, n = A.shape
    rng = np.random.default_rng(seed)
    return [one_run(A, B, rng.dirichlet(np.ones(m)), rng.dirichlet(np.ones(n)), form) for _ in range(K)]

def summarize(game, form, runs):
    cnt = {}
    for r in runs: cnt[r["key"]] = cnt.get(r["key"], 0) + 1
    ok = sum(v for k, v in cnt.items() if not k.startswith("échec"))
    col = "green" if ok == len(runs) else "yellow" if ok else "red"
    section(f"Formulation {form}")
    print(f"  {c(f'{ok}/{len(runs)}', col, 'bold')} départs -> ε-Nash · itérations moy. = {np.mean([r['nit'] for r in runs]):.1f}")
    table(["Équilibre trouvé", "Fréquence"],
          [[c(k, "red") if k.startswith("échec") else k, f"{v / len(runs):.1%}"]
           for k, v in sorted(cnt.items(), key=lambda kv: -kv[1])], ["<", ">"])

# ------------------------------------------------------------------ figure 1 : convergence (TOUS les départs nommés)
def plot_convergence(game, A, B, out):
    m, n = A.shape
    starts = named_starts(m, n)                      # les mêmes 5 départs que main.py
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, form in zip(axs, FORMS):
        for (name, (x0, y0)), c in zip(starts.items(), plt.get_cmap("tab10").colors):
            hist = [max(regrets(A, B, x0, y0))]
            def cb(xk):
                x, y = normalize(xk[:m], xk[m:m + n]); hist.append(max(regrets(A, B, x, y)))
            solve_nash(A, B, x0, y0, formulation=form, ftol=_ftol(form), callback=cb)
            ax.semilogy(np.maximum(hist, 1e-17), marker="o", ms=3, color=c, label=name)
        ax.axhline(EPS, color="gray", ls="--", lw=1)
        ax.set_title(form); ax.set_xlabel("itération"); ax.grid(alpha=.3)
    axs[0].set_ylabel("regret max (échelle log)"); axs[0].legend(fontsize=8)
    fig.suptitle(f"{game} ({m}×{n}) — regret de Nash au fil des itérations, pour les {len(starts)} départs nommés (pointillé : ε = {EPS:g})")
    fig.tight_layout(); fig.savefig(os.path.join(out, "convergence.png"), dpi=150); plt.close(fig)

# ------------------------------------------------------------------ figure 1b : chaque départ -> son équilibre
def plot_departs(game, A, B, out, form):
    m, n = A.shape
    starts = named_starts(m, n)
    fig, axs = plt.subplots(len(starts), 2, figsize=(9, 2.2 * len(starts) + .6), squeeze=False)
    for i, (name, (x0, y0)) in enumerate(starts.items()):
        r = one_run(A, B, x0, y0, form)
        for ax, v0, v, nn, col, lab in ((axs[i, 0], x0, r["x"], m, "#4c78a8", "x"), (axs[i, 1], y0, r["y"], n, "#e4572e", "y")):
            idx = np.arange(1, nn + 1)
            ax.bar(idx - .2, v0, .4, color="#cccccc", label=f"{lab}₀ (départ)")
            ax.bar(idx + .2, v, .4, color=col, label=f"{lab} (arrivée)")
            ax.set_ylim(0, 1.08); ax.set_xticks(idx); ax.grid(alpha=.3, axis="y"); ax.legend(fontsize=7, loc="upper right")
        axs[i, 0].set_title(f"{i + 1}. {name}  →  {r['key']}   |   regret {r['regret']:.0e}  |  {r['nit']} itérations"
                            + ("" if r["nash"] else "   ⚠ PAS un équilibre"), fontsize=9, loc="left")
    axs[-1, 0].set_xlabel("stratégie du joueur 1"); axs[-1, 1].set_xlabel("stratégie du joueur 2")
    fig.suptitle(f"{game} — les {len(starts)} départs nommés : point de départ (gris) et point d'arrivée ({form})", y=.998)
    fig.tight_layout(); fig.savefig(os.path.join(out, "departs.png"), dpi=150); plt.close(fig)

# ------------------------------------------------------------------ figure 1c : TOUS les départs aléatoires
def plot_random_starts(game, A, B, out, runs, form):
    m, n = A.shape
    cnt = {}
    for r in runs: cnt[r["key"]] = cnt.get(r["key"], 0) + 1
    order = [k for k in sorted(cnt, key=lambda k: -cnt[k]) if not k.startswith("échec")][:9]
    pal = plt.get_cmap("tab10").colors
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    for i, k in enumerate(order):
        pts = np.array([(r["x0"][0], r["y0"][0]) for r in runs if r["key"] == k])
        ax.scatter(pts[:, 0], pts[:, 1], s=22, color=pal[i], label=f"{k}  ({cnt[k] / len(runs):.0%})")
    fail = np.array([(r["x0"][0], r["y0"][0]) for r in runs if r["key"].startswith("échec")])
    if len(fail): ax.scatter(fail[:, 0], fail[:, 1], s=30, marker="x", color="k", label=f"échec (point local)  ({len(fail) / len(runs):.0%})")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(alpha=.3)
    ax.set_xlabel("x₀[1] : probabilité initiale de la stratégie 1 du joueur 1")
    ax.set_ylabel("y₀[1] : probabilité initiale de la stratégie 1 du joueur 2")
    ax.set_title(f"{game} — les {len(runs)} départs aléatoires et l'équilibre atteint ({form})\n(projection sur la 1ʳᵉ coordonnée de chaque départ)", fontsize=9)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.13), ncol=2, fontsize=7.5)
    fig.tight_layout(); fig.savefig(os.path.join(out, "departs_aleatoires.png"), dpi=150); plt.close(fig)

# ------------------------------------------------------------------ figure 2 : quels équilibres ?
def plot_frequency(game, A, B, out, scans):
    keys = {}
    for runs in scans.values():
        for r in runs: keys[r["key"]] = keys.get(r["key"], 0) + 1
    labels = sorted(keys, key=lambda k: (k.startswith("échec"), -keys[k]))
    fig, ax = plt.subplots(figsize=(max(6, 1.3 * len(labels) + 2), 4.2)); w = .38
    for i, (form, runs) in enumerate(scans.items()):
        c = {}
        for r in runs: c[r["key"]] = c.get(r["key"], 0) + 1
        ax.bar(np.arange(len(labels)) + (i - .5) * w, [c.get(l, 0) / len(runs) for l in labels], w, label=form)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel(f"fréquence sur {len(next(iter(scans.values())))} départs"); ax.legend(); ax.grid(alpha=.3, axis="y")
    ax.set_title(f"{game} — équilibres trouvés (identifiés par leurs supports)")
    fig.tight_layout(); fig.savefig(os.path.join(out, "equilibres.png"), dpi=150); plt.close(fig)

# ------------------------------------------------------------------ figure 3 : les solutions, avec p et q
def plot_solutions(game, A, B, out, runs, form, max_eq=4):
    groups = {}
    for r in runs:
        if r["nash"]: groups.setdefault(r["key"], []).append(r)
    if not groups:
        print(c("  (aucun équilibre trouvé : pas de figure des solutions)", "yellow")); return
    top = sorted(groups, key=lambda k: -len(groups[k]))[:max_eq]
    m, n = A.shape
    fig, axs = plt.subplots(len(top), 2, figsize=(8, 2.3 * len(top) + .4), squeeze=False)
    for i, k in enumerate(top):
        r = min(groups[k], key=lambda t: t["regret"]); x, y = r["x"], r["y"]
        u1, u2, p, q = x @ A @ y, x @ B @ y, np.max(A @ y), np.max(B.T @ x)
        axs[i, 0].bar(range(1, m + 1), x, color="#4c78a8"); axs[i, 1].bar(range(1, n + 1), y, color="#e4572e")
        axs[i, 0].set_title(f"{k} — trouvé {len(groups[k]) / len(runs):.1%} du temps  |  regret {r['regret']:.0e}\n"
                            f"gains d'équilibre : joueur 1 = {u1:.3f} (p = {p:.3f}),  joueur 2 = {u2:.3f} (q = {q:.3f})",
                            fontsize=8.5, loc="left")
        for ax, v, nn in ((axs[i, 0], x, m), (axs[i, 1], y, n)):
            ax.set_ylim(0, 1.08); ax.set_xticks(range(1, nn + 1)); ax.grid(alpha=.3, axis="y")
            for j, val in enumerate(v): ax.text(j + 1, val + .02, f"{val:.3f}", ha="center", fontsize=8)
    axs[-1, 0].set_xlabel("stratégie du joueur 1 (x)"); axs[-1, 1].set_xlabel("stratégie du joueur 2 (y)")
    fig.suptitle(f"{game} — équilibres de Nash trouvés ({form})", y=.995)
    fig.tight_layout(); fig.savefig(os.path.join(out, "solutions.png"), dpi=150); plt.close(fig)

# ------------------------------------------------------------------ figure 4 : bassins d'attraction
def plot_basins(game, A, B, out, form, N=None):
    m, n = A.shape
    N = N or (41 if m * n <= 25 else 21 if m * n <= 400 else 11)
    grid = np.linspace(0.02, 0.98, N)
    spread = lambda a, k: np.array([a] + [(1 - a) / (k - 1)] * (k - 1))   # a sur la stratégie 1, reste réparti
    keys = np.empty((N, N), dtype=object)
    for i, b in enumerate(grid):
        for j, a in enumerate(grid):
            keys[i, j] = one_run(A, B, spread(a, m), spread(b, n), form)["key"]
    uniq, counts = np.unique(keys.ravel(), return_counts=True)
    order = [u for _, u in sorted(zip(-counts, uniq)) if not u.startswith("échec")][:9]
    palette = plt.get_cmap("tab10").colors
    cmap = ListedColormap([palette[i] for i in range(len(order))] + ["#999999", "#dddddd"])
    code = {k: i for i, k in enumerate(order)}
    img = np.array([[code.get(k, len(order) if k.startswith("échec") else len(order) + 1) for k in row] for row in keys])
    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    ax.imshow(img, origin="lower", extent=[.02, .98, .02, .98], cmap=cmap, vmin=0, vmax=len(order) + 1)
    ax.set_xlabel("x₀[1] : probabilité initiale de la stratégie 1 du joueur 1")
    ax.set_ylabel("y₀[1] : probabilité initiale de la stratégie 1 du joueur 2")
    sub = "" if (m == 2 and n == 2) else f"\n(tranche : le reste de la probabilité est réparti également sur les {m - 1} (joueur 1) et {n - 1} (joueur 2) autres stratégies)\nmarqueurs = départs nommés projetés sur cette tranche (leur vraie arrivée : voir departs.png)"
    ax.set_title(f"{game} — équilibre atteint selon le départ ({form}){sub}", fontsize=9)
    starts = named_starts(m, n)
    from matplotlib.lines import Line2D
    mk = []
    for i, (nm, (x0, y0)) in enumerate(starts.items()):
        ax.scatter(x0[0], y0[0], s=110, facecolor="white", edgecolor="k", linewidth=1.5, zorder=5, clip_on=False)
        ax.text(x0[0], y0[0], str(i + 1), ha="center", va="center", fontsize=8, fontweight="bold", zorder=6, clip_on=False)
        mk.append(Line2D([], [], marker="o", ls="", mfc="white", mec="k", label=f"{i + 1}. {nm}"))
    h = [Patch(color=palette[i], label=f"{k}  ({(keys == k).mean():.0%})") for i, k in enumerate(order)]
    if (img == len(order)).any(): h.append(Patch(color="#999999", label=f"échec (point local)  ({(img == len(order)).mean():.0%})"))
    if (img == len(order) + 1).any(): h.append(Patch(color="#dddddd", label="autres équilibres"))
    leg1 = ax.legend(handles=h, loc="upper center", bbox_to_anchor=(.5, -.13), ncol=2, fontsize=7.5)
    ax.add_artist(leg1)
    ax.legend(handles=mk, loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8, title="Départs nommés")
    fig.tight_layout(); fig.savefig(os.path.join(out, "bassins.png"), dpi=150, bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------------ tout pour UN jeu
def visualize_game(name, form=FORMULATION, K=None):
    game, A, B = get_game(name)
    m, n = A.shape
    K = K or (200 if m * n <= 25 else 60 if m * n <= 400 else 20)
    out = os.path.join(ROOT, game); os.makedirs(out, exist_ok=True)
    banner(f"Visualisation — {game} ({m}×{n})", f"{K} départs aléatoires")
    t = time.perf_counter()
    scans = {f: scan(A, B, f, K) for f in FORMS}
    for f in FORMS: summarize(game, f, scans[f])
    plot_convergence(game, A, B, out)
    plot_departs(game, A, B, out, form)
    plot_random_starts(game, A, B, out, scans[form], form)
    plot_frequency(game, A, B, out, scans)
    plot_solutions(game, A, B, out, scans[form], form)
    plot_basins(game, A, B, out, form)
    print(c(f"\n  Figures enregistrées dans {out}  ({time.perf_counter() - t:.0f} s)", "green"))

# ------------------------------------------------------------------ comparaison de tailles (jeux aléatoires)
def plot_scaling(sizes=(5, 10, 20, 50), K=20):
    os.makedirs(ROOT, exist_ok=True); rows = []
    banner("Passage à l'échelle — jeux aléatoires n×n", f"{K} départs par taille · F3 brut / F3 + polissage / F2′ brut")
    for n in sizes:
        A, B = random_game(n, n, seed=n); res = {}
        for form, pol, tag in (("F3", False, "F3 brut"), ("F3", True, "F3 + polissage"), ("F2p", False, "F2′ brut")):
            t = time.perf_counter()
            _, _, rbest, allr = multistart(A, B, K=K, seed=1, formulation=form, polish=pol)
            res[tag] = (np.mean(np.array(allr) <= EPS), rbest <= EPS, (time.perf_counter() - t) / K)
        rows.append((n, res))
    with open(os.path.join(ROOT, "scaling.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["n", "methode", "succes_par_depart", "meilleur_de_K_reussit", "s_par_depart"])
        for n, res in rows:
            for tag, (sr, bk, dt) in res.items(): w.writerow([n, tag, sr, int(bk), round(dt, 4)])
    tags = ["F3 brut", "F3 + polissage", "F2′ brut"]
    pc = lambda v: c(f"{v:.0%}", "green" if v >= 1 else "yellow" if v >= .5 else "red", "bold")
    section("Résultats")
    table(["Taille", "Méthode", "Succès / départ", "Meilleur des K", "s / départ"],
          [[f"{n}×{n}", tag, pc(sr), c("✔", "green") if bk else c("✘", "red"), f"{dt:.4f}"]
           for n, res in rows for tag, (sr, bk, dt) in res.items()], ["<", "<", ">", "^", ">"])
    fig, axs = plt.subplots(1, 2, figsize=(11, 4)); xs = np.arange(len(sizes)); wd = .26
    for k, tag in enumerate(tags):
        axs[0].bar(xs + (k - 1) * wd, [r[1][tag][0] for r in rows], wd, label=tag)
        axs[1].plot(sizes, [r[1][tag][2] for r in rows], marker="o", label=tag)
    for xx, (n, res) in zip(xs, rows):
        if res["F3 + polissage"][1]: axs[0].text(xx, 1.03, "F3 : meilleur des K ✓", ha="center", fontsize=8)
    axs[0].set_xticks(xs); axs[0].set_xticklabels([f"{n}×{n}" for n in sizes]); axs[0].set_ylim(0, 1.15)
    axs[0].set_ylabel("part des départs qui donnent un ε-Nash"); axs[0].set_title("Fiabilité par départ (jeux aléatoires)")
    axs[0].legend(fontsize=8); axs[0].grid(alpha=.3, axis="y")
    axs[1].set_xlabel("n"); axs[1].set_ylabel("secondes par départ"); axs[1].set_yscale("log")
    axs[1].set_title("Temps de calcul"); axs[1].grid(alpha=.3); axs[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, "fig_scaling.png"), dpi=150); plt.close(fig)

if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else GAME
    form = sys.argv[2] if len(sys.argv) > 2 else FORMULATION
    if arg == "scaling": plot_scaling()
    elif arg == "tous":
        for g in GAMES: visualize_game(g, form)
    else: visualize_game(arg, form)