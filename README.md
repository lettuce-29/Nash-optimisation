# Équilibre de Nash en stratégies mixtes par optimisation

Calcul d'équilibres de Nash pour des jeux bimatriciels `m × n`, formulé comme un problème d'optimisation et résolu avec **SLSQP** (`scipy.optimize.minimize`).

Mini-projet du module Théorie des jeux (M2 Informatique Visuelle).

## Sommaire

- [Le problème](#le-problème)
- [Les deux formulations](#les-deux-formulations)
- [Installation](#installation)
- [Utilisation](#utilisation)
- [Jeux disponibles](#jeux-disponibles)
- [Structure du projet](#structure-du-projet)
- [Visualisations](#visualisations)
- [Résultats](#résultats)
- [Limites](#limites)

## Le problème

Un jeu bimatriciel est défini par deux matrices de gains : `A` pour le joueur 1 et `B` pour le joueur 2. Chaque joueur choisit une **stratégie mixte**, c'est-à-dire une distribution de probabilité sur ses stratégies pures : `x` (taille `m`) pour le joueur 1, `y` (taille `n`) pour le joueur 2.

Le couple `(x, y)` est un **équilibre de Nash** si aucun joueur ne peut augmenter son gain en changeant seul de stratégie. On le mesure avec le **regret** de chaque joueur :

$$r_1 = \max_i (Ay)_i - x^\top A y \qquad r_2 = \max_j (B^\top x)_j - x^\top B y$$

Les regrets sont toujours positifs ou nuls, et ils sont nuls tous les deux exactement à l'équilibre. En pratique, on accepte un **ε-équilibre** : `max(r1, r2) ≤ ε`.

## Les deux formulations

### F3 (Mangasarian–Stone), formulation par défaut

Variables : `x`, `y`, et deux scalaires `p`, `q` qui majorent les gains des joueurs.

$$\min_{x,y,p,q} \; p + q - x^\top (A+B)\, y$$

sous les contraintes :

$$Ay \le p\,\mathbf{1}; \quad B^\top x \le q\,\mathbf{1}; \quad \sum_i x_i = 1; \quad \sum_j y_j = 1; \quad x, y \ge 0$$

Le minimum global vaut **0** et correspond à un équilibre de Nash.

### F2′ (regrets au carré)

Variables : `x` et `y` seulement.

$$\min_{x,y} \; \sum_i \big[\max(0,\,(Ay)_i - x^\top A y)\big]^2 + \sum_j \big[\max(0,\,(B^\top x)_j - x^\top B y)\big]^2$$

sous les seules contraintes des simplexes. Là aussi, la valeur 0 caractérise un équilibre.

Les deux problèmes sont **non convexes** : SLSQP peut s'arrêter sur un minimum local qui n'est pas un équilibre. C'est pour cela que le projet lance plusieurs points de départ et vérifie chaque solution séparément de l'optimiseur.

## Installation

Python 3 et trois bibliothèques :

```bash
pip install numpy scipy matplotlib
```

## Utilisation

Les commandes se lancent depuis le dossier du projet.

### Résoudre un jeu

```bash
python main.py                  # jeu par défaut (rect_3x2), formulation F3
python main.py rect_2x3         # un autre jeu
python main.py rect_2x3 F2p     # avec la formulation F2′
```

Le programme affiche les matrices de gains, lance SLSQP depuis 5 points de départ (uniforme, deux départs biaisés, deux aléatoires), puis donne pour chacun les itérations, les regrets, les supports et les stratégies trouvées.

### Générer les graphiques

```bash
python visualization.py                  # jeu par défaut
python visualization.py rect_2x3         # un jeu précis
python visualization.py rect_2x3 F2p     # bassins et solutions calculés avec F2′
python visualization.py random:8x8       # jeu aléatoire 8×8 (graine 0)
python visualization.py random:8x8:3     # même taille, graine 3
python visualization.py tous             # tous les jeux de games.py
python visualization.py scaling          # comparaison selon la taille
```

Les images sont enregistrées en PNG dans `results/<nom_du_jeu>/`.

### Lancer les expériences

```bash
python experiments.py              # 100 départs par jeu et par formulation
python experiments.py scaling      # jeux aléatoires de 5×5 à 100×100
python experiments.py scaling zs   # idem, jeux à somme nulle
```

La première commande écrit ses résultats dans `results/multistart.csv`.

## Jeux disponibles

| Nom | Taille | Particularité |
|---|---|---|
| `coordination_2x2` | 2×2 | 2 équilibres purs et 1 mixte |
| `matching_pennies` | 2×2 | un seul équilibre, mixte |
| `dilemme_prisonnier` | 2×2 | un seul équilibre, pur |
| `sans_pur_2x2` | 2×2 | aucun équilibre pur |
| `pierre_feuille_ciseaux` | 3×3 | équilibre uniforme (1/3) |
| `coordination_3x3` | 3×3 | 7 équilibres |
| `rect_2x3` | 2×3 | jeu rectangulaire |
| `rect_3x2` | 3×2 | jeu rectangulaire |
| `dominee_3x2` | 3×2 | une stratégie dominée, jouée avec probabilité nulle |
| `aleatoire_5x5` | 5×5 | gains entiers aléatoires, graine fixe |

Pour ajouter un jeu, il suffit d'ajouter une paire `(A, B)` au dictionnaire `GAMES` dans `games.py`.

## Structure du projet

```
Nash-optimisation/
├── main.py                    # résout un jeu depuis plusieurs départs
├── games.py                   # jeux prédéfinis et générateur aléatoire
├── objective_function.py      # fonctions objectif F3 et F2′ avec leurs gradients
├── slsqp_optimizer.py         # contraintes, appel à SLSQP, multi-départ
├── equilibrium_validation.py  # regrets, vérification de Nash, polissage du support
├── experiments.py             # statistiques sur de nombreux départs
├── visualization.py           # graphiques Matplotlib
├── terminal_ui.py             # affichage en couleurs dans le terminal
└── results/                   # figures et fichiers CSV produits
```

### Fonctions principales

| Fonction | Rôle |
|---|---|
| `solve_nash` | résout un jeu à partir d'un point de départ, en F3 ou F2′ |
| `multistart` | essaie K départs aléatoires et garde le point de regret minimal |
| `check_nash` | vérifie les regrets et la validité des probabilités, sans dépendre de l'optimiseur |
| `polish_support` | post-traitement : résout les équations d'indifférence sur le support trouvé |

## Visualisations

Exemples pour le jeu `rect_3x2` :

### Convergence

Regret maximal au fil des itérations, pour les 5 départs de référence.

![Convergence](results/rect_3x2/convergence.png)

### Bassins d'attraction

Équilibre atteint selon le point de départ.

![Bassins d'attraction](results/rect_3x2/bassins.png)

### Équilibres trouvés

![Solutions](results/rect_3x2/solutions.png)

| Fichier | Contenu |
|---|---|
| `departs.png` | point de départ et point d'arrivée des 5 départs de référence |
| `departs_aleatoires.png` | équilibre atteint par chaque départ aléatoire |
| `equilibres.png` | fréquence de chaque équilibre, F3 contre F2′ |

## Résultats

Part des départs aléatoires qui aboutissent à un ε-équilibre (`ε = 1e-5`).

**Jeux prédéfinis** (100 départs chacun) :

| Jeux | F3 | F2′ |
|---|---|---|
| 2×2 et 3×3 prédéfinis, `rect_3x2`, `dominee_3x2` | 100 % | 100 % |
| `rect_2x3` | 95 % | 100 % |
| `aleatoire_5x5` | 66 % | 43 % |

Sur les petits jeux, F3 demande en général moins d'itérations que F2′.

**Jeux aléatoires `n × n`** (20 départs par taille) :

| Taille | F3 | F2′ |
|---|---|---|
| 5×5 | 30 % | 70 % |
| 10×10 | 30 % | 80 % |
| 20×20 | 30 % | 20 % |
| 50×50 | 0 % | 5 % |
| 100×100 | 0 % | 0 % |

## Limites

- SLSQP est un solveur **local** : rien ne garantit qu'un départ donné atteigne un équilibre.
- La fiabilité chute fortement quand la taille du jeu augmente.
- Le multi-départ ne garantit pas de trouver **tous** les équilibres d'un jeu.