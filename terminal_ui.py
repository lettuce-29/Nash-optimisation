"""Affichage terminal : couleurs ANSI, boîtes, tableaux. Aucune dépendance externe.
Désactive les couleurs si la sortie n'est pas un terminal ou si NO_COLOR est défini."""
import os, re, sys
import numpy as np

# Force l'UTF-8 (Code Runner / Windows utilisent cp1252 par défaut)
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:
        pass

if os.name == "nt":
    os.system("")          # active les séquences ANSI dans le terminal Windows

COLOR = sys.stdout.isatty() and "NO_COLOR" not in os.environ
_ANSI = re.compile(r"\033\[[0-9;]*m")
_CODES = dict(reset=0, bold=1, dim=2, red=31, green=32, yellow=33, blue=34,
              magenta=35, cyan=36, gray=90)

def c(text, *styles):
    """c("ok", "green", "bold") -> texte coloré."""
    if not COLOR:
        return str(text)
    seq = ";".join(str(_CODES[s]) for s in styles)
    return f"\033[{seq}m{text}\033[0m"

def vlen(s):
    """Longueur visible (sans les codes couleur)."""
    return len(_ANSI.sub("", s))

def pad(s, w, align="<"):
    """Remplit à la largeur w en ignorant les codes couleur."""
    s = str(s); gap = max(0, w - vlen(s))
    return s + " " * gap if align == "<" else " " * gap + s if align == ">" else " " * (gap // 2) + s + " " * (gap - gap // 2)

def banner(title, subtitle=""):
    lines = [title] + ([subtitle] if subtitle else [])
    w = max(vlen(l) for l in lines) + 4
    print(c("╔" + "═" * w + "╗", "cyan"))
    for i, l in enumerate(lines):
        print(c("║", "cyan") + pad("  " + (c(l, "bold") if i == 0 else c(l, "gray")), w) + c("║", "cyan"))
    print(c("╚" + "═" * w + "╝", "cyan"))

def section(title):
    print("\n" + c("▌ " + title, "blue", "bold"))

def badge(ok, yes="NASH ✔", no="ÉCHEC ✘"):
    return c(f" {yes} ", "green", "bold") if ok else c(f" {no} ", "red", "bold")

def vec(v, tol=1e-6, width=8):
    """Vecteur de probabilités : zéros en gris, valeurs du support en jaune."""
    return "[" + "  ".join(pad(c(f"{abs(t):.4f}", "gray") if abs(t) < tol else c(f"{t:.4f}", "yellow"),
                                width, ">") for t in np.asarray(v)) + " ]"

def vec1(t, tol=1e-6):
    """Une probabilité : grise si nulle, jaune sinon."""
    return c(f"{abs(t):.4f}", "gray" if abs(t) < tol else "yellow")

def bar(p, width=20):
    """Barre horizontale pour une probabilité p in [0,1]."""
    k = int(round(max(0, min(1, p)) * width))
    return c("█" * k, "cyan") + c("░" * (width - k), "gray")

def regret_color(r, eps=1e-5):
    return c(f"{r:.1e}", "green" if r <= eps else "red")

def table(headers, rows, aligns=None):
    """Tableau avec bordures ; les cellules peuvent contenir des couleurs."""
    aligns = aligns or ["<"] * len(headers)
    cells = [[str(h) for h in headers]] + [[str(x) for x in r] for r in rows]
    w = [max(vlen(r[i]) for r in cells) + 2 for i in range(len(headers))]
    line = lambda l, m, r: c(l + m.join("─" * x for x in w) + r, "gray")
    row = lambda r, al: c("│", "gray") + c("│", "gray").join(pad(" " + x + " ", w[i], al[i]) for i, x in enumerate(r)) + c("│", "gray")
    print(line("┌", "┬", "┐"))
    print(row([c(h, "bold", "cyan") for h in cells[0]], ["^"] * len(headers)))
    print(line("├", "┼", "┤"))
    for r in cells[1:]:
        print(row(r, aligns))
    print(line("└", "┴", "┘"))
