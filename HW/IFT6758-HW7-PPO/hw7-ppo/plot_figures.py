"""
Produit les figures du rapport (rapport/figures/*.png) à partir des runs de data/.

Aucune valeur n'est codée en dur : toutes les courbes viennent des fichiers
data/ppo_<exp_name>_<env>_<date>/log.csv. Un run est repéré par son préfixe d'exp_name
ET par son environnement (le même exp_name est utilisé sur HalfCheetah et Space Invaders).
Une courbe est la moyenne de tous les runs qui correspondent (une bande min/max s'ajoute
quand il y a plus d'une graine). Une figure dont les runs n'existent pas encore est sautée.

Usage : python plot_figures.py
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "rapport", "figures")

HC = "HalfCheetah-v5"
SI = "MinAtar-SpaceInvaders-v1"

# Métriques enregistrées à chaque itération : on les lisse. eval/return est déjà rare et propre.
SMOOTH = {"policy/approx_kl", "policy/clipfrac", "critic/explained_variance"}
SMOOTH_WINDOW = 10

LABELS = {
    "eval/return": "retour d'évaluation",
    "policy/approx_kl": "KL approximative",
    "policy/clipfrac": "fraction tronquée",
    "critic/explained_variance": "variance expliquée",
}


def load_runs(prefix, env, metric):
    runs = []
    for path in sorted(glob.glob(os.path.join(DATA, f"ppo_{prefix}*_{env}_*", "log.csv"))):
        df = pd.read_csv(path)[["env_steps", metric]].dropna()
        if metric in SMOOTH:
            df[metric] = df[metric].rolling(SMOOTH_WINDOW, min_periods=1).mean()
        if len(df):
            runs.append(df)
    return runs


def draw(ax, curves, env, metric):
    """curves : liste de (préfixe, étiquette). Renvoie True si au moins une courbe est tracée."""
    drawn = False
    for prefix, label in curves:
        runs = load_runs(prefix, env, metric)
        if not runs:
            continue
        grid = np.linspace(0, min(r["env_steps"].max() for r in runs), 200)
        ys = np.stack([np.interp(grid, r["env_steps"], r[metric]) for r in runs])
        ax.plot(grid, ys.mean(0), label=label)
        if len(runs) > 1:
            ax.fill_between(grid, ys.min(0), ys.max(0), alpha=0.2)
        drawn = True
    ax.set_xlabel("pas d'environnement")
    ax.set_ylabel(LABELS.get(metric, metric))
    ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
    ax.grid(alpha=0.3)
    return drawn


def figure(name, panels, figsize):
    """panels : liste de (titre, env, métrique, courbes)."""
    fig, axes = plt.subplots(1, len(panels), figsize=figsize, squeeze=False)
    any_curve = False
    for ax, (title, env, metric, curves) in zip(axes[0], panels):
        if draw(ax, curves, env, metric):
            ax.legend()
            any_curve = True
        ax.set_title(title)
    if not any_curve:
        plt.close(fig)
        print(f"Sauté (aucun run) : {name}")
        return
    os.makedirs(OUT, exist_ok=True)
    fig.tight_layout()
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("Sauvegardé", path)


def main():
    figure("q1_spaceinvaders_baseline.png", [
        ("Space Invaders", SI, "eval/return",
         [("q1_baseline_s", "avec baseline"), ("q1_nobaseline_s", "sans baseline")]),
    ], (6, 4))

    figure("q2_pg_vs_ppo.png", [
        ("HalfCheetah", HC, "eval/return",
         [("q2_ppo_s", "PPO"), ("q2_pg_s", "gradient de politique")]),
        ("Space Invaders", SI, "eval/return",
         [("q1_baseline_s", "PPO"), ("q2_pg_s", "gradient de politique")]),
    ], (11, 4))

    clip = [("q2_clip0.05_s", "ε = 0,05"), ("q2_ppo_s", "ε = 0,2"), ("q2_clip0.5_s", "ε = 0,5")]
    figure("q2_halfcheetah_clip.png", [
        ("Retour d'évaluation", HC, "eval/return", clip),
        ("KL approximative", HC, "policy/approx_kl", clip),
        ("Fraction tronquée", HC, "policy/clipfrac", clip),
    ], (15, 4))

    figure("q3_halfcheetah_critic_epochs.png", [
        ("Retour d'évaluation", HC, "eval/return",
         [("q2_ppo_s", "10 époques pour V"), ("q3_critic1epoch_s", "1 époque pour V")]),
        ("Variance expliquée", HC, "critic/explained_variance",
         [("q2_ppo_s", "10 époques pour V"), ("q3_critic1epoch_s", "1 époque pour V")]),
    ], (11, 4))

    figure("q4_best.png", [
        ("HalfCheetah", HC, "eval/return", [("q4_best_s", "meilleur agent")]),
        ("Space Invaders", SI, "eval/return", [("q4_best_s", "meilleur agent")]),
    ], (11, 4))


if __name__ == "__main__":
    main()
