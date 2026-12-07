import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

""" QUESTION 4.1 """
# 1. Analyser les tirs de toutes les équipes dune seule saison et les visualiser avec deux figures
def plot_shot_types(df: pd.DataFrame, season):
    # Filtrer la saison
    season_data = df[df["season"] == season].copy()

    if season_data.empty:
        raise ValueError(f"Aucun données trouvées dans le {season}.")

    # Exclure les données dont le type de tir est inconnu
    season_data = season_data.dropna(subset=["shot_type"])

    # Calculer les statistiques par type de tir (PAS TROP COMPRIS)
    stats = (
        season_data.groupby("shot_type")
        .agg(
            shots=("is_goal", "size"),
            goals=("is_goal", "sum"),
        )
    )

    # Calculer le pourcentage des tirs qui deviennent des buts
    stats["goal_percentage"] = (
            stats["goals"] / stats["shots"] * 100
    )

    # Trier du type le plus fréquent au moins fréquent
    stats = stats.sort_values("shots", ascending=False)

    # Créer la figure
    ax = stats["shots"].plot(
        kind="bar",
        figsize=(12, 6),    # Contrôle le size du graphique (longueur et largeur)
        width=0.6,
        color="skyblue",
        label="Tirs",
    )

    stats["goals"].plot(
        kind="bar",
        ax=ax,
        width=0.6,      # Même width que l'autre barre
        color="red",
        label="Buts",
    )

    season_label = f"{str(season)[:4]}-{str(season)[4:]}"
    ax.set_title(f"Tirs et buts par type de tir — Saison {season_label}")
    ax.set_xlabel("Type de tir")
    ax.set_ylabel("Nombre d'événements")
    ax.legend()
    ax.tick_params(axis="x", rotation=45)

    ax.yaxis.set_major_locator(MultipleLocator(5000))
    plt.tight_layout()
    plt.show()

    # Afficher les statistiques utiles pour l'analyse
    print("Type de tir le plus fréquent :")
    print(stats["shots"].idxmax())

    print("\nType de tir le plus dangereux (avec le plus haut pourcentage de buts) :")
    print(stats["goal_percentage"].idxmax())

    print("\nStatistiques par type de tir :")
    print(stats.round(2))

    return stats


""" QUESTION 4.2 """
def but_probabilité_distance(df: pd.DataFrame):
    # Je choisis saison entre 2018-2019 et 2020-2021
    seasons = [20182019, 20192020, 20202021]

    # Copier les données et conserver les tirs avec coordonnées valides
    data = df[df["season"].isin(seasons)].copy()
    data = data.dropna(subset=["x", "y", "is_goal"])

    # Estimer la distance au filet le plus proche à partir des coordonnées du tir. Le filet se trouve à x = +/- 89 pieds.
    # Le CSV ne contient pas le sens d'attaque de chaque équipe selon la période : il est donc impossible d'identifier avec certitude
    # le filet adverse. Cette approximation peut attribuer une distance incorrecte aux tirs effectués depuis la zone défensive.
    data["distance"] = ((89 - data["x"].abs()) ** 2 + data["y"] ** 2) ** 0.5

    # Regrouper les tirs par intervalles de 5 pieds
    bin_width = 5
    max_distance = int(data["distance"].max() // bin_width + 1) * bin_width
    bins = range(0, max_distance + bin_width, bin_width)

    data["distance_bin"] = pd.cut(
        data["distance"],
        bins=bins,
        right=False,
    )


    for season in seasons:
        season_data = data[data["season"] == season]

        stats = season_data.groupby(
            "distance_bin", observed=False
        ).agg(
            shots=("is_goal", "size"),
            goals=("is_goal", "sum"),
        )

        stats = stats[stats["shots"] > 0]

        stats["goal_percentage"] = (
                stats["goals"] / stats["shots"] * 100
        )

        distances = [
            interval.left + bin_width / 2
            for interval in stats.index
        ]

        fig, ax = plt.subplots(figsize=(11, 6))
        ax.plot(
            distances,
            stats["goal_percentage"],
            marker="o",
            markersize=3,
        )

        season_label = f"{str(season)[:4]}-{str(season)[4:]}"

        ax.set_title(f"Probabilité de but selon la distance — Saison {season_label}")
        ax.set_xlabel("Distance du filet (pieds)")
        ax.set_ylabel("Tirs devenus des buts (%)")
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()


""" QUESTION 4.3 """
def plot_goal_percentage_by_distance_and_type(
    df: pd.DataFrame,
    season=20222023,
    bin_width=5,
    min_shots=20,
):
    """Affiche le pourcentage de buts par distance et type de tir."""

    # Filtrer la saison et les données valides
    data = df[df["season"] == season].copy()
    data = data.dropna(subset=["x", "y", "shot_type", "is_goal"])

    if data.empty:
        raise ValueError(f"Aucune donnée trouvée pour la saison {season}.")

    # Calculer la distance au filet le plus proche
    data["distance"] = np.sqrt(
        (89 - data["x"].abs()) ** 2 + data["y"] ** 2
    )

    # Créer des intervalles de distance
    max_distance = int(data["distance"].max() // bin_width + 1) * bin_width
    bins = np.arange(0, max_distance + bin_width, bin_width)

    data["distance_bin"] = pd.cut(
        data["distance"],
        bins=bins,
        right=False,
    )

    # Compter les tirs et les buts pour chaque combinaison
    stats = (
        data.groupby(["shot_type", "distance_bin"], observed=False)
        .agg(
            shots=("is_goal", "size"),
            goals=("is_goal", "sum"),
        )
        .reset_index()
    )

    # Calculer le pourcentage de buts
    stats["goal_percentage"] = (
        stats["goals"] / stats["shots"] * 100
    )

    # Ne pas interpréter les combinaisons avec trop peu de tirs
    # stats.loc[stats["shots"] < min_shots, "goal_percentage"] = np.nan

    # Transformer le tableau pour construire la heatmap
    heatmap_data = stats.pivot(
        index="shot_type",
        columns="distance_bin",
        values="goal_percentage",
    )

    # Conserver uniquement les intervalles ayant des données
    heatmap_data = heatmap_data.dropna(axis=1, how="all")

    if heatmap_data.empty:
        raise ValueError(
            "Aucune combinaison distance/type ne contient "
            f"au moins {min_shots} tirs."
        )

    # Dessiner la carte thermique
    fig, ax = plt.subplots(figsize=(14, 7))

    image = ax.imshow(
        heatmap_data.to_numpy(dtype=float),
        aspect="auto",
        origin="lower",
        interpolation="nearest",
        cmap="magma",
    )

    # Étiquettes des axes
    ax.set_yticks(range(len(heatmap_data.index)))
    ax.set_yticklabels(heatmap_data.index)

    intervals = heatmap_data.columns
    ax.set_xticks(range(len(intervals)))
    ax.set_xticklabels(
        [
            f"{interval.left:.0f}-{interval.right:.0f}"
            for interval in intervals
        ],
        rotation=45,
        ha="right",
    )

    season_label = f"{str(season)[:4]}-{str(season)[4:]}"
    ax.set_title(
        f"Pourcentage de buts par distance et type de tir — Saison {season_label}"
    )
    ax.set_xlabel("Distance du filet (pieds)")
    ax.set_ylabel("Type de tir")

    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("Tirs devenus des buts (%)")

    plt.tight_layout()
    plt.show()

    # Afficher les combinaisons les plus efficaces
    valid_stats = stats.dropna(subset=["goal_percentage"])

    print(f"\nSaison analysée : {season}")
    print(f"Minimum de tirs par combinaison : {min_shots}")

    print("\nCombinaisons avec le plus haut pourcentage de buts :")
    print(
        valid_stats.sort_values(
            "goal_percentage", ascending=False
        ).head(10).to_string(index=False)
    )

    return stats, heatmap_data