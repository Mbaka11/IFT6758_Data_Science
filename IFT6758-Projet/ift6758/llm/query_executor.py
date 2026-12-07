from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

# Définition des chemins et des opérations autorisées par le système.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "shots_goals.csv"

ALLOWED_METRICS = {"shots", "goals", "goal_percentage"}

ALLOWED_GROUPS = {
    "shot_type",
    "team",
    "season",
    "strength",
    "empty_net",
    "game_type",
}

ALLOWED_FILTERS = {
    "season",
    "team",
    "shot_type",
    "strength",
    "empty_net",
    "game_type",
}


def load_shots(data_path=DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the tidy NHL shots dataset."""
    path = Path(data_path)

    # On vérifie que le fichier existe, puis charge les données et
    # on valide la présence des colonnes nécessaires à l'exécution des requêtes.
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {path}. "
            "Make sure shots_goals.csv is available."
        )

    df = pd.read_csv(path)

    required_columns = {
        "season",
        "team",
        "is_goal",
        "shot_type",
        "strength",
        "empty_net",
        "game_type",
    }

    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Missing dataset columns: {sorted(missing)}")

    return df

# On valide une requête structurée et calcule le résultat demandé.
# On retourne le statut de la requête, un message et les données obtenues.
def execute_query(query: dict, df: pd.DataFrame | None = None) -> dict:

    # On vérifie le format de la requête et traite les questions que le système
    # identifie comme impossibles à répondre avec les données disponibles.
    if not isinstance(query, dict):
        raise ValueError("Query must be a dictionary.")

    if query.get("answerable") is not True:
        return {
            "answerable": False,
            "message": query.get(
                "reason", "This question cannot be answered with the dataset."
            ),
            "data": None,
            "plot": False,
        }

    # On récupère les paramètres de la requête et vérifie que les métriques,
    # les regroupements et les filtres appartiennent aux options autorisées.
    metric = query.get("metric")
    group_by = query.get("group_by", [])
    filters = query.get("filters", {})

    if metric not in ALLOWED_METRICS:
        raise ValueError(f"Unsupported metric: {metric}")

    if not isinstance(group_by, list):
        raise ValueError("'group_by' must be a list.")

    if not set(group_by).issubset(ALLOWED_GROUPS):
        raise ValueError("The query contains an unsupported grouping field.")

    if not isinstance(filters, dict):
        raise ValueError("'filters' must be a dictionary.")

    if not set(filters).issubset(ALLOWED_FILTERS):
        raise ValueError("The query contains an unsupported filter.")

    # On charge les données si aucun DataFrame n'est fourni, puis travaille
    # sur une copie afin de ne pas modifier le jeu de données original.
    if df is None:
        df = load_shots()

    data = df.copy()

    # On applique les filtres demandés, dont la saison, l'équipe ou le type de tir.
    # Les listes permettent de sélectionner plusieurs valeurs.
    for column, value in filters.items():
        if column not in data.columns:
            raise ValueError(f"Filter column not found: {column}")

        if column == "season":
            if isinstance(value, list):
                value = [int(season) for season in value]
            else:
                value = int(value)

        if isinstance(value, list):
            data = data[data[column].isin(value)]
        else:
            data = data[data[column] == value]

    if data.empty:
        return {
            "answerable": True,
            "message": "No shots match the requested filters.",
            "data": pd.DataFrame(),
            "plot": False,
        }

    # On convertit la colonne des buts en booléens pour faciliter les calculs : True représente un but et False un tir sans but.
    data["is_goal"] = data["is_goal"].astype(bool)

    # On calcule la métrique demandée, soit globalement, soit pour chaque groupe.
    # Le pourcentage de buts correspond à la proportion de tirs finis en but, multipliée par 100.
    if group_by:
        grouped = data.groupby(group_by)["is_goal"] # (MAKE CHANGE TO REMOVE Nan)

        if metric == "shots":
            result = grouped.size().rename("value").reset_index()
        elif metric == "goals":
            result = grouped.sum().rename("value").reset_index()
        else:
            result = (
                grouped.mean()
                .mul(100)
                .rename("value")
                .reset_index()
            )
    else:
        if metric == "shots":
            value = len(data)
        elif metric == "goals":
            value = int(data["is_goal"].sum())
        else:
            value = float(data["is_goal"].mean() * 100)

        result = pd.DataFrame({"value": [value]})

    # On trie les résultats selon les paramètres de la requête, par valeur numérique ou par catégorie de regroupement.
    sort_by = query.get("sort_by")
    ascending = query.get("ascending", False)

    if sort_by == "value" and "value" in result.columns:
        result = result.sort_values("value", ascending=ascending)

    elif sort_by == "group" and group_by:
        result = result.sort_values(group_by, ascending=ascending)

    # On retourne les résultats calculés et indique si un graphique est demandé.
    return {
        "answerable": True,
        "message": "Query executed successfully.",
        "data": result.reset_index(drop=True),
        "plot": query.get("plot") is True,
        "metric": metric,
    }

# Génèration d'un graphique à barres à partir des résultats d'une requête.
def plot_result(result: dict):
    # Ici, on vérifie que la requête répond, qu'un graphique est demandé et que les données à représenter sont disponibles.
    data = result.get("data")

    if not result.get("answerable") or not result.get("plot"):
        return None

    if data is None or data.empty or "value" not in data.columns:
        return None

    # Ici, je prépare les catégories qui seront affichées sur l'axe horizontal.
    group_columns = [column for column in data.columns if column != "value"]

    if not group_columns:
        print("A plot needs a grouping field.")
        return None

    labels = data[group_columns].astype(str).agg(" / ".join, axis=1)

    # Ici, je créais le graphique à barres et définis son titre ainsi que les noms
    # des axes en fonction de la métrique et des catégories représentées.
    ax = data.set_index(labels)["value"].plot(
        kind="bar",
        figsize=(10, 5),
        legend=False,
    )

    metric = result.get("metric", "value")
    ax.set_title(metric.replace("_", " ").title())
    ax.set_xlabel(" / ".join(group_columns))
    ax.set_ylabel(
        "Percentage (%)" if metric == "goal_percentage" else metric.title()
    )

    # Ajuste la présentation pour améliorer la lisibilité du graphique.
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    # Affiche le graphique.
    plt.show()

    return ax