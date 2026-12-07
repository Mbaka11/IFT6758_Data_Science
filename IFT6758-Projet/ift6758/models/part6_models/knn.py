from pathlib import Path

import wandb
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from ift6758.models.data import (
    CATEGORICAL_FEATURES,
    FULL_FEATURES,
    PROCESSED_DIR,
    PROJECT_ROOT,
    SPLIT_SEED,
    TARGET,
    load_part4_dataset,
    split_train_val,
)
from ift6758.models.evaluation import (
    metrics_table,
    plot_cumulative_goals,
    plot_goal_rate,
    plot_reliability,
    plot_roc,
)
from ift6758.models.tracking import init_run, log_evaluation, log_model


def build_knn(n_neighbors):
    """Build a pipeline that preprocesses shot features and fits a KNN classifier."""
    numeric_features = [
        feature for feature in FULL_FEATURES
        if feature not in CATEGORICAL_FEATURES
    ]

    numeric_pipeline = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
    )

    categorical_pipeline = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="unknown"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    )

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])

    classifier = KNeighborsClassifier(
        n_neighbors=n_neighbors,
        weights="uniform",
        algorithm="brute",
    )

    return make_pipeline(preprocessor, classifier)


def save_knn_figures(y_true, probabilities_by_model, output_dir):
    """Save the four validation figures and return their paths for W&B."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_functions = {
        "roc": plot_roc,
        "goal_rate": plot_goal_rate,
        "cumulative_goals": plot_cumulative_goals,
        "reliability": plot_reliability,
    }

    figure_paths = {}
    for figure_name, plot_function in plot_functions.items():
        figure = plot_function(y_true, probabilities_by_model)
        path = output_dir / f"{figure_name}.png"
        figure.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(figure)
        figure_paths[f"figures/{figure_name}"] = path

    return figure_paths


def run_knn_experiment(n_neighbors, log_to_wandb=False):
    """Train and evaluate KNN using the team's full train/validation split."""
    train_df, validation_df = split_train_val(load_part4_dataset())

    X_train = train_df[FULL_FEATURES]
    y_train = train_df[TARGET].astype(int)
    X_validation = validation_df[FULL_FEATURES]
    y_validation = validation_df[TARGET].astype(int)

    model = build_knn(n_neighbors)
    model.fit(X_train, y_train)

    model_name = f"KNN (k={n_neighbors})"
    probabilities = {model_name: model.predict_proba(X_validation)[:, 1]}
    results = metrics_table(y_validation, probabilities)

    run_name = f"part6-knn-k{n_neighbors}"
    figure_dir = PROJECT_ROOT / "figures" / "milestone_2" / "part6" / run_name
    figure_paths = save_knn_figures(y_validation, probabilities, figure_dir)

    if not log_to_wandb:
        return results

    with init_run(
        name=run_name,
        job_type="part6",
        tags=["part6", "knn"],
        config={
            "n_neighbors": n_neighbors,
            "weights": "uniform",
            "algorithm": "brute",
            "features": list(FULL_FEATURES),
            "split_seed": SPLIT_SEED,
            "n_train": len(X_train),
            "n_validation": len(X_validation),
        },
        dataset=PROCESSED_DIR / "shots_features_II_2016_2022_regular.csv",
    ) as run:
        print("W&B run:", run.url)
        log_evaluation(run, results, model_name, figure_paths)

        try:
            log_model(
                run=run,
                model=model,
                features=FULL_FEATURES,
                name=f"xg-part6-knn-k{n_neighbors}",
                tags=["part6", "knn", f"k{n_neighbors}"],
            )
        except wandb.errors.CommError as error:
            if "view-only member cannot write to project" not in str(error).lower():
                raise
            print("Model saved locally. W&B denied write access to the registry.")

    return results

def tune_knn():
    """Select KNN hyperparameters by cross-validation on the training data."""
    train_df, validation_df = split_train_val(load_part4_dataset())

    X_train = train_df[FULL_FEATURES]
    y_train = train_df[TARGET].astype(int)
    X_validation = validation_df[FULL_FEATURES]
    y_validation = validation_df[TARGET].astype(int)

    # These parameter names refer to the KNN step inside build_knn().
    param_grid = {
        "kneighborsclassifier__n_neighbors": [25, 51, 101],
        "kneighborsclassifier__weights": ["uniform", "distance"],
    }

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SPLIT_SEED)

    search = GridSearchCV(
        estimator=build_knn(n_neighbors=101),
        param_grid=param_grid,
        scoring="neg_log_loss",
        cv=cv,
        refit=True,
        verbose=1,
    )
    search.fit(X_train, y_train)

    # Display positive log loss so that lower values are better.
    cv_results = pd.DataFrame({
        "n_neighbors": search.cv_results_["param_kneighborsclassifier__n_neighbors"],
        "weights": search.cv_results_["param_kneighborsclassifier__weights"],
        "mean_cv_log_loss": -search.cv_results_["mean_test_score"],
        "std_cv_log_loss": search.cv_results_["std_test_score"],
    }).sort_values("mean_cv_log_loss", ignore_index=True)

    # GridSearchCV has already refitted the best pipeline on all training shots.
    best_model = search.best_estimator_
    goal_probabilities = best_model.predict_proba(X_validation)[:, 1]
    validation_results = metrics_table(
        y_validation,
        {"Tuned KNN": goal_probabilities},
    )

    return best_model, cv_results, validation_results