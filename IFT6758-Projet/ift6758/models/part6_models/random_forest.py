import pandas as pd
import wandb

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from ift6758.models.data import (
    CATEGORICAL_FEATURES, FULL_FEATURES, PROCESSED_DIR, PROJECT_ROOT,
    SPLIT_SEED, TARGET, load_part4_dataset, split_train_val,
)
from ift6758.models.evaluation import metrics_table
from ift6758.models.part6_models.knn import save_knn_figures as save_validation_figures
from ift6758.models.tracking import init_run, log_evaluation, log_model


def build_random_forest(n_estimators=150, min_samples_leaf=15):
    """Build the preprocessing pipeline and the random forest."""
    categorical = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="unknown"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    )

    preprocessor = ColumnTransformer(
        [("category", categorical, CATEGORICAL_FEATURES)],
        remainder=SimpleImputer(strategy="median"),
    )

    forest = RandomForestClassifier(
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
        random_state=SPLIT_SEED,
        n_jobs=-1,
    )

    return make_pipeline(preprocessor, forest)


def evaluate_random_forest(model, validation_df, log_to_wandb=False, cv_results=None):
    """Evaluate a fitted model, save its figures, and optionally log it to W&B."""
    X_validation = validation_df[FULL_FEATURES]
    y_validation = validation_df[TARGET].astype(int)

    forest = model.named_steps["randomforestclassifier"]
    run_name = f"part6-rf-trees{forest.n_estimators}-leaf{forest.min_samples_leaf}"
    model_name = "Random Forest"

    probabilities = {model_name: model.predict_proba(X_validation)[:, 1]}
    results = metrics_table(y_validation, probabilities)

    figure_dir = PROJECT_ROOT / "figures" / "milestone_2" / "part6" / run_name
    figure_paths = save_validation_figures(y_validation, probabilities, figure_dir)

    if not log_to_wandb:
        return results

    config = {
        "n_estimators": forest.n_estimators,
        "min_samples_leaf": forest.min_samples_leaf,
        "features": list(FULL_FEATURES),
        "split_seed": SPLIT_SEED,
        "n_validation": len(validation_df),
    }

    with init_run(
        name=run_name,
        job_type="part6",
        tags=["part6", "random-forest"],
        config=config,
        dataset=PROCESSED_DIR / "shots_features_II_2016_2022_regular.csv",
    ) as run:
        print("W&B run:", run.url)
        log_evaluation(run, results, model_name, figure_paths)

        if cv_results is not None:
            run.log({"cv/results": wandb.Table(dataframe=cv_results)})

        try:
            log_model(
                run=run,
                model=model,
                features=FULL_FEATURES,
                name=f"xg-{run_name}",
                tags=["part6", "random-forest"],
            )
        except wandb.errors.CommError as error:
            if "view-only member cannot write to project" not in str(error).lower():
                raise
            print("Model saved locally. Check the W&B artifact and registry permissions.")

    return results


def run_random_forest_experiment(
    n_estimators=150, min_samples_leaf=15, log_to_wandb=False
):
    """Train and evaluate one random forest configuration."""
    train_df, validation_df = split_train_val(load_part4_dataset())

    model = build_random_forest(n_estimators, min_samples_leaf)
    model.fit(train_df[FULL_FEATURES], train_df[TARGET].astype(int))

    return evaluate_random_forest(model, validation_df, log_to_wandb)


def tune_random_forest(log_to_wandb=False):
    """Select hyperparameters on the training set and evaluate the best forest."""
    train_df, validation_df = split_train_val(load_part4_dataset())

    param_grid = {
        "randomforestclassifier__n_estimators": [100, 150],
        "randomforestclassifier__min_samples_leaf": [5, 15, 30],
    }

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SPLIT_SEED)

    search = GridSearchCV(
        estimator=build_random_forest(),
        param_grid=param_grid,
        scoring="neg_log_loss",
        cv=cv,
        refit=True,
        verbose=1,
    )
    search.fit(train_df[FULL_FEATURES], train_df[TARGET].astype(int))

    scores = search.cv_results_
    cv_results = pd.DataFrame({
        "n_estimators": scores["param_randomforestclassifier__n_estimators"],
        "min_samples_leaf": scores["param_randomforestclassifier__min_samples_leaf"],
        "mean_cv_log_loss": -scores["mean_test_score"],
        "std_cv_log_loss": scores["std_test_score"],
    }).sort_values("mean_cv_log_loss", ignore_index=True)

    # GridSearchCV has already refitted this pipeline on the full training set.
    best_model = search.best_estimator_
    validation_results = evaluate_random_forest(
        best_model, validation_df, log_to_wandb, cv_results
    )

    return best_model, cv_results, validation_results