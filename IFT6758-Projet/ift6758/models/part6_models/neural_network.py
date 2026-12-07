import pandas as pd
import wandb

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ift6758.models.data import (
    CATEGORICAL_FEATURES, FULL_FEATURES, PROCESSED_DIR, PROJECT_ROOT,
    SPLIT_SEED, TARGET, load_part4_dataset, split_train_val,
)
from ift6758.models.evaluation import metrics_table
from ift6758.models.part6_models.knn import save_knn_figures as save_validation_figures
from ift6758.models.tracking import init_run, log_evaluation, log_model

# Features selected by SHAP and cross-validation in Part 5.
SHAP_FEATURES = [
    "shot_distance",
    "shot_type",
    "shot_angle",
    "seconds_since_last",
    "y",
    "empty_net",
    "opponent_skaters",
    "last_event_type",
    "power_play_seconds",
    "speed",
    "game_time_seconds",
    "distance_from_last",
    "last_y",
]



def build_neural_network(hidden_units=64, alpha=0.0001):
    """Build a neural network with one hidden layer."""
    numeric = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
    )
    categorical = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="unknown"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    )
    preprocessor = ColumnTransformer(
        [("category", categorical, CATEGORICAL_FEATURES)],
        remainder=numeric,
    )

    network = MLPClassifier(
        hidden_layer_sizes=(hidden_units,),
        activation="relu",
        solver="adam",
        alpha=alpha,
        batch_size=512,
        max_iter=150,
        random_state=SPLIT_SEED,
    )

    return make_pipeline(preprocessor, network)


def evaluate_neural_network(model, validation_df, log_to_wandb=False, cv_results=None):
    """Evaluate a fitted network and optionally log the experiment to W&B."""
    X_validation = validation_df[FULL_FEATURES]
    y_validation = validation_df[TARGET].astype(int)

    network = model.named_steps["mlpclassifier"]
    hidden_units = network.hidden_layer_sizes[0]
    model_name = "Neural Network"
    run_name = f"part6-mlp-units{hidden_units}-alpha{network.alpha}"

    probabilities = {model_name: model.predict_proba(X_validation)[:, 1]}
    results = metrics_table(y_validation, probabilities)

    figure_dir = PROJECT_ROOT / "figures" / "milestone_2" / "part6" / run_name
    figure_paths = save_validation_figures(y_validation, probabilities, figure_dir)

    if not log_to_wandb:
        return results

    tags = ["part6", "neural-network", "one-hidden-layer"]
    with init_run(
        name=run_name,
        job_type="part6",
        tags=tags,
        config={
            "hidden_units": hidden_units,
            "alpha": network.alpha,
            "activation": network.activation,
            "solver": network.solver,
            "batch_size": network.batch_size,
            "max_iter": network.max_iter,
            "features": list(FULL_FEATURES),
            "split_seed": SPLIT_SEED,
            "n_validation": len(validation_df),
        },
        dataset=PROCESSED_DIR / "shots_features_II_2016_2022_regular.csv",
    ) as run:
        print("W&B run:", run.url)
        log_evaluation(run, results, model_name, figure_paths)
        run.summary["training_iterations"] = network.n_iter_

        if cv_results is not None:
            run.log({"cv/results": wandb.Table(dataframe=cv_results)})

        try:
            log_model(run, model, FULL_FEATURES, f"xg-{run_name}", tags)
        except wandb.errors.CommError as error:
            if "view-only member cannot write to project" not in str(error).lower():
                raise
            print("Model saved locally. Check the W&B artifact and registry permissions.")

    return results


def run_neural_network_experiment(hidden_units=64, alpha=0.0001, log_to_wandb=False):
    """Train and evaluate one network configuration."""
    train_df, validation_df = split_train_val(load_part4_dataset())

    model = build_neural_network(hidden_units, alpha)
    model.fit(train_df[FULL_FEATURES], train_df[TARGET].astype(int))

    return evaluate_neural_network(model, validation_df, log_to_wandb)


def tune_neural_network(log_to_wandb=False):
    """Compare four configurations on the training set and evaluate the winner."""
    train_df, validation_df = split_train_val(load_part4_dataset())

    param_grid = {
        "mlpclassifier__hidden_layer_sizes": [(32,), (64,)],
        "mlpclassifier__alpha": [0.0001, 0.01],
    }

    search = GridSearchCV(
        estimator=build_neural_network(),
        param_grid=param_grid,
        scoring="neg_log_loss",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=SPLIT_SEED),
        refit=True,
        verbose=1,
    )
    search.fit(train_df[FULL_FEATURES], train_df[TARGET].astype(int))

    scores = search.cv_results_
    cv_results = pd.DataFrame({
        "hidden_units": [
            layers[0] for layers in scores["param_mlpclassifier__hidden_layer_sizes"]
        ],
        "alpha": scores["param_mlpclassifier__alpha"],
        "mean_cv_log_loss": -scores["mean_test_score"],
        "std_cv_log_loss": scores["std_test_score"],
    }).sort_values("mean_cv_log_loss", ignore_index=True)

    best_model = search.best_estimator_
    validation_results = evaluate_neural_network(
        best_model, validation_df, log_to_wandb, cv_results
    )

    return best_model, cv_results, validation_results

def compare_network_features(full_model):
    """Compare the fitted 19-feature network with a new 13-feature network."""
    train_df, validation_df = split_train_val(load_part4_dataset())
    y_train = train_df[TARGET].astype(int)
    y_validation = validation_df[TARGET].astype(int)

    # Train only the new model, using the same settings as the full model.
    reduced_model = build_neural_network(hidden_units=32, alpha=0.0001)
    reduced_model.fit(train_df[SHAP_FEATURES], y_train)

    probabilities = {
        "Neural Network - 19 features": full_model.predict_proba(
            validation_df[FULL_FEATURES]
        )[:, 1],
        "Neural Network - 13 SHAP features": reduced_model.predict_proba(
            validation_df[SHAP_FEATURES]
        )[:, 1],
    }

    results = metrics_table(y_validation, probabilities)
    return reduced_model, results