#Part B: train, compare, tune, evaluate and save refund-risk models.

from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV, RandomizedSearchCV, StratifiedKFold,
    cross_val_score, train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.predict import make_model_input

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/orders_model.csv"
REPORT = ROOT / "docs/modelling_report.md"
MODELS = ROOT / "models"
MARKER = "## Refund Risk Modelling"


def logistic(l1_ratio=0.0):

    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            solver="liblinear", C=1.0, l1_ratio=l1_ratio,
            max_iter=2000, random_state=SEED,
        )),
    ])


def random_forest():

    return RandomForestClassifier(
        n_estimators=150, oob_score=True, bootstrap=True,
        random_state=SEED, n_jobs=1,
    )


def xgboost():

    return XGBClassifier(
        n_estimators=150, max_depth=3, learning_rate=0.1,
        objective="binary:logistic", eval_metric="logloss",
        random_state=SEED, n_jobs=1,
    )


def classification_metrics(y, probability, threshold=0.5):

    # Fixes the positive class at refund_requested = 1.
    predicted = (probability >= threshold).astype(int)
    return {
        "Precision": precision_score(y, predicted, zero_division=0),
        "Recall": recall_score(y, predicted, zero_division=0),
        "F1": f1_score(y, predicted, zero_division=0),
        "ROC AUC": roc_auc_score(y, probability),
    }


def confusion_table(y, probability, threshold=0.5):
    predicted = (probability >= threshold).astype(int)
    return pd.DataFrame(
        confusion_matrix(y, predicted, labels=[0, 1]),
        index=["Actual no refund", "Actual refund"],
        columns=["Predicted no refund", "Predicted refund"],
    )


def save_report(sections):
    # Preserves the existing K-Means analysis.
    previous = REPORT.read_text(encoding="utf-8")
    segmentation = previous.split(MARKER, 1)[0].rstrip()
    if "K-Means Evaluation" not in segmentation:
        raise ValueError("Run python -m src.segments before training.")
    report = "\n\n".join([segmentation, MARKER] + sections) + "\n"
    REPORT.write_text(report, encoding="utf-8")


def main():
    if not REPORT.exists():
        raise FileNotFoundError("Run python -m src.segments first.")

    # B2: Builds the modelling matrix
    orders = pd.read_csv(DATA)
    y = orders["refund_requested"].astype(int)
    segment_categories = sorted(orders["segment"].unique().tolist())
    X = make_model_input(orders, segment_categories)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED,
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    sections = []
    def add(title, body):
        # Prints the evidence that goes into the Markdown report.
        section = f"### {title}\n\n{body}"
        sections.append(section)
        print(section, flush=True)

    counts = pd.DataFrame({
        "Training": y_train.value_counts(),
        "Test": y_test.value_counts(),
    }).reindex([0, 1])
    counts.index = ["No refund (0)", "Refund (1)"]
    counts.loc["Total"] = counts.sum()

    add("B2. Stratified train-test split",
        counts.to_markdown() + "\n\n"
        f"Training refund rate: {y_train.mean():.3%}; "
        f"test refund rate: {y_test.mean():.3%}. "
        "Split: 80/20, random_state=42, stratified on refund_requested. "
        "Segment and distance band are one-hot encoded; IDs and target "
        "are excluded. The raw city field is omitted in favour of city tier.")

    # B3: Compare with a model that never predicts a refund.
    dummy_accuracy = accuracy_score(y_test, np.zeros(len(y_test)))
    add("B3. Always-no-refund baseline",
        f"Test accuracy: {dummy_accuracy:.3%}.\n\n"
        "Accuracy is misleading because no-refund orders dominate the data. "
        "A model can score highly while missing every refund request.")

    # B3/B4: Compare the 3 untuned models using the same CV folds.
    baselines = {
        "Logistic Regression": logistic(),
        "Random Forest": random_forest(),
        "XGBoost": xgboost(),
    }
    baseline_results = []
    for name, model in baselines.items():
        print(f"Training {name}...", flush=True)
        scores = cross_val_score(
            model, X_train, y_train, cv=cv, scoring="roc_auc",
            n_jobs=2, error_score="raise",
        )
        model.fit(X_train, y_train)
        train_auc = roc_auc_score(y_train, model.predict_proba(X_train)[:, 1])
        probability = model.predict_proba(X_test)[:, 1]
        gap = train_auc - scores.mean()
        baseline_results.append({
            "Model": name,
            **classification_metrics(y_test, probability),
            "Training AUC": train_auc,
            "CV AUC mean": scores.mean(),
            "CV AUC std": scores.std(),
            "Train-CV gap": gap,
        })
        add(f"B3/B4. {name} confusion matrix at threshold 0.5",
            confusion_table(y_test, probability).to_markdown())

    baseline_table = pd.DataFrame(baseline_results).set_index("Model")
    # Descriptive heuristic to compare models.
    gap_notes = []
    for name, row in baseline_table.iterrows():
        gap = row["Train-CV gap"]
        interpretation = (
            "suggests substantial overfitting" if gap > 0.05
            else "does not suggest substantial overfitting under this rule"
        )
        gap_notes.append(f"- {name}: gap {gap:.4f}; {interpretation}.")

    add("B4. Baseline model comparison",
        baseline_table.to_markdown(floatfmt=".4f") + "\n\n"
        "All CV scores use five stratified training-only folds. "
        "As a descriptive heuristic, a training-minus-CV AUC gap greater "
        "than 0.05 suggests substantial overfitting.\n" + "\n".join(gap_notes))

    # Select v1 by CV AUC
    baseline_name = baseline_table["CV AUC mean"].idxmax()
    baseline_model = baselines[baseline_name]

    # B5: Tunes the two ensembles on the training set only
    # Grid search uses 3 * 3 = 9 parameter combinations
    grid = GridSearchCV(
        random_forest(),
        param_grid={
            "max_depth": [5, 10, None],
            "min_samples_leaf": [1, 3, 6],
        },
        cv=cv, scoring="roc_auc", n_jobs=2, refit=True,
        error_score="raise",
    )

    # Random search samples exactly 9 of 81 possible combinations.
    random_search = RandomizedSearchCV(
        xgboost(),
        param_distributions={
            "n_estimators": [100, 150, 200],
            "max_depth": [2, 3, 5],
            "learning_rate": [0.03, 0.1, 0.2],
            "subsample": [0.7, 0.85, 1.0],
        },
        n_iter=9, random_state=SEED, cv=cv, scoring="roc_auc",
        n_jobs=2, refit=True, error_score="raise",
    )
    searches = {"Random Forest": grid, "XGBoost": random_search}
    tuning_rows = []
    for name, search in searches.items():
        print(f"Tuning {name}...", flush=True)
        search.fit(X_train, y_train)
        probability = search.best_estimator_.predict_proba(X_test)[:, 1]
        tuning_rows.append({
            "Model": name,
            "Combinations": len(search.cv_results_["params"]),
            "Best parameters": str(search.best_params_),
            "CV AUC": search.best_score_,
            **classification_metrics(y_test, probability),
        })
        add(f"B5. Tuned {name} confusion matrix at threshold 0.5",
            confusion_table(y_test, probability).to_markdown())

    tuned = pd.DataFrame(tuning_rows).set_index("Model")
    # Champion choice is based exclusively on training set CV ROC AUC
    champion_name = tuned["CV AUC"].idxmax()
    champion = searches[champion_name].best_estimator_
    probability = champion.predict_proba(X_test)[:, 1]

    add("B5. Hyperparameter tuning",
        "ROC AUC is used because it evaluates ranking of positive and "
        "negative cases across thresholds, rather than rewarding majority-"
        "class predictions. Both searches use the same five training-only folds.\n\n"
        + tuned.to_markdown(floatfmt=".4f") + "\n\n"
        f"Best untuned baseline (v1): {baseline_name}. "
        f"Champion (v2): {champion_name}, selected by CV AUC, not test AUC.")

    # B6: The one explicit exception
    threshold_rows = []
    for threshold in [0.2, 0.3, 0.4, 0.5]:
        predicted = (probability >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(
            y_test, predicted, labels=[0, 1]
        ).ravel()
        metrics = classification_metrics(y_test, probability, threshold)
        threshold_rows.append({
            "Threshold": threshold, "TN": tn, "FP": fp, "FN": fn, "TP": tp,
            "Precision": metrics["Precision"], "Recall": metrics["Recall"],
            "F1": metrics["F1"], "Cost (INR)": int(fp * 15 + fn * 120),
        })
    costs = pd.DataFrame(threshold_rows)

    winner = costs.sort_values(["Cost (INR)", "Threshold"]).iloc[0]
    threshold = float(winner["Threshold"])
    add("B6. Cost-based decision threshold",
        costs.to_markdown(index=False, floatfmt=".4f") + "\n\n"
        f"RISK_THRESHOLD = {threshold}; minimum test cost = "
        f"INR {int(winner['Cost (INR)'])}. Cost = 15 * FP + 120 * FN. "
        "Equal-cost ties use the lower threshold.\n\n"
        "The threshold was chosen on the test set as explicitly required; "
        "its reported cost and threshold-dependent metrics may therefore "
        "be optimistic and require confirmation on independent future data.")

    # B7: L2 versus L1 with the same data
    l2 = baselines["Logistic Regression"]
    l1 = logistic(l1_ratio=1.0).fit(X_train, y_train)
    l2_coef = l2.named_steps["model"].coef_.ravel()
    l1_coef = l1.named_steps["model"].coef_.ravel()
    removed = X.columns[l1_coef == 0].tolist()
    regularization = pd.DataFrame([
        {"Penalty": "L2", "Exactly zero": int((l2_coef == 0).sum())},
        {"Penalty": "L1", "Exactly zero": int((l1_coef == 0).sum())},
    ])
    add("B7. Logistic regression regularization",
        "Both use C=1, the liblinear solver and training-only standardization.\n\n"
        + regularization.to_markdown(index=False) + "\n\n"
        "Features with exactly zero L1 coefficients: "
        + (", ".join(removed) if removed else "None") + ".")

    # Uses the untuned Random Forest for both interpretation methods
    rf = baselines["Random Forest"]
    impurity = pd.Series(rf.feature_importances_, index=X.columns)
    top10 = impurity.nlargest(10)
    perm = permutation_importance(
        rf, X_test, y_test, scoring="roc_auc", n_repeats=10,
        random_state=SEED, n_jobs=2,
    )
    importance = pd.DataFrame({
        "Impurity importance": top10,
        "Permutation AUC decrease": pd.Series(
            perm.importances_mean, index=X.columns
        ).loc[top10.index],
        "Permutation std": pd.Series(
            perm.importances_std, index=X.columns
        ).loc[top10.index],
    })

    weak = importance.index[
        (importance["Permutation AUC decrease"] <= 0.001)
        | (importance["Permutation AUC decrease"] <= importance["Permutation std"])
    ].tolist()
    credible = {"delay_min", "delay_ratio", "actual_delivery_min",
                "restaurant_rating", "items_count"}
    recognised = [name for name in top10.index if name in credible]
    if recognised:
        business = (
            f"{', '.join(recognised)} have plausible links to delivery "
            "delays, food quality or order complexity. "
            "The remaining rankings should not be treated as causal, "
            "because continuous or correlated features can receive high impurity importance."
        )
    else:
        business = (
            "The top features do not include the main expected delay, "
            "rating or item-count signals. Their business relevance therefore "
            "requires further investigation rather than relying on impurity rankings."
        )
    add("B7. Random Forest interpretation",
        f"Out-of-bag accuracy (oob_score_): {rf.oob_score_:.4f}.\n\n"
        + top10.rename("Impurity importance").to_frame().to_markdown(floatfmt=".6f")
        + "\n\n" + business + "\n\n"
        "Permutation importance on the same ten features, measured as the "
        "decrease in test ROC AUC over ten repeats:\n\n"
        + importance[["Permutation AUC decrease", "Permutation std"]]
        .to_markdown(floatfmt=".6f")
        + "\n\nFeatures without clear independent signal under the "
        "descriptive rule (mean decrease <= 0.001 or <= one standard "
        "deviation): " + (", ".join(weak) if weak else "None")
        + ". Correlated predictors can mask permutation importance; "
        "these results are for reporting only, not feature selection.")

    # B8: Evaluate the champion at the chosen operating threshold.
    groups = orders.loc[X_test.index, "city_tier"].to_numpy()
    actual = y_test.to_numpy()
    predicted = (probability >= threshold).astype(int)
    fairness_rows = []
    for group in ["Metro", "Tier-2"]:
        mask = groups == group
        yy, pp = actual[mask], predicted[mask]
        tn, fp, fn, tp = confusion_matrix(yy, pp, labels=[0, 1]).ravel()
        fairness_rows.append({
            "Group": group,
            "Sample size": int(mask.sum()),
            "Actual positives": int(yy.sum()),
            "Predicted risky share": pp.mean(),
            "Recall": recall_score(yy, pp, zero_division=0),
            "Precision": precision_score(yy, pp, zero_division=0),
            "False positive rate": fp / (fp + tn),
        })
    fairness = pd.DataFrame(fairness_rows).set_index("Group")
    fair_metrics = ["Predicted risky share", "Recall", "Precision",
                    "False positive rate"]
    gaps = (fairness.loc["Metro", fair_metrics]
            - fairness.loc["Tier-2", fair_metrics]).abs()
    gap_table = pd.DataFrame({
        "Absolute gap": gaps,
        "Judgement (10 percentage point tolerance)":
            ["Provisionally acceptable" if x <= 0.10 else "Not acceptable"
             for x in gaps],
    })
    add("B8. City-tier fairness assessment",
        fairness.to_markdown(floatfmt=".4f") + "\n\n"
        + gap_table.to_markdown(floatfmt=".4f") + "\n\n"
        "Risk share checks demographic parity; recall and false positive "
        "rate check equalized odds, while precision is predictive parity. "
        "A 10-percentage-point tolerance is a provisional judgement, not "
        "an institutional or statistical guarantee. "
        "If a gap is unacceptable, try reweighting underrepresented "
        "city-tier/target combinations during training and verify the result "
        "on a new independent validation set. The small Tier-2 positive count "
        "makes these estimates indicative only.")

    # B9: Store estimators with the feature schema required for inference.
    MODELS.mkdir(exist_ok=True)
    registry = []
    for version, name, estimator, cutoff, key_params in [
        ("v1", baseline_name, baseline_model, 0.5, {
            "Logistic Regression": {"C": 1, "solver": "liblinear", "L2": True},
            "Random Forest": {"n_estimators": 150, "oob_score": True},
            "XGBoost": {"n_estimators": 150, "max_depth": 3,
                        "learning_rate": 0.1},
        }[baseline_name]),
        ("v2", champion_name, champion, threshold,
         searches[champion_name].best_params_),
    ]:
        file = f"model_{version}.pkl"
        joblib.dump({
            "model": estimator,
            "feature_columns": X.columns.tolist(),
            "segment_categories": segment_categories,
            "risk_threshold": cutoff,
        }, MODELS / file, compress=3)

        metrics = classification_metrics(
            y_test, estimator.predict_proba(X_test)[:, 1], cutoff
        )
        registry.append({
            "Version": version, "File": file,
            "Training data": "data/processed/orders_model.csv (80% split)",
            "Model": name, "Key hyperparameters": str(key_params),
            "Threshold": cutoff, "Test ROC AUC": metrics["ROC AUC"],
            "Test F1": metrics["F1"], "Date": date.today().isoformat(),
        })

    registry_table = pd.DataFrame(registry).to_markdown(index=False, floatfmt=".4f")
    (MODELS / "model_registry.md").write_text(
        "# Model Registry\n\n" + registry_table
        + "\n\nF1 is measured at each version's stated threshold. "
        "Version v2 uses the threshold selected on the test set.\n",
        encoding="utf-8",
    )
    add("B9. Model versioning", registry_table)
    save_report(sections)
    print(f"\nTraining complete. Set RISK_THRESHOLD = {threshold} in src/predict.py.")


if __name__ == "__main__":
    main()
