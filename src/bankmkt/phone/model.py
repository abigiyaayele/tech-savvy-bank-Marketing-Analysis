"""Rank customers by how likely they are to subscribe, and test the ranking honestly."""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

CUSTOMER = ["age", "job", "marital", "education", "default", "housing", "loan"]
HISTORY = ["previous", "poutcome"]
PLANNED_CALL = ["contact", "day_of_week"]
ECONOMY = ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]
# Known only once the call, or the whole series of calls, is over. Never model inputs.
AFTER_THE_FACT = ["duration", "campaign"]

SELECTION_START, TEST_START = "2009-03", "2010-01"
CAPACITY = 0.2
MIN_MONTH_CUSTOMERS = 100


@dataclass(frozen=True)
class Candidate:
    name: str
    features: list[str]
    kind: str  # "logistic" or "boosting"
    strength: float  # logistic: penalty; boosting: learning rate


def candidates() -> list[Candidate]:
    feature_sets = {
        "customer": CUSTOMER,
        "customer + history": CUSTOMER + HISTORY,
        "customer + history + planned call": CUSTOMER + HISTORY + PLANNED_CALL,
        "all of these + economy": CUSTOMER + HISTORY + PLANNED_CALL + ECONOMY,
    }
    settings = [("logistic", 1.0), ("logistic", 30.0), ("boosting", 0.03), ("boosting", 0.1)]
    return [
        Candidate(name, features, kind, strength)
        for name, features in feature_sets.items()
        for kind, strength in settings
    ]


def build(candidate: Candidate) -> Pipeline:
    numeric = [c for c in candidate.features if c in {"age", "previous", *ECONOMY, *AFTER_THE_FACT}]
    text = [c for c in candidate.features if c not in numeric]
    encode = OneHotEncoder(handle_unknown="ignore", min_frequency=30, sparse_output=False)
    prepare = ColumnTransformer([("text", encode, text), ("numeric", StandardScaler(), numeric)])
    if candidate.kind == "logistic":
        estimator = LogisticRegression(alpha=candidate.strength, max_iter=2000)
    elif candidate.kind == "boosting":
        estimator = HistGradientBoostingClassifier(
            learning_rate=candidate.strength,
            max_iter=100,
            max_leaf_nodes=15,
            min_samples_leaf=50,
            random_state=0,
        )
    else:
        raise ValueError(f"Unknown model kind: {candidate.kind}")
    return Pipeline([("prepare", prepare), ("model", estimator)])


def score_forward(frame: pd.DataFrame, candidate: Candidate, start: str, end: str) -> pd.Series:
    """Score each month with a model trained only on earlier months."""
    scores = []
    # One thread per fit: the data is small, and several runs side by side would compete.
    with threadpool_limits(1):
        for period in sorted(frame.loc[frame["period"].between(start, end), "period"].unique()):
            past, now = frame[frame["period"] < period], frame[frame["period"] == period]
            fitted = build(candidate).fit(past[candidate.features], past["subscribed"])
            probability = fitted.predict_proba(now[candidate.features])[:, 1]
            scores.append(pd.Series(probability, index=now.index))
    return pd.concat(scores)


def _informative_months(y: pd.Series, period: pd.Series) -> list[np.ndarray]:
    groups = [np.asarray(i) for i in y.groupby(period).indices.values()]
    return [i for i in groups if len(i) >= MIN_MONTH_CUSTOMERS and y.iloc[i].nunique() == 2]


def _auc(y: np.ndarray, score: np.ndarray) -> float:
    positives = y.sum()
    ranks = rankdata(score)[y == 1].sum()
    return float((ranks - positives * (positives + 1) / 2) / (positives * (len(y) - positives)))


def same_month_auc(y: pd.Series, score: pd.Series, period: pd.Series) -> float:
    """Chance that a buyer outranks a non-buyer called in the same month.

    A campaign manager picks among this month's customers. An ordinary AUC also rewards a model
    for knowing which month it is, which does not help with that choice.
    """
    y_values, scores = y.to_numpy(), score.loc[y.index].to_numpy()
    months = _informative_months(y, period.loc[y.index])
    pairs = [y_values[i].sum() * (len(i) - y_values[i].sum()) for i in months]
    return float(np.average([_auc(y_values[i], scores[i]) for i in months], weights=pairs))


def sales_lift(
    y: pd.Series, score: pd.Series, period: pd.Series, capacity: float = CAPACITY
) -> float:
    """Sales from calling the top share each month, relative to calling at random.

    Customers with equal scores share the remaining places, so ties cannot flatter a model.
    """
    y_values, scores = y.to_numpy(), score.loc[y.index].to_numpy()
    found = expected = 0.0
    for i in _informative_months(y, period.loc[y.index]):
        places = capacity * len(i)
        cutoff = np.sort(scores[i])[::-1][int(np.ceil(places)) - 1]
        above, tied = scores[i] > cutoff, scores[i] == cutoff
        share = (places - above.sum()) / tied.sum()
        found += y_values[i][above].sum() + share * y_values[i][tied].sum()
        expected += capacity * y_values[i].sum()
    return found / expected


def bootstrap(
    y: pd.Series,
    scores: dict[str, pd.Series],
    period: pd.Series,
    rounds: int = 500,
    seed: int = 0,
) -> dict[str, pd.DataFrame]:
    """Resample customers inside each month, using the same samples for every score.

    Sharing samples lets the difference between two rankings be judged directly.
    """
    generator = np.random.default_rng(seed)
    period = period.loc[y.index]
    months = list(period.groupby(period).indices.values())
    aucs: dict[str, list[float]] = {name: [] for name in scores}
    lifts: dict[str, list[float]] = {name: [] for name in scores}
    for _ in range(rounds):
        chosen = np.concatenate([generator.choice(i, len(i)) for i in months])
        ys, ps = (v.iloc[chosen].reset_index(drop=True) for v in (y, period))
        for name, score in scores.items():
            sampled = score.loc[y.index].iloc[chosen].reset_index(drop=True)
            aucs[name].append(same_month_auc(ys, sampled, ps))
            lifts[name].append(sales_lift(ys, sampled, ps))
    return {"same_month_auc": pd.DataFrame(aucs), "sales_lift": pd.DataFrame(lifts)}


def _range(values: pd.Series) -> list[float]:
    return [float(v) for v in values.quantile([0.025, 0.975])]


def select(frame: pd.DataFrame, options: Iterable[Candidate]) -> tuple[Candidate, pd.DataFrame]:
    """Choose a model on 2009 only, so the 2010 test stays untouched."""
    options = list(options)
    end = "2009-12"
    truth = frame[frame["period"].between(SELECTION_START, end)]["subscribed"]
    scored = Parallel(n_jobs=-1)(
        delayed(score_forward)(frame, option, SELECTION_START, end) for option in options
    )
    table = pd.DataFrame(
        [
            {
                "features": option.name,
                "model": option.kind,
                "strength": option.strength,
                "same_month_auc": same_month_auc(truth, scores, frame["period"]),
                "sales_lift": sales_lift(truth, scores, frame["period"]),
            }
            for option, scores in zip(options, scored, strict=True)
        ]
    )
    return options[int(table["same_month_auc"].to_numpy().argmax())], table


def repeat_buyers_first(frame: pd.DataFrame) -> pd.Series:
    """The simple rule a model must beat: call earlier buyers first, earlier refusers last."""
    return frame["poutcome"].map({"success": 2.0, "nonexistent": 1.0, "failure": 0.0})


def rank_by_rule(customers: pd.DataFrame) -> pd.DataFrame:
    """Put customers in calling order with the simple rule."""
    if "poutcome" not in customers.columns:
        raise ValueError("Missing columns: ['poutcome']")
    score = repeat_buyers_first(customers)
    if score.isna().any():
        raise ValueError("poutcome must be success, nonexistent or failure")
    return _in_order(customers, score)


def _in_order(customers: pd.DataFrame, score: pd.Series) -> pd.DataFrame:
    ranked = customers.assign(score=score).sort_values("score", ascending=False, kind="stable")
    ranked.insert(0, "call_order", range(1, len(ranked) + 1))
    return ranked


def evaluate_test_year(frame: pd.DataFrame, chosen: Candidate) -> tuple[dict, pd.DataFrame]:
    """Score 2010 once with the chosen model, beside the simple rule."""
    test = frame[frame["period"] >= TEST_START]
    y, period = test["subscribed"], test["period"]
    scores = {
        "model": score_forward(frame, chosen, TEST_START, test["period"].max()),
        "simple rule": repeat_buyers_first(test),
    }
    samples = bootstrap(y, scores, period)
    results: dict = {
        "customers": len(test),
        "rate": float(y.mean()),
        "mean_predicted": float(scores["model"].mean()),
    }
    for metric, measure in {"same_month_auc": same_month_auc, "sales_lift": sales_lift}.items():
        values = {name: measure(y, score, period) for name, score in scores.items()}
        results[metric] = {
            name: {"value": value, "range": _range(samples[metric][name])}
            for name, value in values.items()
        }
        gap = samples[metric]["model"] - samples[metric]["simple rule"]
        results[metric]["model minus rule"] = {
            "value": values["model"] - values["simple rule"],
            "range": _range(gap),
        }
    predictions = test[["period", *chosen.features, "subscribed"]].assign(
        score=scores["model"], rule=scores["simple rule"]
    )
    return results, predictions


def evaluation_pitfalls(frame: pd.DataFrame) -> pd.DataFrame:
    """Show how the usual shortcuts inflate the score for one unchanged model type."""
    base = CUSTOMER + HISTORY + PLANNED_CALL + ECONOMY
    y = frame["subscribed"]
    rows = []
    for label, features in {"with call duration": [*base, "duration"], "without it": base}.items():
        option = Candidate(label, features, "boosting", 0.1)
        folds = StratifiedKFold(5, shuffle=True, random_state=0)
        mixed = cross_val_predict(
            build(option), frame[features], y, cv=folds, method="predict_proba", n_jobs=-1
        )[:, 1]
        test = frame["period"] >= TEST_START
        rows.append(
            {"inputs": label, "test": "random split", "auc": float(roc_auc_score(y, mixed))}
        )
        forward = score_forward(frame, option, TEST_START, frame["period"].max())
        rows.append(
            {
                "inputs": label,
                "test": "2010, trained on earlier months",
                "auc": float(roc_auc_score(y[test], forward.loc[y[test].index])),
            }
        )
    return pd.DataFrame(rows)


def importance(frame: pd.DataFrame, chosen: Candidate, repeats: int = 20) -> pd.DataFrame:
    """Drop in same-month AUC when one input is shuffled within each month of 2010."""
    train, test = frame[frame["period"] < TEST_START], frame[frame["period"] >= TEST_START]
    fitted = build(chosen).fit(train[chosen.features], train["subscribed"])

    def quality(inputs: pd.DataFrame) -> float:
        score = pd.Series(fitted.predict_proba(inputs)[:, 1], index=inputs.index)
        return same_month_auc(test["subscribed"], score, test["period"])

    base = quality(test[chosen.features])
    generator = np.random.default_rng(0)
    rows = []
    for feature in chosen.features:
        drops = []
        for _ in range(repeats):
            shuffled = test[chosen.features].copy()
            shuffled[feature] = shuffled.groupby(test["period"])[feature].transform(
                lambda s: generator.permutation(s.to_numpy())
            )
            drops.append(base - quality(shuffled))
        rows.append({"input": feature, "auc_drop": np.mean(drops), "spread": np.std(drops)})
    return pd.DataFrame(rows).sort_values("auc_drop", ascending=False, ignore_index=True)


def save(frame: pd.DataFrame, chosen: Candidate, path: Path) -> None:
    """Train on every month and store the model with what is needed to use it safely."""
    fitted = build(chosen).fit(frame[chosen.features], frame["subscribed"])
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": fitted,
            "features": chosen.features,
            "trained_through": frame["period"].max(),
            "sklearn": sklearn.__version__,
        },
        path,
    )


def rank_customers(path: Path, customers: pd.DataFrame) -> pd.DataFrame:
    """Return customers in calling order. Load only model files you created yourself."""
    saved = joblib.load(path)
    if saved["sklearn"] != sklearn.__version__:
        raise RuntimeError(
            f"Model was saved with scikit-learn {saved['sklearn']}, "
            f"this is {sklearn.__version__}. Run the pipeline again."
        )
    if missing := set(saved["features"]) - set(customers.columns):
        raise ValueError(f"Missing columns: {sorted(missing)}")
    inputs = customers[saved["features"]]
    if inputs.empty or inputs.isna().any(axis=None):
        raise ValueError("Need at least one customer and no empty values (use 'unknown')")
    score = saved["pipeline"].predict_proba(inputs)[:, 1]
    return _in_order(customers, pd.Series(score, index=customers.index))
