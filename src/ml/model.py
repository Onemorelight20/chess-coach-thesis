import os

import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb

from src.features.extractor import FEATURE_NAMES, WEAKNESS_CANDIDATES, DISPLAY_NAMES
from src.ml import build_shap_reference

MODEL_PREFIX = "xgboost_elo_"

# Quantiles of the first-vs-second margin over blitz split halves
# (results/rule_improvements.json, abstain_curve): the share of players whose
# margin is at least this large. Used only to phrase how unusual a margin is.
# Порогові відриви за квантилями розподілу на blitz (rule_improvements_oof.json, abstain_curve — протокол без витоку; змішана модель, 2026-09-19)
MARGIN_QUANTILES = ((0.844, 0.10), (0.515, 0.25), (0.257, 0.50))


def margin_quantile(margin):
    """Smallest share of players with a margin at least as large, or None."""
    if margin is None or not np.isfinite(margin):
        return None
    for thr, share in MARGIN_QUANTILES:
        if margin >= thr:
            return share
    return 1.0


def _pool_of_path(path):
    """`.../xgboost_elo_blitz.json` -> `blitz`; None for a custom model path."""
    if not path:
        return None
    stem = os.path.splitext(os.path.basename(path))[0]
    return stem[len(MODEL_PREFIX):] if stem.startswith(MODEL_PREFIX) else None


class ELOModel:
    def __init__(self, pool: str = None, model_path: str = None):
        """
        Load the trained XGBoost Elo regressor: pool-specific model first, then
        blitz (largest pool), then a clearly-flagged mock. There is deliberately
        no mixed-pool model, since Elo is not comparable across time controls.
        """
        base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
        candidates = []
        if model_path:
            candidates.append(model_path)
        if pool:
            candidates.append(os.path.join(base, f"xgboost_elo_{pool}.json"))
        candidates.append(os.path.join(base, "xgboost_elo_blitz.json"))

        self.pool = pool
        loaded = next((p for p in candidates
                       if os.path.exists(p) and os.path.exists(p.replace(".json", "_features.pkl"))),
                      None)
        if loaded:
            print(f"Loading trained XGBoost model from {loaded}...")
            self.model = xgb.XGBRegressor()
            self.model.load_model(loaded)
            self.feature_names = joblib.load(loaded.replace(".json", "_features.pkl"))
            self.model_path = loaded
            self.is_mock = False
        else:
            print("WARNING: Trained model not found. Using mock model for demonstration.")
            self._initialize_mock_model()
            self.model_path = None
            self.is_mock = True

        self.explainer = shap.TreeExplainer(self.model)
        # Key the reference off the model that was actually LOADED, not the one
        # requested: with no pool-specific model we fall back to blitz above, and
        # z-scoring blitz contributions against another pool's population
        # statistics would silently name the wrong training areas.
        self.loaded_pool = _pool_of_path(self.model_path) or pool
        self._shap_reference = (None if self.is_mock
                                else build_shap_reference.load(self.loaded_pool))

    def _initialize_mock_model(self):
        self.feature_names = list(FEATURE_NAMES)
        rng = np.random.default_rng(42)
        X = pd.DataFrame(rng.random((300, len(self.feature_names))) * 100,
                         columns=self.feature_names)
        # Plausible direction only; this model is never used for real numbers.
        y = (2200
             - 4.0 * X["acpl"]
             - 3.0 * X["endgame_acpl"]
             - 2.5 * X["middlegame_acpl"]
             - 1.5 * X["mistake_rate"]
             + rng.normal(0, 60, len(X)))
        self.model = xgb.XGBRegressor(n_estimators=60, max_depth=3, random_state=42)
        self.model.fit(X, y)

    def predict_and_explain(self, features: dict, k: int = 3, on_stage=None) -> dict:
        """
        Predict Elo and name the training category.

        The category is NOT the raw `argmin` of the SHAP values. Three corrections
        are applied (see build_shap_reference.py and subsection 3.3): candidates
        are limited to features with a training theme whose contribution the model
        links to the prediction in the pedagogical direction (the stored list in
        the pool's reference), and each contribution is standardised against
        players of the same predicted-rating band, so the answer is "where is this
        player unusual for their level" rather than "which feature has the largest
        raw contribution". Without a
        USABLE reference the method falls back to the raw rule and says so in
        `weakness_rule` -- a missing file and a file that no longer matches the
        model's features are handled the same way.

        on_stage -- optional callable, called with "shap" once the Elo is predicted
                    and before SHAP runs; the app uses it for its progress bar.
        """
        row = {f: features.get(f, np.nan) for f in self.feature_names}
        x_input = pd.DataFrame([row], columns=self.feature_names)

        predicted_elo = int(round(float(self.model.predict(x_input)[0])))
        if on_stage is not None:
            on_stage("shap")

        shap_values = self.explainer.shap_values(x_input)[0]
        shap_dict = dict(zip(self.feature_names, [float(v) for v in shap_values]))

        ref = self._shap_reference
        scored, rule = {}, "raw-argmin"
        if ref is not None:
            mu, sd = build_shap_reference.stats_at(ref, predicted_elo)
            scored = build_shap_reference.standardised_scores(
                shap_dict, mu, sd, ref["candidates"])
            rule = "band-standardised"
        if not scored:
            # No reference, or one stale enough that none of its candidates
            # survives (renamed features, a reference built for the legacy
            # 21-feature extractor). Ranking an empty dict would raise on
            # `weaknesses[0]`, so take the raw rule instead of failing.
            scored = {c: shap_dict[c] for c in WEAKNESS_CANDIDATES if c in shap_dict}
            scored = scored or dict(shap_dict)
            rule = "raw-argmin"

        # Report the k weakest, not one. Naming a single category throws away a
        # reproducible answer: on split halves of the same player the single top
        # pick repeats 15% of the time under the deployed rule, while the top-3
        # sets share at least one feature 75% of the time -- the halves rank the
        # same problem areas, they just reorder neighbours. Agreement with the
        # deviation-based reference rises the same way (0.51 -> 0.79 at k=3).
        # See subsection 3.3.2.
        ranked = sorted(scored, key=scored.get)[:max(1, k)]
        weaknesses = [{"feature": f,
                       "display": DISPLAY_NAMES.get(f, f),
                       "impact": shap_dict[f],
                       "score": float(scored[f])} for f in ranked]
        top = weaknesses[0]

        # Margin between the first and second standardised score. It is the only
        # per-player signal of reliability the rule has: test-retest kappa rises
        # monotonically with it (0.056 over all players -> 0.116 for the tenth
        # with the largest margin, subsection 3.3.5), though it stays low.
        ordered = sorted(scored.values())
        margin = float(ordered[1] - ordered[0]) if len(ordered) > 1 else float("nan")

        return {
            "predicted_elo": predicted_elo,
            "shap_values": shap_dict,
            "weaknesses": weaknesses,
            "weakest_feature": top["feature"],
            "weakest_display": top["display"],
            "weakest_impact": top["impact"],
            "weakest_score": top["score"],
            "weakest_margin": margin,
            "margin_quantile": margin_quantile(margin) if rule == "band-standardised" else None,
            "weakness_rule": rule,
            "is_mock": self.is_mock,
        }
