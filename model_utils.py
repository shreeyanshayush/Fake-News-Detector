"""
Helpers for introspecting the trained pipeline, which now combines TF-IDF
text features with numeric stylistic features via FeatureUnion. Used by
diagnose_model.py and app.py's "why flagged?" explain endpoint.
"""
import numpy as np


def get_features_step(pipeline):
    """Return the fitted FeatureUnion step ('features') from the pipeline."""
    return pipeline.named_steps.get("features")


def get_combined_feature_names(pipeline):
    """Feature names in the same order FeatureUnion concatenates them."""
    features_step = get_features_step(pipeline)
    if features_step is None:
        return None
    names = []
    for name, transformer in features_step.transformer_list:
        if hasattr(transformer, "get_feature_names_out"):
            names.extend(transformer.get_feature_names_out())
    return np.array(names)


def get_linear_coef(clf):
    """
    Return a 1D array of per-feature coefficients for linear-ish classifiers,
    or None if the model doesn't expose one we can use (e.g. some ensembles).
    Handles LogisticRegression/SGDClassifier directly, and CalibratedClassifierCV
    (used to add predict_proba to LinearSVC) by averaging its inner estimators.
    """
    if hasattr(clf, "coef_"):
        return np.asarray(clf.coef_)[0]

    if hasattr(clf, "calibrated_classifiers_"):
        coefs = []
        for cc in clf.calibrated_classifiers_:
            inner = getattr(cc, "estimator", None) or getattr(cc, "base_estimator", None)
            if inner is not None and hasattr(inner, "coef_"):
                coefs.append(np.asarray(inner.coef_)[0])
        if coefs:
            return np.mean(coefs, axis=0)

    return None


def explain_text(pipeline, text, top_n=8):
    """
    Returns the top_n (word/feature, contribution) pairs driving the model's
    output for this text, or None if the model type doesn't support this.
    Positive contribution -> pushes toward class 1 (real);
    negative -> pushes toward class 0 (fake).
    """
    features_step = get_features_step(pipeline)
    clf = pipeline.named_steps.get("clf")
    if features_step is None or clf is None:
        return None

    coef = get_linear_coef(clf)
    if coef is None:
        return None

    feature_names = get_combined_feature_names(pipeline)
    vec = features_step.transform([text])
    vec = vec.toarray()[0] if hasattr(vec, "toarray") else np.asarray(vec)[0]

    contributions = [
        (feature_names[i], float(vec[i]) * float(coef[i]))
        for i in np.nonzero(vec)[0]
    ]
    contributions.sort(key=lambda x: abs(x[1]), reverse=True)
    return contributions[:top_n]
