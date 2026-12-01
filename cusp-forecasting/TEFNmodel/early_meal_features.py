"""Nutrition signals available from meal-start images or time-stamped plans."""

from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from run_cgmacros_external import MEMBER
from TEFNmodel.cgmacros_features import MEAL_TYPES, normalise_meal_types


MEAL_NUTRIENTS = ("calories", "carbs", "protein", "fat", "fiber")
IDENTITY = ["subject_id", "meal_at"]


def parse_local_time(values, field):
    parsed = pd.to_datetime(values, format="mixed", errors="raise")
    if not pd.api.types.is_datetime64_dtype(parsed.dtype) or parsed.isna().any():
        raise ValueError(f"{field} requires complete timestamps on the CGMacros local time axis")
    return parsed


def read_plans(path):
    rows = pd.read_csv(path, dtype={"subject_id": "string", "meal_type": "string"})
    required = {"subject_id", "logged_at", "meal_at", "meal_type", *MEAL_NUTRIENTS}
    if not required.issubset(rows):
        raise ValueError(f"Meal plan CSV is missing fields: {sorted(required - set(rows))}")
    rows["subject_id"] = rows["subject_id"].str.strip().str.lower()
    if not rows.subject_id.str.fullmatch(r"cgmacros-\d{3}").fillna(False).all():
        raise ValueError("Use CGMacros IDs such as cgmacros-001")
    for field in ("logged_at", "meal_at"):
        rows[field] = parse_local_time(rows[field], field)
    rows["meal_type"] = normalise_meal_types(rows["meal_type"]).reindex(rows.index)
    if rows.meal_type.isna().any():
        raise ValueError("Meal types are breakfast, lunch, dinner or snack")
    nutrient_frame = rows[list(MEAL_NUTRIENTS)].apply(pd.to_numeric, errors="raise")
    if np.isinf(nutrient_frame.to_numpy()).any() or nutrient_frame.lt(0).any().any():
        raise ValueError("Meal plan quantities must be finite and nonnegative")
    if not nutrient_frame.notna().any(axis=1).all():
        raise ValueError("Each meal plan requires at least one estimated nutrient")
    rows[list(MEAL_NUTRIENTS)] = nutrient_frame
    if rows.duplicated([*IDENTITY, "logged_at"]).any():
        raise ValueError("Duplicate updates for the same meal and logging timestamp")
    return rows.sort_values(["subject_id", "meal_at", "logged_at"])


def meal_training_targets(archive_path, training_people):
    frames = []
    with ZipFile(archive_path) as archive:
        for member in archive.namelist():
            match = MEMBER.fullmatch(member)
            if not match or f"cgmacros-{match[1]}" not in training_people:
                continue
            with archive.open(member) as file:
                frame = pd.read_csv(file, usecols=["Timestamp", "Meal Type", *[n.title() for n in MEAL_NUTRIENTS]])
            frame.columns = frame.columns.str.lower()
            index = normalise_meal_types(frame["meal type"]).index
            target = frame.loc[index, list(MEAL_NUTRIENTS)].apply(pd.to_numeric, errors="coerce")
            target["subject_id"] = f"cgmacros-{match[1]}"
            target["meal_at"] = parse_local_time(frame.loc[index, "timestamp"], "Timestamp")
            frames.append(target)
    if not frames:
        raise ValueError("No training participant nutrition targets found")
    return pd.concat(frames, ignore_index=True)


def produce_photo_estimates(cache_path, archive_path, training_people):
    """Fit a grouped out-of-fold image estimator for the glucose models' training inputs."""
    with np.load(cache_path, allow_pickle=False) as cache:
        images = np.asarray(cache["embeddings"], dtype=np.float32)
        meals = pd.DataFrame({"subject_id": cache["subject_id"], "meal_at": cache["meal_at"],
                              "meal_type": cache["meal_type"]})
    meals["meal_at"] = parse_local_time(meals["meal_at"], "meal_at")
    if (images.ndim != 2 or len(images) != len(meals) or not np.isfinite(images).all()
            or meals.duplicated(IDENTITY).any()):
        raise ValueError("Invalid meal-start image embeddings or duplicate meal keys")
    encoded_types = np.column_stack([meals.meal_type.eq(t).to_numpy(dtype=float) for t in MEAL_TYPES])
    features = np.column_stack([images, encoded_types])
    labels = meal_training_targets(archive_path, set(training_people))
    actual = meals.merge(labels, on=IDENTITY, how="left", validate="one_to_one")[list(MEAL_NUTRIENTS)].to_numpy()
    training = np.flatnonzero(meals.subject_id.isin(training_people))
    outside = np.flatnonzero(~meals.subject_id.isin(training_people))
    groups = meals.subject_id.to_numpy()
    fold_count = min(5, len(set(groups[training])))
    if fold_count < 2:
        raise ValueError("At least two training participants with meal-start photos are required")

    estimates = np.empty_like(actual)

    def predict(fit_rows, pred_rows):
        fit_rows = fit_rows[np.isfinite(actual[fit_rows]).all(axis=1)]
        if len(fit_rows) < 2:
            raise ValueError("Too few complete nutrition labels to fit an early photo estimator")
        image_columns = slice(0, images.shape[1])
        type_columns = slice(images.shape[1], features.shape[1])
        reducer = ColumnTransformer([
            ("image", make_pipeline(StandardScaler(), PCA(n_components=min(12, len(fit_rows) - 1, images.shape[1]),
              whiten=True, svd_solver="randomized", random_state=42)), image_columns),
            ("meal_type", "passthrough", type_columns),
        ])
        model = make_pipeline(reducer, Ridge(alpha=20.0))
        model.fit(features[fit_rows], actual[fit_rows])
        estimates[pred_rows] = np.maximum(model.predict(features[pred_rows]), 0.0)

    for fit_idx, pred_idx in GroupKFold(n_splits=fold_count).split(training, groups=groups[training]):
        predict(training[fit_idx], training[pred_idx])
    if len(outside):
        predict(training, outside)
    for i, field in enumerate(MEAL_NUTRIENTS):
        meals[field] = estimates[:, i]
    return meals, {"photo_estimate_count": len(meals), "photo_training_meals": len(training),
                   "photo_folds": fold_count}


def align_early_meals(times, photo_estimates, plans):
    fields = [f"meal_early_{name}" for name in MEAL_NUTRIENTS]
    fields.extend(f"meal_early_{kind}" for kind in MEAL_TYPES)
    fields.extend(["meal_early_minutes_since_meal", "meal_early_from_plan", "meal_early_from_photo"])
    frame = pd.DataFrame(np.nan, index=times, columns=fields)
    flags = ["meal_early_from_plan", "meal_early_from_photo"]
    frame[flags] = 0.0
    reference = pd.Series(pd.NaT, index=times, dtype=times.dtype)
    if not photo_estimates.empty:
        values = photo_estimates.set_index("meal_at").sort_index()
        current = values.reindex(times, method="ffill", tolerance=pd.Timedelta("4h"))
        reference = pd.Series(values.index, index=values.index).reindex(
            times, method="ffill", tolerance=pd.Timedelta("4h"))
        frame[[f"meal_early_{name}" for name in MEAL_NUTRIENTS]] = current[list(MEAL_NUTRIENTS)].to_numpy()
        for kind in MEAL_TYPES:
            frame[f"meal_early_{kind}"] = current.meal_type.eq(kind).where(reference.notna()).astype(float)
        frame["meal_early_minutes_since_meal"] = (times.to_series() - reference).dt.total_seconds() / 60
        frame["meal_early_from_photo"] = reference.notna().astype(float)

    for meal in plans.itertuples(index=False):
        visible = max(meal.logged_at, meal.meal_at - pd.Timedelta("60min"))
        active = ((times >= visible) & (times <= meal.meal_at + pd.Timedelta("4h"))
                  & (reference.isna().to_numpy() | reference.le(meal.meal_at).to_numpy()))
        reference.loc[active] = meal.meal_at
        for name in MEAL_NUTRIENTS:
            frame.loc[active, f"meal_early_{name}"] = getattr(meal, name)
        for kind in MEAL_TYPES:
            frame.loc[active, f"meal_early_{kind}"] = float(meal.meal_type == kind)
        frame.loc[active, "meal_early_minutes_since_meal"] = (
            times[active] - meal.meal_at).total_seconds() / 60
        frame.loc[active, flags] = [1., 0.]
    return frame


def add_early_meals(grids, archive, training_people, photo_cache=None, plans_path=None):
    photo_estimates, plans = pd.DataFrame(), pd.DataFrame()
    audit = {"photo_estimate_count": 0}
    if photo_cache is not None:
        photo_estimates, audit = produce_photo_estimates(photo_cache, archive, training_people)
    if plans_path is not None:
        plans = read_plans(plans_path)
        people = {name.split("-segment-")[0] for name in grids}
        unmatched = set(plans.subject_id) - people
        if unmatched:
            raise ValueError(f"Meal plans reference IDs outside this archive: {sorted(unmatched)}")
    pictures = {key: frame for key, frame in photo_estimates.groupby("subject_id")} if not photo_estimates.empty else {}
    planned = {key: frame for key, frame in plans.groupby("subject_id")} if not plans.empty else {}
    output = {}
    for key, grid in grids.items():
        person = key.split("-segment-")[0]
        extra = align_early_meals(grid.index, pictures.get(person, pd.DataFrame()),
                                 planned.get(person, pd.DataFrame()))
        # A later meal-start event supersedes any older photo. A completed
        # intake report supersedes the current photo estimate at its timestamp.
        photo = extra["meal_early_from_photo"].eq(1)
        current = np.isclose(extra["meal_early_minutes_since_meal"], grid["minutes_since_meal"])
        confirmed = grid["_current_meal_nutrition_confirmed"]
        expired = photo & (~current | confirmed)
        extra.loc[expired, extra.columns.difference(["meal_early_from_plan", "meal_early_from_photo"])] = np.nan
        extra.loc[expired, "meal_early_from_photo"] = 0.0
        output[key] = grid.join(extra)
    audit["planned_records"] = len(plans)
    return output, audit
