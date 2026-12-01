"""Build causal CGMacros inputs from the PhysioNet archive."""

from io import BytesIO
from pathlib import PurePosixPath
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from run_cgmacros_external import MEMBER, recover_dexcom_segments


MEAL_TYPES = ("breakfast", "lunch", "dinner", "snack")
NUTRIENTS = ("calories", "carbs", "protein", "fat", "fiber", "amount consumed", "sugar")
WEARABLES = {
    "hr": "hr", "calories (activity)": "activity_kcal", "mets": "met_x10",
    "intensity": "intensity", "steps": "steps",
}
PHOTO_FEATURES = ("r", "g", "b", "r_sd", "g_sd", "b_sd", "saturation", "edge")


def numeric(frame, name):
    if name not in frame:
        return pd.Series(np.nan, index=frame.index)
    return pd.to_numeric(frame[name], errors="coerce")


def photo_statistics(archive, member):
    with Image.open(BytesIO(archive.read(member))) as image:
        image.draft("RGB", (64, 64))
        image = ImageOps.exif_transpose(image).convert("RGB").resize((64, 64))
        values = np.asarray(image, dtype=np.float32) / 255
    colour = values.reshape(-1, 3)
    edges = np.abs(np.diff(values.mean(axis=2), axis=1)).mean()
    return np.r_[colour.mean(0), colour.std(0), np.ptp(colour, axis=1).mean(), edges]


def map_photos(archive, participant, paths, members):
    records = {}
    for time, path in paths.dropna().items():
        filename = PurePosixPath(str(path).replace("\\", "/")).name
        member = members.get((participant, filename.casefold()))
        if member:
            try:
                records[time] = photo_statistics(archive, member)
            except OSError:
                continue
    photos = pd.DataFrame.from_dict(records, orient="index").reindex(columns=range(len(PHOTO_FEATURES)))
    photos.columns = [f"photo_{name}" for name in PHOTO_FEATURES]
    photos.index = pd.DatetimeIndex(photos.index)
    return photos.sort_index()


def normalise_meal_types(values):
    meals = values.astype("string").str.strip().str.casefold()
    meals = meals.str.replace(r"^snacks?(?:\s+\d+)?$", "snack", regex=True)
    return meals[meals.isin(MEAL_TYPES)]


def meal_features(frame, photos):
    meals = normalise_meal_types(frame["meal type"])
    times = frame.index
    types = meals.reindex(times)
    last = pd.Series(meals.index, index=meals.index).reindex(times).ffill()
    age = (times.to_series() - last).dt.total_seconds() / 60
    result = {"meal_minutes_since": age.clip(upper=360)}
    for type_ in MEAL_TYPES:
        marks = types.eq(type_).fillna(False).astype(float)
        result[f"meal_{type_}_count_180m"] = marks.rolling("180min").sum()
        result[f"meal_last_{type_}"] = (types.ffill().eq(type_).fillna(False) & age.le(240)).astype(float)

    reports = []
    standalone = photos.index.difference(meals.index)
    for i, start in enumerate(meals.index):
        end = start + pd.Timedelta(minutes=120)
        if i + 1 < len(meals):
            end = min(end, meals.index[i + 1])
        candidates = standalone[(standalone > start) & (standalone < end)]
        if start in photos.index and len(candidates) == 1:
            reports.append((start, candidates[0]))
    available = pd.DatetimeIndex([end for start, end in reports])
    starts = pd.DatetimeIndex([start for start, end in reports])
    for name in NUTRIENTS:
        key = name.replace(" ", "_")
        values = numeric(frame, name).reindex(starts).set_axis(available)
        source = values.reindex(times)
        last_value = values.dropna().reindex(times, method="ffill", tolerance=pd.Timedelta("4h"))
        result[f"meal_{key}_last"] = last_value
        for minutes in (90, 240):
            result[f"meal_{key}_{minutes}m"] = source.rolling(f"{minutes}min", min_periods=1).sum()
    completed = pd.Series(1.0, index=available).reindex(times, fill_value=0)
    result["meal_completed_count_240m"] = completed.rolling("240min").sum()
    latest_confirmed_start = pd.Series(starts, index=available).reindex(times).ffill()
    result["_current_meal_nutrition_confirmed"] = latest_confirmed_start.eq(last)
    return pd.DataFrame(result, index=times), len(meals), len(reports)


def wearable_features(frame):
    columns = {}
    for source, signal in WEARABLES.items():
        values = numeric(frame, source)
        for minutes in (5, 30, 120):
            block = values.rolling(f"{minutes}min", closed="left", min_periods=1)
            columns[f"wear_{signal}_{minutes}m"] = (
                block.sum() if source in ("calories (activity)", "steps") else block.mean()
            )
            if source == "hr":
                columns[f"wear_hr_std_{minutes}m"] = block.std(ddof=0)
    return pd.DataFrame(columns, index=frame.index)


def libre_features(frame):
    segments = recover_dexcom_segments(numeric(frame, "libre gl"), step_minutes=15)
    if not segments:
        return pd.DataFrame({"libre_glucose": np.nan, "libre_age": np.nan}, index=frame.index), 0
    values = pd.concat(segments).sort_index()
    limit = pd.Timedelta(minutes=14)
    recent = values.reindex(frame.index, method="ffill", tolerance=limit)
    last = pd.Series(values.index, index=values.index).reindex(frame.index, method="ffill", tolerance=limit)
    age = (frame.index.to_series() - last).dt.total_seconds() / 60
    return pd.DataFrame({"libre_glucose": recent, "libre_age": age}), len(values)


def supplementary(archive, filename):
    with archive.open(f"CGMacros/{filename}.csv") as file:
        data = pd.read_csv(file)
    subjects = data.pop("subject").astype("string").str.extract(r"(\d+)", expand=False)
    data.index = ("cgmacros-" + subjects.str.zfill(3)).to_numpy()
    data.columns = data.columns.str.strip()
    data = data.loc[data.index.notna()]
    if data.index.has_duplicates:
        raise ValueError(f"Duplicate participant in {filename}.csv")
    return data


def load_cgmacros(archive_path):
    grids, audit = {}, {}
    with ZipFile(archive_path) as archive:
        members = {
            (path.parts[1], path.name.casefold()): name
            for name in archive.namelist()
            for path in [PurePosixPath(name)]
            if len(path.parts) >= 3 and path.suffix.casefold() in {".jpg", ".jpeg", ".png"}
        }
        baseline = tuple(supplementary(archive, name) for name in ("bio", "gut_health_test", "microbes"))
        for member in sorted(archive.namelist()):
            match = MEMBER.fullmatch(member)
            if not match:
                continue
            participant = f"cgmacros-{match[1]}"
            with archive.open(member) as file:
                frame = pd.read_csv(file, low_memory=False)
            frame.columns = frame.columns.str.strip().str.casefold()
            frame.index = pd.DatetimeIndex(pd.to_datetime(frame.pop("timestamp"), format="mixed"))
            frame = frame.sort_index()
            if frame.index.has_duplicates or frame.index.hasnans:
                raise ValueError(f"Invalid timestamp index for {participant}")
            photos = map_photos(archive, f"CGMacros-{match[1]}", frame["image path"], members)
            meals, n_meals, n_reports = meal_features(frame, photos)
            libre, libre_count = libre_features(frame)
            photo_inputs = photos.reindex(frame.index, method="ffill", tolerance=pd.Timedelta("4h"))
            wearable = wearable_features(frame)
            covariates = pd.concat([libre, wearable, meals, photo_inputs], axis=1)
            covariates["minutes_since_meal"] = meals["meal_minutes_since"]
            dexcom = recover_dexcom_segments(numeric(frame, "dexcom gl"))
            for number, glucose in enumerate(dexcom):
                grids[f"{participant}-segment-{number}"] = glucose.to_frame().join(covariates)
            audit[participant] = {
                "meal_start_records": n_meals, "nutrition_records_after_paired_photo": n_reports,
                "meal_photos_used": len(photos), "recovered_libre_readings": libre_count,
                "recovered_dexcom_readings": sum(map(len, dexcom)),
            }
    return grids, baseline, audit


def baseline_features(baseline, train_people, people):
    """Expose enrollment profiles in a research scenario with baseline reports available."""
    bio, gut, microbes = (table.reindex(people) for table in baseline)
    categorical = ["Gender", "Self-identify"]
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    category_values = bio[categorical].fillna("missing")
    encoder.fit(category_values.loc[train_people])
    category_frame = pd.DataFrame(encoder.transform(category_values), index=bio.index,
                                  columns=encoder.get_feature_names_out(categorical))
    profile = bio.drop(columns=categorical).copy()
    clock = [name for name in profile if name.startswith(("Collection time", "Time (t)"))]
    for name in clock:
        components = profile.pop(name).astype("string").str.extract(r"(\d{1,2}):(\d{2})")
        at = (components[0].astype(float) * 60 + components[1].astype(float)) * (2 * np.pi / 1440)
        profile[f"{name}_sin"] = np.sin(at)
        profile[f"{name}_cos"] = np.cos(at)
    profile = profile.apply(pd.to_numeric, errors="coerce")
    for name, invalid in (("LDL (Cal)", 800), ("VLDL (Cal)", 400)):
        profile[name] = profile[name].mask(profile[name].eq(invalid))
    taxa = microbes.apply(pd.to_numeric, errors="coerce")
    encoder = make_pipeline(SimpleImputer(strategy="most_frequent", keep_empty_features=True),
                            PCA(n_components=6, svd_solver="randomized", random_state=42))
    encoder.fit(taxa.loc[train_people])
    taxa_frame = pd.DataFrame(encoder.transform(taxa), index=taxa.index,
                              columns=[f"microbe_pc{i + 1}" for i in range(6)])
    taxa_frame["microbe_richness"] = taxa.sum(axis=1, min_count=1)
    taxa_frame["microbe_report_available"] = taxa.notna().any(axis=1).astype(float)
    return pd.concat([profile, category_frame, gut.add_prefix("gut_"), taxa_frame], axis=1).add_prefix("baseline_")
