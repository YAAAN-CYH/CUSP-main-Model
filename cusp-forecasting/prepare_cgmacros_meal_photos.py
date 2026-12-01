"""Extract frozen MobileNet features from time-stamped CGMacros meal-start photos."""

import argparse
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

# Load Pillow first so the Windows environment resolves its image DLLs.
from PIL import Image, ImageOps
import numpy as np
import pandas as pd
import torch
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from run_cgmacros_external import MEMBER, ZIP_NAME
from TEFNmodel.cgmacros_features import normalise_meal_types


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cgmacros", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path, help="Official MobileNetV3 Small weights")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()

    archive_path = args.cgmacros / ZIP_NAME if args.cgmacros.is_dir() else args.cgmacros
    model = mobilenet_v3_small()
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    model = model.eval().to(args.device)
    transform = MobileNet_V3_Small_Weights.IMAGENET1K_V1.transforms()
    torch.set_num_threads(4)
    metadata, vectors, batch = [], [], []

    def encode_batch():
        with torch.inference_mode():
            image_batch = torch.stack(batch).to(args.device)
            vectors.append(model.avgpool(model.features(image_batch)).flatten(1).cpu().numpy())
        batch.clear()

    with ZipFile(archive_path) as archive:
        photos = {(path.parts[1], path.name.casefold()): name
                  for name in archive.namelist() for path in [PurePosixPath(name)]
                  if len(path.parts) >= 3 and path.suffix.casefold() in (".jpg", ".jpeg", ".png")}
        for name in sorted(archive.namelist()):
            match = MEMBER.fullmatch(name)
            if not match:
                continue
            participant = f"CGMacros-{match[1]}"
            with archive.open(name) as f:
                data = pd.read_csv(f, usecols=["Timestamp", "Meal Type", "Image path"])
            types = normalise_meal_types(data["Meal Type"])
            times = pd.to_datetime(data["Timestamp"], format="mixed")
            for i in types.index.intersection(data["Image path"].dropna().index):
                file_name = PurePosixPath(str(data.at[i, "Image path"]).replace("\\", "/")).name
                member = photos.get((participant, file_name.casefold()))
                if member is None:
                    continue
                try:
                    with Image.open(BytesIO(archive.read(member))) as image:
                        image.draft("RGB", (256, 256))
                        tensor = transform(ImageOps.exif_transpose(image).convert("RGB"))
                except OSError:
                    continue
                metadata.append((participant.lower(), times.at[i].isoformat(), str(types.at[i])))
                batch.append(tensor)
                if len(batch) == 32:
                    encode_batch()
    if batch:
        encode_batch()
    if not metadata:
        raise ValueError("No meal-start photos matched the archive index.")
    subjects, timestamps, meal_types = zip(*metadata)
    features = np.concatenate(vectors)
    if features.shape[0] != len(subjects) or not np.isfinite(features).all():
        raise ValueError("Unexpected MobileNet output.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, subject_id=np.array(subjects), meal_at=np.array(timestamps),
                        meal_type=np.array(meal_types), embeddings=features)
    print(f"Encoded {len(subjects):,} time-stamped meal-start photos on {args.device}.", flush=True)


if __name__ == "__main__":
    main()
