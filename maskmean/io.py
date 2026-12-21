"""Read the exact paper splits. Raw files and all predictions stay under a user root."""

import csv
import hashlib
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PRIMARY = ("SMIYC_AT", "SMIYC_OT", "FS_Static", "RA")
PROVIDERS = ("m2a", "rba", "uno", "uem_dd")
FOLDERS = dict(zip(PRIMARY, ("RoadAnomaly21", "RoadObsticle21", "fs_static", "RoadAnomaly")))


def read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f"No rows for {path}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def align_guided(masks, shape):
    """Map the released UGainS masks back to RGB resolution before partitioning."""
    from .core import check_masks

    if np.shape(masks) == (0,):
        return np.empty((0, *shape), bool)
    masks = check_masks(masks)
    if masks.shape[1:] == tuple(shape):
        return masks

    import cv2

    h, w = shape
    result = np.empty((len(masks), h, w), dtype=bool)
    for i, mask in enumerate(masks):
        result[i] = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    return result


def normalize(gt, dataset):
    if gt.ndim != 2:
        raise ValueError("Use the original single-channel label IDs")
    if dataset == "RA":
        gt = np.where(gt == 2, 1, gt)
    if dataset == "SOS":
        if not np.isin(gt, [0, 254, 255]).all():
            raise ValueError("Expected SOS semantic IDs 0/254/255")
        gt = np.where(gt == 254, 1, gt)
    if not np.isin(gt, [0, 1, 255]).all():
        raise ValueError("Unexpected semantic IDs")
    return gt.astype(np.uint8)


@dataclass(frozen=True)
class Sample:
    root: Path
    dataset: str
    row: dict

    @property
    def key(self):
        if self.dataset == "SOS":
            return Path(self.dataset, self.row["sequence"], self.row["image"])
        return Path(self.dataset, self.row["image"])

    @property
    def unit(self):
        return self.row.get("sequence", self.row["image"])

    @property
    def rgb_path(self):
        if self.dataset == "SOS":
            return self.root / self.row["rgb_member"]
        return self.root / FOLDERS[self.dataset] / "images" / self.row["source"]

    def rgb(self):
        if self.dataset == "SOS":
            import cv2

            return cv2.cvtColor(cv2.imread(str(self.rgb_path)), cv2.COLOR_BGR2RGB)
        from PIL import Image

        with Image.open(self.rgb_path) as im:
            return np.array(im.convert("RGB"))

    def gt(self, kind="semantic_ood"):
        from PIL import Image

        if self.dataset == "SOS":
            path = self.root / self.row["gt_member"].replace("semantic_ood", kind)
        else:
            path = self.rgb_path.parents[1] / "labels_masks" / (self.key.name + ".png")
        with Image.open(path) as im:
            arr = np.array(im)
        return normalize(arr, self.dataset) if kind == "semantic_ood" else arr

    def verify(self):
        g = self.gt()
        if self.rgb().shape[:2] != g.shape:
            raise ValueError(f"RGB/label dimensions differ for {self.key}")
        if digest(self.rgb_path) != self.row["image_sha256"]:
            raise ValueError(f"Image checksum mismatch for {self.key}")
        if self.dataset == "SOS":
            for kind in ("semantic_ood", "instance_ood", "depth_ood"):
                expected = self.row.get(kind + "_sha256")
                path = self.root / self.row["gt_member"].replace("semantic_ood", kind)
                if expected and digest(path) != expected:
                    raise ValueError(f"{kind} checksum mismatch for {self.key}")
        else:
            for name, value in [
                ("gt_array_sha256", hashlib.sha256(g.tobytes()).hexdigest()),
                ("height", g.shape[0]),
                ("width", g.shape[1]),
                ("n_pos", (g == 1).sum()),
                ("n_neg", (g == 0).sum()),
                ("n_ignore", (g == 255).sum()),
            ]:
                if str(value) != self.row[name]:
                    raise ValueError(f"{self.key} does not match {name}")

    def path(self, kind, name):
        if (
            kind not in ("scores", "masks")
            or not name
            or name in (".", "..")
            or not all(c.isalnum() or c in "_-." for c in name)
        ):
            raise ValueError("Invalid cache name")
        return (self.root / kind / name / self.key).with_suffix(
            ".npy" if kind == "scores" else ".npz"
        )

    def load_score(self, provider):
        from .core import check_score

        return check_score(np.load(self.path("scores", provider), allow_pickle=False))

    def region_ids(self, tag, order="small", *, shape):
        """Load a resolved small-first map or partition the original proposals.

        A resolved map contains no evidence about other orderings or overlaps.
        """
        from .core import partition

        with np.load(self.path("masks", tag), allow_pickle=False) as f:
            if "ids" in f:
                if any(k in f for k in ("masks", "packed")):
                    raise ValueError("Ambiguous archive: provide IDs or raw masks, not both")
                if order != "small":
                    raise ValueError("Other overlap orders require raw mask proposals")
                ids = f["ids"]
                if ids.shape != tuple(shape) or ids.dtype.kind not in "iu" or np.any(ids < 0):
                    raise ValueError("Expected aligned nonnegative integer region IDs")
                return ids
        masks, q = self.load_masks(tag)
        # Some legacy UGainS caches retain the fixed 1024 x 2048 inference grid.
        # Only that documented input may be resampled, never SAM or resolved IDs.
        if tag == "guided" and masks.shape[1:] == (1024, 2048) and tuple(shape) != (1024, 2048):
            if "height" not in self.row or "width" not in self.row:
                raise ValueError(f"Missing original RGB dimensions for {self.key}")
            source_shape = (int(self.row["height"]), int(self.row["width"]))
            if tuple(shape) != source_shape:
                raise ValueError(
                    f"Guided scores for {self.key} must match the original RGB size"
                )
            warnings.warn(
                "Aligning legacy 1024 x 2048 UGainS proposals to RGB with nearest-neighbor "
                "interpolation in memory. Source files are unchanged.",
                stacklevel=2,
            )
            masks = align_guided(masks, shape)
        return partition(masks, order, q, shape=shape)

    def load_masks(self, tag):
        with np.load(self.path("masks", tag), allow_pickle=False) as f:
            if "ids" in f:
                raise ValueError("This analysis requires raw proposals, not resolved IDs")
            quality = f["quality"] if "quality" in f else None
            if "masks" in f:
                return f["masks"], quality
            n, h, w = map(int, f["shape"])
            if n == 0:
                return np.empty((0, h, w), bool), quality
            return (
                np.unpackbits(f["packed"], axis=1, count=h * w).reshape(n, h, w).view(bool),
                quality,
            )

    def save_masks(self, tag, masks, quality=None):
        path = self.path("masks", tag)
        path.parent.mkdir(parents=True, exist_ok=True)
        n, h, w = masks.shape
        arrays = dict(shape=masks.shape, packed=np.packbits(masks.reshape(n, h * w), axis=1))
        if quality is not None:
            arrays["quality"] = quality
        np.savez_compressed(path, **arrays)

    def save_score(self, provider, score):
        from .core import check_score

        path = self.path("scores", provider)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, check_score(score), allow_pickle=False)


def samples(root, protocol, dataset):
    path = Path(protocol) / ("sos.csv" if dataset == "SOS" else "primary.csv")
    result = [
        Sample(Path(root).resolve(), dataset, r)
        for r in read(path)
        if r.get("dataset", "SOS") == dataset
    ]
    if not result or len({r.key for r in result}) != len(result):
        raise ValueError(f"Empty or duplicate sample IDs in {path} for {dataset}")
    return result
