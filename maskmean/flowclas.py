"""RoadAnomaly paired comparison using the released FlowCLAS evaluation modules.

Loads the inference classes without importing unused Lightning training components.
All score/transform operations below are taken from the pinned upstream checkout.
"""

from __future__ import annotations
import __future__

import ast
import os
import sys
import types
from abc import ABC
from enum import Enum
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
import torchvision.transforms.v2 as v2
import yaml
from albumentations.pytorch import ToTensorV2
from torchvision.transforms.v2.functional import to_dtype, to_image


def namespace(name, folder):
    module = types.ModuleType(name)
    module.__path__ = [str(folder)]
    sys.modules[name] = module
    return module


def source_items(path, names, scope, class_name=None):
    """Bind exact source definitions with annotations deferred as in the full evaluator."""
    tree = ast.parse(path.read_text())
    candidates = tree.body
    if class_name:
        candidates = next(
            x.body for x in tree.body if isinstance(x, ast.ClassDef) and x.name == class_name
        )
    selected = [
        x
        for x in candidates
        if isinstance(x, (ast.ClassDef, ast.FunctionDef)) and x.name in names
    ]
    assert len(selected) == len(names), (path, names)
    tree = ast.Module(body=selected, type_ignores=[])
    exec(compile(tree, str(path), "exec", flags=__future__.annotations.compiler_flag), scope)


def build(ROOT):
    SRC = ROOT / "src/FlowCLAS/src"
    weights = ROOT / "weights"
    # CustomEngine enables TF32 on Ampere+ during upstream's precision-32 test.
    if torch.cuda.get_device_properties(0).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    work = ROOT / "work/flowclas"
    (work / "src").mkdir(parents=True, exist_ok=True)
    backbone_path = work / "misc/hub/checkpoints/dinov2_vitl14_pretrain.pth"
    backbone_path.parent.mkdir(parents=True, exist_ok=True)
    if not backbone_path.exists():
        backbone_path.symlink_to(weights / backbone_path.name)
    os.chdir(work / "src")
    sys.path[:0] = [str(SRC), str(ROOT / "src/dinov2"), str(ROOT / "src/sam2")]
    for name in (
        "core",
        "core.models",
        "core.models.components",
        "core.models.flowclas",
        "core.models.components.feature_extractors",
        "core.models.components.feature_extractors.rein",
        "core.models.components.utils",
        "core.data",
        "core.data.base",
    ):
        namespace(name, SRC / Path(*name.split(".")))
    # Preserve the original transform classes under their serialized module path.
    tfkey = "core.data.base.transforms"
    tf = types.ModuleType(tfkey)
    tf.__file__ = str(SRC / "core/data/base/transforms.py")
    sys.modules[tfkey] = tf
    tf.__dict__.update(
        dict(ABC=ABC, Enum=Enum, torch=torch, cv2=cv2, np=np, A=A, ToTensorV2=ToTensorV2, v2=v2)
    )
    source_items(
        Path(tf.__file__),
        ["InputNormalizationMethod", "NormalizationStats", "FusedTransforms"],
        tf.__dict__,
    )
    from core.models.components.feature_extractors.rein.reins_dinov2 import ReinsDinoV2

    fe = sys.modules["core.models.components.feature_extractors"]
    fe.__dict__.update({"ReinsDinoV2": ReinsDinoV2, "nn": torch.nn})
    source_items(
        SRC / "core/models/components/feature_extractors/__init__.py",
        ["build_feature_extractor"],
        fe.__dict__,
    )
    from core.models.components.anomaly import AnomalyLikelihoodMap
    from core.models.components.utils.sam2 import SAM2AutomaticMaskGenerator
    from core.models.flowclas.flowclas_model import FlowCLASModel
    from sam2.build_sam import build_sam2

    cfg = yaml.safe_load((SRC / "configs/flowclas/flowclas_city.yaml").read_text())["model"][
        "init_args"
    ]
    assert cfg["use_sam"] and not cfg["use_logp_score"] and not cfg["slide_inf_cfg"]["enable"]
    keys = (
        "backbone",
        "proj_dim",
        "num_classes",
        "flow_steps",
        "subnet_type",
        "use_seg",
        "layers",
    )
    model = FlowCLASModel(
        **{k: cfg[k] for k in keys},
        backbone_cfg={},
        backbone_ckpt=str(weights / "rein_dinov2l_city.pth"),
    )
    ckpt = torch.load(
        str(weights / "best_cityscapes.ckpt"), map_location="cpu", weights_only=False, mmap=True
    )
    state = {k[6:]: v for k, v in ckpt["state_dict"].items() if k.startswith("model.")}
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing_nonbackbone = [key for key in missing if not key.startswith("feature_extractor.")]
    # This fixed Gaussian constant is initialized by the upstream class and unused in eval().
    allowed_missing_buffers = {"base_dists.0.log_normalizer"}
    if (
        not state
        or set(missing_nonbackbone) - allowed_missing_buffers
        or unexpected
        or any(k in dict(model.named_parameters()) for k in missing_nonbackbone)
    ):
        raise RuntimeError((missing_nonbackbone, unexpected))
    del state, ckpt
    model.eval().cuda()
    sam = build_sam2(
        "configs/sam2.1/sam2.1_hiera_l.yaml", str(weights / "sam2.1_hiera_large.pt")
    )
    holder = types.SimpleNamespace(
        model=model,
        anomaly_map=AnomalyLikelihoodMap(use_gaussian=cfg["use_gaussian"]),
        use_sam=True,
        crop_pad_on=True,
        slide_inf_cfg=cfg["slide_inf_cfg"],
        mask_generator=SAM2AutomaticMaskGenerator(
            sam, points_per_side=32, points_per_batch=128
        ),
    )
    fn = {"torch": torch, "np": np}
    source_items(
        SRC / "core/models/components/base/base_module.py", ["crop_padding"], fn, "BaseModule"
    )
    source_items(
        SRC / "core/models/flowclas/flowclas_module.py",
        ["validation_step", "post_process_w_sam_masks"],
        fn,
        "FlowCLAS",
    )
    holder.crop_padding = types.MethodType(fn["crop_padding"], holder)

    def capture(image, scores, shape):
        return fn["post_process_w_sam_masks"](holder, image, scores, shape)

    holder.post_process_w_sam_masks = capture
    options = dict(
        image_size=None,
        normalization=tf.InputNormalizationMethod.IMAGENET,
        normalize=True,
        pad_value=0.0,
        mask_pad_value=255,
    )
    detector_tf = tf.FusedTransforms(transforms=None, divisor=14, **options)
    sam_tf = tf.FusedTransforms(
        transforms=A.Compose([A.Resize(height=1024, width=1024, always_apply=True)]),
        divisor=None,
        **options,
    )

    def infer_batch(rgbs):
        xs = [to_dtype(to_image(rgb), torch.float32, scale=True) for rgb in rgbs]
        detector_input = torch.stack([detector_tf(x) for x in xs]).cuda()
        # validation_step crops the label but uses only RGB and the original size to score.
        unused_mask = torch.zeros_like(detector_input[:, 0], dtype=torch.uint8)
        batch = {
            "image": detector_input,
            "mask": unused_mask,
            "sam_image": torch.stack([sam_tf(x) for x in xs]).cuda(),
            "original_shape": torch.tensor([rgb.shape[:2] for rgb in rgbs]),
        }
        result = fn["validation_step"](holder, batch)

        native = result["anomaly_maps"][:, 0].detach().cpu().numpy()
        return list(native)

    return infer_batch
