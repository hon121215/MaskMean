"""UGainS adapter for retained proposals and official fused scores.
The upstream forward and test_step bodies are loaded from the local checkout.
"""

import ast
import sys
from copy import deepcopy
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf


def build(R, provider):
    source = R / "src/UGainS"
    sys.path.insert(0, str(source))
    from third_party.pointnet2.pointnet2_utils import furthest_point_sample
    from ugains.models.mask2former.mask2former_transformer_decoder import (
        MultiScaleMaskedTransformerDecoder,
    )
    from ugains.models.mask2former.pixel_decoder.msdeformattn import MSDeformAttnPixelDecoder
    from ugains.models.mask2former.swin import SwinTransformer
    from ugains.models.segment_anything import SamPredictor, sam_model_registry

    samplerpath = source / "ugains/models/sampler.py"
    methodpath = source / "ugains/models/sam_sampling.py"
    ns = dict(
        torch=torch,
        np=np,
        F=F,
        OmegaConf=OmegaConf,
        LightningModule=torch.nn.Module,
        SwinTransformer=SwinTransformer,
        MSDeformAttnPixelDecoder=MSDeformAttnPixelDecoder,
        MultiScaleMaskedTransformerDecoder=MultiScaleMaskedTransformerDecoder,
        nullcontext=__import__("contextlib").nullcontext,
        furthest_point_sample=furthest_point_sample,
        deepcopy=deepcopy,
        Any=Any,
    )
    tree = ast.parse(samplerpath.read_text())
    classes = [
        x
        for x in tree.body
        if isinstance(x, ast.ClassDef) and x.name in ["NLSSegmentation", "NLSSampler"]
    ]
    exec(compile(ast.Module(body=classes, type_ignores=[]), str(samplerpath), "exec"), ns)
    if provider == "released_nls":
        nls = ns["NLSSegmentation"]().eval().cuda()
        ck = torch.load(
            R / "weights/ugains_rude0fhk.ckpt", map_location="cpu", weights_only=False
        )["state_dict"]
        expected = set(nls.state_dict())
        extras = set(ck) - expected
        assert not expected - set(ck), ("missing inference checkpoint keys", expected - set(ck))
        assert extras == {
            "inlier_criterion.empty_weight",
            "sem_seg_head.ood_embed.weight",
            "sem_seg_head.ood_embed.bias",
        }, extras
        nls.load_state_dict({k: ck[k] for k in expected}, strict=True)
    else:
        nls = None
    sampler = ns["NLSSampler"].__new__(ns["NLSSampler"])
    sampler.method = "fps"
    sampler.num_points = 50
    sampler.masked = True
    sampler.ignore_mask = None
    sampler.uncertainty_thresh = -0.15

    class FixedScore:
        score = None

        def prediction_step(self, x):
            return self.score, torch.zeros(1, 19, 1024, 2048, device="cuda")

    fixed = FixedScore()
    sampler.nls_model = nls if nls is not None else fixed
    # Extract and execute official method bodies, removing only training/logging imports.
    cls = next(
        x
        for x in ast.parse(methodpath.read_text()).body
        if isinstance(x, ast.ClassDef) and x.name == "Segmentation"
    )
    methods = [
        x
        for x in cls.body
        if isinstance(x, ast.FunctionDef)
        and x.name in ["forward", "test_step", "batched_mask_nms"]
    ]
    reduced = ast.parse("class OfficialInference(torch.nn.Module): pass").body[0]
    reduced.body = methods
    mod = ast.fix_missing_locations(ast.Module(body=[reduced], type_ignores=[]))
    exec(compile(mod, str(methodpath), "exec"), ns)
    model = ns["OfficialInference"]().cuda().eval()
    model.sam = (
        sam_model_registry["vit_h"](checkpoint=str(R / "weights/sam_vit_h_4b8939.pth"))
        .cuda()
        .eval()
    )
    model.predictor = SamPredictor(model.sam)
    model.test_proposal_sampler = sampler
    model.ignore_mask = None
    model.nms_thresh = 0.7
    model.minimal_uncert_value_instead_zero = -1.0
    model.visualize = False
    capture = {}
    if nls is not None:
        original_prediction = nls.prediction_step

        def record_prediction(x):
            u, seg = original_prediction(x)
            capture["native_score"] = u.detach().cpu()
            return u, seg

        nls.prediction_step = record_prediction

    class Metric:
        def __init__(self, name):
            self.name = name

        def add(self, a, b):
            capture[self.name] = a

    model.metrics = {"instance": Metric("instances"), "ood": Metric("scores")}
    means = torch.tensor([0.485, 0.456, 0.406], device="cuda")[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda")[None, :, None, None]

    def infer(rgb, score):
        h, w = rgb.shape[:2]
        x = torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None].cuda().float() / 255.0
        x = (x - means) / std
        # Released UGainS fixes these two geometries; use them explicitly rather than silently rewriting its algorithm.
        x = F.interpolate(x, size=(1024, 2048), mode="bilinear", align_corners=False)
        if provider != "released_nls":
            fixed.score = F.interpolate(
                torch.from_numpy(score.copy())[None, None].cuda(),
                size=(1024, 2048),
                mode="bilinear",
                align_corners=False,
            )[:, 0]
        dummy = {
            "sem_seg": torch.zeros(1, 1024, 2048, dtype=torch.long),
            "id": torch.zeros(1, 1024, 2048, dtype=torch.long),
            "panoptic_id": None,
        }
        model.test_step((x, dummy), 0)
        result = capture.pop("scores").reshape(1, 1, 1024, 2048)
        # Official test_step stores outputs on CPU.
        out = F.interpolate(result, size=(h, w), mode="bilinear", align_corners=False)[
            0, 0
        ].numpy()
        masks = np.asarray(capture.pop("instances")[0]["masks"], dtype=bool)
        n = len(masks)
        extra = {"n_prompts": 50, "n_kept_masks": n}
        if provider == "released_nls":
            raw = capture.pop("native_score")[None]
            extra["native_score"] = F.interpolate(
                raw, size=(h, w), mode="bilinear", align_corners=False
            )[0, 0].numpy()
        return out, masks, extra.get("native_score")

    return infer
