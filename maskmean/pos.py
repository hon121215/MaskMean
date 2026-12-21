"""Public POS panorama checkpoint evaluated on RA (pinhole transfer)."""

import ast
import os
import sys
from pathlib import Path

import torch


def upstream_functions(path, names, scope):
    tree = ast.parse(Path(path).read_text())
    select = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    if len(select) != len(names):
        raise ValueError((path, names))
    exec(compile(ast.Module(body=select, type_ignores=[]), str(path), "exec"), scope)
    return [scope[name] for name in names]


def build(ROOT):
    REPO = ROOT / "src/PanOoS"
    os.chdir(REPO)
    sys.path.insert(0, str(REPO))
    from detectron2.config import get_cfg
    from detectron2.modeling import build_model
    from detectron2.projects.deeplab import add_deeplab_config
    from pos import add_maskformer2_config, add_pos_config

    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_maskformer2_config(cfg)
    add_pos_config(cfg)
    cfg.merge_from_file(str(REPO / "ckpts/clip_1dl_rba_ood_map_coco/config.yaml"))
    cfg.MODEL.DEVICE = "cuda"
    cfg.MODEL.CLIP.CLIP_PRETRAINED_WEIGHTS = str(ROOT / "weights/open_clip_init.pt")
    cfg.freeze()
    model = build_model(cfg)
    state = torch.load(
        str(ROOT / "weights/pos_public_panorama.pth"),
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )["model"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError((missing, unexpected))
    del state
    model.eval()
    (get_rba,) = upstream_functions(
        REPO / "evaluate_ood.py", ["get_RbA"], {"torch": torch, "DEVICE": torch.device("cuda")}
    )

    def infer(rgb):
        x = torch.from_numpy(rgb).permute(2, 0, 1).contiguous().unsqueeze(0)
        return get_rba(model, x).detach().cpu().numpy()

    return infer
