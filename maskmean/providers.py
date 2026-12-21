"""Inference adapters for trusted, version-pinned upstream checkouts.

Only the adapter is distributed. M2A and UNO expose evaluation scripts rather
than a pure score function. Compile their score-producing statements at runtime
and stop before any label or metric handling, as in the archived experiment.
Run one provider per process to isolate incompatible upstream module names.
"""

import ast
import inspect
import os
import runpy
import sys
import types

import cv2
import numpy as np
import torch


def build(name, root, dest):
    repo = (
        root
        / "src"
        / {"m2a": "Mask2Anomaly", "rba": "RbA", "uno": "UNO", "uem_dd": "UEM"}[name]
    )
    sys.path[:0] = [str(repo), str(root / "deps")]
    os.chdir(repo)
    loader = {"m2a": _m2a, "rba": _rba, "uno": _uno, "uem_dd": _uem}[name]
    return loader(repo, root, dest)


def _m2a(repo, R, DEST):
    script = repo / "anomaly_utils/anomaly_inference.py"
    ns = runpy.run_path(str(script), run_name="runtime_official_module")
    opts = ns["get_parser"]().parse_args(
        [
            "--config-file",
            str(repo / "configs/cityscapes/semantic-segmentation/anomaly_inference.yaml"),
            "--output",
            str(DEST),
            "--opts",
            "MODEL.WEIGHTS",
            str(R / "weights/best_contrastive.pth"),
            "MODEL.DEVICE",
            "cuda",
        ]
    )
    demo = ns["VisualizationDemo"](ns["setup_cfg"](opts))
    tree = ast.parse(script.read_text())
    main = next(
        n for n in tree.body if isinstance(n, ast.If) and "__name__" in ast.unparse(n.test)
    )
    outer = next(
        n for n in main.body if isinstance(n, ast.If) and ast.unparse(n.test) == "args.input"
    )
    loop = next(n for n in outer.body if isinstance(n, ast.For))
    nodes = []
    for node in loop.body:
        if isinstance(node, ast.If) and ast.unparse(node.test) == "args.output":
            for sub in node.body[1:]:
                if isinstance(sub, ast.Assign) and any(
                    isinstance(x, ast.Name) and x.id == "pathGT" for x in sub.targets
                ):
                    break
                nodes.append(sub)
            break
        if isinstance(node, ast.Assign) and any(
            isinstance(x, ast.Name) and x.id in ["img", "start_time"] for x in node.targets
        ):
            continue
        if isinstance(node, ast.Expr):
            continue
        nodes.append(node)
    code = compile(ast.Module(body=nodes, type_ignores=[]), str(script), "exec")

    def predict(path):
        env = dict(ns, img=ns["read_image"](str(path), format="BGR"), demo=demo, args=opts)
        exec(code, env)
        return env["outputs"].squeeze()

    return lambda item, rgb: predict(item.rgb_path)


def _rba(repo, R, DEST):
    import support
    import train_net

    official_get_cfg = train_net.get_cfg

    def cfg_compat():
        cfg = official_get_cfg()
        cfg.set_new_allowed(True)
        return cfg

    train_net.get_cfg = cfg_compat
    tree = ast.parse(inspect.getsource(support.get_datasets))
    nodes = [
        n
        for n in tree.body[0].body
        if isinstance(n, ast.Assign)
        and any(
            isinstance(t, ast.Name) and t.id in ["transform", "transform_ra_21"]
            for t in n.targets
        )
    ]
    ns = dict(support.__dict__)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(repo / "support.py"), "exec"), ns)
    # Use upstream transforms without requesting annotations.
    support.get_datasets = lambda _: {}
    sys.argv = ["evaluate_ood.py", "--out_path", str(DEST)]
    official = runpy.run_path(str(repo / "evaluate_ood.py"), run_name="maskmean_rba")
    ck = R / "weights/rba/swin_l_1dl_rba_ood_map_coco"
    model = official["get_model"](str(ck / "config.yaml"), str(ck / "model_final.pth"))

    def infer(item, rgb):
        if item.dataset == "SOS":
            x = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))
        else:
            # The pinned dataset classes apply their own test transforms.
            from datasets.fishyscapes import FishyscapesStatic
            from datasets.road_anomaly import RoadAnomaly
            from datasets.segment_me_if_you_can import RoadAnomaly21, RoadObstacle21
            from easydict import EasyDict

            cls = dict(
                SMIYC_AT=RoadAnomaly21,
                SMIYC_OT=RoadObstacle21,
                FS_Static=FishyscapesStatic,
                RA=RoadAnomaly,
            )[item.dataset]
            d = cls.__new__(cls)
            d.transforms = (
                ns["transform_ra_21"] if item.dataset == "SMIYC_AT" else ns["transform"]
            )
            d.hparams = EasyDict(test_image_strategy="no_change")
            # A zero label file satisfies the paired loader. It never reaches the model.
            h, w = rgb.shape[:2]
            dummy = DEST / f"dummy_{h}_{w}.png"
            if not dummy.exists():
                cv2.imwrite(str(dummy), np.zeros((h, w), np.uint8))
            d.images = [str(item.rgb_path)]
            d.labels = [str(dummy)]
            d.num_samples = 1
            x, _ = d[0]
        return official["get_RbA"](model, x[None]).detach().cpu().numpy()

    return infer


def _uno(repo, R, DEST):
    import importlib

    mod = types.ModuleType("detectron2.projects.PointRend")
    mod.__path__ = []
    sys.modules["detectron2.projects.PointRend"] = mod
    sys.modules["detectron2.projects.PointRend.point_rend"] = importlib.import_module(
        "detectron2.projects.point_rend"
    )
    sys.modules["detectron2.projects.PointRend.point_rend.point_features"] = (
        importlib.import_module("detectron2.projects.point_rend.point_features")
    )
    import train_net
    from detectron2.checkpoint import DetectionCheckpointer
    from detectron2.data import DatasetMapper
    from mask2former.evaluation.ood_detection_evaluation_UNO import (
        DenseOODDetectionEvaluatorUNO,
    )

    args = train_net.default_argument_parser().parse_args(
        [
            "--eval-only",
            "--config-file",
            str(
                repo
                / "configs/cityscapes/semantic-segmentation/swin/maskformer2_swin_large_IN21k_384_bs12_2k_city+vistas_uno.yaml"
            ),
            "MODEL.WEIGHTS",
            str(R / "weights/uno_ade20k.pth"),
            "OUTPUT_DIR",
            str(DEST),
        ]
    )
    cfg = train_net.setup(args)
    model = train_net.Trainer.build_model(cfg).eval()
    DetectionCheckpointer(model).load(cfg.MODEL.WEIGHTS)
    mapper = DatasetMapper(cfg, is_train=False)
    tree = ast.parse(
        __import__("textwrap").dedent(inspect.getsource(DenseOODDetectionEvaluatorUNO.process))
    )
    loop = next(n for n in tree.body[0].body if isinstance(n, ast.For))
    nodes = []
    for node in loop.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(x, ast.Name) and x.id == "gt_filename" for x in node.targets
        ):
            break
        nodes.append(node)
    code = compile(
        ast.Module(body=nodes, type_ignores=[]),
        str(repo / "mask2former/evaluation/ood_detection_evaluation_UNO.py"),
        "exec",
    )

    def predict(path):
        data = mapper({"file_name": str(path)})
        output = model([data])[0]
        env = {"output": output, "self": types.SimpleNamespace(_cpu_device=torch.device("cpu"))}
        exec(code, env)
        return env["ood_score"].numpy()

    return lambda item, rgb: predict(item.rgb_path)


def _uem(repo, R, DEST):
    from datamodules import SemanticSegmentationDataModule
    from modeling.ood_segmentation import OoDSegmentationModel

    model = (
        OoDSegmentationModel.load_from_checkpoint(
            str(R / "weights/uem/d_d.ckpt"),
            segmentor_ckpt=str(R / "weights/uem/linear-segmentor.ckpt"),
            map_location="cpu",
        )
        .eval()
        .cuda()
    )
    transforms = (
        SemanticSegmentationDataModule(model.hparams).get_transformations().road_anomaly
    )
    capture = {}
    for label in ["idd", "ood", "llr"]:

        def update(s, y, _label=label):
            if _label == "llr":
                capture["score"] = s.detach().cpu().numpy().squeeze()

        getattr(model, "ood_metrics_" + label).update = update

    def predict(path):
        rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        aug = transforms(image=rgb, mask=np.zeros(rgb.shape[:2], np.uint8))
        model.test_step((aug["image"][None].cuda(), aug["mask"][None].long().cuda()), 0)
        return capture.pop("score")

    return lambda item, rgb: predict(item.rgb_path)
