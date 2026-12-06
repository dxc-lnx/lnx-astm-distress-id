#!/usr/bin/env python3
"""One-time asset-prep step for the C++ ASTM Distress Review app (cpp/astm_review_app): exports the
SAM 2.1 weights (cpp/astm_review_app/models/sam2.1_b.pt, via ultralytics)
to three ONNX graphs, so the C++ app can run the SAM tool with ONNX Runtime (DirectML/CUDA/CPU)
and no Python/PyTorch runtime.

    <stem>.encoder.onnx         image [1,3,1024,1024] (letterboxed, normalized RGB)
                                  -> image_embed [1,256,64,64], high_res_feats_0 [1,32,256,256],
                                     high_res_feats_1 [1,64,128,128]
    <stem>.decoder_multi.onnx   embeddings + point_coords [1,N,2] (1024 space) + point_labels [1,N]
                                  -> masks [1,3,256,256] (logits), scores [1,3]   (one click)
    <stem>.decoder_single.onnx  same inputs -> masks [1,1,256,256], scores [1,1]  (2+ clicks)

The encoder wrapper reproduces SAM2Predictor.get_im_features and the decoders reproduce
SAM2Predictor._inference_features, so results match the Python app. Pre/post-processing
(LetterBox top-left, mean/std, mask crop + bilinear upsample) lives in
cpp/astm_review_app/src/sam/sam_engine.cpp; see sam2_meta in the written <stem>.json.

Run from the review app's venv (ultralytics >= 8.4, torch):

    .venv-review/bin/python cpp/tools/export_sam2_to_onnx.py              # sam2.1_b.pt
    .venv-review/bin/python cpp/tools/export_sam2_to_onnx.py --weights cpp/astm_review_app/models/sam2.1_t.pt

It also writes <stem>.reference.npz (the ultralytics predictor's masks for a few clicks on a
sample frame). Check the ONNX graphs against it from any venv that has onnxruntime:

    venv/bin/python cpp/tools/export_sam2_to_onnx.py --check cpp/astm_review_app/models/sam2.1_b
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS_DIR = os.path.join(REPO, 'cpp', 'astm_review_app', 'models')
IMGSZ = 1024
MEAN = [123.675, 116.28, 103.53]  # RGB, 0-255 scale (ultralytics Predictor.setup_model)
STD = [58.395, 57.12, 57.375]
PAD_VALUE = 114  # LetterBox default


def sample_image():
    hits = sorted(glob.glob(os.path.join(REPO, 'outputimages', '**', 'Results_*', 'images', '*.jpg'),
                            recursive=True))
    return hits[0] if hits else None


def letterbox(bgr):
    """Same as ultralytics LetterBox(1024, auto=False, center=False) + Predictor.preprocess."""
    h, w = bgr.shape[:2]
    r = min(IMGSZ / h, IMGSZ / w)
    nw, nh = round(w * r), round(h * r)
    img = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else bgr
    img = cv2.copyMakeBorder(img, 0, IMGSZ - nh, 0, IMGSZ - nw, cv2.BORDER_CONSTANT,
                             value=(PAD_VALUE,) * 3)
    x = (img[..., ::-1].astype(np.float32) - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32), r


def upscale(logits, h, w, r):
    """Same as ops.scale_masks(padding=False) followed by `> 0`."""
    out = []
    for m in logits:
        mh, mw = m.shape
        gain = min(mh / h, mw / w)
        bottom = mh - round(mh - round(h * gain) + 0.1)
        right = mw - round(mw - round(w * gain) + 0.1)
        out.append(cv2.resize(m[:bottom, :right], (w, h), interpolation=cv2.INTER_LINEAR) > 0)
    return out


def export(weights, opset):
    import torch
    from torch import nn
    from ultralytics.models.sam import SAM2Predictor

    cfg = os.environ.setdefault('YOLO_CONFIG_DIR', os.path.join(MODELS_DIR, 'ultralytics_config'))
    os.makedirs(cfg, exist_ok=True)
    pred = SAM2Predictor(overrides=dict(conf=0.0, task='segment', mode='predict', imgsz=IMGSZ,
                                        model=weights, device='cpu', save=False, verbose=False))
    pred.setup_model(model=None, verbose=False)
    model = pred.model.eval()
    feat_sizes = [(256, 256), (128, 128), (64, 64)]

    class Encoder(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, image):
            backbone_out = self.m.forward_image(image)
            _, vision_feats, _, _ = self.m._prepare_backbone_features(backbone_out)
            if self.m.directly_add_no_mem_embed:
                vision_feats[-1] = vision_feats[-1] + self.m.no_mem_embed
            feats = [f.permute(1, 2, 0).reshape(1, -1, *s) for f, s in zip(vision_feats, feat_sizes)]
            return feats[2], feats[0], feats[1]

    class Decoder(nn.Module):
        def __init__(self, m, multimask):
            super().__init__()
            self.m = m
            self.multimask = multimask

        def prompt_embeddings(self, point_coords, point_labels):
            """PromptEncoder.forward(points, boxes=None, masks=None), rewritten with torch.where:
            _embed_points' in-place boolean indexing traces to a fixed number of points."""
            pe = self.m.sam_prompt_encoder
            pts = torch.cat([point_coords + 0.5, torch.zeros_like(point_coords[:, :1])], dim=1)
            lbl = torch.cat([point_labels, -torch.ones_like(point_labels[:, :1])], dim=1).unsqueeze(-1)
            h, w = pe.input_image_size
            emb = pe.pe_layer._pe_encoding(pts / torch.tensor([float(w), float(h)]))
            zero = torch.zeros_like(emb)
            sparse = torch.where(lbl == -1, zero + pe.not_a_point_embed.weight, emb)
            for k in range(4):
                sparse = sparse + torch.where(lbl == k, zero + pe.point_embeddings[k].weight, zero)
            dense = pe.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(1, -1, *pe.image_embedding_size)
            return sparse, dense

        def forward(self, image_embed, high_res_feats_0, high_res_feats_1, point_coords, point_labels):
            sparse, dense = self.prompt_embeddings(point_coords, point_labels)
            masks, scores, _, _ = self.m.sam_mask_decoder(
                image_embeddings=image_embed,
                image_pe=self.m.sam_prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse,
                dense_prompt_embeddings=dense,
                multimask_output=self.multimask,
                repeat_image=False,
                high_res_features=[high_res_feats_0, high_res_feats_1],
            )
            return masks, scores

    stem = os.path.splitext(weights)[0]
    write_reference(pred, stem)
    image = torch.randn(1, 3, IMGSZ, IMGSZ)
    enc = Encoder(model)
    with torch.no_grad():
        embed, hr0, hr1 = enc(image)
        print(f'Exporting {stem}.encoder.onnx ...')
        torch.onnx.export(enc, (image,), stem + '.encoder.onnx', opset_version=opset, dynamo=False,
                          input_names=['image'],
                          output_names=['image_embed', 'high_res_feats_0', 'high_res_feats_1'])
        coords = torch.tensor([[[500.0, 400.0], [200.0, 300.0]]])
        labels = torch.tensor([[1, 0]], dtype=torch.int32)
        # The rewritten prompt path must equal the original one before it is exported
        dec = Decoder(model, True)
        want = model.sam_prompt_encoder(points=(coords, labels), boxes=None, masks=None)
        got = dec.prompt_embeddings(coords, labels)
        assert all(torch.allclose(a, b, atol=1e-5) for a, b in zip(want, got)), 'prompt embedding rewrite differs'
        for name, multimask in (('decoder_multi', True), ('decoder_single', False)):
            print(f'Exporting {stem}.{name}.onnx ...')
            torch.onnx.export(Decoder(model, multimask), (embed, hr0, hr1, coords, labels),
                              f'{stem}.{name}.onnx', opset_version=opset, dynamo=False,
                              input_names=['image_embed', 'high_res_feats_0', 'high_res_feats_1',
                                           'point_coords', 'point_labels'],
                              output_names=['masks', 'scores'],
                              dynamic_axes={'point_coords': {1: 'num_points'}, 'point_labels': {1: 'num_points'}})

    meta = dict(family='sam2.1', weights=os.path.basename(weights), imgsz=IMGSZ, mean_rgb=MEAN, std_rgb=STD,
                pad_value=PAD_VALUE, letterbox='top-left', mask_threshold=0.0, low_res=256)
    with open(stem + '.json', 'w') as f:
        json.dump(meta, f, indent=2)
    print(f'Wrote {stem}.json')


def write_reference(pred, stem):
    """Masks from the real ultralytics predictor for a few clicks, for --check. Runs before the
    ONNX export: tracing leaves the torch model in a state that changes single-mask results."""
    path = sample_image()
    if path is None:
        print('No sample frame under outputimages/; skipping reference masks.')
        return
    bgr = cv2.imread(path)
    h, w = bgr.shape[:2]
    crop = bgr[:min(h, 1200), :min(w, 1200)]
    pred.set_image(crop)
    ch, cw = crop.shape[:2]
    prompts = [([[cw * 0.5, ch * 0.5]], [1]),
               ([[cw * 0.3, ch * 0.6]], [1]),
               ([[cw * 0.5, ch * 0.5], [cw * 0.8, ch * 0.2]], [1, 0])]
    ref = {'image': path, 'crop_hw': [ch, cw]}
    for k, (pts, lbl) in enumerate(prompts):
        r = pred(points=[pts], labels=[lbl], multimask_output=len(pts) == 1)[0]
        masks = r.masks.data.cpu().numpy() > 0.5 if r.masks is not None else np.zeros((0, ch, cw), bool)
        ref[f'points_{k}'] = np.asarray(pts, np.float32)
        ref[f'labels_{k}'] = np.asarray(lbl, np.int32)
        ref[f'masks_{k}'] = masks
    np.savez_compressed(stem + '.reference.npz', **{k: v for k, v in ref.items() if k != 'image'},
                        image=np.array(path))
    print(f'Wrote {stem}.reference.npz (sample: {os.path.relpath(path, REPO)})')


def check(stem):
    import onnxruntime as ort

    ref = np.load(stem + '.reference.npz')
    bgr = cv2.imread(str(ref['image']))
    ch, cw = ref['crop_hw']
    crop = bgr[:ch, :cw]
    so = ort.SessionOptions()
    enc = ort.InferenceSession(stem + '.encoder.onnx', so, providers=['CPUExecutionProvider'])
    dec = {True: ort.InferenceSession(stem + '.decoder_multi.onnx', so, providers=['CPUExecutionProvider']),
           False: ort.InferenceSession(stem + '.decoder_single.onnx', so, providers=['CPUExecutionProvider'])}
    x, r = letterbox(crop)
    embed, hr0, hr1 = enc.run(None, {'image': x})
    worst = 1.0
    k = 0
    while f'points_{k}' in ref:
        pts, lbl, want = ref[f'points_{k}'], ref[f'labels_{k}'], ref[f'masks_{k}']
        multi = len(pts) == 1
        logits, scores = dec[multi].run(None, {'image_embed': embed, 'high_res_feats_0': hr0,
                                              'high_res_feats_1': hr1,
                                              'point_coords': (pts * r)[None].astype(np.float32),
                                              'point_labels': lbl[None].astype(np.int32)})
        got = upscale(logits[0], ch, cw, r)
        for i, (g, w_) in enumerate(zip(got, want)):
            union = np.count_nonzero(g | w_)
            iou = np.count_nonzero(g & w_) / union if union else 1.0
            worst = min(worst, iou)
            print(f'prompt {k} mask {i}: IoU vs ultralytics = {iou:.4f}  score={scores[0][i]:.3f}')
        k += 1
    print(f'worst IoU {worst:.4f}: {"OK" if worst >= 0.97 else "MISMATCH"}')
    return worst >= 0.97


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--weights', default=os.path.join(MODELS_DIR, 'sam2.1_b.pt'))
    ap.add_argument('--opset', type=int, default=17)
    ap.add_argument('--check', metavar='STEM', help='compare <STEM>.*.onnx with <STEM>.reference.npz')
    args = ap.parse_args()
    if args.check:
        sys.exit(0 if check(args.check) else 1)
    if not os.path.isfile(args.weights):
        sys.exit(f'Weights not found: {args.weights} (the Python review app downloads sam2.1_b.pt on first SAM use)')
    export(args.weights, args.opset)


if __name__ == '__main__':
    main()
