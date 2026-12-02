"""Offline, single-user retinal screening workstation. Use only trusted local weights/scaler."""
import base64
import gc
import io
import json
import logging
import os
import pickle
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch
from flask import Flask, Response, abort, jsonify, render_template, request, send_file
from PIL import Image, UnidentifiedImageError
from torch import nn
from torchvision import models
from werkzeug.exceptions import HTTPException

import rag_engine as rag

ROOT = Path(__file__).resolve().parent
WEIGHTS, SAMPLES = ROOT / "models", ROOT / "sample_images"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cpu":
    torch.set_num_threads(min(4, os.cpu_count() or 2))
cv2.setNumThreads(1)
HARDWARE = "GPU: CUDA" if DEVICE.type == "cuda" else "CPU"
FILES = [
    ("best_convnext_coral_512.pth", "ConvNeXt-Tiny", 512, 4, .270),
    ("best_coral_512_augmented.pth", "DenseNet-121", 512, 4, .405),
    ("best_densenet384_augmented.pth", "DenseNet-121", 384, 5, .225),
    ("best_supcon_coral_512.pth", "DenseNet-121", 512, 4, .100),
    ("best_specialist_234_512.pth", "EfficientNetV2-S", 512, 3, .35),
    ("best_pure_aptos_spec_convnext.pth", "ConvNeXt-Tiny", 512, 3, .35),
    ("best_pure_aptos_spec_densenet.pth", "DenseNet-121", 512, 3, .30),
    ("idrid_ft_densenet512.pth", "DenseNet-121", 512, 4, .55),
    ("idrid_ft_convnext512.pth", "ConvNeXt-Tiny", 512, 4, .45),
]
MODES = {"full": "7-model Combo A cascade", "transfer": "Cross-camera IDRiD", "fast": "Lite DenseNet-121"}
PLANS = {"full": [0, 1, 2, 3, 4, 5, 6], "transfer": [7, 8], "fast": [1]}
GATES = np.array([.511, .692, .545, .325])
EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
MAX_BYTES = 20 * 1024**2
app = Flask(__name__)
app.config.update(MAX_CONTENT_LENGTH=26 * 1024**2, TRUSTED_HOSTS=["127.0.0.1", "localhost"])
latest = {}  # One bounded in-memory scan. No patient files or report written to disk.


def crop(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    x, y, w, h = cv2.boundingRect((gray > 7).astype(np.uint8))
    return img[y:y+h, x:x+w] if w and h else img


def ben_graham(img_bgr, size):
    res = cv2.resize(crop(img_bgr), (size, size))
    bg = cv2.addWeighted(res, 4, cv2.GaussianBlur(res, (0, 0), size / 30.0), -4, 128)
    mask = np.zeros((size, size), np.uint8)
    cv2.circle(mask, (size//2, size//2), int(size*.48), 1, -1)
    bg[mask == 0] = 128
    return cv2.cvtColor(bg, cv2.COLOR_BGR2RGB)


def extract_bio(img_bgr):
    _, g, r = cv2.split(cv2.resize(img_bgr, (256, 256)))
    mask = (r > 15) & (g > 10)
    if mask.sum() < 100:
        mask[:] = True
    gv, rv = g[mask].astype(np.float32), r[mask].astype(np.float32)
    mean, std = gv.mean(), gv.std() + 1e-5
    dx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)[mask]
    dy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)[mask]
    sharp = cv2.Laplacian(g, cv2.CV_32F)[mask].var() * 1e-3 + np.sqrt(dx**2 + dy**2).mean()
    return np.array([mean, std, np.mean(((gv-mean)/std)**3), np.percentile(gv,95)/(mean+1e-5),
        np.percentile(gv,99)/(mean+1e-5), np.mean(rv/(gv+1)), np.mean(gv < mean-1.5*std), sharp], np.float32)


def scale(raw):
    path = WEIGHTS / "scaler_aptos.pkl"
    if not path.is_file():
        return np.zeros(8, np.float32), False
    try:
        scaler = joblib.load(path)
    except Exception:
        with path.open("rb") as f:
            scaler = pickle.load(f)
    values = np.asarray(scaler.transform(raw[None]), dtype=np.float32)
    if values.shape != (1, 8) or not np.isfinite(values).all():
        raise ValueError("The local scaler returned invalid biomarker values.")
    return np.clip(values[0], -5, 5), True


def backbone(family, sd):
    if family == "DenseNet-121":
        net = models.densenet121(weights=None)
        net.classifier = nn.Identity()
    elif family == "ConvNeXt-Tiny":
        if any(k.startswith(("backbone.stages.", "backbone.stem.")) for k in sd):
            import timm
            return timm.create_model("convnext_tiny", pretrained=False, num_classes=0)
        net = models.convnext_tiny(weights=None)
        net.classifier[2] = nn.Identity()
    elif any(k.startswith(("backbone.conv_stem", "backbone.blocks")) for k in sd):
        import timm
        shapes = {k.removeprefix("backbone."): v.shape for k,v in sd.items() if k.startswith("backbone.")}
        for variant in ("tf_efficientnetv2_s", "efficientnetv2_rw_s"):
            # A meta skeleton has no parameter storage.
            with torch.device("meta"):
                skeleton = timm.create_model(variant, pretrained=False, num_classes=0)
            compatible = all(shapes.get(k) == v.shape for k,v in skeleton.state_dict().items()
                             if not k.endswith("num_batches_tracked"))
            del skeleton
            if compatible:
                return timm.create_model(variant, pretrained=False, num_classes=0)
        raise ValueError("Unsupported EfficientNetV2-S checkpoint layout.")
    else:
        net = models.efficientnet_v2_s(weights=None)
        net.classifier = nn.Identity()
    return net


class GatedCNN(nn.Module):
    def __init__(self, family, sd, outputs):
        super().__init__()
        bh, gh, vd, hh = [sd[key+".weight"].shape[0] for key in ("bio_enc.0", "gate.0", "gate.2", "head.0")]
        self.backbone = backbone(family, sd)
        self.bio_enc = nn.Sequential(nn.Linear(8,bh), nn.BatchNorm1d(bh), nn.LeakyReLU(.1))
        self.gate = nn.Sequential(nn.Linear(bh,gh), nn.LeakyReLU(.1), nn.Linear(gh,vd), nn.Sigmoid())
        self.head = nn.Sequential(nn.Linear(vd+bh,hh), nn.BatchNorm1d(hh), nn.LeakyReLU(.1),
                                  nn.Dropout(.4), nn.Linear(hh,outputs))

    def forward(self, x, b):
        v = self.backbone(x)
        if v.ndim > 2:
            v = v.flatten(1)
        b = self.bio_enc(b)
        return self.head(torch.cat([v*self.gate(b), b], dim=1))


def load_one(spec):
    name, family, _, outputs, _ = spec
    obj = torch.load(WEIGHTS/name, map_location=DEVICE, weights_only=False)
    state = obj.get("state_dict", obj)
    sd = {k.removeprefix("module."): v for k,v in state.items() if k.removeprefix("module.") != "n_averaged"}
    model = GatedCNN(family, sd, outputs)
    keys = model.load_state_dict(sd, strict=False)
    extra = [k for k in keys.unexpected_keys if not (name == FILES[3][0] and k.startswith("proj"))]
    if keys.missing_keys or extra:
        raise ValueError(f"{name}: incompatible checkpoint keys {(keys.missing_keys + extra)[:4]}")
    del sd, state, obj
    return model.to(DEVICE).eval()


def normalize(rgb):
    x = torch.from_numpy(rgb).permute(2,0,1).float().div_(255)
    return ((x - torch.tensor([.485,.456,.406])[:,None,None]) /
            torch.tensor([.229,.224,.225])[:,None,None]).unsqueeze(0).to(DEVICE)


def ensemble(mode, predictions):
    indexes = PLANS[mode]
    base = sum(predictions[i] * (1 if mode == "fast" else FILES[i][4]) for i in indexes if FILES[i][3] != 3)
    final = base.copy()
    spec = None
    gates = GATES if mode == "full" else np.full(4,.5)
    if mode == "full":
        spec = sum(predictions[i] * FILES[i][4] for i in (4,5,6))
        final[2:] = .6*base[2:] + .4*base[1]*np.array([spec[1]+spec[2], spec[2]])
    grade = int((final > gates).sum())
    probs = np.clip(-np.diff(np.r_[1., final, 0.]), 0, 1)
    return base, spec, final, gates, grade, probs/probs.sum()


def gradcam(model, x, bio, grade, rgb):
    activation = []
    def capture(_layer, _args, out):
        a = out.detach().requires_grad_(True)
        activation.append(a)
        return a.clone()  # DenseNet's next operation is an in-place ReLU.
    handle = model.backbone.features.norm5.register_forward_hook(capture)
    try:
        model.requires_grad_(False)
        logits = model(x, bio)
        target = logits[0,grade-1] if grade else logits.sum()
        grad, = torch.autograd.grad(target, activation[0])
        heat = (grad.mean((2,3),keepdim=True)*activation[0]).sum(1).relu().detach().cpu().numpy()[0]
        heat = cv2.resize(heat, (512,512))
        heat -= heat.min()
        heat /= max(float(heat.max()), 1e-12)
        jet = cv2.cvtColor(cv2.applyColorMap((heat*255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        return cv2.addWeighted(jet,.45,rgb,.55,0)
    finally:
        handle.remove()
        activation.clear()


def score(model, x, bio, outputs, views):
    predictions = []
    with torch.inference_mode():
        for i in range(views):
            view = torch.rot90(x, i%4, (-2,-1))
            if i >= 4:
                view = view.flip((-1,))
            logits = model(view.contiguous(), bio)
            probs = logits.sigmoid() if outputs == 4 else logits.softmax(1)
            if outputs == 5:
                probs = 1. - probs.cumsum(1)[:,:4]
            predictions.append(probs[0].cpu().numpy())
    values = np.mean(predictions, axis=0).astype(float)
    if not np.isfinite(values).all():
        raise ValueError("Checkpoint produced non-finite outputs.")
    return values


def png(rgb):
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("Image encoding failed.")
    return base64.b64encode(buf).decode("ascii")


def predict(image, mode, views):
    start = time.perf_counter()
    raw = extract_bio(image)
    z, scaled = scale(raw)
    bio = torch.from_numpy(z).reshape(1,8).to(DEVICE)
    features = [dict(id=f"BIO-{i}",name=rag.KB[f"BIO-{i}"]["title"],raw=float(a),z=float(b),
                     meaning=rag.KB[f"BIO-{i}"]["content"]) for i,(a,b) in enumerate(zip(raw,z),1)]
    original = crop(image)
    raw_png = png(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    rgb = {s:ben_graham(image,s) for s in {FILES[i][2] for i in PLANS[mode]}}
    del original, image
    cam_index = 7 if mode == "transfer" else 1
    # Run the CAM-bearing base last: the final ensemble target is now known while it is resident.
    order = [i for i in PLANS[mode] if i != cam_index] + [cam_index]
    predictions = {}
    for step,i in enumerate(order,1):
        spec = FILES[i]
        yield {"stage":f"{step}/{len(order)} · {'Specialist' if spec[3]==3 else 'Base'} · {spec[0]}", "step":step-1,"total":len(order)+1}
        model = None
        try:
            model = load_one(spec)
            x = normalize(rgb[spec[2]])
            predictions[i] = score(model,x,bio,spec[3],views)
            if i == cam_index:
                base, specialist, final, gates, grade, probs = ensemble(mode,predictions)
                yield {"stage":"Generating live Grad-CAM", "step":len(order),"total":len(order)+1}
                cam = png(gradcam(model,x,bio,grade,rgb[512]))
        finally:
            del model
            gc.collect()
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()
    rows = [dict(file=FILES[i][0], family=FILES[i][1], weight=1 if mode=="fast" else FILES[i][4],
                 specialist=FILES[i][3]==3, values=predictions[i].tolist()) for i in PLANS[mode]]
    info = rag.KB[f"ICDR-{grade}"]
    result = dict(scan_id=uuid.uuid4().hex[:12],timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  hardware=HARDWARE, mode=mode,mode_label=MODES[mode],views=views,grade=grade,stage=info["title"],
                  triage=info["action"],confidence=float(probs[grade]),seconds=round(time.perf_counter()-start,2),
                  models=rows,base=base.tolist(),specialist=specialist.tolist() if specialist is not None else None,
                  final=final.tolist(),gates=gates.tolist(),probs=probs.tolist(),bio=features,scaled=scaled,
                  images=[raw_png,png(rgb[512]),cam])
    latest.clear()
    latest.update(scan=result)
    yield {"result":result}


def samples():
    return sorted(p.name for p in SAMPLES.iterdir() if p.is_file() and not p.is_symlink() and p.suffix.lower() in EXT) if SAMPLES.is_dir() else []


def read_image():
    name = request.form.get("sample")
    if name:
        if name not in samples():
            abort(404, "Sample image unavailable.")
        path = SAMPLES/name
        if path.stat().st_size > MAX_BYTES:
            abort(413, "Image exceeds 20 MiB.")
        data = path.read_bytes()
    else:
        upload = request.files.get("image")
        if upload is None:
            abort(400, "Choose a fundus image.")
        data = upload.stream.read(MAX_BYTES+1)
    if len(data) > MAX_BYTES:
        abort(413, "Image exceeds 20 MiB.")
    try:
        with Image.open(io.BytesIO(data)) as im:
            if im.width * im.height > 24_000_000:
                abort(413,"Image exceeds 24 megapixels.")
            if im.format not in {"JPEG","PNG","WEBP","TIFF","BMP"}:
                abort(415,"Unsupported image format.")
            return cv2.cvtColor(np.asarray(im.convert("RGB")),cv2.COLOR_RGB2BGR)
    except (OSError, ValueError, Image.DecompressionBombError, UnidentifiedImageError):
        abort(400, "Unreadable or damaged image.")


@app.before_request
def check_origin():
    if request.method == "POST" and request.headers.get("Origin") not in (None, request.host_url.rstrip("/")):
        abort(403, "Use the local dashboard.")


@app.after_request
def local_headers(response):
    response.headers.update({"Cache-Control":"no-store","X-Content-Type-Options":"nosniff",
        "Content-Security-Policy":"default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; form-action 'self'"})
    return response


@app.errorhandler(Exception)
def failure(error):
    if isinstance(error, HTTPException):
        return jsonify(error=error.description), error.code
    app.logger.exception("Request failed")
    return jsonify(error="Request failed. Check the local terminal for details."), 500


@app.get("/")
def index():
    return render_template("index.html",hardware=HARDWARE,count=sum((WEIGHTS/s[0]).is_file() for s in FILES),
                           samples=samples(),views=8 if DEVICE.type=="cuda" else 1)


@app.get("/api/status")
def status():
    return jsonify(ollama=rag.ready(), hardware=HARDWARE, checkpoints=sum((WEIGHTS/s[0]).is_file() for s in FILES))


@app.post("/api/predict")
def prediction():
    mode = request.form.get("mode","full")
    views = request.form.get("views",str(8 if DEVICE.type=="cuda" else 1))
    if mode not in PLANS or views not in {"1","4","8"}:
        abort(400,"Invalid mode or TTA setting.")
    image = read_image()
    missing = [FILES[i][0] for i in PLANS[mode] if not (WEIGHTS/FILES[i][0]).is_file()]
    if missing:
        abort(503,"Missing checkpoints in models/: " + ", ".join(missing))
    def stream():
        try:
            for event in predict(image,mode,int(views)):
                yield json.dumps(event,allow_nan=False)+"\n"
        except Exception as e:
            logging.exception("Inference failed")
            yield json.dumps({"error":f"Inference failed ({type(e).__name__}): {str(e)[:300]}"})+"\n"
    return Response(stream(),mimetype="application/x-ndjson")


def locked():
    body = request.get_json()
    if not isinstance(body,dict):
        abort(400,"Expected a JSON object.")
    supplied = body.get("scan",{})
    scan = latest.get("scan")
    if not scan or not isinstance(supplied,dict) or supplied.get("scan_id") != scan["scan_id"]:
        abort(409,"Run a new scan. This result is no longer active.")
    return body, scan


@app.post("/api/explain")
@app.post("/api/rag_qa")
def assistant():
    body, scan = locked()
    question = None
    if request.path.endswith("rag_qa"):
        question = body.get("question")
        if not isinstance(question,str) or not 1 <= len(question.strip()) <= 350:
            abort(400,"Enter a question of 1 to 350 characters.")
    model = body.get("model",rag.MODELS[0])
    if model not in rag.MODELS:
        abort(400,"Unsupported language model.")
    reply = rag.respond(scan, model, question)
    if question is None:
        latest["explanation"] = reply["answer"]
    return jsonify(reply)


@app.post("/api/download_report")
def report():
    from report_gen import build_report
    body, scan = locked()
    # Trust only the server's explanation for this scan, including when clients repost the JSON.
    explanation = latest.get("explanation") or rag.respond(scan,rag.MODELS[0],use_llm=False)["answer"]
    return send_file(io.BytesIO(build_report(scan,explanation)), mimetype="application/pdf",
                     as_attachment=True,download_name=f"retinal-audit-{scan['scan_id']}.pdf")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False, threaded=False)
