import os
import io
import argparse
import numpy as np
import cv2
from PIL import Image, ImageChops, ImageEnhance
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import joblib

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


# =========================
# File utils
# =========================
def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def list_images(folder: str, recursive: bool = True):
    paths = []
    if recursive:
        for dp, _, fns in os.walk(folder):
            for fn in fns:
                if fn.lower().endswith(IMG_EXTS):
                    paths.append(os.path.join(dp, fn))
    else:
        for fn in os.listdir(folder):
            if fn.lower().endswith(IMG_EXTS):
                paths.append(os.path.join(folder, fn))
    paths.sort()
    return paths


# =========================
# Triptych handling (train)
# =========================
def split_triptych(pil_img: Image.Image):
    """
    Split 3 panel horizontal:
      left = original
      mid  = tampered
      right= mask (GT)
    """
    w, h = pil_img.size
    panel_w = w // 3
    left  = pil_img.crop((0, 0, panel_w, h))
    mid   = pil_img.crop((panel_w, 0, 2 * panel_w, h))
    right = pil_img.crop((2 * panel_w, 0, w, h))
    return left, mid, right


# =========================
# ELA core
# =========================
def compute_ela_gray(pil_img: Image.Image, jpeg_quality: int, ela_scale: float):
    img_rgb = pil_img.convert("RGB")
    buf = io.BytesIO()
    img_rgb.save(buf, "JPEG", quality=jpeg_quality)
    buf.seek(0)

    resaved = Image.open(buf).convert("RGB")
    diff = ImageChops.difference(img_rgb, resaved)

    ela_img = ImageEnhance.Brightness(diff).enhance(ela_scale)
    ela_np = np.array(ela_img)
    ela_gray = cv2.cvtColor(ela_np, cv2.COLOR_RGB2GRAY)
    return ela_gray


def ela_features(ela_gray: np.ndarray):
    """
    Fitur statistik sederhana dari ELA map.
    """
    x = ela_gray.astype(np.float32).ravel()

    mean = float(np.mean(x))
    std = float(np.std(x))
    p50 = float(np.percentile(x, 50))
    p75 = float(np.percentile(x, 75))
    p90 = float(np.percentile(x, 90))
    p95 = float(np.percentile(x, 95))
    p99 = float(np.percentile(x, 99))
    mx = float(np.max(x))

    ratio_p95 = float(np.mean(x > p95))
    ratio_p99 = float(np.mean(x > p99))

    energy = float(np.mean(x ** 2))

    return np.array(
        [mean, std, p50, p75, p90, p95, p99, mx, ratio_p95, ratio_p99, energy],
        dtype=np.float32
    )


# =========================
# Mask + visualization helpers (predict)
# =========================
def make_suspicious_mask(ela_gray: np.ndarray, thr_percentile: float, open_iters: int, dilate_iters: int):
    thr = float(np.percentile(ela_gray, thr_percentile))
    _, mask = cv2.threshold(ela_gray, thr, 255, cv2.THRESH_BINARY)

    kernel = np.ones((3, 3), np.uint8)
    if open_iters > 0:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=open_iters)
    if dilate_iters > 0:
        mask = cv2.dilate(mask, kernel, iterations=dilate_iters)

    return mask, thr


def draw_boxes(image_rgb: np.ndarray, mask: np.ndarray, min_area_ratio: float):
    h, w = mask.shape
    min_area = int(min_area_ratio * h * w)

    nlabels, _, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    boxed = image_rgb.copy()
    regions = 0
    for i in range(1, nlabels):
        x, y, bw, bh, area = stats[i]
        if area >= min_area:
            regions += 1
            cv2.rectangle(boxed, (x, y), (x + bw, y + bh), (255, 255, 255), 2)
    return boxed, regions


def save_predict_visuals(
    pil_img: Image.Image,
    ela_gray: np.ndarray,
    pred_mask: np.ndarray,
    prob: float,
    pred: int,
    out_dir: str,
    base: str,
    jpeg_quality: int,
    ela_scale: float,
    thr_percentile: float,
    thr_val: float,
    regions: int,
    alpha: float
):
    """
    Save:
    - ORIGINAL
    - ELA_MAP (normalized)
    - SUSPICIOUS_MASK
    - OVERLAY
    - OVERLAY_BOXED
    - PANEL 2x2
    """
    ensure_dir(out_dir)

    img_np = np.array(pil_img.convert("RGB"))

    # ELA map normalize for display
    ela_norm = cv2.normalize(ela_gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # heatmap overlay
    heat = cv2.applyColorMap(ela_gray.astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    overlay = (img_np * (1.0 - alpha) + heat * alpha).astype(np.uint8)

    overlay_boxed, _ = draw_boxes(overlay, pred_mask, min_area_ratio=0.002)

    label_text = "TAMPERED (TEMPELAN)" if pred == 1 else "NOT TAMPERED (Bukan tempelan)"
    title = f"{label_text} | Prob(tampered)={prob:.4f} | jq={jpeg_quality}, scale={ela_scale}"

    orig_out = os.path.join(out_dir, f"{base}_ORIGINAL.jpg")
    ela_out = os.path.join(out_dir, f"{base}_ELA_MAP.png")
    mask_out = os.path.join(out_dir, f"{base}_SUSPICIOUS_MASK.png")
    overlay_out = os.path.join(out_dir, f"{base}_OVERLAY.jpg")
    boxed_out = os.path.join(out_dir, f"{base}_OVERLAY_BOXED.jpg")
    panel_out = os.path.join(out_dir, f"{base}_PANEL.png")

    Image.fromarray(img_np).save(orig_out, "JPEG")
    cv2.imwrite(ela_out, ela_norm)
    cv2.imwrite(mask_out, pred_mask)
    Image.fromarray(overlay).save(overlay_out, "JPEG")
    Image.fromarray(overlay_boxed).save(boxed_out, "JPEG")

    # Build panel 2x2: Original | ELA | Mask | Overlay boxed
    h, w = ela_gray.shape
    orig_res = cv2.resize(img_np, (w, h), interpolation=cv2.INTER_AREA)
    ela_rgb = cv2.cvtColor(ela_norm, cv2.COLOR_GRAY2RGB)
    mask_rgb = cv2.cvtColor(pred_mask, cv2.COLOR_GRAY2RGB)
    ovl_res = cv2.resize(overlay_boxed, (w, h), interpolation=cv2.INTER_AREA)

    top = np.hstack([orig_res, ela_rgb])
    bot = np.hstack([mask_rgb, ovl_res])
    panel = np.vstack([top, bot])

    panel_bgr = cv2.cvtColor(panel, cv2.COLOR_RGB2BGR)
    cv2.putText(panel_bgr, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(
        panel_bgr,
        f"thr_pct={thr_percentile}, thr_val={thr_val:.2f}, regions={regions}",
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )
    cv2.imwrite(panel_out, panel_bgr)

    return {
        "title": title,
        "orig_out": orig_out,
        "ela_out": ela_out,
        "mask_out": mask_out,
        "overlay_out": overlay_out,
        "boxed_out": boxed_out,
        "panel_out": panel_out,
    }


# =========================
# Training
# =========================
def build_dataset_from_triptych(triptych_dir: str, jpeg_quality: int, ela_scale: float, limit: int | None, recursive: bool):
    """
    Setiap file triptych menghasilkan 2 sampel:
    - left (orig) -> y=0
    - mid  (tampered) -> y=1
    """
    files = list_images(triptych_dir, recursive=recursive)
    if not files:
        raise FileNotFoundError(f"Tidak ada file gambar di: {triptych_dir}")
    if limit is not None:
        files = files[:limit]

    X, y = [], []
    used = 0
    for p in files:
        try:
            img = Image.open(p)
            left, mid, _ = split_triptych(img)

            ela_left = compute_ela_gray(left, jpeg_quality, ela_scale)
            ela_mid = compute_ela_gray(mid, jpeg_quality, ela_scale)

            X.append(ela_features(ela_left))
            y.append(0)

            X.append(ela_features(ela_mid))
            y.append(1)

            used += 1
        except Exception as e:
            print(f"[WARN] skip {p} -> {e}")

    if not X:
        raise RuntimeError("Dataset kosong setelah parsing. Pastikan file input benar-benar triptych.")

    return np.stack(X, axis=0), np.array(y, dtype=np.int32), used


def train_model(X, y, seed: int):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=seed, stratify=y
    )

    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(max_iter=2000, class_weight="balanced"))
    ])
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]

    print("\n=== Confusion Matrix ===")
    print(confusion_matrix(y_test, y_pred))

    print("\n=== Classification Report ===")
    print(classification_report(y_test, y_pred, digits=4))

    try:
        auc = roc_auc_score(y_test, y_prob)
        print(f"ROC-AUC: {auc:.4f}")
    except Exception:
        pass

    return clf


# =========================
# Predict
# =========================
def predict_one(model, pil_img: Image.Image, jpeg_quality: int, ela_scale: float):
    ela_gray = compute_ela_gray(pil_img, jpeg_quality, ela_scale)
    feat = ela_features(ela_gray).reshape(1, -1)
    prob = float(model.predict_proba(feat)[0, 1])
    pred = int(prob >= 0.5)
    return pred, prob, ela_gray


# =========================
# Main
# =========================
def main():
    ap = argparse.ArgumentParser("Train & Predict (with Visual) using ELA features")
    ap.add_argument("--mode", choices=["train", "predict"], required=True)

    # common ELA params
    ap.add_argument("--jpeg_quality", type=int, default=95)
    ap.add_argument("--ela_scale", type=float, default=15.0)

    # TRAIN args
    ap.add_argument("--triptych_dir", default=None, help="Folder berisi gambar triptych (orig|tampered|mask)")
    ap.add_argument("--recursive", action="store_true", help="Scan triptych_dir secara rekursif")
    ap.add_argument("--limit", type=int, default=None, help="Batasi jumlah file triptych untuk training")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model_out", default="ela_lr_model.joblib")

    # PREDICT args
    ap.add_argument("--model", default=None, help="Path model .joblib (default: pakai --model_out jika ada)")
    ap.add_argument("--image", default=None, help="Path 1 gambar untuk diprediksi")
    ap.add_argument("--out_dir", default="output_predict_visual")

    # visual/localization params (predict)
    ap.add_argument("--thr_percentile", type=float, default=97.0)
    ap.add_argument("--open_iters", type=int, default=1)
    ap.add_argument("--dilate_iters", type=int, default=1)
    ap.add_argument("--alpha", type=float, default=0.55)
    ap.add_argument("--min_area_ratio", type=float, default=0.002)

    args = ap.parse_args()

    if args.mode == "train":
        if not args.triptych_dir:
            raise ValueError("--triptych_dir wajib untuk mode train")

        X, y, used_files = build_dataset_from_triptych(
            args.triptych_dir, args.jpeg_quality, args.ela_scale, args.limit, args.recursive
        )
        print(f"[INFO] Triptych files used: {used_files}")
        print(f"[INFO] Samples built: X={X.shape}, y={y.shape} | tampered ratio={y.mean():.3f}")

        model = train_model(X, y, args.seed)

        joblib.dump(
            {"model": model, "jpeg_quality": args.jpeg_quality, "ela_scale": args.ela_scale},
            args.model_out
        )
        print(f"[OK] Model saved: {args.model_out}")

    elif args.mode == "predict":
        model_path = args.model if args.model else args.model_out
        if not model_path or not os.path.isfile(model_path):
            raise FileNotFoundError(f"Model tidak ditemukan: {model_path}")
        if not args.image or not os.path.isfile(args.image):
            raise FileNotFoundError(f"File gambar tidak ditemukan: {args.image}")

        pack = joblib.load(model_path)
        model = pack["model"]
        jpeg_quality = pack.get("jpeg_quality", args.jpeg_quality)
        ela_scale = pack.get("ela_scale", args.ela_scale)

        pil_img = Image.open(args.image).convert("RGB")
        pred, prob, ela_gray = predict_one(model, pil_img, jpeg_quality, ela_scale)

        # suspicious mask for visualization/localization
        pred_mask, thr_val = make_suspicious_mask(
            ela_gray, args.thr_percentile, args.open_iters, args.dilate_iters
        )
        # boxes
        img_np = np.array(pil_img.convert("RGB"))
        heat = cv2.applyColorMap(ela_gray.astype(np.uint8), cv2.COLORMAP_JET)
        heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
        overlay = (img_np * (1.0 - args.alpha) + heat * args.alpha).astype(np.uint8)
        overlay_boxed, regions = draw_boxes(overlay, pred_mask, args.min_area_ratio)

        base = os.path.splitext(os.path.basename(args.image))[0]
        res = save_predict_visuals(
            pil_img=pil_img,
            ela_gray=ela_gray,
            pred_mask=pred_mask,
            prob=prob,
            pred=pred,
            out_dir=args.out_dir,
            base=base,
            jpeg_quality=jpeg_quality,
            ela_scale=ela_scale,
            thr_percentile=args.thr_percentile,
            thr_val=thr_val,
            regions=regions,
            alpha=args.alpha
        )

        print(res["title"])
        print(f"Saved panel: {res['panel_out']}")


if __name__ == "__main__":
    main()
