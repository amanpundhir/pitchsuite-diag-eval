import json, math, os, random, sys, time
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler
import torchvision.transforms as T

sys.path.insert(0, "/content/deep-person-reid")
from torchreid.models import build_model

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

GSR_TRAIN = Path("/content/sn_gsr/train")
GSR_VALID = Path("/content/sn_gsr/valid")
INIT_WEIGHTS = Path("/content/drive/MyDrive/pitchsuite_fastpath/assets/eval_bundle_v2/osnet_ain_x1_0_msmt17.pth")
OUT_DIR = Path("/content/drive/MyDrive/pitchsuite_fastpath")
OUT_DIR.mkdir(parents=True, exist_ok=True)
BEST_CKPT = OUT_DIR / "osnet_ain_sngsr_best.pth"
METRICS_JSON = OUT_DIR / "osnet_sngsr_metrics.json"


def _parse_bbox(ann):
    bbox = ann.get("bbox_image")
    if isinstance(bbox, dict):
        bw, bh = float(bbox["w"]), float(bbox["h"])
        if "x" in bbox and "y" in bbox:
            x, y = float(bbox["x"]), float(bbox["y"])
        elif "x_center" in bbox and "y_center" in bbox:
            x, y = float(bbox["x_center"]) - 0.5 * bw, float(bbox["y_center"]) - 0.5 * bh
        else:
            return None
        return (x, y, x + bw, y + bh)
    elif isinstance(bbox, list) and len(bbox) >= 4:
        x, y, bw, bh = map(float, bbox[:4])
        return (x, y, x + bw, y + bh)
    return None


def _box_iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    ua = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    ub = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1.0, ua + ub - inter)


def build_crop_index(split_dir: Path, max_per_id: int = 24, min_h: int = 56, min_w: int = 18, max_iou: float = 0.55):
    """Returns list of (img_path, box, global_pid, team_key, frame_idx)."""
    seq_dirs = sorted(p.parent for p in split_dir.rglob("Labels-GameState.json"))
    print(f"[index] {split_dir.name}: {len(seq_dirs)} sequences", flush=True)
    by_pid = defaultdict(list)
    for sd in seq_dirs:
        data = json.loads((sd / "Labels-GameState.json").read_text(encoding="utf-8"))
        cat_map = {int(c["id"]): str(c.get("name", "")).lower() for c in data.get("categories", [])}
        imgs = sorted(data.get("images", []), key=lambda x: str(x.get("file_name", "")))
        iid_to_info = {}
        for fidx, im in enumerate(imgs):
            raw_iid = im.get("image_id") if "image_id" in im else im.get("id")
            if raw_iid is None:
                continue
            iid_to_info[str(raw_iid)] = (sd / "img1" / str(im["file_name"]), fidx)

        anns_by_f = defaultdict(list)
        for ann in data.get("annotations", []):
            iid = str(ann.get("image_id", ""))
            if iid not in iid_to_info:
                continue
            attrs = ann.get("attributes") or {}
            role = str(attrs.get("role") or cat_map.get(int(ann.get("category_id", -1)), "")).lower()
            if "ball" in role:
                continue
            if not any(k in role for k in ("player", "person", "goal", "gk", "ref")):
                continue
            box = _parse_bbox(ann)
            if box is None:
                continue
            tid = int(ann.get("track_id", -1))
            if tid < 0:
                continue
            team = str(attrs.get("team") or "unk").lower()
            anns_by_f[iid].append((box, tid, team))

        for iid, items in anns_by_f.items():
            img_p, fidx = iid_to_info[iid]
            if not img_p.exists():
                continue
            boxes = [it[0] for it in items]
            for i, (box, tid, team) in enumerate(items):
                bw, bh = box[2] - box[0], box[3] - box[1]
                if bh < min_h or bw < min_w:
                    continue
                # Skip heavily overlapping crowd blobs so identity stays pure
                max_ov = max((_box_iou(box, boxes[j]) for j in range(len(boxes)) if j != i), default=0.0)
                if max_ov > max_iou:
                    continue
                pid = f"{sd.name}__{tid}"
                by_pid[pid].append((str(img_p), box, pid, f"{sd.name}__{team}", fidx))

    # Filter IDs with >= 4 clean crops & evenly subsample up to max_per_id
    items_out = []
    valid_pids = []
    for pid, rows in sorted(by_pid.items()):
        if len(rows) < 4:
            continue
        rows.sort(key=lambda r: r[4])
        if len(rows) > max_per_id:
            idxs = np.linspace(0, len(rows) - 1, max_per_id).round().astype(int)
            rows = [rows[i] for i in idxs]
        items_out.extend(rows)
        valid_pids.append(pid)
    print(f"[index] {split_dir.name}: {len(valid_pids)} IDs, {len(items_out)} clean crops", flush=True)
    return items_out, valid_pids


def materialize_crops(items, out_dir: Path, size_hw=(256, 128)):
    """Save clean JPEG crops on fast local SSD grouped by frame to minimize disk reads."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_p = out_dir / "manifest.json"
    if manifest_p.exists():
        data = json.loads(manifest_p.read_text())
        print(f"[crops] Reusing cached {len(data)} crops at {out_dir}", flush=True)
        return data

    by_img = defaultdict(list)
    for idx, (img_p, box, pid, team_key, fidx) in enumerate(items):
        by_img[img_p].append((idx, box, pid, team_key, fidx))

    records = []
    t0 = time.time()
    n_imgs = len(by_img)
    for k, (img_p, rows) in enumerate(by_img.items()):
        img = cv2.imread(img_p)
        if img is None:
            continue
        H, W = img.shape[:2]
        for idx, (x1, y1, x2, y2), pid, team_key, fidx in rows:
            # Small 4% vertical padding preserves head/hair + boots cleanly
            bw, bh = x2 - x1, y2 - y1
            px1 = max(0, int(round(x1 - 0.04 * bw)))
            py1 = max(0, int(round(y1 - 0.04 * bh)))
            px2 = min(W, int(round(x2 + 0.04 * bw)))
            py2 = min(H, int(round(y2 + 0.04 * bh)))
            if px2 - px1 < 8 or py2 - py1 < 16:
                continue
            crop = img[py1:py2, px1:px2]
            crop = cv2.resize(crop, (size_hw[1], size_hw[0]), interpolation=cv2.INTER_LINEAR)
            out_p = out_dir / f"{idx:06d}.jpg"
            cv2.imwrite(str(out_p), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            records.append([str(out_p), pid, team_key, int(fidx)])
        if (k + 1) % 2000 == 0 or (k + 1) == n_imgs:
            print(f"[crops] {k+1}/{n_imgs} frames -> {len(records)} crops ({time.time()-t0:.1f}s)", flush=True)

    manifest_p.write_text(json.dumps(records))
    return records


class CropDataset(Dataset):
    def __init__(self, records, pid_to_idx, transform):
        self.records = records
        self.pid_to_idx = pid_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        path, pid, _, _ = self.records[i]
        img = cv2.imread(path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return self.transform(img), self.pid_to_idx[pid]


class PKSampler(Sampler):
    def __init__(self, records, pid_to_idx, p=16, k=4):
        self.p = p
        self.k = k
        self.by_pid = defaultdict(list)
        for idx, (_, pid, _, _) in enumerate(records):
            self.by_pid[pid_to_idx[pid]].append(idx)
        self.pids = list(self.by_pid.keys())
        self.batch_size = p * k

    def __iter__(self):
        pids = self.pids.copy()
        random.shuffle(pids)
        out = []
        for i in range(0, len(pids) - self.p + 1, self.p):
            for pid in pids[i:i + self.p]:
                idxs = self.by_pid[pid]
                if len(idxs) >= self.k:
                    out.extend(random.sample(idxs, self.k))
                else:
                    out.extend(random.choices(idxs, k=self.k))
        return iter(out)

    def __len__(self):
        return (len(self.pids) // self.p) * self.p * self.k


def batch_hard_triplet(emb, labels, margin=0.3):
    emb = F.normalize(emb, p=2, dim=1)
    dist = torch.clamp(2.0 - 2.0 * (emb @ emb.t()), min=1e-12).sqrt()
    mask_pos = labels.unsqueeze(0) == labels.unsqueeze(1)
    mask_neg = ~mask_pos
    hardest_pos = (dist * mask_pos.float()).max(dim=1).values
    dist_neg = dist + mask_pos.float() * 1e6
    hardest_neg = dist_neg.min(dim=1).values
    loss = F.relu(hardest_pos - hardest_neg + margin).mean()
    return loss


@torch.no_grad()
def evaluate_same_team_retrieval(model, val_records, device, tfm):
    """Cross-time retrieval inside each sequence (query = early half, gallery = late half).
    Reports BOTH all-ID and harder SAME-TEAM Rank-1 & mAP."""
    model.eval()
    paths = [r[0] for r in val_records]
    pids = [r[1] for r in val_records]
    teams = [r[2] for r in val_records]
    fidxs = np.array([r[3] for r in val_records])

    feats = []
    bs = 128
    for i in range(0, len(paths), bs):
        batch = []
        for p in paths[i:i + bs]:
            img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
            batch.append(tfm(img))
        x = torch.stack(batch).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            f = model(x)
        f = F.normalize(f.float(), p=2, dim=1).cpu().numpy()
        feats.append(f)
    feats = np.concatenate(feats, axis=0)

    # Group by sequence
    by_seq = defaultdict(list)
    for idx, pid in enumerate(pids):
        seq = pid.split("__")[0]
        by_seq[seq].append(idx)

    r1_all, r1_same = [], []
    ap_all, ap_same = [], []
    for seq, idxs in by_seq.items():
        # Split each track's observations into early (query) vs late (gallery)
        by_p = defaultdict(list)
        for i in idxs:
            by_p[pids[i]].append(i)
        q_idx, g_idx = [], []
        for p, pi in by_p.items():
            pi.sort(key=lambda j: fidxs[j])
            if len(pi) < 4:
                continue
            q_idx.append(pi[0])
            g_idx.extend(pi[len(pi) // 2:])
        if len(q_idx) < 4 or len(g_idx) < 4:
            continue
        Q = feats[q_idx]
        G = feats[g_idx]
        sim = Q @ G.T
        g_pids = np.array([pids[j] for j in g_idx])
        g_teams = np.array([teams[j] for j in g_idx])
        for qi, idx_q in enumerate(q_idx):
            qp, qt = pids[idx_q], teams[idx_q]
            order = np.argsort(-sim[qi])
            # All-player in seq
            matches = (g_pids[order] == qp)
            if matches.any():
                r1_all.append(float(matches[0]))
                pos = np.where(matches)[0]
                ap_all.append(float(np.mean([(r + 1) / (p + 1) for r, p in enumerate(pos)])))
            # Hard SAME-TEAM only
            st_mask = (g_teams[order] == qt)
            if st_mask.sum() >= 2:
                st_m = matches[st_mask]
                if st_m.any():
                    r1_same.append(float(st_m[0]))
                    pos = np.where(st_m)[0]
                    ap_same.append(float(np.mean([(r + 1) / (p + 1) for r, p in enumerate(pos)])))

    return {
        "n_queries": len(r1_all),
        "n_same_team_queries": len(r1_same),
        "all_rank1": round(100.0 * float(np.mean(r1_all)), 2) if r1_all else 0.0,
        "all_mAP": round(100.0 * float(np.mean(ap_all)), 2) if ap_all else 0.0,
        "same_team_rank1": round(100.0 * float(np.mean(r1_same)), 2) if r1_same else 0.0,
        "same_team_mAP": round(100.0 * float(np.mean(ap_same)), 2) if ap_same else 0.0,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== OSNet-AIN SN-GSR Fine-Tuning on {device} ===", flush=True)

    train_items, train_pids = build_crop_index(GSR_TRAIN, max_per_id=20)
    val_items, val_pids = build_crop_index(GSR_VALID, max_per_id=10)

    train_records = materialize_crops(train_items, Path("/content/osnet_crops/train"))
    val_records = materialize_crops(val_items, Path("/content/osnet_crops/valid"))

    # Rebuild pid map strictly from materialized records
    uniq_pids = sorted({r[1] for r in train_records})
    pid_to_idx = {p: i for i, p in enumerate(uniq_pids)}
    num_classes = len(uniq_pids)
    print(f"Training identities: {num_classes} | train crops: {len(train_records)} | val crops: {len(val_records)}", flush=True)

    train_tfm = T.Compose([
        T.ToPILImage(),
        T.RandomHorizontalFlip(0.5),
        T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.04),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        T.RandomErasing(p=0.35, scale=(0.02, 0.18)),
    ])
    val_tfm = T.Compose([
        T.ToPILImage(),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    ds = CropDataset(train_records, pid_to_idx, train_tfm)
    sampler = PKSampler(train_records, pid_to_idx, p=16, k=4)
    dl = DataLoader(ds, batch_size=sampler.batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)

    # Load pretrained MSMT17 weights
    model = build_model("osnet_ain_x1_0", num_classes=num_classes, loss="softmax", pretrained=False)
    sd = torch.load(INIT_WEIGHTS, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    sd = {k.replace("module.", ""): v for k, v in sd.items() if not k.startswith("classifier.") and not k.startswith("module.classifier.")}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"Loaded MSMT17 init: missing={len(missing)}, unexpected={len(unexpected)}", flush=True)
    model.to(device)

    # Baseline retrieval BEFORE fine-tuning
    base_metrics = evaluate_same_team_retrieval(model, val_records, device, val_tfm)
    print(f"[BEFORE] MSMT17 baseline: {base_metrics}", flush=True)

    epochs = 12
    optimizer = torch.optim.AdamW(model.parameters(), lr=3.5e-4, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    ce_loss = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler("cuda")

    best_score = base_metrics["same_team_mAP"]
    history = [{"epoch": 0, **base_metrics}]

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tot_ce = tot_tri = 0.0
        steps = 0
        for imgs, labels in dl:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                outputs, features = model(imgs)
                l_ce = ce_loss(outputs, labels)
                l_tri = batch_hard_triplet(features.float(), labels, margin=0.3)
                loss = l_ce + l_tri
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            tot_ce += float(l_ce.item())
            tot_tri += float(l_tri.item())
            steps += 1
        scheduler.step()
        val_m = evaluate_same_team_retrieval(model, val_records, device, val_tfm)
        row = {
            "epoch": ep,
            "lr": round(scheduler.get_last_lr()[0], 6),
            "ce_loss": round(tot_ce / max(1, steps), 4),
            "tri_loss": round(tot_tri / max(1, steps), 4),
            "sec": round(time.time() - t0, 1),
            **val_m,
        }
        history.append(row)
        print(f"[ep {ep:02d}/{epochs}] ce={row['ce_loss']:.4f} tri={row['tri_loss']:.4f} | "
              f"all R1={row['all_rank1']:.2f} mAP={row['all_mAP']:.2f} | "
              f"SAME-TEAM R1={row['same_team_rank1']:.2f} mAP={row['same_team_mAP']:.2f} ({row['sec']}s)", flush=True)

        if val_m["same_team_mAP"] > best_score:
            best_score = val_m["same_team_mAP"]
            # Save backbone-only state_dict matching PitchSuite reid.py!
            clean_sd = {k: v.cpu() for k, v in model.state_dict().items() if not k.startswith("classifier.")}
            torch.save(clean_sd, BEST_CKPT)
            print(f"  -> SAVED NEW BEST {BEST_CKPT} (same_team_mAP={best_score:.2f})", flush=True)

    METRICS_JSON.write_text(json.dumps({
        "init_weights": str(INIT_WEIGHTS),
        "best_ckpt": str(BEST_CKPT),
        "baseline_msmt17": base_metrics,
        "best_same_team_mAP": best_score,
        "history": history,
    }, indent=2))
    print("TRAINING_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
