from pathlib import Path
import argparse
import random
import shutil


def copy_set(items, lbl_dir, out_i, out_l):
    for p in items:
        shutil.copy2(p, out_i / p.name)
        shutil.copy2(lbl_dir / f"{p.stem}.txt", out_l / f"{p.stem}.txt")


def main(args):
    random.seed(args.seed)
    img_dir = Path(args.images)
    lbl_dir = Path(args.labels)

    train_img = Path(args.train_images)
    train_lbl = Path(args.train_labels)
    val_img = Path(args.val_images)
    val_lbl = Path(args.val_labels)

    for d in [train_img, train_lbl, val_img, val_lbl]:
        if args.reset and d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    imgs = [p for p in sorted(img_dir.glob("*.png")) if (lbl_dir / f"{p.stem}.txt").exists()]
    if not imgs:
        print(f"No paired images/labels found under {img_dir}")
        return

    random.shuffle(imgs)
    n = len(imgs)
    n_val = max(1, int(args.val_ratio * n))
    val = imgs[:n_val]
    train = imgs[n_val:]

    copy_set(train, lbl_dir, train_img, train_lbl)
    copy_set(val, lbl_dir, val_img, val_lbl)
    print("train:", len(train), "val:", len(val))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="划分分割数据集 train/val，默认路径 data/images & data/labels")
    parser.add_argument("--images", default="data/images")
    parser.add_argument("--labels", default="data/labels")
    parser.add_argument("--train-images", default="data/images_train")
    parser.add_argument("--train-labels", default="data/labels_train")
    parser.add_argument("--val-images", default="data/images_val")
    parser.add_argument("--val-labels", default="data/labels_val")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reset", action="store_true", help="划分前清理输出目录")
    main(parser.parse_args())
