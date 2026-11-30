"""Fine-tune YOLO11 on the native-resolution tiles (player, ball).

  python -m offside.yolo_train <data.yaml> <project_dir> [--model yolo11s.pt] [--epochs 30] [--batch 12]
Top-down view: vertical and horizontal flips are both valid; scale augmentation is kept small so the
~14 px ball does not vanish.
"""
import argparse

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("project")
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--name", default="y11s_tile1280")
    ap.add_argument("--lr0", type=float, default=0.01)
    a = ap.parse_args()
    model = YOLO(a.model)
    model.train(data=a.data, imgsz=1280, epochs=a.epochs, batch=a.batch, workers=8, device=0,
                project=a.project, name=a.name, exist_ok=True, patience=10, close_mosaic=5,
                fliplr=0.5, flipud=0.5, degrees=0.0, scale=0.25, translate=0.1, mosaic=1.0,
                hsv_h=0.0, hsv_s=0.3, hsv_v=0.3, plots=True, seed=0, lr0=a.lr0)
    metrics = model.val(data=a.data, imgsz=1280, batch=a.batch, device=0, split="val")
    print("VAL", metrics.box.map50, metrics.box.map, list(metrics.box.maps))


if __name__ == "__main__":
    main()
