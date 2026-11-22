"""Compare MobileNetV2 and GNN parking predictions on one camera frame."""
import argparse
import json
from pathlib import Path

import cv2
import torch

import main as detector
from slot_context import load_context, slot_geometry
from train_context import read_frames, full_frame_path


DEFAULT_LABELS = (detector.PROJECT_DIR / "dataset" / "CNR-EXT-Patches-150x150"
                  / "LABELS" / "test.txt")
DEFAULT_CONTEXT = detector.PROJECT_DIR / "models" / "slot_context.pth"
DEFAULT_OUTPUT = detector.PROJECT_DIR / "output" / "parking_comparison.jpg"
WHITE = (255, 255, 255)
BOX_COLORS = {"Occupied": (0, 0, 255), "Vacant": (0, 255, 0)}


def frame_labels(image_path, image_root, label_file):
    # Match the full relative path, which identifies weather, date, and camera.
    try:
        relative = image_path.resolve().relative_to(image_root.resolve())
    except ValueError:
        return {}
    key = relative.with_name(relative.stem.replace(".", "") + ".jpg")
    return read_frames(label_file).get(key, {}) if label_file.is_file() else {}


@torch.inference_mode()
def predict(image, camera_csv, checkpoint):
    baseline, mapping = detector.load_model()
    context = load_context(checkpoint, detector.MODEL_PATH, detector.device)
    crops, spaces = detector.extract_frame_slots(image, camera_csv)
    features, original = context.encode(baseline, crops.to(detector.device))
    geometry = slot_geometry(spaces, image.shape).to(detector.device)
    refined = context(features, original, geometry)
    return spaces, original.argmax(dim=1).tolist(), refined.argmax(dim=1).tolist(), mapping


def draw_panel(image, title, slots, predictions, disagreements, truth, class_names):
    # Put the title above the photo to keep it clear of the parking spaces.
    panel = cv2.copyMakeBorder(image, 64, 0, 0, 0, cv2.BORDER_CONSTANT, value=(24, 24, 24))
    pairs = [(label, truth[int(space["id"])])
             for (space, *_), label in zip(slots, predictions) if int(space["id"]) in truth]
    summary = f"Changed slots: {sum(disagreements)}"
    if pairs:
        summary += f"  |  Correct: {sum(actual == predicted for predicted, actual in pairs)}/{len(pairs)}"
    cv2.putText(panel, title, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, WHITE, 2, cv2.LINE_AA)
    cv2.putText(panel, summary, (12, 51), cv2.FONT_HERSHEY_SIMPLEX, 0.53, WHITE, 1, cv2.LINE_AA)

    for (space, x1, y1, x2, y2), prediction, changed in zip(slots, predictions, disagreements):
        if not changed:
            continue
        status = class_names[prediction]
        polygon = space.get("polygon")
        if polygon is not None:
            polygon = polygon.copy()
            polygon[:, 1] += 64
        if polygon is not None:
            cv2.polylines(panel, [polygon.astype("int32")], True, BOX_COLORS[status], 2)
        else:
            cv2.rectangle(panel, (x1, y1 + 64), (x2, y2 + 64), BOX_COLORS[status], 2)
        label = f'{space["id"]}: {status}'
        actual = truth.get(int(space["id"]))
        if actual is not None:
            label += f" (true: {class_names[actual]})"
        (text_width, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        origin = (max(0, min(x1, panel.shape[1] - text_width - 4)), max(78, y1 + 60))
        cv2.putText(panel, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0),
                    3, cv2.LINE_AA)
        cv2.putText(panel, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.48, WHITE,
                    1, cv2.LINE_AA)
    return panel


def run(args):
    image = cv2.imread(str(args.image))
    if image is None:
        raise ValueError(f"Could not read image: {args.image}")

    slots, baseline, gnn, mapping = predict(image, args.camera_csv, args.context)
    label_file = args.labels or DEFAULT_LABELS
    raw_truth = frame_labels(args.image, args.image_root, label_file)
    # CNR-EXT stores free=0 and busy=1. Translate those into the model's indices.
    label_map = {0: mapping["free"], 1: mapping["busy"]}
    truth = {slot: label_map[label] for slot, label in raw_truth.items()}
    class_names = {mapping["free"]: "Vacant", mapping["busy"]: "Occupied"}
    disagreements = [first != second for first, second in zip(baseline, gnn)]
    left = draw_panel(image, "MobileNetV2 baseline", slots, baseline, disagreements, truth, class_names)
    right = draw_panel(image, "MobileNetV2 + GNN", slots, gnn, disagreements, truth, class_names)
    comparison = cv2.hconcat([left, right])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), comparison):
        raise OSError(f"Could not save comparison: {args.output}")

    print(f"Changed predictions: {sum(disagreements)} of {len(slots)} slots")
    if not any(int(space["id"]) in truth for space, *_ in slots):
        print("No matching ground-truth labels for this frame. Outlines show disagreements only.")
    for (space, *_), first, second in zip(slots, baseline, gnn):
        if first != second:
            actual = truth.get(int(space["id"]))
            print(f'Slot {space["id"]}: {class_names[first]} -> {class_names[second]}'
                  f' | truth: {class_names.get(actual, "unavailable")}')
    print(f"Saved comparison: {args.output}")

    if not args.no_display:
        cv2.namedWindow("Parking comparison", cv2.WINDOW_NORMAL)
        height, width = comparison.shape[:2]
        display_width = min(width, 1400)
        cv2.resizeWindow("Parking comparison", display_width, round(height * display_width / width))
        cv2.imshow("Parking comparison", comparison)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def classify_change(first, second, actual):
    """Only verified, labeled disagreements count as fixes or new errors."""
    if actual is None:
        return None
    if first != actual and second == actual:
        return "gnn_fixes_geometry"
    if first == actual and second != actual:
        return "gnn_introduces_error"
    return None


def example_image(image, slots, index, first, second, actual, names, category):
    # Focus on the selected slot and some surrounding context for readable slides.
    _, x1, y1, x2, y2 = slots[index]
    margin = max(80, x2 - x1, y2 - y1)
    left, top = max(0, x1 - margin), max(0, y1 - margin)
    right, bottom = min(image.shape[1], x2 + margin), min(image.shape[0], y2 + margin)
    space = dict(slots[index][0])
    polygon = space.get("polygon")
    if polygon is not None:
        polygon = polygon.copy()
        polygon[:, 0] -= left
        polygon[:, 1] -= top
        space["polygon"] = polygon
    selected = [(space, x1 - left, y1 - top, x2 - left, y2 - top)]
    # Pad narrow crops so headers and the ground-truth label remain readable.
    crop = image[top:bottom, left:right]
    crop = cv2.copyMakeBorder(crop, 0, 0, 0, max(0, 640 - crop.shape[1]),
                              cv2.BORDER_CONSTANT, value=(24, 24, 24))
    truth = {int(space["id"]): actual}
    panels = [draw_panel(crop, title, selected, [prediction], [True], truth, names)
              for title, prediction in (("MobileNetV2 + geometry (no messages)", first),
                                        ("MobileNetV2 + geometry + GNN", second))]
    result = cv2.hconcat(panels)
    result = cv2.copyMakeBorder(result, 52, 0, 0, 0, cv2.BORDER_CONSTANT, value=(24, 24, 24))
    title = "GNN fixes geometry-only" if category == "gnn_fixes_geometry" else "GNN introduces a new error"
    cv2.putText(result, f"{title} | Slot {space['id']} | Actual: {names[actual]}",
                (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2, cv2.LINE_AA)
    return result


@torch.inference_mode()
def find_examples(args):
    """Search labeled frames once; share the frozen encoder between both heads."""
    frames = read_frames(args.labels or DEFAULT_LABELS)
    baseline, mapping = detector.load_model()
    baseline.eval()
    geometry_model = load_context(args.geometry_checkpoint, detector.MODEL_PATH, detector.device)
    gnn = load_context(args.context, detector.MODEL_PATH, detector.device)
    if geometry_model.neighbors != 0 or gnn.neighbors <= 0:
        raise ValueError("Use a neighbors=0 geometry checkpoint and a neighbors>0 GNN checkpoint.")
    names = {mapping["free"]: "Vacant", mapping["busy"]: "Occupied"}
    label_map = {0: mapping["free"], 1: mapping["busy"]}
    csv_root = args.camera_csvs or args.image_root.parent
    args.examples_dir.mkdir(parents=True, exist_ok=True)
    counts = {"gnn_fixes_geometry": 0, "gnn_introduces_error": 0}
    records = []
    scanned = 0
    for relative, raw_truth in sorted(frames.items()):
        if args.max_frames and scanned >= args.max_frames:
            break
        image_path = full_frame_path(args.image_root, relative)
        camera_csv = csv_root / (relative.parent.name + ".csv")
        if not camera_csv.is_file():
            raise FileNotFoundError(f"Missing camera CSV: {camera_csv}. Set --camera-csvs to its folder.")
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Could not read image: {image_path}")
        crops, slots = detector.extract_frame_slots(image, camera_csv)
        features, logits = gnn.encode(baseline, crops.to(detector.device))
        geometry = slot_geometry(slots, image.shape).to(detector.device)
        first = geometry_model(features, logits, geometry).argmax(dim=1).tolist()
        second = gnn(features, logits, geometry).argmax(dim=1).tolist()
        truth = {slot: label_map[label] for slot, label in raw_truth.items()}
        for index, ((space, *_), a, b) in enumerate(zip(slots, first, second)):
            actual = truth.get(int(space["id"]))
            category = classify_change(a, b, actual)
            if category is None or counts[category] >= args.examples_per_type:
                continue
            counts[category] += 1
            output = args.examples_dir / f"{category}_{counts[category]:02d}.jpg"
            visual = example_image(image, slots, index, a, b, actual, names, category)
            if not cv2.imwrite(str(output), visual):
                raise OSError(f"Could not save {output}")
            records.append({"category": category, "frame": str(image_path.resolve()),
                "camera_csv": str(camera_csv.resolve()), "slot_id": int(space["id"]),
                "actual": names[actual], "geometry_prediction": names[a],
                "gnn_prediction": names[b], "visual": str(output.resolve())})
            print(f"Saved {output} | slot {space['id']} | actual {names[actual]}", flush=True)
        scanned += 1
        if scanned % 25 == 0:
            print(f"Scanned {scanned}/{len(frames)} frames | {counts}", flush=True)
        if all(count >= args.examples_per_type for count in counts.values()):
            break
    report = {"frames_scanned": scanned, "counts": counts,
              "note": "Illustrative examples, not aggregate evaluation or causal attribution.",
              "baseline_checkpoint": str(detector.MODEL_PATH),
              "geometry_checkpoint": str(args.geometry_checkpoint.resolve()),
              "gnn_checkpoint": str(args.context.resolve()), "examples": records}
    (args.examples_dir / "examples.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Finished after {scanned} frames. {counts}", flush=True)
    for category, count in counts.items():
        if count < args.examples_per_type:
            print(f"Only {count} example(s) found for {category} in the searched frames.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="Full camera frame")
    parser.add_argument("--camera-csv", type=Path, help="CSV for this camera")
    parser.add_argument("--context", type=Path, default=DEFAULT_CONTEXT)
    parser.add_argument("--image-root", type=Path, default=detector.DATA_DIR,
                        help="Root with the weather folders for matching ground truth")
    parser.add_argument("--labels", type=Path, help="Label list for ground truth (defaults to test.txt)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--find-examples", action="store_true", help="Search labels for verified geometry/GNN fixes and errors")
    parser.add_argument("--geometry-checkpoint", type=Path, default=detector.PROJECT_DIR / "models/slot_geometry.pth")
    parser.add_argument("--camera-csvs", type=Path, help="Folder containing camera1.csv, camera2.csv, etc.")
    parser.add_argument("--examples-dir", type=Path, default=detector.PROJECT_DIR / "output/presentation_examples")
    parser.add_argument("--examples-per-type", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=0, help="Search limit; 0 searches until both found or labels end")
    args = parser.parse_args()
    if args.examples_per_type < 1 or args.max_frames < 0:
        parser.error("--examples-per-type must be positive and --max-frames nonnegative")
    if not args.find_examples and (args.image is None or args.camera_csv is None):
        parser.error("Provide --image and --camera-csv, or use --find-examples")
    if args.find_examples and (args.image is not None or args.camera_csv is not None):
        parser.error("Use --image-root and --camera-csvs for --find-examples")
    if args.find_examples:
        for path in (args.geometry_checkpoint, args.labels or DEFAULT_LABELS):
            if not path.is_file():
                parser.error(f"File not found: {path}")
    for path in (args.image, args.camera_csv, args.context, args.labels, detector.MODEL_PATH):
        if path is not None and not path.is_file():
            parser.error(f"File not found: {path}")
    try:
        find_examples(args) if args.find_examples else run(args)
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"Parking comparison: {error}\n")
