# Parking Detector

Parking Detector classifies predefined parking spaces as **vacant or occupied** in fixed-camera images and video. The project investigates how slot geometry and information from nearby spaces can improve a MobileNetV2 classifier that normally examines each space independently.

Ambiguous crops can contain shadows, reflections, trees, or part of a neighboring vehicle. We add a learned refinement model to address this challenge and compare three approaches on the same labeled full-frame crops. The goal is to measure the benefit of spatial context, rather than assume that adding a GNN always helps.

## How it works

1. **Define the spaces.** A camera CSV supplies each parking space's coordinates. CNR-EXT provides these annotations; for a new fixed camera, use the click-to-mark tool.
2. **Extract the crops.** The detector crops the marked spaces and applies its preprocessing. Polygon annotations describe angled spaces more closely than rectangles.
3. **Run MobileNetV2.** The CNN produces a visual feature vector and two class scores for each space. The class mapping is `free=0`, `busy=1`.
4. **Encode geometry.** Each slot receives its normalized `x`, `y`, `width`, and `height`. Normalizing by the image dimensions expresses geometry relative to the frame.
5. **Refine using a graph.** Each valid marked slot becomes a node. The GNN selects up to four nearest neighbors using normalized center distances. Learned messages combine neighboring-slot features with relative offsets and size ratios; their average provides context for the target slot.
6. **Update the scores.** A learned residual correction is added to MobileNetV2's original scores. The final class is displayed as an occupancy label.

The GNN does not assume that neighboring spaces have the same occupancy. It learns when their visual and spatial information is useful. Its output layer starts with a zero correction, so refinement initially preserves the baseline scores.

| Approach | Information available to the refinement model |
| --- | --- |
| MobileNetV2 baseline | Each slot's image crop, classified independently |
| Geometry-only refinement | The slot's CNN features, baseline scores, and geometry; no neighbor messages |
| Geometry + GNN refinement | The same inputs plus messages from nearby marked slots |

**Manual marking and GNN reasoning serve different roles.** Marking identifies the spaces to analyze; the GNN exchanges information between those marked spaces. With three marked slots, each can use the other two. Unmarked spaces are not graph nodes, even when visible in the image.

During video playback, the system reclassifies the marked spaces at a configurable frame interval and keeps the latest labels visible between updates. This is repeated occupancy classification; it does not track individual vehicles or learn from the video during playback. Camera movement requires updated annotations.

## Results and interpretation

The following results were reported for the same CNR-EXT full-frame test evaluation: **896 frames and 31,825 labeled slots**.

| Method | Accuracy | Occupied-class F1 |
| --- | ---: | ---: |
| MobileNetV2 baseline | 94.03% | 94.95% |
| MobileNetV2 + geometry-only refinement | 98.40% | 98.61% |
| MobileNetV2 + geometry + GNN | 98.88% | 99.03% |

The geometry-only refinement improved accuracy by **4.37 percentage points** over the baseline. The GNN added **0.48 percentage points** over geometry-only. Most of the measured gain therefore came from the geometry-based refinement approach, with neighbor messages providing a smaller additional benefit.

The geometry-only variant also adds a trained refinement head. These experiments do not isolate geometry's contribution from the effect of that extra head; a head trained without geometry would provide another useful comparison. The reported runs also do not establish statistical significance across training seeds.

`evaluate.py` evaluates pre-cropped patch images. Its scores, including separate fast-baseline experiments, should not be substituted for the full-frame baseline in this table. Crop pipelines and checkpoints must match for a fair comparison.

## Files and dataset layout

Run commands from the repository root. Preserve the dataset archive's date and camera subfolders.

```text
parking-detector/
    README.md
    app.py                         # Tkinter launcher
    main.py                        # Image inference and shared crop/model utilities
    compare.py                     # Baseline/GNN comparison and presentation examples
    video.py                       # Occupancy updates during video playback
    mark_spaces.py                 # Click four corners per space; save a camera CSV
    parking_dataset.py             # PyTorch Dataset for labeled patch images
    train.py                       # Train the MobileNetV2 baseline
    slot_context.py                # Geometry encoding, GNN, checkpoint validation
    train_context.py               # Train/evaluate geometry-only and GNN refinement
    evaluate.py                    # Evaluate the baseline on pre-cropped patches
    models/
        parking_classifier.pth     # Example baseline name; main.MODEL_PATH is authoritative
        slot_geometry.pth          # Refinement trained with neighbors=0
        slot_context.pth           # Refinement trained with neighbor messages
    dataset/
        CNR-EXT-Patches-150x150/
            LABELS/
                train.txt
                val.txt
                test.txt
            PATCHES/               # Keep paths referenced by the label lists
        CNR-EXT_FULL_IMAGE_1000x750/
            camera1.csv ... camera9.csv
            FULL_IMAGE_1000x750/
                SUNNY/
                OVERCAST/
                RAINY/
    output/                        # Saved images, reports, and evaluation subsets
```

The two dataset downloads have different purposes:

- **Patches and label lists** provide individual-space training images and their occupancy labels. `ParkingDataset` resolves these paths, loads images, applies transforms, and returns image/label pairs to PyTorch.
- **Full images and camera CSVs** provide all spaces in one frame, enabling graph construction. `train_context.py` matches the patch label filenames to full frames and slot IDs. Full-frame evaluation needs the label lists but does not need the patch image files themselves.

CNR camera CSVs use a 2592 × 1944 reference coordinate system. The detector scales them to the loaded image dimensions. The supplied marking tool saves annotations in the same convention, including polygon corners. Pair every image or video with a CSV for that exact view and framing.

## Setup

Use a Python environment with PyTorch, torchvision, Pillow, NumPy, and desktop OpenCV. No retraining is needed when compatible checkpoints are available.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch torchvision pillow numpy opencv-python
```

These are basic environment setup commands, not a pinned reproducibility specification. Use a Python/package combination supported on your machine. A CUDA-capable PyTorch installation can accelerate inference on a supported NVIDIA GPU; the scripts otherwise use the CPU. The UI requires Tkinter and a desktop session, and OpenCV windows require the desktop package rather than a headless installation.

Keep the **exact baseline file used to train the refinement heads**. `main.py`'s `MODEL_PATH` determines which baseline is loaded; check this setting if your file is named `parking_classifier_fast.pth`. Each context checkpoint checks the baseline's SHA-256 digest. Renaming a file does not change its weights, but replacing it with a newly trained baseline breaks compatibility. Both refinement checkpoints must match the baseline used in a comparison.

## Start the desktop UI

Place `app.py` beside the other scripts and run it in the same environment:

```powershell
python app.py
```

Choose an image or video, its parking-space CSV, and `models/slot_context.pth`. Then select **Detect image**, **Compare models**, or **Play video**. **Mark spaces** uses the selected reference image and saves a new CSV, which the launcher selects automatically. **Stop** ends the active run. Script output and errors appear in the log panel.

The launcher starts the existing scripts in separate processes. Results appear in OpenCV windows, and the model loads for each new run. The UI's comparison button runs the baseline-versus-GNN image comparison; use the command below for automated geometry-only/GNN presentation examples.

## Run an image or comparison

Use explicit paths to select your image and its camera CSV:

```powershell
python main.py --context models/slot_context.pth --image "dataset/CNR-EXT_FULL_IMAGE_1000x750/FULL_IMAGE_1000x750/RAINY/2016-01-08/camera1/2016-01-08_0919.jpg" --camera-csv "dataset/CNR-EXT_FULL_IMAGE_1000x750/camera1.csv"

python compare.py --image "dataset/CNR-EXT_FULL_IMAGE_1000x750/FULL_IMAGE_1000x750/RAINY/2016-01-08/camera1/2016-01-08_0919.jpg" --camera-csv "dataset/CNR-EXT_FULL_IMAGE_1000x750/camera1.csv"
```

`main.py` saves `output/parking_detection.jpg`. `compare.py` saves `output/parking_comparison.jpg`, with MobileNetV2 on the left and geometry + GNN refinement on the right. Red means occupied and green means vacant. The comparison highlights disagreements; those are prediction changes, not automatically corrections. Matching labels from `test.txt` are needed to determine correctness. External images usually have no matching CNR ground truth.

Add `--no-display` to either command to save without opening a window. Comparison also accepts `--output path/to/result.jpg` and `--labels path/to/labels.txt`. Quote paths containing spaces. Adjust the example filename to one actually present in your download.

## Mark a new camera view and run video

Save a reference frame from a fixed-camera video, then mark each space's four corners in order around its boundary:

```powershell
python mark_spaces.py --image "dataset/custom/reference.jpg" --output "dataset/custom/parking_spaces.csv"
```

Click four corners per space, press **U** to undo, **S** to save, or **Esc** to cancel. Choose a new CSV filename; the tool does not overwrite existing files. A space can be marked while occupied if its boundary can be identified accurately.

Use the same camera view and framing for the video:

```powershell
python video.py --video "dataset/custom/parking.mp4" --camera-csv "dataset/custom/parking_spaces.csv" --context models/slot_context.pth --every 5
```

`--every 5` updates predictions every fifth frame. Smaller intervals perform inference more often and require more computation. Press **Q** or **Esc** in the video window to exit. Video uses the combined model; it is not a side-by-side baseline comparison. Yellow labels in the supplied video script indicate uncertain predictions under its confidence rule, not a third trained occupancy class.

Processing speed depends on hardware, video size, and the prediction interval. Measure FPS before making a real-time performance claim. Successful playback does not establish accuracy on that parking lot.

## Generate presentation examples

Search labeled test frames for both a geometry-only error corrected by the GNN and a new GNN error on a slot geometry-only classified correctly:

```powershell
python compare.py --find-examples --image-root "dataset/CNR-EXT_FULL_IMAGE_1000x750/FULL_IMAGE_1000x750" --camera-csvs "dataset/CNR-EXT_FULL_IMAGE_1000x750"
```

The default search uses `LABELS/test.txt`, `models/slot_geometry.pth`, and `models/slot_context.pth`. Set `--geometry-checkpoint`, `--context`, or `--labels` to use different files. `--examples-per-type 3` requests more examples; `--max-frames 100` limits the search. The default stops when one of each is found or the label list ends. It reports when a requested case was not found.

Outputs are saved under `output/presentation_examples`:

| Output | Meaning |
| --- | --- |
| `gnn_fixes_geometry_01.jpg` | Geometry-only is wrong and GNN is correct for the highlighted labeled slot |
| `gnn_introduces_error_01.jpg` | Geometry-only is correct and GNN is wrong |
| `examples.json` | Source frames, slot IDs, actual labels, predictions, and files saved in that run |

These are illustrative cases, not aggregate performance estimates or proof of why a particular prediction changed. Consult the report for the current run, especially when reusing an output folder.

To explain neighbor context, show a selected target connected to the nearest marked slots used by the model. A manually annotated diagram is conceptual unless those connections were verified from the normalized slot coordinates. This implementation averages learned messages and does not output attention weights or a per-neighbor influence ranking. A video demo shows the application's behavior but does not identify which neighbor caused an error.

## Evaluate by weather

The weather evaluation needs the patch archive’s **label lists** and the full
images with their camera CSVs. It crops each parking space directly from the
full image, so you can skip extracting `PATCHES/` for this task.

Check the dataset paths and slot IDs before running inference:

```powershell
python train_context.py --check-data --images "dataset/CNR-EXT_FULL_IMAGE_1000x750/FULL_IMAGE_1000x750" --camera-csvs "dataset/CNR-EXT_FULL_IMAGE_1000x750"
```

### Create the test subsets

In PowerShell, create three subsets by copying the corresponding rows directly
from `test.txt`. The source test list stays intact.

```powershell
$test = "dataset\CNR-EXT-Patches-150x150\LABELS\test.txt"
$subsetDir = "output\weather"
$conditions = @("SUNNY", "OVERCAST", "RAINY")
New-Item -ItemType Directory -Force $subsetDir | Out-Null

foreach ($weather in $conditions) {
    $rows = @(Get-Content -LiteralPath $test | Where-Object { $_ -match "^$weather/" })
    if ($rows.Count -eq 0) {
        throw "No held-out labels found for $weather in $test"
    }
    $subset = Join-Path $subsetDir "$weather.txt"
    Set-Content -LiteralPath $subset -Value $rows -Encoding ascii
    Write-Host "$weather - $($rows.Count) labeled test slots"
}
```

### Run the models

Run the GNN and the geometry-only checkpoint on each subset in the same PowerShell session.

```powershell
$images = "dataset/CNR-EXT_FULL_IMAGE_1000x750/FULL_IMAGE_1000x750"
$cameraCsvs = "dataset/CNR-EXT_FULL_IMAGE_1000x750"

foreach ($weather in $conditions) {
    $subset = Join-Path $subsetDir "$weather.txt"
    Write-Host "`n$weather - GNN"
    python train_context.py --evaluate --checkpoint models/slot_context.pth --subset $subset --images $images --camera-csvs $cameraCsvs
    if ($LASTEXITCODE -ne 0) { throw "GNN evaluation failed for $weather" }

    Write-Host "`n$weather - geometry only"
    python train_context.py --evaluate --checkpoint models/slot_geometry.pth --subset $subset --images $images --camera-csvs $cameraCsvs
    if ($LASTEXITCODE -ne 0) { throw "Geometry-only evaluation failed for $weather" }
}
```

Each command also prints MobileNetV2 results on the same slots and crops.
The MobileNetV2 result should agree between the two runs for each condition.
The geometry-only checkpoint uses the space’s own visual features and
coordinates. The GNN checkpoint also uses nearby spaces. Use the
`train_context.py` MobileNetV2 results for this comparison. The standalone
`evaluate.py` reads pre-cropped test images, which can produce different scores.

### Report the results

Fill in the number of matched frames, labeled slots, accuracy, and
occupied-class F1 for each condition. Save the four confusion-matrix counts
(TN, FP, FN, TP) for each model so you can see which errors changed.

| Weather | Frames | Labeled slots | MobileNetV2 accuracy / F1 | Geometry-only accuracy / F1 | GNN accuracy / F1 |
| --- | ---: | ---: | --- | --- | --- |
| Sunny | | | | | |
| Overcast | | | | | |
| Rainy | | | | | |

Compare the GNN with the geometry-only model within each weather condition to
see where neighbor information helped. Report the sample counts alongside the
scores so readers can see how much data each condition represents.

## Training and full-test evaluation

`train.py` trains the MobileNetV2 baseline from labeled patches. In the fast-training version, the default frozen backbone allows features to be cached once and the classifier to be trained on cached vectors. Fine-tuning selected backbone blocks requires recomputing features during training.

`train_context.py` loads the existing baseline in evaluation mode, caches its features and scores from full-frame crops, and trains only the refinement head. All valid slots can supply context, but only labeled slots contribute to loss and metrics. Frame splits are checked to prevent the exact same frame from appearing in multiple splits.

To train the refinement variants, first confirm `main.MODEL_PATH` points to the intended baseline. These commands write checkpoints, so preserve any existing experiment files before training:

```powershell
python train_context.py --neighbors 4 --checkpoint models/slot_context.pth --images "dataset/CNR-EXT_FULL_IMAGE_1000x750/FULL_IMAGE_1000x750" --camera-csvs "dataset/CNR-EXT_FULL_IMAGE_1000x750"
python train_context.py --neighbors 0 --checkpoint models/slot_geometry.pth --images "dataset/CNR-EXT_FULL_IMAGE_1000x750/FULL_IMAGE_1000x750" --camera-csvs "dataset/CNR-EXT_FULL_IMAGE_1000x750"
```

Evaluate the paired checkpoints on the same full-frame test split:

```powershell
python train_context.py --evaluate --checkpoint models/slot_context.pth --images "dataset/CNR-EXT_FULL_IMAGE_1000x750/FULL_IMAGE_1000x750" --camera-csvs "dataset/CNR-EXT_FULL_IMAGE_1000x750"
python train_context.py --evaluate --checkpoint models/slot_geometry.pth --images "dataset/CNR-EXT_FULL_IMAGE_1000x750/FULL_IMAGE_1000x750" --camera-csvs "dataset/CNR-EXT_FULL_IMAGE_1000x750"
```

Both runs print baseline and refined accuracy, occupied-class F1, and TN/FP/FN/TP. To evaluate a manually tagged occlusion subset, add `--subset path/to/occluded_test.txt` using rows copied from `test.txt`. The graph still includes all valid marked slots in those selected frames.

## Limitations and next steps

- Slot coordinates must be provided; the system does not discover parking-space boundaries automatically.
- New camera angles, snow, puddles, shadows, compression, and different lot surfaces can change the input distribution and reduce accuracy. Clear-looking footage is not guaranteed to match training conditions.
- Neighbor messages can correct errors or introduce new ones. Sparse manual annotations change which neighbors are available compared with training.
- Aggregate test accuracy does not establish an improvement specifically for occlusion. That requires a labeled occlusion evaluation.
- Rejecting identical frames across splits does not by itself prove generalization across cameras, parking lots, or nearby times. Those require appropriate held-out splits.
- Video predictions may flicker. Temporal smoothing and evaluation on labeled video would be useful extensions, along with unseen-lot testing and repeated training runs.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Image cannot be opened | Confirm the exact filename and folders; some timestamps use a dot, such as `09.19`, rather than `0919`. |
| Camera CSV not found | CNR camera CSVs normally sit outside `FULL_IMAGE_1000x750`, beside that folder. |
| Baseline/checkpoint mismatch | Restore the exact baseline used to train the selected context checkpoint; check `main.MODEL_PATH`. |
| No ground-truth labels found | Use a labeled CNR test frame and the correct image root. New custom images have no automatic ground truth. |
| Unrecognized `--find-examples` | Use the extended `compare.py` that includes presentation-example search. |
| UI or OpenCV window cannot open | Run in a desktop environment with Tkinter and desktop OpenCV installed in the Python environment launching the app. |
| Incorrect custom-video predictions | Inspect the crops and polygon alignment, verify camera framing, and assess domain differences before deciding to retrain. |

## Dataset and model acknowledgments

The project uses CNRPark+EXT data and a torchvision MobileNetV2 backbone. Obtain the dataset from its authors and follow its usage and citation requirements. MobileNetV2 is the existing CNN architecture; this project's contribution is the parking application, learned refinement comparisons, and supporting demo/evaluation tools.
