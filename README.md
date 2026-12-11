# Automatic CPR Quality Analysis with Computer Vision

A computer vision system that analyzes clinical simulation videos of cardiopulmonary resuscitation (CPR). It identifies each team member by role using a fine-tuned YOLO model and computes objective quality metrics for the maneuvers.

Developed at **SimIA Lab** (ISABIAL, Alicante, Spain) during a 659-hour internship (15/12/2025 – 15/06/2026).

## Goal

Automatically assess a CPR session from its recording: check that critical roles are covered, measure chest compression quality and support clinical debriefing, in order to reduce response times and improve patient safety.

## How it works

```
Overhead video (fixed camera)
   → Role detection with fine-tuned YOLO26
   → Per-frame CSV: frame, clase, confianza, x1, y1, x2, y2
   → Metrics module (compressor height signal, windows, peaks and valleys)
   → Per-session report
```

1. **Detection.** The model locates and classifies people into 8 classes: `compresor1` (compressor 1), `compresor2` (compressor 2), `enfermeroT` (medication/crash-cart nurse), `líder` (leader), `ventilador` (ventilation), `paciente` (patient), `UCI` (ICU staff) and `desconocido` (unknown).
2. **Compression signal.** The bounding-box height of `compresor1` is converted to centimeters (0.36 cm/px factor, calibrated with a person of known height). The signal is split into windows, gaps of up to 15 frames are merged, missing values are interpolated and outliers are filtered.
3. **Metrics.** Peaks and valleys in each window (`scipy.signal.find_peaks`) give the compression rate and depth. A role counts as assigned once it is detected steadily for at least 3 seconds.

## Metrics

| Metric | Description |
|---|---|
| Compression rate | Compressions per minute in each continuous window |
| Compression depth | Mean peak-to-valley difference, in cm |
| Time to first compression | Seconds until the first stable `compresor1` window |
| Time to role assignment | Seconds until `ventilador`, `líder`, `compresor2` and `enfermeroT` are stably assigned |
| Role presence | % of time each role is active after its assignment |
| Compression time | % of the video with `compresor1` detected |

## Dataset and training

- In-ward CPR simulation videos recorded on a single day, with 5-member teams and a fixed overhead camera.
- Videos split into train, val and test sets. Training videos annotated in [CVAT](https://www.cvat.ai/).
- Pretrained YOLO26 fine-tuned with Ultralytics on PyTorch.

## Validation

On the held-out test videos, detections and role classification were reviewed visually. Role assignment times, compression rates and window boundaries were compared against manual measurements.

## Repository structure

```
├── .python-version
├── pyproject.toml
├── uv.lock
├── README.md
└── src/
   ├── deteccion_inicial/
   │ ├── get_frames.py # Extract frames from the videos
   │ ├── rename_frames.py # Rename extracted frames
   │ ├── merge_datasets.py # Merge annotated datasets
   │ ├── train_val_split.py # Split the dataset into train and val
   │ ├── finetune_yolo.py # YOLO26 fine-tuning
   │ └── detect.py # Inference on videos
   ├── metricas/
   │ ├── generate_csv.py # Export per-frame detections to CSV
   │ └── metricas.py # Metric extraction from the CSV files
   └── generacion_resultados/
   ├── complete_pipeline.py # End-to-end pipeline: video → metrics → report
   ├── generate_document.py # Per-session report generation
   └── prueba.py # Test script
```

## Quick start

```bash
pip install -r requirements.txt
```

```python
from metricas import compresor1_info, t_asign_roles, pct_t_roles

csv_path = "src/metricas/predicciones_videos/predictions_video_N.csv"
print(compresor1_info(csv_path))  # windows, % of time with compressions, time to first compression
print(t_asign_roles(csv_path))    # seconds until each role is assigned
print(pct_t_roles(csv_path))      # % presence of each role after assignment
```

**Tech stack:** Python, PyTorch, Ultralytics YOLO, NumPy, Pandas, SciPy, Matplotlib, CVAT.

## Limitations

- The px→cm factor is calibrated for one specific camera position. It must be recalibrated if the camera changes.
- Depth is estimated from bounding-box height, not measured with a sensor.
- The model was trained on videos from a single setting, so generalization to other rooms has not been validated yet.

## Authors

- **Author:** Francisco José Valiente Tornel
- **Institution:** SimIA Lab – Alicante Institute for Health and Biomedical Research (ISABIAL)
