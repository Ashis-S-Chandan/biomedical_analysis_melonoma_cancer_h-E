# Interactive Exploration Dashboard for Pathology Whole-Slide Image (WSI) Deep Learning Model

This repository contains a unified human-in-the-loop Dashboard application for interactive exploration and analysis of pathology Hematoxylin & Eosin (H&E) image based multiple instance learning (MIL) model. The application interface enables the users (clinical data scientist & pathologist) to assess and investigate model performance, as well as model interpretability at H&E slide patch level. 

## Sample Dataset Description

The sample dataset used in the dashboard application is output from a CLAM-type (see https://github.com/mahmoodlab/clam) MIL model training. The dataset contains H&E WSI images and clinical data from 1,037 melanoma patients, cross-fold performance metrics (AUROC, AUPRC, F1), patient-level risk classification, and patch-level model attention scores from 3 pathology image encoders - CONCH, UNI, Prov-GigaPath.

Due to size and confidentiality of the dataset, we provide data file templates in the repository for display of data architecture.

## Dashboard Interface Architecture

The application architecture and data flow are shown below:

![Biomedical Analysis Dashboard architecture](./architecture_diagram.png)

**Interface 1** - model comparison, configuration comparison, test
   performance, confusion matrix, beeswarm patient-risk plot, and
   Kaplan-Meier survival analysis.
   
**Interface 2** - an OME-TIFF whole-slide viewer with attention-score
   overlays, patient/model/slide selection, attention filtering, patch
   selection, opacity control, and synchronized zoom/pan.

Clicking a patient in the Interface 1 beeswarm opens Interface 2 with the
patient, model, and matching OME-TIFF slide selected.

The diagram shows `main_frame.py` launching both Dash interfaces, the
model/configuration and risk-analysis views in Interface 1, and the
risk-vs-stage click-through to Interface 2's patient/model/slide URL router.
The shared data folder provides clinical data, predictions, and attention
scores to the analysis flow; Interface 1 also reads model configurations and
top-two patch images for hover previews, while Interface 2 reads the
OME-TIFF slides for zoomable crops.

## Repository layout

```text
.
├── README.md
├── data/
│   ├── interface1.py                 # Interface 1
│   ├── main_frame.py                 # unified launcher and Interface 2
│   ├── attention_scores/             # model attention CSV files
│   ├── clinical_data/                # clinical and optional fold metadata
│   ├── combined_test/                # model prediction CSV files
│   ├── ome_tiff/                     # OME-TIFF pyramid slides
│   ├── Top2_patches/                 # optional top-two patch images
│   └── top_5_models_config_eval/     # model configuration JSON
```

## Requirements

- Windows, macOS, or Linux
- Python 3.10 or newer
- A modern browser
- The Python packages below:

```powershell
python -m pip install dash plotly pandas numpy scipy tifffile imagecodecs pillow
```

`imagecodecs` is required for fast reading of the tiled JPEG data inside the
OME-TIFF pyramids. If the `python` command is not available on Windows, use
the Python launcher instead:

```powershell
py -3.10 -m pip install dash plotly pandas numpy scipy tifffile imagecodecs pillow
```

## Data access and download

The original whole-slide data is large and may not be suitable for committing
to a Git repository. The data should be obtained from the course/project
shared storage or the authorized project data source. Do not commit private,
restricted, or licensed data to a public repository.

After downloading the project data, place it under `data/` with the following
structure:

```text
data/
├── attention_scores/
│   ├── *_attention_scores.csv
│   └── example_attention_scores.example.csv.txt
├── clinical_data/
│   ├── clinical_data.csv
│   └── clinical_data.example.csv.txt
│   ├── *fold*.csv                  # optional, used for CV summaries
│   └── *image_metadata*.csv        # optional
├── combined_test/
│   ├── *_predictions.csv
│   └── example_model_predictions.example.csv.txt
├── ome_tiff/
│   ├── <patient_id>_<slide_id>.ome.tif
│   └── example_ome_tiff_file.txt  # non-functional placeholder
├── Top2_patches/
│   └── <encoder>_model <letter>/
│       ├── <patient_id>_top1_patch.png
│       └── <patient_id>_top2_patch.png
└── top_5_models_config_eval/
    └── *.json
```

Small non-loaded example files are included in the attention, clinical,
prediction, and OME-TIFF folders to show the expected file contents and
naming. The CSV examples use the `.example.` marker and are ignored by the
application. Their `.txt` suffix makes it clear that they are documentation
placeholders, not production input files. The OME-TIFF folder contains a text
placeholder rather than a fake image; replace it with a real tiled OME-TIFF
pyramid for a working viewer.

### Required file contents

Attention CSV files must contain:

```text
patient_id,model_name,rank,attention_softmax,x,y,deid_slide_name
```

Prediction CSV files must contain at least:

```text
patient_id,rec_prob,true_label
```

If `predicted_label_f1` or `predicted_label_f2` is missing, the application
creates a fallback label from `rec_prob >= 0.5`.

OME-TIFF filenames must use the same full slide identifier found in
`deid_slide_name`. For example:

```text
attention CSV: 03-073_7TI380L2
slide file:    data/ome_tiff/03-073_7TI380L2.ome.tif
```

The application treats the patient and slide together as the identity of an
attention map. This supports patients with multiple OME-TIFF slides.

## Processing the data

No conversion is required when the supplied slides are already OME-TIFF
pyramids. The viewer reads the existing pyramid levels and serves only the
tiles needed by the browser, so it does not load an entire level-0 slide into
memory.

If the source data is SVS rather than OME-TIFF, convert it using an approved
tool such as Bio-Formats, OpenSlide-based tooling, or the project conversion
script. The resulting file must:

1. Be placed in `data/ome_tiff/`.
2. Preserve the `<patient_id>_<slide_id>` identifier.
3. Contain a tiled image pyramid.
4. Have a filename matching the `deid_slide_name` value in the attention CSV.

Do not regenerate attention scores or prediction files unless instructed by
the project specification. The dashboard reads those files as supplied.

## Running the application

From the repository root, run the unified launcher:

```powershell
py -3.10 "data\main_frame.py"
```

The launcher automatically finds the repository `data` directory. If the
data is stored elsewhere, set `MELANOMA_DATA_DIR` before starting:

```powershell
$env:MELANOMA_DATA_DIR = "C:\path\to\data"
py -3.10 "data\main_frame.py"
```

The unified launcher starts both interfaces:

- Interface 1: <http://127.0.0.1:8050>
- Interface 2: <http://127.0.0.1:8051>

Open Interface 1 first. Select an encoder/model, then click a patient in the
beeswarm plot to open the corresponding Interface 2 view.

To run only Interface 2:

```powershell
py -3.10 "data\main_frame.py" --only2
```

The Interface 2 health check is available at:

<http://127.0.0.1:8051/health>

The health response confirms that the intended launcher is running.

## Interface features

### Interface 1

- Model and encoder comparison.
- Parallel-coordinate configuration view.
- Test-performance box-and-whisker view:
  - 25th percentile box boundary.
  - 50th percentile median line.
  - 75th percentile box boundary.
  - Fold-value points and whiskers.
  - Mean and standard-deviation marker.
- Confusion matrix.
- Beeswarm risk plot by AJCC stage.
- Patient hover preview with top-two attention patches.
- Kaplan-Meier recurrence-free-survival plot.
- Beeswarm click-through to the matching OME-TIFF slide.

### Interface 2

- Patient, model, and slide selectors.
- Full slide identifier matching.
- Attention-score heatmap over the slide overview.
- Decimal attention-range controls.
- Overlay opacity control below the overview image.
- Click an attention region to center the WSI viewer.
- OpenSeadragon pan, zoom, and navigation.
- Viewport rectangle showing the visible right-panel region on the left overview.
- Multiple OME-TIFF slide selection for patients with more than one slide.
- Pyramid-level tile serving for responsive zooming.

## Large-data and demo-video submission

The OME-TIFF slides are large and may be omitted from a submission package if
the submission system has a file-size limit. In that case:

1. Keep the expected `data/ome_tiff/` directory structure in the repository.
2. Include a small authorized sample slide or placeholder file only if the
   submission rules permit it.
3. Do not include restricted patient data or fake files that appear to be
   valid slides.
4. Include a short screen recording demonstrating the implemented features.

Place the submitted recording at one of these paths, if permitted by the
submission platform:

```text
docs/demo.mp4
```

or attach it separately with the submission. The recording should demonstrate:

- Starting the unified application.
- Interface 1 model comparison.
- The test-performance box plot.
- Clicking a beeswarm patient.
- Interface 2 opening with the matching patient/model/slide.
- Selecting an attention region.
- Changing overlay opacity.
- Panning and zooming the OME-TIFF viewer.
- Switching between multiple slides for a patient.

Use the feature list in this README as the recording checklist. A separate
demo script is not currently included in this repository.

## Troubleshooting

### `FileNotFoundError` for `combined_test`

Confirm that prediction files are located in:

```text
data/combined_test/
```

Do not put them under `data/ome_tiff/combined_test/`.

### Interface 2 is blank

1. Confirm the launcher is running on port `8051`.
2. Open <http://127.0.0.1:8051/health>.
3. Confirm the requested slide exists in `data/ome_tiff/`.
4. Confirm the OME-TIFF filename matches `deid_slide_name`.
5. Hard-refresh the browser with `Ctrl+F5`.

### A patient opens a different slide

The dashboard only selects an OME-TIFF slide that both:

- appears in the attention data for the selected patient/model, and
- exists in `data/ome_tiff/`.

Use the Interface 2 slide dropdown to choose another available slide for that
patient and model.

### Ports are already in use

Stop older instances of the application, then run the unified launcher again.
The launcher uses port `8050` for Interface 1 and port `8051` for Interface 2.

## Reproducibility

The application does not modify the source CSVs or OME-TIFF files. It loads
the supplied data at startup and computes the displayed summaries and plots
from those files. For a reproducible submission, record:

- Python version.
- Installed package versions.
- The data source/version.
- Any SVS-to-OME-TIFF conversion settings.
- The commit used to record the demo.
