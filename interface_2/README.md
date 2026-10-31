# H&E Attention Visualization

This local Dash app displays attention patches for every SVS in this folder.
The patient selector uses the filename prefix before the first underscore
(for example, `04-164` in `04-164_5NFWG629.svs`) to match slide images to
`patient_id` in the attention CSVs. All patches are loaded from the
`patch_attention_*.csv` file. When a patient and rank also appear in
`combined_attention*.csv`, that file's `attention_softmax` value is used for
the patch; all other patches retain the score from the full patch CSV.
Patch coordinates are interpreted as top-left level-0 SVS pixels; each patch
is read from the slide through OpenSlide Deep Zoom tiles on demand. The SVS is
not loaded into memory as a whole-slide bitmap.
The dashboard layout, styling, and browser interactions are all embedded in
`interface2.py`; no separate local JavaScript or CSS files are needed.
For a slide without a stored low-resolution pyramid or associated thumbnail,
the first overview request streams the slide in bounded strips to build a
small overview image. That thumbnail is cached in the system temporary folder
and reused on later launches.

## Run

Install the Python dependencies from this directory:

```powershell
python -m pip install -r requirements.txt
```

OpenSlide's native library must also be available to `openslide-python`.
OpenSeadragon itself is loaded from its public CDN when opening the dashboard.
Start the dashboard with:

```powershell
python interface2.py
```

Then open <http://127.0.0.1:8050>. Select a patient to switch between its SVS
and attention patches. Drag the left viewer to pan, scroll to zoom, and click a
colored patch in the overview to inspect its level-0 SVS region. The gray
overview marker tracks the center of the left viewer. Patient clinical fields
show `NA` when they are not present in the supplied data.

## Convert SVS slides to OME-TIFF

Install the dependencies from this directory:

```powershell
python -m pip install -r requirements.txt
```

Convert every `.svs` file beside the converter (including the three slides in
this folder) into a pyramidal OME-TIFF in the same folder:

```powershell
python "convert _to_ometiff.py"
```

The converter streams image strips to keep memory use bounded, writes lossless
Deflate-compressed BigTIFF files, and creates reduced-resolution pyramid levels.
Existing output files are skipped unless `--overwrite` is supplied. To convert
specific slides or choose another output folder, pass the SVS paths and
`--output-dir`:

```powershell
python "convert _to_ometiff.py" "04-164_5NFWG629.svs" --output-dir "ome_tiff"
```

Conversion uses temporary uncompressed image data while writing each pyramid
level, so allow several gigabytes of free disk space in the output folder (about
8 GB for the largest slide), in addition to space for the OME-TIFF outputs.
