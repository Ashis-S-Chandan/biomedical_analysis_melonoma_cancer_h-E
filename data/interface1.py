"""
Interface 1 - Model Comparison & Patient-level Views
Melanoma recurrence prediction (CLAM on H&E) - Cancer H&E group, CS-GY 9223
(Rishik, Shi, Ashish)

Single-file Dash app, the same pattern as interface2.py.
    pip install dash plotly pandas numpy scipy
    python interface1.py            -> http://127.0.0.1:8050
In JupyterLab:  %run interface1.py   (or import it and call  app.run(jupyter_mode="tab"))

DATA (mirrors the shared Drive folders; drop files in, no code changes):
    data/clinical_data/   clinical_data.csv                (required)
                          *fold*.csv  - 5-fold CV patient assignment (optional -> per-fold mean ± SD)
                          *image_metadata*.csv              (optional -> n_slides / n_patches)
    data/combined_test/   one combined-prediction CSV per model, e.g. TITAN_model_A.csv
                          columns: patient_id, rec_prob, true_label, predicted_label_f1, predicted_label_f2
    data/top_5/           top-5 config JSON (any of the shapes handled in load_configs)
    data/patches/<patient_id>/*.png   optional top-attention patches for the hover preview
"""
from __future__ import annotations

import base64
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, ctx, dcc, html, no_update
from scipy.stats import chi2

# =========================================================================== #
# CONFIG - edit these
# =========================================================================== #
DATA_DIR = Path(__file__).resolve().parent
PORT = 8050                                   # Interface 1
# Shi's top_2_patches folder from Drive: <ENCODER>_model <X>/<patient_id>_top1_patch.png (and _top2_).
# Put it at data/top_2_patches, or point PATCH_DIR at it (e.g. a Google Drive for desktop path).
PATCH_DIR = Path(os.environ.get("PATCH_DIR", DATA_DIR / "Top2_patches"))
ATTENTION_DIR = DATA_DIR / "attention_scores"
STAGES = ["I", "II", "III"]
LETTERS = list("ABCDE")
COMPOSITE_W = (0.6, 0.4)      # Shi's ranking score: 0.6 × normalized AUPRC + 0.4 × AUROC


# =========================================================================== #
# DATA LOADING
# =========================================================================== #
def _norm(s: str) -> str:
    """'TITAN model A' / 'titan_model_a' / 'TITAN-ModelA' -> 'titanmodela'"""
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def _find(folder: Path, pattern: str) -> list[Path]:
    return sorted(folder.glob(pattern)) if folder.exists() else []


def _attention_slide_map() -> dict[tuple[str, str], str]:
    """Map each patient/model to its strongest available OME-TIFF slide."""
    records = []
    for path in _find(ATTENTION_DIR, "*_attention_scores.csv"):
        frame = pd.read_csv(
            path,
            usecols=["patient_id", "model_name", "attention_softmax", "deid_slide_name"],
            dtype={"patient_id": str, "model_name": str, "deid_slide_name": str},
        )
        records.append(frame)
    if not records:
        return {}
    attention = pd.concat(records, ignore_index=True)
    ome_dir = DATA_DIR / "ome_tiff"
    available = {
        path.name.removesuffix(".ome.tiff").removesuffix(".ome.tif")
        for path in ome_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in {".tif", ".tiff"}
        and path.name.lower().endswith((".ome.tif", ".ome.tiff"))
    }
    if available:
        attention = attention[attention["deid_slide_name"].str.strip().isin(available)]
    if attention.empty:
        return {}
    attention["model_key"] = attention["model_name"].map(_norm)
    strongest = (
        attention.groupby(["patient_id", "model_key", "deid_slide_name"], as_index=False)
        ["attention_softmax"].max()
        .sort_values(["patient_id", "model_key", "attention_softmax", "deid_slide_name"],
                     ascending=[True, True, False, True])
        .drop_duplicates(["patient_id", "model_key"])
    )
    return {
        (str(row.patient_id), str(row.model_key)): str(row.deid_slide_name)
        for row in strongest.itertuples()
    }


def load_patients() -> pd.DataFrame:
    cdir = DATA_DIR / "clinical_data"
    clin_files = [
        f for f in _find(cdir, "*.csv")
        if "clinical" in f.name.lower() and ".example." not in f.name.lower()
    ]
    if not clin_files:
        raise FileNotFoundError(f"Put clinical_data.csv in {cdir}")
    clin = pd.read_csv(clin_files[0], dtype={"case_id": str, "patient_id": str})
    # Shi's slim file uses patient_id; the older one used case_id -> normalise to case_id
    if "case_id" not in clin and "patient_id" in clin:
        clin = clin.rename(columns={"patient_id": "case_id"})
    for col in ("age", "gender"):          # optional columns (not in the slim clinical file)
        if col not in clin:
            clin[col] = np.nan

    def stage(r):
        return "III" if r.get("StageIII", 0) == 1 else "II" if r.get("StageII", 0) == 1 else "I"

    def substage(r):
        for col, lab in [("Stage IIC", "IIC"), ("Stage IIB", "IIB"), ("Stage IIA", "IIA"), ("Stage IB", "IB")]:
            if r.get(col, 0) == 1:
                return lab
        return {"I": "IA", "II": "II", "III": "III"}[stage(r)]

    clin["stage"] = clin.apply(stage, axis=1)
    clin["substage"] = clin.apply(substage, axis=1)
    clin["sex"] = clin["gender"].map({1: "Male", 0: "Female"}).fillna("Unknown")

    img_files = _find(cdir, "*image_metadata*.csv")
    if img_files:
        img = pd.read_csv(img_files[0], dtype={"patient_id": str})[["patient_id", "n_slides", "n_patches"]]
        clin = clin.merge(img.rename(columns={"patient_id": "case_id"}), on="case_id", how="left")
    else:
        clin["n_slides"], clin["n_patches"] = np.nan, np.nan

    fold_files = _find(cdir, "*fold*.csv")
    if fold_files:
        folds = pd.read_csv(fold_files[0], dtype={"case_id": str})[["case_id", "fold"]]
        clin = clin.merge(folds, on="case_id", how="left")
    else:
        clin["fold"] = np.nan
    return clin.rename(columns={"case_id": "pid"})


# ---- hyper-parameter config ------------------------------------------------ #
_SYN = {
    "learning_rate": ["learning_rate", "lr", "opt_lr"],
    "dropout": ["dropout", "drop_out", "dp", "drop"],
    "bag_weight": ["bag_weight", "bw", "bagweight"],
    "batch_size": ["batch_size", "b", "bs", "batch"],
    "instance_loss": ["instance_loss", "inst_loss", "il", "instanceloss"],
}


def _num(token: str) -> float:
    """Folder-name numbers: '5e05' -> 5e-05, '025' -> 0.25, '0001' -> 0.001 (confirm lr with Shi)."""
    if "e" in token:
        mant, exp = token.split("e")
        return float(f"{mant}e-{exp.lstrip('-')}")
    if token.startswith("0") and len(token) > 1:
        return float("0." + token[1:])
    return float(token)


def parse_hps_name(name: str) -> dict:
    """hps_lr5e05_dp025_bw09_B16_ilce_small_s1 -> dict of params"""
    out = {}
    for key, pat, conv in [("learning_rate", r"lr([0-9e]+)", _num), ("dropout", r"_dp([0-9]+)", _num),
                           ("bag_weight", r"_bw([0-9]+)", _num), ("batch_size", r"_B([0-9]+)", int),
                           ("instance_loss", r"_il([a-z0-9]+)", str)]:
        m = re.search(pat, name)
        if m:
            out[key] = conv(m.group(1))
    return out


def _clean_cfg(d: dict) -> dict:
    low = {str(k).lower(): v for k, v in d.items()}
    cfg = {}
    for key, syns in _SYN.items():
        for s in syns:
            if s in low and low[s] is not None:
                cfg[key] = low[s]
                break
    for k in ("hps", "run_name", "exp_code", "folder"):
        if k in low and isinstance(low[k], str):
            cfg = {**parse_hps_name(low[k]), **cfg}
    return cfg


def load_configs() -> dict[str, dict]:
    """Returns {normalized model key: config}. Handles JSON shaped as
       {"TITAN": {"model_A": {...}}}            nested encoder -> model
       {"TITAN_model_A": {...}, ...}            flat
       [{"encoder": "TITAN", "model": "A", ...}] list of records"""
    out = {}
    config_files = _find(DATA_DIR / "top_5", "*.json")
    config_files += _find(DATA_DIR / "top_5_models_config_eval", "*.json")
    for f in config_files:
        data = json.loads(f.read_text())
        if isinstance(data, list):
            for rec in data:
                name = rec.get("model_id") or rec.get("name") or \
                    f"{rec.get('encoder', '')} model {rec.get('model', rec.get('letter', ''))}"
                out[_norm(name)] = _clean_cfg(rec)
        elif isinstance(data, dict):
            for k, v in data.items():
                if isinstance(v, list):
                    # Shi's format: {"TITAN": [cfg, cfg, ...]} - list order = Model A, B, C, D, E
                    for i, rec in enumerate(v[:len(LETTERS)]):
                        if isinstance(rec, dict):
                            out[_norm(f"{k} model {LETTERS[i]}")] = _clean_cfg(rec)
                elif isinstance(v, dict) and v and all(isinstance(x, dict) for x in v.values()):
                    for k2, v2 in v.items():
                        key = _norm(k2) if _norm(k) in _norm(k2) else _norm(f"{k} {k2}")
                        out[key] = _clean_cfg(v2)
                elif isinstance(v, dict):
                    out[_norm(k)] = _clean_cfg(v)
    return out


# ---- predictions + metrics ------------------------------------------------- #
def _auc(y, s):
    y, s = np.asarray(y), np.asarray(s)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    ranks = pd.Series(np.r_[pos, neg]).rank().values
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def _auprc(y, s):  # average precision, same as sklearn.average_precision_score
    y, s = np.asarray(y), np.asarray(s)
    order = np.argsort(-s, kind="mergesort")
    y = y[order]
    tp = np.cumsum(y)
    prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / max(y.sum(), 1))


def _f1(y, p):
    y, p = np.asarray(y), np.asarray(p)
    tp = ((y == 1) & (p == 1)).sum()
    return 2 * tp / max((2 * tp + ((y == 0) & (p == 1)).sum() + ((y == 1) & (p == 0)).sum()), 1)


def _composite(y, s):
    """0.6 × normalized AUPRC + 0.4 × AUROC. AUPRC is normalized against the recurrence rate (what a random model
    scores): (AUPRC - prevalence) / (1 - prevalence). TODO confirm with Shi whether he used this or min-max scaling."""
    y = np.asarray(y)
    prev = y.mean() if len(y) else np.nan
    if not 0 < prev < 1:
        return np.nan
    return COMPOSITE_W[0] * (_auprc(y, s) - prev) / (1 - prev) + COMPOSITE_W[1] * _auc(y, s)


def _model_id_from_file(f: Path) -> str:
    stem = f.stem
    if re.fullmatch(r"combined_test(_predictions)?", stem, re.I):
        stem = f.parent.name                       # .../TITAN_model_A/combined_test_predictions.csv
    stem = re.sub(r"_?combined_test(_predictions)?_?", "", stem, flags=re.I) or stem
    return re.sub(r"_?predictions?$", "", stem, flags=re.I) or stem   # TITAN_model_A_predictions -> TITAN_model_A


def load_models(patients: pd.DataFrame):
    files = sorted(
        path for path in (DATA_DIR / "combined_test").rglob("*.csv")
        if ".example." not in path.name.lower()
    ) if (DATA_DIR / "combined_test").exists() else []
    if not files:
        raise FileNotFoundError(f"Put the combined test-prediction CSVs in {DATA_DIR / 'combined_test'}")
    configs = load_configs()
    fold_of = patients.set_index("pid")["fold"]
    rows, fold_rows, preds = [], [], []
    for f in files:
        p = pd.read_csv(f, dtype={"patient_id": str})
        if "patient_id" not in p and "slide_id" in p:
            p["patient_id"] = p["slide_id"].astype(str).str.rsplit("_", n=1).str[0]
        p = p.drop_duplicates("patient_id")
        for t in ("f1", "f2"):
            col = f"predicted_label_{t}"
            if col not in p:
                p[col] = p["predicted_label"] if "predicted_label" in p else (p["rec_prob"] >= 0.5).astype(int)
        model_id = _model_id_from_file(f)
        m = re.search(r"^(?P<enc>.+?)[_\-\s]*model[_\-\s]*(?P<let>[A-Za-z0-9]+)$", model_id, re.I)
        if m:
            encoder, letter = m.group("enc"), m.group("let").upper()
        else:  # no "model X" in the name -> encoder from slide_id suffix, letter by rank later
            sid = str(p["slide_id"].iloc[0]) if "slide_id" in p else ""
            encoder, letter = (sid.rsplit("_", 1)[-1] if "_" in sid else f.parent.name), None
        if letter and letter.isdigit():
            letter = LETTERS[int(letter) - 1]
        cfg = configs.get(_norm(model_id)) or configs.get(_norm(f"{encoder} model {letter}")) or \
            parse_hps_name(model_id)
        p["model_id"] = model_id
        csv_fold = p["fold"] if "fold" in p else None
        p["fold"] = p["patient_id"].map(fold_of)
        if p["fold"].isna().all() and csv_fold is not None:
            p["fold"] = csv_fold
        # per-fold test metrics (AUROC/AUPRC match Shi's summary.csv exactly)
        groups = list(p.groupby("fold")) if p["fold"].notna().any() else [(0, p)]
        for k, g in groups:
            fold_rows.append(dict(model_id=model_id, fold=k, test_auc=_auc(g.true_label, g.rec_prob),
                                  test_auprc=_auprc(g.true_label, g.rec_prob),
                                  test_f1=_f1(g.true_label, g.predicted_label_f1),
                                  test_comp=_composite(g.true_label, g.rec_prob)))
        rows.append(dict(model_id=model_id, encoder=encoder, letter=letter, **cfg))
        preds.append(p)
    models = pd.DataFrame(rows)
    folds = pd.DataFrame(fold_rows)
    agg = folds.groupby("model_id")[["test_auc", "test_auprc", "test_f1", "test_comp"]].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    models = models.merge(agg.fillna(0), left_on="model_id", right_index=True)
    for c in ["learning_rate", "dropout", "bag_weight", "batch_size", "instance_loss"]:
        if c not in models:
            models[c] = np.nan
    # missing letters -> rank by mean AUROC within encoder; keep top 5 per encoder
    models = models.sort_values(["encoder", "test_auc_mean"], ascending=[True, False])
    rank = models.groupby("encoder").cumcount()
    models["letter"] = [l if isinstance(l, str) else LETTERS[min(r, 4)] for l, r in zip(models["letter"], rank)]
    models = models.drop_duplicates(["encoder", "letter"]).sort_values(["encoder", "letter"])
    models = models[models["letter"].isin(LETTERS)]
    models["model"] = "Model " + models["letter"]
    keep = set(models["model_id"])
    return (models.reset_index(drop=True), folds[folds.model_id.isin(keep)],
            pd.concat(preds)[lambda d: d.model_id.isin(keep)])


PATIENTS = load_patients()
MODELS, FOLDS, PREDS = load_models(PATIENTS)
ATTENTION_SLIDES = _attention_slide_map()
ENCODERS = sorted(MODELS["encoder"].unique())
DEFAULT_MODEL = MODELS.sort_values("test_comp_mean", ascending=False)["model_id"].iloc[0]
PREVALENCE = float(PREDS.drop_duplicates("patient_id")["true_label"].mean())     # recurrence rate
# chance level of each score: normalized AUPRC -> 0, AUROC -> 0.5, raw AUPRC -> recurrence rate
CHANCE = {"test_comp": COMPOSITE_W[0] * 0 + COMPOSITE_W[1] * 0.5, "test_auc": 0.5, "test_auprc": PREVALENCE}


def model_row(model_id: str) -> pd.Series:
    return MODELS.set_index("model_id").loc[model_id]


def patient_table(model_id: str, thr: str = "f1") -> pd.DataFrame:
    p = PREDS[PREDS["model_id"] == model_id].drop(columns=["fold"]).copy()
    p["pred_label"] = p[f"predicted_label_{thr}"]
    df = p.merge(PATIENTS, left_on="patient_id", right_on="pid", how="inner")
    t, y = df["true_label"], df["pred_label"]
    df["outcome"] = np.select([(t == 1) & (y == 1), (t == 0) & (y == 1), (t == 0) & (y == 0)],
                              ["TP", "FP", "TN"], default="FN")
    return df


def customer_slide(patient_id: str, model_id: str) -> str:
    """Return the exact strongest-attention customer slide for a patient/model."""
    return ATTENTION_SLIDES.get((str(patient_id), _norm(model_id)), "")


# =========================================================================== #
# STATS HELPERS (numpy/scipy only - no lifelines needed)
# =========================================================================== #
def kaplan_meier(time, event):
    """KM estimate + Greenwood 95% CI (log-log). Returns step vertices (t, S, lo, hi)."""
    time, event = np.asarray(time, float), np.asarray(event, int)
    order = np.argsort(time)
    time, event = time[order], event[order]
    t_out, s_out, lo_out, hi_out = [0.0], [1.0], [1.0], [1.0]
    s, var_sum = 1.0, 0.0
    for t in np.unique(time[event == 1]):
        n = np.sum(time >= t)
        d = np.sum((time == t) & (event == 1))
        s *= 1 - d / n
        if n > d:
            var_sum += d / (n * (n - d))
        if 0 < s < 1:
            se = np.sqrt(var_sum) / abs(np.log(s))
            lo, hi = s ** np.exp(1.96 * se), s ** np.exp(-1.96 * se)
        else:
            lo = hi = s
        t_out.append(t); s_out.append(s); lo_out.append(lo); hi_out.append(hi)
    t_out.append(time.max()); s_out.append(s); lo_out.append(lo_out[-1]); hi_out.append(hi_out[-1])
    return map(np.array, (t_out, s_out, lo_out, hi_out))


def logrank_p(time, event, group):
    time, event, group = np.asarray(time, float), np.asarray(event, int), np.asarray(group)
    g1 = group == np.unique(group)[0]
    o_e, var = 0.0, 0.0
    for t in np.unique(time[event == 1]):
        at = time >= t
        n, n1 = at.sum(), (at & g1).sum()
        d = ((time == t) & (event == 1)).sum()
        d1 = ((time == t) & (event == 1) & g1).sum()
        if n < 2:
            continue
        o_e += d1 - d * n1 / n
        var += d * (n1 / n) * (1 - n1 / n) * (n - d) / (n - 1)
    return float(chi2.sf(o_e ** 2 / var, 1)) if var > 0 else float("nan")


def beeswarm_offsets(y, bin_width=0.025, spacing=0.026, max_half_width=0.42):
    """Points with similar y sit side by side; very dense rows wrap back to the centre."""
    y = np.asarray(y, float)
    bins = np.floor(y / bin_width).astype(int)
    per_row = max(int(2 * max_half_width / spacing), 1)
    off, rng = np.zeros_like(y), np.random.default_rng(0)
    for b in np.unique(bins):
        idx = np.where(bins == b)[0]
        idx = idx[np.argsort(y[idx])]
        for j, i in enumerate(idx):
            jj = j % per_row
            off[i] = ((jj + 1) // 2) * spacing * (1 if jj % 2 else -1)
            if j >= per_row:
                off[i] += rng.uniform(-spacing / 2, spacing / 2)
    return off


# =========================================================================== #
# VISUAL TOKENS
# =========================================================================== #
INK, INK_2, INK_3 = "#24252a", "#52545c", "#747783"     # text / axis titles / ticks (same as the CSS vars)
GRID, LINE, SURFACE, AXIS_LINE = "#eceae6", "#e6e5e1", "#ffffff", "#c4c2bc"
FONT = "Inter, system-ui, -apple-system, Segoe UI, sans-serif"
# colour follows the model letter (fixed order), plus a marker shape so identity isn't colour-only
MODEL_COLORS = {"Model A": "#2a78d6", "Model B": "#d62828", "Model C": "#008300",
                "Model D": "#eda100", "Model E": "#52514e"}       # blue, red, green, yellow, dark grey
MODEL_TEXT = {"Model A": "#ffffff", "Model B": "#ffffff", "Model C": "#ffffff",
              "Model D": "#24252a", "Model E": "#ffffff"}      # label text colour on each model's chip (D is light)
MODEL_SYMBOLS = {"Model A": "circle", "Model B": "square", "Model C": "diamond",
                 "Model D": "triangle-up", "Model E": "x"}
REC_DARK, REC_LIGHT = "#1c5cab", "#86b6ef"      # recurred = filled dark, not recurred = open light
BLUE_SEQ = [[0, "#eef4fc"], [0.25, "#b7d3f6"], [0.5, "#6da7ec"], [0.75, "#2a78d6"], [1, "#104281"]]
GRAPH_CFG = {"displaylogo": False, "displayModeBar": "hover", "responsive": True,
             "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"]}
LEGEND_H = 24        # px reserved at the bottom of a figure for a one-line legend


def legend_below(**kw):
    """One-line horizontal legend pinned to the figure's bottom edge (container coords), so it never
    collides with the x-axis title or the modebar. Callers reserve margin.b for ticks + title + legend."""
    return dict(orientation="h", xref="container", x=0, xanchor="left", yref="container", y=0, yanchor="bottom",
                font=dict(size=11, color=INK_2), itemsizing="constant", itemwidth=30, bgcolor="rgba(0,0,0,0)",
                tracegroupgap=0, **kw)


def base_layout(fig, **kw):
    # small base margins; automargin grows them to fit tick labels and axis titles, so nothing clips
    opts = dict(margin=dict(l=8, r=8, t=8, b=8), autosize=True, paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
                font=dict(family=FONT, size=11, color=INK_3),
                hoverlabel=dict(bgcolor="white", bordercolor=LINE, align="left",
                                font=dict(family=FONT, size=12, color=INK)),
                showlegend=False)
    opts.update(kw)
    fig.update_layout(**opts)
    axis = dict(gridcolor=GRID, gridwidth=1, zeroline=False, showline=False, mirror=False, ticks="",
                automargin=True, tickfont=dict(family=FONT, size=11, color=INK_3),
                title=dict(font=dict(family=FONT, size=12, color=INK_2), standoff=8))
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def fmt_lr(x):
    try:
        if pd.isna(x):
            return "–"
        return f"{float(x):.0e}".replace("e-0", "e-")
    except (TypeError, ValueError):
        return "–"


def fmt(x, f="{:g}"):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f.format(x)


# =========================================================================== #
# FIGURES - model level
# =========================================================================== #
def blank_fig():
    """Empty figure used while no model has been picked yet."""
    fig = go.Figure()
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      xaxis=dict(visible=False), yaxis=dict(visible=False), margin=dict(l=0, r=0, t=0, b=0))
    return fig


HEAT_METRICS = {"comp": ("test_comp", "Composite"), "auc": ("test_auc", "AUROC"), "auprc": ("test_auprc", "AUPRC")}


def fig_auroc_heatmap(selected: str, metric: str = "comp"):
    """Model A-E x encoder, coloured by the chosen metric (mean over CV folds). The colour scale is fitted to the
    values shown, so small differences between configs are visible."""
    col, lab = HEAT_METRICS.get(metric, HEAT_METRICS["comp"])
    models = [f"Model {c}" for c in LETTERS]
    z = np.full((5, len(ENCODERS)), np.nan)
    text = [["" for _ in ENCODERS] for _ in models]
    custom = [["" for _ in ENCODERS] for _ in models]
    for _, r in MODELS.iterrows():
        i, j = models.index(r["model"]), ENCODERS.index(r["encoder"])
        z[i, j] = r[f"{col}_mean"]
        text[i][j] = f"{r[f'{col}_mean']:.3f}"
        custom[i][j] = r["model_id"]
    # colour scale fitted to the models' range so differences between configs are visible; the chance level
    # (what a random model scores) is printed under the colour-bar title instead of being the bottom of the scale
    vlo, vhi = float(np.nanmin(z)), float(np.nanmax(z))
    pad = max(0.003, 0.06 * (vhi - vlo))
    zlo, zhi = vlo - pad, vhi + pad
    ticks = [vlo, (vlo + vhi) / 2, vhi]
    cb_len, cb_x = 0.8, 1.03
    fig = go.Figure(go.Heatmap(
        z=z, x=ENCODERS, y=models, text=text, texttemplate="%{text}", customdata=custom,
        colorscale=BLUE_SEQ, zmin=zlo, zmax=zhi, xgap=2, ygap=2, textfont=dict(family=FONT, size=12),
        colorbar=dict(thickness=10, len=cb_len, y=0, yanchor="bottom", x=cb_x, xanchor="left", outlinewidth=0,
                      tickvals=ticks, ticktext=[f"{t:.3f}" for t in ticks],
                      tickfont=dict(family=FONT, size=11, color=INK_3)),
        hoverinfo="none"))      # no floating tooltip (it hid the cells below); details show in the fixed panel above
    fig.add_annotation(x=cb_x, y=cb_len, xref="paper", yref="paper", xanchor="left", yanchor="bottom", yshift=12,
                       text=f"{lab}<br><span style='font-size:10px;color:{INK_3}'>chance {CHANCE[col]:.2f}</span>",
                       showarrow=False, align="left", font=dict(size=11, color=INK_2))
    if selected:
        sel = model_row(selected)
        i, j = models.index(sel["model"]), ENCODERS.index(sel["encoder"])
        d = 0.045   # inset so the 2.5px outline stays fully inside the plot area at the edges
        fig.add_shape(type="rect", x0=j - 0.5 + d, x1=j + 0.5 - d, y0=i - 0.5 + d, y1=i + 0.5 - d,
                      line=dict(color=INK, width=2.5), layer="above")
    base_layout(fig, margin=dict(l=74, r=8, t=8, b=8))
    fig.update_yaxes(autorange="reversed", showgrid=False, showticklabels=False)
    for name in models:      # row labels as coloured chips (same colours as everywhere else)
        fig.add_annotation(x=0, y=name, xref="paper", yref="y", xanchor="right", xshift=-6, showarrow=False,
                           text=f"<b>{name}</b>", bgcolor=MODEL_COLORS[name], borderpad=3,
                           font=dict(size=11, color=MODEL_TEXT[name]))
    fig.update_xaxes(showgrid=False, title_text="Encoder")
    return fig


PC_AXES = [("learning_rate", "Learning rate"), ("dropout", "Dropout"), ("bag_weight", "Bag weight"),
           ("batch_size", "Batch size"), ("instance_loss", "Instance loss")]


def _pc_norm(col):
    """Normalise one axis to [0,1] over ALL models (log for lr / batch size)."""
    vals = MODELS[col].dropna()
    if vals.empty:
        return (lambda v: 0.5), []
    if col == "instance_loss" or not pd.api.types.is_numeric_dtype(vals):
        cats = sorted(vals.astype(str).unique())
        pos = {c: (i + 1) / (len(cats) + 1) for i, c in enumerate(cats)}
        return (lambda v: pos.get(str(v), 0.5)), [(pos[c], c) for c in cats]
    vals = vals.astype(float)
    tf = np.log10 if col == "learning_rate" else np.log2 if col == "batch_size" else (lambda x: x)
    lo, hi = tf(vals.min()), tf(vals.max())
    lab = (lambda v: fmt_lr(v)) if col == "learning_rate" else (lambda v: f"{v:g}")
    if hi - lo < 1e-12:
        return (lambda v: 0.5), [(0.5, lab(vals.min()))]
    f = lambda v: 0.5 if pd.isna(v) else 0.1 + 0.8 * (tf(float(v)) - lo) / (hi - lo)  # noqa: E731
    return f, [(f(v), lab(v)) for v in sorted(vals.unique())]


def _spread(ys, gap=0.07):
    """Nudge sorted label positions apart (>= gap) while keeping them inside [0, 1]."""
    out = list(ys)
    for k in range(1, len(out)):
        out[k] = max(out[k], out[k - 1] + gap)
    if out and out[-1] > 1:
        out[-1] = 1.0
        for k in range(len(out) - 2, -1, -1):
            out[k] = min(out[k], out[k + 1] - gap)
    return out


PC_GAP = 0.016        # vertical gap between models that share a value (separate coloured lines through one circle)
PC_STEPS = 24         # points per segment for the smooth S-curves


def _smooth(ys):
    """Smooth S-curves between neighbouring axes (smoothstep), like Shi's top-10 parallel coordinates plot."""
    t = np.linspace(0, 1, PC_STEPS)
    s = t * t * (3 - 2 * t)
    xs, out = [], []
    for k in range(len(ys) - 1):
        last = k == len(ys) - 2
        xs.extend((k + t) if last else (k + t[:-1]))
        seg = ys[k] + (ys[k + 1] - ys[k]) * s
        out.extend(seg if last else seg[:-1])
    return xs, out


def fig_parallel_coords(encoder, visible, selected=None):
    """Hyper-parameters of the shown models. Open circles mark each value an axis takes; circle area = how many
    of the shown models pass through it (the 'traffic' at that point). Models sharing a value fan out into
    separate coloured lines inside the circle."""
    fig = go.Figure()
    norms = {c: _pc_norm(c) for c, _ in PC_AXES}
    for x, (col, _) in enumerate(PC_AXES):
        fig.add_shape(type="line", x0=x, x1=x, y0=0, y1=1, line=dict(color=AXIS_LINE, width=1), layer="below")
        ticks = sorted(norms[col][1])
        for (y, lab), y_lab in zip(ticks, _spread([y for y, _ in ticks])):
            fig.add_annotation(x=x, y=y_lab, text=lab, showarrow=False, xanchor="left", xshift=14,
                               font=dict(size=10, color=INK_3), bgcolor="rgba(255,255,255,0.8)", borderpad=1)

    sub = MODELS[(MODELS["encoder"] == encoder) & (MODELS["model"].isin(visible))].sort_values("model")
    ypos = {m: [] for m in sub["model"]}
    nodes = []          # (axis index, y, models through this point, axis name, value label)
    for x, (col, name) in enumerate(PC_AXES):
        f = norms[col][0]
        groups = {}
        for _, r in sub.iterrows():
            groups.setdefault(round(f(r[col]), 6), []).append(r)
        for y, rs in groups.items():
            n = len(rs)
            for k, r in enumerate(rs):
                ypos[r["model"]].append(y + (k - (n - 1) / 2) * PC_GAP)
            v = rs[0][col]
            lab = fmt_lr(v) if col == "learning_rate" else fmt(v, "{}" if col == "instance_loss" else "{:g}")
            nodes.append((x, y, [r["letter"] for r in rs], name, lab))

    sub = sub.assign(_sel=(sub["model"] == selected)).sort_values(["_sel", "model"], ascending=[True, False])
    for _, r in sub.iterrows():        # the selected model is drawn last (on top)
        on = selected is None or bool(r["_sel"])
        hover = (f"<b>{r['model']}</b> ({r['model_id']})<br>lr {fmt_lr(r['learning_rate'])} · dropout "
                 f"{fmt(r['dropout'])} · bag wt {fmt(r['bag_weight'])}<br>batch {fmt(r['batch_size'])} · "
                 f"inst. loss {fmt(r['instance_loss'], '{}')}<br>AUROC {r['test_auc_mean']:.3f} ± "
                 f"{r['test_auc_std']:.3f}<extra></extra>")
        xs, ys = _smooth(ypos[r["model"]])
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=r["model"],
                                 line=dict(color=_rgba(MODEL_COLORS[r["model"]], 1.0 if on else 0.18),
                                                 width=3 if (selected is not None and on) else 2),
                                 hovertemplate=hover))

    if nodes:
        fig.add_trace(go.Scatter(
            x=[nd[0] for nd in nodes], y=[nd[1] for nd in nodes], mode="markers", showlegend=False,
            marker=dict(size=[13 * np.sqrt(len(nd[2])) for nd in nodes], color="rgba(255,255,255,0)",
                        line=dict(color=INK_2, width=1.5)),
            customdata=[f"{nd[3]} = {nd[4]}<br>{len(nd[2])} model{'' if len(nd[2]) == 1 else 's'}: "
                        f"{', '.join(nd[2])}" for nd in nodes],
            hovertemplate="%{customdata}<extra></extra>"))

    base_layout(fig, margin=dict(l=8, r=8, t=8, b=8 + LEGEND_H), hovermode="closest", showlegend=True,
                legend=dict(orientation="h", x=0, xanchor="left", y=-0.04, yanchor="top", traceorder="reversed",
                            font=dict(size=11, color=INK_2), bgcolor="rgba(0,0,0,0)"))
    fig.update_xaxes(tickvals=list(range(len(PC_AXES))), ticktext=[n for _, n in PC_AXES], showgrid=False,
                     range=[-0.45, len(PC_AXES) - 0.55], side="top", tickfont=dict(size=12, color=INK_2))
    fig.update_yaxes(visible=False, range=[-0.1, 1.1])
    return fig


PERF_METRICS = [("test_auc", "AUROC"), ("test_auprc", "AUPRC"), ("test_f1", "F1")]


_BOOT: dict[str, dict] = {}


def bootstrap_interval(model_id: str, n: int = 200, seed: int = 0) -> dict:
    """95% bootstrap interval of AUROC / AUPRC / F1 over the test patients of one model. Used for the error bars
    when a model has fewer than 3 CV folds (an SD over folds does not exist then)."""
    if model_id in _BOOT:
        return _BOOT[model_id]
    d = PREDS[PREDS["model_id"] == model_id].dropna(subset=["true_label", "rec_prob"])
    y = d["true_label"].to_numpy().astype(int)
    sc, pl = d["rec_prob"].to_numpy(), d["predicted_label_f1"].to_numpy()
    out: dict = {}
    if len(y) > 5:
        rng = np.random.default_rng(seed)
        draws = {"test_auc": [], "test_auprc": [], "test_f1": []}
        for _ in range(n):
            i = rng.integers(0, len(y), len(y))
            draws["test_auc"].append(_auc(y[i], sc[i]))
            draws["test_auprc"].append(_auprc(y[i], sc[i]))
            draws["test_f1"].append(_f1(y[i], pl[i]))
        for k, v in draws.items():
            v = np.asarray(v, dtype=float)
            if np.isfinite(v).any():
                out[k] = (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5)))
    _BOOT[model_id] = out
    return out


def _rgba(hex_color, a):
    h = hex_color.lstrip("#")
    return f"rgba({int(h[:2], 16)},{int(h[2:4], 16)},{int(h[4:], 16)},{a})"


def fig_performance(encoder, visible, selected=None):
    """One x axis (metric value) and one y axis (a band per metric: AUROC / AUPRC / F1), models side by side in
    each band. Per model: shaded box = IQR of the CV folds, thin capped line = mean ± 1 SD, small dots = folds,
    marker = mean."""
    fig = go.Figure()
    sub = MODELS[(MODELS["encoder"] == encoder) & (MODELS["model"].isin(visible))].sort_values("model")
    n = max(len(sub), 1)
    step = min(0.17, 0.85 / n)          # models evenly spaced inside each metric band
    half = step * 0.36                  # half-height of the IQR box
    lo, hi = np.inf, -np.inf
    for k, (_, r) in sorted(enumerate(sub.iterrows()), key=lambda t: t[1][1]["model"] == selected):  # selected on top
        off = (k - (n - 1) / 2) * step
        color = MODEL_COLORS[r["model"]]
        dim = 1.0 if (selected is None or r["model"] == selected) else 0.2     # fade the models that are not selected
        cf = _rgba(color, dim)
        for m, (col, lab) in enumerate(PERF_METRICS):
            f = FOLDS[FOLDS["model_id"] == r["model_id"]].dropna(subset=[col])
            vals = f[col].values
            if not len(vals):
                continue
            y = m + off
            mean, sd = vals.mean(), (vals.std(ddof=1) if len(vals) > 1 else 0.0)
            if len(vals) >= 3:          # error bar = ± 1 SD over the CV folds
                e_lo, e_hi, err_txt = mean - sd, mean + sd, f"± {sd:.3f} SD ({len(vals)} folds)"
            else:                       # one fold only: 95% bootstrap interval over the test patients
                e_lo, e_hi = bootstrap_interval(r["model_id"]).get(col, (mean, mean))
                err_txt = f"95% CI {e_lo:.3f}–{e_hi:.3f} (bootstrap, {len(vals)} fold)"
            q1, q3 = np.percentile(vals, [25, 75])
            median = np.percentile(vals, 50)
            minimum, maximum = vals.min(), vals.max()
            fig.add_shape(type="rect", x0=q1, x1=q3, y0=y - half, y1=y + half, fillcolor=_rgba(color, 0.14 * dim),
                          line=dict(color=_rgba(color, 0.7 * dim), width=1), layer="below")
            fig.add_shape(type="line", x0=minimum, x1=q1, y0=y, y1=y,
                          line=dict(color=cf, width=1.5), layer="above")
            fig.add_shape(type="line", x0=q3, x1=maximum, y0=y, y1=y,
                          line=dict(color=cf, width=1.5), layer="above")
            for whisker_x in (minimum, maximum):
                fig.add_shape(type="line", x0=whisker_x, x1=whisker_x,
                              y0=y - half * 0.45, y1=y + half * 0.45,
                              line=dict(color=cf, width=1.5), layer="above")
            fig.add_shape(type="line", x0=median, x1=median, y0=y - half, y1=y + half,
                          line=dict(color=cf, width=2), layer="above")
            fig.add_trace(go.Scatter(
                x=vals, y=[y] * len(vals), mode="markers", showlegend=False,
                marker=dict(size=5, color=_rgba(color, 0.55 * dim), line=dict(color=SURFACE, width=0.8)),
                customdata=f["fold"].values,
                hovertemplate=f"<b>{r['model']}</b> · {lab}<br>fold %{{customdata}}: %{{x:.3f}}<extra></extra>"))
            fig.add_trace(go.Scatter(
                x=[mean], y=[y], mode="markers", name=r["letter"], legendgroup=r["model"], showlegend=(m == 0),
                error_x=dict(type="data", symmetric=False, array=[e_hi - mean], arrayminus=[mean - e_lo], color=cf, thickness=2, width=6),
                marker=dict(size=9, color=cf, symbol="circle", line=dict(color=SURFACE, width=1.2)),
                hovertemplate=(f"<b>{r['model']}</b> · {lab}<br>mean {mean:.3f} · {err_txt}<br>"
                f"25% {q1:.3f} · 50% {median:.3f} · 75% {q3:.3f}<br>"
                f"IQR {q1:.3f}–{q3:.3f} ({len(vals)} folds)<extra></extra>")))
            lo, hi = min(lo, vals.min(), e_lo), max(hi, vals.max(), e_hi)
    ml = 76
    base_layout(fig, showlegend=True, hovermode="closest", margin=dict(l=ml, r=16, t=8, b=68),
                legend=legend_below(title=dict(text="Model", side="left", font=dict(size=11, color=INK_2))))
    for m, (_, lab) in enumerate(PERF_METRICS):      # metric names as left-aligned row labels
        fig.add_annotation(x=0, y=m, xref="paper", yref="y", xanchor="left", xshift=-ml, showarrow=False, text=lab,
                           font=dict(size=12, color=INK_2))
    for m in range(len(PERF_METRICS)):      # each metric gets its own bordered row, with a small gap between rows
        fig.add_shape(type="rect", xref="paper", x0=0, x1=1, y0=m - 0.46, y1=m + 0.46, fillcolor="rgba(246,245,242,0.55)",
                      line=dict(color="#c9c8c1", width=1), layer="below")
    fig.update_yaxes(tickvals=list(range(len(PERF_METRICS))), showticklabels=False, showgrid=False, range=[len(PERF_METRICS) - 0.5, -0.5])
    fig.update_xaxes(title_text="Metric value (test, per CV fold)", tickformat=".2f")
    if np.isfinite(lo) and np.isfinite(hi):
        pad = max(0.01, 0.04 * (hi - lo))
        fig.update_xaxes(range=[lo - pad, hi + pad])
    return fig


# =========================================================================== #
# FIGURES - patient level
# =========================================================================== #
CM_CELLS = {(1, 1): "TP", (1, 0): "FN", (0, 1): "FP", (0, 0): "TN"}     # (actual, predicted) -> outcome
CM_TEXT = {"TP": ("true positive", "recurred and were predicted high risk"),
           "FP": ("false positive", "did not recur but were predicted high risk"),
           "TN": ("true negative", "did not recur and were predicted low risk"),
           "FN": ("false negative", "recurred but were predicted low risk")}


def fig_confusion(df, selected=None):
    cells = CM_CELLS
    counts = df["outcome"].value_counts()
    z = [[int(counts.get(cells[(a, p)], 0)) for p in (0, 1)] for a in (0, 1)]
    total, zmax = max(len(df), 1), max(max(map(max, z)), 1)
    fig = go.Figure(go.Heatmap(z=z, x=["Not recurred", "Recurred"], y=["Not recurred", "Recurred"],
                               colorscale=BLUE_SEQ, zmin=0, zmax=zmax, showscale=False, xgap=3, ygap=3,
                               hovertemplate="Actual %{y}<br>Predicted %{x}<br>%{z} patients<extra></extra>"))
    for a in (0, 1):
        for p in (0, 1):
            fig.add_annotation(x=p, y=a, showarrow=False,
                               text=f"<b>{z[a][p]}</b><br><span style='font-size:11px'>{cells[(a, p)]} · "
                                    f"{100 * z[a][p] / total:.0f}%</span>",
                               font=dict(size=16, color="white" if z[a][p] / zmax > 0.55 else INK))
    if selected:
        a, p = next(k for k, v in cells.items() if v == selected)
        d = 0.04   # inset so the outline isn't clipped at the plot edge
        fig.add_shape(type="rect", x0=p - 0.5 + d, x1=p + 0.5 - d, y0=a - 0.5 + d, y1=a + 0.5 - d,
                      line=dict(color=INK, width=2.5), layer="above")
    base_layout(fig, margin=dict(l=8, r=8, t=8, b=8))
    # square cells, centred in whatever space the card gives the plot
    fig.update_yaxes(title_text="Actual", showgrid=False, autorange="reversed", scaleanchor="x", scaleratio=1,
                     constrain="domain")
    two_line = dict(tickvals=["Not recurred", "Recurred"], ticktext=["Not<br>recurred", "Recurred"])
    fig.update_yaxes(**two_line)
    fig.update_xaxes(title_text="Predicted", showgrid=False, constrain="domain", tickangle=0, **two_line)
    return fig


def fig_beeswarm(df, group=None):
    """group: patients picked in the confusion matrix - they stay opaque, everyone else fades."""
    fig = go.Figure()
    ids = set(group["patient_id"]) if group is not None else None
    df = df.copy()
    df["x"] = 0.0
    for s_i, s in enumerate(STAGES):
        m = df["stage"] == s
        df.loc[m, "x"] = s_i + beeswarm_offsets(df.loc[m, "rec_prob"].values)
    for lab, name, color, symbol in [(0, "Not recurred", REC_LIGHT, "circle-open"), (1, "Recurred", REC_DARK, "circle")]:
        d = df[df["true_label"] == lab]
        fig.add_trace(go.Scatter(
            x=d["x"], y=d["rec_prob"], mode="markers", name=name,
            marker=dict(size=6, color=color, symbol=symbol, line=dict(width=1.2, color=color)),
            # selected/unselected styling fades the other patients without fading the legend symbols
            selectedpoints=None if ids is None else np.flatnonzero(d["patient_id"].isin(ids)).tolist(),
            unselected=dict(marker=dict(opacity=0.15)),
            customdata=np.stack([d["patient_id"], d["substage"], d["outcome"], d["RFS"], d["n_slides"].fillna(0),
                                 d["n_patches"].fillna(0),
                                 d["patient_id"].map(lambda pid: customer_slide(pid, d["model_id"].iloc[0]))], -1),
            hovertemplate=("<b>%{customdata[0]}</b> · Stage %{customdata[1]}<br>Predicted risk %{y:.2f} · " + name +
                           "<br>Outcome %{customdata[2]} · RFS %{customdata[3]:.1f} yrs<br>"
                           "%{customdata[4]} slide(s), %{customdata[5]} patches<extra></extra>")))
    base_layout(fig, showlegend=True, hovermode="closest", margin=dict(l=8, r=8, t=12, b=24 + LEGEND_H),
                legend=legend_below())
    fig.update_xaxes(tickvals=[0, 1, 2], ticktext=[f"Stage {s}" for s in STAGES], showgrid=False, range=[-0.55, 2.55])
    fig.update_yaxes(title_text="Predicted recurrence risk", range=[-0.03, 1.03])
    return fig


def fig_km(df):
    """Kaplan-Meier curves of the two predicted-risk groups: High risk (solid) and Low risk (dotted, light blue)."""
    fig = go.Figure()
    t, e = df["RFS"].values, df["true_label"].values
    counts = []      # group sizes go in the log-rank box so the legend stays one short line
    for g, name, color, dash in [(1, "High risk", REC_DARK, "solid"), (0, "Low risk", REC_LIGHT, "dot")]:
        m = df["pred_label"].values == g
        if m.sum() == 0:
            continue
        tt, s, lo, hi = kaplan_meier(t[m], e[m])
        h = color.lstrip("#")
        band = f"rgba({int(h[:2], 16)},{int(h[2:4], 16)},{int(h[4:], 16)},0.15)"
        fig.add_trace(go.Scatter(x=np.r_[tt, tt[::-1]], y=np.r_[hi, lo[::-1]], fill="toself", fillcolor=band,
                                 line=dict(width=0, shape="hv"), hoverinfo="skip", showlegend=False))
        counts.append(f"{m.sum()} {name.split()[0].lower()}")
        fig.add_trace(go.Scatter(x=tt, y=s, mode="lines", name=name,
                                 line=dict(color=color, width=2.5, shape="hv", dash=dash),
                                 hovertemplate="Predicted " + name.lower() + "<br>%{x:.1f} yrs: Survival probability %{y:.2f}<extra></extra>"))
    p = logrank_p(t, e, df["pred_label"].values) if df["pred_label"].nunique() == 2 else float("nan")
    fig.add_annotation(x=0.02, y=0.03, xref="paper", yref="paper", showarrow=False, xanchor="left", yanchor="bottom",
                       text="Log-rank " + ("p < 0.001" if p < 0.001 else f"p = {p:.3f}") +
                            f"<br><span style='color:{INK_3}'>n = {' · '.join(counts)}</span>",
                       font=dict(size=11, color=INK), align="left", bgcolor="rgba(255,255,255,0.85)", borderpad=3)
    base_layout(fig, showlegend=True, hovermode="x unified", legend=legend_below(),
                margin=dict(l=8, r=12, t=12, b=44 + LEGEND_H))
    fig.update_xaxes(title_text="Years", range=[0, 10])
    fig.update_yaxes(title_text="Survival probability", range=[0, 1.02])
    return fig


# =========================================================================== #
# LAYOUT
# =========================================================================== #
def card(title, body, info=None, extra=None, cls="", action=None, step=None, cid=None, sub=None):
    head = ([html.Span(step, className="step")] if step else []) + [html.H3(title, title=title)]   # info icons removed
    if action is not None:
        head.append(action)
    if extra is not None:
        head.append(html.Div(extra, className="card-extra"))
    return html.Div([html.Div(head, className="card-head")] + ([html.Div(sub, className="card-sub")] if sub else []) +
                    [html.Div(body, className="card-body")],
                    className=f"card {cls}", **({"id": cid} if cid else {}))


def graph(gid, **kw):
    """dcc.Graph that fills its card (the figure itself never sets a pixel height)."""
    return dcc.Graph(id=gid, config=kw.pop("config", GRAPH_CFG), responsive=True, className="graph", style={"height": "100%"}, **kw)


def model_chip(label, text=None):
    """Model name on its own fixed colour (same colour in every chart), used wherever a model is named."""
    return html.Span(text or label, className="chip", title=label,
                     style={"background": MODEL_COLORS[label], "color": MODEL_TEXT[label]})


def model_option(label):
    return {"label": html.Span(model_chip(label), className="opt", title=label), "value": label}


CSS = """
:root{--bg:#f5f5f3;--surface:#ffffff;--ink:#24252a;--ink-2:#52545c;--ink-3:#747783;--line:#e6e5e1;--accent:#1c5cab;
      --gap:12px;--pad:16px;--radius:12px;--shadow:0 1px 2px rgba(36,37,42,.04),0 1px 3px rgba(36,37,42,.04)}
*{box-sizing:border-box}
html,body{margin:0;overflow-x:hidden}
body{background:var(--bg);color:var(--ink);font-family:Inter,"Segoe UI",Arial,sans-serif;font-synthesis:none;
     font-variant-numeric:tabular-nums;-webkit-font-smoothing:antialiased}
.js-plotly-plot text{font-variant-numeric:tabular-nums}

/* ---- page: header + two card rows fill exactly one screen ---- */
.page{height:100vh;height:100dvh;min-height:600px;max-width:1920px;margin:0 auto;padding:var(--pad);display:grid;
      grid-template-rows:auto minmax(0,1.12fr) minmax(0,1fr);gap:var(--gap)}
.row{display:grid;gap:var(--gap);min-height:0;min-width:0}
.row.top{grid-template-columns:minmax(0,1fr) minmax(0,2.6fr)}
.row.bottom{grid-template-columns:minmax(0,.85fr) minmax(0,1.5fr) minmax(0,1.15fr)}

/* ---- header ---- */
header{display:grid;grid-template-columns:auto minmax(0,1fr) auto;
       grid-template-areas:"mark title ctrl" "mark sub sub" "status status status";
       column-gap:10px;row-gap:2px;align-items:center;min-width:0}
.brand,.brand-text{display:contents}
.brand-mark{grid-area:mark;width:28px;height:28px;border-radius:8px;background:linear-gradient(135deg,#24b9a7,#49318f 70%)}
h1{grid-area:title;font-size:15px;font-weight:600;margin:0;letter-spacing:-.005em;line-height:20px;
   white-space:nowrap;overflow:hidden;text-overflow:ellipsis;min-width:0}
.sub{grid-area:sub;font-size:11px;line-height:16px;color:var(--ink-3);white-space:nowrap;overflow:hidden;
     text-overflow:ellipsis;min-width:0}
.status{grid-area:status;margin-top:6px;font-size:12px;line-height:16px;color:var(--ink-2);white-space:nowrap;
        overflow:hidden;text-overflow:ellipsis;min-width:0}
.status::before{content:"";display:inline-block;width:8px;height:8px;border-radius:2px;margin-right:8px;
                background:var(--ink);vertical-align:0}
.status:empty{display:none}
.step{display:inline-grid;place-items:center;flex:none;width:20px;height:20px;border-radius:50%;background:var(--ink);color:#fff;font-size:11px;font-weight:600;line-height:1}
.card.start{border-color:var(--accent);box-shadow:0 0 0 3px rgba(28,92,171,.15),var(--shadow)}
.card.start .step{background:var(--accent)}
.hint{flex:none;align-self:center;margin-bottom:4px;padding:2px 10px;font-size:11px;line-height:16px;color:var(--ink-3)}
.hint.on{border-radius:999px;background:var(--accent);color:#fff;font-weight:500;animation:nudge 1.6s ease-in-out infinite}
@keyframes nudge{0%,100%{transform:translateY(0)}50%{transform:translateY(-2px)}}
@media (prefers-reduced-motion:reduce){.hint.on{animation:none}}
.c-heat .nsewdrag{cursor:pointer!important}
.heat-top{flex:none;display:flex;align-items:center;justify-content:space-between;gap:6px 10px;flex-wrap:wrap;margin-bottom:4px}
.heat-top .hint{margin:0}
.duo{flex:1 1 auto;min-height:0;display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:0}
.pane{display:flex;flex-direction:column;min-height:0;min-width:0}
.pane+.pane{border-left:1px solid var(--line);padding-left:16px;margin-left:16px}
.pane-head{flex:none;display:flex;align-items:center;gap:6px;margin-bottom:2px}
.pane-head h4{margin:0;font-size:12px;font-weight:600;color:var(--ink-2);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.group-ctrl{display:flex;align-items:center;gap:12px}
.group-ctrl .lbl{color:var(--ink-3);font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.04em}
.card-head .hint{margin:0 0 0 2px}
.hint.off{display:none}
.hdr-ctrl{grid-area:ctrl;display:flex;align-items:center;gap:10px;font-size:12px;color:var(--ink-2);white-space:nowrap}
/* F1/F2 segmented control (Dash 4 RadioItems markup) */
.seg{display:inline-flex;gap:2px;padding:2px;background:#ebeae6;border-radius:999px}
.seg .dash-options-list-option{margin:0;padding:0 12px;height:24px;display:inline-flex;align-items:center;
     border-radius:999px;font-size:12px;font-weight:500;color:var(--ink-2);cursor:pointer;transition:background .15s,color .15s}
.seg .dash-options-list-option:hover{color:var(--ink)}
.seg .dash-options-list-option.selected,.seg .dash-options-list-option.selected:focus-within{background:var(--ink);color:#fff}
.seg .dash-options-list-option:has(input:focus-visible){outline:2px solid #86b6ef;outline-offset:1px}
.seg .dash-options-list-option-wrapper{width:0;overflow:hidden}
.seg input{position:absolute;opacity:0;width:0;height:0;margin:0}

/* ---- cards ---- */
.card{display:flex;flex-direction:column;min-width:0;min-height:0;overflow:hidden;background:var(--surface);
      border:1px solid var(--line);border-radius:var(--radius);padding:var(--pad);box-shadow:var(--shadow)}
.card-head{flex:none;height:32px;margin:-6px 0 4px;display:flex;align-items:center;gap:6px;min-width:0}
.card-head h3{font-size:14px;font-weight:600;margin:0;line-height:20px;white-space:nowrap;overflow:hidden;
              text-overflow:ellipsis;min-width:0}
.info{display:inline-grid;place-items:center;width:16px;height:16px;border-radius:50%;border:1px solid var(--ink-3);
      color:var(--ink-3);font-size:10px;font-style:italic;line-height:1;cursor:help;flex:none}
.card-extra{margin-left:auto;padding-left:8px;flex:none;display:flex;align-items:center;justify-content:flex-end;font-size:12px}
.card-body,.fill{flex:1 1 auto;min-height:0;display:flex;flex-direction:column}
.graph{flex:1 1 auto;min-height:0;min-width:0}
.badge{display:inline-flex;align-items:center;height:22px;padding:0 8px;border-radius:6px;background:#e7f0fb;
       color:var(--accent);font-size:12px;font-weight:500;line-height:1;white-space:nowrap}
/* compact stage dropdown (Dash 4: button.dash-dropdown) */
.c-cm .card-head h3,.c-check .card-head h3{flex:none}
.c-cm{container-type:inline-size}
.c-cm .card-extra{flex:0 1 120px;min-width:76px}
/* narrow card (≈1280–1400px windows): closed dropdown shows "All" / "III" instead of "All stages" / "Stage III" */
@container (max-width:236px){
  .c-cm .card-extra{flex-basis:64px;min-width:56px}
  .dash-dropdown-value .dd-long{display:none}
}
.c-cm .card-extra>*{width:100%}
/* "Clear" (shown while a confusion-matrix group is highlighted) takes the info icon's slot and the
   dropdown switches to its short labels, so the header still fits on one line */
.cm-clear{display:none;flex:none;padding:0 2px;border:0;background:none;font:inherit;font-size:12px;font-weight:500;
          color:var(--accent);cursor:pointer}
.cm-clear:hover{text-decoration:underline}
.cm-clear.on{display:inline-block}
.c-cm:has(.cm-clear.on) .info{display:none}
.c-cm:has(.cm-clear.on) .card-extra{flex-basis:64px;min-width:56px}
.c-cm:has(.cm-clear.on) .dash-dropdown-value .dd-long{display:none}
.card-extra .dash-dropdown{height:28px;font-size:12px;border:1px solid var(--line);border-radius:6px;color:var(--ink)}
.card-extra .dash-dropdown-trigger{min-height:0;height:26px;padding:0 6px 0 8px;gap:4px}
.card-extra .dash-dropdown-trigger-icon{width:12px;height:12px}
.dash-dropdown-content{font-size:12px}
.dash-dropdown-content .dash-dropdown-option{padding:6px 10px}

/* Compare Models checklist (Dash 4 Checklist markup) */
.c-check .card-body{overflow-y:auto}
.checklist{display:flex;flex-direction:column;gap:10px;padding-top:2px}
.checklist.inline{flex-direction:row;flex-wrap:nowrap;gap:12px;padding:0}
.heat-models{flex:none;display:flex;align-items:center;gap:12px;padding-top:6px;margin-top:2px;border-top:1px solid var(--line);font-size:12px}
.heat-models .lbl{color:var(--ink-3);font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.04em}
.heat-models .checklist .dash-options-list-option{font-size:12px}
.checklist .dash-options-list-option{padding:0;min-height:14px;align-items:center;font-size:13px;line-height:14px;color:var(--ink)}
.checklist .dash-options-list-option:focus-within{color:var(--ink)}
.cb{width:14px;height:14px;margin:0 8px 0 0;accent-color:var(--ink);flex:none}
.cb-label{display:flex;align-items:center;cursor:pointer}
.opt{display:inline-flex;align-items:center;gap:6px;white-space:nowrap}
.swatch{width:10px;height:10px;border-radius:3px;display:inline-block;flex:none}

/* hover preview: replaces the KM plot and fits the same box */
.preview{container-type:inline-size;flex:1 1 auto;min-height:0;flex-direction:column;gap:8px;overflow:hidden;font-size:12px}
.pv-head{flex:none;display:flex;align-items:center;gap:8px}
.pid{font-weight:700;font-size:15px}
.tag{font-size:11px;padding:2px 6px;border-radius:4px;background:#eee;font-weight:600}
.t-TP,.t-TN{background:#e7f0fb;color:#1c5cab} .t-FP,.t-FN{background:#fdeee6;color:#a3441c}
.patches{flex:1 1 0;min-height:110px;display:grid;grid-template-columns:1fr 1fr;gap:8px}
.patches figure{margin:0;min-height:0;display:flex;flex-direction:column}
.patches img{flex:1 1 0;min-height:0;width:100%;object-fit:contain;background:#f3f2ef;border-radius:8px;display:block}
.patches figcaption{flex:none;color:var(--ink-3);font-size:11px;margin-top:2px}
.ph{height:100%;min-height:0;border:1px dashed var(--ink-3);border-radius:8px;display:grid;place-items:center;
    color:var(--ink-3);text-align:center;padding:6px;font-size:11px}
.facts{flex:none;display:grid;grid-template-columns:auto minmax(0,1fr) auto minmax(0,1fr);gap:3px 12px;margin:0}
@container (max-width:380px){.facts{grid-template-columns:auto minmax(0,1fr)}}
.facts dt{color:var(--ink-2);white-space:nowrap}
.facts dd{margin:0;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.status{display:none}
.page{height:auto;min-height:100vh;grid-template-rows:auto minmax(380px,50vh) minmax(340px,46vh)}   /* taller rows; the page scrolls a little */
.card.start{animation:blink 1.5s ease-in-out infinite}
@keyframes blink{0%,100%{box-shadow:0 0 0 2px rgba(28,92,171,.25),var(--shadow);border-color:var(--accent)}
                 50%{box-shadow:0 0 0 7px rgba(28,92,171,.50),var(--shadow);border-color:#5b9be0}}
@media (prefers-reduced-motion:reduce){.card.start{animation:none}}
.card.is-blank>*{visibility:hidden}
.card-sub{flex:none;margin:-4px 0 4px;font-size:11px;line-height:14px;color:var(--ink-3);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
/* model-name chips: one fixed colour per model, used everywhere a model is named */
.chip{display:inline-block;padding:1px 8px;border-radius:6px;font-weight:600;font-size:11px;line-height:16px;white-space:nowrap;vertical-align:middle}
.tipwrap{position:relative}
.c-heat{overflow:visible;position:relative;z-index:30}
.heat-tip-body{font-size:12px;line-height:18px;padding:2px 4px;white-space:nowrap}
.hd-dim{color:var(--ink-3)}
.checklist.inline{gap:8px}
/* hover preview: fixed over the top-right (Compare Configurations side), so the pointer can roam the whole beeswarm */
.preview{position:fixed;z-index:60;top:72px;right:12px;width:min(600px,36vw);
         background:#fff;border:1px solid var(--line);border-radius:16px;box-shadow:0 18px 50px rgba(26,30,60,.28);
         padding:12px;pointer-events:none;overflow:visible;flex:none;min-height:0}
.preview .patches{flex:none;min-height:0;gap:14px}
.preview .patches figure{display:block}
.preview .patches img{flex:none;display:block;width:100%;height:auto;aspect-ratio:1/1;object-fit:contain}
.preview .ph{aspect-ratio:1/1;height:auto}
.preview .patches figcaption{font-size:12px;margin-top:4px}
.preview .pid{font-size:16px}
/* ---- intro (from interface1.py): until the first pick only "Pick a Model" shows, enlarged in the middle of the
   screen (the card keeps its normal layout and is scaled up by a transform set in the intro callback). The first
   pick slides it into its place and the rest of the page fades in. ---- */
.page.intro .c-heat{position:relative;z-index:30;transform-origin:center center;
                    box-shadow:0 16px 48px rgba(36,37,42,.14)}
.page.intro:not(.ready) .c-heat{opacity:0}
.page.intro header,.page.intro .row>.card:not(.c-heat){opacity:0;visibility:hidden;pointer-events:none}
header,.row>.card:not(.c-heat){transition:opacity .45s ease .45s,visibility 0s linear .45s}
html:has(.page.intro),body:has(.page.intro){overflow:hidden}
@media (prefers-reduced-motion:reduce){header,.row>.card:not(.c-heat){transition:none}}

/* ---- responsive: below 1280px the page scrolls, 2 cards per row; below 760px, 1 per row ---- */
@media (max-width:1279.98px){
  .page{height:auto;min-height:100vh;grid-template-rows:auto}
  .row.top,.row.bottom{grid-template-columns:repeat(2,minmax(0,1fr))}
  .row>.card{height:clamp(300px,44vh,460px)}
  .row>.card:last-child{grid-column:1 / -1}
}
@media (max-width:759.98px){
  .row.top,.row.bottom{grid-template-columns:minmax(0,1fr)}
  .row>.card:last-child{grid-column:auto}
  .duo{grid-template-columns:minmax(0,1fr);grid-auto-rows:minmax(260px,1fr)}
  .pane+.pane{border-left:0;padding-left:0;margin-left:0;border-top:1px solid var(--line);padding-top:12px;margin-top:12px}
  .c-group .card-head{flex-wrap:wrap;height:auto}
  .row>.card.c-check{height:auto}
  header{grid-template-columns:auto minmax(0,1fr);grid-template-areas:"mark title" "mark sub" "ctrl ctrl" "status status";
         row-gap:6px}
  .hdr-ctrl{justify-content:flex-start}
}
"""

app = Dash(__name__, title="Interface 1 · Melanoma Recurrence", suppress_callback_exceptions=True)
FONTS = ('<link rel="preconnect" href="https://fonts.googleapis.com">'
         '<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">')
app.index_string = app.index_string.replace("{%css%}", "{%css%}" + FONTS + "<style>" + CSS + "</style>")

app.layout = html.Div([
    dcc.Store(id="sel-model", data=None),         # nothing is picked at start: only the heat-map is shown
    dcc.Store(id="thr", data="f1"),               # decision threshold is fixed to the F1-optimal one
    dcc.Store(id="heat-metric", data="comp"),     # heat-map always shows the Composite score
    dcc.Store(id="cm-sel"),           # outcome group clicked in the confusion matrix ("TP"/"FP"/"TN"/"FN") or None
    dcc.Store(id="cm-touched", data=False),
    dcc.Store(id="interface2-nav"),
    html.Header([
        html.Div([html.Span(className="brand-mark"),
                  html.Div([html.H1("Model Comparison — Melanoma Recurrence Prediction"),
                            html.Div(id="sel-summary", className="sub")], className="brand-text")], className="brand"),
        html.Div(id="cm-status", className="status"),
    ]),
    # Row 1 = model level (pick a model, then see how its encoder's configurations compare)
    # Row 2 = patient level (how the picked model treats individual patients)
    html.Div([
        card("Pick a Model", html.Div([
            html.Div([graph("heatmap", clear_on_unhover=True),
                      dcc.Tooltip(id="heat-tip", direction="right", zindex=1000)], className="fill tipwrap"),
        ], className="fill"),
             action=html.Span("Start from here", id="heat-hint", className="hint on",
                              title="Click a cell to pick a model; the rest of the page follows it"),
             step="1", cid="heat-card", cls="c-heat start"),
        card("Compare Configurations", html.Div([
            html.Div([html.Div([html.H4("Test performance (mean ± error bar)")], className="pane-head"),
                      graph("perf")], className="pane"),
            html.Div([html.Div([html.H4("Hyper-parameters")], className="pane-head"),
                      graph("parcoords", config={**GRAPH_CFG, "displayModeBar": False})], className="pane"),
        ], className="duo"),
             extra=html.Div([dcc.Checklist(id="model-check", className="checklist inline", inputClassName="cb",
                                           labelClassName="cb-label", style={"display": "none"}),
                             html.Span(id="badge1", className="badge")], className="group-ctrl"),
             step="2", cid="grp-card", cls="c-group is-blank"),
    ], className="row top"),
    html.Div([
        card("Confusion Matrix", graph("cm"),
             sub="Click a cell (TP, FP, TN, FN) to explore those patients",
             action=html.Button("Clear", id="cm-clear", n_clicks=0, className="cm-clear"),
             extra=dcc.Dropdown(id="stage-filter", clearable=False, searchable=False, value="All",
                                options=[{"label": html.Span(["All", html.Span(" stages", className="dd-long")]),
                                          "value": "All"}] +
                                        [{"label": html.Span([html.Span("Stage ", className="dd-long"), s]), "value": s}
                                         for s in STAGES]), cls="c-cm is-blank", step="3", cid="cm-card"),
        card("Risk vs. AJCC Stage", graph("beeswarm", clear_on_unhover=True), step="3", cid="bee-card", cls="is-blank"),
        card("Recurrence-Free Survival",
             html.Div([html.Div(graph("km"), id="km-wrap", className="fill"),
                       html.Div(id="preview", className="preview", style={"display": "none"})], className="fill"),
             step="3", cid="km-card", cls="is-blank"),
    ], className="row bottom"),
    dcc.Store(id="intro-init"), dcc.Store(id="intro-reveal"),   # outputs of the two intro clientside callbacks
], id="page", className="page intro")

app.clientside_callback(
    """
    function (clickData, modelId) {
        if (!clickData || !clickData.points || !clickData.points.length) {
            return window.dash_clientside.no_update;
        }
        var patientId = clickData.points[0].customdata &&
                        clickData.points[0].customdata[0];
        if (!patientId) {
            return window.dash_clientside.no_update;
        }
        window.open(
            "http://127.0.0.1:8051/?patient_id=" +
            encodeURIComponent(patientId) + "&model=" +
            encodeURIComponent(modelId) + "&slide_id=" +
            encodeURIComponent(clickData.points[0].customdata[6] || ""),
            "_blank"
        );
        return {patient_id: patientId, model: modelId};
    }
    """,
    Output("interface2-nav", "data"),
    Input("beeswarm", "clickData"),
    State("sel-model", "data"),
    prevent_initial_call=True,
)


# =========================================================================== #
# CALLBACKS
# =========================================================================== #
# Intro (runs in the browser): centre and enlarge the heatmap card until the first pick; keeps it centred on resize.
app.clientside_callback("""
function (_) {
    const page = document.getElementById("page"), card = document.getElementById("heat-card");
    if (!page || !card || !page.classList.contains("intro")) return window.dash_clientside.no_update;
    window.scrollTo(0, 0);
    const place = () => {
        if (!page.classList.contains("intro")) return;
        card.style.transition = "none";
        card.style.transform = "none";
        const r = card.getBoundingClientRect();
        const s = Math.max(1, Math.min(innerWidth * 0.9 / r.width, innerHeight * 0.86 / r.height, 2.4));
        const tx = innerWidth / 2 - (r.left + r.width / 2), ty = innerHeight / 2 - (r.top + r.height / 2);
        card.style.transform = `translate(${tx}px, ${ty}px) scale(${s})`;
    };
    place();
    page.classList.add("ready");
    if (!window.__introResize) { window.__introResize = true; window.addEventListener("resize", place); }
    return window.dash_clientside.no_update;
}
""", Output("intro-init", "data"), Input("heat-card", "id"))

# First pick: slide the card back to its place in the grid at its normal size; the rest of the page fades in.
app.clientside_callback("""
function (model) {
    const page = document.getElementById("page"), card = document.getElementById("heat-card");
    if (!model || !page || !card || !page.classList.contains("intro")) return window.dash_clientside.no_update;
    const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    card.style.transition = still ? "none" : "transform .7s cubic-bezier(.2,.75,.2,1), box-shadow .7s";
    requestAnimationFrame(() => { card.style.transform = "none"; page.classList.remove("intro"); });
    const done = () => { card.style.transition = ""; card.style.transform = ""; };
    if (still) setTimeout(done, 0);
    else card.addEventListener("transitionend", function end(e) {
        if (e.propertyName !== "transform") return;
        card.removeEventListener("transitionend", end); done();
    });
    return window.dash_clientside.no_update;
}
""", Output("intro-reveal", "data"), Input("sel-model", "data"))


@app.callback(Output("heat-card", "className"), Output("heat-hint", "children"), Output("heat-hint", "className"),
              Input("heatmap", "clickData"), prevent_initial_call=True)
def on_first_pick(_click):
    return "card c-heat", "", "hint off"


@app.callback(Output("grp-card", "className"), Output("cm-card", "className"), Output("bee-card", "className"),
              Output("km-card", "className"), Output("cm-touched", "data"),
              Input("sel-model", "data"), Input("cm-sel", "data"), State("cm-touched", "data"))
def on_cards(model_id, cm_sel, touched):
    """Before a model is picked every block except the heat-map is blank. After that, the confusion matrix
    blinks until the first click on one of its cells."""
    touched = bool(touched or cm_sel)
    if not model_id:
        return "card c-group is-blank", "card c-cm is-blank", "card is-blank", "card is-blank", touched
    return "card c-group", "card c-cm" + ("" if touched else " start"), "card", "card", touched


@app.callback(Output("sel-model", "data"), Input("heatmap", "clickData"), prevent_initial_call=True)
def select_model(click):
    mid = click["points"][0].get("customdata") if click else None
    return mid or no_update


@app.callback(Output("heatmap", "figure"), Output("sel-summary", "children"), Output("model-check", "options"),
              Output("model-check", "value"), Output("badge1", "children"),
              Input("sel-model", "data"), Input("heat-metric", "data"))
def on_model(model_id, metric):
    if not model_id:
        return fig_auroc_heatmap(None, metric or "comp"), "", [], [], ""
    r = model_row(model_id)
    enc_models = sorted(MODELS.loc[MODELS["encoder"] == r["encoder"], "model"])
    summary = [f"Selected: {r['encoder']} · ", model_chip(r["model"])]
    badge = f"Encoder: {r['encoder']}"
    return fig_auroc_heatmap(model_id, metric or "comp"), summary, [model_option(m) for m in enc_models], enc_models, badge


@app.callback(Output("heat-tip", "show"), Output("heat-tip", "bbox"), Output("heat-tip", "children"),
              Input("heatmap", "hoverData"), State("heat-metric", "data"))
def on_heat_hover(hover, metric):
    """Cell details in a tooltip that sits to the RIGHT of the pointer (never over the cells below it)."""
    if not hover or not hover.get("points"):
        return False, no_update, no_update
    pt = hover["points"][0]
    mid = pt.get("customdata")
    if not mid:
        return False, no_update, no_update
    r = model_row(mid)
    col, lab = HEAT_METRICS.get(metric or "comp", HEAT_METRICS["comp"])
    body = html.Div([model_chip(r["model"]), html.Span(f"  {r['encoder']}", className="hd-dim"),
                     html.Div(html.B(f"{lab} {r[f'{col}_mean']:.3f}")),
                     html.Div(f"AUROC {r['test_auc_mean']:.3f} · AUPRC {r['test_auprc_mean']:.3f}", className="hd-dim"),
                     html.Div(mid, className="hd-dim")], className="heat-tip-body")
    return True, pt["bbox"], body


@app.callback(Output("parcoords", "figure"), Output("perf", "figure"),
              Input("sel-model", "data"), Input("model-check", "value"))
def on_visible(model_id, visible):
    if not model_id:
        return blank_fig(), blank_fig()
    r = model_row(model_id)
    enc = r["encoder"]      # the selected model stays bold; the other models of this encoder are dimmed
    return fig_parallel_coords(enc, visible or [], r["model"]), fig_performance(enc, visible or [], r["model"])


@app.callback(Output("cm-sel", "data"), Output("cm", "clickData"),
              Input("cm", "clickData"), Input("cm-clear", "n_clicks"), State("cm-sel", "data"),
              prevent_initial_call=True)
def on_cm_click(click, _clear, current):
    """Click a cell to highlight that group, click it again (or Clear) to reset. clickData is reset to None
    so a second click on the same cell fires again."""
    if ctx.triggered_id == "cm-clear" or not click:
        return None, None
    pt = click["points"][0]
    code = CM_CELLS[(int(pt["y"] == "Recurred"), int(pt["x"] == "Recurred"))]
    return (None if code == current else code), None


def selection_status(sel, n, stage):
    noun, desc = CM_TEXT[sel]
    if n == 1:
        desc = desc.replace("were", "was")
    where = "all stages" if stage == "All" else f"Stage {stage}"
    return f"Highlighting {n} {noun}{'' if n == 1 else 's'} ({where}) — patient{'' if n == 1 else 's'} who {desc}"


@app.callback(Output("cm", "figure"), Output("beeswarm", "figure"), Output("km", "figure"),
              Output("cm-status", "children"), Output("cm-clear", "className"),
              Input("sel-model", "data"), Input("thr", "data"), Input("stage-filter", "value"),
              Input("cm-sel", "data"))
def on_patient_views(model_id, thr, stage, sel):
    if not model_id:
        return blank_fig(), blank_fig(), blank_fig(), None, "cm-clear"
    df = patient_table(model_id, thr)
    staged = df if stage == "All" else df[df["stage"] == stage]
    if not sel:
        return fig_confusion(staged), fig_beeswarm(df), fig_km(df), None, "cm-clear"
    group = staged[staged["outcome"] == sel]      # same stage filter as the confusion matrix
    return (fig_confusion(staged, sel), fig_beeswarm(df, group), fig_km(df),   # KM always High vs Low risk
            selection_status(sel, len(group), stage), "cm-clear on")


_PATCH_FOLDERS: dict[str, Path] = {}


def _patch_folder(model_id: str) -> Path | None:
    """'UNIv2_model_A' -> PATCH_DIR/'UNIv2_model A' (names compared without spaces/underscores/case).
    Re-scans the folder when a model is missing, so newly downloaded folders work without a restart."""
    key = _norm(model_id)
    if key not in _PATCH_FOLDERS and PATCH_DIR.exists():
        _PATCH_FOLDERS.update({_norm(d.name): d for d in PATCH_DIR.iterdir() if d.is_dir()})
    return _PATCH_FOLDERS.get(key)


def _patch_images(pid: str, model_id: str, k: int = 2) -> list[str]:
    """File names of this patient's top-k attention patches for this model (rank order), only those that exist."""
    d = _patch_folder(model_id)
    if d is None:
        return []
    return [f for f in (f"{pid}_top{i}_patch.png" for i in range(1, k + 1)) if (d / f).is_file()]


@app.server.route("/patch/<model_id>/<path:fname>")
def serve_patch(model_id, fname):
    from flask import abort, send_from_directory
    d = _patch_folder(model_id)
    if d is None:
        abort(404)
    return send_from_directory(d, fname, max_age=86400)      # browser caches each patch for a day


@app.callback(Output("km-wrap", "style"), Output("preview", "style"), Output("preview", "children"),
              Input("beeswarm", "hoverData"), State("sel-model", "data"), State("thr", "data"))
def on_hover(hover, model_id, thr):
    if not model_id or not hover or "customdata" not in hover["points"][0]:
        return {}, {"display": "none"}, None
    pid = hover["points"][0]["customdata"][0]
    r = patient_table(model_id, thr).set_index("patient_id").loc[pid]
    imgs = _patch_images(pid, model_id)
    if imgs:
        patches = html.Div([html.Figure([html.Img(src=f"/patch/{model_id}/{f}", alt=f"{pid} top-{i + 1} attention patch"),
                                         html.Figcaption([f"#{i + 1} attention · {model_row(model_id)['encoder']} ",
                                                         model_chip(model_row(model_id)["model"])])])
                            for i, f in enumerate(imgs)], className="patches")
    else:
        why = ("Patches not downloaded: put top_2_patches in data/" if not PATCH_DIR.exists() else
               "No patch folder for this model" if _patch_folder(model_id) is None else "No patch for this patient")
        patches = html.Div([html.Div(f"#1 · {why}", className="ph"), html.Div(f"#2 · {why}", className="ph")],
                           className="patches")
    facts = [("Stage", r["substage"]), ("Predicted risk", f"{r['rec_prob']:.2f}"),
             ("Recurred", "Yes" if r["true_label"] == 1 else "No"), ("Outcome", r["outcome"]),
             ("RFS", f"{r['RFS']:.1f} yrs"), ("Age / sex", f"{fmt(r['age'], '{:.0f}')} / {r['sex']}"),
             ("Slides / patches", f"{fmt(r['n_slides'], '{:.0f}')} / {fmt(r['n_patches'], '{:.0f}')}")]
    return {}, {"display": "flex"}, [
        html.Div([html.Span(pid, className="pid"), html.Span(r["outcome"], className=f"tag t-{r['outcome']}"),
                  model_chip(model_row(model_id)["model"])],
                 className="pv-head"),
        html.A("Open OME-TIFF Interface 2",
               href=f"http://127.0.0.1:8051/?patient_id={pid}&model={model_id}"
                    f"&slide_id={customer_slide(pid, model_id)}",
               target="_blank", className="open-interface2"),
        patches, html.Dl([x for k, v in facts for x in (html.Dt(k), html.Dd(v))], className="facts")]


if __name__ == "__main__":
    print(f"Loaded {len(MODELS)} models across {len(ENCODERS)} encoder(s): {', '.join(ENCODERS)}")
    app.run(debug=True, port=PORT, dev_tools_ui=False)   # hot reload on, debug footer hidden