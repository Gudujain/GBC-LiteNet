"""Streamlit research studio with a checkpoint-free default mode."""
from io import BytesIO
import os
from pathlib import Path
from urllib.parse import urlparse

import streamlit as st

from .release import EXPERIMENTS, load_release

DISCLAIMER = "Research prototype. Not clinically validated. Not intended for diagnosis, screening or treatment decisions."
PAGES = ("Overview", "Dataset and Audit", "Methodology and Leakage Control", "Experiments and Model Comparison",
         "Results and Error Analysis", "Research Demo and Limitations")
DATASET = "https://www.kaggle.com/datasets/compbiomedai/gallbladder-cancer-gbc-image-dataset"
SCHEMA = ("Background", "Mass", "Wall Thickening", "Liver Infiltration", "Metastasis", "Ascites", "Nodes",
          "Gallstone", "Normal GB")


def setting(name, default=""):
    if name in os.environ:
        return os.environ[name]
    try:
        return st.secrets.get(name, default)
    except (FileNotFoundError, KeyError):
        return default


@st.cache_resource(show_spinner=False)
def release(root, pin):
    return load_release(root, pin)


def overview(results):
    st.write("GBC-LiteNet studies whether CT slice features can predict candidate-patient annotation groups.")
    for column, (label, number) in zip(st.columns(3), (
        ("Indexed CT slices", "10,002"), ("Candidate patient IDs", 243), ("Conservative leakage groups", 142)
    )):
        column.metric(label, number)
    st.subheader("From slice classification to patient bags")
    st.write("Original v2 combines fixed Sobel and Laplacian edges, strip convolutions and self-attention. "
             "The MIL design encodes slices and pools their features into one prediction per candidate patient.")
    st.code("CT slices → audited candidate bags → linked-group folds → inner selection → outer predictions", language=None)
    complete = {name: row for name, row in (results or {}).get("experiments", {}).items()
                if row["coverage"] == "complete_oof"}
    if complete:
        st.subheader("Approved complete out-of-fold results")
        for column, key, title in zip(st.columns(3), ("accuracy", "roc_auc", "balanced_accuracy"),
                                      ("Accuracy", "ROC-AUC", "Balanced accuracy")):
            variant = max(complete, key=lambda name: complete[name]["pooled"][key])
            column.metric(f"{title} · {variant}", f"{complete[variant]['pooled'][key]:.3f}")
        st.caption("Highest observed values among approved complete experiments. Uncertainty and model comparisons appear in Results.")
    else:
        st.info("Performance remains locked until a verified aggregate evaluation is approved for release.")


def audit_page():
    st.write("10,002 images and annotations matched with zero indexing issues. The original Train and Test "
             "folders share 226 of 243 candidate patient IDs.")
    st.table([{"Raw Normal GB bit": "Absent", "Candidate patients": 143, "Slices": 7234},
              {"Raw Normal GB bit": "Present", "Candidate patients": 100, "Slices": 2768}])
    with st.expander("Official annotation schema"):
        st.table([{"Position": i, "Field": field} for i, field in enumerate(SCHEMA)])
    st.subheader("Duplicate screening")
    st.write("28 cross-candidate exact duplicate groups and 1,681 potential near relationships inform "
             "a conservative leakage-control grouping of 142 components, including four mixed-annotation "
             "components. Potential links are leakage constraints and have no confirmed clinical identity interpretation.")
    st.bar_chart({"Normal GB annotation absent": [143], "Normal GB annotation present": [100]})
    st.caption("Candidate-level annotation distribution")
    st.write("Metadata reports 251 patients. Filenames yield 243 candidate IDs. Their relationship is unresolved. "
             "Filename identities and clinical diagnoses lack independent confirmation.")
    st.caption("Dataset attribution: CompBioMedAI Gallbladder Cancer Image Dataset Â· CC BY-NC-SA 4.0.")
    st.link_button("Dataset and attribution", DATASET)


def methodology():
    st.write("Conservative connected components keep related candidate IDs together across every inner and outer partition. "
             "Linkage groups control leakage while preserving patient IDs and allowing mixed annotation labels.")
    st.code("CT slices â†’ frozen encoder â†’ candidate-patient bag â†’ mean or gated attention â†’ annotation-group score",
            language=None)
    st.write("The fixed-seed protocol attempts 5 outer Ã— 4 inner grouped folds. A 3 Ã— 2 design is considered only "
             "if the primary protocol fails class coverage. Reviewed linked components stay indivisible. "
             "Training requires approved evidence and frozen, fingerprinted assignments.")
    st.write("Frozen ImageNet MobileNetV3-Small features feed the primary MIL variants. A planned shortcut baseline "
             "uses image intensity, border and slice-count features. The primary image-only task excludes masks and IDs.")
    st.code("Outer test (component-disjoint) | Development → inner train / validation × 4", language=None)
    st.write("Mean pooling averages valid slice features. Gated attention learns weights over valid slices. "
             "Padding is masked before pooling.")
    st.write("Inner folds select checkpoints and operating rules. Outer folds produce held-out candidate-patient scores. "
             "Exploratory uncertainty resamples linked components and conditions on the observed out-of-fold predictions.")


def experiments(results):
    available = results["experiments"] if results else {}
    st.table([{"Experiment": name, "Design": text,
               "Status": ("Approved for public release" if available[name]["coverage"] == "complete_oof"
                          else "Incomplete Â· available folds approved") if name in available else "Awaiting authorized results"}
              for name, text in EXPERIMENTS.items()])
    st.subheader("Architecture and engineering")
    st.code("src/gbc_litenet → audit + cohort → encoders + MIL → experiment runner → aggregate export → release gate → Streamlit",
            language=None)
    st.write("The pipeline binds the audit, linked groups, training configuration and checkpoint hashes. "
             "Completed folds and inner fits can be resumed. Local synthetic tests exercise training, "
             "evaluation, privacy, and the locked inference mode.")


def results_page(results):
    if not results or not results["experiments"]:
        st.info("No approved evaluation is available. Charts unlock after authorized training and release validation.")
        return
    options = results["experiments"]
    st.table([{"Experiment": name, "Completed folds": len(row["folds"]), "Coverage": row["coverage"],
               "Pooled AUROC": row["pooled"]["roc_auc"], "Mean fold AUROC": row["mean_auc"],
               "Fold AUROC SD": row["sd_auc"]} for name, row in options.items()])
    name = st.selectbox("Experiment", list(options))
    row = options[name]
    complete = {model: entry for model, entry in options.items() if entry["coverage"] == "complete_oof"}
    metric = st.radio("Comparison metric", ("accuracy", "roc_auc", "balanced_accuracy", "f1", "macro_f1",
                                            "mcc", "brier_score", "average_precision", "sensitivity", "specificity"),
                      horizontal=True)
    comparable = {model: entry["pooled"][metric] for model, entry in complete.items() if metric in entry["pooled"]}
    if comparable:
        st.bar_chart({"Experiment": list(comparable), "Value": list(comparable.values())}, x="Experiment", y="Value")
        winner = (min if metric == "brier_score" else max)(comparable, key=comparable.get)
        st.caption(f"Best observed {metric}: {winner} ({comparable[winner]:.3f}). Complete approved experiments only.")
    else:
        st.info("No complete approved runs report this metric yet.")
    st.caption("Positive group: Normal GB bit absent. Negative group: Normal GB bit present.")
    st.table({key: [value] for key, value in row["pooled"].items() if key != "confusion_matrix"})
    tn, fp = row["pooled"]["confusion_matrix"][0]
    fn, tp = row["pooled"]["confusion_matrix"][1]
    st.subheader("Confusion matrix")
    st.table([{"Actual": "Negative", "Predicted negative": tn, "Predicted positive": fp},
              {"Actual": "Positive", "Predicted negative": fn, "Predicted positive": tp}])
    roc, pr, calibration = st.tabs(["ROC", "Precisionâ€“recall", "Calibration"])
    with roc:
        st.line_chart(row["roc"], x="fpr", y="tpr")
    with pr:
        st.line_chart(row["pr"], x="recall", y="precision")
    with calibration:
        if row["calibration"]:
            st.scatter_chart({key: [point[key] for point in row["calibration"]]
                              for key in ("mean_probability", "positive_fraction")},
                             x="mean_probability", y="positive_fraction")
    if row["error_bands"]:
        st.write("Aggregate error counts")
        st.table([{"Distance from operating threshold": label, "Errors": row["error_bands"][key]}
                  for key, label in (("within_0.10_of_threshold", "Under 0.10"),
                                     ("at_least_0.10_from_threshold", "0.10 or more"))
                  if key in row["error_bands"]])
    with st.expander("Fold metrics and exploratory intervals"):
        if row["undefined_bootstrap"]:
            st.caption(f"{row['undefined_bootstrap']} component bootstrap replicates lacked both groups.")
        st.table([{"Fold": fold, **{key: value for key, value in values.items() if key != "confusion_matrix"}}
                  for fold, values in sorted(row["folds"].items())])
        if row["intervals"]:
            st.table([{"Metric": key, "Lower 95%": pair[0], "Upper 95%": pair[1]}
                      for key, pair in row["intervals"].items()])
        for (left, right), intervals in results["comparisons"].items():
            if name in (left, right):
                st.write(f"{right} minus {left} Â· paired exploratory estimates")
                st.table([{"Metric": metric, "Difference": points[0], "Lower 95%": points[1],
                           "Upper 95%": points[2]} for metric, points in intervals.items()])
    if name in results["efficiency"]:
        item = results["efficiency"][name]
        with st.expander("Measured CPU efficiency"):
            st.write(f"{item['parameters']:,} parameters Â· {item['state_bytes'] / 1048576:.2f} MiB model state")
            st.table([{"Input": label, **item[key]} for key, label in
                      (("single_slice", "Single slice"), ("complete_patient", "Complete bag"))])
            st.caption("Timing uses benchmark inputs and depends on the host and bag size.")


def demo(lab):
    st.write("Intended use is research on annotation-group prediction. Internal evaluation does not establish clinical "
             "performance, external generalization or lesion localization. Acquisition shortcuts may influence predictions.")
    if lab is None:
        st.info("Live inference is locked until a validated deployment model and explicitly cleared demo samples are available.")
    else:
        model, samples = lab
        index = st.selectbox("Cleared demonstration bag", range(len(samples)), format_func=lambda i: f"Sample {i + 1}")
        selected = st.selectbox("Slice", range(len(samples[index])), format_func=lambda i: f"Slice {i + 1}")
        st.image(samples[index][selected], width=320)
        if st.button("Run annotation-group demonstration"):
            from ..m3.explainability import attention_figure, rank_slices, slice_figure
            images = model.prepare(BytesIO(data) for data in samples[index])
            result = model.predict_tensor(images)
            st.metric("Normal GB absent score", f"{result['probability']:.3f}")
            st.pyplot(slice_figure(model, images, selected))
            if model.head is not None and model.head.pooling == "gated_attention":
                st.pyplot(attention_figure(model, images))
            st.table(rank_slices(model, images)[:10])
            st.caption("Attention and Grad-CAM describe model behavior. Lesion localization is unvalidated.")
    st.write("Conservative grouping can join unrelated candidates, reduce independent sample size and produce mixed "
             "annotation components. Compare against the shortcut baseline before interpreting image features.")
    st.write("Future work includes independent identity and diagnosis verification, external evaluation, and acquisition-stratified checks.")
    repo = setting("GBC_REPOSITORY_URL")
    if isinstance(repo, str) and urlparse(repo).scheme == "https" and urlparse(repo).netloc:
        st.link_button("Reproducibility documentation and repository", repo)


def main():
    st.set_page_config(page_title="GBC-LiteNet Research Studio", layout="wide")
    default = Path(__file__).resolve().parents[3] / "public_artifacts"
    results, lab, issues = release(setting("GBC_RELEASE_ROOT", str(default)), setting("GBC_RELEASE_SHA256"))
    mode = "Research demonstration" if lab else "Approved results" if results and results["experiments"] else "Methodology"
    st.sidebar.title("Research Studio")
    st.sidebar.caption(f"Mode Â· {mode}")
    page = st.sidebar.radio("Pages", PAGES)
    st.caption(f"GBC-LiteNet Research Studio Â· {mode} mode")
    st.title(page)
    st.warning(DISCLAIMER)
    for issue in issues:
        st.info(issue)
    actions = (lambda: overview(results), audit_page, methodology, lambda: experiments(results),
               lambda: results_page(results), lambda: demo(lab))
    actions[PAGES.index(page)]()
