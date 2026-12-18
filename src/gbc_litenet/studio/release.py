"""Validate administrator-pinned releases and project only public fields."""
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from pickle import UnpicklingError
import re

from PIL import Image

EXPERIMENTS = {
    "shortcut": "Intensity, border and slice-count logistic baseline",
    "E00": "Original v2 slice classifier with patient mean probability",
    "E01": "MobileNetV3-Small, mean pooling and logistic regression",
    "E02": "MobileNetV3-Small, projected mean pooling and neural head",
    "E03": "MobileNetV3-Small, gated attention MIL",
    "E04": "Fold-specific v2 encoder, projected mean pooling and neural head",
    "E05": "Fold-specific v2 encoder, gated attention MIL",
}
METRICS = ("roc_auc", "average_precision", "accuracy", "balanced_accuracy", "sensitivity",
           "specificity", "precision", "f1", "mcc", "brier_score")
PRIVATE_KEYS = {"patient", "patient_id", "patient_ids", "patients_private", "predictions",
                "private_errors", "record_indices", "records", "image_path", "raw_images", "slices_private"}
AUDIT = "2776793db5a0f164793ea0d6d8b37798eabdeef38772fb08f54a22f254287883"
ARCHIVE = "488395d77a9c9d44309a4b0da9ccaa0a17c88cf9e31e3e9c68ee321c3b10789a"
DIGEST = re.compile(r"[a-f0-9]{64}")


def _check_keys(value):
    if isinstance(value, dict):
        for key, child in value.items():
            normalized = key.lower().replace("-", "_")
            if normalized in PRIVATE_KEYS or normalized.endswith("_private") or normalized.startswith("private_"):
                raise ValueError("Private fields in public artifact")
            _check_keys(child)
    elif isinstance(value, list):
        for child in value:
            _check_keys(child)


def _document(data):
    value = json.loads(data)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    _check_keys(value)
    return value


def _number(value, low=0, high=1):
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError("Invalid public metric")
    return value


def _count(value):
    if type(value) is not int:
        raise ValueError("Invalid count")
    return _number(value, 0, 10**9)


def _metrics(row, threshold):
    matrix = row["confusion_matrix"]
    if not isinstance(matrix, list) or len(matrix) != 2 or any(not isinstance(r, list) or len(r) != 2 for r in matrix):
        raise ValueError("Invalid confusion matrix")
    matrix = [[_count(item) for item in line] for line in matrix]
    patients = _count(row["patients"])
    if patients < 1 or sum(map(sum, matrix)) != patients or row["threshold"] != threshold:
        raise ValueError("Inconsistent patient metrics")
    optional = {"macro_f1": _number(row["macro_f1"])} if "macro_f1" in row else {}
    metrics = {**optional, **{key: _number(row[key], -1 if key == "mcc" else 0) for key in METRICS}}
    (tn, fp), (fn, tp) = matrix
    if not (tn + fp and tp + fn):
        raise ValueError("Both annotation groups must be represented")
    sensitivity, specificity = tp / (tp + fn), tn / (tn + fp)
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    calculated = {
        "accuracy": (tn + tp) / patients, "sensitivity": sensitivity, "specificity": specificity,
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "precision": tp / (tp + fp) if tp + fp else 0,
        "f1": 2 * tp / (2 * tp + fp + fn),
        "macro_f1": tp / (2 * tp + fp + fn) + tn / (2 * tn + fp + fn),
        "mcc": (tp * tn - fp * fn) / denominator if denominator else 0,
    }
    if any(not math.isclose(metrics[key], calculated[key], rel_tol=1e-6, abs_tol=1e-8)
           for key in calculated.keys() & metrics.keys()):
        raise ValueError("Confusion matrix disagrees with reported metrics")
    return {**metrics, "patients": patients, "confusion_matrix": matrix, "threshold": row["threshold"]}


def _curve(row, x, y):
    if not 1 <= len(row[x]) == len(row[y]) <= 100_000:
        raise ValueError("Invalid curve dimensions")
    return {key: [_number(item) for item in row[key]] for key in (x, y)}


def _efficiency(row):
    if row.get("status") != "measured":
        return None
    if row["device"] != "cpu":
        raise ValueError("Unsupported benchmark device")
    result = {key: _count(row[key]) for key in ("parameters", "state_bytes", "checkpoint_file_bytes")}
    for key in ("single_slice", "complete_patient"):
        item = row[key]
        result[key] = {"slices": _count(item["slices"]),
                       **{name: _number(item[name], 0, 10**9) for name in ("median_ms", "p95_ms")}}
        if result[key]["slices"] < 1 or result[key]["median_ms"] > result[key]["p95_ms"]:
            raise ValueError("Inconsistent latency benchmark")
    if result["single_slice"]["slices"] != 1:
        raise ValueError("Invalid single-slice benchmark")
    return result


def _cluster_intervals(row):
    if row.get("method") != "linked-component percentile bootstrap":
        return {}
    if row["level"] != 0.95 or row["exploratory"] is not True:
        raise ValueError("Invalid clustered interval metadata")
    intervals = {}
    for key, bounds in row["intervals"].items():
        if bounds is None or key not in (*METRICS, "macro_f1"):
            continue
        lower, upper = [_number(bound, -1 if key == "mcc" else 0) for bound in bounds]
        if lower > upper:
            raise ValueError("Inverted clustered confidence interval")
        intervals[key] = [lower, upper]
    return intervals


def parse_results(data, provenance):
    source = _document(data)
    if (source["schema_version"] != 1 or source["threshold"] != "inner_validation"
            or source.get("provenance") != provenance or source["split_sha256"] != provenance["split_sha256"]):
        raise ValueError("Unsupported evaluation report")
    expected = _count(source["expected_outer_folds"])
    if expected not in (3, 5):
        raise ValueError("Unsupported outer-fold count")
    experiments, efficiency, comparisons = {}, {}, {}
    fold_cohorts = {}
    for name, row in source["experiments"].items():
        if name not in EXPERIMENTS:
            raise ValueError("Unknown experiment")
        folds = {}
        for key, fold in row["fold_metrics"].items():
            if not key.isascii() or not key.isdecimal() or not 1 <= int(key) <= expected or str(int(key)) != key:
                raise ValueError("Invalid fold number")
            folds[int(key)] = _metrics(fold, source["threshold"])
        coverage = "complete_oof" if len(folds) == expected else "partial_outer_folds"
        pooled = _metrics(row["pooled"], source["threshold"])
        if not folds or coverage != row["coverage"] or pooled["patients"] != sum(f["patients"] for f in folds.values()):
            raise ValueError("Inconsistent fold coverage")
        if any(pooled["confusion_matrix"][i][j] != sum(f["confusion_matrix"][i][j] for f in folds.values())
               for i in range(2) for j in range(2)):
            raise ValueError("Pooled and fold confusion matrices differ")
        if coverage == "complete_oof" and [sum(line) for line in pooled["confusion_matrix"]] != [100, 143]:
            raise ValueError("Complete OOF does not cover the pinned cohort")
        for fold_id, metrics in folds.items():
            counts = [sum(line) for line in metrics["confusion_matrix"]]
            if fold_id in fold_cohorts and fold_cohorts[fold_id] != counts:
                raise ValueError("Annotation-group counts differ across experiments")
            fold_cohorts[fold_id] = counts
        auc = row["fold_summary"]["roc_auc"]
        curves = row["curves"]
        experiments[name] = {
            "coverage": coverage, "folds": folds, "pooled": pooled,
            "intervals": _cluster_intervals(row.get("bootstrap", {})),
            "undefined_bootstrap": _count(row.get("bootstrap", {}).get("undefined_replicates", 0)),
            "error_bands": {key: _count(value) for key, value in
                            row.get("error_summary", {}).get("error_confidence_bands", {}).items()
                            if key in {"within_0.10_of_threshold", "at_least_0.10_from_threshold"}},
            "mean_auc": _number(auc["mean"]),
            "sd_auc": _number(auc["sample_sd"], 0, 2) if auc["sample_sd"] is not None else None,
            "roc": _curve(curves["roc"], "fpr", "tpr"),
            "pr": _curve(curves["precision_recall"], "recall", "precision"),
            "calibration": [{"mean_probability": _number(item["mean_probability"]),
                             "positive_fraction": _number(item["positive_fraction"]),
                             "patients": _count(item["patients"])} for item in curves["calibration"]],
        }
        benchmark = _efficiency(source.get("efficiency", {}).get(name, {}))
        if benchmark:
            efficiency[name] = benchmark
    for name, row in source.get("paired_comparisons", {}).items():
        left, right = name.split("_vs_")
        if left not in experiments or right not in experiments or left == right:
            raise ValueError("Invalid paired comparison")
        if row.get("status") == "incompatible_fold_coverage":
            continue
        if experiments[left]["folds"].keys() != experiments[right]["folds"].keys():
            raise ValueError("Paired experiments have incompatible coverage")
        if row["direction"] != "right_minus_left" or row["level"] != 0.95 or row["exploratory"] is not True:
            raise ValueError("Unexpected paired interval definition")
        intervals = {}
        for metric, pair in row["intervals"].items():
            if pair is None:
                continue
            if metric not in (*METRICS, "macro_f1"):
                raise ValueError("Unexpected comparison metric")
            low, high = pair
            limit = 2 if metric == "mcc" else 1
            low, high = _number(low, -limit, limit), _number(high, -limit, limit)
            if low > high:
                raise ValueError("Inverted confidence interval")
            intervals[metric] = (_number(row["point_differences"][metric], -limit, limit), low, high)
        comparisons[(left, right)] = intervals
    return {"experiments": experiments, "efficiency": efficiency, "comparisons": comparisons,
            "split_sha256": source["split_sha256"], "expected_folds": expected}


def _path(root, relative):
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Unsafe artifact path")
    result = (root / path).resolve()
    if not result.is_relative_to(root.resolve()):
        raise ValueError("Artifact outside release directory")
    return result


def _verified_file(root, reference, limit):
    path = _path(root, reference["path"])
    if path.stat().st_size > limit:
        raise ValueError("Artifact exceeds release size limit")
    data = path.read_bytes()
    if len(data) > limit or sha256(data).hexdigest() != reference["sha256"]:
        raise ValueError("Artifact digest mismatch")
    return data


def load_release(root, pin=None):
    """Return only views approved by a digest supplied outside the release directory."""
    root = Path(root)
    results, approved_lab, issues = None, None, []
    if not pin:
        return results, approved_lab, issues
    try:
        if not DIGEST.fullmatch(pin):
            raise ValueError("Invalid release pin")
        manifest = _document(_verified_file(root, {"path": "release.json", "sha256": pin}, 200_000))
        if (manifest["schema_version"] != 1 or type(manifest["schema_version"]) is not int
                or manifest["approval"] != "public_research_release"
                or manifest["data_origin"] != "verified_real_cohort"
                or manifest["provenance"]["audit_sha256"] != AUDIT
                or manifest["provenance"]["archive_sha256"] != ARCHIVE
                or not DIGEST.fullmatch(manifest["provenance"]["split_sha256"])):
            raise ValueError("Unapproved or synthetic data")
    except (OSError, ValueError, TypeError, KeyError):
        return None, None, ["Public release unavailable or failed validation."]
    if "evaluation" in manifest:
        try:
            results = parse_results(_verified_file(root, manifest["evaluation"], 12_000_000), manifest["provenance"])
        except (OSError, KeyError, ValueError, TypeError, AttributeError, OverflowError):
            issues.append("Evaluation artifacts failed validation.")
    if "lab" in manifest:
        try:
            lab = manifest["lab"]
            if (lab["rights"] != "approved_deidentified_public_samples_and_weights"
                    or lab["approval"] != "public_annotation_group_demo"
                    or lab["provenance"] != manifest["provenance"]):
                raise ValueError("Unapproved samples")
            samples = []
            if not 1 <= len(lab["samples"]) <= 20:
                raise ValueError("Invalid sample collection")
            for sample in lab["samples"]:
                if not 1 <= len(sample) <= 64:
                    raise ValueError("Invalid sample slice count")
                slices = []
                for reference in sample:
                    data = _verified_file(root, reference, 4_000_000)
                    with Image.open(BytesIO(data)) as image:
                        if image.format != "PNG" or max(image.size) > 2048 or image.n_frames != 1:
                            raise ValueError("Unsupported approved image")
                        # Re-encode pixels without metadata for all downstream consumers.
                        buffer = BytesIO()
                        clean = Image.frombytes("L", image.size, image.convert("L").tobytes())
                        clean.save(buffer, format="PNG")
                        slices.append(buffer.getvalue())
                samples.append(tuple(slices))
            model_path = _path(root, lab["model_directory"])
            if any(not (model_path / name).resolve().is_relative_to(root.resolve())
                   for name in ("model.json", "model.pt")):
                raise ValueError("Model bundle leaves approved release")
            from ..m3.inference import load_deployment_bundle
            model = load_deployment_bundle(model_path, lab["model_manifest_sha256"])
            approved_lab = (model, tuple(samples))
        except (OSError, ValueError, TypeError, KeyError, RuntimeError, ImportError, AttributeError, OverflowError, Image.DecompressionBombError, EOFError, UnpicklingError):
            issues.append("Live inference is unavailable because the approved bundle, samples, or runtime failed validation.")
    return results, approved_lab, issues
