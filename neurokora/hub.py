"""
NeuroCUDA Model Hub — registry of spiking models with their historical records (not validated benchmarks).

The per-model fields `hardware_validated`, `status` and any accuracy, sparsity or energy figures are historical metadata carried over
from earlier records. They are not validation results, and no model card or weight file is part of this repository.

Usage:
    import neurokora as nc

    # List available models
    print(nc.hub.list())

    # Load a pre-converted SNN
    snn, info = nc.hub.load("neurocuda/cnn-nmnist-snn")
    snn.eval()
    output = snn(event_camera_data)  # Binary spikes

    # Search models
    models = nc.hub.search("vision")

    # Get model info without downloading
    info = nc.hub.info("neurocuda/resnet18-cifar10-snn")
"""

import os
import json
import torch
import torch.nn as nn

# ===========================================================================
# Model Registry
# ===========================================================================

MODEL_REGISTRY = {
    # =========================================================================
    # VISION — Event Camera (Neuromorphic Vision Sensors)
    # =========================================================================
    "neurocuda/cnn-nmnist-snn": {
        "task": "event-camera-vision",
        "category": "vision",
        "dataset": "N-MNIST",
        "architecture": "3-layer CNN (2 input channels, 34×34)",
        "training": "ANN → CS-QCFS → IF + BPTT FT (conversion)",
        "ann_accuracy": 99.70,
        "snn_accuracy": 99.88,
        "snn_accuracy_std": 0.02,
        "gap": -0.18,
        "sparsity": 91.7,
        "sparsity_std": 0.5,
        "params": 147466,
        "size_kb": 576,
        "num_seeds": 3,
        "t": 16,
        "hardware_validated": "none (historical record lists: GPU, CPU, Loihi 2 simulator)",
        "validation_status": "not validated (historical catalogue entry)",
        "nir_exportable": True,
        "status": "production",
        "tags": ["vision", "event-camera", "n-mnist", "classification", "robotics", "flagship"],
        "description": "Event-camera object classification SNN. Recorded figures are historical (2,000-image subset, "
                       "test-selected) and are not validated benchmarks.",
    },
    "neurocuda/robotics-perception-snn": {
        "task": "robotics-perception",
        "category": "vision",
        "dataset": "N-MNIST (event camera)",
        "architecture": "3-layer CNN (2 input channels, 34×34), 5D-native",
        "training": "ANN → CS-QCFS → IF + BPTT FT (conversion, 5 epochs, 20K data)",
        "ann_accuracy": 99.70,
        "snn_accuracy": 99.95,
        "gap": -0.25,
        "sparsity": 92.06,
        "energy_per_inference_uj": 13.02,
        "energy_vs_ann_pct": 49,
        "params": 147466,
        "size_kb": 576,
        "t": 16,
        "hardware_validated": "none (historical record lists: GPU, CPU, Loihi 2 simulator, NIR-exported)",
        "validation_status": "not validated (historical catalogue entry)",
        "nir_exportable": True,
        "status": "production",
        "tags": ["vision", "robotics", "event-camera", "n-mnist", "perception", "energy"],
        "description": 'Event-camera perception pipeline (event camera to SNN) on N-MNIST. Recorded figures are historical records, not validated benchmarks. NIR export is experimental; no deployment to Loihi 2, SpiNNaker or an FPGA has been validated.',
    },
    # =========================================================================
    # VISION — Standard Image Classification
    # =========================================================================
    "neurocuda/resnet18-cifar10-snn": {
        "task": "image-classification",
        "category": "vision",
        "dataset": "CIFAR-10",
        "architecture": "ResNet-18 (CIFAR variant, 8 residual blocks, skip connections)",
        "training": "ANN → QCFS → IF (direct conversion, no fine-tune). T=32.",
        "ann_accuracy": 95.56,
        "ann_accuracy_std": 0.11,
        "snn_accuracy": 94.61,
        "snn_accuracy_std": 0.14,
        "gap": 0.95,
        "sparsity": 93.7,
        "params": 11173962,
        "size_mb": 42.6,
        "num_seeds": 3,
        "t": 32,
        "hardware_validated": "none (historical record lists: GPU, CPU, Loihi 2 simulator)",
        "validation_status": "not validated (historical catalogue entry)",
        "nir_exportable": True,
        "status": "production",
        "tags": ["vision", "cifar-10", "resnet", "classification", "deep", "residual"],
        "description": 'Residual SNN for CIFAR-10 using direct QCFS to IF replacement without fine-tuning. Recorded figures are historical records, not validated benchmarks. Skip connections are handled by a topological sort in the NIR executor.',
    },
    "neurocuda/strongcnn-cifar10-snn": {
        "task": "image-classification",
        "category": "vision",
        "dataset": "CIFAR-10",
        "architecture": "StrongCNN (7-layer, BatchNorm, wider channels)",
        "training": "ANN → QCFS → IF + BPTT FT (conversion + fine-tune)",
        "ann_accuracy": 80.4,
        "snn_accuracy": 74.3,
        "gap": 6.0,
        "params": 4800000,
        "size_mb": 18.3,
        "num_seeds": 1,
        "t": 16,
        "hardware_validated": "none (historical record lists: GPU, CPU)",
        "validation_status": "not validated (historical catalogue entry)",
        "nir_exportable": True,
        "status": "beta",
        "tags": ["vision", "cifar-10", "strongcnn", "classification", "medium"],
        "description": '7-layer CNN SNN for CIFAR-10, converted with fine-tuning. Recorded figures are historical single-seed records, not validated benchmarks. Useful for studying conversion in medium-depth networks.',
        "note": "Single seed result. Multi-seed verification pending.",
    },
    "neurocuda/mlp-mnist-snn": {
        "task": "digit-classification",
        "category": "vision",
        "dataset": "MNIST",
        "architecture": "3-layer MLP (784→256→256→10)",
        "training": "ANN → QCFS → IF (direct conversion, no FT)",
        "ann_accuracy": 97.8,
        "snn_accuracy": 97.4,
        "gap": 0.4,
        "params": 269322,
        "size_kb": 1052,
        "t": 16,
        "hardware_validated": "none (historical record lists: GPU, CPU)",
        "validation_status": "not validated (historical catalogue entry)",
        "nir_exportable": True,
        "status": "production",
        "tags": ["vision", "digit", "mnist", "classification", "quickstart", "beginner"],
        "description": 'Simple MLP SNN for MNIST digit classification, an introductory example of the conversion pipeline. Recorded figures are historical records, not validated benchmarks.',
    },
    # =========================================================================
    # CONTROL — Reinforcement Learning
    # =========================================================================
    "neurocuda/dqn-cartpole-snn": {
        "task": "reinforcement-learning",
        "category": "control",
        "dataset": "CartPole-v1",
        "architecture": "3-layer MLP DQN (4→128→128→2) with LIF neurons",
        "training": "ANN weight transfer + BPTT FT (conversion, surrogate gradient)",
        "ann_solved": "100% (early-stop at Train100≥195)",
        "snn_solved_best": "100%",
        "snn_solved_mean": 19.0,
        "snn_solved_std": 26.0,
        "sparsity": 74.5,
        "sparsity_std": 2.1,
        "params": 17922,
        "size_kb": 70,
        "num_seeds": 7,
        "t": 16,
        "hardware_validated": "none (historical record lists: GPU, CPU)",
        "validation_status": "not validated (historical catalogue entry)",
        "nir_exportable": False,
        "status": "beta",
        "tags": ["control", "reinforcement-learning", "cartpole", "dqn", "rl", "conversion"],
        "description": 'DQN policy network converted to a LIF SNN for CartPole control. Recorded outcomes are historical, stochastic (seed-dependent) records, not validated benchmarks.',
        "note": 'Stochastic historical record. See neurocuda/lif-dqn-cartpole-snn for the directly trained variant.',
    },
    "neurocuda/lif-dqn-cartpole-snn": {
        "task": "reinforcement-learning",
        "category": "control",
        "dataset": "CartPole-v1",
        "architecture": "3-layer MLP DQN (4→128→128→2) with LIF neurons",
        "training": "Direct LIF SNN training from scratch (BPTT + surrogate gradient)",
        "snn_solved": "100% (solved at ~350 episodes)",
        "sparsity": 68.5,
        "params": 17922,
        "size_kb": 70,
        "t": 16,
        "hardware_validated": "none (historical record lists: GPU, CPU)",
        "validation_status": "not validated (historical catalogue entry)",
        "nir_exportable": False,
        "status": "production",
        "tags": ["control", "reinforcement-learning", "cartpole", "dqn", "rl", "direct-training"],
        "description": 'LIF SNN DQN trained from scratch via BPTT with surrogate gradients (no conversion). Recorded outcomes are historical records, not validated benchmarks.',
    },
    "neurocuda/sew-resnet-cifar10-snn": {
        "task": "image-classification",
        "category": "vision",
        "dataset": "CIFAR-10",
        "architecture": "SEW-ResNet (Spiking Element-Wise ResNet, 18 layers)",
        "training": "Direct SNN training from scratch (BPTT, surrogate gradient, 50 epochs)",
        "snn_accuracy": 67.7,
        "params": 11170000,
        "size_mb": 42.6,
        "num_seeds": 1,
        "t": 8,
        "hardware_validated": "none (historical record lists: GPU, CPU)",
        "validation_status": "not validated (historical catalogue entry)",
        "nir_exportable": True,
        "status": "beta",
        "tags": ["vision", "cifar-10", "sew-resnet", "classification", "direct-training", "deep"],
        "description": 'SEW-ResNet trained directly as an SNN from scratch (no ANN->SNN conversion). Recorded figures are historical single-seed records (50 epochs), not validated benchmarks.',
        "note": 'Single seed, 50 epochs. No result for longer training is recorded.',
    },
    # =========================================================================
    # COMING SOON — Planned Models
    # =========================================================================
    "neurocuda/gesture-dvs-snn": {
        "task": "gesture-recognition",
        "category": "vision",
        "dataset": "DVS128-Gesture",
        "architecture": "5-layer CNN + LIF (3D convolutions for temporal)",
        "training": "Direct SNN training (BPTT) or ANN→SNN conversion",
        "params": 500000,
        "size_kb": 2000,
        "t": 16,
        "hardware_validated": "none (planned targets: GPU, CPU, Loihi 2 simulator)",
        "validation_status": "not available (planned entry)",
        "nir_exportable": True,
        "status": "planned",
        "tags": ["vision", "gesture", "dvs128", "event-camera", "classification"],
        "description": 'Planned model: gesture recognition from DVS event-camera data. Not available.',
    },
    "neurocuda/keyword-spotting-snn": {
        "task": "keyword-spotting",
        "category": "audio",
        "dataset": "Google Speech Commands (GSC v2)",
        "architecture": "6-layer CNN + LIF (1D convolutions over audio)",
        "training": "ANN→SNN conversion or direct BPTT training",
        "params": 250000,
        "size_kb": 1000,
        "t": 16,
        "hardware_validated": "none (planned targets: GPU, CPU, Loihi 2 simulator)",
        "validation_status": "not available (planned entry)",
        "nir_exportable": True,
        "status": "planned",
        "tags": ["audio", "keyword-spotting", "gsc", "speech", "edge", "always-on"],
        "description": 'Planned model: keyword spotting with spiking networks. Not available; no power or hardware target has been demonstrated.',
    },
    "neurocuda/anomaly-detection-snn": {
        "task": "anomaly-detection",
        "category": "industrial",
        "dataset": "MVTec AD (industrial anomaly detection)",
        "architecture": "Spiking autoencoder (Conv-IF encoder + Conv decoder)",
        "training": "ANN autoencoder → QCFS → IF conversion",
        "params": 2000000,
        "size_mb": 8,
        "t": 16,
        "hardware_validated": "none (planned targets: GPU, CPU, Loihi 2 simulator)",
        "validation_status": "not available (planned entry)",
        "nir_exportable": True,
        "status": "planned",
        "tags": ["industrial", "anomaly-detection", "autoencoder", "quality-control", "manufacturing"],
        "description": 'Planned model: spiking autoencoder for anomaly detection. Not available.',
    },
}

# Catalogue labels. These are labels of this catalogue, not verification statuses or quality claims.
CATALOGUE_LABELS = {
    "status": {
        "production": "historical catalogue label (entry was once listed as released); not a validation or quality statement",
        "beta": "historical catalogue label (entry listed with a caveat, for example single seed); not a validation statement",
        "planned": "entry is a placeholder; no model or weights are available",
    },
    "tags": {
        "flagship": "catalogue label only: the entry that is listed first in the original catalogue; it makes no claim about quality, accuracy or validation",
    },
    "validation_status": "every entry is 'not validated (historical catalogue entry)' or 'not available (planned entry)'; "
                         "accuracy, sparsity and energy figures are historical records and are not validated benchmarks",
}

# Every accuracy, gap, sparsity or energy figure in this registry is a historical record. It was not produced or checked by this software release.
METRICS_STATUS = "historical, unverified"

# HuggingFace namespace — where models are actually hosted
_HF_NAMESPACE = "Krishnav1234"


# ===========================================================================
# Public API
# ===========================================================================

def list(category=None, status=None):
    """List available models in the NeuroCUDA hub.

    Args:
        category: Filter by category ('vision', 'control', 'audio', 'industrial')
        status: Filter by release label ('production', 'beta', 'planned'). The label is historical and is NOT a verification status

    Returns:
        list of dicts: Each with name, task, accuracy, size, and tags.
    """
    models = []
    for name, info in MODEL_REGISTRY.items():
        if category and info.get("category") != category:
            continue
        if status and info.get("status") != status:
            continue
        models.append({
            "name": name,
            "task": info["task"],
            "category": info.get("category", "other"),
            "status": info.get("status", "unknown"),
            "snn_accuracy": info.get("snn_accuracy", info.get("snn_solved_best",
                                info.get("snn_solved", "planned"))),
            "gap": info.get("gap", None),
            "params": info["params"],
            "size": info.get("size_kb", info.get("size_mb", 0)),
            "tags": info["tags"],
            "validation_status": info.get("validation_status", "not validated"),
            "metrics_status": METRICS_STATUS,
        })
    return models


def categories():
    """List model categories."""
    cats = set()
    for info in MODEL_REGISTRY.values():
        if "category" in info:
            cats.add(info["category"])
    return sorted(cats)


def info(model_name):
    """Get detailed information about a model without downloading it.

    Args:
        model_name: e.g., "neurocuda/cnn-nmnist-snn"

    Returns:
        dict: Full model metadata.
    """
    if model_name not in MODEL_REGISTRY:
        available = "\n  ".join(MODEL_REGISTRY.keys())
        raise ValueError(f"Model '{model_name}' not found. Available:\n  {available}")
    meta = MODEL_REGISTRY[model_name].copy()
    meta["metrics_status"] = METRICS_STATUS
    return meta


def search(query):
    """Search models by tag or keyword.

    Args:
        query: Search term (e.g., "vision", "robotics", "cifar")

    Returns:
        list of dicts: Matching models with name and key info.
    """
    results = []
    query_lower = query.lower()
    for name, meta in MODEL_REGISTRY.items():
        # Search in name, task, tags, description
        searchable = name.lower() + " " + meta["task"].lower() + " " + \
                     " ".join(meta.get("tags", [])).lower() + " " + \
                     meta.get("description", "").lower()
        if query_lower in searchable:
            results.append({
                "name": name,
                "task": meta["task"],
                "snn_accuracy": meta.get("snn_accuracy", meta.get("snn_solved_best", "N/A")),
                "description": meta["description"],
                "validation_status": meta.get("validation_status", "not validated"),
                "metrics_status": METRICS_STATUS,
            })
    return results


def _normalize_state_dict(state_dict, model, report=None):
    """Map common export aliases (relu*/act*) onto hub IF/LIF module names."""
    model_keys = set(model.state_dict().keys())
    if set(state_dict.keys()) <= model_keys:
        if report is not None:
            report["unexpected"] = set()
            report["defaulted"] = {k for k in model_keys - set(state_dict) if k.endswith(".thresh")}
            if model_keys - set(state_dict) - report["defaulted"]:
                raise RuntimeError(f"Checkpoint missing required keys: {sorted(model_keys - set(state_dict) - report['defaulted'])}")
        return state_dict

    remapped = {}
    for key, value in state_dict.items():
        new_key = key
        for old, new in (
            ("relu1.", "if1."),
            ("relu2.", "if2."),
            ("relu3.", "if3."),
            ("act1.", "if1."),
            ("act2.", "if2."),
            ("act3.", "if3."),
        ):
            if new_key.startswith(old):
                new_key = new + new_key[len(old) :]
                break
        remapped[new_key] = value

    # Keep only keys the model expects; ignore extras
    filtered = {k: v for k, v in remapped.items() if k in model_keys}
    if report is not None:
        report["unexpected"] = set(remapped) - model_keys
    missing = model_keys - set(filtered.keys())
    # Thresholds may be missing from pure weight dumps — leave module defaults
    soft_missing = {k for k in missing if k.endswith(".thresh")}
    hard_missing = missing - soft_missing
    if report is not None:
        report["defaulted"] = soft_missing
    if hard_missing:
        raise RuntimeError(
            f"Checkpoint missing required keys after remap: {sorted(hard_missing)}"
        )
    return filtered


_HEX = set("0123456789abcdef")
_LOCAL_WEIGHT_NAMES = ("model.safetensors", "model.pt")


def default_cache_dir():
    """Per-user cache directory for hub weights (outside the installed packages, never inside site-packages)."""
    if os.name == "nt":
        root = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
    else:
        root = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(root, "neurokora", "models")


def _safe_name(model_name):
    return model_name.replace("/", "--").replace("\\", "--")


def _sha256_file(path):
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _is_hex(value, length):
    return isinstance(value, str) and len(value) == length and set(value.lower()) <= _HEX


def _pinned_spec(model_name):
    """The pinned remote source of a model, or raise.

    A download needs the repository, a safe file name (a ``.safetensors`` file: pickle containers are never downloaded), an immutable 40-character
    commit hash and the SHA-256 of the file. Anything missing or malformed refuses the download before any network access.
    """
    spec = MODEL_REGISTRY[model_name].get("hf") or {}
    missing = [k for k in ("repo_id", "filename", "revision", "sha256") if not spec.get(k)]
    if missing:
        raise ValueError(
            f"Refusing to download '{model_name}': the registry entry has no pinned remote source (missing: {', '.join(missing)}). "
            "A download needs an exact repository, an immutable commit hash and a SHA-256 of the file. "
            "Use weights_path=... with a checkpoint you generated yourself.")
    if not _is_hex(spec["revision"], 40):
        raise ValueError(f"'revision' for '{model_name}' must be a full 40-character commit hash, not a branch or tag name.")
    if not _is_hex(spec["sha256"], 64):
        raise ValueError(f"'sha256' for '{model_name}' must be 64 hexadecimal characters.")
    owner, _, repo = str(spec["repo_id"]).partition("/")
    if not owner or not repo or "/" in repo or ".." in spec["repo_id"]:
        raise ValueError(f"'repo_id' for '{model_name}' must look like 'owner/name'.")
    name = str(spec["filename"])
    if os.path.basename(name) != name or name in (".", "..") or "\\" in name:
        raise ValueError(f"'filename' for '{model_name}' must be a plain file name.")
    if not name.endswith(".safetensors"):
        raise ValueError(f"Refusing to download '{name}': only .safetensors files are downloaded (pickle containers can execute code).")
    return spec


def _checked_cache_dir(cache_root, model_name, create):
    """The model's directory under the cache root. Refuses a symbolic link anywhere between the root and the file."""
    root = os.path.abspath(cache_root)
    target = os.path.join(root, _safe_name(model_name))
    if os.path.commonpath([root, os.path.abspath(target)]) != root:
        raise ValueError("cache path escapes the cache directory")
    for part in (root, target):
        if os.path.islink(part):
            raise RuntimeError(f"Refusing to use a cache directory that is a symbolic link: {part}")
    if create:
        os.makedirs(target, exist_ok=True)
        if os.path.islink(target):
            raise RuntimeError(f"Refusing to use a cache directory that is a symbolic link: {target}")
    return target


def _install_atomically(source, destination):
    """Copy ``source`` next to ``destination`` under a temporary name, flush it to disk, then rename it into place."""
    import shutil
    import tempfile
    directory = os.path.dirname(destination)
    handle, temporary = tempfile.mkstemp(dir=directory, prefix=".download-", suffix=".part")
    try:
        with os.fdopen(handle, "wb") as out, open(source, "rb") as src:
            shutil.copyfileobj(src, out, 1 << 20)
            out.flush()
            os.fsync(out.fileno())
        os.replace(temporary, destination)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def _read_state_dict(path, device):
    """Read a state dict without executing code: safetensors, or a pickle container opened with ``torch.load(weights_only=True)``."""
    if str(path).endswith(".safetensors"):
        try:
            from safetensors.torch import load_file
        except ImportError as exc:
            raise ImportError("pip install safetensors to load .safetensors checkpoints") from exc
        return load_file(str(path), device=str(device))
    return torch.load(path, map_location=device, weights_only=True)


def load(model_name, device=None, use_hf=None, *, allow_download=False, weights_path=None, cache_dir=None, token=None):
    """Load a pre-converted spiking neural network from LOCAL files.

    Offline by default. No network access happens unless ``allow_download=True`` is passed, and even then only for a registry entry that pins the
    repository, an immutable commit hash and a SHA-256 of a ``.safetensors`` file. The checksum is verified before the file is opened, the verified file
    is installed in the per-user cache atomically, and weights are never written into the installed packages.

    Args:
        model_name: e.g., "neurocuda/cnn-nmnist-snn"
        device: torch device (auto-detected if None)
        use_hf: deprecated alias of ``allow_download``. ``use_hf=True`` still opts in, with a DeprecationWarning; the default no longer does.
        allow_download: explicit opt-in for a verified download.
        weights_path: a checkpoint file you generated or trust (.safetensors, or a torch state dict opened with weights_only=True).
        cache_dir: directory for downloaded or cached weights (default: a per-user cache, see ``default_cache_dir``).
        token: Hugging Face token, used only when passed explicitly (environment tokens are not forwarded).

    Returns:
        (model, info_dict). ``info_dict["weights_loaded"]`` is False when no weights were found. ``info_dict["integrity_verified"]`` is True only when the file
        matched a pinned SHA-256. Accuracy and similar figures in the registry are historical and unverified; they do not describe the weights just loaded.
    """
    import warnings
    if use_hf is not None:
        warnings.warn("use_hf is deprecated; pass allow_download=True to opt in to a verified download.", DeprecationWarning, stacklevel=2)
        allow_download = allow_download or bool(use_hf)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_info = info(model_name)
    if model_info.get("status") == "planned":
        raise ValueError(
            f"Model '{model_name}' is planned but not yet trained.\n"
            f"Status: {model_info.get('status')}\n"
            f"Expected: {model_info.get('description', '')}"
        )
    model = _build_model(model_name, device)
    cache_root = cache_dir or default_cache_dir()
    model_dir = _checked_cache_dir(cache_root, model_name, create=False)
    spec = MODEL_REGISTRY[model_name].get("hf") or {}
    pinned_sha = spec.get("sha256").lower() if _is_hex(spec.get("sha256"), 64) else None
    candidates = [(weights_path, "weights_path")]
    candidates += [(os.path.join(model_dir, n), "user cache") for n in ((spec["filename"],) if spec.get("filename") and os.path.basename(spec["filename"]) == spec["filename"] else ()) + _LOCAL_WEIGHT_NAMES]
    candidates += [(_get_weights_path(model_name), "legacy package-adjacent folder (read-only)")]    # older installs; never written
    path, source = None, None
    for candidate, label in candidates:
        if candidate and os.path.isfile(candidate):
            path, source = candidate, label
            break
    verified = False
    if path is not None and source == "user cache" and pinned_sha is not None:
        digest = _sha256_file(path)
        if digest != pinned_sha:
            raise RuntimeError(f"The cached file {path} does not match the pinned SHA-256 for '{model_name}' (expected {pinned_sha}, got {digest}). "
                               "It was not loaded. Delete it and download again.")
        verified = True
    if path is None and allow_download:
        if os.environ.get("HF_HUB_OFFLINE", "").lower() in ("1", "true", "yes", "on"):
            raise RuntimeError("allow_download=True, but HF_HUB_OFFLINE is set; unset it to download.")
        spec = _pinned_spec(model_name)
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise ImportError("pip install 'neurokora[hub]' to download models") from exc
        downloaded = hf_hub_download(repo_id=spec["repo_id"], filename=spec["filename"], revision=spec["revision"],
                                     token=token, cache_dir=os.path.join(cache_root, "_hf"))
        digest = _sha256_file(downloaded)
        if digest != spec["sha256"].lower():
            raise RuntimeError(f"SHA-256 mismatch for '{model_name}': expected {spec['sha256']}, got {digest}. The file was not loaded.")
        model_dir = _checked_cache_dir(cache_root, model_name, create=True)
        path = os.path.join(model_dir, spec["filename"])
        _install_atomically(downloaded, path)
        if _sha256_file(path) != digest:                                   # what is now in the cache is what was verified
            os.unlink(path)
            raise RuntimeError(f"The cached copy of '{model_name}' differs from the verified download and was removed.")
        source, verified = "huggingface (pinned commit, sha256 verified)", True
    if path is None:
        model_info.update(weights_loaded=False, weights_source=None, integrity_verified=False,
                          weights_note="Offline by default: no weights were found and no network access was attempted. "
                                       f"Pass weights_path=..., or place a checkpoint at {os.path.join(model_dir, _LOCAL_WEIGHT_NAMES[0])}.")
        return model.to(device).eval(), model_info

    report = {}
    state_dict = _read_state_dict(path, device)
    state_dict = _normalize_state_dict(state_dict, model, report=report)
    if report["unexpected"]:
        raise RuntimeError(f"Checkpoint has keys the model does not have: {sorted(report['unexpected'])[:8]}")
    state_dict.update({k: model.state_dict()[k] for k in report["defaulted"]})   # thresholds absent from a pure weight dump: explicit, reported
    model.load_state_dict(state_dict, strict=True)
    model_info.update(weights_loaded=True, weights_source=source, weights_path=str(path), integrity_verified=verified,
                      defaulted_keys=sorted(report["defaulted"]),
                      metrics_note="Figures in this record are historical and unverified; they do not describe the weights just loaded.")
    if verified:
        model_info["weights_sha256"] = _sha256_file(path)
    return model.to(device).eval(), model_info


# ===========================================================================
# Internal helpers
# ===========================================================================

def _build_model(model_name, device):
    """Build the correct model architecture for a given hub model."""
    from .models import IFNeuron, LIFNeuron

    # --- Event Camera / NMNIST models ---
    # Architecture matches POST-conversion state: BN folded, activations renamed
    if "nmnist" in model_name or "robotics" in model_name:
        class NMNISTCNNSNN(nn.Module):
            def __init__(self):
                super().__init__()
                # BN is folded during conversion → Conv has bias, no BN layer
                self.conv1 = nn.Conv2d(2, 32, 5, padding=2, bias=True)
                self.act1 = IFNeuron(thresh=2.0, alpha=2.0, num_channels=32)  # name matches converted model
                self.pool1 = nn.AvgPool2d(2)
                self.conv2 = nn.Conv2d(32, 64, 5, padding=2, bias=True)
                self.act2 = IFNeuron(thresh=2.0, alpha=2.0, num_channels=64)
                self.pool2 = nn.AvgPool2d(2)
                self.conv3 = nn.Conv2d(64, 128, 3, padding=1, bias=True)
                self.act3 = IFNeuron(thresh=2.0, alpha=2.0, num_channels=128)
                self.pool3 = nn.AvgPool2d(2)
                self.flatten = nn.Flatten()
                self.fc = nn.Linear(2048, 10)

            def forward(self, x):
                B = T = None
                if x.dim() == 5:
                    B, T, C, H, W = x.shape
                    x = x.reshape(B * T, C, H, W)
                x = self.pool1(self.act1(self.conv1(x)))
                x = self.pool2(self.act2(self.conv2(x)))
                x = self.pool3(self.act3(self.conv3(x)))
                x = self.flatten(x)
                x = self.fc(x)
                if B is not None:
                    x = x.reshape(B, T, -1).mean(dim=1)
                return x

        return NMNISTCNNSNN().to(device)

    # --- MNIST MLP ---
    elif "mnist" in model_name:
        class MLPMNISTSNN(nn.Module):
            def __init__(self):
                super().__init__()
                self.flatten = nn.Flatten()
                self.fc1 = nn.Linear(784, 256)
                self.if1 = IFNeuron(thresh=1.0, alpha=2.0)
                self.fc2 = nn.Linear(256, 256)
                self.if2 = IFNeuron(thresh=1.0, alpha=2.0)
                self.fc3 = nn.Linear(256, 10)

            def forward(self, x):
                B = T = None
                if x.dim() == 5:
                    B, T, C, H, W = x.shape
                    x = x.reshape(B * T, C, H, W)
                x = self.flatten(x)
                x = self.if1(self.fc1(x))
                x = self.if2(self.fc2(x))
                x = self.fc3(x)
                if B is not None:
                    x = x.reshape(B, T, -1).mean(dim=1)
                return x

        return MLPMNISTSNN().to(device)

    # --- CartPole DQN (works for both conversion and direct training versions) ---
    elif "cartpole" in model_name:
        class CartpoleLIFDQN(nn.Module):
            def __init__(self, T=16):
                super().__init__()
                self.T = T
                self.fc1 = nn.Linear(4, 128)
                self.lif1 = LIFNeuron(threshold=1.0, beta=0.5, alpha=2.0)
                self.fc2 = nn.Linear(128, 128)
                self.lif2 = LIFNeuron(threshold=1.0, beta=0.5, alpha=2.0)
                self.fc3 = nn.Linear(128, 2)

            def forward(self, x):
                B = x.size(0)
                q = torch.zeros(B, 2, device=x.device)
                for t in range(self.T):
                    h = self.lif1(self.fc1(x))
                    h = self.lif2(self.fc2(h))
                    q = q + self.fc3(h)
                return q / self.T

        return CartpoleLIFDQN().to(device)

    # --- CIFAR-10 ResNet/SEW-ResNet/StrongCNN ---
    elif any(x in model_name for x in ["resnet", "cifar10", "strongcnn", "sew"]):
        from .models import resnet18_cifar
        print(f"  Note: {model_name} uses ResNet-18 architecture from models.py")
        print(f"  Full SNN weights require the conversion pipeline.")
        print(f"  Run: python gate3_qcfs_convert.py --seed 0")
        raise NotImplementedError(
            f"{model_name} requires the conversion pipeline.\n"
            f"Run: python gate3_qcfs_convert.py --seed 0\n"
            f"Or: python scripts/export_hub_models.py --model cifar10"
        )

    else:
        raise ValueError(f"Unknown model architecture for: {model_name}")


def _get_weights_path(model_name):
    """Get the expected checkpoint path for a hub model."""
    base_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "checkpoints", "hub")

    mapping = {
        "neurocuda/cnn-nmnist-snn": "nmnist_cnn_snn.pt",
        "neurocuda/robotics-perception-snn": "robotics_perception_snn.pt",
        "neurocuda/resnet18-cifar10-snn": "resnet18_cifar10_snn.pt",
        "neurocuda/strongcnn-cifar10-snn": "strongcnn_cifar10_snn.pt",
        "neurocuda/sew-resnet-cifar10-snn": "sew_resnet_cifar10_snn.pt",
        "neurocuda/mlp-mnist-snn": "mlp_mnist_snn.pt",
        "neurocuda/dqn-cartpole-snn": "cartpole_dqn_snn.pt",
        "neurocuda/lif-dqn-cartpole-snn": "cartpole_lif_dqn_snn.pt",
    }

    filename = mapping.get(model_name, f"{model_name.replace('/', '_')}.pt")
    return os.path.join(base_dir, filename)
