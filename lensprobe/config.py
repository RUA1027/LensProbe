"""Configuration tree.

One flat-ish dataclass tree, loaded from YAML with dict-merge overrides and
``--set a.b.c=value`` command-line patches.  No registries, no inheritance
chains: a config is a plain object you can print.
"""

from __future__ import annotations

import copy
import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from .constants import IMG_H, IMG_W, N_ANGLE, N_FEAT, N_FIELD, N_FWHM, N_SFR


# --------------------------------------------------------------------------- #
# sections
# --------------------------------------------------------------------------- #
@dataclass
class DataConfig:
    """Where the dataset lives and how it is split."""

    root: str = "data"
    #: AODLibpro_lens root (contains ``Train/psf_sfr`` or ``psf_sfr`` directly).
    lens_dir: str = "AODLibpro_lens"
    #: MixLib "hybrid" root (contains ``ab`` / ``gt`` / ``label``).
    mixlib_dir: str = "split_MixLib/MixLib_32401l40i/hybrid"
    #: Optional demo/validation set with the same ``ab``/``gt`` layout.
    demotest_dir: str = "MixLib_demotest/hybrid"

    img_h: int = IMG_H
    img_w: int = IMG_W

    # table semantics (see constants.py); probe_lenslib.py verifies these.
    n_field: int = N_FIELD
    n_angle: int = N_ANGLE
    n_feat: int = N_FEAT
    n_sfr: int = N_SFR
    n_fwhm: int = N_FWHM
    #: how the SFR dims are stored on disk. The released OmniLens2 tables are
    #: "two_sided" (DC in the middle of the axis); the synthetic fixture can be
    #: either. Tables are folded to the canonical one-sided form at load.
    sfr_layout: str = "two_sided"

    # lens-level split -- never split by image, or the task leaks.
    split_file: str = "splits/lens_split.json"
    train_ratio: float = 0.85
    val_ratio: float = 0.05
    test_ratio: float = 0.10
    split_seed: int = 42

    #: images per lens actually used per epoch (dataset has 40); <=0 means all.
    images_per_lens: int = 0
    #: -- lens-diversity controls ------------------------------------------
    #: Train on only the first N lenses of the training split (0 = all).  The order
    #: is fixed (the lenses of an earlier subset first, then a seeded shuffle), so
    #: N=400 < N=800 < ... are nested subsets and a learning curve over N compares
    #: like with like.  The basis is fitted on exactly these lenses too.
    max_train_lenses: int = 0
    #: At most this many images of each lens, in training / in evaluation
    #: (0 = all).  Evaluation uses the cap for val, test, ridge fitting and the
    #: generalisation-gap check alike, so every lens weighs the same in a pooled
    #: mean however many renders the extraction happened to keep.
    train_images_per_lens: int = 0
    eval_images_per_lens: int = 0
    #: accept lenses that have images but belong to no split (see lenslib.StaleSplit).
    allow_unassigned_lenses: bool = False
    num_workers: int = 8
    prefetch_factor: int = 2
    pin_memory: bool = True
    #: cap on lens tables cached IN EACH worker process (a folded table is ~430 KB).
    #: Every DataLoader worker holds its own cache, so the total is this times
    #: (workers + 1): with 3,141 lenses a cache big enough for all of them costs
    #: ~1.3 GB per process and overruns a 12.7 GB Colab runtime.  Re-reading a table
    #: from local disk costs ~ms against ~30 ms to decode the photograph.
    table_cache: int = 512

    #: optional JSON manifest carrying an authoritative lens split (the released
    #: subset ships one). Its ids are intersected with the lenses that actually
    #: have images, so a partial extraction still yields a valid, leak-free split.
    manifest: str = ""

    # -- canonical (post-folding) dimensions ------------------------------
    @property
    def n_sfr_out(self) -> int:
        """Length of the one-sided MTF curve the pipeline actually works on."""
        return self.n_sfr // 2 if self.sfr_layout == "two_sided" else self.n_sfr

    @property
    def n_feat_out(self) -> int:
        return self.n_sfr_out + self.n_fwhm

    @property
    def table_shape_out(self):
        return (self.n_field, self.n_angle, self.n_feat_out)


@dataclass
class PatchConfig:
    """Polar patch sampling for the estimator."""

    size: int = 128
    #: how many patches are drawn per image at train time.
    n_train: int = 24
    #: how many at eval time (more patches = lower-variance estimate).
    n_eval: int = 48
    #: stratify patch radii into this many equal-width radial strata.
    n_strata: int = 6
    #: keep patches whose gradient energy ranks above this quantile of the
    #: candidate pool (flat sky carries no aberration evidence). 0 disables.
    min_gradient_quantile: float = 0.25
    #: candidates drawn per kept patch.
    oversample: int = 3
    jitter_seed: int = 0

    #: probability of planting a synthetic assembly defect during training.
    #: Real lens libraries are rotationally symmetric by design, so a model
    #: trained on them alone never sees a decentred module and shrinks any
    #: asymmetry it is shown.  Planting defects makes the QC application
    #: in-distribution.  Off by default so the headline metrology numbers are
    #: measured on the released data alone.
    defect_prob: float = 0.0
    #: extra PSF width at the corner, in pixels, sampled uniformly in this range.
    defect_amplitude: Tuple[float, float] = (0.5, 4.0)
    #: azimuthal orders to plant (1 = decentre-like, 2 = tilt-like).
    defect_orders: Tuple[int, ...] = (1, 2)


@dataclass
class FeatureConfig:
    """Content-cancelling spectral descriptor."""

    #: radial spatial-frequency bins of the log power spectrum.
    n_rho: int = 24
    #: orientation bins over [0, pi) (the spectrum is conjugate-symmetric).
    n_theta: int = 8
    #: use log|F(R)|-log|F(G)| and log|F(B)|-log|F(G)|; the scene cancels to
    #: first order and what remains is chromatic MTF difference.
    use_chroma_ratio: bool = True
    #: subtract a low-frequency anchor so overall scene energy cancels.
    normalise_anchor: bool = True
    #: index of the radial bin used as the anchor.
    anchor_bin: int = 1
    #: also feed raw pixels through a small conv stem.
    use_pixel_branch: bool = True
    #: Hann window before the FFT (suppresses crop-edge leakage).
    window: bool = True
    eps: float = 1e-6


@dataclass
class BasisConfig:
    """Low-rank physical basis for the output table."""

    path: str = "splits/basis.pt"
    #: rank of the PCA over the 67-dim descriptor axis.
    rank_feat: int = 12
    #: rank of the PCA over the (field x angle x rank_feat) reduced tensor.
    rank_table: int = 96
    #: lenses subsampled to fit the basis (0 = all training lenses).
    fit_lenses: int = 0
    #: enforce non-increasing SFR curves on the decoded table.
    monotone_sfr: bool = False
    #: clamp decoded SFR dims into [0, 1].
    clamp_sfr: bool = False
    #: allow gradients to fine-tune the basis vectors.
    trainable: bool = False
    #: append analytic cos/sin azimuthal-harmonic directions of these orders to
    #: the fitted basis.  Needed only if you care about an azimuthal order the
    #: labels cannot express: this release is exactly 180-degree periodic, so a
    #: purely fitted basis represents 0% of an odd-order (decentre-like) defect.
    #: Empty by default -- headline numbers belong in the span of the real data.
    augment_orders: Tuple[int, ...] = ()

    #: ablation -- replace the fitted principal directions by a random
    #: orthonormal frame of the same rank, isolating "low-rank" from "the right
    #: low-rank subspace".
    random_basis: bool = False


@dataclass
class ModelConfig:
    dim: int = 192
    patch_stem_dim: int = 96
    n_layers: int = 4
    n_heads: int = 4
    mlp_ratio: float = 2.0
    dropout: float = 0.0
    #: learned radial query tokens that attend over the patch set.
    n_field_queries: int = 8
    #: Fourier features for the (r, cos a, sin a) patch coordinate.
    coord_freqs: int = 6
    #: feed each patch its polar coordinate (ablation: set false).
    use_coords: bool = True
    #: predict a per-coefficient log-variance for calibrated uncertainty.
    heteroscedastic: bool = True
    #: L2-normalised lens embedding used for retrieval / contrastive loss.
    embed_dim: int = 128


@dataclass
class LossConfig:
    #: L1 on the standardised table.
    table_l1: float = 1.0
    #: Gaussian NLL in coefficient space (drives the uncertainty head).
    nll: float = 0.1
    #: differentiable MTF50 loss (the number an optical engineer reads).
    mtf50: float = 0.2
    #: soft-threshold temperature for the differentiable MTF50.
    mtf50_tau: float = 0.02
    #: azimuthal-asymmetry loss on the Fourier amplitudes of the MTF50 field.
    #: Azimuthal structure is a few percent of the energy, so a plain table L1
    #: lets the model shrink it onto the rotationally symmetric mean at almost no
    #: cost -- yet that structure is the only thing distinguishing an
    #: astigmatic-looking field from a perfectly symmetric one.
    asymmetry: float = 0.15
    #: Azimuthal orders scored by that term.  MEASURED on the release: the raw
    #: tables are exactly 180-degree periodic (100/100 lenses), so every *odd*
    #: order is identically zero, and the MTF50 field carries energy only at
    #: multiples of 4.  Scoring orders 1/2 would therefore optimise a quantity
    #: that is structurally zero.  Use (4, 8) for the real data; the synthetic
    #: fixture, which does contain order-1/2 structure, sets (1, 2).
    asymmetry_orders: Tuple[int, ...] = (4, 8)
    #: supervised-contrastive lens-fingerprint loss.
    contrastive: float = 0.05
    contrastive_tau: float = 0.1
    #: separate weight for the FWHM dims (different physical units).
    fwhm_weight: float = 1.0


@dataclass
class OptimConfig:
    lr: float = 3e-4
    weight_decay: float = 0.02
    betas: Tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    warmup_iters: int = 1000
    min_lr: float = 1e-6
    accumulation: int = 1


@dataclass
class TrainConfig:
    iterations: int = 60000
    batch_size: int = 8
    eval_interval: int = 2000
    log_interval: int = 50
    save_interval: int = 5000
    #: also write `latest.pt` whenever this many minutes have passed since the
    #: last save, regardless of step count.  Step-based saving alone is a poor
    #: fit for a runtime that can be killed at any moment (Colab's 12 h cap):
    #: this bounds the work lost by wall-clock time instead.  0 disables.
    save_minutes: float = 0.0
    #: images drawn from the val split for each periodic evaluation.
    eval_images: int = 512
    #: training images the closed-form ridge baseline is fitted on (0 = all).
    #: It used to see 1600 -- ~10 % of the training set, fewer rows than its 3480
    #: features -- which made it a weak yardstick.  8000 is 20 per lens; the
    #: cost is one pass over the images (a few minutes, no GPU training).
    ridge_images: int = 8000
    amp: bool = True
    amp_dtype: str = "bfloat16"
    seed: int = 42
    device: str = "auto"
    #: NOT IMPLEMENTED.  A non-zero value used to be accepted and silently do
    #: nothing, which is how an "EMA ablation" ends up reporting a run without EMA;
    #: training now refuses it instead.
    ema_decay: float = 0.0


@dataclass
class RestoreConfig:
    """Downstream check: does the estimated table actually help restoration?"""

    #: 'none' | 'pred' | 'oracle' -- the three arms of the utility experiment.
    condition: str = "oracle"
    probe_ckpt: str = ""
    width: int = 32
    enc_blocks: Tuple[int, ...] = (2, 2, 4)
    middle_blocks: int = 6
    dec_blocks: Tuple[int, ...] = (2, 2, 2)
    cond_channels: int = 8
    crop: int = 256
    batch_size: int = 8
    iterations: int = 100000
    lr: float = 2e-4
    min_lr: float = 1e-6
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    eval_interval: int = 5000
    eval_images: int = 128
    log_interval: int = 50
    save_interval: int = 10000
    warmup_iters: int = 1000


@dataclass
class ExperimentConfig:
    name: str = "lensprobe"
    out_dir: str = "runs"
    tensorboard: bool = True
    notes: str = ""


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    patch: PatchConfig = field(default_factory=PatchConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    basis: BasisConfig = field(default_factory=BasisConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    restore: RestoreConfig = field(default_factory=RestoreConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)

    # -- convenience -------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    def dumps(self) -> str:
        return yaml.safe_dump(_jsonable(self.to_dict()), sort_keys=False, allow_unicode=True)

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.dumps(), encoding="utf-8")


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return obj


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _coerce(value: str) -> Any:
    lowered = value.strip().lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered in {"none", "null", "~"}:
        return None
    try:
        return json.loads(value)
    except (ValueError, TypeError):
        return value


def _coerce_to_field(cls, name: str, value: Any, reference: Any) -> Any:
    """Coerce a value to the type of the dataclass default, or fail loudly.

    A ``--set train.eval_interval=10**9`` silently stays a *string* otherwise,
    and only explodes deep inside the training loop -- hours into a run on a
    metered GPU.  Catching it at config time costs nothing and is the difference
    between a typo and a wasted session.
    """
    if reference is None or isinstance(value, type(reference)):
        return value
    if isinstance(reference, bool):
        if isinstance(value, str):
            raise TypeError(f"{cls.__name__}.{name} expects true/false, got {value!r}")
        return bool(value)
    if isinstance(reference, (int, float)) and isinstance(value, str):
        try:
            return type(reference)(float(value)) if not isinstance(reference, bool) else bool(value)
        except ValueError:
            raise TypeError(
                f"{cls.__name__}.{name} expects a number, got {value!r}. "
                "Config values are parsed as JSON -- write 1000000000, not 10**9."
            ) from None
    if isinstance(reference, (int, float)) and isinstance(value, (int, float)):
        return type(reference)(value)
    return value


def _from_dict(cls, payload: Dict[str, Any]):
    fields_by_name = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(payload) - set(fields_by_name)
    if unknown:
        raise KeyError(f"unknown config keys for {cls.__name__}: {sorted(unknown)}")
    defaults = cls()
    kwargs: Dict[str, Any] = {}
    for name, spec in fields_by_name.items():
        if name not in payload:
            continue
        value = payload[name]
        if dataclasses.is_dataclass(spec.type) and isinstance(value, dict):
            kwargs[name] = _from_dict(spec.type, value)
        elif isinstance(value, list):
            kwargs[name] = tuple(value) if isinstance(getattr(defaults, name, None), tuple) else value
        else:
            kwargs[name] = _coerce_to_field(cls, name, value, getattr(defaults, name, None))
    return cls(**kwargs)


def load_config(
    path: Optional[str | Path] = None,
    overrides: Optional[List[str]] = None,
) -> Config:
    """Load ``Config`` from YAML, then apply ``a.b=value`` string overrides."""
    payload: Dict[str, Any] = {}
    if path:
        loaded = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"config file {path} must contain a mapping")
        # `_base_` lets an ablation file inherit from default.yaml.
        base_ref = loaded.pop("_base_", None)
        if base_ref:
            base_path = (Path(path).parent / base_ref).resolve()
            base_payload = yaml.safe_load(base_path.read_text(encoding="utf-8")) or {}
            base_payload.pop("_base_", None)
            loaded = _deep_merge(base_payload, loaded)
        payload = loaded

    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must look like a.b=value, got {item!r}")
        key, raw = item.split("=", 1)
        node = payload
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = _coerce(raw)

    cfg = Config()
    for section, value in payload.items():
        if not hasattr(cfg, section):
            raise KeyError(f"unknown config section {section!r}")
        current = getattr(cfg, section)
        if not isinstance(value, dict):
            raise TypeError(f"config section {section!r} must be a mapping")
        merged = _deep_merge(dataclasses.asdict(current), value)
        setattr(cfg, section, _from_dict(type(current), merged))
    return cfg


__all__ = [
    "Config",
    "DataConfig",
    "PatchConfig",
    "FeatureConfig",
    "BasisConfig",
    "ModelConfig",
    "LossConfig",
    "OptimConfig",
    "TrainConfig",
    "RestoreConfig",
    "ExperimentConfig",
    "load_config",
]
