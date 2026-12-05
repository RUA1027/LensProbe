"""Synthetic LensLib fixture: a miniature, physically consistent stand-in.

The point of this module is that *every* part of the pipeline -- indexing,
splitting, basis fitting, training, evaluation, the restoration arm and the
report -- can be exercised end to end before the 154 GB download finishes, and
can then be re-run as a regression test afterwards.

The fixture is not a toy in the shape-only sense.  Each synthetic lens gets a
latent optical parameter vector; the per-pixel PSF width is derived from it with
a Seidel-flavoured field model, the image is blurred with exactly that
spatially-varying width, and the descriptor table is filled with the analytic
MTF of the same blur.  A model therefore has something real to learn, and a
failure to learn on the fixture is a genuine bug rather than a missing dataset.

Layout produced (mirrors the released archives):

    <root>/AODLibpro_lens/Train/psf_sfr/<lens>.pth        [F, A, C] float32
    <root>/split_MixLib/MixLib_32401l40i/hybrid/ab/<stem>.jpg
    <root>/split_MixLib/MixLib_32401l40i/hybrid/gt/<stem>.png
    <root>/split_MixLib/MixLib_32401l40i/hybrid/label/<stem>.txt
    <root>/synthetic.yaml                                 ready-to-use config
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from .constants import N_ANGLE, N_FIELD, N_FWHM, N_SFR
from .polar import polar_of

FWHM_PER_SIGMA = 2.0 * math.sqrt(2.0 * math.log(2.0))  # 2.3548


# --------------------------------------------------------------------------- #
# optical model
# --------------------------------------------------------------------------- #
@dataclass
class LensParams:
    """Latent parameters of a synthetic lens.

    ``sigma`` is the Gaussian PSF standard deviation in pixels at normalised
    field ``r`` and image azimuth ``phi``:

        sigma_c(r, phi) = s0_c + s2_c r^2 + s4_c r^4
                          + astig r^2 cos(2(phi - phi_a))
                          + coma  r^3 cos(phi - phi_c)

    The ``r^2`` / ``r^4`` terms stand in for defocus and field curvature, the
    ``cos 2phi`` term for astigmatism, the ``cos phi`` term for a decentred or
    tilted element (which is what breaks rotational symmetry in a real module).
    """

    s0: np.ndarray  # [3] on-axis width per channel
    s2: np.ndarray  # [3] quadratic field term
    s4: np.ndarray  # [3] quartic field term
    astig: float
    astig_phase: float
    coma: float
    coma_phase: float

    def sigma(self, r: np.ndarray, phi: np.ndarray) -> np.ndarray:
        """Per-channel sigma; returns ``[3, ...]`` broadcast over ``r``/``phi``."""
        r = np.asarray(r, dtype=np.float64)
        phi = np.asarray(phi, dtype=np.float64)
        asym = self.astig * r**2 * np.cos(2.0 * (phi - self.astig_phase)) + self.coma * r**3 * np.cos(
            phi - self.coma_phase
        )
        out = np.stack(
            [
                self.s0[c] + self.s2[c] * r**2 + self.s4[c] * r**4 + asym
                for c in range(3)
            ],
            axis=0,
        )
        return np.clip(out, 0.35, 12.0)


def sample_lens(rng: np.random.Generator, severity: float = 1.0) -> LensParams:
    """Draw a lens whose aberration level is plausible for the AODLib regime."""
    base = rng.uniform(0.45, 1.30) * severity
    # Chromatic spread: R and B are defocused relative to G by a random amount.
    chroma = rng.uniform(0.0, 0.55) * severity
    sign = rng.choice([-1.0, 1.0])
    s0 = np.array([base + sign * chroma * 0.55, base, base - sign * chroma * 0.45])
    s0 = np.clip(s0, 0.35, None)
    growth = rng.uniform(0.8, 5.0) * severity
    s2 = growth * np.array([1.0, 1.0, 1.0]) * rng.uniform(0.85, 1.15, size=3)
    s4 = rng.uniform(-0.4, 2.2) * severity * rng.uniform(0.85, 1.15, size=3)
    return LensParams(
        s0=s0,
        s2=s2,
        s4=s4,
        astig=rng.uniform(0.0, 1.1) * severity,
        astig_phase=rng.uniform(0.0, math.pi),
        coma=rng.uniform(0.0, 0.7) * severity,
        coma_phase=rng.uniform(0.0, 2.0 * math.pi),
    )


def descriptor_table(
    params: LensParams,
    n_field: int = N_FIELD,
    n_angle: int = N_ANGLE,
    n_sfr: int = N_SFR,
    n_fwhm: int = N_FWHM,
    layout: str = "two_sided",
) -> torch.Tensor:
    """Analytic descriptor table of a synthetic lens.

    The leading ``n_sfr`` dims hold the luminance MTF.  With
    ``layout='two_sided'`` -- the convention the released tables actually use,
    established by measurement in ``constants.py`` -- the axis runs
    -Nyquist .. +Nyquist with DC in the middle, so the curve is mirrored and only
    ``n_sfr // 2`` distinct frequencies are represented.  For a Gaussian PSF of
    width ``sigma`` the MTF is ``exp(-2 pi^2 sigma^2 f^2)``.

    The trailing ``n_fwhm`` dims hold the per-channel FWHM in pixels.  (The real
    tables put something width-*like* but differently scaled here; the fixture
    uses honest pixels because it is the fixture's own ground truth.)
    """
    r = np.linspace(0.0, 1.0, n_field)
    phi = (np.arange(n_angle) + 0.5) * (2.0 * math.pi / n_angle)
    rr, pp = np.meshgrid(r, phi, indexing="ij")  # [F, A]
    sig = params.sigma(rr, pp)  # [3, F, A]

    half = n_sfr // 2 if layout == "two_sided" else n_sfr
    freqs = np.linspace(0.0, 0.5, half)  # cycles / pixel
    sig_lum = sig.mean(axis=0)  # [F, A]
    mtf = np.exp(-2.0 * (math.pi**2) * (sig_lum[..., None] ** 2) * (freqs**2))  # [F, A, half]
    if layout == "two_sided":
        mtf = np.concatenate([mtf[..., ::-1], mtf], axis=-1)
    fwhm = np.moveaxis(sig, 0, -1) * FWHM_PER_SIGMA  # [F, A, 3]

    table = np.concatenate([mtf, fwhm[..., :n_fwhm]], axis=-1).astype(np.float32)
    return torch.from_numpy(table)


# --------------------------------------------------------------------------- #
# scene synthesis
# --------------------------------------------------------------------------- #
def _pink_noise(h: int, w: int, rng: np.random.Generator, exponent: float = 1.25) -> np.ndarray:
    """1/f^exponent noise -- the standard model of natural-image statistics."""
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    radius = np.sqrt(fy**2 + fx**2)
    radius[0, 0] = 1.0
    spectrum = rng.normal(size=(h, w)) + 1j * rng.normal(size=(h, w))
    spectrum *= radius ** (-exponent)
    spectrum[0, 0] = 0.0
    field = np.real(np.fft.ifft2(spectrum))
    field -= field.min()
    denom = field.max()
    return field / denom if denom > 0 else field


def synth_scene(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """A sharp RGB scene in [0, 1] with broadband content at every orientation."""
    base = np.stack([_pink_noise(h, w, rng, rng.uniform(1.0, 1.6)) for _ in range(3)], axis=-1)
    img = 0.55 * base + 0.45 * _pink_noise(h, w, rng, 1.1)[..., None]

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    # Hard edges: the highest-frequency content, and what SFR is measured on.
    for _ in range(rng.integers(8, 18)):
        y0, x0 = rng.integers(0, h), rng.integers(0, w)
        bh, bw = rng.integers(h // 24, h // 4), rng.integers(w // 24, w // 4)
        colour = rng.uniform(0.0, 1.0, size=3)
        img[y0 : y0 + bh, x0 : x0 + bw] = colour
    # Gratings: narrowband probes spread over orientation and frequency.
    for _ in range(rng.integers(2, 5)):
        theta = rng.uniform(0, math.pi)
        freq = rng.uniform(0.04, 0.34)
        phase = rng.uniform(0, 2 * math.pi)
        wave = 0.5 + 0.5 * np.sin(
            2 * math.pi * freq * (xx * math.cos(theta) + yy * math.sin(theta)) + phase
        )
        mask = np.zeros((h, w), dtype=bool)
        y0, x0 = rng.integers(0, max(1, h - h // 5)), rng.integers(0, max(1, w - w // 5))
        mask[y0 : y0 + h // 5, x0 : x0 + w // 5] = True
        img[mask] = wave[mask][:, None] * rng.uniform(0.5, 1.0, size=3)[None, :]

    img = np.clip(img, 0.0, 1.0)
    return img.astype(np.float32)


# --------------------------------------------------------------------------- #
# spatially varying blur
# --------------------------------------------------------------------------- #
def _gaussian_kernel(sigma: float, radius: int) -> torch.Tensor:
    x = torch.arange(-radius, radius + 1, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / max(sigma, 1e-3)) ** 2)
    return k / k.sum()


def _blur_uniform(img: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur of a ``[1, 3, H, W]`` tensor."""
    if sigma < 0.05:
        return img
    radius = max(1, int(math.ceil(3.0 * sigma)))
    k = _gaussian_kernel(sigma, radius).to(img.device)
    kx = k.view(1, 1, 1, -1).expand(3, 1, 1, -1)
    ky = k.view(1, 1, -1, 1).expand(3, 1, -1, 1)
    out = F.conv2d(F.pad(img, (radius, radius, 0, 0), mode="reflect"), kx, groups=3)
    out = F.conv2d(F.pad(out, (0, 0, radius, radius), mode="reflect"), ky, groups=3)
    return out


def apply_field_blur(
    scene: np.ndarray,
    params: LensParams,
    n_levels: int = 10,
) -> np.ndarray:
    """Blur a scene with the lens' spatially varying, per-channel PSF width."""
    h, w = scene.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    r, ang_deg = polar_of(yy, xx, h, w)
    phi = np.deg2rad(ang_deg)
    return blur_with_sigma_map(scene, params.sigma(r, phi), n_levels)


def blur_with_sigma_map(
    scene: np.ndarray,
    sigma_map: np.ndarray,
    n_levels: int = 10,
) -> np.ndarray:
    """Spatially varying Gaussian blur from an explicit ``[3, H, W]`` width map.

    Implemented as a blend over ``n_levels`` uniformly blurred copies -- the
    standard piecewise approximation of a spatially varying convolution.  With
    10 levels the residual MTF error is well under the level the estimator is
    asked to resolve.
    """
    lo = float(sigma_map.min())
    hi = float(sigma_map.max())
    levels = np.linspace(lo, hi, n_levels) if hi - lo > 1e-3 else np.array([lo])

    img = torch.from_numpy(scene).permute(2, 0, 1).unsqueeze(0).float()
    blurred = torch.stack([_blur_uniform(img, float(s))[0] for s in levels], dim=0)  # [L, 3, H, W]

    sigma_t = torch.from_numpy(sigma_map).float()  # [3, H, W]
    lv = torch.from_numpy(levels).float().view(-1, 1, 1, 1)
    if len(levels) == 1:
        return blurred[0].permute(1, 2, 0).numpy()
    step = float(levels[1] - levels[0])
    weights = torch.clamp(1.0 - (sigma_t.unsqueeze(0) - lv).abs() / step, min=0.0)
    weights = weights / weights.sum(dim=0, keepdim=True).clamp_min(1e-6)
    out = (blurred * weights).sum(dim=0)
    return out.clamp(0, 1).permute(1, 2, 0).numpy()


# --------------------------------------------------------------------------- #
# fixture writer
# --------------------------------------------------------------------------- #
def build_fixture(
    root: str | Path,
    n_lenses: int = 24,
    images_per_lens: int = 6,
    height: int = 384,
    width: int = 576,
    seed: int = 0,
    n_field: int = N_FIELD,
    n_angle: int = N_ANGLE,
    n_sfr: int = N_SFR,
    n_fwhm: int = N_FWHM,
    jpeg_quality: int = 92,
    layout: str = "two_sided",
    verbose: bool = True,
) -> Dict[str, object]:
    """Write a complete synthetic dataset and a config that points at it."""
    from PIL import Image  # imported lazily so `import lensprobe` stays light

    root = Path(root)
    lens_dir = root / "AODLibpro_lens" / "Train" / "psf_sfr"
    hybrid = root / "split_MixLib" / "MixLib_32401l40i" / "hybrid"
    for directory in (lens_dir, hybrid / "ab", hybrid / "gt", hybrid / "label"):
        directory.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    lens_names: List[str] = []
    for li in range(n_lenses):
        params = sample_lens(rng)
        name = f"synlens{li:04d}"
        lens_names.append(name)
        table = descriptor_table(params, n_field, n_angle, n_sfr, n_fwhm, layout)
        torch.save(table, lens_dir / f"{name}.pth")

        for ii in range(images_per_lens):
            scene = synth_scene(height, width, rng)
            blurred = apply_field_blur(scene, params)
            stem = f"{li:04d}-{ii:04d}"
            Image.fromarray((np.clip(scene, 0, 1) * 255).astype(np.uint8)).save(
                hybrid / "gt" / f"{stem}.png"
            )
            Image.fromarray((np.clip(blurred, 0, 1) * 255).astype(np.uint8)).save(
                hybrid / "ab" / f"{stem}.jpg", quality=jpeg_quality
            )
            (hybrid / "label" / f"{stem}.txt").write_text(f"{name}.pth\n", encoding="utf-8")
        if verbose and (li + 1) % 8 == 0:
            print(f"    synthesised {li + 1}/{n_lenses} lenses", flush=True)

    config_text = _fixture_config(root, height, width, n_field, n_angle, n_sfr, n_fwhm, layout)
    (root / "synthetic.yaml").write_text(config_text, encoding="utf-8")

    summary = {
        "root": str(root),
        "n_lenses": n_lenses,
        "n_images": n_lenses * images_per_lens,
        "height": height,
        "width": width,
        "config": str(root / "synthetic.yaml"),
        "lenses": lens_names,
    }
    if verbose:
        print(
            f"[lensprobe] fixture ready: {summary['n_lenses']} lenses, "
            f"{summary['n_images']} images at {width}x{height} -> {root}"
        )
    return summary


def _fixture_config(
    root: Path, height: int, width: int, n_field: int, n_angle: int, n_sfr: int,
    n_fwhm: int, layout: str = "two_sided",
) -> str:
    # Absolute paths: the fixture may be written anywhere (`--root /tmp/x`), and a
    # relative `_base_` would only resolve when it happens to sit two levels below
    # the repository root.
    root_text = str(root.resolve()).replace("\\", "/")
    base = (Path(__file__).resolve().parent.parent / "configs" / "default.yaml")
    base_text = str(base).replace("\\", "/")
    return f"""# Auto-generated by `lensprobe synth`. Points at the synthetic fixture.
_base_: {base_text}

data:
  root: {root_text}
  lens_dir: AODLibpro_lens
  mixlib_dir: split_MixLib/MixLib_32401l40i/hybrid
  img_h: {height}
  img_w: {width}
  n_field: {n_field}
  n_angle: {n_angle}
  n_feat: {n_sfr + n_fwhm}
  n_sfr: {n_sfr}
  n_fwhm: {n_fwhm}
  sfr_layout: {layout}
  split_file: {root_text}/splits/lens_split.json
  num_workers: 0
  pin_memory: false

patch:
  size: 96
  n_train: 12
  n_eval: 24
  n_strata: 4

loss:
  # the fixture DOES contain order-1/2 azimuthal structure (coma/astigmatism
  # terms in `LensParams`); the real release does not -- see constants.py
  asymmetry_orders: [1, 2]

basis:
  path: {root_text}/splits/basis.pt
  rank_feat: 8
  rank_table: 16

model:
  dim: 96
  patch_stem_dim: 48
  n_layers: 2
  n_heads: 4
  n_field_queries: 4

train:
  iterations: 300
  batch_size: 4
  eval_interval: 100
  save_interval: 300
  log_interval: 25
  eval_images: 24
  amp: false

restore:
  width: 16
  enc_blocks: [1, 1, 1]
  middle_blocks: 1
  dec_blocks: [1, 1, 1]
  crop: 96
  batch_size: 4
  iterations: 200
  eval_interval: 100
  eval_images: 12
  save_interval: 200

experiment:
  name: synthetic
  out_dir: {root_text}/runs
"""


__all__ = [
    "LensParams",
    "blur_with_sigma_map",
    "sample_lens",
    "descriptor_table",
    "synth_scene",
    "apply_field_blur",
    "build_fixture",
    "FWHM_PER_SIGMA",
]
