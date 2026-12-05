"""Unit tests for the pieces the whole project rests on.

The emphasis is on the contracts that would silently corrupt every number if
they broke: the polar mapping (must match the official BlindCAC baseline
exactly, or an estimated table cannot be used with it), the physical meaning of
MTF50, the scene-cancelling property of the chromatic descriptor, and the
absence of lens leakage across splits.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lensprobe.basis import TableBasis, fit_basis, randomise  # noqa: E402
from lensprobe.config import BasisConfig, FeatureConfig, load_config  # noqa: E402
from lensprobe.features import polar_log_spectrum, spectral_descriptor, descriptor_dim  # noqa: E402
from lensprobe.lenslib import make_split  # noqa: E402
from lensprobe.metrics import azimuthal_orders, mtf50, soft_mtf50, spearman  # noqa: E402
from lensprobe.polar import fold_sfr, table_to_map, table_to_map_patch, unfold_sfr  # noqa: E402
from lensprobe.synth import FWHM_PER_SIGMA, descriptor_table, sample_lens, synth_scene, _blur_uniform  # noqa: E402


# --------------------------------------------------------------------------- #
# reference implementation (verbatim from the official BlindCAC baseline)
# --------------------------------------------------------------------------- #
def _reference_restore_psfmap(table, H=1280, W=1920):
    n_field, n_angle, feat_dim = table.shape
    center = np.array([H // 2, W // 2])
    max_dist = np.linalg.norm(center)
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    rel = np.stack([yy - center[0], xx - center[1]], axis=-1)
    dist = np.linalg.norm(rel, axis=-1)
    field_idx_map = ((dist / max_dist) * (n_field - 1)).astype(int)
    field_idx_map[dist == 0] = 0
    angle_map = np.degrees(np.arctan2(rel[..., 1], rel[..., 0]))
    angle_map = (angle_map + 360) % 360
    angle_idx_map = ((angle_map / 360) * n_angle).astype(int) % n_angle
    return table[field_idx_map, angle_idx_map]


def _reference_lookup_patch(table, top, left, patch_h=256, patch_w=256, H=1280, W=1920):
    n_field, n_angle, feat_dim = table.shape
    center = np.array([H // 2, W // 2])
    max_dist = np.linalg.norm(center)
    yy, xx = np.meshgrid(
        np.arange(top, top + patch_h), np.arange(left, left + patch_w), indexing="ij"
    )
    rel = np.stack([yy - center[0], xx - center[1]], axis=-1)
    dist = np.linalg.norm(rel, axis=-1)
    field_idx_map = ((dist / max_dist) * (n_field - 1)).astype(int)
    field_idx_map[dist == 0] = 0
    angle_map = np.degrees(np.arctan2(rel[..., 1], rel[..., 0]))
    angle_map = (angle_map + 360) % 360
    angle_idx_map = ((angle_map / 360) * n_angle).astype(int) % n_angle
    return table[field_idx_map, angle_idx_map]


class TestPolarMapping:
    def test_full_frame_matches_reference(self):
        table = np.random.RandomState(0).randn(64, 48, 5).astype(np.float32)
        ours = table_to_map(table, 1280, 1920)
        theirs = _reference_restore_psfmap(table, 1280, 1920)
        assert np.array_equal(ours, theirs)

    @pytest.mark.parametrize("top,left,size", [(0, 0, 64), (512, 900, 256), (1024, 1664, 256)])
    def test_patch_matches_reference(self, top, left, size):
        table = np.random.RandomState(1).randn(64, 48, 3).astype(np.float32)
        ours = table_to_map_patch(table, top, left, size, size, 1280, 1920)
        theirs = _reference_lookup_patch(table, top, left, size, size, 1280, 1920)
        assert np.array_equal(ours, theirs)

    def test_centre_is_field_zero_and_corner_is_last(self):
        table = np.arange(64 * 48).reshape(64, 48, 1).astype(np.float32)
        m = table_to_map(table, 1280, 1920)
        assert m[640, 960, 0] // 48 == 0
        assert m[0, 0, 0] // 48 == 63

    def test_torch_and_numpy_agree(self):
        table = torch.randn(64, 48, 4)
        a = table_to_map(table, 256, 384).numpy()
        b = table_to_map(table.numpy(), 256, 384)
        assert np.array_equal(a, b)


def canonical(params_or_table):
    """Fold a fixture table to the one-sided form the metrics operate on."""
    return fold_sfr(params_or_table, 64)


class TestMTF50:
    def test_matches_analytic_gaussian(self):
        """For a Gaussian PSF, MTF = 0.5 at f = sqrt(ln2/2)/(pi*sigma)."""
        rng = np.random.default_rng(0)
        table = canonical(torch.stack([descriptor_table(sample_lens(rng)) for _ in range(4)]))
        sigma = table[..., 32:].mean(-1) / FWHM_PER_SIGMA
        analytic = math.sqrt(math.log(2) / 2) / (math.pi * sigma)
        got = mtf50(table[..., :32])
        below_nyquist = analytic < 0.49
        assert (got - analytic)[below_nyquist].abs().max() < 1e-3

    def test_soft_agrees_with_hard(self):
        rng = np.random.default_rng(1)
        table = canonical(torch.stack([descriptor_table(sample_lens(rng)) for _ in range(4)]))
        hard = mtf50(table[..., :32])
        soft = soft_mtf50(table[..., :32], tau=0.02)
        assert (soft - hard).abs().mean() < 0.01

    def test_soft_is_differentiable(self):
        raw = torch.rand(2, 64, requires_grad=True)
        curve = raw.sort(dim=-1, descending=True).values
        soft_mtf50(curve).sum().backward()
        assert raw.grad is not None and raw.grad.abs().sum() > 0

    def test_saturates_at_nyquist_for_perfect_lens(self):
        perfect = torch.ones(1, 1, 64)
        assert torch.allclose(mtf50(perfect), torch.tensor(0.5))

    def test_monotone_in_blur(self):
        """More blur must give a lower MTF50 -- the metric must not be inverted."""
        rng = np.random.default_rng(2)
        params = sample_lens(rng)
        table = canonical(descriptor_table(params))
        profile = mtf50(table[..., :32]).mean(dim=-1)
        assert profile[0] > profile[-1]


class TestChromaticDescriptor:
    def test_scene_cancels_in_the_chroma_ratio(self):
        """The R-minus-G log spectrum must depend on the optics, not the scene."""
        cfg = FeatureConfig(n_rho=24, n_theta=8)
        sigma_r, sigma_g = 2.2, 1.1
        estimates = []
        for seed in range(4):
            rng = np.random.default_rng(seed)
            scene = synth_scene(128, 128, rng).mean(-1)
            grey = torch.from_numpy(scene).view(1, 1, 128, 128).repeat(1, 3, 1, 1)
            r = _blur_uniform(grey, sigma_r)[:, 0:1]
            g = _blur_uniform(grey, sigma_g)[:, 0:1]
            patch = torch.cat([r, g, g], dim=1)
            spec = polar_log_spectrum(patch, cfg)
            ratio = spec[:, 0] - spec[:, 1]
            ratio = ratio - ratio[:, cfg.anchor_bin : cfg.anchor_bin + 1, :]
            estimates.append(ratio.mean(dim=-1)[0])
        stack = torch.stack(estimates)
        # Different scenes, same optics -> the estimate must barely move.
        assert stack.std(dim=0)[:12].max() < 0.1

    def test_matches_analytic_where_the_signal_survives(self):
        """log-power ratio = 2 (log MTF_R - log MTF_G) below the noise floor."""
        cfg = FeatureConfig(n_rho=24, n_theta=8)
        sigma_r, sigma_g = 2.2, 1.1
        rng = np.random.default_rng(0)
        scene = synth_scene(128, 128, rng).mean(-1)
        grey = torch.from_numpy(scene).view(1, 1, 128, 128).repeat(1, 3, 1, 1)
        patch = torch.cat(
            [_blur_uniform(grey, sigma_r)[:, 0:1], _blur_uniform(grey, sigma_g)[:, 0:1],
             _blur_uniform(grey, sigma_g)[:, 0:1]], dim=1
        )
        spec = polar_log_spectrum(patch, cfg)
        ratio = spec[:, 0] - spec[:, 1]
        ratio = (ratio - ratio[:, cfg.anchor_bin : cfg.anchor_bin + 1, :]).mean(dim=-1)[0]
        freqs = (np.arange(cfg.n_rho) + 0.5) / cfg.n_rho * 0.5
        analytic = -2 * math.pi**2 * (sigma_r**2 - sigma_g**2) * freqs**2
        analytic = 2.0 * (analytic - analytic[cfg.anchor_bin])  # log-power = 2 log-amplitude
        keep = slice(0, 10)
        assert np.abs(ratio.numpy()[keep] - analytic[keep]).max() < 0.6

    def test_descriptor_dim_matches_output(self):
        cfg = FeatureConfig()
        patches = torch.rand(3, 3, 64, 64)
        assert spectral_descriptor(patches, cfg).shape == (3, descriptor_dim(cfg))

    def test_dropping_chroma_shrinks_the_descriptor(self):
        with_chroma = descriptor_dim(FeatureConfig(use_chroma_ratio=True))
        without = descriptor_dim(FeatureConfig(use_chroma_ratio=False))
        assert without < with_chroma


class TestBasis:
    @pytest.fixture(scope="class")
    def tables(self):
        rng = np.random.default_rng(5)
        return [canonical(descriptor_table(sample_lens(rng))) for _ in range(60)]

    def test_round_trip_is_accurate(self, tables):
        arrays = fit_basis(tables, rank_feat=8, rank_table=24, verbose=False)
        basis = TableBasis(arrays, BasisConfig())
        basis.set_semantics(32)
        stacked = torch.stack(tables[:8])
        err = (basis.residual_table(stacked) - stacked).abs()
        assert err[..., :32].mean() < 0.01
        assert err[..., 32:].mean() < 0.3

    def test_encode_decode_are_inverse_on_coefficients(self, tables):
        arrays = fit_basis(tables, rank_feat=8, rank_table=24, verbose=False)
        basis = TableBasis(arrays, BasisConfig())
        basis.set_semantics(32)
        stacked = torch.stack(tables[:6])
        coefs = basis.encode(stacked)
        assert torch.allclose(basis.encode(basis.decode(coefs)), coefs, atol=1e-3)

    def test_random_basis_is_worse(self, tables):
        arrays = fit_basis(tables, rank_feat=8, rank_table=24, verbose=False)
        stacked = torch.stack(tables[:8])
        fitted = TableBasis(arrays, BasisConfig())
        fitted.set_semantics(64)
        rand = TableBasis(randomise(arrays), BasisConfig())
        rand.set_semantics(64)
        good = (fitted.residual_table(stacked) - stacked).abs().mean()
        bad = (rand.residual_table(stacked) - stacked).abs().mean()
        assert good < bad

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    def test_cpu_tables_roundtrip_after_moving_to_basis_device(self, tables):
        """Mirrors the Colab eval crash: basis on CUDA, tables still on CPU."""
        arrays = fit_basis(tables, rank_feat=8, rank_table=24, verbose=False)
        basis = TableBasis(arrays, BasisConfig()).cuda()
        stacked = torch.stack(tables[:4])
        aligned = stacked.to(device=basis.feat_mean.device, dtype=basis.feat_mean.dtype)
        out = basis.residual_table(aligned)
        assert out.device == basis.feat_mean.device
        assert out.shape == stacked.shape

    def test_monotone_projection_enforces_non_increasing(self, tables):
        arrays = fit_basis(tables, rank_feat=8, rank_table=24, verbose=False)
        basis = TableBasis(arrays, BasisConfig(monotone_sfr=True, clamp_sfr=True))
        basis.set_semantics(32)
        noisy = torch.stack(tables[:4]) + 0.2 * torch.randn(4, 64, 48, 35)
        out = basis.project(noisy)
        diffs = out[..., 1:32] - out[..., :31]
        assert diffs.max() <= 1e-6
        assert out[..., :32].min() >= 0.0 and out[..., :32].max() <= 1.0


class TestSplit:
    def test_no_lens_appears_in_two_splits(self):
        split = make_split([f"lens{i:04d}" for i in range(500)], 0.8, 0.1, 0.1, seed=3)
        train, val, test = set(split["train"]), set(split["val"]), set(split["test"])
        assert not (train & val) and not (train & test) and not (val & test)
        assert len(train | val | test) == 500

    def test_is_deterministic(self):
        names = [f"lens{i}" for i in range(97)]
        assert make_split(names, 0.8, 0.1, 0.1, seed=1) == make_split(names, 0.8, 0.1, 0.1, seed=1)

    def test_tiny_libraries_still_get_eval_lenses(self):
        split = make_split([f"l{i}" for i in range(5)], 0.9, 0.05, 0.05, seed=0)
        assert split["val"] and split["test"]


class TestAzimuthalOrders:
    def test_constant_field_has_no_asymmetry(self):
        field = torch.ones(1, 64, 48) * 0.2
        assert azimuthal_orders(field).abs().max() < 1e-5

    def test_recovers_a_planted_first_order(self):
        angles = torch.arange(48) * (2 * math.pi / 48)
        field = (0.2 + 0.05 * torch.cos(angles)).expand(1, 64, 48)
        amp = azimuthal_orders(field, orders=(1,))
        assert abs(float(amp.mean()) - 0.05) < 1e-3


class TestConfig:
    def test_overrides_apply(self):
        cfg = load_config(None, ["train.batch_size=3", "model.dim=64", "features.use_chroma_ratio=false"])
        assert cfg.train.batch_size == 3 and cfg.model.dim == 64
        assert cfg.features.use_chroma_ratio is False

    def test_unknown_key_is_rejected(self):
        with pytest.raises(KeyError):
            load_config(None, ["model.not_a_field=1"])

    def test_default_yaml_loads(self):
        cfg = load_config(Path(__file__).resolve().parents[1] / "configs/default.yaml")
        assert cfg.data.n_feat == cfg.data.n_sfr + cfg.data.n_fwhm


class TestSpearman:
    def test_perfect_monotone_relation(self):
        a = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        b = torch.tensor([[10.0, 20.0, 31.0, 44.0]])
        assert float(spearman(a, b)) > 0.999

    def test_reversed_relation(self):
        a = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        assert float(spearman(a, -a)) < -0.999


class TestLoaderContract:
    """A loader used for evaluation must terminate, whatever split it reads."""

    def test_probe_loader_signature_exposes_training_flag(self):
        import inspect

        from lensprobe.pipeline import probe_loader

        params = inspect.signature(probe_loader).parameters
        assert "training" in params
        # Default None means "infer from split"; the caller can override it, which
        # is what makes evaluating on the train lenses possible at all.
        assert params["training"].default is None


class TestPlantedDefect:
    """The perturbation used for defect detection must be physically exact."""

    def test_cascaded_blur_multiplies_the_mtf(self):
        """A second Gaussian blur multiplies MTFs, so the label is exact."""
        from lensprobe.asymmetry import defect_sigma, perturb_table
        from lensprobe.synth import FWHM_PER_SIGMA

        rng = np.random.default_rng(11)
        table = canonical(descriptor_table(sample_lens(rng)))
        amp, order, phase = 2.0, 1, 0.7
        out = perturb_table(table, 32, amp, order, phase)

        n_field, n_angle = table.shape[0], table.shape[1]
        r = np.linspace(0.0, 1.0, n_field)
        phi = (np.arange(n_angle) + 0.5) * (2 * math.pi / n_angle)
        rr, pp = np.meshgrid(r, phi, indexing="ij")
        sigma = defect_sigma(rr, pp, amp, order, phase)
        freqs = np.linspace(0, 0.5, 32)
        expected = table[..., :32].numpy() * np.exp(
            -2 * math.pi**2 * (sigma[..., None] ** 2) * freqs**2
        )
        assert np.allclose(out[..., :32].numpy(), expected, atol=1e-6)

        # widths add in quadrature
        base = table[..., 32:].numpy() / FWHM_PER_SIGMA
        expected_fwhm = np.sqrt(base**2 + sigma[..., None] ** 2) * FWHM_PER_SIGMA
        assert np.allclose(out[..., 32:].numpy(), expected_fwhm, atol=1e-4)

    def test_defect_vanishes_on_axis_and_grows_outward(self):
        from lensprobe.asymmetry import defect_sigma

        phi = np.array([0.0, 1.0, 2.0])
        assert np.allclose(defect_sigma(np.zeros(3), phi, 3.0, 1, 0.0), 0.0)
        inner = defect_sigma(np.full(3, 0.3), phi, 3.0, 1, 0.0)
        outer = defect_sigma(np.full(3, 1.0), phi, 3.0, 1, 0.0)
        assert (outer >= inner).all() and outer.max() > 0

    def test_planting_raises_the_asymmetry_statistic(self):
        from lensprobe.asymmetry import asymmetry_score, perturb_table

        rng = np.random.default_rng(12)
        table = canonical(descriptor_table(sample_lens(rng)))
        clean = asymmetry_score(table, 32)
        planted = asymmetry_score(perturb_table(table, 32, 3.0, 1, 0.0), 32)
        assert planted > clean

    def test_roc_auc_and_detection_rate_behave(self):
        from lensprobe.asymmetry import detection_rate, roc_auc

        neg = np.linspace(0.0, 1.0, 100)
        assert abs(roc_auc(neg + 5.0, neg) - 1.0) < 1e-9
        assert abs(roc_auc(neg, neg) - 0.5) < 0.02
        assert detection_rate(neg + 5.0, neg, 0.05) == 1.0


class TestEvaluationTerminates:
    def test_evaluate_split_forces_a_terminating_loader(self):
        """Evaluating on the train split must not inherit the endless sampler."""
        src = Path(__file__).resolve().parents[1] / "lensprobe/evaluate.py"
        text = src.read_text(encoding="utf-8")
        assert "training=False" in text

    def test_ceiling_is_computed_before_model_moves_to_device(self):
        """basis is a submodule; model.to(cuda) would otherwise desync GT tables."""
        src = Path(__file__).resolve().parents[1]
        evaluate = (src / "lensprobe/evaluate.py").read_text(encoding="utf-8")
        pipeline = (src / "lensprobe/pipeline.py").read_text(encoding="utf-8")
        call = "ceiling = basis_ceiling(ctx, basis, split, names=lenses)"
        assert call in evaluate
        assert evaluate.index(call) < evaluate.index(
            "model = build_model(cfg, basis, model_kind).to(device)"
        )
        assert "feat_mean.device" in pipeline


class TestDefectAugmentation:
    def test_planting_blurs_patches_and_perturbs_the_label(self):
        import random as _random

        from lensprobe.config import load_config as _load
        from lensprobe.data import plant_defect
        from lensprobe.features import gradient_energy

        cfg = _load(None, ["patch.defect_prob=1.0", "patch.defect_amplitude=[4.0,4.0]",
                           "patch.defect_orders=[1]"])
        rng = np.random.default_rng(3)
        table = canonical(descriptor_table(sample_lens(rng)))
        patches = torch.from_numpy(
            np.stack([synth_scene(64, 64, rng).transpose(2, 0, 1) for _ in range(6)])
        ).float()
        # all at the corner and on the strong lobe, so the defect really applies
        coords = torch.stack([torch.ones(6), torch.zeros(6)], dim=-1)

        out, new_table = plant_defect(patches, coords, table, cfg, _random.Random(0))
        assert out.shape == patches.shape
        # blurring must reduce high-frequency energy
        assert float(gradient_energy(out).mean()) < float(gradient_energy(patches).mean())
        # and the label must degrade to match
        assert float(new_table[..., :32].mean()) < float(table[..., :32].mean())
        assert float(new_table[..., 32:].mean()) > float(table[..., 32:].mean())

    def test_on_axis_patches_are_untouched(self):
        import random as _random

        from lensprobe.config import load_config as _load
        from lensprobe.data import plant_defect

        cfg = _load(None, ["patch.defect_amplitude=[4.0,4.0]", "patch.defect_orders=[1]"])
        rng = np.random.default_rng(4)
        table = canonical(descriptor_table(sample_lens(rng)))
        patches = torch.rand(3, 3, 32, 32)
        coords = torch.stack([torch.zeros(3), torch.zeros(3)], dim=-1)  # r = 0
        out, _ = plant_defect(patches, coords, table, cfg, _random.Random(0))
        assert torch.allclose(out, patches)


class TestFixturePortability:
    def test_generated_config_loads_from_anywhere(self, tmp_path):
        """`synth --root <anywhere>` must produce a config that actually loads."""
        from lensprobe.synth import build_fixture

        root = tmp_path / "a" / "b" / "c"
        summary = build_fixture(
            root, n_lenses=3, images_per_lens=1, height=96, width=128, seed=0, verbose=False
        )
        cfg = load_config(summary["config"])
        assert Path(cfg.data.root).resolve() == root.resolve()
        # inherited from configs/default.yaml via the absolute `_base_`
        assert cfg.optim.lr > 0 and cfg.loss.asymmetry >= 0


class TestSfrLayout:
    """The two-sided convention is the single most consequential data fact."""

    def test_fold_averages_the_two_halves(self):
        curve = torch.tensor([[[1.0, 2.0, 3.0, 4.0, 9.0]]])  # 4 sfr dims + 1 tail
        out = fold_sfr(curve, 4)
        # pairs (index 1, index 2) -> 2.5 and (index 0, index 3) -> 2.5
        assert torch.allclose(out, torch.tensor([[[2.5, 2.5, 9.0]]]))

    def test_fold_is_identity_for_one_sided(self):
        curve = torch.rand(2, 3, 10)
        assert torch.equal(fold_sfr(curve, 7, "one_sided"), curve)

    def test_unfold_inverts_fold_on_a_symmetric_curve(self):
        rng = np.random.default_rng(9)
        table = descriptor_table(sample_lens(rng))  # emitted two-sided, hence symmetric
        assert torch.allclose(unfold_sfr(fold_sfr(table, 64), 32), table, atol=1e-6)

    def test_odd_two_sided_axis_is_rejected(self):
        with pytest.raises(ValueError):
            fold_sfr(torch.rand(1, 1, 8), 5)

    def test_unknown_layout_is_rejected(self):
        with pytest.raises(ValueError):
            fold_sfr(torch.rand(1, 1, 8), 4, "sideways")

    def test_folded_real_shaped_table_is_a_plausible_mtf(self):
        rng = np.random.default_rng(10)
        folded = fold_sfr(descriptor_table(sample_lens(rng)), 64)
        assert folded.shape[-1] == 35
        assert abs(float(folded[..., 0].mean()) - 1.0) < 1e-3      # DC
        assert float(folded[..., 31].mean()) < float(folded[..., 0].mean())  # decays


class TestSpannedZip:
    """The release ships an 81 GB four-volume archive that `unzip` mis-reads."""

    @staticmethod
    def _make_spanned(tmp_path, payload, volume_size=64):
        """Write a normal zip, then cut it into volumes the way a spanner would.

        Real spanned archives store offsets relative to each volume, which is the
        behaviour the reader must handle; a plain split of a single-volume zip
        keeps absolute offsets, so this exercises the concatenated-view path.
        """
        import zipfile

        single = tmp_path / "one.zip"
        with zipfile.ZipFile(single, "w", zipfile.ZIP_DEFLATED) as z:
            for name, data in payload.items():
                z.writestr(name, data)
        blob = single.read_bytes()
        parts = [blob[i : i + volume_size] for i in range(0, len(blob), volume_size)]
        names = []
        for i, chunk in enumerate(parts[:-1], start=1):
            p = tmp_path / f"split.z{i:02d}"
            p.write_bytes(chunk)
            names.append(p)
        last = tmp_path / "split.zip"
        last.write_bytes(parts[-1])
        return last

    def test_reads_members_across_volumes(self, tmp_path):
        from lensprobe.spanzip import SpannedZip

        payload = {f"dir/file{i:03d}.bin": bytes([i % 251]) * 300 for i in range(40)}
        last = self._make_spanned(tmp_path, payload, volume_size=1024)
        with SpannedZip.open(last) as z:
            assert len(z) == len(payload)
            for name, data in payload.items():
                assert z.read(name) == data

    def test_concat_view_is_seekable(self, tmp_path):
        from lensprobe.spanzip import ConcatFile

        a, b = tmp_path / "a", tmp_path / "b"
        a.write_bytes(b"0123456789")
        b.write_bytes(b"abcdefghij")
        f = ConcatFile([a, b])
        assert f.size == 20
        f.seek(8)
        assert f.read(4) == b"89ab"      # spans the volume boundary
        f.seek(-3, 2)
        assert f.read() == b"hij"
        f.close()

    def test_unknown_member_raises(self, tmp_path):
        from lensprobe.spanzip import SpannedZip

        last = self._make_spanned(tmp_path, {"x.txt": b"hello"}, volume_size=4096)
        with SpannedZip.open(last) as z:
            with pytest.raises(KeyError):
                z.read("nope.txt")


class TestLensNameNormalisation:
    """Real lens names contain dots; `Path.stem` mangles them."""

    @staticmethod
    def _lib(tmp_path, names):
        from lensprobe.lenslib import LensLib

        for n in names:
            torch.save(torch.zeros(2, 2, 3), tmp_path / f"{n}.pth")
        return LensLib(tmp_path, (2, 2, 3), cache_size=0)

    def test_dotted_names_survive_a_round_trip(self, tmp_path):
        names = ["all_rms0.008_idx0", "all_rms0.199_idx9888",
                 "piece2_fov30_fnum3.0_aper0_rms0.0913_idx91"]
        lib = self._lib(tmp_path, names)
        assert sorted(lib.names) == sorted(names)
        for n in names:
            # normalising an already-normalised key must be a no-op ...
            assert lib.normalise(n) == n
            # ... and a label's ".pth" form must map to the same key
            assert lib.normalise(f"{n}.pth") == n
            assert n in lib and f"{n}.pth" in lib
            lib.load(n)

    def test_distinct_dotted_names_do_not_collide(self, tmp_path):
        # These share a "Path.stem" of "all_rms0" -- the bug this guards against.
        names = ["all_rms0.1_idx1", "all_rms0.2_idx2"]
        lib = self._lib(tmp_path, names)
        assert lib.normalise(names[0]) != lib.normalise(names[1])

    def test_paths_and_integers_still_resolve(self, tmp_path):
        lib = self._lib(tmp_path, ["lens_00000007_psf_sfr", "all_rms0.5_idx3"])
        assert lib.normalise("/some/dir/all_rms0.5_idx3.pth") == "all_rms0.5_idx3"
        assert lib.normalise("7") == "lens_00000007_psf_sfr"
        assert lib.normalise(7) == "lens_00000007_psf_sfr"


class TestBasisSpan:
    """What the output basis *cannot* represent is as important as what it can.

    The released labels are exactly 180-degree periodic in azimuth, so every odd
    azimuthal order is identically zero in the training tables.  A basis fitted
    on them therefore has no odd-order component in its span, and a
    basis-constrained estimator can never output one -- which is why planted
    decentre-like defects were undetectable.  These tests pin that property down
    so it cannot silently change, and check the opt-in escape hatch.
    """

    @staticmethod
    def _periodic_tables(n=24, n_field=16, n_angle=48, n_sfr=32):
        """Tables that are 180-degree periodic, like the real release."""
        rng = np.random.default_rng(4)
        r = np.linspace(0, 1, n_field)[:, None]
        phi = (np.arange(n_angle) + 0.5) * (2 * math.pi / n_angle)
        freqs = np.linspace(0, 0.5, n_sfr)
        tables = []
        for _ in range(n):
            # only even orders -> exactly 180-degree periodic
            sigma = (
                rng.uniform(0.6, 1.4)
                + rng.uniform(1.0, 4.0) * r**2
                + rng.uniform(0.0, 0.5) * r**2 * np.cos(4 * (phi[None, :] - rng.uniform(0, 1)))
            )
            mtf = np.exp(-2 * math.pi**2 * (sigma[..., None] ** 2) * freqs**2)
            tail = np.repeat(sigma[..., None], 3, axis=-1) * 0.1
            tables.append(torch.from_numpy(np.concatenate([mtf, tail], -1).astype(np.float32)))
        return tables

    def test_fitted_basis_cannot_represent_an_odd_order(self):
        from lensprobe.asymmetry import perturb_table
        from lensprobe.metrics import azimuthal_orders

        tables = self._periodic_tables()
        arrays = fit_basis(tables, rank_feat=6, rank_table=16, verbose=False)
        basis = TableBasis(arrays, BasisConfig())
        basis.set_semantics(32)

        planted = torch.stack([perturb_table(t, 32, 3.0, 1, 0.4) for t in tables[:6]])
        survived = basis.residual_table(planted)
        before = float(azimuthal_orders(mtf50(planted[..., :32]), (1,)).mean())
        after = float(azimuthal_orders(mtf50(survived[..., :32]), (1,)).mean())
        assert before > 1e-4, "the planted defect should carry order-1 energy"
        assert after < 0.02 * before, (
            f"order-1 energy should be annihilated by the fitted span, got {after / before:.3f}"
        )

    def test_harmonic_augmentation_restores_the_odd_order(self):
        from lensprobe.asymmetry import perturb_table
        from lensprobe.basis import augment_with_harmonics
        from lensprobe.metrics import azimuthal_orders

        tables = self._periodic_tables()
        arrays = fit_basis(tables, rank_feat=6, rank_table=16, verbose=False)
        augmented = augment_with_harmonics(arrays, (1,), verbose=False)
        basis = TableBasis(augmented, BasisConfig())
        basis.set_semantics(32)

        planted = torch.stack([perturb_table(t, 32, 3.0, 1, 0.4) for t in tables[:6]])
        survived = basis.residual_table(planted)
        before = float(azimuthal_orders(mtf50(planted[..., :32]), (1,)).mean())
        after = float(azimuthal_orders(mtf50(survived[..., :32]), (1,)).mean())
        assert after > 0.2 * before, "augmentation should make order-1 representable"
        assert augmented.table_vecs.shape[1] > arrays.table_vecs.shape[1]

    def test_augmentation_preserves_the_fitted_subspace(self):
        """The escape hatch must not degrade ordinary reconstruction."""
        from lensprobe.basis import augment_with_harmonics

        tables = self._periodic_tables()
        arrays = fit_basis(tables, rank_feat=6, rank_table=16, verbose=False)
        stacked = torch.stack(tables[:8])

        plain = TableBasis(arrays, BasisConfig()); plain.set_semantics(32)
        aug = TableBasis(augment_with_harmonics(arrays, (1, 2), verbose=False), BasisConfig())
        aug.set_semantics(32)

        err_plain = float((plain.residual_table(stacked) - stacked).abs().mean())
        err_aug = float((aug.residual_table(stacked) - stacked).abs().mean())
        assert err_aug <= err_plain * 1.05

    def test_no_orders_requested_is_a_no_op(self):
        from lensprobe.basis import augment_with_harmonics

        arrays = fit_basis(self._periodic_tables(), rank_feat=6, rank_table=16, verbose=False)
        assert augment_with_harmonics(arrays, (), verbose=False) is arrays


class TestAsymmetryMetricIsAlive:
    """A metric that is identically zero looks like a perfect score.

    The released labels are 180-degree periodic, so scoring azimuthal orders 1/2
    reports a constant 0.00000 no matter how wrong the prediction is.  The orders
    scored must be ones the data can actually carry.
    """

    @staticmethod
    def _periodic(n=4, n_field=16, n_angle=48, n_sfr=32, order=4, amp=0.4):
        rng = np.random.default_rng(7)
        r = np.linspace(0, 1, n_field)[:, None]
        phi = (np.arange(n_angle) + 0.5) * (2 * math.pi / n_angle)
        freqs = np.linspace(0, 0.5, n_sfr)
        out = []
        for _ in range(n):
            sigma = 0.8 + 3.0 * r**2 + amp * r**2 * np.cos(order * phi[None, :])
            mtf = np.exp(-2 * math.pi**2 * (sigma[..., None] ** 2) * freqs**2)
            tail = np.repeat(sigma[..., None], 3, -1) * 0.1
            out.append(torch.from_numpy(np.concatenate([mtf, tail], -1).astype(np.float32)))
        return torch.stack(out)

    def test_orders_1_2_are_dead_on_periodic_data(self):
        from lensprobe.metrics import table_metrics

        gt = self._periodic()
        pred = self._periodic(amp=0.0)  # asymmetry completely wrong
        dead = table_metrics(pred, gt, 32, asym_orders=(1, 2))["asym_mae"]
        # Not bit-zero: 180-degree periodicity holds to float precision (the real
        # release residual is 6e-8). Five orders below the live value is dead.
        assert dead < 1e-6

    def test_order_4_detects_the_same_error(self):
        from lensprobe.metrics import table_metrics

        gt = self._periodic()
        pred = self._periodic(amp=0.0)
        live = table_metrics(pred, gt, 32, asym_orders=(4,))["asym_mae"]
        assert live > 1e-4

    def test_metric_reports_its_own_scale(self):
        """`asym_orders` exposes the ground-truth amplitude, so a dead metric shows."""
        from lensprobe.metrics import table_metrics

        gt = self._periodic()
        assert table_metrics(gt, gt, 32, asym_orders=(1, 2))["asym_orders"] < 1e-6
        assert table_metrics(gt, gt, 32, asym_orders=(4,))["asym_orders"] > 1e-4


class TestReportVerdictUsesLiveOrders:
    """A verdict computed on a structurally-zero order is always 'nominal'."""

    @staticmethod
    def _table(order=4, amp=0.9, n_field=16, n_angle=48, n_sfr=32):
        r = np.linspace(0, 1, n_field)[:, None]
        phi = (np.arange(n_angle) + 0.5) * (2 * math.pi / n_angle)
        freqs = np.linspace(0, 0.5, n_sfr)
        sigma = 0.8 + 3.0 * r**2 + amp * r**2 * np.cos(order * phi[None, :])
        mtf = np.exp(-2 * math.pi**2 * (sigma[..., None] ** 2) * freqs**2)
        tail = np.repeat(sigma[..., None], 3, -1) * 0.1
        return torch.from_numpy(np.concatenate([mtf, tail], -1).astype(np.float32))

    def test_dead_orders_always_say_nominal(self):
        from lensprobe.report import optical_summary

        table = self._table(order=4, amp=0.9)  # strongly asymmetric at order 4
        summary = optical_summary(table, 32, asym_orders=(1, 2))
        assert summary["verdict"] == "nominal"

    def test_live_order_catches_the_same_lens(self):
        from lensprobe.report import optical_summary

        table = self._table(order=4, amp=0.9)
        summary = optical_summary(table, 32, asym_orders=(4, 8))
        assert summary["verdict"] == "asymmetric"
        assert summary["asymmetry_orders"] == [4, 8]
        assert any("order-4" in r for r in summary["verdict_reasons"])

    def test_a_symmetric_lens_stays_nominal_on_live_orders(self):
        from lensprobe.report import optical_summary

        summary = optical_summary(self._table(order=4, amp=0.0), 32, asym_orders=(4, 8))
        assert summary["verdict"] == "nominal"


class TestRetrievalDeviceContract:
    """Predictions accumulate on CPU while the gallery may live anywhere.

    `torch.cdist` raises on a device mismatch, and that crash only appears on a
    GPU machine at the first validation -- hours into a run.  `retrieval_metrics`
    therefore normalises devices itself, and this pins that behaviour plus the
    dtype coercion that comes with it.
    """

    def test_gallery_is_moved_to_the_prediction_device(self):
        from lensprobe.metrics import retrieval_metrics

        src = Path(__file__).resolve().parents[1] / "lensprobe/metrics.py"
        assert ".to(p.device)" in src.read_text(encoding="utf-8")

        gallery = torch.randn(6, 4, 3, 5)
        names = [f"lens{i}" for i in range(6)]
        # a caller-style mixed dtype, as happens after AMP
        pred = gallery.clone().to(torch.float64)
        out = retrieval_metrics(pred, gallery, names, names)
        assert out["recall@1"] == 1.0

    def test_unknown_true_names_do_not_crash(self):
        from lensprobe.metrics import retrieval_metrics

        gallery = torch.randn(4, 4, 3, 5)
        out = retrieval_metrics(
            gallery.clone(), gallery, [f"l{i}" for i in range(4)], ["not-in-gallery"] * 4
        )
        assert math.isnan(out["recall@1"])


class TestAsymmetryScoreOrders:
    """Third place the dead-orders trap can hide: the defect ROC statistic."""

    @staticmethod
    def _table(order=4, amp=0.9, n_field=16, n_angle=48, n_sfr=32):
        r = np.linspace(0, 1, n_field)[:, None]
        phi = (np.arange(n_angle) + 0.5) * (2 * math.pi / n_angle)
        freqs = np.linspace(0, 0.5, n_sfr)
        sigma = 0.8 + 3.0 * r**2 + amp * r**2 * np.cos(order * phi[None, :])
        mtf = np.exp(-2 * math.pi**2 * (sigma[..., None] ** 2) * freqs**2)
        tail = np.repeat(sigma[..., None], 3, -1) * 0.1
        return torch.from_numpy(np.concatenate([mtf, tail], -1).astype(np.float32))

    def test_dead_orders_score_zero_on_a_defective_lens(self):
        from lensprobe.asymmetry import asymmetry_score

        assert asymmetry_score(self._table(order=4, amp=0.9), 32, orders=(1, 2)) < 1e-6

    def test_live_orders_separate_defective_from_clean(self):
        from lensprobe.asymmetry import asymmetry_score

        bad = asymmetry_score(self._table(order=4, amp=0.9), 32, orders=(4, 8))
        good = asymmetry_score(self._table(order=4, amp=0.0), 32, orders=(4, 8))
        assert bad > 10 * max(good, 1e-9)

    def test_score_grows_with_planted_amplitude(self):
        from lensprobe.asymmetry import asymmetry_score, perturb_table

        base = self._table(order=4, amp=0.0)
        scores = [
            asymmetry_score(perturb_table(base, 32, a, 4, 0.0), 32, orders=(4, 8))
            for a in (0.0, 1.0, 3.0)
        ]
        assert scores[0] < scores[1] < scores[2]
