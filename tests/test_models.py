"""Shape and behaviour tests for the networks and the training objectives."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lensprobe.basis import TableBasis, fit_basis  # noqa: E402
from lensprobe.config import BasisConfig, load_config  # noqa: E402
from lensprobe.losses import ProbeLoss, supervised_contrastive  # noqa: E402
from lensprobe.models import LensProbeNet, MeanTableBaseline, RidgeBaseline, build_model  # noqa: E402
from lensprobe.polar import expand_compressed, table_to_map_patch  # noqa: E402
from lensprobe.restorer import build_restorer  # noqa: E402
from lensprobe.synth import descriptor_table, sample_lens  # noqa: E402

N_FIELD, N_ANGLE, N_FEAT, N_SFR = 16, 12, 19, 16


@pytest.fixture(scope="module")
def setup():
    cfg = load_config(
        None,
        [
            f"data.n_field={N_FIELD}",
            f"data.n_angle={N_ANGLE}",
            f"data.n_feat={N_FEAT}",
            f"data.n_sfr={N_SFR}",
            "data.n_fwhm=3",
            # exercise the one-sided path here; test_core covers two-sided
            "data.sfr_layout=one_sided",
            # the fixture carries order-1/2 azimuthal structure; the real
            # release does not (it is 180-degree periodic), which is why the
            # shipped default is (4, 8)
            "loss.asymmetry_orders=[1,2]",
            "model.dim=48",
            "model.patch_stem_dim=24",
            "model.n_layers=2",
            "model.n_heads=4",
            "model.n_field_queries=3",
            "model.embed_dim=16",
            "features.n_rho=8",
            "features.n_theta=4",
        ],
    )
    rng = np.random.default_rng(0)
    tables = [
        descriptor_table(sample_lens(rng), N_FIELD, N_ANGLE, N_SFR, 3, "one_sided")
        for _ in range(40)
    ]
    arrays = fit_basis(tables, rank_feat=6, rank_table=12, verbose=False)
    basis = TableBasis(arrays, BasisConfig())
    basis.set_semantics(N_SFR)
    return cfg, basis, tables


def _batch(n_batch=3, n_patch=6, size=64):
    patches = torch.rand(n_batch, n_patch, 3, size, size)
    coords = torch.stack(
        [torch.rand(n_batch, n_patch), torch.rand(n_batch, n_patch) * 6.28], dim=-1
    )
    return patches, coords


class TestEstimator:
    def test_forward_shapes(self, setup):
        cfg, basis, _ = setup
        model = LensProbeNet(cfg, basis)
        patches, coords = _batch()
        out = model(patches, coords)
        assert out["table"].shape == (3, N_FIELD, N_ANGLE, N_FEAT)
        assert out["coefs"].shape == (3, basis.rank)
        assert out["logvar"].shape == (3, basis.rank)
        assert out["embed"].shape == (3, cfg.model.embed_dim)
        assert torch.allclose(out["embed"].norm(dim=-1), torch.ones(3), atol=1e-5)

    def test_is_permutation_invariant_over_the_patch_set(self, setup):
        """The patches are a set: shuffling them must not change the estimate."""
        cfg, basis, _ = setup
        model = LensProbeNet(cfg, basis).eval()
        patches, coords = _batch(n_batch=1, n_patch=8)
        with torch.no_grad():
            a = model(patches, coords)["table"]
            perm = torch.randperm(8)
            b = model(patches[:, perm], coords[:, perm])["table"]
        assert torch.allclose(a, b, atol=1e-4)

    def test_responds_to_the_patch_content(self, setup):
        cfg, basis, _ = setup
        model = LensProbeNet(cfg, basis).eval()
        patches, coords = _batch(n_batch=1, n_patch=6)
        with torch.no_grad():
            a = model(patches, coords)["table"]
            b = model(torch.rand_like(patches), coords)["table"]
        assert not torch.allclose(a, b, atol=1e-4)

    def test_uncertainty_propagates_to_a_field_map(self, setup):
        cfg, basis, _ = setup
        model = LensProbeNet(cfg, basis)
        patches, coords = _batch()
        out = model(patches, coords)
        sigma = model.table_sigma(out["coefs"], out["logvar"])
        assert sigma.shape == (3, N_FIELD, N_ANGLE)
        assert (sigma >= 0).all()

    def test_mtf50_sigma_is_in_cycles_per_pixel(self, setup):
        """Coverage is only meaningful if sigma shares MTF50's units."""
        cfg, basis, _ = setup
        model = LensProbeNet(cfg, basis)
        patches, coords = _batch()
        out = model(patches, coords)
        sigma = model.mtf50_sigma(out["coefs"], out["logvar"], n_samples=8)
        assert sigma.shape == (3, N_FIELD, N_ANGLE)
        assert (sigma >= 0).all()
        # MTF50 itself lives in [0, 0.5], so its std cannot exceed that range.
        assert float(sigma.max()) <= 0.5

    def test_mtf50_sigma_grows_with_predicted_variance(self, setup):
        cfg, basis, _ = setup
        model = LensProbeNet(cfg, basis)
        coefs = torch.zeros(2, basis.rank)
        torch.manual_seed(0)
        low = model.mtf50_sigma(coefs, torch.full_like(coefs, -6.0), n_samples=32).mean()
        torch.manual_seed(0)
        high = model.mtf50_sigma(coefs, torch.full_like(coefs, 0.0), n_samples=32).mean()
        assert float(high) > float(low)

    def test_ablations_change_the_parameter_count(self, setup):
        cfg, basis, _ = setup
        full = sum(p.numel() for p in LensProbeNet(cfg, basis).parameters())
        cfg_no_pixels = load_config(None, [])
        for section in ("data", "model", "features"):
            setattr(cfg_no_pixels, section, getattr(cfg, section))
        cfg_no_pixels.features.use_pixel_branch = False
        reduced = sum(p.numel() for p in LensProbeNet(cfg_no_pixels, basis).parameters())
        cfg_no_pixels.features.use_pixel_branch = True  # restore the shared object
        assert reduced < full

    def test_no_layers_falls_back_to_mean_pooling(self, setup):
        cfg, basis, _ = setup
        cfg.model.n_layers = 0
        model = LensProbeNet(cfg, basis)
        patches, coords = _batch()
        assert model(patches, coords)["table"].shape == (3, N_FIELD, N_ANGLE, N_FEAT)
        cfg.model.n_layers = 2


class TestBaselines:
    def test_mean_baseline_predicts_the_basis_mean(self, setup):
        cfg, basis, _ = setup
        model = MeanTableBaseline(basis)
        patches, coords = _batch()
        out = model(patches, coords)
        assert out["table"].shape == (3, N_FIELD, N_ANGLE, N_FEAT)
        assert torch.allclose(out["table"][0], out["table"][1])

    def test_ridge_fits_and_predicts(self, setup):
        cfg, basis, tables = setup
        model = RidgeBaseline(cfg, basis, n_bins=3)
        patches, coords = _batch(n_batch=8, n_patch=6)
        feats = model.features(patches, coords)
        targets = basis.encode(torch.stack(tables[:8]))
        model.fit(feats, targets, alpha=1.0)
        assert model.fitted
        assert model(patches, coords)["table"].shape == (8, N_FIELD, N_ANGLE, N_FEAT)

    def test_build_model_dispatch(self, setup):
        cfg, basis, _ = setup
        assert isinstance(build_model(cfg, basis, "lensprobe"), LensProbeNet)
        assert isinstance(build_model(cfg, basis, "mean"), MeanTableBaseline)
        assert isinstance(build_model(cfg, basis, "ridge"), RidgeBaseline)
        with pytest.raises(ValueError):
            build_model(cfg, basis, "nope")


class TestLosses:
    def test_probe_loss_is_finite_and_has_components(self, setup):
        cfg, basis, tables = setup
        model = LensProbeNet(cfg, basis)
        criterion = ProbeLoss(cfg, basis)
        patches, coords = _batch(n_batch=4)
        out = model(patches, coords)
        gt = torch.stack(tables[:4])
        lens_id = torch.tensor([0, 0, 1, 1])
        loss, logs = criterion(out, gt, lens_id)
        assert torch.isfinite(loss)
        for key in ("loss/table_l1", "loss/nll", "loss/mtf50", "loss/contrastive"):
            assert key in logs

    def test_a_perfect_prediction_scores_far_better_than_a_wrong_one(self, setup):
        """The exact table must sit near the objective's floor.

        It is not exactly zero: the differentiable MTF50 is a sigmoid-smoothed
        step, so it differs from the exact crossing by about one frequency bin
        even on a perfect prediction.  That offset is a property of the operator,
        not a modelling error, so the test compares against a perturbed
        prediction rather than against a hand-picked constant.
        """
        cfg, basis, tables = setup
        criterion = ProbeLoss(cfg, basis)
        gt = torch.stack(tables[:4])
        exact = {"table": gt.clone(), "coefs": basis.encode(gt)}
        wrong_table = gt + 0.05 * torch.randn_like(gt)
        wrong = {"table": wrong_table, "coefs": basis.encode(wrong_table)}

        good, good_logs = criterion(exact, gt)
        bad, _ = criterion(wrong, gt)
        assert good_logs["loss/table_l1"] < 1e-5
        assert float(good) < 0.25 * float(bad)

    def test_asymmetry_term_penalises_a_flattened_field(self, setup):
        """Collapsing azimuthal structure must cost something.

        Averaging the table over azimuth leaves the rotationally symmetric part
        untouched, so the table L1 barely moves -- which is precisely why the
        asymmetry term exists.
        """
        cfg, basis, tables = setup
        criterion = ProbeLoss(cfg, basis)
        gt = torch.stack(tables[:4])
        flattened = gt.mean(dim=2, keepdim=True).expand_as(gt).contiguous()
        _, logs = criterion({"table": flattened, "coefs": basis.encode(flattened)}, gt)
        _, exact_logs = criterion({"table": gt.clone(), "coefs": basis.encode(gt)}, gt)
        assert logs["loss/asymmetry"] > 5 * exact_logs["loss/asymmetry"]

    def test_orders_the_data_lacks_produce_no_signal(self, setup):
        """Guards the real-data finding: odd orders are structurally zero there.

        Scoring an order the labels cannot express would optimise nothing, so the
        term must collapse rather than fabricate a gradient direction.
        """
        cfg, basis, tables = setup
        gt = torch.stack(tables[:4])
        flattened = gt.mean(dim=2, keepdim=True).expand_as(gt).contiguous()
        criterion = ProbeLoss(cfg, basis)
        _, present = criterion({"table": flattened, "coefs": basis.encode(flattened)}, gt)

        cfg.loss.asymmetry_orders = (16,)          # far above anything the fixture has
        _, absent = ProbeLoss(cfg, basis)({"table": flattened, "coefs": basis.encode(flattened)}, gt)
        cfg.loss.asymmetry_orders = (1, 2)
        assert absent["loss/asymmetry"] < present["loss/asymmetry"]

    def test_asymmetry_term_is_off_when_weighted_zero(self, setup):
        cfg, basis, tables = setup
        cfg.loss.asymmetry = 0.0
        criterion = ProbeLoss(cfg, basis)
        gt = torch.stack(tables[:4])
        _, logs = criterion({"table": gt.clone(), "coefs": basis.encode(gt)}, gt)
        cfg.loss.asymmetry = 0.15
        assert "loss/asymmetry" not in logs

    def test_contrastive_needs_a_positive_pair(self):
        embed = torch.nn.functional.normalize(torch.randn(4, 8), dim=-1)
        assert supervised_contrastive(embed, torch.tensor([0, 1, 2, 3])) is None
        assert supervised_contrastive(embed, torch.tensor([0, 0, 1, 1])) is not None

    def test_gradients_reach_the_encoder(self, setup):
        cfg, basis, tables = setup
        model = LensProbeNet(cfg, basis)
        criterion = ProbeLoss(cfg, basis)
        patches, coords = _batch(n_batch=4)
        loss, _ = criterion(model(patches, coords), torch.stack(tables[:4]), torch.tensor([0, 0, 1, 1]))
        loss.backward()
        grads = [p.grad for p in model.spec_proj.parameters() if p.grad is not None]
        assert grads and any(g.abs().sum() > 0 for g in grads)


class TestRestorer:
    def test_unconditioned_forward(self):
        cfg = load_config(None, ["restore.condition=none", "restore.width=8",
                                 "restore.enc_blocks=[1,1]", "restore.dec_blocks=[1,1]",
                                 "restore.middle_blocks=1"])
        model = build_restorer(cfg)
        x = torch.rand(2, 3, 64, 64)
        assert model(x).shape == x.shape

    def test_conditioning_changes_the_output(self):
        cfg = load_config(None, ["restore.condition=oracle", "restore.width=8",
                                 "restore.enc_blocks=[1,1]", "restore.dec_blocks=[1,1]",
                                 "restore.middle_blocks=1", "data.n_feat=19",
                                 "data.n_sfr=16", "data.n_fwhm=3",
                                 "data.sfr_layout=one_sided"])
        model = build_restorer(cfg).eval()
        x = torch.rand(2, 3, 64, 64)
        cond_a = torch.zeros(2, 19, 64, 64)
        cond_b = torch.randn(2, 19, 64, 64)
        # FiLM starts at identity and the output conv starts at zero (so the
        # net begins as the exact identity), so both need a nudge before the
        # conditioning can show up at the output at all.
        for module in model.modules():
            if hasattr(module, "film") and module.film is not None:
                torch.nn.init.normal_(module.film.weight, std=0.1)
        torch.nn.init.normal_(model.ending.weight, std=0.1)
        with torch.no_grad():
            assert not torch.allclose(model(x, cond_a), model(x, cond_b), atol=1e-5)

    def test_handles_sizes_not_divisible_by_the_stride(self):
        cfg = load_config(None, ["restore.condition=none", "restore.width=8",
                                 "restore.enc_blocks=[1,1,1]", "restore.dec_blocks=[1,1,1]",
                                 "restore.middle_blocks=1"])
        model = build_restorer(cfg)
        x = torch.rand(1, 3, 70, 53)
        assert model(x).shape == x.shape


class TestConditioningPath:
    def test_compress_then_expand_equals_expand_then_compress(self):
        """The fast path must be numerically identical, not just cheaper.

        The conditioning stem is 1x1 only, so compressing in table space and
        expanding to pixels has to match materialising the full 67-channel crop
        map and compressing that.  If this ever drifts, the restoration arms stop
        being comparable.
        """
        cfg = load_config(
            None,
            ["restore.condition=oracle", "restore.width=8", "restore.enc_blocks=[1,1]",
             "restore.dec_blocks=[1,1]", "restore.middle_blocks=1", "restore.cond_channels=4",
             f"data.n_feat={N_FEAT}", f"data.n_field={N_FIELD}", f"data.n_angle={N_ANGLE}",
             f"data.n_sfr={N_SFR}", "data.n_fwhm=3", "data.sfr_layout=one_sided",
             "data.img_h=256", "data.img_w=384"],
        )
        model = build_restorer(cfg).eval()
        for module in model.cond_stem.modules():
            if isinstance(module, torch.nn.Conv2d):
                torch.nn.init.normal_(module.weight, std=0.3)
                torch.nn.init.normal_(module.bias, std=0.1)

        table = torch.randn(2, N_FIELD, N_ANGLE, N_FEAT)
        tops, lefts, crop = [16, 100], [40, 200], 32
        with torch.no_grad():
            fast = expand_compressed(model.compress_table(table), tops, lefts, crop, 256, 384)
            slow = torch.stack([
                table_to_map_patch(table[i], tops[i], lefts[i], crop, crop, 256, 384).permute(2, 0, 1)
                for i in range(2)
            ])
            slow = model.cond_stem(slow)
        assert torch.allclose(fast, slow, atol=1e-5)


class TestRestorerInit:
    def test_starts_as_the_exact_identity(self):
        """All three conditioning arms must depart from the same point."""
        cfg = load_config(None, ["restore.condition=none", "restore.width=8",
                                 "restore.enc_blocks=[1,1]", "restore.dec_blocks=[1,1]",
                                 "restore.middle_blocks=1"])
        model = build_restorer(cfg).eval()
        x = torch.rand(2, 3, 32, 32)
        with torch.no_grad():
            assert torch.allclose(model(x), x, atol=1e-6)


class TestContrastiveDegeneracy:
    def test_vacuous_when_every_sample_shares_a_lens(self):
        """No negatives -> the loss is identically 0; report nothing, not 0.0."""
        embed = torch.nn.functional.normalize(torch.randn(2, 8), dim=-1)
        assert supervised_contrastive(embed, torch.tensor([0, 0])) is None

    def test_alive_at_a_realistic_batch(self):
        embed = torch.nn.functional.normalize(torch.randn(8, 8), dim=-1)
        loss = supervised_contrastive(embed, torch.tensor([0, 0, 1, 1, 2, 2, 3, 3]))
        assert loss is not None and float(loss) > 0
