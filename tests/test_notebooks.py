"""The generated Colab notebooks must at least be well-formed and honest.

They are produced by ``scripts/make_colab_notebooks.py`` from strings that are
themselves Python source with nested quotes and escapes, which is an easy place
to ship a cell that fails the moment someone presses Run -- on a GPU runtime
that costs money.  These tests cannot execute the notebooks (they need Drive and
a GPU) but they can catch the whole class of "this cell never could have run".
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CJK = re.compile(r"[　-〿一-鿿＀-￯]")


@pytest.fixture(scope="module")
def notebooks(tmp_path_factory):
    spec = importlib.util.spec_from_file_location("make_colab_notebooks", ROOT / "scripts" / "make_colab_notebooks.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    out = tmp_path_factory.mktemp("nb")
    assert mod.main(["--out", str(out)]) == 0
    return {
        "train": json.loads((out / "01_train_colab.ipynb").read_text(encoding="utf-8")),
        "test": json.loads((out / "02_test_colab.ipynb").read_text(encoding="utf-8")),
    }


def _code_cells(nb):
    return [(i, "".join(c["source"])) for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"]


@pytest.mark.parametrize("which", ["train", "test"])
class TestWellFormed:
    def test_every_code_cell_compiles(self, notebooks, which):
        for i, src in _code_cells(notebooks[which]):
            try:
                compile(src, f"<{which} cell {i}>", "exec")
            except SyntaxError as exc:
                pytest.fail(f"{which} notebook cell {i} does not compile: {exc}\n---\n{src[:400]}")

    def test_no_shell_magics(self, notebooks, which):
        """Magics make the cell un-compilable outside IPython and hide multi-line commands."""
        for i, src in _code_cells(notebooks[which]):
            for line in src.splitlines():
                assert not line.lstrip().startswith(("!", "%")), f"{which} cell {i}: {line}"

    def test_has_no_stored_outputs(self, notebooks, which):
        for c in notebooks[which]["cells"]:
            if c["cell_type"] == "code":
                assert c["outputs"] == [] and c["execution_count"] is None

    def test_declares_a_gpu(self, notebooks, which):
        assert notebooks[which]["metadata"]["accelerator"] == "GPU"


@pytest.mark.parametrize("which", ["train", "test"])
def test_plot_text_is_ascii(notebooks, which):
    """Colab ships no CJK font: Chinese in a figure renders as empty boxes.

    Printed text may be Chinese (a terminal handles it); anything handed to
    matplotlib may not.
    """
    plot_call = re.compile(r"set_title|set_xlabel|set_ylabel|set_xticklabels|\.legend\(|label=|plt\.(title|xlabel|ylabel)")
    for i, src in _code_cells(notebooks[which]):
        for line in src.splitlines():
            if plot_call.search(line) and not line.lstrip().startswith(("print", "#")):
                assert not CJK.search(line), f"{which} cell {i} puts CJK text in a figure: {line.strip()}"


class TestTrainingNotebook:
    def test_run_name_is_configurable_and_shared(self, notebooks):
        for which in ("train", "test"):
            joined = "\n".join(src for _, src in _code_cells(notebooks[which]))
            assert 'RUN_NAME    = "blindcac_v3_full"' in joined
            assert "experiment.name={RUN_NAME}" in joined
            assert "experiment.name=blindcac_v3_full" not in joined  # no hard-coded name left

    def test_refuses_to_run_with_a_stale_project_zip(self, notebooks):
        for which in ("train", "test"):
            joined = "\n".join(src for _, src in _code_cells(notebooks[which]))
            assert "lensprobe.__version__" in joined and "pack_project.py" in joined

    def test_finished_run_is_reported_not_silently_skipped(self, notebooks):
        joined = "\n".join(src for _, src in _code_cells(notebooks["train"]))
        assert "无事可做" in joined and "if go:" in joined

    def test_throughput_is_measured_without_startup_cost(self, notebooks):
        joined = "\n".join(src for _, src in _code_cells(notebooks["train"]))
        assert 'b["t"] - a["t"]' in joined          # marginal rate between two log lines
        assert "20 / max(dt" not in joined           # the old total-steps/total-time estimate

    def test_ridge_is_refitted_with_val_selection(self, notebooks):
        text = "\n".join("".join(c["source"]) for c in notebooks["train"]["cells"])
        assert "train.ridge_images" in text and "在 **val** 上扫" in text


class TestTestingNotebook:
    def test_calibration_is_fitted_on_val_and_checked_on_test(self, notebooks):
        joined = "\n".join(src for _, src in _code_cells(notebooks["test"]))
        assert 'evaluate_split(cfg, CKPT, split="val"' in joined
        assert 'calibrate(res_val["uncertainty"], res["uncertainty"])' in joined

    def test_no_monkeypatching_of_library_functions(self, notebooks):
        joined = "\n".join(src for _, src in _code_cells(notebooks["test"]))
        assert "_p.basis_ceiling =" not in joined and "_ev.basis_ceiling =" not in joined

    def test_stale_ridge_is_refitted_without_touching_test(self, notebooks):
        joined = "\n".join(src for _, src in _code_cells(notebooks["test"]))
        assert 'model_kind="ridge"' in joined and "就地重拟合" in joined

    def test_comparison_comes_with_a_lens_level_confidence_interval(self, notebooks):
        joined = "\n".join(src for _, src in _code_cells(notebooks["test"]))
        assert "bs.compare(a_pl" in joined and "bootstrap_test.json" in joined
        # the table must be followed by the interval cell, not the other way round
        assert joined.index("rows = {}") < joined.index("bs.compare(a_pl")

    def test_95_percent_band_is_fitted_separately_and_adopted_only_if_it_helps(self, notebooks):
        joined = "\n".join(src for _, src in _code_cells(notebooks["test"]))
        assert 'rep["interval_scales"]["95.4"]' in joined
        assert "SIGMA_SCALE_95 = S95 if a95 < b95 else None" in joined
        assert "sigma_scale_95=SIGMA_SCALE_95" in joined
        assert joined.index("SIGMA_SCALE_95 = None") < joined.index("sigma_scale_95=SIGMA_SCALE_95")

    def test_generalisation_gap_is_checked_on_the_checkpoint_before_the_baselines(self, notebooks):
        joined = "\n".join(src for _, src in _code_cells(notebooks["test"]))
        assert "gap.generalisation_gap(cfg, CKPT" in joined and "gap.json" in joined
        # it must use the selected checkpoint, after it has been chosen
        assert joined.index("CKPT = ") < joined.index("gap.generalisation_gap(cfg, CKPT")
        assert joined.index("gap.generalisation_gap(cfg, CKPT") < joined.index("rows = {}")

    def test_gap_cell_explains_what_it_can_and_cannot_separate(self, notebooks):
        text = "\n".join("".join(c["source"]) for c in notebooks["test"]["cells"] if c["cell_type"] == "markdown")
        assert "remaining" in text and "UNDERFIT" in text and "记住了图像" in text

    def test_requires_the_package_version_that_has_these_features(self, notebooks):
        joined = "\n".join(src for _, src in _code_cells(notebooks["test"]))
        assert "REQUIRED = (0, 6)" in joined and "_ver(_disk) >= REQUIRED" in joined

    def test_report_uses_the_calibrated_sigma(self, notebooks):
        joined = "\n".join(src for _, src in _code_cells(notebooks["test"]))
        assert "sigma_scale=SIGMA_SCALE" in joined
        # SIGMA_SCALE must exist even if the calibration cell was skipped
        assert joined.index("SIGMA_SCALE = 1.0") < joined.index("sigma_scale=SIGMA_SCALE")


# --------------------------------------------------------------------------- #
# v3: the experiment is chosen in one place, and the two notebooks cannot disagree silently
# --------------------------------------------------------------------------- #
def _cell_with(nb, *needles):
    hits = [s for _, s in _code_cells(nb) if all(n in s for n in needles)]
    assert len(hits) == 1, (needles, len(hits))
    return hits[0]


class TestV3Notebooks:
    def test_the_shared_setup_block_is_identical_in_both_notebooks(self, notebooks):
        a = _cell_with(notebooks["train"], "EXTRA_SETS", "DRIVE_DIR   =")
        b = _cell_with(notebooks["test"], "EXTRA_SETS", "DRIVE_DIR   =")
        assert a == b

    @pytest.mark.parametrize("which", ["train", "test"])
    def test_no_v2_leftovers_in_code(self, notebooks, which):
        # comments may legitimately name the old files (e.g. "don't overwrite the v2 tar")
        code_only = "\n".join(
            line.split("#", 1)[0] for _, src in _code_cells(notebooks[which]) for line in src.splitlines()
        )
        for stale in ("blindcac_full.tar", "blindcac_v2.yaml", "BlindCAC_v2", "lens_split.json", "20400"):
            assert stale not in code_only, stale

    @pytest.mark.parametrize("which", ["train", "test"])
    def test_every_run_has_its_own_basis_and_report_directory(self, notebooks, which):
        block = _cell_with(notebooks[which], "EXTRA_SETS", "DRIVE_DIR   =")
        assert 'BASIS_PATH = f"{DRIVE_DIR}/splits/{RUN_NAME}_basis.pt"' in block
        assert 'REPORT_DIR = f"{DRIVE_DIR}/reports/{RUN_NAME}"' in block
        assert 'SPLIT_FILE = f"{DRIVE_DIR}/splits/blindcac_v3_split.json"' in block   # data-level: shared

    @pytest.mark.parametrize("which", ["train", "test"])
    def test_extra_sets_reach_every_config(self, notebooks, which):
        cell = _cell_with(notebooks[which], "OVERRIDES = [")
        assert "*EXTRA_SETS" in cell and "load_config(CONFIG_FILE, OVERRIDES)" in cell
        joined = "\n".join(src for _, src in _code_cells(notebooks[which]))
        assert joined.count("load_config(CONFIG_FILE, OVERRIDES") == joined.count("load_config(")

    def test_evaluation_never_refits_or_overwrites_the_training_basis(self, notebooks):
        for _, src in _code_cells(notebooks["test"]):
            for line in src.splitlines():
                if "build_basis(" in line and not line.lstrip().startswith(("from", "#")):
                    assert 'on_mismatch="error"' in line, line

    def test_training_refuses_to_overwrite_the_basis_of_a_run_that_already_has_checkpoints(self, notebooks):
        cell = _cell_with(notebooks["train"], "build_basis(ctx")
        assert '_has_run' in cell and 'on_mismatch="error" if _has_run else "refit"' in cell

    def test_test_notebook_checks_the_config_against_the_checkpoint_before_evaluating(self, notebooks):
        joined = "\n".join(src for _, src in _code_cells(notebooks["test"]))
        assert "config_drift(cfg, _d[\"config\"])" in joined and "raise AssertionError" in joined
        assert joined.index("CKPT = ") < joined.index("config_drift(") < joined.index("evaluate_split(cfg, CKPT")

    def test_legacy_comparison_uses_the_old_test_lenses_and_a_paired_interval(self, notebooks):
        cell = _cell_with(notebooks["test"], "lens_set_summary")
        assert "ctx.legacy" in cell and "bs.compare(leg[\"per_lens\"]" in cell
        joined = "\n".join(src for _, src in _code_cells(notebooks["test"]))
        assert joined.index("gap.generalisation_gap(cfg, CKPT") < joined.index("lens_set_summary") < joined.index("rows = {}")

    def test_learning_curve_cell_reads_every_runs_reports_and_checks_the_test_sets_match(self, notebooks):
        cell = _cell_with(notebooks["test"], "curve.collect")
        assert "curve.comparable" in cell and '"reports"' in cell

    def test_data_cell_expects_the_v3_package_and_checks_disk_first(self, notebooks):
        cell = _cell_with(notebooks["train"], "EXPECTED_N_AB")
        assert "EXPECTED_N_AB = 62656" in cell and "EXPECTED_N_LENS = 3141" in cell
        assert cell.index("shutil.disk_usage") < cell.index("copy_from_drive(DATA_TAR, local_tar)")

    def test_iterations_follow_the_lens_count_not_the_old_plateau(self, notebooks):
        cell = _cell_with(notebooks["train"], "ITERATIONS =")
        assert "ITERATIONS = 60000" in cell

    # -- execute the real config cell ---------------------------------------
    def _config(self, notebooks, extra="[]"):
        block = _cell_with(notebooks["train"], "EXTRA_SETS", "DRIVE_DIR   =").replace(
            "EXTRA_SETS  = []", f"EXTRA_SETS  = {extra}"
        )
        cell = _cell_with(notebooks["train"], "OVERRIDES = [")
        ns = {"NUM_WORKERS": 2, "AMP_DTYPE": "float16"}
        import os

        before = os.getcwd()
        os.chdir(ROOT)                                    # CONFIG_FILE is relative to the project root
        try:
            exec(compile(block, "<cfg block>", "exec"), ns)
            exec(compile(cell, "<config cell>", "exec"), ns)
        finally:
            os.chdir(before)
        return ns

    def test_default_run_is_the_main_experiment(self, notebooks, capsys):
        ns = self._config(notebooks)
        cfg = ns["cfg"]
        assert cfg.data.max_train_lenses == 0 and cfg.loss.contrastive > 0
        assert cfg.basis.path.endswith("/splits/blindcac_v3_full_basis.pt")
        assert cfg.data.split_file.endswith("/splits/blindcac_v3_split.json")
        assert cfg.data.root == ns["DATA_ROOT"] and cfg.experiment.name == ns["RUN_NAME"]
        assert "额外覆盖" in capsys.readouterr().out

    def test_extra_sets_change_the_experiment_and_nothing_else(self, notebooks):
        base = self._config(notebooks)["cfg"]
        arm = self._config(notebooks, '["loss.contrastive=0", "data.max_train_lenses=800"]')["cfg"]
        assert arm.loss.contrastive == 0 and arm.data.max_train_lenses == 800
        keep = dict(base.to_dict()); other = dict(arm.to_dict())
        for section, key in (("loss", "contrastive"), ("data", "max_train_lenses")):
            keep[section] = {k: v for k, v in keep[section].items() if k != key}
            other[section] = {k: v for k, v in other[section].items() if k != key}
        assert keep == other

    def test_a_mistyped_extra_set_fails_at_the_config_cell_not_hours_later(self, notebooks):
        with pytest.raises((KeyError, TypeError, ValueError)):
            self._config(notebooks, '["data.max_train_lensess=800"]')
        with pytest.raises((KeyError, TypeError, ValueError)):
            self._config(notebooks, '["data.max_train_lenses=lots"]')


# --------------------------------------------------------------------------- #
# the data cell, executed for real (on a toy tar)
# --------------------------------------------------------------------------- #
class TestDataCell:
    """Copy the tar, check the disk, extract, count -- the cell that costs 20 minutes if it is wrong."""

    N_AB, N_LENS = 6, 3

    @pytest.fixture()
    def world(self, notebooks, tmp_path, monkeypatch):
        import os
        import shutil
        import subprocess
        import tarfile
        import time
        import types

        src = tmp_path / "src"
        ab = src / "images" / "MixLib_32401l40i" / "hybrid" / "ab"
        ab.mkdir(parents=True)
        (src / "psf_sfr").mkdir()
        for i in range(self.N_AB):
            (ab / f"{i:04d}-0000.jpg").write_bytes(b"jpeg")
        for i in range(self.N_LENS):
            (src / "psf_sfr" / f"lens{i}.pth").write_bytes(b"table")
        tar_path = tmp_path / "drive" / "blindcac_v3.tar"
        tar_path.parent.mkdir()
        with tarfile.open(tar_path, "w") as tar:
            for f in sorted(src.rglob("*")):
                if f.is_file():
                    tar.add(f, arcname=f.relative_to(src).as_posix())

        cell = _cell_with(notebooks["train"], "EXPECTED_N_AB")
        for old, new in (
            ("EXPECTED_N_AB = 62656", f"EXPECTED_N_AB = {self.N_AB}"),
            ("EXPECTED_N_LENS = 3141", f"EXPECTED_N_LENS = {self.N_LENS}"),
            ('local_tar = "/content/blindcac.tar"', f'local_tar = {str(tmp_path / "local.tar")!r}'),
            ('shutil.disk_usage("/content")', f"shutil.disk_usage({str(tmp_path)!r})"),   # /content exists on Colab
            ('subprocess.run(["df", "-h", "/content"], capture_output=True, text=True).stdout', '""'),
        ):
            assert cell.count(old) == 1, old          # a refactor of the cell must show up here, loudly
            cell = cell.replace(old, new)

        remounts = []
        ns = dict(
            os=os, shutil=shutil, subprocess=subprocess, time=time, Path=Path, types=types,
            DATA_TAR=str(tar_path), DATA_ROOT=str(tmp_path / "data"), remount_drive=lambda: remounts.append(1),
        )
        return types.SimpleNamespace(cell=cell, ns=ns, tmp=tmp_path, tar=tar_path, remounts=remounts,
                                     monkeypatch=monkeypatch, data=tmp_path / "data")

    def _run(self, w):
        exec(compile(w.cell, "<data cell>", "exec"), w.ns)

    def test_extracts_the_package_and_checks_the_counts(self, world, capsys):
        self._run(world)
        out = capsys.readouterr().out
        assert f"{self.N_LENS} 个镜头描述表, {self.N_AB} 张退化图" in out
        assert len(list((world.data / "psf_sfr").glob("*.pth"))) == self.N_LENS
        assert not (world.tmp / "local.tar").exists(), "the local copy of the tar must be removed after extraction"

    def test_a_second_run_reuses_the_extracted_data(self, world, capsys):
        self._run(world)
        capsys.readouterr()
        world.tar.unlink()                                  # would fail if it tried to copy again
        self._run(world)
        assert "数据已在本地" in capsys.readouterr().out

    def test_incomplete_local_data_is_cleared_and_extracted_again(self, world, capsys):
        self._run(world)
        capsys.readouterr()
        victim = next((world.data / "images" / "MixLib_32401l40i" / "hybrid" / "ab").glob("*.jpg"))
        victim.unlink()
        self._run(world)
        out = capsys.readouterr().out
        assert "清掉重来" in out and victim.exists()

    def test_a_full_disk_stops_before_copying_anything(self, world):
        import collections
        import shutil

        usage = collections.namedtuple("usage", "total used free")
        # patch the real module: the cell does its own `import shutil`
        world.monkeypatch.setattr(shutil, "disk_usage", lambda p: usage(10**12, 10**12 - 1, 1))
        with pytest.raises(AssertionError, match="只剩"):
            self._run(world)
        assert not (world.tmp / "local.tar").exists()

    def test_a_missing_tar_is_reported_after_trying_to_remount(self, world):
        world.tar.unlink()
        with pytest.raises(AssertionError, match="找不到"):
            self._run(world)
        assert world.remounts, "a vanished Drive mount is the usual cause; the cell should try remounting first"


# --------------------------------------------------------------------------- #
# the project-code cell, executed for real
# --------------------------------------------------------------------------- #
@pytest.fixture
def isolated_kernel(tmp_path, monkeypatch):
    """A scratch 'kernel': the cell edits sys.path, sys.modules and the cwd."""
    import os
    import types

    saved_path, saved_modules = list(sys.path), dict(sys.modules)
    monkeypatch.chdir(tmp_path)

    def run_cell(source, version):
        import zipfile

        archive = tmp_path / f"project_{version}.zip"
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("lensprobe/__init__.py", f'__version__ = "{version}"\n')
            z.writestr("lensprobe/extra.py", "X = 1\n")
        ns = dict(
            Path=Path, os=os, sys=sys, subprocess=types.SimpleNamespace(run=lambda *a, **k: None),
            PROJECT_DIR=str(tmp_path / "proj"), PROJECT_ZIP=str(archive),
        )
        exec(compile(source, "<project cell>", "exec"), ns)
        return ns

    yield run_cell

    sys.path[:] = saved_path
    for name in [m for m in sys.modules if m == "lensprobe" or m.startswith("lensprobe.")]:
        del sys.modules[name]
    sys.modules.update({k: v for k, v in saved_modules.items() if k == "lensprobe" or k.startswith("lensprobe.")})


class TestProjectCell:
    @pytest.fixture(scope="class")
    def source(self, notebooks):
        cells = [s for _, s in _code_cells(notebooks["test"]) if "PROJECT_ZIP" in s and "zipfile.ZipFile" in s]
        assert len(cells) == 1
        return cells[0]

    def test_a_current_zip_loads_and_reports_its_version(self, source, isolated_kernel):
        ns = isolated_kernel(source, "0.6.0")
        assert ns["lensprobe"].__version__ == "0.6.0"

    def test_a_stale_zip_is_blamed_on_the_zip(self, source, isolated_kernel):
        with pytest.raises(AssertionError, match="project.zip 是旧版"):
            isolated_kernel(source, "0.2.0")

    @pytest.mark.parametrize("old", ["0.4.1", "0.5.0"])
    def test_earlier_releases_are_stale_too(self, source, isolated_kernel, old):
        """0.4.x lacks the v3 data layout; 0.5.0 evaluates 4,800 images by holding ~10 GB of
        predictions, which killed a 12.7 GB Colab kernel.  A package that old must be refused
        even if it is the one still sitting on Drive."""
        with pytest.raises(AssertionError, match="project.zip 是旧版"):
            isolated_kernel(source, old)

    def test_rerunning_after_replacing_the_zip_picks_up_the_new_code(self, source, isolated_kernel):
        """The reported bug: old package imported, new zip extracted, SAME kernel.

        Before the cache purge the import returned the cached 0.2.0 and the cell
        blamed a zip that had in fact been replaced.
        """
        with pytest.raises(AssertionError):
            isolated_kernel(source, "0.2.0")                 # first run, old zip on Drive
        ns = isolated_kernel(source, "0.6.0")                # user replaces the zip, reruns
        assert ns["lensprobe"].__version__ == "0.6.0"

    def test_a_module_cached_from_elsewhere_does_not_mask_the_new_code(self, source, isolated_kernel, tmp_path):
        import types

        stale = types.ModuleType("lensprobe")
        stale.__version__ = "0.1.0"
        sys.modules["lensprobe"] = stale
        sys.modules["lensprobe.extra"] = types.ModuleType("lensprobe.extra")
        ns = isolated_kernel(source, "0.6.0")
        assert ns["lensprobe"].__version__ == "0.6.0" and ns["lensprobe"] is not stale

    def test_the_cache_message_names_the_real_remedy(self, notebooks):
        text = "\n".join(s for _, s in _code_cells(notebooks["test"]))
        assert "重启会话" in text and "旧模块被缓存" in text


# --------------------------------------------------------------------------- #
# nothing in the package may change matplotlib's global backend
# --------------------------------------------------------------------------- #
class TestNoGlobalBackendSwitch:
    """`matplotlib.use("Agg")` is process-global.

    Called from a function a notebook runs, it switches the kernel's backend for
    good, and every later `plt.show()` shows nothing -- silently.  That is how the
    charts in a re-run of the test notebook disappeared.  Functions that only write
    a file must use the object-oriented API instead.
    """

    @staticmethod
    def _backend_switches(source: str):
        """Line numbers of real `matplotlib.use(...)` / `plt.switch_backend(...)` calls.

        Parsed, not grepped: a docstring explaining the problem must not trip it.
        """
        import ast

        hits = []
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                target = node.func.value
                if node.func.attr == "use" and isinstance(target, ast.Name) and target.id in {"matplotlib", "mpl"}:
                    hits.append(node.lineno)
                if node.func.attr == "switch_backend":
                    hits.append(node.lineno)
        return hits

    def test_no_module_in_the_package_changes_the_backend(self):
        offenders = {
            p.name: lines
            for p in (ROOT / "lensprobe").glob("*.py")
            if (lines := self._backend_switches(p.read_text(encoding="utf-8")))
        }
        assert not offenders, offenders

    @pytest.mark.parametrize("which", ["train", "test"])
    def test_no_notebook_cell_changes_the_backend(self, notebooks, which):
        for i, src in _code_cells(notebooks[which]):
            assert not self._backend_switches(src), f"{which} cell {i}"

    def test_the_guard_itself_catches_the_pattern_it_exists_for(self):
        assert self._backend_switches("import matplotlib\nmatplotlib.use('Agg')\n") == [2]
        assert self._backend_switches("import matplotlib.pyplot as plt\nplt.switch_backend('agg')\n") == [2]
        assert self._backend_switches('"""matplotlib.use(\'Agg\') is global"""\nx = 1\n') == []

    def test_rendering_a_report_leaves_the_backend_alone(self, tmp_path):
        import matplotlib
        import numpy as np

        from lensprobe.polar import fold_sfr
        from lensprobe.report import optical_summary, render_report
        from lensprobe.synth import descriptor_table, sample_lens

        original = matplotlib.get_backend()
        matplotlib.use("svg", force=True)               # a non-Agg, non-interactive backend
        try:
            table = fold_sfr(descriptor_table(sample_lens(np.random.default_rng(0))), 64)
            summary = optical_summary(table, 32, asym_orders=(4, 8))
            out = render_report(summary, table, 32, tmp_path / "r.png")
            assert matplotlib.get_backend().lower() == "svg"      # untouched
            assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"    # and still a real PNG
        finally:
            matplotlib.use(original, force=True)
