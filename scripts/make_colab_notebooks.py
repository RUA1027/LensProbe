"""Generate the Colab train/test notebooks.

Kept as a generator rather than hand-edited .ipynb files so the notebooks stay
diffable, and so a change to the pipeline can be reflected in both of them from
one place.

    python scripts/make_colab_notebooks.py
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "notebooks"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.strip("\n").splitlines(keepends=True),
    }


def notebook(cells: list) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }


# --------------------------------------------------------------------------- #
# shared setup cells (identical in both notebooks so either can run standalone)
# --------------------------------------------------------------------------- #
CFG_BLOCK = '''
# ==== 唯一需要你改的地方 ====================================================
DRIVE_DIR   = "/content/drive/MyDrive/lensprobe"   # Drive 上的工作目录
PROJECT_ZIP = f"{DRIVE_DIR}/project.zip"           # 项目代码压缩包
DATA_TAR    = f"{DRIVE_DIR}/blindcac_v3.tar"       # 3,141 镜头的数据包（15.6 GB）；旧的 blindcac_full.tar 是 v2，别覆盖
RUN_NAME    = "blindcac_v3_full"                   # 本轮实验名。训练和测试 notebook 必须一致；开新一轮就换名

# 额外的配置覆盖，一条一个 "a.b=value"。训练和测试 notebook 必须写成一模一样 —— 测试第 5 格会核对，
# 对不上就停下来，不会拿错配置去评估。只放决定「实验是什么」的条目（data./loss./model./basis. 开头）；
# 步数、批大小这类由各格自己定。常用的几种：
#   []                                              主实验：全部 2,691 个训练镜头
#   ["loss.contrastive=0"]                          关掉指纹（对比）损失
#   ["data.max_train_lenses=800"]                   只用前 800 个训练镜头（学习曲线）。N=400 恰好是 v2 的训练集
#   ["data.max_train_lenses=400", "data.train_images_per_lens=16"]   同上，并把每镜头图数也压到 16
EXTRA_SETS  = []
# ===========================================================================

# 本地（运行时磁盘，快）—— 每次会话重建，不用备份
PROJECT_DIR = "/content/LensOracle"
DATA_ROOT   = "/content/data/BlindCAC_v3"
CONFIG_FILE = "configs/blindcac_v3.yaml"

# Drive（慢但持久）—— 只放必须跨会话存活的东西
OUT_DIR    = f"{DRIVE_DIR}/runs"                            # checkpoint：断点续训靠它
SPLIT_FILE = f"{DRIVE_DIR}/splits/blindcac_v3_split.json"   # 划分只跟数据有关：所有 run 共用这一份
BASIS_PATH = f"{DRIVE_DIR}/splits/{RUN_NAME}_basis.pt"      # 基底跟训练镜头有关：每个 run 一份（换 N 就是换基底）
REPORT_DIR = f"{DRIVE_DIR}/reports/{RUN_NAME}"              # 每个 run 一个目录，互不覆盖；学习曲线按目录汇总

import os, sys, json, time, subprocess
from pathlib import Path
# 这里只定义路径，不要 mkdir。/content/drive 在第 2 格挂载之前还不是
# Google Drive；提前建目录会留下本地空壳，mount 直接报
# “Mountpoint must not already contain files”。
print("Drive 工作目录:", DRIVE_DIR)
print("（runs/splits/reports 会在第 2 格挂载成功后再创建）")
'''

GPU_CELL = '''
import torch, subprocess
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                      "--format=csv,noheader"], capture_output=True, text=True).stdout.strip() or "(no nvidia-smi)")
assert torch.cuda.is_available(), (
    "没有分配到 GPU。菜单 → 代码执行程序 → 更改运行时类型 → GPU，然后重连。"
)
NAME = torch.cuda.get_device_name(0)
# bfloat16 需要 Ampere 及以上（A100/L4/T4 之外）；T4 是 Turing，只能用 float16。
# 选错会直接报错或极慢，所以这里自动判定，不要手改。
BF16 = torch.cuda.is_bf16_supported()
AMP_DTYPE = "bfloat16" if BF16 else "float16"
NUM_WORKERS = min(4, os.cpu_count() or 2)
RAM_GB = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
print(f"GPU        : {NAME}")
print(f"torch      : {torch.__version__}  CUDA {torch.version.cuda}")
print(f"AMP dtype  : {AMP_DTYPE}   (bf16 supported = {BF16})")
print(f"dataloader : num_workers={NUM_WORKERS}  (vCPU={os.cpu_count()})")
print(f"RAM        : {RAM_GB:.1f} GB   (每个 dataloader 进程各缓存最多 512 张镜头表 ≈ 0.2 GB；"
      f"{NUM_WORKERS * 2 + 1} 个进程合计约 {(NUM_WORKERS * 2 + 1) * 0.22:.1f} GB)")
'''

DRIVE_CELL = '''
import shutil
from google.colab import drive

def _drive_already_mounted(mountpoint="/content/drive") -> bool:
    """True only if this path is an actual FUSE mount, not a local mkdir leftover."""
    try:
        with open("/proc/mounts") as f:
            return any(line.split()[1] == mountpoint for line in f)
    except OSError:
        return False

def _drive_readable() -> bool:
    """挂载表里有 /content/drive 不够：FUSE 死后 open 会报 Errno 107。"""
    if not _drive_already_mounted():
        return False
    try:
        os.listdir("/content/drive/MyDrive")
        return True
    except OSError:
        return False

def remount_drive():
    """训练机和测试机是两台虚拟机。新开会话或拷大文件把 FUSE 拷死后，都走这里重挂。"""
    print("重新挂载 Google Drive ...", flush=True)
    try:
        drive.flush_and_unmount()
    except Exception as e:
        print("  unmount:", e)
    mp = Path("/content/drive")
    if mp.exists() and not _drive_already_mounted():
        shutil.rmtree(mp, ignore_errors=True)
    drive.mount("/content/drive", force_remount=True)

# 第 0 格若曾在挂载前 mkdir，会在运行时本地盘留下 /content/drive/... 空壳。
mp = Path("/content/drive")
if mp.exists() and not _drive_already_mounted():
    shutil.rmtree(mp, ignore_errors=True)
if _drive_readable():
    print("Drive 已挂载且可读")
else:
    if _drive_already_mounted():
        remount_drive()
    else:
        drive.mount("/content/drive")

# 挂上之后才在【云端硬盘】上建工作目录。
for p in (OUT_DIR, REPORT_DIR, str(Path(SPLIT_FILE).parent)):
    Path(p).mkdir(parents=True, exist_ok=True)

assert Path(DRIVE_DIR).is_dir(), (
    f"{DRIVE_DIR} 不存在 —— 先在 Drive 上建好 lensprobe/ "
    "并上传 project.zip 和 blindcac_v3.tar"
)
print("Drive 内容:")
for p in sorted(Path(DRIVE_DIR).iterdir()):
    size = p.stat().st_size / 2**20 if p.is_file() else 0
    print(f"  {p.name:<28} {'dir' if p.is_dir() else f'{size:8.1f} MB'}")
'''

PROJECT_CELL = '''
import shutil, zipfile, re, importlib
os.chdir(Path(PROJECT_DIR).parent)      # 重跑时别站在要删除的目录里（Windows 删不掉；Linux 会留下悬空的 cwd）
if Path(PROJECT_DIR).exists():
    shutil.rmtree(PROJECT_DIR)          # 代码每次重取，避免旧版本残留
Path(PROJECT_DIR).mkdir(parents=True)
with zipfile.ZipFile(PROJECT_ZIP) as z:
    z.extractall(PROJECT_DIR)
# 压缩包里若多了一层目录，自动下钻
entries = [p for p in Path(PROJECT_DIR).iterdir() if p.is_dir()]
if not (Path(PROJECT_DIR) / "lensprobe").is_dir() and len(entries) == 1:
    PROJECT_DIR = str(entries[0])
assert (Path(PROJECT_DIR) / "lensprobe").is_dir(), f"{PROJECT_DIR} 下找不到 lensprobe/"

os.chdir(PROJECT_DIR)
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyyaml", "matplotlib"], check=False)

# 在同一个内核里重跑本格时，上一次 import 的旧版 lensprobe 还缓存在 sys.modules 里：
# 新代码虽然已经解压到磁盘，import 却会直接拿缓存里的旧版本（版本号和行为都是旧的）。
# 先清掉，让下面的 import 真正从刚解压的目录加载。
for _name in [m for m in sys.modules if m == "lensprobe" or m.startswith("lensprobe.")]:
    del sys.modules[_name]
importlib.invalidate_caches()
import lensprobe
print("项目就绪:", PROJECT_DIR, "| lensprobe", lensprobe.__version__)
print("模块:", len(list(Path(PROJECT_DIR, "lensprobe").glob("*.py"))), "个")

# 代码改了但 Drive 上的 project.zip 没换，是最容易发生、也最难察觉的错误：
# 笔记本会静默地跑旧逻辑。这里直接拦住 —— 并且分清两种原因，别怪错对象：
#   (1) 磁盘上的代码就是旧的  → zip 没换；
#   (2) 磁盘是新的、内核里加载的是旧的 → 缓存，重启会话即可。
REQUIRED = (0, 6)
def _ver(text):
    return tuple(int(x) for x in text.split(".")[:2])
_disk = re.search(r'__version__\\s*=\\s*"([^"]+)"',
                  Path(PROJECT_DIR, "lensprobe", "__init__.py").read_text(encoding="utf-8")).group(1)
assert _ver(_disk) >= REQUIRED, (
    f"Drive 上的 project.zip 是旧版 (lensprobe {_disk})，缺少本 notebook 依赖的修复。\\n"
    "在本机运行 `python scripts/pack_project.py`，把生成的 project.zip 覆盖上传到 Drive，再重跑本格。"
)
assert _ver(lensprobe.__version__) >= REQUIRED, (
    f"磁盘上的代码已是 {_disk}，但内核里加载的仍是 {lensprobe.__version__}（旧模块被缓存）。\\n"
    "菜单：运行时 → 重启会话，然后从第 0 格重新运行。"
)
'''

DATA_CELL = '''
# 训练 GPU 和测试 GPU 是两台机器：/content 互不相通，每台都要自己从 Drive 拉 tar。
# 不要用 shutil.copyfile：它对 FUSE 走 sendfile，15 GB 经常 Errno 107
# （Transport endpoint is not connected），把挂载拷死。
import shutil
EXPECTED_N_AB = 62656   # v3 包：3,141 个镜头（旧 500 个全部渲染 + 新 2,641 个各 16 张）
EXPECTED_N_LENS = 3141
CHUNK = 32 * 1024 * 1024
local_tar = "/content/blindcac.tar"
assert "remount_drive" in dir(), "请先跑第 2 格挂载 Drive（测试不必用训练那台 GPU）"

def copy_from_drive(src, dst, retries=4):
    """用户态分块复制。FUSE 死后重挂再试，这样测试本可以单独开一台 T4。"""
    src, dst = Path(src), Path(dst)
    for attempt in range(1, retries + 1):
        try:
            if not src.is_file():
                remount_drive()
            expected = src.stat().st_size
            if dst.is_file() and dst.stat().st_size == expected:
                print(f"本地已有完整 tar（{expected/2**30:.2f} GB），跳过复制")
                return
            if dst.exists():
                dst.unlink()
            copied, t0, last_gb = 0, time.time(), -1
            print(f"复制 {expected/2**30:.2f} GB  →  {dst}  (尝试 {attempt}/{retries})", flush=True)
            with open(src, "rb") as fsrc, open(dst, "wb") as fdst:
                while True:
                    buf = fsrc.read(CHUNK)
                    if not buf:
                        break
                    fdst.write(buf)
                    copied += len(buf)
                    gb = int(copied / 2**30)
                    if gb != last_gb:
                        last_gb = gb
                        print(f"    {copied/2**30:.2f}/{expected/2**30:.2f} GB", flush=True)
            if dst.stat().st_size != expected:
                raise OSError(f"大小不符 {dst.stat().st_size} != {expected}")
            print(f"  复制完成 {time.time()-t0:.0f}s", flush=True)
            return
        except OSError as e:
            print(f"  复制失败：{e}", flush=True)
            if dst.exists():
                dst.unlink()
            remount_drive()
            time.sleep(2 * attempt)
    raise RuntimeError(f"无法从 Drive 复制 {src}。换一台新 T4 再从第 0 格跑。")

ab_dir = Path(DATA_ROOT, "images/MixLib_32401l40i/hybrid/ab")
n_ab_now = len(list(ab_dir.glob("*.jpg"))) if ab_dir.is_dir() else 0
if n_ab_now >= EXPECTED_N_AB:
    print(f"数据已在本地（{n_ab_now} 张），跳过解压")
else:
    if n_ab_now:
        print(f"本地只有 {n_ab_now} 张（需要 {EXPECTED_N_AB}），清掉重来")
        shutil.rmtree(DATA_ROOT, ignore_errors=True)
    if not Path(DATA_TAR).is_file():
        remount_drive()
    assert Path(DATA_TAR).is_file(), f"找不到 {DATA_TAR}"
    # 复制和解压会同时占用 tar + 解压结果两份空间（解压完才删 tar）。磁盘不够就在这里停，
    # 别等拷了二十分钟之后才在解压中途报 No space left on device。
    need_gb = 2 * Path(DATA_TAR).stat().st_size / 2**30 + 2
    free_gb = shutil.disk_usage("/content").free / 2**30
    assert free_gb > need_gb, (
        f"/content 只剩 {free_gb:.0f} GB，复制+解压需要约 {need_gb:.0f} GB。"
        "换一台磁盘更大的运行时（或先清掉 /content 里不用的文件）。"
    )
    Path(DATA_ROOT).mkdir(parents=True, exist_ok=True)
    copy_from_drive(DATA_TAR, local_tar)
    t0 = time.time()
    print("解压中 ...", flush=True)
    subprocess.run(["tar", "-xf", local_tar, "-C", DATA_ROOT], check=True)
    os.remove(local_tar)
    print(f"  解压完成 {time.time()-t0:.0f}s")

n_ab = len(list(Path(DATA_ROOT, "images/MixLib_32401l40i/hybrid/ab").glob("*.jpg")))
n_lens = len(list(Path(DATA_ROOT, "psf_sfr").glob("*.pth")))
print(f"本地数据: {n_lens} 个镜头描述表, {n_ab} 张退化图")
assert n_ab >= EXPECTED_N_AB, f"只有 {n_ab} 张，期望 {EXPECTED_N_AB} —— tar 或解压不完整"
assert n_lens >= EXPECTED_N_LENS, f"只有 {n_lens} 个镜头表，期望 {EXPECTED_N_LENS} —— tar 或解压不完整"
# v3 包里没有 gt/：训练和评估都不读它（只有 restoration 实验需要，它会自己报错说明）。
print(subprocess.run(["df", "-h", "/content"], capture_output=True, text=True).stdout)
'''

CONFIG_CELL = '''
from lensprobe.config import load_config

OVERRIDES = [
    f"data.root={DATA_ROOT}",
    f"data.split_file={SPLIT_FILE}",     # 划分放 Drive：跨会话必须完全一致
    f"basis.path={BASIS_PATH}",          # 基底放 Drive：每个 run 算一次，续训复用
    f"experiment.out_dir={OUT_DIR}",     # checkpoint 放 Drive：断点续训的前提
    f"data.num_workers={NUM_WORKERS}",
    f"train.amp_dtype={AMP_DTYPE}",
    # 实验名由第 0 格的 RUN_NAME 决定。同名即同一个 run：已有 latest.pt 就会续上它，
    # 所以开新一轮（换步数、换超参）务必换名，否则要么续上旧 run，要么什么都不做。
    f"experiment.name={RUN_NAME}",
    # 第 0 格的 EXTRA_SETS 放在这里，排在各格自己的 train.* 之前：它们决定「实验是什么」，
    # 而步数、批大小由各格自己定。
    *EXTRA_SETS,
]
cfg = load_config(CONFIG_FILE, OVERRIDES)
EVAL_IMAGES = 1024        # 每次周期性验证用多少张 val 图（150 个 val 镜头 ≈ 每镜头 7 张）
print(cfg.dumps())
assert cfg.experiment.name == RUN_NAME, cfg.experiment.name
print("实验目录:", Path(OUT_DIR) / cfg.experiment.name)
print("报告目录:", REPORT_DIR)
print("额外覆盖:", EXTRA_SETS if EXTRA_SETS else "（无 —— 主实验）")
'''


# --------------------------------------------------------------------------- #
# training notebook
# --------------------------------------------------------------------------- #
def train_cells() -> list:
    return [
        md("""
# LensProbe — Colab 训练

从一张照片估计镜头的空间变化 MTF 场。本 notebook 把训练拆成**逐格可验证**的步骤：
任何一格失败都能单独重跑，不会浪费一整轮训练。

**执行顺序**：0 → 8 依次运行。第 8 格（正式训练）被中断后，**只重跑第 8 格**即可自动续训。

训练和测试**不要共用同一台 Colab GPU**。权重、划分、tar 都在 Drive 上；训完后关掉这个运行时，另开一台跑 `02_test_colab.ipynb` 即可（从第 0 格起，它会自己拉数据和 `best.pt`）。

**数据是 v3**：3,141 个镜头、62,656 张图（15.6 GB 的 `blindcac_v3.tar`）。上一轮的结论是模型对训练过的镜头
拟合得远好于没见过的镜头（test 的可约误差是 train 的 2.78 倍），所以这一轮的杠杆是**镜头数量**：
训练镜头从 400 个增加到 2,691 个，val/test 从 50/50 增加到 150/300。详见 `report/LensProbe_Report.tex`。

| 格 | 做什么 | 失败代价 |
|---|---|---|
| 0 | 参数与路径 | 无 |
| 1 | GPU / AMP 精度自动判定 | 无 |
| 2 | 挂载 Drive | 无 |
| 3 | 取项目代码 | 无 |
| 4 | 数据落到**本地盘**（不是 Drive） | 15.6 GB 拷贝+解压，每台新机器一次（v2 的 12 GB 是 5–15 分钟，这个没测过） |
| 5 | 配置 + 接口硬门禁 `verify` | 几秒 |
| 6 | 划分 / 基底 + 天花板 | 几分钟 |
| 7 | **冒烟测试**：50 步跑通全链路 | 约 1 分钟 |
| 8 | 基线 → 吞吐预算 → 正式训练 | 数小时（可续） |
| 9 | 训练曲线 | 无 |

> **为什么第 4 格要把数据拷到本地盘**：Drive 是网络盘，每次 `open()` 都是一次 API 往返。
> 直接从挂载的 Drive 读 6 万张小图，通常比本地盘慢 10–50 倍。
"""),
        md("""
## 0 · 路径与开关

唯一需要你改的地方在最上面几行。其中 **`RUN_NAME` 决定这是哪一个 run**：

- 同名 = 同一个 run。已有 `latest.pt` 就接着练；已经练满步数就什么都不做（第 8c 格会明说）。
- **开新一轮（换步数、换超参）必须换名**，并把测试 notebook 里的 `RUN_NAME` 改成同一个。

**`EXTRA_SETS` 决定这个 run 是哪一种实验**（留空 = 主实验：用全部训练镜头）：

| 想验证什么 | `EXTRA_SETS` | 建议的 `RUN_NAME` |
|---|---|---|
| 加镜头有没有用（主实验） | `[]` | `blindcac_v3_full` |
| 对比（指纹）损失是否在助长记忆 | `["loss.contrastive=0"]` | `blindcac_v3_nocontrast` |
| 学习曲线上的一个点 | `["data.max_train_lenses=800"]`（400 / 800 / 1600 …） | `blindcac_v3_n800` |
| 同一个点，但每镜头图数也和 v2 之外的新镜头一样（16） | `["data.max_train_lenses=400", "data.train_images_per_lens=16"]` | `blindcac_v3_n400_k16` |

- `max_train_lenses=400` 恰好是 v2 的训练集；N 从小到大是**嵌套**的子集，曲线上的点只在「镜头数」上不同。
- **测试 notebook 的 `EXTRA_SETS` 必须与训练时一模一样** —— 它的第 5 格会和 checkpoint 里存的配置核对，不一致直接停下。
- 每个 run 有自己的基底 (`splits/<RUN_NAME>_basis.pt`) 和报告目录 (`reports/<RUN_NAME>/`)，互不覆盖。
- 关掉对比损失之后，批次仍然是「先选镜头、再选照片」，只是每个镜头取 1 张而不是 2 张 —— 两组之间唯一的区别是损失。
"""),
        code(CFG_BLOCK),
        md("""
## 1 · GPU 与混合精度

**不要手改 `AMP_DTYPE`。** bfloat16 需要 Ampere 及以上架构；Colab 免费档常给 T4（Turing），
只支持 float16。选错会直接报错或严重掉速，所以这里按硬件自动判定。
"""),
        code(GPU_CELL),
        md("## 2 · 挂载 Google Drive\n\n若上次第 0 格在挂载前建过本地空壳，这一格会先清掉再挂。"),
        code(DRIVE_CELL),
        md("## 3 · 取项目代码\n\n代码每次会话重新解压，避免旧版本残留导致「改了没生效」。"),
        code(PROJECT_CELL),
        md("""
## 4 · 数据落到本地盘

换了运行时就必须重新拷。已解压且张数够才跳过。拷贝走分块读写，Drive 挂载断了会自动重挂。
"""),
        code(DATA_CELL),
        md("""
## 5 · 配置 + 接口硬门禁

先载入配置（`verify` 需要 `cfg`），再检查目录、张量形状、图像尺寸、
image→lens 映射、以及 **SFR 轴是双边还是单边**
（这一项错了，所有以 cyc/px 为单位的指标都会变成垃圾）。

**`verify` 不通过就不要往下走。**
"""),
        code(CONFIG_CELL),
        code('''
from lensprobe.dataprobe import verify_dataset
report = verify_dataset(cfg, n_samples=64)
assert report["ok"], "接口检查未通过 —— 逐条看上面的 FAIL，对照 docs/DATA.md 第 5 节"
print("\\n接口全部通过，可以继续。")
'''),
        md("""
## 6 · 划分 / 基底

两件事，每件都打印出来供你核对：

1. **镜头级划分** —— 按*镜头*而非按*图像*切分，否则模型能从同一镜头的训练图里
   把答案背下来。这里会断言三个划分互不相交；
2. **低秩基底 + 天花板** —— 天花板是「任何受基底约束的模型能达到的最好成绩」，
   后面每个指标都会打印在它旁边，避免把一个还行的数字误读成解决了问题。
"""),
        code('''
from lensprobe.pipeline import build_context, build_basis, basis_ceiling

ctx = build_context(cfg)                       # 首次要读 62,656 个标签文件建索引（本机 Windows 实测约 5 分钟；Colab 本地盘没测过），之后走缓存
tr, va, te = (set(ctx.lenses(s)) for s in ("train", "val", "test"))
assert not (tr & va) and not (tr & te) and not (va & te), "划分泄漏！"
full = ctx.split_full
assert set(ctx.index.lenses) <= set(full["train"]) | set(full["val"]) | set(full["test"]), \\
    "有镜头有图像却不在任何划分里（build_context 本应已经拦住）"

n_img = lambda s: len(ctx.index.restrict(ctx.lenses(s)).records)
print(f"\\n{'划分':<8}{'镜头数':>8}{'图像数':>10}   用途")
print(f"{'train':<8}{len(tr):>8}{n_img('train'):>10}   训练" + (
    f"（划分文件里共 {len(full['train'])} 个，data.max_train_lenses 取了前 {len(tr)} 个）"
    if len(tr) < len(full["train"]) else ""))
print(f"{'val':<8}{len(va):>8}{n_img('val'):>10}   训练中周期性评估、选 best 权重")
print(f"{'test':<8}{len(te):>8}{n_img('test'):>10}   只在训练结束后用一次（测试 notebook）")
print("\\n划分文件:", cfg.data.split_file, "（存在 Drive，跨会话一致，所有 run 共用）")

# v2 的 400/50/50 在这里原样保留：v2 的 test 镜头仍然是 test，可以和旧结果同镜头比较。
leg = ctx.legacy
if leg:
    kept = {k: len(set(leg[k]) & set(ctx.lenses(k))) for k in ("train", "val", "test")}
    print(f"v2 的划分成员：train {len(leg['train'])} / val {len(leg['val'])} / test {len(leg['test'])}；"
          f"当前 run 里仍在各自划分中的：{kept}")

# 每镜头图数不一样（v2 的镜头保留了全部渲染，新镜头只有 16 张）。训练按「先选镜头、再选照片」，
# 所以每个镜头被抽到的概率相同；评估每个镜头最多取 data.eval_images_per_lens 张，汇总均值里镜头等权。
import collections
per = collections.Counter(r.lens for r in ctx.index.restrict(ctx.lenses("train")).records)
mix = collections.Counter(per.values())
print("\\n训练镜头的图数分布（每镜头几张: 镜头数）:", dict(sorted(mix.items())))
print(f"评估时每镜头最多取 {cfg.data.eval_images_per_lens or '全部'} 张；"
      f"训练时每镜头最多取 {cfg.data.train_images_per_lens or '全部'} 张")
'''),
        code('''
# 新 run：按这个 run 的训练镜头拟合基底。已有断点的 run：基底必须和训练时一致，对不上就报错
# 而不是悄悄覆盖 —— 覆盖掉的基底会让已有的 checkpoint 和后面的天花板/评估各用各的。
_has_run = (Path(OUT_DIR) / RUN_NAME / "checkpoints" / "latest.pt").is_file()
basis = build_basis(ctx, on_mismatch="error" if _has_run else "refit")
ceiling = basis_ceiling(ctx, basis, "test")
print("\\n=== 天花板（留出镜头上的基底往返误差）===")
for k in ("mtf50_mae", "sfr_mae", "fwhm_mae_px", "field_rho"):
    if k in ceiling:
        print(f"  {k:<14} {ceiling[k]:.6f}")
print("\\n后面所有指标都要和这一列对照着读。")
'''),
        md("""
## 7 · 冒烟测试（正式训练前必做）

50 步、每 25 步评估一次。目的**不是**训练，而是在 1 分钟内把最容易出事的路径全部跑一遍：

- CUDA + 混合精度前反向
- dataloader 多进程
- **验证循环**（含检索指标，这里最容易出跨设备错误）
- checkpoint 写入 Drive

看到 `[val @ 25]` 正常打印数字，就说明全链路通。产物会自动清掉，不污染正式运行。
"""),
        code('''
from lensprobe.train_probe import train_probe
import shutil

smoke = load_config(CONFIG_FILE, OVERRIDES + [
    "train.iterations=50", "train.eval_interval=25", "train.eval_images=32",
    "train.batch_size=8", "train.save_interval=25", "experiment.name=_smoke",
])
t0 = time.time()
train_probe(smoke)
print(f"\\n冒烟测试通过，用时 {time.time()-t0:.0f}s")
shutil.rmtree(Path(OUT_DIR) / "_smoke", ignore_errors=True)
print("已清理冒烟产物")
'''),
        md("""
## 8 · 预算 → 基线 → 正式训练

### 8a 吞吐与预算
先量**稳态**吞吐，换算出 12 小时能跑多少步，再决定 `ITERATIONS`。

这里取训练日志里首尾两条之间的**增量**，而不是「总步数 ÷ 总耗时」。后者会把 dataloader 启动、
首批 CUDA kernel 编译、收尾那次验证都算进去：上一轮它报 0.43 it/s，真实稳态是 2.4 it/s，
差了近 6 倍，按它规划只会白白少训。
"""),
        code('''
probe_cfg = load_config(CONFIG_FILE, OVERRIDES + [
    "train.iterations=60", "train.eval_interval=1000000000", "train.log_interval=10",
    "train.eval_images=8", "train.batch_size=8", "train.save_interval=1000000000",
    "experiment.name=_bench",
])
train_probe(probe_cfg)
bench = Path(OUT_DIR) / "_bench" / "metrics.jsonl"
rows = [json.loads(l) for l in bench.read_text().splitlines() if l.strip()]
rows = [r for r in rows if r.get("split") == "train"]
shutil.rmtree(Path(OUT_DIR) / "_bench", ignore_errors=True)

a, b = rows[0], rows[-1]
it_s = (b["step"] - a["step"]) / max(b["t"] - a["t"], 1e-6)
print(f"\\n稳态 {it_s:.2f} it/s（{b['step'] - a['step']} 步增量，已排除启动开销）")
print("按 90% 计入周期性验证和存点的开销：")
for hours in (4, 8, 11):
    print(f"  {hours:>2} 小时 ≈ {int(it_s * 0.9 * 3600 * hours):>7,} 步")
print("\\n参考：v3 主实验上一次实测 9.84 it/s（60000 步 ≈ 1.7 小时）；v2 那一轮是 2.45 it/s。"
      "瓶颈是解码 1920×1280 的 JPEG，吞吐随这台会话分到的 CPU 而变，以上面量到的为准。")
'''),
        md("""
### 8b 两个基线（便宜，先拿到对照）

- `mean`：永远输出训练集均值。**任何模型必须显著优于它**，否则等于什么都没学到。
- `ridge`：闭式最小二乘 + 手工频谱特征，「不用深度学习的光学工程师」会怎么做。
  **这是真正有意义的对照** —— 打不过它，就该发表 ridge 而不是网络。

**ridge 必须被认真拟合，否则对照没有意义。** 第一轮它只看了 1600 张图（约占训练集 10%），
特征 3480 维比样本还多，惩罚强度还是拍脑袋定的 —— 一个被削弱的基线会让网络「显得」更好。
现在：默认用 20000 张（`train.ridge_images`，每个训练镜头约 7 张）、特征做标准化、
惩罚强度在 **val** 上扫 9 档后选最优（和网络用 val 选 `best.pt` 是同等待遇）。

`mean` 瞬间完成；`ridge` 要读 20000 张图，约 15 分钟，无需 GPU 训练。
基线用的是这个 run 的基底和训练镜头（含 `EXTRA_SETS`），所以每个 run 都有和自己同口径的基线。
"""),
        code('''
for kind in ("mean", "ridge"):
    print(f"\\n{'='*20} {kind} {'='*20}")
    train_probe(load_config(CONFIG_FILE, OVERRIDES + [
        f"train.eval_images={EVAL_IMAGES}", "train.batch_size=8",
    ]), model_kind=kind)
'''),
        md("""
### 8c 正式训练（**中断后重跑这一格即可续训**）

自动检测 `latest.pt`：存在就从那一步继续，并把中断前的 best 分数一起带回来
（否则每次续训的第一次评估都会无条件覆盖 best.pt，跑三段就只剩最后一段的最好成绩）。

两道保险：
- `save_interval` 按**步数**存
- `save_minutes` 按**墙钟**存 —— 运行时被杀是按时间发生的，按步数存不住
"""),
        code('''
ITERATIONS = 60000        # ← v3：训练镜头从 400 增到 2,691，每个镜头被抽到的次数少了约 7 倍。
                          #   v2 的 val 在约 26000 步后持平，那是因为 400 个镜头早被「背」下来了；
                          #   镜头多了，平台期应当晚得多，所以回到 60000 步（上一次实测 9.84 it/s ≈ 1.7 小时）。
                          #   第 9 格会判定预算够不够。学习率按 ITERATIONS 做余弦退火，所以这是
                          #   「一个 60000 步的 run」。学习曲线的各个点必须用同一个 ITERATIONS，否则比的是步数。
EVAL_EVERY = 2000         # 每多少步在 val 上评估一次并可能刷新 best
SAVE_EVERY = 500          # 步数存点
SAVE_MINUTES = 10         # 墙钟存点（Colab 断在时间上，这条更关键）

run_dir = Path(OUT_DIR) / cfg.experiment.name
latest = run_dir / "checkpoints" / "latest.pt"
resume, go = "", True
if latest.is_file():
    done = int(torch.load(latest, map_location="cpu", weights_only=False)["step"])
    if done >= ITERATIONS:
        go = False
        print(f"【无事可做】{cfg.experiment.name} 已经训练到 step {done}，不小于 ITERATIONS={ITERATIONS}。\\n"
              "  · 想开新一轮（换步数/超参）：在第 0 格改 RUN_NAME（测试 notebook 也要改成同名），重跑第 0–6 格。\\n"
              "  · 想在这一轮上继续加步数：把 ITERATIONS 调大。注意学习率曲线会随总步数重算。")
    else:
        resume = str(latest)
        print(f"发现断点：step {done}/{ITERATIONS} → 续训")
else:
    print("没有断点 → 从头开始")

if go:
    train_probe(load_config(CONFIG_FILE, OVERRIDES + [
        f"train.iterations={ITERATIONS}",
        f"train.eval_interval={EVAL_EVERY}",
        f"train.save_interval={SAVE_EVERY}",
        f"train.save_minutes={SAVE_MINUTES}",
        f"train.eval_images={EVAL_IMAGES}",
        "train.batch_size=8",
    ]), resume=resume)
'''),
        md("""
> **被中断了怎么办？** 重连运行时 → 依次跑第 0–4 格（几分钟）→ 直接跑本格。
> 它会自己找到 `latest.pt` 接着练。不需要改任何参数。
"""),
        md("""
## 9 · 训练曲线与诊断

读 `metrics.jsonl`（验证 + 训练两种记录）。上排是 val 指标，虚线是天花板，点线是 ridge / mean 基线；
下排是训练侧的信号。**看的是两者的关系**：

- val 持平而训练 loss 还在降 → 模型在**记忆训练镜头**，继续加步数没有意义；
- val 的 1σ 覆盖率随训练单调下降 → σ 越训越过度自信（测试 notebook 第 9 格负责事后标定）。

下面的文字诊断会把这两条自动判出来。
"""),
        code('''
import matplotlib.pyplot as plt
import numpy as np

rows = [json.loads(l) for l in (run_dir / "metrics.jsonl").read_text().splitlines() if l.strip()]
val = [r for r in rows if r.get("split") == "val"]
trn = [r for r in rows if r.get("split") == "train"]
print(f"{len(val)} validation records, {len(trn)} training log lines")

def _last_val(kind):                     # 基线的 val 成绩，画成参考线
    p = Path(OUT_DIR) / f"{cfg.experiment.name}_{kind}" / "metrics.jsonl"
    if not p.is_file():
        return {}
    rs = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    rs = [r for r in rs if r.get("split") == "val"]
    return rs[-1] if rs else {}
refs = {"mean": _last_val("mean"), "ridge": _last_val("ridge")}

def _smooth(y, k=10):
    y = np.asarray(y, float)
    return np.convolve(y, np.ones(k) / k, mode="valid") if len(y) >= k else y

fig, axes = plt.subplots(2, 4, figsize=(19, 7.2))
top = [("mtf50_mae", "val MTF50 MAE (cyc/px), lower is better"),
       ("field_rho", "val field-profile rho, higher is better"),
       ("sfr_mae", "val SFR MAE, lower is better"),
       ("coverage_1sigma", "val 1-sigma coverage (nominal 0.68)")]
for ax, (k, title) in zip(axes[0], top):
    xs = [r["step"] for r in val if k in r]; ys = [r[k] for r in val if k in r]
    ax.plot(xs, ys, "o-", ms=3, label="LensProbe")
    if k in ceiling: ax.axhline(ceiling[k], ls="--", c="k", lw=1, label="ceiling")
    for name, col in (("ridge", "C1"), ("mean", "C3")):
        if k in refs[name]: ax.axhline(refs[name][k], ls=":", c=col, lw=1.3, label=name)
    if k == "coverage_1sigma": ax.axhline(0.68, ls=":", c="r", lw=1, label="nominal")
    ax.set_title(title, fontsize=10); ax.set_xlabel("step"); ax.grid(alpha=.3); ax.legend(fontsize=8)

def _train(ax, key, title):
    xs = [r["step"] for r in trn if key in r]; ys = [r[key] for r in trn if key in r]
    if ys:
        s = _smooth(ys); ax.plot(xs[len(xs) - len(s):], s)
    ax.set_title(title, fontsize=10); ax.set_xlabel("step"); ax.grid(alpha=.3)
_train(axes[1][0], "table_l1", "train table L1 (smoothed)")
_train(axes[1][1], "nll", "train NLL (smoothed)")
xs = [r["step"] for r in val if "recall@1" in r]; ys = [r["recall@1"] for r in val if "recall@1" in r]
axes[1][2].plot(xs, ys, "o-", ms=3); axes[1][2].set_title("val blind-ID recall@1", fontsize=10)
axes[1][2].set_xlabel("step"); axes[1][2].grid(alpha=.3)
_train(axes[1][3], "it_s", "throughput since (re)start (it/s)")
plt.tight_layout(); plt.show()

if val:
    xs = [r["step"] for r in val]; ys = [r["mtf50_mae"] for r in val]
    ib = int(np.argmin(ys))
    print(f"\\n最好一次: step {xs[ib]}  mtf50_mae={ys[ib]:.5f}  (天花板 {ceiling.get('mtf50_mae', float('nan')):.5f})")
    for name in ("ridge", "mean"):
        if "mtf50_mae" in refs[name]:
            print(f"  {name:<6} val {refs[name]['mtf50_mae']:.5f}  → LensProbe 是它的 {ys[ib] / refs[name]['mtf50_mae']:.2f} 倍")

    # 平台期：第一个「此后再没有比它好 2% 以上的评估」
    plateau = next(xs[i] for i in range(len(ys)) if min(ys[i:]) > 0.98 * ys[i])
    wasted = 100 * (xs[-1] - plateau) / max(xs[-1], 1)
    if wasted < 10:
        print("\\nval 仍在改善（或刚到平台）→ 预算可能不够，回第 8c 格加大 ITERATIONS。")
    else:
        print(f"\\nval 自 step {plateau} 起不再有 >2% 的改善；此后 {wasted:.0f}% 的步数没有换来实质提升。")
        at = [r["table_l1"] for r in trn if plateau - 2000 < r["step"] <= plateau]
        end = [r["table_l1"] for r in trn if r["step"] > 0.9 * xs[-1]]
        if at and end:
            drop = 100 * (1 - np.mean(end) / np.mean(at))
            print(f"同期训练 table L1 下降了 {drop:.0f}%。")
            if drop > 15:
                print("  ⚠ 训练 loss 还在降而 val 持平 = 在记忆训练镜头：加步数无益，"
                      "要的是更多镜头多样性或更强的正则。")
    cov = [r["coverage_1sigma"] for r in val if "coverage_1sigma" in r]
    if len(cov) >= 2:
        print(f"1σ 覆盖率 {cov[0]:.2f} → {cov[-1]:.2f}（标称 0.68）"
              + ("：σ 越训越过度自信，测试 notebook 第 9 格会做事后标定。" if cov[-1] < 0.6 else ""))
'''),
        md("""
## 10 · 收尾确认

确认权重确实躺在 Drive 上（而不是随运行时一起消失）。

**测试请换一台机器。** 关掉当前训练运行时，新开一个 Colab GPU，打开 `02_test_colab.ipynb` 从第 0 格跑。两台 `/content` 互不相通，测试本会自己从 Drive 拷 tar、读 `best.pt`。
"""),
        code('''
print("Drive 上的产物：")
for p in sorted(Path(OUT_DIR).rglob("*.pt")):
    print(f"  {p.stat().st_size/2**20:8.1f} MB  {p.relative_to(OUT_DIR)}")
print(f"\\n基底: {Path(BASIS_PATH).stat().st_size/2**20:.1f} MB")
print(f"划分: {SPLIT_FILE}")
print("\\n下一步：关掉本运行时，新开 GPU，打开 02_test_colab.ipynb 从第 0 格跑。")
'''),
    ]


# --------------------------------------------------------------------------- #
# testing notebook
# --------------------------------------------------------------------------- #
def test_cells() -> list:
    return [
        md("""
# LensProbe — Colab 测试与结果分析

**只在训练结束后运行。** 这里第一次、也是唯一一次使用 `test` 划分。

本 notebook **独立于训练运行时**：另开一台 GPU 即可，不要求训练那台还活着。
第 0–4 格会重新挂 Drive、解压代码、把 tar 拷到本机本地盘，然后读 Drive 上的 `best.pt`。

### 三个划分的职责（不要混用）

| 划分 | 何时用 | 用途 |
|---|---|---|
| `train` | 训练中 | 拟合权重、拟合低秩基底 |
| `val` | 训练中周期性 | 选 `best.pt`、看曲线 |
| **`test`** | **训练完成后一次** | **本 notebook 的全部结果** |

划分是**按镜头**切的，所以 test 里的镜头在训练中从未以任何形式出现过。
划分文件存在 Drive，训练与测试读的是同一份。

**数据是 v3**：test 有 300 个镜头（v2 只有 50 个），其中 v2 原来的 50 个仍在里面 —— 第 6c 格单独在那 50 个上评估，
可以和 v2 的结果在**同一批镜头**上直接比较。

**第 0 格的 `RUN_NAME` 和 `EXTRA_SETS` 必须与训练时完全一致。** 第 5 格会把当前配置和 checkpoint 里存的配置核对，
不一致就停下，不会拿错的配置去评估。

### 步骤

| 格 | 内容 |
|---|---|
| 0–4 | 环境 / Drive / 代码 / 数据（**本机重建**，不依赖训练会话） |
| 5 | **列出所有权重**，选一个（默认 best）；核对配置与训练时一致 |
| 6 | 主结果：test 划分上的完整指标；6b 泛化差距；**6c 与 v2 在同一批 50 个镜头上比较** |
| 7 | ridge 体检（旧版就地重拟合）+ 与基线和天花板的对照表 + **置信区间**（按镜头配对 bootstrap）|
| 8 | 逐视场误差曲线（含基线） |
| 9 | 不确定度：覆盖率 + **事后标定**（val 拟合、test 检验） |
| 10 | 盲镜头识别（检索） |
| 11 | 单图光学体检报告（定性） |
| 12 | 植入缺陷检测曲线 |
| 13 | 汇总导出到 Drive |
| 14 | **学习曲线**：把 `reports/` 下所有 run 排成一张表（训练镜头数 → test/train 误差） |
"""),
        md("## 0 · 路径\n\n`RUN_NAME` 与 `EXTRA_SETS` 照抄训练 notebook 的值。"),
        code(CFG_BLOCK),
        md("## 1 · GPU"),
        code(GPU_CELL),
        md("## 2 · 挂载 Drive\n\n若上次第 0 格在挂载前建过本地空壳，这一格会先清掉再挂。"),
        code(DRIVE_CELL),
        md("## 3 · 项目代码"),
        code(PROJECT_CELL),
        md("## 4 · 数据（本地盘）\n\n这是**新机器上的本地盘**，不是训练那台的 `/content`。必须从 Drive 再拷一遍 tar。挂载断了会自动重挂再试。"),
        code(DATA_CELL),
        md("## 5 · 配置 + 权重清单\n\n列出 Drive 上所有 checkpoint 及其 step / 验证指标，然后选一个。"),
        code(CONFIG_CELL),
        code('''
from lensprobe.pipeline import build_context, build_basis, basis_ceiling
ctx = build_context(cfg); basis = build_basis(ctx, verbose=False, on_mismatch="error")
ceiling = basis_ceiling(ctx, basis, "test")

print(f"{'checkpoint':<46}{'step':>8}{'val mtf50_mae':>16}")
ckpts = sorted(Path(OUT_DIR).rglob("*.pt"))
for p in ckpts:
    try:
        d = torch.load(p, map_location="cpu", weights_only=False)
        m = d.get("extra", {}).get("metrics", {}).get("mtf50_mae")
        print(f"{str(p.relative_to(OUT_DIR)):<46}{d.get('step','?'):>8}"
              f"{(f'{m:.5f}' if m is not None else '-'):>16}")
    except Exception as e:
        print(f"{str(p.relative_to(OUT_DIR)):<46}   读取失败: {e}")
'''),
        code('''
# ← 选权重。默认用主模型的 best（在 val 上最好的那一版，不是最后一版）
CKPT = str(Path(OUT_DIR) / cfg.experiment.name / "checkpoints" / "best.pt")
assert Path(CKPT).is_file(), f"没有 {CKPT} —— 从上一格的清单里挑一个填进来"
_d = torch.load(CKPT, map_location="cpu", weights_only=False)
print(f"选定: {CKPT}\\n  step={_d['step']}  val mtf50_mae="
      f"{_d.get('extra',{}).get('metrics',{}).get('mtf50_mae','?')}")
print("\\n注意：best 是按 val 选的。test 的数字必然略差，这才是诚实的泛化估计。")

# 训练和测试是两个 notebook、两台机器，EXTRA_SETS 要手抄一遍。抄漏一条（比如 max_train_lenses）
# 评估也照样会跑，只是评的已经不是训练的那个模型 —— 所以和 checkpoint 里存的配置对一遍。
from lensprobe.evaluate import config_drift
drift = config_drift(cfg, _d["config"])
if drift:
    print("\\n⚠ 当前配置与这个 checkpoint 训练时的配置不一致：")
    for line in drift:
        print("  -", line)
    raise AssertionError(
        "第 0 格的 EXTRA_SETS / RUN_NAME 要和训练 notebook 完全一致。逐条看上面的差异，改好后重跑第 0、5 格。"
    )
print("配置核对通过：与训练时一致（路径、worker 数这类不影响结果的项不参与比较）。")

SIGMA_SCALE = 1.0      # 第 9 格会按 val 拟合出标定系数并覆盖它；没跑第 9 格就保持 1（原始 σ）
SIGMA_SCALE_95 = None  # 同上，95% 区间半宽（原始 σ 的倍数）；None = 报告里不画 95% 带
'''),
        md("""
## 6 · 主结果 — test 划分

一次跑完，输出逐镜头 CSV 与完整 JSON。每个指标旁边都会打印天花板。
"""),
        code('''
from lensprobe.evaluate import evaluate_split, print_summary

# 旧版 project.zip 会在这里因设备不一致而崩；第 3 格已经拦住了旧包，所以不再需要现场补丁。
res = evaluate_split(cfg, CKPT, split="test",
                     out_path=f"{REPORT_DIR}/eval_test_lensprobe.json")
print_summary(res)
'''),
        md("""
### 6b 泛化差距：同一个权重，在**训练过的镜头**上 vs **没见过的镜头**上

训练曲线里 val 持平、训练 loss 还在降，自然的解读是「模型在记忆训练镜头」。但那只是**推断**
（loss 和指标不在同一把尺子上）。直接的检验是：同一个权重、同一套协议，去评估训练镜头。

不能直接比绝对误差 —— 训练镜头和 test 镜头难度不同（首轮 val 与 test 的 mean 基线就差 26%）。
所以每个划分都用**它自己那批镜头**算两个参照：

- **天花板**：把真值表过一遍基底的往返误差，是任何受基底约束的模型在这批镜头上的下限；
- **mean 基线**：预测平均表，是「什么都不知道」能达到的水平。

核心指标是 **remaining = (模型 − 天花板) / (mean − 天花板)**：可约误差里还没被消除的比例。0 是满分，1 等于没学。
如果模型真的学到了光学，它在训练镜头和新镜头上的 remaining 应当接近；如果是记忆，训练镜头会低得多。

训练镜头随机抽与 test 同样多的（v3 是 300 个，区间才可比），三个划分都用同样的 48 个确定性 patch、
每镜头同样的图数上限，盲识别的图库也都是各自的镜头列表。程序会自动判定：**大差距 / 中等差距 / 无可检出差距**，
并且在训练镜头上都没学好时判为 **UNDERFIT**，不会把「什么都没学会」误读成「泛化良好」。

**怎么读 v3 的结果**：v2 的差距是 2.78 倍（区间 2.00–3.83）。如果加镜头真的在起作用，这个比值应当明显缩小，
同时 test 的 remaining 下降。注意两件事同时可能发生：test 变好（好事）；train 变差（模型不再能「背」下所有镜头）。
后者会让比值缩小而不一定意味着泛化变好 —— 所以看 test 的 remaining 本身，而不只是比值。

⚠ 局限：模型训练时见过这些镜头的**全部图像**，所以训练-测试差距里同时包含「记住了镜头」和「记住了图像」，
两者无法分开。这一格只推理、不训练，约几分钟；它不用 test 做任何选择，只做诊断。
"""),
        code('''
from lensprobe import gap
import numpy as np, matplotlib.pyplot as plt

gap_res = gap.generalisation_gap(cfg, CKPT, out_path=f"{REPORT_DIR}/gap.json")
print("\\n" + gap.format_report(gap_res))

S = gap_res["summary"]; splits = ["train", "val", "test"]
rem = [S[k]["remaining"] for k in splits]
lo = [S[k]["remaining_ci"][0] for k in splits]; hi = [S[k]["remaining_ci"][1] for k in splits]
fig, ax = plt.subplots(figsize=(5.8, 4.2))
ax.bar(splits, rem, color=["C2", "C1", "C3"], width=0.55)
ax.errorbar(splits, rem, yerr=[np.subtract(rem, lo), np.subtract(hi, rem)], fmt="none", ecolor="k", capsize=4)
ax.axhline(1.0, ls=":", c="k", lw=1); ax.axhline(0.0, ls="--", c="k", lw=1)
ax.set_ylim(0, max(1.05, max(hi) * 1.05))
ax.set_ylabel("remaining fraction (0 = ceiling, 1 = mean baseline)")
ax.set_title("Same checkpoint: trained-on lenses vs unseen lenses")
ax.grid(alpha=.3, axis="y")
plt.tight_layout(); plt.show()
'''),
        md("""
### 6c 与 v2 在**同一批 50 个镜头**上比较

v3 的 test 是 300 个镜头，v2 的是 50 个 —— 绝对数字不能直接比（镜头集不同，难度不同，R@1 的图库大小也不同）。
但 v2 那 50 个 test 镜头原样保留在 v3 的 test 里，所以可以只在这 50 个上评估：同一批镜头、同样的
「天花板 / mean 基线」归一化，**唯一的差别是模型见过多少训练镜头**。

- `remaining` 用这 50 个镜头自己的天花板和 mean 基线归一化，所以不受基底换了（400 → 2,691 个镜头拟合）的影响；
- R@1 的图库是这 50 个镜头本身（和 v2 同样是 50 选 1），所以可以直接比；
- 如果 Drive 上还留着 v2 那一轮的逐镜头结果（`reports/eval_test_lensprobe.json`），还会做一次**配对** bootstrap。

**自检**：用 `EXTRA_SETS = ["data.max_train_lenses=400"]` 训出来的那个 run 应当大致复现 v2 的数字（差别来自新的镜头均衡采样、
更大的 val 集、新基底）。复现不了，说明流水线哪里变了，那就先查这个，再谈加镜头的效果。
"""),
        code('''
from lensprobe import gap, bootstrap as bs

# docs/RESULTS.md §3.4.3：v2 模型（400 个训练镜头）在这 50 个 test 镜头上的结果
V2 = {"remaining": 0.264, "remaining_ci": (0.195, 0.354), "net": 0.02260, "ceiling": 0.00255,
      "mean_baseline": 0.07837, "recall@1": 0.652}

legacy_test = ctx.legacy.get("test", [])
if not legacy_test:
    print("这份划分里没有 v2 的 test 镜头信息（划分不是从 v3 manifest 来的）—— 跳过本格。")
else:
    leg = gap.lens_set_summary(cfg, CKPT, legacy_test, out_path=f"{REPORT_DIR}/eval_test_legacy50.json")
    n_tr = len(ctx.lenses("train"))
    lo, hi = leg["remaining_ci"]
    print(f"{'':<26}{'remaining':>11}{'95% 区间':>20}{'MTF50 MAE':>12}{'天花板':>10}{'mean':>10}{'R@1':>8}")
    print(f"{'v2 模型（400 训练镜头）':<22}{V2['remaining']:>11.3f}   [{V2['remaining_ci'][0]:.3f}, {V2['remaining_ci'][1]:.3f}]"
          f"{V2['net']:>12.5f}{V2['ceiling']:>10.5f}{V2['mean_baseline']:>10.5f}{V2['recall@1']:>8.3f}")
    print(f"{f'本 run（{n_tr} 训练镜头）':<22}{leg['remaining']:>11.3f}   [{lo:.3f}, {hi:.3f}]"
          f"{leg['net']:>12.5f}{leg['ceiling']:>10.5f}{leg['mean_baseline']:>10.5f}{(leg['recall@1'] or float('nan')):>8.3f}")
    drop = 100 * (1 - leg["remaining"] / V2["remaining"])
    print(f"\\n同一批 {len(legacy_test)} 个镜头：remaining {V2['remaining']:.3f} → {leg['remaining']:.3f}"
          f"（可约误差{'减少' if drop >= 0 else '增加'} {abs(drop):.0f}%）。")
    if lo > V2["remaining_ci"][1]:
        print("  → 比 v2 更差，且两个区间不重叠。")
    elif hi < V2["remaining_ci"][0]:
        print("  → 比 v2 更好，且两个区间不重叠。")
    else:
        print("  → 两个区间有重叠；下面的配对比较更有说服力（同一批镜头，逐镜头配对）。")

    v2_json = Path(DRIVE_DIR) / "reports" / "eval_test_lensprobe.json"        # v2 那一轮写在 reports/ 根目录
    if v2_json.is_file():
        v2_pl = bs.load_per_lens(v2_json)
        paired = bs.compare(leg["per_lens"], v2_pl, ("mtf50_mae", "center_mtf50_mae", "corner_mtf50_mae", "sfr_mae"))
        print("\\n" + bs.format_report(paired, f"本 run", "v2"))
        bs.save(f"{REPORT_DIR}/bootstrap_vs_v2.json", {"a": "this run", "b": str(v2_json), "comparisons": {"v2": paired}})
    else:
        print(f"\\n（没找到 {v2_json}，跳过配对比较。把 v2 那一轮的 eval_test_lensprobe.json 放回 reports/ 根目录即可。）")
'''),
        md("""
## 7 · 对照表

没有对照的绝对数字没有意义。三条参考线：

- **天花板**：基底往返误差，任何受基底约束的模型的下限
- **mean**：预测训练均值 —— 必须被显著击败，否则等于没学
- **ridge**：经典闭式方法 —— **打不过它就该用它**

### 7a ridge 体检
对照只有在 ridge 被认真拟合时才公平。第一轮它只看了 1600 张图、惩罚强度没调，会让网络显得更好。
下面这格先看 Drive 上的 ridge 是不是强化版（权重里记着拟合张数和 λ）；**如果是旧版，就地重拟合**：
只用 train 拟合、val 选 λ，**不碰 test**，约 15 分钟（读 20000 张图）。
"""),
        code('''
from lensprobe.train_probe import train_probe

ridge_ck = Path(OUT_DIR) / (cfg.experiment.name + "_ridge") / "checkpoints" / "best.pt"
info = {}
if ridge_ck.is_file():
    info = torch.load(ridge_ck, map_location="cpu", weights_only=False).get("extra", {}).get("ridge", {})
if info:
    print(f"ridge 已是强化版：{info['n_fit']} 张拟合，{info['n_features']} 维特征，"
          f"λ={info['lambda']:g}（val MTF50 MAE {info['val_mtf50_mae']:.5f}）")
else:
    print("⚠ Drive 上的 ridge 是旧版（只拟合了 1600 张、惩罚强度未调）→ 就地重拟合 …\\n")
    train_probe(load_config(CONFIG_FILE, OVERRIDES + [f"train.eval_images={EVAL_IMAGES}"]),
                model_kind="ridge")
'''),
        code('''
rows = {}
for kind in ("mean", "ridge", "lensprobe"):
    sfx = "" if kind == "lensprobe" else f"_{kind}"
    ck = Path(OUT_DIR) / (cfg.experiment.name + sfx) / "checkpoints" / "best.pt"
    if kind == "lensprobe": ck = Path(CKPT)
    if not ck.is_file():
        print(f"跳过 {kind}（没有 {ck}）"); continue
    r = evaluate_split(cfg, str(ck), split="test", model_kind=kind,
                       out_path=f"{REPORT_DIR}/eval_test_{kind}.json")
    rows[kind] = (r["metrics"], r.get("retrieval", {}))

KEYS = [("mtf50_mae","MTF50 MAE↓"),("center_mtf50_mae","中心↓"),("corner_mtf50_mae","边角↓"),
        ("field_rho","field ρ↑"),("asym_mae","不对称↓"),("sfr_mae","SFR↓"),("fwhm_mae_px","色差↓")]
hdr = f"{'模型':<14}" + "".join(f"{t:>13}" for _, t in KEYS) + f"{'R@1↑':>8}"
print("\\n" + hdr); print("-"*len(hdr))
print(f"{'天花板':<14}" + "".join(f"{ceiling.get(k,float('nan')):>13.5f}" for k,_ in KEYS) + f"{'-':>8}")
for kind, (m, ret) in rows.items():
    print(f"{kind:<14}" + "".join(f"{m.get(k,float('nan')):>13.5f}" for k,_ in KEYS)
          + f"{ret.get('recall@1',float('nan')):>8.3f}")

if "ridge" in rows and "lensprobe" in rows:
    a, b = rows["ridge"][0]["mtf50_mae"], rows["lensprobe"][0]["mtf50_mae"]
    print(f"\\n主模型相对 ridge: {100*(1-b/a):+.1f}%  ", end="")
    print("→ 网络有价值" if b < a else "→ ⚠ 打不过经典基线，按 docs/METHOD.md §5.6 应当采用 ridge")
'''),
        md("""
### 7b 置信区间：「好 34%」是运气吗？

测试集有 300 个镜头（v2 只有 50 个），上面那个百分比仍然是一次抽样的点估计。这一格给它加区间。三个设计要点：

- **以镜头为重采样单位**：同一镜头的 ~16 张图共享同一个目标，不是 16 个独立样本。按图像重采样会把区间缩窄很多，让任何结果都显得板上钉钉。
- **配对**：两个模型在同一批镜头上打分，每次重采样抽同一批镜头。镜头难度差一个数量级，不配对的话区间会被难度吞掉。
- **给两种「好多少」**：*汇总* = `1 − mean(A)/mean(B)`，和评估表同口径，但由误差最大（最锐）的镜头主导；*典型镜头* = 逐镜头误差比的几何平均，每个镜头权重相同。再加胜负数和精确符号检验 —— 区间说明差距是否显著，胜率说明是不是**稳定**地赢。

那个模拟是在 50 个镜头下做的，覆盖率约 89% / 92%（名义 95%），请当作约 90% 的区间读。镜头数增加到 300 之后，percentile 区间应当更接近名义值，但这一点没有重做模拟，不要当作已验证。
"""),
        code('''
from lensprobe import bootstrap as bs
import numpy as np, matplotlib.pyplot as plt

a_pl = bs.load_per_lens(f"{REPORT_DIR}/eval_test_lensprobe.json")
boot = {}
for kind in ("ridge", "mean"):
    pth = Path(REPORT_DIR) / f"eval_test_{kind}.json"
    if pth.is_file():
        boot[kind] = bs.compare(a_pl, bs.load_per_lens(pth), bs.DEFAULT_KEYS)
        print("\\n" + bs.format_report(boot[kind], "lensprobe", kind))
bs.save(f"{REPORT_DIR}/bootstrap_test.json", {"a": "lensprobe", "comparisons": boot})

m = boot["ridge"]["metrics"]
keys = [k for k, v in m.items() if v["rel_improvement"] is not None]
fig, ax = plt.subplots(figsize=(8, 0.55 * len(keys) + 1.6))
for j, k in enumerate(keys):
    for dy, lab, val, ci, col in (
        (-0.14, "pooled", m[k]["rel_improvement"], m[k]["rel_improvement_ci"], "C0"),
        (+0.14, "typical lens", m[k]["typical_improvement"], m[k]["typical_improvement_ci"], "C1"),
    ):
        ax.errorbar(100 * val, j + dy, xerr=[[100 * (val - ci[0])], [100 * (ci[1] - val)]],
                    fmt="o", color=col, capsize=3, label=lab if j == 0 else None)
ax.axvline(0, c="k", lw=1)
ax.set_yticks(range(len(keys))); ax.set_yticklabels(keys); ax.invert_yaxis()
ax.set_xlabel("error reduction of LensProbe vs ridge (%), ~90% intervals")
ax.grid(alpha=.3, axis="x"); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
'''),
        md("## 8 · 逐视场误差\n\n平均值会掩盖「难度全在边角」这一事实。误差应随视场增大 —— 若不然，模型可能在利用别的东西。\n\n（图内文字用英文：Colab 默认没有中文字体，中文会显示成方框。）"),
        code('''
import numpy as np, matplotlib.pyplot as plt
prof = np.array(res["field_profile_mae"])
r = np.linspace(0, 1, len(prof))
fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.plot(r, prof, lw=2, label="LensProbe")
for kind, col in (("ridge", "C1"), ("mean", "C3")):
    pth = Path(REPORT_DIR) / f"eval_test_{kind}.json"
    if pth.is_file():
        bp = np.array(json.loads(pth.read_text(encoding="utf-8")).get("field_profile_mae", []))
        if bp.size: ax.plot(np.linspace(0, 1, bp.size), bp, ls=":", c=col, lw=1.6, label=kind)
ax.axhline(ceiling.get("mtf50_mae", np.nan), ls="--", c="k", lw=1, label="ceiling (all-field mean)")
ax.set_xlabel("normalised field (0 = centre, 1 = corner)"); ax.set_ylabel("MTF50 MAE (cyc/px)")
ax.set_title("Error vs field position (test)"); ax.grid(alpha=.3); ax.legend()
plt.tight_layout(); plt.show()
print(f"中心 {prof[0]:.5f} → 边角 {prof[-1]:.5f}  (比值 {prof[-1]/max(prof[0],1e-9):.2f})")
'''),
        md("""
## 9 · 不确定度：覆盖率与事后标定

模型输出误差棒。只有当 1σ 区间真的覆盖约 68.3% 的真值时，它才是**测量**而不是猜测。

首轮实测 1σ 覆盖率只有 0.349，2σ 只有 0.597：σ 小了约 2.3 倍，而且 1σ、2σ 反推出的倍数几乎一致，
说明误差大体是高斯形状、只是整体尺度偏小 —— 这类**尺度错误**可以不重训就修：
在 **val** 上拟合一个系数 T，使 `T·σ` 覆盖 68.3%，再拿到 **test** 上检验（test 不参与拟合）。

**标定只修覆盖率，不修区分能力。** 若 σ 本身排不出「哪些估计更差」（`unc_rho` 低），乘个常数改变不了这一点。
程序会自动检查三件事并报警：系数能否迁移到 test、误差的形状对不对（用没参与拟合的 2σ 检验）、
误差是否随视场位置变化（一个全局系数无法同时适配中心和边角）。
"""),
        code('''
from lensprobe.calibration import (
    NOMINAL_1SIGMA, NOMINAL_2SIGMA, assess, calibrate, save_calibration,
)

res_val = evaluate_split(cfg, CKPT, split="val", out_path=f"{REPORT_DIR}/eval_val_lensprobe.json")
rep = calibrate(res_val["uncertainty"], res["uncertainty"])
rep["problems"] = assess(rep)
T = rep["sigma_scale"]
S95, K95 = rep["interval_scales"]["95.4"], rep["interval_scales"]["k95"]

def _row(label, t):
    print(f"  {label:<14}{t['coverage_1sigma']:>9.3f}{t['coverage_2sigma']:>9.3f}")
print(f"σ 标定系数 T = {T:.3f}   （在 val 上拟合；test 只用来检验）")
print(f"  {'':<14}{'1σ':>9}{'2σ':>9}      标称 {NOMINAL_1SIGMA:.3f} / {NOMINAL_2SIGMA:.3f}")
_row("val  原始", rep["fit_split"]["before"]);   _row("val  标定后", rep["fit_split"]["after"])
print("  （val 的 1σ 标定后等于标称是拟合的必然结果；val 的 2σ 和 test 两项才是检验）")
_row("test 原始", rep["apply_split"]["before"]); _row("test 标定后", rep["apply_split"]["after"])
print("\\n  test 标定后，按视场三等分：")
for g, v in rep["apply_split"]["after"]["groups"].items():
    print(f"    {g:<8}{v['coverage_1sigma']:>9.3f}{v['coverage_2sigma']:>9.3f}")

print(f"\\n区间半宽（以原始 σ 的倍数计）：68.3% → {T:.3f}；95.4% → {S95:.3f}"
      f"（= 校准 σ 的 {K95:.2f} 倍；高斯尾部应为 2.00，超出部分就是尾部偏重的程度）")
for lab, key in (("val ", "fit_split"), ("test", "apply_split")):
    r95 = rep[key]["interval95"]
    print(f"  95.4% 区间覆盖率 {lab}: {r95['coverage']:.3f}   按视场 "
          + "  ".join(f"{g} {v['coverage']:.2f}" for g, v in r95["groups"].items()))
print("  （95% 系数是单独拟合的，不是 68% 系数乘 2；它在 val 上等于标称是拟合的必然，test 一项才是检验）")

rho = res["metrics"].get("unc_rho")
print(f"\\nσ 与实际误差的秩相关 ρ = {rho:.3f}（标定不会改变它；越高越能用 σ 判断该不该信这次估计）")

if rep["problems"]:
    print("\\n⚠ 这个系数不能照单全收：")
    for line in rep["problems"]:
        print("  -", line)
else:
    print("\\n✓ 系数可迁移到 test，误差形状吻合。")

# 只有在确实让 test 覆盖率更接近标称时才采用，否则保持原始 σ
b1 = abs(rep["apply_split"]["before"]["coverage_1sigma"] - NOMINAL_1SIGMA)
a1 = abs(rep["apply_split"]["after"]["coverage_1sigma"] - NOMINAL_1SIGMA)
SIGMA_SCALE = T if a1 < b1 else 1.0
print(f"\\n后续报告使用的 σ 系数: {SIGMA_SCALE:.3f}" + ("" if SIGMA_SCALE != 1.0 else "（标定未改善 test，保持原始 σ）"))

# 95% 带同理：只有在 test 上确实比「原始 2σ」更接近 95.4% 时才采用
b95 = abs(rep["apply_split"]["before"]["coverage_2sigma"] - NOMINAL_2SIGMA)
a95 = abs(rep["apply_split"]["interval95"]["coverage"] - NOMINAL_2SIGMA)
SIGMA_SCALE_95 = S95 if a95 < b95 else None
print(f"报告里的 95% 带使用半宽系数: " + (f"{SIGMA_SCALE_95:.3f}" if SIGMA_SCALE_95 else "无（标定未改善，不画 95% 带）"))

meta = dict(checkpoint=CKPT, fit_split="val", apply_split="test",
            applied_scale=SIGMA_SCALE, applied_scale_95=SIGMA_SCALE_95)
save_calibration(Path(OUT_DIR) / cfg.experiment.name / "calibration.json", rep, **meta)
save_calibration(f"{REPORT_DIR}/calibration.json", rep, **meta)
'''),
        code('''
import numpy as np, matplotlib.pyplot as plt
b, a = rep["apply_split"]["before"], rep["apply_split"]["after"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

x, w = np.arange(2), 0.27
axes[0].bar(x - w, [b["coverage_1sigma"], b["coverage_2sigma"]], w, label="raw sigma")
axes[0].bar(x, [a["coverage_1sigma"], a["coverage_2sigma"]], w, label=f"sigma x {T:.2f} (68% scale)")
axes[0].bar([1 + w], [rep["apply_split"]["interval95"]["coverage"]], w, color="C2",
            label=f"separate 95% scale (x {S95:.2f})")
for xi, nom in zip(x, (NOMINAL_1SIGMA, NOMINAL_2SIGMA)):
    axes[0].plot([xi - .45, xi + .45], [nom, nom], "k--", lw=1)
axes[0].set_xticks(x); axes[0].set_xticklabels(["68% band", "95% band"]); axes[0].set_ylim(0, 1.05)
axes[0].set_ylabel("coverage"); axes[0].set_title("Test coverage (dashed = nominal)"); axes[0].legend(fontsize=7)

names = list(a["groups"]); xg = np.arange(len(names))
axes[1].bar(xg - w/2, [b["groups"][n]["coverage_1sigma"] for n in names], w, label="raw sigma")
axes[1].bar(xg + w/2, [a["groups"][n]["coverage_1sigma"] for n in names], w, label=f"sigma x {T:.2f}")
axes[1].axhline(NOMINAL_1SIGMA, ls="--", c="k", lw=1)
axes[1].set_xticks(xg); axes[1].set_xticklabels(names); axes[1].set_ylim(0, 1.05)
axes[1].set_ylabel("1-sigma coverage"); axes[1].set_title("By field third (centre / mid / corner)"); axes[1].legend(fontsize=8)
plt.tight_layout(); plt.show()
'''),
        md("## 10 · 盲镜头识别\n\n把估计出的表当指纹，在 test 镜头库里找回是哪只镜头。"),
        code('''
ret = res.get("retrieval", {})
print(f"图库大小 {ret.get('gallery_size')} 只镜头（全部为训练中未见过的 test 镜头）")
for k in ("recall@1","recall@5","recall@10"):
    if k in ret: print(f"  {k:<12}{ret[k]:.3f}")
print(f"  中位排名     {ret.get('median_rank','?')}")
print(f"\\n随机猜测的 R@1 ≈ {1/max(ret.get('gallery_size',1),1):.3f}")
'''),
        md("## 11 · 单图光学体检报告\n\n最终交付物长什么样：一张照片 → 一页报告。已知镜头时叠加真值便于核对。"),
        code('''
from lensprobe.engine import pick_device
from lensprobe.models import LensProbeNet
from lensprobe.report import write_report
from IPython.display import Image, display

device = pick_device(cfg.train.device)
model = LensProbeNet(cfg, build_basis(ctx, verbose=False, on_mismatch="error")).to(device)
model.load_state_dict(torch.load(CKPT, map_location=device, weights_only=False)["model"])

rec = ctx.index.restrict(ctx.lenses("test")).records[0]
s = write_report(model, cfg, rec.ab, f"{REPORT_DIR}/single", device,
                 gt_table=ctx.lenslib.load(rec.lens), n_repeats=4,
                 sigma_scale=SIGMA_SCALE, sigma_scale_95=SIGMA_SCALE_95)
print(f"68% 带使用 σ 系数 {SIGMA_SCALE:.2f}" + ("（已标定）" if SIGMA_SCALE != 1.0 else "（原始，未标定）")
      + (f"；95% 带使用 {SIGMA_SCALE_95:.2f}" if SIGMA_SCALE_95 else "；不画 95% 带"))
print(f"图像 {Path(rec.ab).name} | 镜头 {rec.lens}")
print(f"  MTF50 中心 {s['mtf50_center_cyc_per_px']:.4f} (真值 {s['ground_truth']['mtf50_center_cyc_per_px']:.4f})")
print(f"  MTF50 边角 {s['mtf50_corner_cyc_per_px']:.4f} (真值 {s['ground_truth']['mtf50_corner_cyc_per_px']:.4f})")
print(f"  判定 {s['verdict']}（打分阶数 {s['asymmetry_orders']}）")
display(Image(filename=s["figure"]))
'''),
        md("""
## 12 · 植入缺陷检测

数据集里没有真实的装配缺陷，所以做法是**植入已知幅度的缺陷**再看能否检出。

⚠️ 本数据集的标签在方位上严格 180° 周期，**所有奇数阶恒为零**，
所以只能植入 order 4。用 order 1（偏心）会得到 AUC≈0.5，
原因是算术上不可能，与模型无关（见 `docs/RESULTS.md §0.4`）。
"""),
        code('''
# 进程内跑，不调 scripts/…。Colab 的 cwd 或 Drive zip 缺脚本时，
# `python scripts/asymmetry_experiment.py` 会以退出码 2 直接死。
import random
import numpy as np
from lensprobe.asymmetry import (
    asymmetry_score, detection_rate, perturb_image, perturb_table, roc_auc,
)
from lensprobe.data import load_image, sample_patches
from lensprobe.engine import pick_device
from lensprobe.models import LensProbeNet
from lensprobe.pipeline import build_basis

def _estimate(model, cfg, image, device):
    rng = random.Random(cfg.patch.jitter_seed)
    patches, coords = sample_patches(
        image, cfg.patch.n_eval, cfg.patch.size, cfg.patch.n_strata, rng,
        oversample=cfg.patch.oversample,
        keep_quantile=cfg.patch.min_gradient_quantile,
    )
    with torch.no_grad():
        out = model(patches.unsqueeze(0).to(device), coords.unsqueeze(0).to(device))
    return out["table"].float()[0].cpu()

device = pick_device(cfg.train.device)
basis = build_basis(ctx, verbose=False, on_mismatch="error")
model = LensProbeNet(cfg, basis).to(device)
model.load_state_dict(torch.load(CKPT, map_location=device, weights_only=False)["model"])
model.eval()

records = list(ctx.index.restrict(ctx.lenses("test")).records)
rng = random.Random(0)
rng.shuffle(records)
records = records[:32]
amplitudes = [0.5, 1.0, 2.0, 4.0]
order, n_sfr = 4, cfg.data.n_sfr_out
score_orders = tuple(dict.fromkeys((order, *cfg.loss.asymmetry_orders)))
print(f"[asym] {len(records)} images, order={order}, amplitudes={amplitudes}, scoring {list(score_orders)}")

controls = []
planted = {a: [] for a in amplitudes}
truth = {a: [] for a in amplitudes}
for i, record in enumerate(records):
    image = load_image(record.ab)
    gt = ctx.lenslib.load(record.lens)
    controls.append(asymmetry_score(_estimate(model, cfg, image, device), n_sfr, orders=score_orders))
    for amp in amplitudes:
        phase = rng.uniform(0, 2 * np.pi)
        pred = _estimate(model, cfg, perturb_image(image, amp, order, phase), device)
        gt_pert = perturb_table(gt, n_sfr, amp, order, phase)
        planted[amp].append(asymmetry_score(pred, n_sfr, orders=score_orders))
        truth[amp].append(asymmetry_score(gt_pert, n_sfr, orders=score_orders))
    if (i + 1) % 8 == 0:
        print(f"  {i + 1}/{len(records)} images", flush=True)

control = np.array(controls)
asym_rows = []
for amp in amplitudes:
    pos = np.array(planted[amp])
    row = {
        "amplitude_px": amp,
        "auc": float(roc_auc(pos, control)),
        "tpr_at_5pct_fpr": float(detection_rate(pos, control, 0.05)),
        "mean_estimated_asymmetry": float(pos.mean()),
        "mean_true_asymmetry": float(np.mean(truth[amp])),
        "mean_control_asymmetry": float(control.mean()),
    }
    asym_rows.append(row)
    print(f"  amp={amp:>5.2f}px  AUC={row['auc']:.3f}  TPR@5%FPR={row['tpr_at_5pct_fpr']:.3f}  "
          f"asym est={row['mean_estimated_asymmetry']:.4f} true={row['mean_true_asymmetry']:.4f}")

payload = {
    "split": "test", "order": order, "n_images": len(records),
    "checkpoint": CKPT, "score_orders": list(score_orders),
    "control_asymmetry_mean": float(control.mean()), "rows": asym_rows,
}
out_json = Path(REPORT_DIR) / "asym_order4.json"
out_png = Path(REPORT_DIR) / "asym_order4.png"
out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

# Figure（面向对象接口）而不是 pyplot：这里只写文件。matplotlib.use("Agg") 是全局的，
# 在笔记本里调用会把整个内核的后端永久切走，之后所有 plt.show() 都静默地什么也不显示。
from matplotlib.figure import Figure
amps = [r["amplitude_px"] for r in asym_rows]
fig = Figure(figsize=(11, 4.2))
axes = fig.subplots(1, 2)
axes[0].plot(amps, [r["auc"] for r in asym_rows], "o-", label="AUC")
axes[0].plot(amps, [r["tpr_at_5pct_fpr"] for r in asym_rows], "s--", label="TPR @ 5% FPR")
axes[0].axhline(0.5, ls=":", color="k", lw=1)
axes[0].set_xlabel("planted defect amplitude (px)")
axes[0].set_ylabel("detection performance")
axes[0].set_ylim(0, 1.05)
axes[0].set_title(f"Order-{order} defect detection")
axes[0].grid(alpha=0.3); axes[0].legend(fontsize=8)
axes[1].plot(amps, [r["mean_true_asymmetry"] for r in asym_rows], "k--", label="planted (truth)")
axes[1].plot(amps, [r["mean_estimated_asymmetry"] for r in asym_rows], "o-", label="estimated")
axes[1].axhline(payload["control_asymmetry_mean"], ls=":", color="C3", lw=1, label="unperturbed control")
axes[1].set_xlabel("planted defect amplitude (px)")
axes[1].set_ylabel("relative asymmetry statistic")
axes[1].set_title("Does the estimate track the planted defect?")
axes[1].grid(alpha=0.3); axes[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(out_png, dpi=130)
print(f"-> {out_json}\\n-> {out_png}")
'''),
        code('''
display(Image(filename=f"{REPORT_DIR}/asym_order4.png"))
d = json.load(open(f"{REPORT_DIR}/asym_order4.json"))
print(f"打分阶数 {d['score_orders']}")
for r in d["rows"]:
    print(f"  幅度 {r['amplitude_px']:>4}px  AUC={r['auc']:.3f}  "
          f"TPR@5%FPR={r['tpr_at_5pct_fpr']:.3f}  估计={r['mean_estimated_asymmetry']:.4f} "
          f"真值={r['mean_true_asymmetry']:.4f}")
'''),
        md("## 13 · 汇总导出\n\n把结果表写成 Markdown + JSON 存到 Drive。"),
        code('''
# 第 12 格曾把对照表的 rows 冲成 list。这里从 Drive 上已写出的评测 JSON 重建，
# 不依赖第 7 格的内存变量。
KEYS = [("mtf50_mae","MTF50 MAE↓"),("center_mtf50_mae","中心↓"),("corner_mtf50_mae","边角↓"),
        ("field_rho","field ρ↑"),("asym_mae","不对称↓"),("sfr_mae","SFR↓"),("fwhm_mae_px","色差↓")]
cmp = {}
for kind in ("mean", "ridge", "lensprobe"):
    p = Path(REPORT_DIR) / f"eval_test_{kind}.json"
    if not p.is_file():
        print(f"跳过 {kind}（没有 {p}）"); continue
    d = json.loads(p.read_text(encoding="utf-8"))
    cmp[kind] = (d.get("metrics", {}), d.get("retrieval", {}))

ridge_extra = {}
_rk = Path(OUT_DIR) / (cfg.experiment.name + "_ridge") / "checkpoints" / "best.pt"
if _rk.is_file():
    ridge_extra = torch.load(_rk, map_location="cpu", weights_only=False).get("extra", {}).get("ridge", {})

summary = {
    "run": RUN_NAME,
    "extra_sets": list(EXTRA_SETS),
    "checkpoint": CKPT,
    "split": "test",
    "n_train_lenses": len(ctx.lenses("train")),
    "n_train_lenses_available": len((ctx.split_full or ctx.split)["train"]),
    "n_test_lenses": len(ctx.lenses("test")),
    "n_test_images": res["n_images"],
    "legacy50": {k: v for k, v in globals().get("leg", {}).items() if k not in ("per_lens", "lenses")},
    "ceiling": ceiling,
    "results": {k: v[0] for k, v in cmp.items()},
    "retrieval": res.get("retrieval", {}),
    "ridge_baseline": {k: v for k, v in ridge_extra.items() if k != "path"},
    "sigma_calibration": globals().get("rep"),
    "sigma_scale_applied": SIGMA_SCALE,
    "sigma_scale_95_applied": SIGMA_SCALE_95,
    "bootstrap": globals().get("boot"),
}
Path(f"{REPORT_DIR}/summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

lines = ["| 模型 | " + " | ".join(t for _, t in KEYS) + " | R@1 |",
         "|---" * (len(KEYS) + 2) + "|",
         "| 天花板 | " + " | ".join(f"{ceiling.get(k,float('nan')):.5f}" for k,_ in KEYS) + " | — |"]
for kind, (mm, rr) in cmp.items():
    lines.append(f"| {kind} | " + " | ".join(f"{mm.get(k,float('nan')):.5f}" for k,_ in KEYS)
                 + f" | {rr.get('recall@1',float('nan')):.3f} |")
table = "\\n".join(lines)
Path(f"{REPORT_DIR}/summary.md").write_text(table, encoding="utf-8")
print(table)
print(f"\\n已导出 → {REPORT_DIR}/summary.json / summary.md")
print("图表：", *[p.name for p in sorted(Path(REPORT_DIR).glob('*.png'))])
'''),
        md("""
## 14 · 学习曲线：训练镜头数 → 误差

每个 run 把结果写在 `reports/<RUN_NAME>/`。这一格把它们按**训练镜头数**排成一张表，并画出
test / train 的 `remaining`。要得到曲线上的点，就用不同的 `EXTRA_SETS`（`data.max_train_lenses=N`）
各训一轮、各测一轮（见训练 notebook 第 0 格）。

两个前提必须成立，否则曲线是假的：

1. **所有点在同一批 test 镜头上评估**。表下面会检查；不一致会明说，并给出共同镜头的数量。
2. **所有点用同样的 `ITERATIONS`**。步数不同，比的就是步数而不是镜头数（本格不检查，需要你自己保证）。

读法：如果加镜头真的有用，test 的 remaining 应当随镜头数下降；train 的 remaining 若同时上升，
说明模型不再能「背」下所有镜头 —— 这是泛化差距缩小的另一半原因，不是坏事。
test 曲线若在较大的 N 处变平，说明镜头数不再是瓶颈，剩下的误差来自别处（例如边角的单张照片信息不足）。
"""),
        code('''
from lensprobe import curve, bootstrap as bs
import numpy as np, matplotlib.pyplot as plt

rows = curve.collect(Path(DRIVE_DIR) / "reports")
print(curve.format_table(rows))

pts = [r for r in rows if r.get("test_remaining") is not None and r["n_train_lenses"]]
if len(pts) >= 2:
    xs = [r["n_train_lenses"] for r in pts]
    te = [r["test_remaining"] for r in pts]
    lo = [r["test_remaining_ci"][0] for r in pts]; hi = [r["test_remaining_ci"][1] for r in pts]
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    ax.errorbar(xs, te, yerr=[np.subtract(te, lo), np.subtract(hi, te)], fmt="o-", capsize=3, label="test lenses (unseen)")
    ax.plot(xs, [r["train_remaining"] for r in pts], "s--", label="train lenses (seen)")
    for r in pts:
        ax.annotate(r["run"].replace("blindcac_", ""), (r["n_train_lenses"], r["test_remaining"]), fontsize=7,
                    xytext=(3, 5), textcoords="offset points")
    ax.set_xscale("log"); ax.set_xlabel("number of training lenses (log)")
    ax.set_ylabel("remaining fraction (0 = ceiling, 1 = mean baseline)")
    ax.set_title("Learning curve over lens diversity"); ax.grid(alpha=.3); ax.legend(fontsize=8)
    plt.tight_layout(); plt.show()
else:
    print("\\n曲线至少需要两个 run 的 gap.json（各自跑完测试 notebook 的第 6、6b 格）。")

# 其余 run 相对于当前 run 的配对 bootstrap（只在同一批 test 镜头上才有意义）
this = next((r for r in rows if r["run"] == RUN_NAME), None)
if this and len(rows) > 1 and curve.comparable(rows)["ok"]:
    a = bs.load_per_lens(this["result_path"])
    for r in rows:
        if r["run"] == RUN_NAME:
            continue
        res_b = bs.compare(a, bs.load_per_lens(r["result_path"]), ("mtf50_mae", "corner_mtf50_mae"))
        print("\\n" + bs.format_report(res_b, RUN_NAME, r["run"]))
'''),
    ]


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Generate the Colab train/test notebooks.")
    ap.add_argument("--out", default=str(OUT), help="output directory (default: notebooks/)")
    args = ap.parse_args(argv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, cells in (("01_train_colab.ipynb", train_cells()),
                        ("02_test_colab.ipynb", test_cells())):
        path = out_dir / name
        path.write_text(json.dumps(notebook(cells), indent=1, ensure_ascii=False), encoding="utf-8")
        n_code = sum(1 for c in cells if c["cell_type"] == "code")
        print(f"{path}  ({len(cells)} cells, {n_code} code)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
