"""Notebook 从头执行（模拟组员下载项目后"重启内核并全部运行"）。

每个测试都把项目复制到临时目录再运行，互不影响，也不会读到本机别处的文件：
    · 只有成员 C 的文件（src/factors/ + notebooks/）：第 1–11 节正常，第 12 节写明"未运行，联调未验证"
    · 再放入成员 B 的 src/data/loader.py 和 data/fake/（取自本仓库；仓库里还没有时这些测试跳过）
    · B 的数据有缺月、读不了 parquet、手动指定路径、Notebook 不在项目结构里
执行器 tests/execute_notebook.py 在全新 Python 进程中顺序执行代码单元，**不是 Jupyter 内核**；
装有 nbclient + ipykernel 时，另有一个测试用真正的内核再执行一次。
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NB_REL = Path("notebooks") / "factor_tools_walkthrough.ipynb"
RUNNER = Path(__file__).resolve().parent / "execute_notebook.py"
B_LOADER = PROJECT_ROOT / "src" / "data" / "loader.py"
B_DATA = PROJECT_ROOT / "data" / "fake"


def _parquet_readable() -> bool:
    try:
        pd.read_parquet(B_DATA / "calendar.parquet")
        return True
    except Exception:
        return False


need_b = pytest.mark.skipif(not (B_LOADER.is_file() and (B_DATA / "calendar.parquet").is_file()),
                            reason="仓库里还没有 B 的 src/data/loader.py 和 data/fake/")
need_parquet = pytest.mark.skipif((B_DATA / "calendar.parquet").is_file() and not _parquet_readable(),
                                  reason="读不了 parquet（需要 pyarrow）")


STUB_RETURNS = {   # 【验证用桩，不是成员 B 的实现】检验第 12 节按 R3 调用 get_holding_returns() 的路径
    "absolute": "from src.data import loader\n",
    "relative": "from . import loader\n",
}
STUB_BODY = """import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
from support.demo_returns import demo_holding_returns


def get_holding_returns():
    cal = loader.get_calendar()
    rd = loader.get_rebalance_dates(cal[0], cal[-1])
    return demo_holding_returns(loader.get_panel("open_adj"), rd, cal)[0]
"""


def _make_project(tmp_path: Path, with_b: bool, stub_returns: str | None = None) -> Path:
    proj = tmp_path / "下载的项目"
    shutil.copytree(PROJECT_ROOT / "src" / "factors", proj / "src" / "factors",
                    ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(PROJECT_ROOT / "tests" / "support", proj / "tests" / "support",
                    ignore=shutil.ignore_patterns("__pycache__"))       # 构造数据演示用（R3）
    (proj / "notebooks").mkdir(parents=True)
    shutil.copy(PROJECT_ROOT / NB_REL, proj / NB_REL)
    if with_b:
        (proj / "src" / "data").mkdir(parents=True)
        shutil.copy(B_LOADER, proj / "src" / "data" / "loader.py")
        shutil.copytree(B_DATA, proj / "data" / "fake")
    if stub_returns:
        (proj / "src" / "data" / "returns.py").write_text(STUB_RETURNS[stub_returns] + STUB_BODY, encoding="utf-8")
    return proj


def _run(nb: Path, cwd: Path, tmp_path: Path, site: Path | None = None):
    copy = tmp_path / f"run_{abs(hash((str(nb), str(cwd))))}.ipynb"
    shutil.copy(nb, copy)
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    if site is not None:
        env["PYTHONPATH"] = str(site) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run([sys.executable, str(RUNNER), str(copy), "--cwd", str(cwd), "--save"],
                          capture_output=True, text=True, encoding="utf-8", timeout=300, env=env)
    return proc, json.loads(copy.read_text(encoding="utf-8"))


def _cell(nb, needle: str) -> str:
    for c in nb["cells"]:
        if c["cell_type"] == "code" and needle in "".join(c["source"]):
            out = []
            for o in c["outputs"]:
                out.append(o.get("text", "") if isinstance(o.get("text", ""), str) else "".join(o["text"]))
                out.append("".join(o.get("data", {}).get("text/plain", "")))
                if o["output_type"] == "error":
                    out.append(f"{o['ename']}: {o['evalue']}")
            return "\n".join(out)
    raise AssertionError(needle)


def _ok(proc, nb):
    assert proc.returncode == 0, proc.stdout + proc.stderr
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert all(c["execution_count"] for c in code) and all(c["outputs"] for c in code)
    assert not [o for c in code for o in c["outputs"] if o["output_type"] == "error"]


def _set(nb_path: Path, **values) -> Path:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    for c in nb["cells"]:
        src = "".join(c["source"])
        if "PROJECT_ROOT  = None" in src:
            for k, v in values.items():
                src = src.replace(f"{k.ljust(13)} = None", f"{k.ljust(13)} = r{str(v)!r}", 1)
            c["source"] = src.splitlines(keepends=True)
    nb_path.write_text(json.dumps(nb, ensure_ascii=False), encoding="utf-8")
    return nb_path


FIRST = "def locate_project_root"
B_CHECK = "B_REQUIRED = ["
B_RUN = "def load_b_module"
B_IC = "B_RETURNS_STATUS = "
STATUS = "第 1–11 节（构造数据）"


@pytest.mark.parametrize("start", ["project_root", "notebooks_dir"])
def test_only_c_files(start, tmp_path):
    proj = _make_project(tmp_path, with_b=False)
    proc, nb = _run(proj / NB_REL, proj if start == "project_root" else proj / "notebooks", tmp_path)
    _ok(proc, nb)
    assert str(proj / "src" / "factors" / "factor_tools.py") in _cell(nb, FIRST)
    assert "第 12 节不会运行，B 联调未验证" in _cell(nb, B_CHECK)
    assert "未运行：缺少 B 的文件" in _cell(nb, B_RUN)
    status = _cell(nb, STATUS)
    assert "联调未验证" in status and "已运行：格式检查" not in status


@need_b
@need_parquet
@pytest.mark.parametrize("start", ["project_root", "notebooks_dir"])
def test_with_b_files_in_default_place(start, tmp_path):
    proj = _make_project(tmp_path, with_b=True)
    proc, nb = _run(proj / NB_REL, proj if start == "project_root" else proj / "notebooks", tmp_path)
    _ok(proc, nb)
    where = _cell(nb, B_CHECK)
    assert f"{proj / 'data' / 'fake'} | 默认位置" in where and "文件齐全" in where
    run = _cell(nb, B_RUN)
    assert f"读取模块    : {proj / 'src' / 'data' / 'loader.py'}" in run
    assert "应有 36 个，实际读取 36 个，跳过 0 个" in run and "数据齐全" in run
    status = _cell(nb, STATUS)
    assert "已运行：格式检查全部通过" in status
    assert "R3 对接待完成" in _cell(nb, B_IC) and "R3 对接待完成" in status      # 没有 returns.py 时不算 IC
    assert "industry_median" in _cell(nb, "DIR_B")                             # R8 补缺方式统计


@need_b
@need_parquet
@pytest.mark.parametrize("style", ["absolute", "relative"])
def test_with_b_returns_module(style, tmp_path):
    """R3：有 src/data/returns.py 时，IC 和五分组用 get_holding_returns()，且与 Notebook 共用同一个 loader。"""
    proj = _make_project(tmp_path, with_b=True, stub_returns=style)
    proc, nb = _run(proj / NB_REL, proj / "notebooks", tmp_path)
    _ok(proc, nb)
    ic = _cell(nb, B_IC)
    assert f"收益模块    : {proj / 'src' / 'data' / 'returns.py'}" in ic
    assert "36 / 36 个调仓日" in ic and "{'ok': 102, 'return_all_missing': 6}" in ic
    assert "已运行（IC、五分组使用 B 的 get_holding_returns）" in _cell(nb, STATUS)


@need_b
@need_parquet
def test_gap_month_is_shown_prominently(tmp_path):
    """B 的覆盖清单标记 2016-05-31 不完整：Notebook 照常运行，但醒目提示不是全区间，最终状态不写成通过。"""
    proj = _make_project(tmp_path, with_b=True, stub_returns="absolute")
    m = pd.read_parquet(proj / "data" / "fake" / "hs300_members.parquet")
    known = {pd.Timestamp(d).date().isoformat(): int(n) for d, n in m.groupby("date").size().items()}
    known["2016-05-31"] = 1
    (proj / "data" / "fake" / "coverage.json").write_text(
        json.dumps({"release": "real_sample", "known_universe_rows_by_month": known}), encoding="utf-8")
    proc, nb = _run(proj / NB_REL, proj / "notebooks", tmp_path)
    _ok(proc, nb)
    run = _cell(nb, B_RUN)
    assert "应有 36 个，实际读取 35 个，跳过 1 个" in run and "【注意】数据不齐全" in run
    assert "2016-05-31  incomplete_coverage" in run and "数据齐全：" not in run
    ic = _cell(nb, B_IC)
    assert "35 / 36 个调仓日" in ic and "（不是全区间" in ic                     # R5：M/N
    assert "段数: [2, 2, 2, 2, 2]" in ic                                       # R11：缺口月份使五分组分段
    status = _cell(nb, STATUS)
    assert "格式检查有不通过的项" in status and "跳过 1 个" in status


@need_b
def test_no_parquet_engine_says_not_verified(tmp_path):
    """没装 pyarrow：第 12 节不运行，给出安装命令，最终状态写"联调未验证"。"""
    proj = _make_project(tmp_path, with_b=True)
    site = tmp_path / "block"
    site.mkdir()
    (site / "sitecustomize.py").write_text(
        "import pandas as pd\n"
        "def unavailable(*args, **kwargs):\n"
        "    raise ImportError('simulated missing parquet engine')\n"
        "pd.read_parquet = unavailable\n", encoding="utf-8")
    proc, nb = _run(proj / NB_REL, proj / "notebooks", tmp_path, site=site)
    _ok(proc, nb)
    run = _cell(nb, B_RUN)
    assert "pip install pyarrow" in run and "未运行：读不了 parquet（缺少 pyarrow），联调未验证" in run
    assert "联调未验证" in _cell(nb, STATUS)


@need_b
@need_parquet
def test_explicit_paths_are_used_and_shown(tmp_path):
    proj = _make_project(tmp_path, with_b=False)
    other = tmp_path / "别处" / "B"
    shutil.copytree(B_DATA, other / "fake")
    shutil.copy(B_LOADER, other / "loader.py")
    nb_path = _set(proj / NB_REL, B_DATA_DIR=other / "fake", B_LOADER_FILE=other / "loader.py")
    proc, nb = _run(nb_path, proj / "notebooks", tmp_path)
    _ok(proc, nb)
    where = _cell(nb, B_CHECK)
    assert f"{other / 'fake'} | 手动指定" in where and f"{other / 'loader.py'} | 手动指定" in where
    assert f"数据目录    : {other / 'fake'}" in _cell(nb, B_RUN)


def test_explicit_wrong_data_dir_fails_clearly(tmp_path):
    proj = _make_project(tmp_path, with_b=False)
    nb_path = _set(proj / NB_REL, B_DATA_DIR=tmp_path / "不存在")
    proc, nb = _run(nb_path, proj / "notebooks", tmp_path)
    assert proc.returncode == 1
    err = _cell(nb, B_CHECK)
    assert "FileNotFoundError" in err and "B_DATA_DIR" in err and "calendar.parquet" in err


def test_neighbouring_b_data_is_not_picked_up(tmp_path):
    """项目旁边放着一份 B 的数据（例如下载文件夹里的旧副本）：不会被自动拿来用。"""
    proj = _make_project(tmp_path, with_b=False)
    stray = tmp_path / "data" / "fake"                    # 项目的上一级，旁边的文件夹
    stray.mkdir(parents=True)
    for n in ["calendar", "daily", "hs300_members", "universe", "index", "tradable"]:
        (stray / f"{n}.parquet").write_bytes(b"PAR1")
    (tmp_path / "loader.py").write_text("def use_data_dir(): pass\ndef get_universe(): pass\n", encoding="utf-8")
    proc, nb = _run(proj / NB_REL, proj / "notebooks", tmp_path)
    _ok(proc, nb)
    assert str(stray) not in _cell(nb, B_CHECK) and "未运行：缺少 B 的文件" in _cell(nb, B_RUN)


def test_standalone_copy_outside_project(tmp_path):
    """Notebook 单独拿出来（不在 <项目根目录>/notebooks/ 里）：第 1 节报错并说明怎么办；填 PROJECT_ROOT 后可运行。"""
    proj = _make_project(tmp_path, with_b=False)
    alone = tmp_path / "单独下载"
    alone.mkdir()
    shutil.copy(proj / NB_REL, alone / NB_REL.name)
    proc, nb = _run(alone / NB_REL.name, alone, tmp_path)
    assert proc.returncode == 1
    err = _cell(nb, FIRST)
    assert "FileNotFoundError" in err and "PROJECT_ROOT" in err
    proc, nb = _run(_set(alone / NB_REL.name, PROJECT_ROOT=proj), alone, tmp_path)
    _ok(proc, nb)
    assert "手动指定（PROJECT_ROOT）" in _cell(nb, FIRST)


def test_with_real_kernel_if_available(tmp_path):
    nbclient = pytest.importorskip("nbclient")
    nbformat = pytest.importorskip("nbformat")
    pytest.importorskip("ipykernel")
    proj = _make_project(tmp_path, with_b=B_LOADER.is_file() and (B_DATA / "calendar.parquet").is_file())
    for start in (proj, proj / "notebooks"):
        nb = nbformat.read(proj / NB_REL, as_version=4)
        nbclient.NotebookClient(nb, timeout=600, kernel_name="python3",
                                resources={"metadata": {"path": str(start)}}).execute()
