"""
离线顺序执行 Notebook（验收辅助脚本）。

为什么需要它：成员 C 的开发环境无法安装 jupyter / ipykernel / nbclient（包源被网络策略拦截），
所以用这个脚本在**全新的 Python 进程**里按顺序执行每个代码单元，模拟"重启内核并全部运行"，
并把文字输出、表格和图写回 .ipynb。它不是 Jupyter 内核：不支持 %magic、! 命令和交互控件
（本 Notebook 也没有用到）。最终仍应在 JupyterLab 里 Restart Kernel and Run All Cells 复核。

用法（任意目录下）：
    python tests/execute_notebook.py notebooks/factor_tools_walkthrough.ipynb --cwd <启动目录> [--save]
退出码 0 = 全部单元执行成功；1 = 有单元报错（报错信息写进对应单元的输出）。
"""

from __future__ import annotations

import argparse
import ast
import base64
import contextlib
import io
import json
import os
import sys
import traceback


def _mime_bundle(obj):
    data = {"text/plain": repr(obj)}
    html = getattr(obj, "_repr_html_", None)
    if callable(html):
        try:
            h = html()
            if h:
                data["text/html"] = h
        except Exception:
            pass
    return data


def run(nb_path: str, cwd: str, save: bool) -> int:
    os.environ.setdefault("MPLBACKEND", "Agg")
    with open(nb_path, encoding="utf-8") as f:
        nb = json.load(f)
    os.chdir(cwd)
    outputs_holder: list = []

    def display(*objs):
        for o in objs:
            outputs_holder.append({"output_type": "display_data", "metadata": {}, "data": _mime_bundle(o)})

    ns = {"__name__": "__main__", "display": display}
    count, failed = 0, False
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        count += 1
        cell["execution_count"] = count
        cell["outputs"] = []
        if failed:
            continue
        src = "".join(cell["source"])
        outputs_holder.clear()
        buf_out, buf_err = io.StringIO(), io.StringIO()
        result = None
        try:
            tree = ast.parse(src)
            last = tree.body[-1] if tree.body and isinstance(tree.body[-1], ast.Expr) else None
            body = tree.body[:-1] if last is not None else tree.body
            with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
                exec(compile(ast.Module(body=body, type_ignores=[]), f"<cell {count}>", "exec"), ns)
                if last is not None:
                    result = eval(compile(ast.Expression(last.value), f"<cell {count}>", "eval"), ns)
        except Exception as e:  # noqa: BLE001
            failed = True
            tb = traceback.format_exception(type(e), e, e.__traceback__)
            cell["outputs"].append({"output_type": "error", "ename": type(e).__name__,
                                    "evalue": str(e), "traceback": tb})
        if buf_out.getvalue():
            cell["outputs"].insert(0, {"output_type": "stream", "name": "stdout", "text": buf_out.getvalue()})
        if buf_err.getvalue():
            cell["outputs"].append({"output_type": "stream", "name": "stderr", "text": buf_err.getvalue()})
        cell["outputs"].extend(list(outputs_holder))
        if result is not None:
            cell["outputs"].append({"output_type": "execute_result", "execution_count": count,
                                    "metadata": {}, "data": _mime_bundle(result)})
        # 收集本单元画出的图
        if "matplotlib.pyplot" in sys.modules:
            plt = sys.modules["matplotlib.pyplot"]
            for num in plt.get_fignums():
                fig = plt.figure(num)
                b = io.BytesIO()
                fig.savefig(b, format="png", dpi=100, bbox_inches="tight")
                cell["outputs"].append({"output_type": "display_data", "metadata": {},
                                        "data": {"image/png": base64.b64encode(b.getvalue()).decode(),
                                                 "text/plain": "<Figure>"}})
            plt.close("all")
    nb.setdefault("metadata", {})["execution_note"] = (
        "由 tools/execute_notebook.py 在全新 Python 进程中顺序执行（非 ipykernel），"
        "请在 JupyterLab 中 Restart Kernel and Run All Cells 复核。")
    if save:
        with open(nb_path, "w", encoding="utf-8") as f:
            json.dump(nb, f, ensure_ascii=False, indent=1)
            f.write("\n")
    print(f"执行 {count} 个代码单元：{'有单元报错' if failed else '全部成功'}（启动目录 {cwd}）")
    return 1 if failed else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("notebook")
    ap.add_argument("--cwd", default=".")
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    sys.exit(run(os.path.abspath(a.notebook), os.path.abspath(a.cwd), a.save))
