from pathlib import Path
import hashlib,json,zipfile
r=Path(__file__).resolve().parent
m=json.loads((r/"分卷校验清单.json").read_text(encoding="utf-8"))
out=r/"还原后的沪深300代码.zip"
if out.exists(): raise SystemExit("目标已存在，请移走或改名，避免覆盖。")
h=hashlib.sha256()
with out.open("xb") as w:
    for x in m["parts"]:
        data=(r/x["file"]).read_bytes()
        if hashlib.sha256(data).hexdigest()!=x["sha256"]: raise ValueError("分卷校验失败: "+x["file"])
        h.update(data); w.write(data)
if h.hexdigest()!=m["archive_sha256"]: raise ValueError("合并文件校验失败")
with zipfile.ZipFile(out) as z:
    if z.testzip() is not None: raise ValueError("压缩包损坏")
print("校验通过，请解压：",out)
