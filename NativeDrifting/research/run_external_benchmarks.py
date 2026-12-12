"""Run the frozen external confirmation, verify it and publish its Chinese report."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import loop
import run as io


ROOT = io.ROOT
FROZEN = ROOT/"runs/NATIVE-007/d05127854a6acd20"
OUT = ROOT/"results/NATIVE-007"
CARD = "research/cards/NATIVE-007.md"


def report_tools():
    poppler = shutil.which("pdftoppm")
    bundled = []
    if poppler:
        bundled.extend(p/"python/python.exe" for p in Path(poppler).parents if p.name=="dependencies")
    # Also works from a normal Windows PowerShell outside the Codex terminal.
    if os.name=="nt" and not any(p.is_file() for p in bundled):
        cmd = ("(Get-AppxPackage -Name 'OpenAI.CodexPrimaryRuntime*' | "
               "Sort-Object Version -Descending | Select-Object -First 1).InstallLocation")
        installed = subprocess.check_output(["powershell","-NoProfile","-Command",cmd],text=True).strip()
        if installed:
            deps = Path(installed)/"dependencies"
            bundled.append(deps/"python/python.exe")
            tool = deps/"native/poppler/Library/bin/pdftoppm.exe"
            if tool.is_file():
                poppler = str(tool)
    python = (sys.executable if all(importlib.util.find_spec(n) for n in ("reportlab","pypdf"))
              else next((str(p) for p in bundled if p.is_file()),None))
    return python,poppler


def checkpoint(report=None):
    paths = loop.records()
    current = loop.load_record(paths[-1])
    if current["card"]!=CARD or current["status"] not in loop.ACTIVE:
        return
    if report is None and current["status"]=="running":
        return
    with tempfile.TemporaryDirectory() as tmp:
        draft = Path(tmp)/"handoff.json"
        loop.draft(current,"checkpoint" if report is None else "close",draft)
        body = loop.read_json(draft)
        if report is None:
            body.update(status="running",summary="已启动冻结的外部确认实验，以签名目录内有效收据计进度。",
                why="按开发阶段锁定的 347 个独立实例进行一次正式确认。",
                next="如中断，重跑 research/run_external_benchmarks.py，核验已有收据后继续。")
        else:
            n = sum(v["n"] for v in report["tasks"].values())
            body.update(status="completed", summary=f"{n} 个正式独立实例、{12*n} 次训练已核验。"+report["decision"]+"。",
                why="六个主配对区间及二十四个分条件区间按预先固定的规则合并判断，全部正式实例已归档。",
                next="本卡已完成。按三个任务和两类初值的分项表使用本轮结论。",
                evidence=["results/NATIVE-007/结果.md",
                          "runs/NATIVE-007/d05127854a6acd20/comparison.json",CARD])
        draft.write_text(json.dumps(body,ensure_ascii=False),encoding="utf-8")
        loop.save(paths,current,draft)


def main():
    import scipy
    import numpy
    manifest = io.read(FROZEN/"manifest.json")
    if (any(io.digest((ROOT/f).read_bytes())!=h for f,h in manifest["files"].items()) or
        (sys.version.split()[0],numpy.__version__,scipy.__version__) !=
        (manifest["python"],manifest["numpy"],manifest["scipy"])):
        raise ValueError("Frozen scientific inputs or Python/NumPy/SciPy have changed; check the manifest.")
    python,poppler = report_tools()
    command = [sys.executable,"-B","-X","utf8",str(ROOT/"research/external_mass_study.py")]
    checkpoint()
    subprocess.run([*command,"confirm"],check=True)
    print("复核 1/3：从正式收据重算结果",flush=True)
    subprocess.run([*command,"verify"],check=True)
    result = io.read(FROZEN/"comparison.json")
    # The readable result is available even if the optional document runtime is absent.
    content = (FROZEN/"结果.md").read_bytes()
    table_path = OUT/"结果.md"
    if not table_path.is_file() or table_path.read_bytes() != content:
        with tempfile.NamedTemporaryFile(dir=OUT,delete=False) as tmp:
            tmp.write(content)
        Path(tmp.name).replace(table_path)
    print("归档 2/3：导出中文报告、核对 PDF 页面",flush=True)
    if python and poppler:
        if not (OUT/"mass-diagnostics.json").is_file():
            subprocess.run([sys.executable,"-B","-X","utf8",str(OUT/"analyze_mass.py")],check=True)
        subprocess.run([python,"-B","-X","utf8",str(OUT/"build_report.py"),str(FROZEN),poppler],check=True)
        print(OUT/"position-and-mass.pdf",flush=True)
    else:
        print("本环境缺少 PDF 导出依赖；完整中文表格已保存。",flush=True)
    checkpoint(result)
    print("完成 3/3",result["decision"],OUT/"结果.md",sep="\n",flush=True)


if __name__=="__main__":
    main()
