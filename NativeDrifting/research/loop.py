"""量子 drifting 研究交接工具。仅依赖 Python 标准库。"""

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile


RESEARCH = Path(__file__).resolve().parent
ROOT = RESEARCH.parent
LEDGER = RESEARCH / "ledger"
DRAFT_KEYS = {"base", "action", "focus", "card", "status", "summary", "why", "next", "evidence"}
RECORD_KEYS = DRAFT_KEYS | {"revision", "date", "card_sha256"}
ACTIVE = {"ready", "running", "blocked"}
CLOSED = {"completed", "supported", "unsupported", "inconclusive", "stopped"}
ACTIONS = ("checkpoint", "close", "open", "pivot")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def local_file(value):
    require(isinstance(value, str) and 0 < len(value) <= 240, "路径无效或过长")
    path = Path(value)
    require(not path.anchor and ".." not in path.parts and path.as_posix() == value,
            f"请用根目录相对路径和正斜杠：{value}")
    resolved = (ROOT / path).resolve()
    require(resolved.is_relative_to(ROOT) and resolved.is_file(), f"项目文件不存在：{value}")
    return resolved


def card_digest(card):
    # 以 UTF-8 文本计算，避免仅因平台行尾不同误报协议被改写。
    content = local_file(card).read_text(encoding="utf-8-sig")
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def records():
    paths = sorted(LEDGER.glob("*.json"))
    for number, path in enumerate(paths, start=1):
        require(path.name == f"{number:06d}.json", f"流水号中断或文件名有误：{path.name}")
    require(paths, "缺少初始检查点；请从项目备份恢复 ledger")
    return paths


def read_json(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{path.name} 不是有效 UTF-8 JSON：{error}") from error
    require(isinstance(data, dict), f"{path.name} 须为 JSON 对象")
    return data


def validate_fields(data):
    for field, limit in (("focus", 180), ("card", 120), ("summary", 350),
                         ("why", 220), ("next", 280)):
        value = data[field]
        require(isinstance(value, str) and value.strip() and len(value) <= limit
                and len(value.splitlines()) == 1, f"{field} 须为一行非空文字，最多 {limit} 字符")
    require(type(data["base"]) is int and data["base"] >= 0, "base 须为非负整数")
    require(data["action"] in ("seed", *ACTIONS), "action 无效")
    require(data["status"] in ACTIVE | CLOSED, "status 无效")
    require(re.fullmatch(r"research/cards/[A-Za-z0-9][A-Za-z0-9_-]*\.md", data["card"])
            and data["card"] != "research/cards/TEMPLATE.md", "须使用独立的研究工作卡")
    local_file(data["card"])
    evidence = data["evidence"]
    require(isinstance(evidence, list) and 1 <= len(evidence) <= 4, "请保留 1–4 个关键证据路径")
    resolved = [local_file(evidence_path(name)) for name in evidence]
    require(len(set(resolved)) == len(evidence), "证据路径重复")


def validate_transition(previous, data):
    action = data["action"]
    if previous is None:
        require(action == "seed" and data["base"] == 0 and data["status"] == "ready",
                "首条必须是 ready 状态的 seed")
        return
    require(data["base"] == previous["revision"], "草稿已过期，请重新 resume 并基于最新状态保存")
    require(action in ACTIONS, "首条之后不接受 seed")
    require((data["focus"] != previous["focus"]) == (action == "pivot"),
            "变更主问题须用 pivot；pivot 须写出新的主问题")
    new_card = action in ("open", "pivot")
    require((data["card"] != previous["card"]) == new_card, "开新卡须用 open 或 pivot")
    if new_card:
        require(previous["status"] in CLOSED and data["status"] == "ready",
                "先结案旧卡；新卡以 ready 开始")
    else:
        require(previous["status"] in ACTIVE, "此卡已结案，请开新卡")
        require(data["status"] in (CLOSED if action == "close" else ACTIVE),
                "checkpoint 使用活动状态；close 使用结案状态")


def load_record(path):
    data = read_json(path)
    require(set(data) == RECORD_KEYS, f"{path.name} 检查点字段不完整或有多余字段")
    validate_fields(data)
    require(type(data["revision"]) is int and data["revision"] == int(path.stem)
            and data["base"] + 1 == data["revision"], f"{path.name} 编号不符")
    require(data["card_sha256"] == card_digest(data["card"]),
            f"协议内容已变化，请核对并恢复封存的卡：{data['card']}")
    return data


def evidence_path(name):
    """旧检查点仍引用迁移前的笔记。显示和起草时直接给出正文路径。"""
    require(isinstance(name, str), "证据路径须为文字")
    if re.fullmatch(r"实验文档/[^/\\]+/(?![0-9]+-)[^/\\]+\.md", name):
        # 账本原样保留。只在同一主题内按完整旧文件名匹配，不猜测重名项。
        old = Path(name)
        folder = (ROOT / old.parent).resolve()
        require(folder.is_relative_to(ROOT / "实验文档") and ".." not in old.parts,
                f"主题目录无效：{name}")
        matches = [p for p in folder.glob("*.md")
                   if re.fullmatch(r"[0-9]{2,}-" + re.escape(old.name), p.name)]
        require(len(matches) == 1, f"无法唯一定位已编号的实验文档：{name}")
        return matches[0].relative_to(ROOT).as_posix()
    if name.startswith("research/notes/NATIVE-") and name.endswith(".md"):
        note = local_file(name).read_text(encoding="utf-8-sig").strip()
        moved = re.fullmatch(r"本文已迁至 \[[^]]+\]\(\.\./\.\./(实验文档/[^)]+\.md)\)。", note)
        if moved:
            local_file(moved[1])
            return moved[1]
    return name


def resume(data):
    print(f"检查点 {data['revision']:06d} · {data['date']} · {data['status']}")
    for label, key in (("主问题", "focus"), ("工作卡", "card"), ("进展", "summary"),
                       ("判断依据", "why"), ("下一步", "next")):
        print(f"{label}　{data[key]}")
    print(f"按需核查（路径相对 {ROOT.name}）")
    for name in data["evidence"]:
        print(f"  {evidence_path(name)}")


def draft(current, action, dest):
    require(not dest.resolve().is_relative_to(LEDGER), "草稿须保存在 ledger 以外")
    data = {key: current[key] for key in ("focus", "card", "status", "summary", "next")}
    data["evidence"] = [evidence_path(name) for name in current["evidence"]]
    data.update(base=current["revision"], action=action, why="")
    if action == "close":
        data["status"] = "completed"
    if action in ("open", "pivot"):
        data.update(card="", status="ready", summary="", next="", evidence=[])
    if action == "pivot":
        data["focus"] = ""
    with dest.open("x", encoding="utf-8") as output:
        json.dump(data, output, ensure_ascii=False, indent=2)
        output.write("\n")
    print(f"已基于 {current['revision']:06d} 新建草稿 {dest}")


def save(paths, current, src):
    data = read_json(src)
    require(set(data) == DRAFT_KEYS, "草稿字段不匹配，请使用 draft 生成")
    validate_fields(data)
    validate_transition(current, data)
    if data["action"] in ("open", "pivot"):
        require(all(read_json(path)["card"] != data["card"] for path in paths),
                "该卡已登记过；新协议请另取卡号")
    digest = card_digest(data["card"])
    if data["card"] == current["card"]:
        require(digest == current["card_sha256"], "工作卡已变更")
    number = current["revision"] + 1
    data.update(revision=number, card_sha256=digest,
                date=datetime.now(timezone(timedelta(hours=8))).date().isoformat())
    target = LEDGER / f"{number:06d}.json"
    # 同目录临时文件完全落盘后再以新名字发布。另一个写者若已占用该号，绝不覆盖。
    with tempfile.NamedTemporaryFile(dir=LEDGER, suffix=".tmp", delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        with temp.open("w", encoding="utf-8") as output:
            json.dump(data, output, ensure_ascii=False, indent=2)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        try:
            if os.name == "nt":
                # Windows 的同卷 rename 在目标已存在时失败，适用于受限 PowerShell。
                os.rename(temp, target)
            else:
                os.link(temp, target)
        except FileExistsError as error:
            raise ValueError("另一会话已提交此编号，请重新 resume 后合并进展") from error
    finally:
        temp.unlink(missing_ok=True)
    resume(data)


def check(paths):
    previous = None
    cards = set()
    for path in paths:
        data = load_record(path)
        validate_transition(previous, data)
        if data["action"] in ("seed", "open", "pivot"):
            require(data["card"] not in cards, f"{path.name} 重复开卡")
            cards.add(data["card"])
        previous = data
    docs = [RESEARCH / name for name in ("README.md", "HISTORY.md", "IDEAS.md")]
    docs += sorted((RESEARCH / "cards").glob("*.md")) + sorted(ROOT.glob("*.md"))
    docs += [RESEARCH / "notes" / "README.md", *sorted((RESEARCH / "notes").glob("NATIVE-*.md"))]
    docs += sorted((ROOT / "实验文档").rglob("*.md"))
    count = 0
    for doc in docs:
        for link in re.findall(r"\[[^\]]*\]\(([^)]+)\)", doc.read_text(encoding="utf-8-sig")):
            link = link.strip("<>").split("#", 1)[0]
            if link and "://" not in link:
                target = (doc.parent / link).resolve()
                archive = ROOT.parent / "DriftingforQuantum"
                require((target.is_relative_to(ROOT) or target.is_relative_to(archive)) and target.exists(),
                        f"链接失效：{doc.name} → {link}")
                count += 1
    print(f"通过：{len(paths)} 个检查点，{len(cards)} 张登记卡，{count} 个本地文档链接。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    commands.add_parser("resume", help="显示最新交接")
    commands.add_parser("check", help="校验历史、工作卡及引用")
    log = commands.add_parser("log", help="列出近期决策")
    log.add_argument("--limit", type=int, default=5)
    new = commands.add_parser("draft", help="生成供编辑的 UTF-8 草稿")
    new.add_argument("action", choices=ACTIONS)
    new.add_argument("file", type=Path)
    put = commands.add_parser("save", help="校验并追加一次决策或检查点")
    put.add_argument("file", type=Path)
    args = parser.parse_args()
    paths = records()
    if args.cmd == "check":
        check(paths)
        return
    current = load_record(paths[-1])
    if args.cmd == "resume":
        resume(current)
    elif args.cmd == "draft":
        draft(current, args.action, args.file)
    elif args.cmd == "save":
        save(paths, current, args.file)
    else:
        require(args.limit > 0, "--limit 须为正整数")
        for path in paths[-args.limit:]:
            data = load_record(path)
            print(f"{path.stem} {data['date']} {data['action']} {data['status']} "
                  f"{Path(data['card']).stem}  {data['why']}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, TypeError) as exc:
        sys.exit(f"交接失败：{exc}")
