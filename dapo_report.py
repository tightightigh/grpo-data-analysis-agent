"""python dapo_report.py outputs/grpo/dapo_rlve"""
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile


def render(root, epoch=None):
    root = Path(root)
    def read(name):
        path = root / (name + ".jsonl")
        if not path.exists():
            return []
        rows = []
        with path.open(encoding="utf8") as f:
            for line in f:
                if line.endswith("\n"):
                    rows.append(json.loads(line))
        return rows

    batches = read("batches")
    for b in batches:
        for q in b["groups"]:
            q.pop("runs")
    data = dict(b=batches, u=read("updates"), events=read("curriculum"),
                v=read("validation"), ck=read("checkpoints"))
    html = Path(__file__).with_name("dapo_report.html").read_text(encoding="utf8")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    page = html.replace("/*DATA*/", payload)
    paths = [root / "report.html"]
    if epoch is not None:
        paths.append(root / f"report_epoch_{epoch}.html")
    for path in paths:
        # 训练期间下载时只会读到完整的 HTML。
        with NamedTemporaryFile("w", dir=root, encoding="utf8", delete=False) as tmp:
            tmp.write(page)
        Path(tmp.name).replace(path)
    return paths[-1]


if __name__ == "__main__":
    render(sys.argv[1])
