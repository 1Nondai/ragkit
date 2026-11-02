"""
命令行：离线一键评测（入库 → 评测 → 出报告）。

为什么需要它，而不是直接用 scripts/eval.py：
    内存向量库是**进程内**实例（bootstrap._MEMORY_STORE），
    `scripts/ingest.py --memory` 与 `scripts/eval.py --memory` 是两个进程，
    各自拿到一个空的库——所以 eval.py 直接跑会得到全 0（不是代码错，是库是空的）。
    本脚本把"入库 + 评测"放进同一个进程，因此**不依赖任何外部服务也能复现数字**。

用法（在项目根目录）：
    python scripts/eval_offline.py                    # 默认 chunk 800/120、top_k 5
    python scripts/eval_offline.py --top-k 20         # 只改 top_k（不重新入库）
    python scripts/eval_offline.py --chunk-size 600   # 改切片（会重新入库）
    python scripts/eval_offline.py --a-b              # 顺便做 top_k=5 vs 20 逐题 diff

输出：终端打印汇总 + 写 reports/eval_report.md 与 reports/eval_report.json。

注意：离线档用 HashingEmbedding（无语义能力），
这里的数字用于验证"管道通不通 / 参数怎么影响指标"，**不能**当成系统对外能力讲。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ragkit.bootstrap import build_deps, build_ingest_pipeline  # noqa: E402
from ragkit.eval.dataset import load_cases  # noqa: E402
from ragkit.eval.runner import compare, run_retrieval_eval  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description="离线检索评测（内存库，一键可复现）")
    parser.add_argument("--data-dir", default=str(ROOT / "data" / "raw"))
    parser.add_argument("--data-set", default=str(ROOT / "data" / "eval" / "eval_set.jsonl"))
    parser.add_argument("--top-k", type=int, default=None, help="覆盖 retrieval.top_k")
    parser.add_argument("--chunk-size", type=int, default=None, help="覆盖 ingest.chunk_size")
    parser.add_argument("--chunk-overlap", type=int, default=None, help="覆盖 ingest.chunk_overlap")
    parser.add_argument("--a-b", action="store_true", help="额外跑 top_k=5 vs 20 的逐题 diff")
    parser.add_argument("--out-dir", default=str(ROOT / "reports"))
    args = parser.parse_args()

    from ragkit.config import get_settings

    settings = get_settings()
    if args.chunk_size:
        settings.ingest.chunk_size = args.chunk_size
    if args.chunk_overlap is not None:
        settings.ingest.chunk_overlap = args.chunk_overlap

    cases = load_cases(args.data_set)
    if not cases:
        print(f"评测集为空: {args.data_set}")
        return 1

    # 1) 入库（内存库，进程内可见）
    pipeline = build_ingest_pipeline(prefer_memory=True)
    stats = pipeline.run(Path(args.data_dir), recreate=True)
    print("=== 入库 ===")
    print(json.dumps(stats.to_dict(), ensure_ascii=False, indent=2))

    # 2) 评测检索
    deps = build_deps(prefer_memory=True)
    report = run_retrieval_eval(deps.service, cases, top_k=args.top_k)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval_report.md").write_text(report.to_markdown(), encoding="utf-8")
    (out_dir / "eval_report.json").write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n=== 评测汇总 ===")
    for key, value in report.aggregate().items():
        print(f"  {key}: {value}")
    print(f"\n报告已写入: {out_dir / 'eval_report.md'}")

    # 3) 可选：同一次入库下做 A/B 逐题 diff
    if args.a_b:
        before = run_retrieval_eval(deps.service, cases, top_k=5)
        after = run_retrieval_eval(deps.service, cases, top_k=20)
        print("\n=== A/B 逐题 diff (top_k 5 → 20) ===")
        for row in compare(before, after):
            print(f"  {row['question'][:28]:30s} recall {row['recall_before']:.2f} → "
                  f"{row['recall_after']:.2f}  Δ={row['delta']:+.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
