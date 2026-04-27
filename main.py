#!/usr/bin/env python3
"""
系统化 MMD 与下游准确率相关性分析脚本（单文件报告）

用法:
    python systematic_analysis.py <mmd_json> <accuracy_dir> <prefix> <output_dir> [style]

参数:
    mmd_json       : MMD 值的 JSON 文件（顶层键为 target set 名，值为 {dataset: mmd}）
    accuracy_dir   : 存放准确率 JSON 文件的目录，每个文件名为模型名，内容为 {dataset: accuracy}
    prefix         : 图表标题前缀（例如 "Medical"）
    output_dir     : 输出目录，所有结果（图片、Markdown 报告）将存放在此
    style          : 可选，绘图风格："large"(默认，大字体无子图标题) 或 "legacy"(原始风格)

输出结构:
    output_dir/
        report.md                     # 综合报告（包含所有 target set 和 model）
        {target_set1}/                 # 图片存放子目录
            {model1}.png
            {model2}.png
            ...
        {target_set2}/
            ...
"""

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional

# 假设 mmd_analyzer.py 与当前脚本在同一目录
from mmd_analysis.mmd_analyzer import MMDAnalyzer, load_json, DEFAULT_DATASET_MAP, DEFAULT_DATASET_MAP_MIXTURE, plot_scatter, TARGET_LIST


def generate_table(
    mmd_data: Dict[str, float],
    accuracy_data: Dict[str, float],
    dataset_map: Dict[str, str]
) -> str:
    """
    生成 Markdown 表格字符串，展示每个数据集的 MMD 值和准确率
    """
    lines = ["| dataset | MMD | Downstream Score |", "| --- | --- | --- |"]
    for ds_short, mmd_key in dataset_map.items():
        mmd_val = mmd_data.get(mmd_key)
        acc_val = accuracy_data.get(ds_short)
        if mmd_val is None or acc_val is None:
            continue
        lines.append(f"| {ds_short} | {mmd_val:.4g} | {float(acc_val):.4g} |")
    return "\n".join(lines)


def format_float_or_none(value: Optional[float], fmt: str = ".4f") -> str:
    """格式化浮点数，若为 None 则返回 '-'"""
    if value is None:
        return "-"
    return f"{value:{fmt}}"


def main():
    if len(sys.argv) < 5 or len(sys.argv) > 6:
        print(__doc__)
        sys.exit(1)

    mmd_path = Path(sys.argv[1])
    acc_dir = Path(sys.argv[2])
    prefix = sys.argv[3]
    output_dir = Path(sys.argv[4])
    style = sys.argv[5] if len(sys.argv) == 6 else "large"

    # 加载所有 MMD 数据
    all_mmd = load_json(mmd_path)
    if "dataflow" not in str(mmd_path):
        for metric in all_mmd.keys():
            for key, value in all_mmd[metric].items():
                if isinstance(value, float):
                    all_mmd[metric][key] = math.sqrt(value)
                else:
                    all_mmd[metric][key] = value

    # 收集所有准确率文件
    acc_files = list(acc_dir.glob("*.json"))
    if not acc_files:
        print(f"错误：在 {acc_dir} 中未找到任何 JSON 文件")
        sys.exit(1)

    # 创建输出目录
    output_dir.mkdir(parents=True, exist_ok=True)

    # 准备最终报告内容
    report_lines = [f"# MMD 与下游准确率相关性分析报告 ({prefix})", ""]

    # 遍历每个 target set
    all_stats: Dict[str, Dict[str, Dict[str, Any]]] = {}

    for target_set, mmd_data in all_mmd.items():
        # 构建该 target set 的数据集映射：移除与目标集同名的键（与原始脚本逻辑一致）
        dataset_map = DEFAULT_DATASET_MAP_MIXTURE.get(prefix, DEFAULT_DATASET_MAP.copy())
        remove_key = None
        for key, value in dataset_map.items():
            if value == target_set:
                remove_key = key
        if remove_key is not None:
            print(f"remove {remove_key}")
            dataset_map.pop(remove_key)

        analyzer = MMDAnalyzer(dataset_map=dataset_map, scale_factor=50)
        print(f"正在处理 target set: {target_set}")
        target_out_dir = output_dir / target_set
        target_out_dir.mkdir(exist_ok=True)

        # 收集该 target set 下所有模型的分析结果
        model_stats: Dict[str, Dict[str, Any]] = {}

        # 新增：收集每个数据集在各模型上的准确率
        # 结构：dataset_models_acc[dataset_short][model_name] = accuracy
        dataset_models_acc: Dict[str, Dict[str, float]] = {}

        # 添加二级标题
        report_lines.append(f"## {target_set}\n")

        # 处理每个模型
        for acc_file in acc_files:
            model_name = acc_file.stem
            acc_data = load_json(acc_file)

            # 收集重叠点并生成表格
            points = analyzer.collect_points(mmd_data, acc_data)
            if not points:
                print(f"  跳过模型 {model_name}：无重叠数据集")
                continue

            # 生成图片路径（同时导出 PNG 与 PDF，便于 LaTeX 引用）
            img_path = target_out_dir / f"{model_name}.png"
            pdf_path = target_out_dir / f"{prefix.lower()}_{model_name}.pdf"
            img_rel = f"{target_set}/{model_name}.png"

            # 执行分析
            stats = analyzer.analyze(
                mmd_data=mmd_data,
                accuracy_data=acc_data,
                output_path=None,
                prefix=prefix,
                print_table=False
            )
            if stats is None:
                continue

            # 绘图
            fit = (stats["slope"], stats["intercept"]) if stats["slope"] is not None else None
            plot_scatter(points, img_path, prefix, fit, analyzer.scale_factor, style=style)
            plot_scatter(points, pdf_path, prefix, fit, analyzer.scale_factor, style=style)

            # 保存统计结果
            model_stats[model_name] = stats

            # 收集所有 stats（用于保存 JSON 文件）
            if target_set not in all_stats:
                all_stats[target_set] = {}
            all_stats[target_set][model_name] = stats

            # 填充数据集准确率字典
            for ds_short, mmd_key in dataset_map.items():
                acc_val = acc_data.get(ds_short)
                if acc_val is None:
                    continue
                if ds_short not in dataset_models_acc:
                    dataset_models_acc[ds_short] = {}
                dataset_models_acc[ds_short][model_name] = float(acc_val)

            # 添加三级标题（模型详细内容）
            report_lines.append(f"### {model_name}\n")
            table = generate_table(mmd_data, acc_data, analyzer.dataset_map)
            report_lines.append(table)
            report_lines.append("")
            report_lines.append(f"![{model_name}]({img_rel})\n")
            report_lines.append("**统计指标**")
            report_lines.append(f"- 样本数 (n): {stats['n']}")
            report_lines.append(f"- 线性拟合: y = {format_float_or_none(stats['slope'])}x + {format_float_or_none(stats['intercept'])}")
            report_lines.append(f"- R²: {format_float_or_none(stats['r_squared'])}")
            report_lines.append(f"- Pearson r: {format_float_or_none(stats['pearson'])}")
            report_lines.append(f"- Spearman ρ: {format_float_or_none(stats['spearman'])}")
            report_lines.append(f"- Pearson p-value: {format_float_or_none(stats['pearson_p'], '.4g')}")
            report_lines.append(f"- Spearman p-value: {format_float_or_none(stats['spearman_p'], '.4g')}")
            report_lines.append("---\n")

        # 生成该 target set 的模型间比较表格
        if model_stats:
            report_lines.append("#### 模型间比较\n")
            header = "| model | slope | intercept | R² | Pearson | Spearman | Pearson p | Spearman p | n |"
            sep = "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"
            report_lines.append(header)
            report_lines.append(sep)
            for model_name, s in model_stats.items():
                row = (
                    f"| {model_name} "
                    f"| {format_float_or_none(s['slope'])} "
                    f"| {format_float_or_none(s['intercept'])} "
                    f"| {format_float_or_none(s['r_squared'])} "
                    f"| {format_float_or_none(s['pearson'])} "
                    f"| {format_float_or_none(s['spearman'])} "
                    f"| {format_float_or_none(s['pearson_p'], '.4g')} "
                    f"| {format_float_or_none(s['spearman_p'], '.4g')} "
                    f"| {s['n']} |"
                )
                report_lines.append(row)
            report_lines.append("")

        # 新增：生成数据集准确率汇总表格
        if dataset_models_acc:
            report_lines.append("#### 各数据集在各模型上的准确率\n")
            # 收集所有模型名（按字母排序保证表格列顺序固定）
            all_models = sorted(model_stats.keys())
            # 表头
            header = "| dataset | MMD | " + " | ".join(all_models) + " |"
            sep = "| --- | --- |" + " --- |" * len(all_models)
            report_lines.append(header)
            report_lines.append(sep)

            # 对数据集排序，逐行输出
            for ds_short in sorted(dataset_models_acc.keys()):
                mmd_key = dataset_map.get(ds_short)
                mmd_val = mmd_data.get(mmd_key) if mmd_key else None
                mmd_str = format_float_or_none(mmd_val, ".4g")
                row = f"| {ds_short} | {mmd_str} "
                for model in all_models:
                    acc_val = dataset_models_acc[ds_short].get(model)
                    row += f"| {format_float_or_none(acc_val, '.4g')} "
                row += "|"
                report_lines.append(row)
            report_lines.append("")

        # 在每个 target set 后加分隔线
        report_lines.append("---\n")

    # 写入综合报告
    report_path = output_dir / "report.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"已生成综合报告: {report_path}")

    # 保存汇总 JSON metrics 文件（结构：{scorer_name: {model_name: stats}}）
    for key in all_stats.keys():
        if key in TARGET_LIST:
            all_stats["MMD"] = all_stats[key]
            break
    json_path = output_dir / "report.json"
    json_path.write_text(json.dumps(all_stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"已生成汇总 metrics: {json_path}")

    print("所有分析完成！")


if __name__ == "__main__":
    main()
