import json
import math
from pathlib import Path
from typing import Optional, Dict, List, Tuple, Any

import matplotlib.pyplot as plt
from adjustText import adjust_text

# 默认数据集简写到MMD键的映射
# DEFAULT_DATASET_MAP = {
#     # 通用
#     "dataflow": "dataflow-instruct-10k",
#     # "lmsys": "lmsys",
#     # "medical-o1": "medical-o1-reasoning-SFT",
#     "openhermes": "OpenHermes-2.5",
#     "ultrachat": "ultrachat_20k",
#     "wizardlm": "wizardlm",
#     "infinity-instruct": "infinity-instruct",
#     "tulu": "tulu",
#     "smoltalk": "smoltalk",
#     # 医学
#     "ultramedical": "UltraMedical",
#     # 数学
#     "openr1": "openr1",
#     "scale": "ScaleQuest-Math",
#     "synthetic_1": "synthetic-1",
#     # 金融
#     "finance-instruct": "finance-instruct",
#     "financial-instruction-aq22": "financial-instruction-aq22",
#     # 科学
#     "megascience": "megascience",
#     "nemotron-science": "nemotron-science",
#     # 代码
#     "OpenCodeInstruct": "OpenCodeInstruct",
#     "CodeFeedback-Filtered-Instruction": "CodeFeedback-Filtered-Instruction",
# }

DATASET_MAP_BY_DIAMOND = {
    "Math": {
        "openr1": "openr1",
        "scale": "ScaleQuest-Math",
        "synthetic_1": "synthetic-1",
    },
    "General": {
        "dataflow": "dataflow-instruct-10k",
        # "lmsys": "lmsys",
        # "medical-o1": "medical-o1-reasoning-SFT",
        "openhermes": "OpenHermes-2.5",
        "ultrachat": "ultrachat_20k",
        "wizardlm": "wizardlm",
        "infinity-instruct": "infinity-instruct",
        "tulu": "tulu",
        "smoltalk": "smoltalk",
    },
    "Medical": {
        "ultramedical": "ultramedical",
        # "ultramedical": "UltraMedical",
    },
    "Finance": {
        "finance-instruct": "finance-instruct",
        # "financial-instruction-aq22": "financial-instruction-aq22",
    },
    "Science": {
        "megascience": "MegaScience",
        "nemotron-science": "nemotron-science",
    },
    "Code": {
        "opencodeinstruct": "OpenCodeInstruct",
        "codefeedback-filtered-instruction": "CodeFeedback-Filtered-Instruction",
    },
}

DEFAULT_DATASET_MAP_MIXTURE = {}

TARGET_LIST = [
    "ODA-Math-460k",
    "infnity-instruct",
    "reason-med",
    "fin-o1",
    "Ling-Coder-SFT",
    "stem",
]

for diamond, mapping in DATASET_MAP_BY_DIAMOND.items():
    if diamond == "General":
        DEFAULT_DATASET_MAP_MIXTURE[diamond] = {}
        for key, value in DATASET_MAP_BY_DIAMOND.items():
            DEFAULT_DATASET_MAP_MIXTURE[diamond].update({k:v for k,v in value.items()})
        print(f"General dataset map: {DEFAULT_DATASET_MAP_MIXTURE[diamond]}")
    else:
        DEFAULT_DATASET_MAP_MIXTURE[diamond] = {
            **mapping,
            **DATASET_MAP_BY_DIAMOND["General"],
        }


DEFAULT_DATASET_MAP = DEFAULT_DATASET_MAP_MIXTURE["General"]


def load_json(path: Path) -> dict:
    """加载JSON文件并返回字典"""
    return json.loads(path.read_text(encoding="utf-8"))


def _get_mmd_value(mmd_data: dict, mmd_key: str) -> Optional[float]:
    """从mmd_data中获取MMD值，同时尝试不区分大小写的匹配"""
    value = mmd_data.get(mmd_key)
    if value is None:
        mmd_lower = {k.lower(): v for k, v in mmd_data.items()}
        value = mmd_lower.get(mmd_key.lower())
    return value


def _rank_values(values: List[float]) -> List[float]:
    """计算列表的排名（相同值取平均排名）"""
    indexed = list(enumerate(values))
    indexed.sort(key=lambda item: item[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i + 1
        while j < len(indexed) and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        i = j
    return ranks


def _normal_cdf(x: float) -> float:
    """标准正态分布的累积分布函数"""
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def compute_linear_fit(x_vals: List[float], y_vals: List[float]) -> Tuple[float, float]:
    """计算线性回归的斜率和截距（要求至少两个点）"""
    if len(x_vals) < 2:
        raise ValueError("Need at least two points for linear regression")
    x_mean = sum(x_vals) / len(x_vals)
    y_mean = sum(y_vals) / len(y_vals)
    numerator = sum((x - x_mean) * (y - y_mean) for x, y in zip(x_vals, y_vals))
    denominator = sum((x - x_mean) ** 2 for x in x_vals)
    if denominator == 0:
        raise ValueError("Cannot compute linear regression with zero variance in x")
    slope = numerator / denominator
    intercept = y_mean - slope * x_mean
    return slope, intercept


def compute_r_squared(x_vals: List[float], y_vals: List[float], slope: float, intercept: float) -> float:
    """计算R²决定系数"""
    y_mean = sum(y_vals) / len(y_vals)
    ss_tot = sum((y - y_mean) ** 2 for y in y_vals)
    if ss_tot == 0:
        raise ValueError("Cannot compute R^2 with zero variance in y")
    ss_res = sum((y - (slope * x + intercept)) ** 2 for x, y in zip(x_vals, y_vals))
    return 1.0 - (ss_res / ss_tot)


def compute_pearson(x_vals: List[float], y_vals: List[float]) -> float:
    """计算皮尔逊相关系数（要求至少两个点）"""
    if len(x_vals) < 2:
        raise ValueError("Need at least two points for Pearson correlation")
    x_mean = sum(x_vals) / len(x_vals)
    y_mean = sum(y_vals) / len(y_vals)
    numerator = sum((x - x_mean) * (y - y_mean) for x, y in zip(x_vals, y_vals))
    x_var = sum((x - x_mean) ** 2 for x in x_vals)
    y_var = sum((y - y_mean) ** 2 for y in y_vals)
    if x_var == 0 or y_var == 0:
        raise ValueError("Cannot compute Pearson correlation with zero variance")
    return numerator / (x_var * y_var) ** 0.5


def compute_spearman(x_vals: List[float], y_vals: List[float]) -> float:
    """计算斯皮尔曼等级相关系数（要求至少两个点）"""
    if len(x_vals) < 2:
        raise ValueError("Need at least two points for Spearman correlation")
    x_ranks = _rank_values(x_vals)
    y_ranks = _rank_values(y_vals)
    return compute_pearson(x_ranks, y_ranks)


def pearson_p_value(r: float, n: int) -> Optional[float]:
    """皮尔逊相关系数的p值（正态近似，要求n>=3）"""
    if n < 3:
        return None
    t = abs(r) * math.sqrt((n - 2) / (1 - r * r))
    p = 2 * (1 - _normal_cdf(t))
    return p


def spearman_p_value(rho: float, n: int) -> Optional[float]:
    """斯皮尔曼相关系数的p值（正态近似，要求n>=3）"""
    if n < 3:
        return None
    t = abs(rho) * math.sqrt((n - 2) / (1 - rho * rho))
    p = 2 * (1 - _normal_cdf(t))
    return p


def compute_statistics(x_vals: List[float], y_vals: List[float]) -> Dict[str, Any]:
    """
    计算所有统计量，返回字典：
    - n: 样本数
    - slope: 线性回归斜率 (n>=2时有效，否则None)
    - intercept: 线性回归截距 (n>=2时有效，否则None)
    - r_squared: R² (n>=2时有效，否则None)
    - pearson: 皮尔逊相关系数 (n>=2时有效，否则None)
    - spearman: 斯皮尔曼相关系数 (n>=2时有效，否则None)
    - pearson_p: 皮尔逊p值 (n>=3时有效，否则None)
    - spearman_p: 斯皮尔曼p值 (n>=3时有效，否则None)
    """
    n = len(x_vals)
    result = {
        "n": n,
        "slope": None,
        "intercept": None,
        "r_squared": None,
        "pearson": None,
        "spearman": None,
        "pearson_p": None,
        "spearman_p": None,
    }
    if n < 2:
        return result

    try:
        slope, intercept = compute_linear_fit(x_vals, y_vals)
        result["slope"] = slope
        result["intercept"] = intercept
        result["r_squared"] = compute_r_squared(x_vals, y_vals, slope, intercept)
    except (ValueError, ZeroDivisionError):
        pass

    try:
        result["pearson"] = compute_pearson(x_vals, y_vals)
        if n >= 3:
            result["pearson_p"] = pearson_p_value(result["pearson"], n)
    except (ValueError, ZeroDivisionError):
        pass

    try:
        result["spearman"] = compute_spearman(x_vals, y_vals)
        if n >= 3:
            result["spearman_p"] = spearman_p_value(result["spearman"], n)
    except (ValueError, ZeroDivisionError):
        pass

    return result


def plot_scatter(
    points: List[Tuple[float, float, str]],
    output_path: Path,
    prefix: str = "",
    fit: Optional[Tuple[float, float]] = None,
    scale_factor: float = 50.0,
    style: str = "large",
) -> None:
    if "dataflow" in output_path.name.lower() or "science" in output_path.name.lower() or "finance" in output_path.name.lower() or "law" in output_path.name.lower() or "medical" in output_path.name.lower():
        return
    # return
    """
    绘制散点图并保存
    :param points: 列表，每个元素为 (x, y, label)
    :param output_path: 保存路径
    :param prefix: 图表标题前缀
    :param fit: 线性拟合的 (slope, intercept)，如果提供则绘制拟合线
    :param scale_factor: 缩放因子，用于轴标签说明
    :param style: 绘图风格，"large"(默认) 为大字体无子图标题，"legacy" 为原始风格
    """
    x_vals = [pt[0] for pt in points]
    y_vals = [pt[1] for pt in points]

    if style == "legacy":
        fig, ax = plt.subplots(figsize=(10, 10))
    else:
        # 3x3 拼贴场景：画布放大、字号加大，确保缩到一格后仍清晰
        # 3x3 论文拼贴：figsize 保持原始比例，靠高 DPI + 适中大字确保缩小后仍清晰
        fig, ax = plt.subplots(figsize=(8, 5))

    ax.scatter(x_vals, y_vals, color="#2A9D8F")

    if style == "legacy":
        for x, y, label in points:
            ax.annotate(label, (x, y), xytext=(4, 4), textcoords="offset points")
    else:
        texts = []
        for x, y, label in points:
            t = ax.text(
                x, y, label,
                fontsize=10, fontname="Times New Roman",
                ha="center", va="center"
            )
            texts.append(t)
        adjust_text(
            texts,
            expand_points=(2.0, 2.0),
            expand_text=(2.0, 2.0),
        )

    if fit is not None:
        slope, intercept = fit
        x_min, x_max = min(x_vals), max(x_vals)
        y_min = slope * x_min + intercept
        y_max = slope * x_max + intercept
        ax.plot(
            [x_min, x_max],
            [y_min, y_max],
            color="#E76F51",
            linewidth=2.0,
            label="linear fit",
        )
        if style == "legacy":
            ax.legend(loc="best", fontsize=9)
        else:
            ax.legend(loc="best", fontsize=14)

    if style == "legacy":
        ax.set_title(f"{prefix} MMD (scaled) vs {prefix} Accuracy")
        ax.set_xlabel(f"{prefix} MMD × {scale_factor}")
        ax.set_ylabel(f"{prefix} accuracy")
    else:
        # 不设置子图标题，横纵轴字体改为 Times New Roman
        ax.set_xlabel(f"{prefix} MMD × {scale_factor}", fontsize=18, fontname="Times New Roman")
        ax.set_ylabel(f"{prefix} accuracy", fontsize=18, fontname="Times New Roman")
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontname("Times New Roman")
            label.set_fontsize(14)

    fig.tight_layout()
    if style == "legacy":
        fig.savefig(output_path, dpi=200)
    else:
        fig.savefig(output_path, dpi=400)
    plt.close(fig)


def print_markdown_table(
    mmd_data: Dict[str, float],
    accuracy_data: Dict[str, float],
    dataset_map: Dict[str, str],
) -> None:
    """
    打印Markdown格式的表格，显示每个数据集（在映射中）的MMD和准确率
    """
    header = "| dataset | MMD | Downstream Score |"
    separator = "| --- | --- | --- |"
    rows = [header, separator]
    for dataset_short, mmd_key in dataset_map.items():
        mmd_val = _get_mmd_value(mmd_data, mmd_key)
        acc_val = accuracy_data.get(dataset_short)
        if mmd_val is None or acc_val is None:
            continue
        rows.append(f"| {dataset_short} | {mmd_val:.4g} | {float(acc_val):.4g} |")
    print("\n".join(rows))


class MMDAnalyzer:
    """
    MMD与下游准确率相关性分析器
    """

    def __init__(
        self,
        dataset_map: Optional[Dict[str, str]] = None,
        scale_factor: float = 50.0,
    ):
        """
        :param dataset_map: 数据集简写 -> MMD键的映射，默认使用DEFAULT_DATASET_MAP
        :param scale_factor: MMD值的缩放因子（通常乘以50）
        """
        self.dataset_map = dataset_map.copy() if dataset_map else DEFAULT_DATASET_MAP.copy()
        self.scale_factor = scale_factor

    def collect_points(
        self,
        mmd_data: Dict[str, float],
        accuracy_data: Dict[str, float],
    ) -> List[Tuple[float, float, str]]:
        """
        收集重叠数据集的数据点
        :param mmd_data: 目标数据集的MMD值字典，键为MMD键，值为MMD值
        :param accuracy_data: 准确率字典，键为数据集简写，值为准确率
        :return: 列表，每个元素为 (scaled_mmd, accuracy, dataset_short)
        """
        points = []
        for dataset_short, mmd_key in self.dataset_map.items():
            mmd_val = _get_mmd_value(mmd_data, mmd_key)
            acc_val = accuracy_data.get(dataset_short)
            if mmd_val is None or acc_val is None:
                # print(f"  Warning: Skipping dataset '{dataset_short}': Missing MMD or accuracy value")
                continue
            points.append((mmd_val * self.scale_factor, float(acc_val), dataset_short))
        return points

    def analyze(
        self,
        mmd_data: Dict[str, float],
        accuracy_data: Dict[str, float],
        output_path: Optional[Path] = None,
        prefix: str = "",
        print_table: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """
        执行分析：收集点、计算统计、可选打印表格和绘图
        :param mmd_data: 目标数据集的MMD值字典
        :param accuracy_data: 准确率字典
        :param output_path: 如果提供，则保存散点图到此路径
        :param prefix: 图表标题前缀
        :param print_table: 是否打印Markdown表格
        :return: 统计字典（与compute_statistics返回值相同），若无重叠点则返回None
        """
        points = self.collect_points(mmd_data, accuracy_data)
        if not points:
            print("Warning: No overlapping datasets between mmd_data and accuracy_data")
            return None

        x_vals = [p[0] for p in points]
        y_vals = [p[1] for p in points]
        stats = compute_statistics(x_vals, y_vals)

        if print_table:
            print_markdown_table(mmd_data, accuracy_data, self.dataset_map)

        if output_path is not None:
            fit = (stats["slope"], stats["intercept"]) if stats["slope"] is not None else None
            plot_scatter(points, output_path, prefix, fit, self.scale_factor)

        return stats

    def load_mmd_data(self, mmd_path: Path, target_dataset: str) -> Dict[str, float]:
        """
        加载mmd.json并提取指定目标数据集的数据
        :param mmd_path: mmd.json路径
        :param target_dataset: 目标数据集名称（作为顶层键）
        :return: 该目标数据集对应的MMD值字典
        """
        print("Loading MMD data from:", mmd_path)
        full_mmd = load_json(mmd_path)
        if not "dataflow" in str(mmd_path):
            for key, value in full_mmd[target_dataset].items():
                print(f"Original MMD for {key}: {value}")
                if isinstance(value, float):
                    full_mmd[target_dataset][key] = math.sqrt(value)
        return full_mmd[target_dataset]

    def load_accuracy_data(self, accuracy_path: Path) -> Dict[str, float]:
        """
        加载准确率JSON文件
        :param accuracy_path: 准确率文件路径
        :return: 准确率字典
        """
        return load_json(accuracy_path)


# 保留原始脚本的命令行入口，便于直接运行
if __name__ == "__main__":
    import sys

    if len(sys.argv) != 6:
        print("Usage: python script.py <mmd_path> <accuracy_path> <output_path> <prefix> <target_dataset>")
        sys.exit(1)

    ROOT = Path(__file__).resolve().parent
    mmd_path = ROOT / sys.argv[1]
    accuracy_path = ROOT / sys.argv[2]
    output_path = ROOT / sys.argv[3]
    prefix = sys.argv[4]
    target_dataset = sys.argv[5]

    analyzer = MMDAnalyzer()  # 使用默认映射
    mmd_data = analyzer.load_mmd_data(mmd_path, target_dataset)
    accuracy_data = analyzer.load_accuracy_data(accuracy_path)

    stats = analyzer.analyze(
        mmd_data=mmd_data,
        accuracy_data=accuracy_data,
        output_path=output_path,
        prefix=prefix,
        print_table=True,
    )

    if stats:
        print(f"{prefix} linear fit: y = {stats['slope']:.6f}x + {stats['intercept']:.6f}")
        print(f"{prefix} R^2: {stats['r_squared']:.6f}")
        print(f"{prefix} Pearson: {stats['pearson']:.6f}")
        print(f"{prefix} Spearman: {stats['spearman']:.6f}")
        if stats['pearson_p'] is not None:
            print(f"{prefix} Pearson p-value: {stats['pearson_p']:.6g}")
        if stats['spearman_p'] is not None:
            print(f"{prefix} Spearman p-value: {stats['spearman_p']:.6g}")
        print(f"Saved scatter plot to {output_path}")
