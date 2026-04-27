import json
import math

# Load dataflow results
with open("dataflow_outputs/all/math/report.json") as f:
    math_df = json.load(f)
with open("dataflow_outputs/all/general/report.json") as f:
    general_df = json.load(f)
with open("dataflow_outputs/all/medical/report.json") as f:
    medical_df = json.load(f)

models = ["qwen", "llama8b", "mistral"]

QUALITY_METRICS = [
    ("QuratingWritingStyleScore", "Qurating-WritingStyle"),
    ("QuratingRequiredExpertiseScore", "Qurating-Expertise"),
    ("QuratingFactsAndTriviaScore", "Qurating-FactsTrivia"),
    ("QuratingEducationalValueScore", "Qurating-Educational"),
    ("DeitaQualityScore", "Deita-Quality"),
    ("RewardModelScore", "RewardModel"),
    ("SuperfilteringScore", "Superfiltering"),
    ("FineWebEduScore", "FineWebEdu"),
    ("PairQualScore", "PairQual"),
    ("PerplexityScore", "Perplexity"),
    ("BERTVendiScore", "BERTVendi"),
    ("SimCSEVendiScore", "SimCSEVendi"),
]

DIVERSITY_METRICS = [
    ("Task2VecDiversityScore", "Task2Vec"),
    ("LexicalDiversityMTLDScore", "MTLD"),
    ("LexicalDiversityHD-DScore", "HD-D"),
    ("NgramScore", "Ngram"),
    ("DeitaComplexityScore", "Deita-Complexity"),
]

METRIC_TO_OPERATOR = {
    "QuratingWritingStyleScore": "Qurating",
    "QuratingRequiredExpertiseScore": "Qurating",
    "QuratingFactsAndTriviaScore": "Qurating",
    "QuratingEducationalValueScore": "Qurating",
    "BERTVendiScore": "Vendi",
    "SimCSEVendiScore": "Vendi",
    "LexicalDiversityMTLDScore": "LexicalDiversity",
    "LexicalDiversityHD-DScore": "LexicalDiversity",
    "Task2VecDiversityScore": "Task2Vec",
    "NgramScore": "Ngram",
    "DeitaQualityScore": "DeitaQuality",
    "RewardModelScore": "RewardModel",
    "SuperfilteringScore": "Superfiltering",
    "FineWebEduScore": "FineWebEdu",
    "PairQualScore": "PairQual",
    "PerplexityScore": "Perplexity",
    "DeitaComplexityScore": "DeitaComplexity",
    "MMD": "MMD",
}

from collections import OrderedDict


def render_grouped_section(lines, metrics_list, domain_data_list, domains, timing_data, lower_is_better=False, add_midrules=True, best_metrics_per_domain=None):
    has_timing = bool(timing_data)
    operator_map = OrderedDict()
    for json_name, table_name in metrics_list:
        op = METRIC_TO_OPERATOR.get(json_name, json_name)
        if op not in operator_map:
            operator_map[op] = []
        operator_map[op].append((json_name, table_name))

    multi_groups = []
    single_groups = []
    for op, items in operator_map.items():
        if len(items) > 1:
            multi_groups.append((op, items, True))
        else:
            single_groups.append((op, items, False))
    groups = multi_groups + single_groups

    for group_idx, (op_name, items, is_multi) in enumerate(groups):
        is_last_group = (group_idx == len(groups) - 1)
        if has_timing:
            time_val = timing_data.get(op_name, 0)
            time_str = f"{abs(time_val):.2f}"
        else:
            time_str = ""

        for item_idx, (json_name, table_name) in enumerate(items):
            if has_timing and is_multi:
                if item_idx == 0:
                    timing_cell = f" & \\multirow{{{len(items)}}}{{*}}{{{time_str}}}"
                else:
                    timing_cell = " &"
            elif has_timing:
                timing_cell = f" & {time_str}"
            else:
                timing_cell = ""

            lines.append(f"        {table_name}{timing_cell}")
            for domain_idx, domain_data in enumerate(domain_data_list):
                row = []
                for mod in models:
                    s = domain_data[json_name][mod]
                    row.append(format_val(s["pearson"], s["pearson_p"], lower_is_better=lower_is_better))
                is_best = (best_metrics_per_domain is not None and best_metrics_per_domain[domain_idx] == json_name)
                row.append(avg_pearson(domain_data, json_name, lower_is_better=lower_is_better, bold=is_best))
                end = r" \\" if domain_idx == len(domain_data_list) - 1 else ""
                lines.append("        & " + " & ".join(row) + end)

        if add_midrules and not is_last_group and is_multi:
            lines.append(r"        \midrule")


def check_consistent_n(domain_data, mmd_data=None, domain_name=""):
    """Check that all 'n' values are equal across all metrics and models for a domain."""
    ns = []
    all_metrics = [json_name for json_name, _ in QUALITY_METRICS + DIVERSITY_METRICS]
    for metric in all_metrics:
        for mod in models:
            ns.append(domain_data[metric][mod]["n"])
    if mmd_data is not None:
        for mod in models:
            ns.append(mmd_data["MMD"][mod]["n"])
    unique_ns = sorted(set(ns))
    if len(unique_ns) != 1:
        raise ValueError(
            f"Domain '{domain_name}' has inconsistent n values across metrics/models: {unique_ns}"
        )


def format_val(pearson, pearson_p, lower_is_better=False):
    if lower_is_better:
        consistent = pearson < 0
    else:
        consistent = pearson > 0
    sig = consistent and pearson_p < 0.05
    val = abs(pearson)
    formatted = f"{val:.2f}"
    if sig:
        formatted = f"\\textbf{{{formatted}}}"
    if pearson >= 0:
        return f"\\pnum{{{formatted}}}"
    else:
        return f"\\nnum{{{formatted}}}"


def avg_pearson(domain_data, json_name, lower_is_better=False, bold=False):
    vals = []
    for mod in models:
        if json_name == "MMD":
            p = domain_data["MMD"][mod]["pearson"]
        else:
            p = domain_data[json_name][mod]["pearson"]
        vals.append(p)
    avg_r = sum(vals) / len(vals)
    formatted = f"{abs(avg_r):.2f}"
    if bold:
        formatted = f"\\textbf{{{formatted}}}"
    if avg_r >= 0:
        return f"\\pnum{{{formatted}}}"
    else:
        return f"\\nnum{{{formatted}}}"


def make_table(domain_data_list, mmd_data_list, domains, label="tab:results-all", timing_data=None):
    """
    domain_data_list: list of dicts, one per domain. Each dict has metrics data (no MMD).
    mmd_data_list: list of MMD data dicts, one per domain.
    """
    has_timing = timing_data is not None
    n_cols = 1 + (1 if has_timing else 0) + 4 * len(domains)
    lines = []
    lines.append(r"\begin{table*}[t]")
    lines.append(r"    \centering")
    lines.append(r"    \small")
    lines.append(r"    \renewcommand{\arraystretch}{1.2}")
    lines.append(r"    \setlength{\tabcolsep}{3pt}")
    lines.append(r"    \caption{")
    if has_timing:
        lines.append(r"    Pearson correlation between data quality metric and downstream performance, along with computational overhead.")
        lines.append(r"    \textbf{Time (s)} values represent the average processing duration across all 18 evaluated datasets (excluding model loading and target set embedding costs).")
    else:
        lines.append(r"    Pearson correlation between data quality metric and downstream performance.")
    lines.append(r"    Correlation values are reported with two decimal places.")
    lines.append(r"    \colorbox{lightyellow}{Light yellow} and \colorbox{lightgreen}{light green} indicate positive and negative correlations, respectively. Bold values in model columns indicate that the correlation is consistent with the theoretical expectation and reaches statistical significance ($p < 0.05$).")
    lines.append(r"    In each domain, the strongest consistent average correlation (largest absolute value) in the Avg column is also bolded.")
    lines.append(r"    }")

    if has_timing:
        lines.append(r"    \resizebox{\textwidth}{!}{")
        align = "l|c|cccc|cccc|cccc"
    else:
        align = "l|ccc c|ccc c|ccc c"
    lines.append(f"    \\begin{{tabular}}{{{align}}}")
    lines.append(r"        \toprule")

    if has_timing:
        domain_hdr = " & ".join([r"\multicolumn{4}{c|}{" + d + r"}" for d in domains[:-1]]) + r" & \multicolumn{4}{c}{" + domains[-1] + r"}"
        lines.append(r"        & & " + domain_hdr + r" \\")
        lines.append(r"        \cmidrule(lr){3-6} \cmidrule(lr){7-10} \cmidrule(lr){11-14}")
        lines.append(r"        Algorithm & Time (s) & " + " & ".join(["Qwen & Llama-8B & Mistral & Avg"] * len(domains)) + r" \\")
    else:
        domain_hdr = " & ".join([r"\multicolumn{4}{c}{" + d + r"}" for d in domains])
        lines.append(r"        & " + domain_hdr + r" \\")
        lines.append(r"        \cmidrule(lr){2-5} \cmidrule(lr){6-9} \cmidrule(lr){10-13}")
        lines.append(r"        Algorithm & " + " & ".join(["Qwen & Llama-8B & Mistral & Avg"] * len(domains)) + r" \\")
    lines.append(r"        \midrule")

    # Precompute best avg metric per domain (strongest consistent correlation)
    def _raw_avg(domain_data, json_name):
        vals = []
        for mod in models:
            if json_name == "MMD":
                p = domain_data["MMD"][mod]["pearson"]
            else:
                p = domain_data[json_name][mod]["pearson"]
            vals.append(p)
        return sum(vals) / len(vals)

    best_metrics_per_domain = []
    for di, domain_data in enumerate(domain_data_list):
        candidates = {}
        # MMD
        mmd_data = mmd_data_list[di]
        avg_r = _raw_avg(mmd_data, "MMD")
        if avg_r < 0:
            candidates["MMD"] = abs(avg_r)
        # Quality
        for json_name, _ in QUALITY_METRICS:
            avg_r = _raw_avg(domain_data, json_name)
            if avg_r > 0:
                candidates[json_name] = abs(avg_r)
        # Diversity
        for json_name, _ in DIVERSITY_METRICS:
            avg_r = _raw_avg(domain_data, json_name)
            if avg_r > 0:
                candidates[json_name] = abs(avg_r)
        best = max(candidates, key=candidates.get) if candidates else None
        best_metrics_per_domain.append(best)

    # Distribution Based
    lines.append(r"        \rowcolor[rgb]{.867, .922, .969}")
    lines.append(r"        \multicolumn{" + str(n_cols) + r"}{c}{\textit{\textbf{Distribution Based}}} \\")
    lines.append(r"        \midrule")

    # MMD row
    mmd_time = f" & {abs(timing_data.get('MMD', 0)):.2f}" if has_timing else ""
    lines.append(r"        MMD" + mmd_time)
    for di, mmd_data in enumerate(mmd_data_list):
        row = []
        for mod in models:
            p = mmd_data["MMD"][mod]["pearson"]
            pp = mmd_data["MMD"][mod]["pearson_p"]
            row.append(format_val(p, pp, lower_is_better=True))
        is_best = (best_metrics_per_domain[di] == "MMD")
        row.append(avg_pearson(mmd_data, "MMD", lower_is_better=True, bold=is_best))
        end = r" \\" if di == len(mmd_data_list) - 1 else ""
        lines.append("        & " + " & ".join(row) + end)

    # Quality Based
    lines.append(r"        \midrule")
    lines.append(r"        \rowcolor[rgb]{.867, .922, .969}")
    lines.append(r"        \multicolumn{" + str(n_cols) + r"}{c}{\textit{\textbf{Quality Based}}} \\")
    lines.append(r"        \midrule")

    if has_timing:
        render_grouped_section(lines, QUALITY_METRICS, domain_data_list, domains, timing_data if has_timing else {}, lower_is_better=False, add_midrules=has_timing, best_metrics_per_domain=best_metrics_per_domain)
    else:
        for json_name, table_name in QUALITY_METRICS:
            lines.append(f"        {table_name}")
            for domain_idx, domain_data in enumerate(domain_data_list):
                row = []
                for mod in models:
                    s = domain_data[json_name][mod]
                    row.append(format_val(s["pearson"], s["pearson_p"]))
                is_best = (best_metrics_per_domain[domain_idx] == json_name)
                row.append(avg_pearson(domain_data, json_name, bold=is_best))
                end = r" \\" if domain_idx == len(domain_data_list) - 1 else ""
                lines.append("        & " + " & ".join(row) + end)

    # Diversity Based
    lines.append(r"        \midrule")
    lines.append(r"        \rowcolor[rgb]{.867, .922, .969}")
    lines.append(r"        \multicolumn{" + str(n_cols) + r"}{c}{\textit{\textbf{Diversity Based}}} \\")
    lines.append(r"        \midrule")

    if has_timing:
        render_grouped_section(lines, DIVERSITY_METRICS, domain_data_list, domains, timing_data if has_timing else {}, lower_is_better=False, add_midrules=has_timing, best_metrics_per_domain=best_metrics_per_domain)
    else:
        for json_name, table_name in DIVERSITY_METRICS:
            lines.append(f"        {table_name}")
            for domain_idx, domain_data in enumerate(domain_data_list):
                row = []
                for mod in models:
                    s = domain_data[json_name][mod]
                    row.append(format_val(s["pearson"], s["pearson_p"]))
                is_best = (best_metrics_per_domain[domain_idx] == json_name)
                row.append(avg_pearson(domain_data, json_name, bold=is_best))
                end = r" \\" if domain_idx == len(domain_data_list) - 1 else ""
                lines.append("        & " + " & ".join(row) + end)

    lines.append(r"        \bottomrule")
    lines.append(r"    \end{tabular}")
    lines.append(f"    \\label{{{label}}}")
    if has_timing:
        lines.append(r"    }")
    lines.append(r"\end{table*}")
    return "\n".join(lines)


# === base_table.tex: Math, Text, Medical ===
math_df_data = math_df
general_df_data = general_df
medical_df_data = medical_df

# Load MMD from separate mmd_outputs
with open("mmd_outputs/math/report.json") as f:
    math_mmd_json = json.load(f)
with open("mmd_outputs/general/report.json") as f:
    general_mmd_json = json.load(f)
with open("mmd_outputs/medical/report.json") as f:
    medical_mmd_json = json.load(f)

# Check n consistency for each domain
check_consistent_n(math_df_data, math_mmd_json, "Math")
check_consistent_n(general_df_data, general_mmd_json, "Text")
check_consistent_n(medical_df_data, medical_mmd_json, "Medical")

with open("timing.json") as f:
    timing_data = json.load(f)

content1 = make_table(
    [math_df_data, general_df_data, medical_df_data],
    [math_mmd_json, general_mmd_json, medical_mmd_json],
    ["Math", "Text", "Medical"],
    label="tab:results-all",
    timing_data=timing_data
)
with open("base_table.tex", "w") as f:
    f.write(content1)
print("base_table.tex done")


# === base_table_scf.tex: Science, Code, Finance ===
with open("dataflow_outputs/all/science/report.json") as f:
    science = json.load(f)
with open("dataflow_outputs/all/code/report.json") as f:
    code = json.load(f)
with open("dataflow_outputs/all/finance/report.json") as f:
    finance = json.load(f)

with open("mmd_outputs/science/report.json") as f:
    science_mmd_json = json.load(f)
with open("mmd_outputs/code/report.json") as f:
    code_mmd_json = json.load(f)
with open("mmd_outputs/finance/report.json") as f:
    finance_mmd_json = json.load(f)

# Check n consistency for each domain
check_consistent_n(science, science_mmd_json, "Science")
check_consistent_n(code, code_mmd_json, "Code")
check_consistent_n(finance, finance_mmd_json, "Finance")

content2 = make_table(
    [science, code, finance],
    [science_mmd_json, code_mmd_json, finance_mmd_json],
    ["Science", "Code", "Finance"],
    label="tab:results-scf"
)
with open("base_table_scf.tex", "w") as f:
    f.write(content2)
print("base_table_scf.tex done")
