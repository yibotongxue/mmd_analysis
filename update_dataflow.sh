#! /bin/bash

uv run main.py dpb/mmd/math.json dpb/accuracy/math/ Math mmd_outputs/math/
uv run main.py dpb/mmd/general.json dpb/accuracy/general/ General mmd_outputs/general/
uv run main.py dpb/mmd/science.json dpb/accuracy/science/ Science mmd_outputs/science/
uv run main.py dpb/mmd/finance.json dpb/accuracy/finance/ Finance mmd_outputs/finance/
uv run main.py dpb/mmd/law.json dpb/accuracy/law/ Law mmd_outputs/law/
uv run main.py dpb/mmd/medical.json dpb/accuracy/medical/ Medical mmd_outputs/medical/


uv run main.py dataflow.json all/accuracy/math/ Math dataflow_outputs/all/math/
uv run main.py dataflow.json all/accuracy/general/ General dataflow_outputs/all/general/
uv run main.py dataflow.json all/accuracy/science/ Science dataflow_outputs/all/science/
uv run main.py dataflow.json all/accuracy/finance/ Finance dataflow_outputs/all/finance/
uv run main.py dataflow.json all/accuracy/law/ Law dataflow_outputs/all/law/
uv run main.py dataflow.json all/accuracy/medical/ Medical dataflow_outputs/all/medical/

uv run update_tables.py
