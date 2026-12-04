"""Extract Llama 3.1 405B solutions from NVIDIA OpenMathInstruct-2 (CC BY 4.0).

https://huggingface.co/datasets/nvidia/OpenMathInstruct-2
Keep original GSM8K train questions, check the boxed number against the gold
answer, remove the box markup and append the answer in GSM8K format.
"""

import argparse
import json
import re
from decimal import Decimal
import duckdb

parser = argparse.ArgumentParser()
parser.add_argument("gsm_train")
parser.add_argument("parquet", nargs="+")
args = parser.parse_args()
gold = {}
with open(args.gsm_train) as f:
    for line in f:
        row = json.loads(line)
        gold[row["question"].strip()] = (
            row["answer"].split("####")[-1].strip().replace(",", "")
        )
answers = {}
box = re.compile(r"\\boxed\{\s*([-+]?\d[\d,]*(?:\.\d+)?)\s*\}")
rows = (
    duckdb.read_parquet(args.parquet)
    .filter("problem_source = 'gsm8k'")
    .project("problem,generated_solution")
)
for q, solution in rows.fetchall():
    q = q.strip()
    hits = box.findall(solution)
    if (
        q not in gold
        or len(hits) != 1
        or Decimal(hits[0].replace(",", "")) != Decimal(gold[q])
    ):
        continue
    solution = box.sub(r"\1", solution).strip()
    if q not in answers or len(solution) < len(answers[q]):
        answers[q] = solution
for q in sorted(answers):
    print(json.dumps(dict(question=q, answer=answers[q] + "\n#### " + gold[q])))
