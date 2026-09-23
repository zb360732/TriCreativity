#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
创建隐喻生成任务文件，格式类似 aut.json
"""

import json
import csv
import re
from pathlib import Path

# 文件路径
generation_json_path = Path(__file__).resolve().parent / 'metaphor-understanding-challenge/tasks/generation.json'
for_generation_csv_path = Path(__file__).resolve().parent / 'metaphor-understanding-challenge/correct_answers/for_generation.csv'
output_path = Path(__file__).resolve().parents[3] / 'evalscope/benchmarks/metaphor/data/metaphor.json'
output_path.parent.mkdir(parents=True, exist_ok=True)

# 读取 for_generation.csv（CSV 中的 s0 和 human_ans 已经对应）
print("Reading for_generation.csv...")
csv_data = []
with open(for_generation_csv_path, 'r', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    for row in reader:
        csv_data.append(row)

print(f"Loaded {len(csv_data)} items from for_generation.csv")

# 提取隐喻词（从 <b>word</b> 中提取）
def extract_metaphor_word(s0):
    """从句子中提取隐喻词"""
    match = re.search(r'<b>(.*?)</b>', s0)
    if match:
        return match.group(1)
    return None

# 生成提示词（使用 PTGS54 格式）
def create_query(s0, metaphor_word):
    """创建查询提示词"""
    # 将 <b>word</b> 替换为 *word* 用于提示
    highlighted_sentence = s0.replace('<b>', '*').replace('</b>', '*')
    
    query = f"""Paraphrase the given sentence by substituting the highlighted word with another word. The substitution should be a single word.

Sentence: {highlighted_sentence}

Replace the highlighted word (*{metaphor_word}*) with a single word that maintains the same meaning of the sentence."""
    
    return query

# 创建任务数据
print("Creating task data...")
task_data = []

for row in csv_data:
    idx = int(row['idx'])
    s0 = row['s0']  # 直接使用 CSV 中的 s0，因为它和 human_ans 已经对应
    human_ans = row['human_ans']
    novelty = float(row['novelty'])
    sid = row['sid']
    genre = row['genre']
    
    # 提取隐喻词
    metaphor_word = extract_metaphor_word(s0)
    if not metaphor_word:
        print(f"Warning: Could not extract metaphor word from idx {idx}")
        continue
    
    # 创建查询
    query = create_query(s0, metaphor_word)
    
    # 创建任务项
    task_item = {
        "query": query,
        "s0": s0,  # 原始句子（带 <b> 标记）
        "metaphor_word": metaphor_word,  # 隐喻词
        "human_ans": human_ans,  # 候选答案（空格分隔）
        "candidate_answers": human_ans.split(),  # 候选答案列表
        "novelty": novelty,  # 新颖性分数
        "sid": sid,  # 句子ID
        "genre": genre,  # 文本类型
        "dataset_index": idx,  # 数据集索引
        "category": "METAPHOR"
    }
    
    task_data.append(task_item)

print(f"Created {len(task_data)} task items")

# 保存到文件
print(f"Saving to {output_path}...")
with open(output_path, 'w', encoding='utf-8') as f:
    json.dump(task_data, f, ensure_ascii=False, indent=2)

print(f"Successfully created {output_path} with {len(task_data)} items")
