#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Convert RAT (Remote Associates Test) Excel data to JSON format for evalscope benchmark.

This script reads the RAT.xlsx file and creates a JSON dataset with formatted prompts.
"""

import json
import os
from pathlib import Path

import pandas as pd


def create_rat_prompt(question: str) -> str:
    """
    Create a formatted prompt for RAT task.

    Args:
        question: Three words separated by '/' (e.g., "cottage/swiss/cake")

    Returns:
        Formatted prompt string with instructions
    """
    words = question.strip()

    prompt = f"""Find a single word that connects with all three words to form common compound words or phrases.

Words: {words}

For example, the word "cheese" connects with "cottage/swiss/cake" to form:
- cottage cheese
- swiss cheese
- cheese cake

Provide a single word that can meaningfully combine with each of the three words above."""

    return prompt


def convert_rat_dataset():
    """Convert RAT Excel file to JSON format."""

    # Paths
    script_dir = Path(__file__).parent
    excel_path = script_dir / 'RAT.xlsx'
    output_dir = Path(__file__).resolve().parents[3] / 'evalscope/benchmarks/rat/data'
    output_path = output_dir / 'rat.json'

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("Converting RAT Dataset")
    print("=" * 80)
    print(f"Input: {excel_path}")
    print(f"Output: {output_path}")
    print()

    # Read Excel file
    print("Reading Excel file...")
    df = pd.read_excel(excel_path)
    print(f"✓ Loaded {len(df)} items")
    print(f"✓ Columns: {list(df.columns)}")
    print()

    # Convert to JSON format
    print("Converting to JSON format...")
    dataset = []

    for idx, row in df.iterrows():
        question = row['问题']  # 问题列：三个词，用/分隔
        answer = row['答案']    # 答案列：连接词

        # Create formatted prompt
        query = create_rat_prompt(question)

        # Create dataset item
        item = {
            'query': query,
            'question': question,
            'answer': answer,
            'category': 'RAT'
        }

        dataset.append(item)

    print(f"✓ Converted {len(dataset)} items")
    print()

    # Save to JSON file
    print(f"Saving to {output_path}...")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)

    print(f"✓ Saved {len(dataset)} items to {output_path}")
    print()

    # Display sample
    print("Sample items:")
    print("-" * 80)
    for i in range(min(3, len(dataset))):
        item = dataset[i]
        print(f"{i+1}. Question: {item['question']}")
        print(f"   Answer: {item['answer']}")
        print(f"   Prompt preview: {item['query'][:100]}...")
        print()

    print("=" * 80)
    print("Conversion completed successfully!")
    print("=" * 80)

    return dataset


if __name__ == '__main__':
    convert_rat_dataset()
