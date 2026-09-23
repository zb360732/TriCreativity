#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Convert BATS (Bigger Analogy Test Set) data to JSON format for evalscope benchmark.

This script creates two datasets:
1. bats_full.json: Complete dataset with all possible analogies (47,040 samples)
2. bats_sampled.json: Sampled dataset with 200 analogies per category (4,000 samples)
"""

import json
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

# Category information
CATEGORY_INFO = {
    # Encyclopedic Semantics (10 categories)
    "E01": {"name": "country - capital", "type": "encyclopedic_semantics"},
    "E02": {"name": "country - language", "type": "encyclopedic_semantics"},
    "E03": {"name": "UK city - county", "type": "encyclopedic_semantics"},
    "E04": {"name": "name - nationality", "type": "encyclopedic_semantics"},
    "E05": {"name": "name - occupation", "type": "encyclopedic_semantics"},
    "E06": {"name": "animal - young", "type": "encyclopedic_semantics"},
    "E07": {"name": "animal - sound", "type": "encyclopedic_semantics"},
    "E08": {"name": "animal - shelter", "type": "encyclopedic_semantics"},
    "E09": {"name": "things - color", "type": "encyclopedic_semantics"},
    "E10": {"name": "male - female", "type": "encyclopedic_semantics"},
    # Lexicographic Semantics (10 categories)
    "L01": {"name": "hypernyms - animals", "type": "lexicographic_semantics"},
    "L02": {"name": "hypernyms - misc", "type": "lexicographic_semantics"},
    "L03": {"name": "hyponyms - misc", "type": "lexicographic_semantics"},
    "L04": {"name": "meronyms - substance", "type": "lexicographic_semantics"},
    "L05": {"name": "meronyms - member", "type": "lexicographic_semantics"},
    "L06": {"name": "meronyms - part", "type": "lexicographic_semantics"},
    "L07": {"name": "synonyms - intensity", "type": "lexicographic_semantics"},
    "L08": {"name": "synonyms - exact", "type": "lexicographic_semantics"},
    "L09": {"name": "antonyms - gradable", "type": "lexicographic_semantics"},
    "L10": {"name": "antonyms - binary", "type": "lexicographic_semantics"},
}


def create_prompt(word_a: str, word_b: str, word_c: str, category_name: str) -> str:
    """Create formatted prompt for word analogy task"""
    return f"""Complete the word analogy:

{word_a} : {word_b} :: {word_c} : ?

Relation type: {category_name}

Provide your answer in JSON format inside <answer> tags:

<answer>
{{
  "target": "your_answer"
}}
</answer>"""


def read_category_file(file_path: Path) -> List[Tuple[str, List[str]]]:
    """
    Read a BATS category file and return list of (word, target_words) pairs.

    Returns:
        List of tuples: (word, [target1, target2, ...])
    """
    pairs = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            # Split by tab
            parts = line.split('\t')
            if len(parts) != 2:
                continue

            word1, word2_str = parts
            # Handle multiple answers separated by '/'
            word2_list = [w.strip() for w in word2_str.split('/')]

            pairs.append((word1, word2_list))

    return pairs


def generate_analogies_for_category(
    pairs: List[Tuple[str, List[str]]],
    category: str,
    category_name: str,
    relation_type: str
) -> List[Dict]:
    """
    Generate all possible analogies for a category (both forward and backward).

    Returns:
        List of analogy dictionaries
    """
    analogies = []

    for i, (word_a, targets_a) in enumerate(pairs):
        for j, (word_c, targets_c) in enumerate(pairs):
            if i == j:  # Skip same pair
                continue

            # Forward: word_a : targets_a[0] :: word_c : targets_c
            query_forward = create_prompt(word_a, targets_a[0], word_c, category_name)
            analogies.append({
                "query": query_forward,
                "word_a": word_a,
                "word_b": targets_a[0],
                "word_c": word_c,
                "target_words": targets_c,
                "direction": "forward",
                "category": category,
                "category_name": category_name,
                "relation_type": relation_type
            })

            # Backward: targets_a[0] : word_a :: targets_c[0] : word_c
            query_backward = create_prompt(targets_a[0], word_a, targets_c[0], category_name)
            analogies.append({
                "query": query_backward,
                "word_a": targets_a[0],
                "word_b": word_a,
                "word_c": targets_c[0],
                "target_words": [word_c],
                "direction": "backward",
                "category": category,
                "category_name": category_name,
                "relation_type": relation_type
            })

    return analogies


def create_full_dataset(bats_dir: Path) -> List[Dict]:
    """Create complete BATS dataset with all possible analogies"""
    print("Creating full dataset...")
    all_analogies = []

    # Process each category
    for category, info in CATEGORY_INFO.items():
        # Determine directory
        if category.startswith('E'):
            subdir = '3_Encyclopedic_semantics'
        else:
            subdir = '4_Lexicographic_semantics'

        # Find file
        category_dir = bats_dir / subdir
        category_files = list(category_dir.glob(f'{category}*.txt'))

        if not category_files:
            print(f"  Warning: No file found for category {category}")
            continue

        file_path = category_files[0]
        print(f"  Processing {category}: {file_path.name}")

        # Read pairs
        pairs = read_category_file(file_path)
        print(f"    Loaded {len(pairs)} word pairs")

        # Generate analogies
        analogies = generate_analogies_for_category(
            pairs, category, info['name'], info['type']
        )
        print(f"    Generated {len(analogies)} analogies")

        all_analogies.extend(analogies)

    print(f"Total analogies: {len(all_analogies)}")
    return all_analogies


def create_sampled_dataset(bats_dir: Path, samples_per_category: int = 200) -> List[Dict]:
    """Create sampled BATS dataset with random selection"""
    print(f"\nCreating sampled dataset ({samples_per_category} per category)...")
    all_analogies = []

    random.seed(42)  # For reproducibility

    # Process each category
    for category, info in CATEGORY_INFO.items():
        # Determine directory
        if category.startswith('E'):
            subdir = '3_Encyclopedic_semantics'
        else:
            subdir = '4_Lexicographic_semantics'

        # Find file
        category_dir = bats_dir / subdir
        category_files = list(category_dir.glob(f'{category}*.txt'))

        if not category_files:
            print(f"  Warning: No file found for category {category}")
            continue

        file_path = category_files[0]
        print(f"  Processing {category}: {file_path.name}")

        # Read pairs
        pairs = read_category_file(file_path)

        # Generate all possible analogies
        all_category_analogies = generate_analogies_for_category(
            pairs, category, info['name'], info['type']
        )

        # Randomly sample
        if len(all_category_analogies) >= samples_per_category:
            sampled = random.sample(all_category_analogies, samples_per_category)
        else:
            sampled = all_category_analogies
            print(f"    Warning: Only {len(sampled)} analogies available (requested {samples_per_category})")

        print(f"    Sampled {len(sampled)} analogies")
        all_analogies.extend(sampled)

    print(f"Total sampled analogies: {len(all_analogies)}")
    return all_analogies


def main():
    """Main function to create BATS datasets"""
    print("=" * 80)
    print("Creating BATS Datasets")
    print("=" * 80)

    # Paths
    script_dir = Path(__file__).parent
    bats_dir = script_dir
    output_dir = Path(__file__).resolve().parents[3] / 'evalscope/benchmarks/bats/data'
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Input directory: {bats_dir}")
    print(f"Output directory: {output_dir}")
    print()

    # Create full dataset
    full_dataset = create_full_dataset(bats_dir)
    full_output_path = output_dir / 'bats_full.json'
    with open(full_output_path, 'w', encoding='utf-8') as f:
        json.dump(full_dataset, f, ensure_ascii=False, indent=2)
    print(f"\n✓ Saved full dataset: {full_output_path} ({len(full_dataset)} samples)")

    # Create sampled dataset
    sampled_dataset = create_sampled_dataset(bats_dir, samples_per_category=200)
    sampled_output_path = output_dir / 'bats_sampled.json'
    with open(sampled_output_path, 'w', encoding='utf-8') as f:
        json.dump(sampled_dataset, f, ensure_ascii=False, indent=2)
    print(f"✓ Saved sampled dataset: {sampled_output_path} ({len(sampled_dataset)} samples)")

    # Print sample
    print("\n" + "=" * 80)
    print("Sample analogies:")
    print("=" * 80)
    for i in range(min(3, len(sampled_dataset))):
        sample = sampled_dataset[i]
        print(f"\n{i+1}. Category: {sample['category']} ({sample['category_name']})")
        print(f"   Direction: {sample['direction']}")
        print(f"   {sample['word_a']} : {sample['word_b']} :: {sample['word_c']} : {sample['target_words']}")

    print("\n" + "=" * 80)
    print("Dataset creation completed!")
    print("=" * 80)


if __name__ == '__main__':
    main()
