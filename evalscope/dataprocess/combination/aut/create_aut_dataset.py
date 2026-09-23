#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
创建 AUT (Alternative Uses Test) 数据集的 JSON 文件
从 Cambridge-AUT-dataset 中提取数据并转换为 EvalScope 格式
"""

import os
import json
import glob
import pandas as pd
from pathlib import Path
from collections import defaultdict

# 设置路径
BASE_DIR = Path(__file__).parent / "Cambridge-AUT-dataset"
AUT_DATA_DIR = BASE_DIR / "AUT-data"
STUDY_DATA_DIR = BASE_DIR / "Data" / "Study 1"
# 输出到 Cambridge-AUT-dataset 目录
OUTPUT_DIR = BASE_DIR
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def read_english_csv_files():
    """读取所有英文CSV文件，提取物品列表"""
    print("正在读取英文CSV文件...")
    english_files = sorted(glob.glob(str(AUT_DATA_DIR / "english*.csv")))
    print(f"找到 {len(english_files)} 个英文文件")
    
    all_items = set()
    all_data = []
    
    for file_path in english_files:
        try:
            # 尝试不同的编码
            for encoding in ['utf-8', 'latin-1', 'iso-8859-1', 'cp1252']:
                try:
                    df = pd.read_csv(file_path, encoding=encoding)
                    break
                except UnicodeDecodeError:
                    continue
            else:
                print(f"警告: 无法读取 {file_path}，跳过")
                continue
            
            # 提取物品
            if 'prompt' in df.columns:
                items = df['prompt'].dropna().unique()
                items = [str(item).strip() for item in items if item and str(item).strip()]
                all_items.update(items)
                print(f"  {os.path.basename(file_path)}: {len(items)} 个物品")
                
                # 保存数据用于后续处理
                all_data.append(df)
        except Exception as e:
            print(f"错误: 读取 {file_path} 时出错: {e}")
            continue
    
    # 过滤并排序物品
    valid_items = [item for item in all_items if item and isinstance(item, str)]
    valid_items = sorted(valid_items)
    print(f"\n总共找到 {len(valid_items)} 个唯一物品: {valid_items}")
    return valid_items, all_data


def read_all_study_data():
    """读取所有 Study 目录下以 data_long.xlsx 结尾的文件"""
    print("\n正在读取所有 Study 数据文件...")
    study_data_dir = BASE_DIR / "Data"
    
    # 查找所有 data_long.xlsx 文件（排除临时文件）
    data_files = []
    for root, dirs, files in os.walk(study_data_dir):
        for file in files:
            if file.endswith('data_long.xlsx') and not file.startswith('~$'):
                data_files.append(os.path.join(root, file))
    
    print(f"找到 {len(data_files)} 个 data_long.xlsx 文件")
    
    all_dataframes = []
    for file_path in sorted(data_files):
        try:
            df = pd.read_excel(file_path)
            print(f"\n  {os.path.relpath(file_path, BASE_DIR)}:")
            print(f"    行数: {len(df)}")
            print(f"    列名: {df.columns.tolist()}")
            
            if 'item' in df.columns:
                unique_items = df['item'].dropna().unique()
                print(f"    物品: {sorted([str(i) for i in unique_items if i])}")
            
            # 添加文件路径信息用于调试
            df['_source_file'] = os.path.relpath(file_path, BASE_DIR)
            all_dataframes.append(df)
        except Exception as e:
            print(f"    错误: 读取文件时出错: {e}")
            continue
    
    if all_dataframes:
        combined_df = pd.concat(all_dataframes, ignore_index=True)
        print(f"\n合并后总记录数: {len(combined_df)}")
        return combined_df
    else:
        return None


def read_bowl_paperclip_data():
    """读取 bowl-paperclip 目录下的 Excel 文件"""
    print("\n正在读取 bowl-paperclip 数据...")
    bowl_paperclip_dir = BASE_DIR / "bowl-paperclip"
    
    all_dataframes = []
    
    # 处理 bowl AUT dataset.xlsx
    bowl_file = bowl_paperclip_dir / "bowl AUT dataset.xlsx"
    if bowl_file.exists():
        try:
            df = pd.read_excel(bowl_file)
            print(f"  {bowl_file.name}: {len(df)} 条记录")
            
            # 添加物品列（从文件名提取）
            df['item'] = 'bowl'
            # 标准化列名：Responses -> response
            if 'Responses' in df.columns:
                df['response'] = df['Responses']
            
            # 标准化评分者列名（rater1, rater2, rater3 已存在）
            df['_source_file'] = str(bowl_file.name)
            all_dataframes.append(df)
        except Exception as e:
            print(f"    错误: 读取 bowl 文件时出错: {e}")
    
    # 处理 paperclip AUT dataset.xlsx
    paperclip_file = bowl_paperclip_dir / "paperclip AUT dataset.xlsx"
    if paperclip_file.exists():
        try:
            df = pd.read_excel(paperclip_file)
            print(f"  {paperclip_file.name}: {len(df)} 条记录")
            
            # 添加物品列（从文件名提取）
            df['item'] = 'paperclip'
            # 标准化列名：Responses -> response
            if 'Responses' in df.columns:
                df['response'] = df['Responses']
            
            df['_source_file'] = str(paperclip_file.name)
            all_dataframes.append(df)
        except Exception as e:
            print(f"    错误: 读取 paperclip 文件时出错: {e}")
    
    if all_dataframes:
        combined_df = pd.concat(all_dataframes, ignore_index=True)
        print(f"合并后总记录数: {len(combined_df)}")
        return combined_df
    else:
        return None


def create_qa_dataset(items):
    """创建 QA 格式的数据集（用于评测）"""
    print("\n正在创建 QA 数据集...")
    qa_data = []
    
    for item in items:
        # 添加输出格式要求，方便解析
        query = f"""What are some creative uses for a {item}?
List as many creative and alternative uses as you can think of for a {item}. Each use should be a brief phrase or sentence."""
        
        qa_data.append({
            "query": query,
            "item": item,
            "category": "AUT"
        })
    
    output_file = OUTPUT_DIR / "aut.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(qa_data, f, ensure_ascii=False, indent=2)
    
    print(f"已创建 QA 数据集: {output_file} ({len(qa_data)} 条记录)")
    return output_file


def create_complete_dataset(study_df, bowl_paperclip_df, csv_data_list):
    """创建包含所有物品、答案和分数的完整数据集（不去重）"""
    print("\n正在创建完整数据集...")
    
    # 组织数据：物品 -> 答案列表（不去重，保留所有数据）
    item_responses = defaultdict(list)
    
    # 从所有 Study Excel 文件提取数据
    if study_df is not None:
        print("从所有 Study Excel 文件提取数据...")
        for _, row in study_df.iterrows():
            item = row.get('item', '')
            response = row.get('response', '')
            
            if pd.isna(item) or pd.isna(response) or not item or not response:
                continue
            
            item = str(item).strip()
            response = str(response).strip()
            
            # 提取所有分数
            response_data = {
                "response": response,
                "scores": {}
            }
            
            # 评分者分数（可能有 rater1-4 或只有 rater1-3）
            for rater in ['rater1', 'rater2', 'rater3', 'rater4']:
                if rater in row and not pd.isna(row[rater]):
                    response_data["scores"][rater] = float(row[rater])
            
            # Study 3 的特殊列名：br_rater1, br_rater2, br_rater3, br_mean
            for rater in ['br_rater1', 'br_rater2', 'br_rater3']:
                if rater in row and not pd.isna(row[rater]):
                    response_data["scores"][rater] = float(row[rater])
            if 'br_mean' in row and not pd.isna(row['br_mean']):
                response_data["scores"]["br_mean"] = float(row['br_mean'])
            
            # Study 4 的特殊列名：creativity, novelty, appropriateness
            for score_name in ['creativity', 'novelty', 'appropriateness']:
                if score_name in row and not pd.isna(row[score_name]):
                    response_data["scores"][score_name] = float(row[score_name])
            
            # 语义相似度分数（可能有不同的列名格式）
            semantic_scores = [
                'cbowu_m', 'cbows_m', 'cboww_m', 'tasa_m', 'glov_m',
                'cbowu_a', 'cbows_a', 'cboww_a', 'tasa_a', 'glov_a',
                'cbowu', 'cbows', 'cboww', 'tasa', 'glov',  # 有些文件可能没有 _m 或 _a 后缀
                'semdis_factor'  # Study 4 的特殊列
            ]
            
            for score_name in semantic_scores:
                if score_name in row and not pd.isna(row[score_name]):
                    response_data["scores"][score_name] = float(row[score_name])
            
            # 如果有 average 列，也保存
            if 'average' in row and not pd.isna(row['average']):
                response_data["scores"]["average"] = float(row['average'])
            
            # 如果有 self 列（Study 2），也保存
            if 'self' in row and not pd.isna(row['self']):
                response_data["scores"]["self"] = float(row['self'])
            
            # 如果有 time 列（Study 3），也保存
            if 'time' in row and not pd.isna(row['time']):
                response_data["scores"]["time"] = float(row['time'])
            
            # 计算平均评分
            rater_scores = [response_data["scores"].get(f"rater{i}", None) 
                          for i in range(1, 5)]
            rater_scores = [s for s in rater_scores if s is not None]
            if rater_scores:
                response_data["scores"]["avg_rater"] = sum(rater_scores) / len(rater_scores)
            
            # 添加来源文件信息（如果有）
            if '_source_file' in row:
                response_data["source_file"] = str(row['_source_file'])
            
            # 不去重，直接添加
            item_responses[item].append(response_data)
    
    # 从 bowl-paperclip 文件提取数据
    if bowl_paperclip_df is not None:
        print("从 bowl-paperclip 文件提取数据...")
        for _, row in bowl_paperclip_df.iterrows():
            item = row.get('item', '')
            response = row.get('response', '')
            
            if pd.isna(item) or pd.isna(response) or not item or not response:
                continue
            
            item = str(item).strip()
            response = str(response).strip()
            
            response_data = {
                "response": response,
                "scores": {}
            }
            
            # 评分者分数（bowl-paperclip 只有 rater1-3）
            for rater in ['rater1', 'rater2', 'rater3']:
                if rater in row and not pd.isna(row[rater]):
                    response_data["scores"][rater] = float(row[rater])
            
            # 如果有 average 列
            if 'average' in row and not pd.isna(row['average']):
                response_data["scores"]["average"] = float(row['average'])
            
            # 计算平均评分
            rater_scores = [response_data["scores"].get(f"rater{i}", None) 
                          for i in range(1, 4)]
            rater_scores = [s for s in rater_scores if s is not None]
            if rater_scores:
                response_data["scores"]["avg_rater"] = sum(rater_scores) / len(rater_scores)
            
            # 添加来源文件信息
            if '_source_file' in row:
                response_data["source_file"] = str(row['_source_file'])
            
            # 不去重，直接添加
            item_responses[item].append(response_data)
    
    # 从 CSV 文件提取数据
    print("从 CSV 文件提取数据...")
    for df in csv_data_list:
        if df is None or df.empty:
            continue
        
        for _, row in df.iterrows():
            item = row.get('prompt', '')
            response = row.get('response', '')
            
            if pd.isna(item) or pd.isna(response) or not item or not response:
                continue
            
            item = str(item).strip()
            response = str(response).strip()
            
            response_data = {
                "response": response,
                "scores": {}
            }
            
            # 提取评分者分数
            for rater in ['rater1', 'rater2', 'rater3', 'rater4']:
                if rater in row and not pd.isna(row[rater]):
                    response_data["scores"][rater] = float(row[rater])
            
            # 计算平均评分
            rater_scores = [response_data["scores"].get(f"rater{i}", None) 
                          for i in range(1, 5)]
            rater_scores = [s for s in rater_scores if s is not None]
            if rater_scores:
                response_data["scores"]["avg_rater"] = sum(rater_scores) / len(rater_scores)
            
            # 不去重，直接添加
            item_responses[item].append(response_data)
    
    # 构建完整数据集结构
    complete_data = []
    for item in sorted(item_responses.keys()):
        item_data = {
            "item": item,
            "num_responses": len(item_responses[item]),
            "responses": item_responses[item]
        }
        complete_data.append(item_data)
    
    output_file = OUTPUT_DIR / "aut_complete.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(complete_data, f, ensure_ascii=False, indent=2)
    
    print(f"已创建完整数据集: {output_file}")
    print(f"  包含 {len(complete_data)} 个物品")
    print(f"  总共 {sum(len(item['responses']) for item in complete_data)} 个答案")
    
    return output_file


def main():
    """主函数"""
    print("=" * 60)
    print("AUT 数据集创建脚本")
    print("=" * 60)
    
    # 1. 读取英文CSV文件
    items, csv_data_list = read_english_csv_files()
    
    # 2. 读取所有 Study 数据
    study_df = read_all_study_data()
    
    # 3. 读取 bowl-paperclip 数据
    bowl_paperclip_df = read_bowl_paperclip_data()
    
    # 4. 更新物品列表（从所有数据源收集）
    all_items_set = set(items)
    if study_df is not None and 'item' in study_df.columns:
        study_items = study_df['item'].dropna().unique()
        all_items_set.update([str(i).strip() for i in study_items if i])
    if bowl_paperclip_df is not None and 'item' in bowl_paperclip_df.columns:
        bp_items = bowl_paperclip_df['item'].dropna().unique()
        all_items_set.update([str(i).strip() for i in bp_items if i])
    
    all_items = sorted([item for item in all_items_set if item])
    print(f"\n所有数据源合并后的物品列表: {all_items}")
    
    # 5. 创建 QA 数据集
    qa_file = create_qa_dataset(all_items)
    
    # 6. 创建完整数据集
    complete_file = create_complete_dataset(study_df, bowl_paperclip_df, csv_data_list)
    
    print("\n" + "=" * 60)
    print("完成！")
    print("=" * 60)
    print(f"QA 数据集: {qa_file}")
    print(f"完整数据集: {complete_file}")


if __name__ == "__main__":
    main()

