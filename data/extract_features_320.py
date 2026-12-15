import os
import sys
import pandas as pd
import torch
import esm


def create_dir_if_not_exist(dir_path):
    """创建文件夹（如果不存在）"""
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)


def extract_esm_features(csv_path, save_dir, model, alphabet, device, repr_layer=6):
    """
    从CSV文件中提取序列特征并保存为.pt文件。

    CSV文件必须包含两列：'uniprot_id' 和 'sequence'。

    :param csv_path: 输入CSV文件路径
    :param save_dir: 特征保存文件夹
    :param model: ESM模型
    :param alphabet: ESM对应的字母表
    :param device: 计算设备（cpu/gpu）
    :param repr_layer: 提取特征的层索引（esm2_t6_8M_UR50D 为6）
    """
    df = pd.read_csv(csv_path)
    create_dir_if_not_exist(save_dir)

    # batch_converter 只需创建一次
    batch_converter = alphabet.get_batch_converter()

    with torch.no_grad():
        for idx, row in df.iterrows():
            uniprot_id = row["uniprot_id"]
            sequence = row["sequence"]

            save_path = os.path.join(save_dir, f"{uniprot_id}.pt")
            if os.path.exists(save_path):
                print(f"Skipping {uniprot_id}: feature already exists")
                continue

            if pd.isna(sequence) or len(sequence) < 1:
                print(f"Warning: invalid sequence for {uniprot_id}, skipping")
                continue

            batch_data = [(str(uniprot_id), sequence)]
            batch_labels, batch_strs, batch_tokens = batch_converter(batch_data)
            batch_tokens = batch_tokens.to(device)

            outputs = model(batch_tokens, repr_layers=[repr_layer], return_contacts=False)
            token_embeddings = outputs["representations"][repr_layer]
            # 去掉<cls>和<eos>，只保留序列本身的特征
            sequence_embeddings = token_embeddings[0, 1:-1, :]

            torch.save(sequence_embeddings.cpu(), save_path)
            print(f"Saved features for {uniprot_id} to {save_path}")


def parse_task_and_split(csv_filename):
    """
    从CSV文件名解析任务名和数据集划分。

    支持格式：
        train_pH.csv    -> ("pH", "train")
        test_Tm.csv     -> ("Tm", "test")
        train_Topt.csv  -> ("Topt", "train")
        test_Topt.csv   -> ("Topt", "test")

    :param csv_filename: CSV文件名（可含路径）
    :return: (task, split)，解析失败返回 (None, None)
    """
    base = os.path.basename(csv_filename)
    name, _ = os.path.splitext(base)

    if "_" not in name:
        return None, None

    split, task = name.split("_", 1)

    if split not in ("train", "test"):
        return None, None

    return task, split


if __name__ == "__main__":
    # 全局配置
    REPR_LAYER = 6
    PROCESSED_DIR = os.path.join("data", "processed")
    MODEL_NAME = "esm2_t6_8M_UR50D"
    MODEL_PATH = r"D:\AWP-Fusion_Project\data\weights\esm2_t6_8M_UR50D.pt"
    # 检查命令行参数
    if len(sys.argv) < 2:
        print("Usage: python extract_features.py <csv_file> [<csv_file> ...]")
        print("Example:")
        print("  python extract_features.py test_pH.csv")
        print("  python extract_features.py train_Topt.csv test_Topt.csv")
        sys.exit(1)

    csv_files = sys.argv[1:]

    # 解析文件名并确定输出目录
    jobs = []
    for csv_file in csv_files:
        task, split = parse_task_and_split(csv_file)

        if task is None:
            print(f"Error: cannot parse task and split from '{csv_file}'.")
            print("Use naming convention train_<task>.csv or test_<task>.csv.")
            sys.exit(1)

        if not os.path.exists(csv_file):
            print(f"Error: file not found: {csv_file}")
            sys.exit(1)

        save_dir = os.path.join(PROCESSED_DIR, f"{task}_sequence_{split}_feat")
        jobs.append((csv_file, save_dir, task, split))

    # 加载轻量版ESM模型（6层）
    print(f"Loading model: {MODEL_NAME}")
    model, alphabet = esm.pretrained.load_model_and_alphabet(MODEL_PATH)
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"Using device: {device}")

    # 逐个处理CSV文件
    for csv_file, save_dir, task, split in jobs:
        print(f"\n{'=' * 50}")
        print(f"Processing: {csv_file}")
        print(f"Task: {task} | Split: {split}")
        print(f"Output directory: {save_dir}")
        print(f"{'=' * 50}")

        extract_esm_features(
            csv_file, save_dir,
            model, alphabet, device, REPR_LAYER
        )

    print("\nAll done!")