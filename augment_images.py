# augment_images.py (最终专业版)

import os
import shutil
from pathlib import Path
from PIL import Image, UnidentifiedImageError
from torchvision import transforms
from tqdm import tqdm

# 从我们的通用模块中导入核心工具
from parallel_processor import ParallelProcessor

# ==============================================================================
# --- 1. 用户配置区 ---
# ==============================================================================
SOURCE_DIR = "./test_output1/dry_asphalt_severe"
OUTPUT_DIR = "./test_output3"
TARGET_COUNT = 100000
NUM_WORKERS = 12

AUG_TRANSFORM = transforms.Compose(
    [
        transforms.RandomResizedCrop(size=(224, 224), scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    ]
)

# ==============================================================================
# --- 2. 任务准备与定义区 (包含所有优化) ---
# ==============================================================================


def copy_with_progress(src, dst, *, follow_symlinks=True):
    """一个 shutil.copy2 的包装函数，用于在 copytree 中更新 tqdm 进度条。"""
    if os.path.isdir(dst):
        dst = os.path.join(dst, os.path.basename(src))
    shutil.copy2(src, dst, follow_symlinks=follow_symlinks)
    # 访问全局进度条变量并更新
    if "pbar" in globals():
        globals()["pbar"].update(1)
    return dst


def prepare_and_plan_tasks(source_dir, output_dir, target_count):
    """
    一个统一的函数，负责：
    1. 带有进度条地复制整个目录树。
    2. 在输出目录中分析需求并制定计划。
    """
    source_path = Path(source_dir)
    output_path = Path(output_dir)

    # --- 步骤 1: 带有进度条地复制整个目录树 ---
    if not source_path.is_dir():
        raise FileNotFoundError(f"源目录不存在: {source_dir}")

    print(
        f"Step 1: Preparing to copy directory tree from '{source_dir}' to '{output_dir}'..."
    )

    # a. 预先计算总文件数，以便tqdm显示总数
    total_files = sum(len(files) for _, _, files in os.walk(source_path))

    # b. 使用全局进度条和自定义的copy函数
    global pbar
    with tqdm(total=total_files, desc="Copying files") as pbar:
        # copytree 使用我们自定义的 copy_with_progress 函数
        shutil.copytree(
            source_path,
            output_path,
            copy_function=copy_with_progress,
            dirs_exist_ok=True,
        )
    del globals()["pbar"]  # 清理全局变量

    print("Copying complete.")

    # --- 步骤 2: 在输出目录中分析和计划 ---
    print(f"\nStep 2: Analyzing data in '{output_dir}' and planning augmentation...")
    augmentation_tasks = []

    # 预计算要分析的目录总数
    total_dirs_to_analyze = sum(1 for _ in os.walk(output_path))

    with tqdm(
        total=total_dirs_to_analyze, desc="Analyzing directories"
    ) as pbar_analyze:
        for dirpath, _, filenames in os.walk(output_path):
            pbar_analyze.update(1)
            current_dir = Path(dirpath)

            image_files = [
                current_dir / f
                for f in filenames
                if f.lower().endswith((".png", ".jpg", "jpeg"))
            ]

            if image_files:
                current_count = len(image_files)
                needed = target_count - current_count

                if needed > 0:
                    class_name_for_log = current_dir.relative_to(output_path)
                    print(
                        f"- Class (dir) '{class_name_for_log}': Found {current_count}, needs {needed} more images."
                    )

                    base_per_image = needed // current_count
                    remainder = needed % current_count

                    for idx, src_path in enumerate(image_files):
                        base_name = src_path.stem
                        save_dir = src_path.parent

                        # 【关键优化】为生成的图片添加清晰的 _aug_ 标识
                        for i in range(1, base_per_image + 1):
                            # 文件名从 _aug_1 开始
                            augmentation_tasks.append(
                                (src_path, save_dir / f"{base_name}_aug_{i}.jpg")
                            )
                        if idx < remainder:
                            augmentation_tasks.append(
                                (
                                    src_path,
                                    save_dir
                                    / f"{base_name}_aug_{base_per_image + 1}.jpg",
                                )
                            )

    return augmentation_tasks


def process_single_augmentation_task(task_info):
    """并行计算的执行单元，保持不变。"""
    source_path, save_path = task_info
    if not save_path.exists():
        try:
            with Image.open(source_path) as img:
                img = img.convert("RGB")
                aug_img = AUG_TRANSFORM(img)
                aug_img.save(save_path, quality=95)
        except (IOError, UnidentifiedImageError) as e:
            print(f"\nSkipping corrupted file '{source_path}': {e}")


# ==============================================================================
# --- 3. 主执行流程 ---
# ==============================================================================
if __name__ == "__main__":
    print("=" * 60 + "\nStarting Image Augmentation with All Features\n" + "=" * 60)
    try:
        all_tasks = prepare_and_plan_tasks(SOURCE_DIR, OUTPUT_DIR, TARGET_COUNT)

        if not all_tasks:
            print("\nNo augmentation needed or no source images found.")
        else:
            print(
                f"\nStep 3: Starting parallel processing for {len(all_tasks)} tasks..."
            )
            processor = ParallelProcessor(
                tasks=all_tasks,
                process_function=process_single_augmentation_task,
                num_workers=NUM_WORKERS,
            )
            processor.run(description="Augmenting Images")

    except Exception as e:
        print(f"\nAn error occurred during the process: {e}")

    print("\nProcess finished.")
