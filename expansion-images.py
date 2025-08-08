import os
import shutil
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from pathlib import Path

original_data_dir = "./autodl-tmp/data/train"
output_dir = "./autodl-tmp/data/train1"
target_count = 10000
num_workers = 12

aug_transform = transforms.Compose(
    [
        transforms.RandomCrop(size=(360, 240)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=30),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    ]
)


def count_class_images(root_dir, target_count=0):
    (
        print("数据扩充启用,指定类别数目:", target_count)
        if target_count != 0
        else print("Counting class images...")
    )

    need_generate_info = {}
    class_info = {}
    for class_name in os.listdir(root_dir):
        class_dir = os.path.join(root_dir, class_name)
        if os.path.isdir(class_dir):
            num_images = len(
                [f for f in os.listdir(class_dir) if f.endswith(("png", "jpg", "jpeg"))]
            )
            class_info[class_name] = num_images

            if target_count != 0 and num_images < target_count:
                need_generate_info[class_name] = target_count - num_images

    return class_info, need_generate_info


def prepare_directories():
    print("Copying original data...")
    for class_name in os.listdir(original_data_dir):
        src_dir = os.path.join(original_data_dir, class_name)
        if not os.path.isdir(src_dir):
            continue

        dst_dir = os.path.join(output_dir, class_name)
        os.makedirs(dst_dir, exist_ok=True)

        for img_file in os.listdir(src_dir):
            if img_file.lower().endswith(("png", "jpg", "jpeg")):
                src_path = os.path.join(src_dir, img_file)
                dst_path = os.path.join(dst_dir, img_file)
                if not os.path.exists(dst_path):
                    shutil.copy(src_path, dst_path)


class AugmentationDataset(Dataset):
    def __init__(self, class_info, transform):
        self.tasks = []
        self.transform = transform

        for class_name, needed in class_info.items():
            class_dir = os.path.join(output_dir, class_name)
            existing_files = [
                f for f in os.listdir(class_dir) if f.endswith(("png", "jpg", "jpeg"))
            ]
            num_existing = len(existing_files)

            # 计算每个原始图像需要增强的次数
            base_per_image = needed // num_existing
            remainder = needed % num_existing

            for idx, img_file in enumerate(existing_files):
                src_path = os.path.join(class_dir, img_file)
                base_name = Path(img_file).stem

                # 生成基础增强次数
                for i in range(base_per_image):
                    self.tasks.append(
                        (src_path, os.path.join(class_dir, f"{base_name}_aug_{i}.jpg"))
                    )

                # 处理余数
                if idx < remainder:
                    self.tasks.append(
                        (
                            src_path,
                            os.path.join(
                                class_dir, f"{base_name}_aug_{base_per_image}.jpg"
                            ),
                        )
                    )

    def __len__(self):
        return len(self.tasks)

    def __getitem__(self, idx):
        src_path, save_path = self.tasks[idx]

        if not os.path.exists(save_path):
            try:
                img = Image.open(src_path).convert("RGB")
                aug_img = self.transform(img)
                aug_img.save(save_path, quality=95)
            except Exception as e:
                print(f"Error processing {src_path}: {str(e)}")
        return None  # 无需返回值


def main():
    # 准备数据并获取需要增强的类别信息
    prepare_directories()

    print("Analyzing classes...")
    class_info, need_generate_info = count_class_images(output_dir, target_count)

    print("原始数据类统计信息：", class_info)
    print("需要扩充的数据类信息：", need_generate_info)

    if not need_generate_info:
        print("No classes need augmentation.")
        return

    # 创建数据集和数据加载器
    dataset = AugmentationDataset(need_generate_info, aug_transform)
    dataloader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=lambda x: x,
    )

    # 执行增强
    print(f"Generating augmented images with {num_workers} workers...")
    for _ in dataloader:
        pass  # 所有处理在__getitem__中完成

    print("Augmentation completed. Verification:")
    for class_name in need_generate_info:
        class_dir = os.path.join(output_dir, class_name)
        final_count = len(os.listdir(class_dir))
        print(f"{class_name}: {target_count-final_count} images")


if __name__ == "__main__":
    main()
