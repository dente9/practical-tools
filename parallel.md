# ParallelProcessor: 一个轻量级、通用的多进程任务处理器

`ParallelProcessor` 是一个基于 PyTorch `DataLoader` 的、非常简洁但功能强大的多进程工具。它能让你轻松地将一个函数并行地应用到一系列任务上，特别适用于处理那些可以被分解为独立子任务的 **CPU 密集型**或 **I/O 密集型**工作，从而极大地提升处理速度。

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.8+-ee4c2c.svg)](https://pytorch.org/)
[![tqdm](https://img.shields.io/badge/tqdm-4.60+-green.svg)](https://github.com/tqdm/tqdm)

## 核心优势

* 🚀 **显著加速**：通过多进程并行处理，充分利用多核CPU，将数小时的任务缩短至数分钟。
* 🧩 **极致简单**：将复杂的多进程管理封装成一个简单的类。你只需要关心**做什么 (`process_function`)** 和**对什么做 (`tasks`)**。
* 📊 **漂亮的进度条**：与 `tqdm` 完美集成，自动为你的并行任务提供一个清晰的进度条，包括处理速度和预计剩余时间。
* 🛡️ **健壮可靠**：自动处理了在 Windows 和 Linux/macOS 上多进程的差异，并捕获单个任务的异常，防止因一个任务失败导致整个程序崩溃。
* 通用性强**：可用于任何“令人尴尬的并行”任务，如图像处理、文件转换、网络爬虫、数据清洗等。

## 安装依赖

在使用前，请确保你已经安装了必要的库。

```bash
pip install torch torchvision tqdm
```

## 使用教程

使用 `ParallelProcessor` 只需遵循简单的三步：

1. **准备任务列表**：创建一个 Python 列表，其中每一项都代表一个独立的任务。
2. **定义处理函数**：编写一个函数，它能接收任务列表中的一项作为参数，并完成具体的处理逻辑。
3. **实例化并运行**：创建 `ParallelProcessor` 实例，将任务列表和处理函数传入，然后调用 `.run()` 方法。

---

### 案例1：并行调整图片尺寸

假设你需要将一个文件夹内所有 `.jpg` 图片的分辨率调整为 `256x256` 并保存到另一个文件夹。

```python
# main_resize.py

import os
from pathlib import Path
from PIL import Image
from parallel_processor import ParallelProcessor # 导入我们的工具

# 1. 准备任务列表
def get_resize_tasks(source_dir, output_dir, size=(256, 256)):
    tasks = []
    source_path = Path(source_dir)
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
  
    for img_path in source_path.glob('*.jpg'):
        # 每个任务包含源路径、目标路径和尺寸信息
        tasks.append((img_path, output_path / img_path.name, size))
    return tasks

# 2. 定义处理函数
def resize_image_task(task_info):
    """处理单个图片调整任务。"""
    src_path, dst_path, size = task_info
    if not dst_path.exists():
        try:
            with Image.open(src_path) as img:
                img_resized = img.resize(size)
                img_resized.save(dst_path)
        except Exception as e:
            print(f"Failed to process {src_path}: {e}")

# 3. 实例化并运行
if __name__ == "__main__":
    # 配置
    SOURCE_FOLDER = './source_images'
    OUTPUT_FOLDER = './resized_images'
    NUM_WORKERS = 8 # 使用8个CPU核心

    # 准备工作
    Path(SOURCE_FOLDER).mkdir(exist_ok=True)
    for i in range(100): # 创建100个示例图片
        Image.new('RGB', (640, 480)).save(f"{SOURCE_FOLDER}/img_{i}.jpg")

    # 执行
    all_tasks = get_resize_tasks(SOURCE_FOLDER, OUTPUT_FOLDER)
  
    processor = ParallelProcessor(
        tasks=all_tasks,
        process_function=resize_image_task,
        num_workers=NUM_WORKERS
    )
  
    processor.run(description="Resizing Images")
```

### 案例2：并行执行耗时的数学计算

这个例子不涉及文件读写，可以用来测试纯 CPU 密集型任务的加速效果。

```python
# main_math.py

import math
from parallel_processor import ParallelProcessor

# 1. 准备任务列表
# 我们要对从1到200的每个数字执行一次复杂计算
math_tasks = list(range(1, 201))

# 2. 定义处理函数
def cpu_intensive_task(number):
    """一个模拟耗时计算的函数。"""
    result = 0.0
    for i in range(1, int(number * 10000)):
        result += math.sin(i) * math.cos(i)

# 3. 实例化并运行
if __name__ == "__main__":
    processor = ParallelProcessor(
        tasks=math_tasks,
        process_function=cpu_intensive_task,
        num_workers=8
    )
  
    processor.run(description="Performing Calculations")
```

## API 参考

### `ParallelProcessor(tasks, process_function, num_workers=4)`

* **`tasks`** (`list`):
  必需。一个包含所有待处理任务的列表。列表中的每一项都将被传递给 `process_function`。
* **`process_function`** (`callable`):
  必需。一个函数，它将被并行地应用到 `tasks` 列表的每一项上。这个函数应该接受一个参数，即 `tasks` 中的单个元素。
* **`num_workers`** (`int`, optional, default=`4`):
  要使用的并行工作进程数。为了获得最佳性能，建议将其设置为你机器的 CPU 核心数。

### `processor.run(description="Processing tasks...")`

启动并行处理。

* **`description`** (`str`, optional, default=`"Processing tasks..."`):
  显示在 `tqdm` 进度条上的描述文字。

---

## 如何贡献

欢迎提出 Issue 或 Pull Request 来改进 `ParallelProcessor`！

## 许可证

本项目采用 MIT 许可证。
