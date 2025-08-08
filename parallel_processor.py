# parallel_processor.py (修复版)

from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


# 【关键修复】定义一个顶级的、有名字的 collate 函数
def _collate_fn_identity(batch):
    """一个简单的 collate 函数，它什么也不做，直接返回批次。"""
    return batch


class ParallelProcessor:
    """
    一个通用的多进程任务处理器。
    在初始化时配置好所有任务，然后调用 .run() 执行。
    """

    class _TaskDataset(Dataset):
        def __init__(self, tasks, process_function):
            self.tasks = tasks
            self.process_function = process_function

        def __len__(self):
            return len(self.tasks)

        def __getitem__(self, idx):
            task_item = self.tasks[idx]
            try:
                self.process_function(task_item)
            except Exception as e:
                print(f"\nError processing task '{task_item}': {e}")
            return None

    def __init__(self, tasks, process_function, num_workers=4):
        if not isinstance(tasks, list):
            raise TypeError("tasks must be a list.")
        if not callable(process_function):
            raise TypeError("process_function must be a callable function.")
        if not isinstance(num_workers, int) or num_workers <= 0:
            raise ValueError("num_workers must be a positive integer.")

        self.tasks = tasks
        self.process_function = process_function
        self.num_workers = num_workers

        print(
            f"ParallelProcessor initialized for function '{process_function.__name__}' with {len(tasks)} tasks and {num_workers} workers."
        )

    def run(self, description="Processing tasks..."):
        if not self.tasks:
            print("Task list is empty. Nothing to process.")
            return

        dataset = self._TaskDataset(self.tasks, self.process_function)

        dataloader = DataLoader(
            dataset,
            num_workers=self.num_workers,
            batch_size=1,
            # 【关键修复】使用我们定义的顶级函数，而不是 lambda
            collate_fn=_collate_fn_identity,
        )

        for _ in tqdm(dataloader, desc=description):
            pass

        print(f"\nFinished processing {len(self.tasks)} tasks.")
