import pandas as pd
from sklearn.preprocessing import LabelEncoder
import os


def encode_and_save_data(data, save_dir, cols_to_encode=None):
    """
    对数据集中的指定列进行 Label Encoding 编码，并保存处理后的数据和映射关系。

    参数：
    data (pd.DataFrame)：输入的数据集
    save_dir (str)：保存处理后数据和映射表的目录路径
    cols_to_encode (list, optional)：需要编码的列名列表。如果为 None 或空列表，则对所有 object 类型的列进行编码。

    返回：
    encoded_data (pd.DataFrame)：处理后的数值编码数据集
    mapping_dict (dict)：映射关系字典
    save_path (str)：保存处理后数据集的文件路径
    """
    # 创建保存目录（如果不存在）
    os.makedirs(save_dir, exist_ok=True)

    # 获取需要编码的列
    if cols_to_encode and len(cols_to_encode) > 0:
        # 使用指定的列进行编码
        object_cols = [col for col in cols_to_encode if col in data.columns]
    else:
        # 默认对所有 object 类型的列进行编码
        object_cols = data.select_dtypes(include="object").columns

    # 初始化映射关系字典
    mapping_dict = {}

    # 复制原始数据用于编码
    encoded_data = data.copy()

    # 对每个需要编码的列进行 Label Encoding
    for col in object_cols:
        # 拟合并转换列数据
        # 初始化 LabelEncoder
        label_encoder = LabelEncoder()
        encoded_data[col] = label_encoder.fit_transform(encoded_data[col])

        # 记录映射关系
        mapping_dict[col] = {
            label_encoder.classes_[i]: i for i in range(len(label_encoder.classes_))
        }

    # 创建映射表 DataFrame
    mapping_df = pd.DataFrame()

    # 确定映射表的最大行数
    max_rows = 0
    for col in object_cols:
        if len(mapping_dict[col]) > max_rows:
            max_rows = len(mapping_dict[col])

    # 对每个列进行处理
    for col in data.columns:
        if col in object_cols:
            # 对于每个映射关系，创建一个 Series 并设置索引
            formatted_mapping = [
                f"{key}-{value}" for key, value in mapping_dict[col].items()
            ]
            # 确保每个列的长度一致
            if len(formatted_mapping) < max_rows:
                formatted_mapping += [""] * (max_rows - len(formatted_mapping))
            mapping_df[col] = formatted_mapping
        else:
            # 对于非编码列，在映射表中显示 'pass'，只显示一次
            mapping_df[col] = ["pass"] + [""] * (max_rows - 1)

    # 生成保存路径
    save_filename = "encoded_data.xlsx"
    save_path = os.path.join(save_dir, save_filename)

    # 创建 ExcelWriter 对象
    with pd.ExcelWriter(save_path) as writer:
        # 将编码后的数据写入第一个工作表
        encoded_data.to_excel(writer, sheet_name="Encoded Data", index=False)
        # 将映射表写入第二个工作表
        mapping_df.to_excel(writer, sheet_name="Mapping Table", index=False)

    return encoded_data, mapping_dict, save_path


# 示例用法
if __name__ == "__main__":
    # 示例数据
    data = pd.DataFrame(
        {
            "Name": ["Alice", "Bob", "Charlie"],
            "Age": [25, 30, 35],
            "City": ["New York", "Los Angeles", "Chicago"],
        }
    )

    # 指定保存目录
    save_dir = "./save_excel"

    # 调用函数
    encoded_data, mapping_dict, save_path = encode_and_save_data(data, save_dir)

    # 打印结果
    print("处理后的数据:")
    print(encoded_data)
    print("\n映射关系:")
    print(mapping_dict)
    print("\n保存路径:", save_path)
