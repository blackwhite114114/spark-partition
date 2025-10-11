import numpy as np

def build_similarity_from_values_with_explanation(values: np.ndarray) -> np.ndarray:
    """
    基于数值构建相似性矩阵，并添加详细解释
    """
    print(f"输入值: {values}")
    
    N = values.shape[0]
    v_min = np.min(values)
    v_max = np.max(values)
    
    print(f"最小值: {v_min}")
    print(f"最大值: {v_max}")
    
    # 关键代码：处理分母为零的情况
    denom = v_max - v_min if (v_max - v_min) != 0 else 1.0
    
    print(f"分母 (v_max - v_min): {v_max - v_min}")
    print(f"实际使用的分母: {denom}")
    
    # 归一化
    v = (values - v_min) / denom
    print(f"归一化后的值: {v}")
    
    return v

# 示例1：正常情况（所有值不相等）
print("=== 示例1：正常情况 ===")
values1 = np.array([10, 20, 30, 40])
build_similarity_from_values_with_explanation(values1)

print("\n=== 示例2：所有值相等 ===")
# 示例2：边界情况（所有值相等）
values2 = np.array([5, 5, 5, 5])
build_similarity_from_values_with_explanation(values2)

print("\n=== 示例3：只有单个值 ===")
# 示例3：只有一个值
values3 = np.array([42])
build_similarity_from_values_with_explanation(values3)