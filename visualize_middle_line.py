import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np

# 用户提供的3D坐标点数据
def get_points():
    return np.array([
        [9.767, -13.0, 0.3],
        [10.168, -5.529, 0.3],
        [12.902, -1.982, 0.3],
        [17.863, -2.548, 0.3],
        [17.832, -9.471, 0.3],
        [15.098, -13.018, 0.3]
    ])

def visualize_shape():
    # 获取点数据
    points = get_points()
    
    # 创建3D图形
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # 绘制点
    x = points[:, 0]
    y = points[:, 1]
    z = points[:, 2]
    ax.scatter(x, y, z, c='r', marker='o', s=100, label='顶点')
    
    # 连接点形成多边形（闭合形状）
    # 将最后一个点连接回第一个点以形成闭合形状
    closed_points = np.vstack((points, points[0]))
    ax.plot(closed_points[:, 0], closed_points[:, 1], closed_points[:, 2], 'b-', linewidth=2)
    
    # 添加点标签
    for i, (px, py, pz) in enumerate(points):
        ax.text(px, py, pz, f'点{i+1}', fontsize=9, ha='center')
    
    # 设置坐标轴标签
    ax.set_xlabel('X轴')
    ax.set_ylabel('Y轴')
    ax.set_zlabel('Z轴')
    
    # 设置标题
    ax.set_title('Middle_Line形状可视化')
    
    # 添加图例
    ax.legend()
    
    # 调整视角
    ax.view_init(elev=20, azim=45)
    
    # 显示图形
    plt.tight_layout()
    plt.show()
    
    # 分析形状特征
    analyze_shape(points)

def analyze_shape(points):
    """分析点组成的形状特征"""
    # 计算点之间的距离
    distances = []
    num_points = len(points)
    
    for i in range(num_points):
        j = (i + 1) % num_points
        dist = np.linalg.norm(points[i] - points[j])
        distances.append(dist)
    
    print("形状分析结果：")
    print(f"- 顶点数量: {num_points}")
    print(f"- 各边长度: {[round(d, 3) for d in distances]}")
    print(f"- Z轴高度: 所有点的Z坐标均为{points[0, 2]}，表示这是一个平面形状")
    print("- 形状类型: 这是一个六边形平面形状")

if __name__ == "__main__":
    visualize_shape()