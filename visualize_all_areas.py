import yaml
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np

# 从YAML数据加载信息
yaml_data = """
%YAML 1.0
---
Middle_Line:
        [
                { x: 9.767, y: -13.0, z: 0.3 },
                { x: 10.168, y: -5.529, z: 0.3 },
                { x: 12.902, y: -1.982, z: 0.3 },
                { x: 17.863, y: -2.548, z: 0.3 },
                { x: 17.832, y: -9.471, z: 0.3 },
                { x: 15.098, y: -13.018, z: 0.3 }
        ]
Left_Road:
        [

                { x: 20.35, y: -2.9, z: 0.3 },
                { x: 20.95, y: -3.33, z: 0.2 },
                { x: 24.32, y: -3.33, z: 0.2 },
                { x: 24.32, y: 0, z: 0.3 },
                { x: 13.6, y: 0, z: 0.3 },
                { x: 13.6, y: -1.8, z: 0.2 }
        ]
Right_Road:
        [
                { x: 25.04, y: -15, z: 1 },
                { x: 25.04, y: -12.5, z: 1 },
                { x: 25.04, y: -12.5, z: 0.3 },
                { x: 18.572, y: -12.5, z: 0.3 },
                { x: 17.402, y: -13.84, z: 0.3 },
                { x: 14.44, y: -13.84, z: 0.3 },
                { x: 13.82, y: -13.14, z: 0.3 },
                { x: 7.683, y: -13, z: 0.3 },
                { x: 10.0, y: -15, z: 0.3 },
                { x: 10.0, y: -15, z: 1 }
        ]
Enemy_Buff:
        [
                { x: 22.08, y: -10.932, z: 0.7 },
                { x: 22.08, y: -10.932, z: 1.4 },
                { x: 23.08, y: -12.3, z: 1.4 },
                { x: 23.08, y: -12.3, z: 0.6 },
                { x: 19.602, y: -12.3, z: 0.6 },
                { x: 18.99, y: -10.932, z: 0.7 }
        ]
Self_Fortress:
        [
                { x: 6.15443, y: -8.272, z: 0.0 },
                { x: 7.046, y: -8.272, z: 0.0 },
                { x: 7.491, y: -7.5, z: 0.0 },
                { x: 7.046, y: -6.728, z: 0.0 },
                { x: 6.15443, y: -6.728, z: 0.0 },
                { x: 5.7089, y: -7.5, z: 0.0 }
        ]
Enemy_Fortress:
        [
                { x: 21.965, y : -6.522, z : 0.15 },
                { x: 20.835, y : -6.522, z : 0.0 },
                { x: 20.271, y : -7.5, z : 0.0 },
                { x: 20.835, y : -8.478,  z : 0.0 },
                { x: 21.965, y : -8.478, z : 0.15 },
                { x: 22.529, y : -7.5, z : 0.2 }
        ]
"""

# 解析YAML数据
data = yaml.safe_load(yaml_data)

# 设置中文字体支持
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC", "Arial"]

# 创建图形和轴
fig, ax = plt.subplots(figsize=(12, 10))

# 定义不同形状的颜色和标签
shapes_info = {
    'Middle_Line': {'color': 'blue', 'label': 'Middle Line'},
    'Left_Road': {'color': 'green', 'label': 'Left Road'},
    'Right_Road': {'color': 'red', 'label': 'Right Road'},
    'Enemy_Buff': {'color': 'purple', 'label': 'Enemy Buff'},
    'Self_Fortress': {'color': 'orange', 'label': 'Self Fortress'},
    'Enemy_Fortress': {'color': 'brown', 'label': 'Enemy Fortress'}
}

# 绘制每个形状
for shape_name, shape_data in data.items():
    # 提取x和y坐标
    points = [(point['x'], point['y']) for point in shape_data]
    
    # 如果是闭合形状（堡垒和 buff），确保起点和终点相同
    if shape_name in ['Self_Fortress', 'Enemy_Fortress', 'Enemy_Buff']:
        if points[0] != points[-1]:
            points.append(points[0])  # 闭合多边形
    
    # 创建多边形并添加到图中
    polygon = Polygon(points, edgecolor=shapes_info[shape_name]['color'], 
                     facecolor='none', linewidth=2, 
                     label=shapes_info[shape_name]['label'])
    ax.add_patch(polygon)
    
    # 计算形状中心位置用于放置标签
    xs, ys = zip(*points)
    center_x = sum(xs) / len(xs)
    center_y = sum(ys) / len(ys)
    
    # 添加标签
    ax.text(center_x, center_y, shapes_info[shape_name]['label'], 
            fontsize=9, ha='center', bbox=dict(facecolor='white', alpha=0.7))

# 设置坐标轴范围，使所有形状都可见
all_points = []
for shape_data in data.values():
    all_points.extend([(p['x'], p['y']) for p in shape_data])

xs, ys = zip(*all_points)
ax.set_xlim(min(xs) - 2, max(xs) + 2)
ax.set_ylim(min(ys) - 2, max(ys) + 2)

# 设置图表标题和标签
ax.set_title('RM2025 Points Visualization')
ax.set_xlabel('X Coordinate')
ax.set_ylabel('Y Coordinate')

# 添加网格和图例
ax.grid(True, linestyle='--', alpha=0.7)
ax.legend(loc='best')

# 显示图形
plt.axis('equal')  # 等比例显示
plt.tight_layout()
plt.show()