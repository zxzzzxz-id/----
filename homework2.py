#!/usr/bin/env python
# coding: utf-8

import numpy as np
import matplotlib.pyplot as plt
import csv

# --- 中文字体设置 ---
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ==========================================
# 1. 高级空心矢量字库 (统一从左上角进，右上角出)
# 保证字与字之间的连笔在顶部形成完美的直线
# ==========================================
char_strokes = {
    '2': [[(0, 2), (1, 2), (1, 0.8), (0.2, 0.8), (0.2, 0.2), (1, 0.2), (1, 0), 
           (0, 0), (0, 1), (0.8, 1), (0.8, 1.8), (0, 1.8), (0, 2), (1, 2)]],
           
    '0': [[(0, 2), (1, 2), (1, 0), (0, 0), (0, 1.8), (0.8, 1.8), (0.8, 0.2), 
           (0.2, 0.2), (0.2, 1.8), (0, 1.8), (0, 2), (1, 2)]],
           
    '7': [[(0, 2), (1, 2), (0.6, 0), (0.4, 0), (0.8, 1.8), (0, 1.8), (0, 2), (1, 2)]],
    
    'Z': [[(0, 2), (1, 2), (1, 1.8), (0.3, 0.2), (1, 0.2), (1, 0), 
           (0, 0), (0, 0.2), (0.7, 1.8), (0, 1.8), (0, 2), (1, 2)]],
           
    'X': [[(0, 2), (0.25, 2), (0.5, 1.2), (0.75, 2), (1, 2), (0.6, 1), 
           (1, 0), (0.75, 0), (0.5, 0.8), (0.25, 0), (0, 0), (0.4, 1), 
           (0, 2), (0.25, 2), (0.5, 1.2), (0.75, 2), (1, 2)]] 
}
text = "2027ZXZ"

# ==========================================
# 2. 空间布局与全局参数
# ==========================================
FAST_STEP_SIZE = 8.0   # 极速版大步长，让机器人的动作干脆利落

Robot_X_Plane = 450.0  # 绝对书写平面
start_y = -120.0       # 为左侧的立方体留出充足空间
start_z = 150.0        # 字体的底边高度
scale_w = 40.0         # 字体宽度
scale_h = 40.0         # 字体高度
char_spacing = 20.0    # 字符间距

a_angle, b_angle, c_angle = 180.0, 0.0, 180.0
coords = []

def interpolate(p1, p2, step=FAST_STEP_SIZE):
    """直线插值器"""
    dist = np.linalg.norm(np.array(p1) - np.array(p2))
    num_points = max(int(dist / step), 2)
    for alpha in np.linspace(0, 1, num_points):
        x = p1[0] * (1 - alpha) + p2[0] * alpha
        y = p1[1] * (1 - alpha) + p2[1] * alpha
        z = p1[2] * (1 - alpha) + p2[2] * alpha
        coords.append([round(x, 4), round(y, 4), round(z, 4), a_angle, b_angle, c_angle])

# ==========================================
# 3. 第一阶段：绘制 3D 立方体
# ==========================================
print("正在生成 3D 立方体轨迹...")
cube_size = 50.0
cx, cy, cz = Robot_X_Plane, -200.0, 150.0 

p0 = [cx, cy, cz]                             # 前左下
p1 = [cx, cy + cube_size, cz]                 # 前右下
p2 = [cx, cy + cube_size, cz + cube_size]     # 前右上
p3 = [cx, cy, cz + cube_size]                 # 前左上
p4 = [cx + cube_size, cy, cz]                 # 后左下
p5 = [cx + cube_size, cy + cube_size, cz]     # 后右下
p6 = [cx + cube_size, cy + cube_size, cz + cube_size] # 后右上
p7 = [cx + cube_size, cy, cz + cube_size]     # 后左上

# 一笔画完 12 条棱，最后停在 p3(前左上)，以便和字体的左上角连笔！
cube_path = [
    p0, p1, p2, p3, p0,  # 前脸
    p4, p5, p6, p7, p4,  # 后脸
    p5, p1,              # 右下棱
    p2, p6,              # 右上棱
    p7, p3               # 左上棱 (巧妙收尾)
]

for i in range(len(cube_path) - 1):
    interpolate(cube_path[i], cube_path[i+1])

# ==========================================
# 4. 第二阶段：平滑过渡并书写空心 2027ZXZ
# ==========================================
print("正在生成 '2027ZXZ' .")
current_y_offset = 0.0
last_p = cube_path[-1] # 从立方体的前左上角开始起笔引线

for char in text:
    for stroke in char_strokes[char]:
        for i in range(len(stroke)):
            u, v = stroke[i]
            # 投射到二维绝对平面
            X = Robot_X_Plane
            Y = start_y + (u * scale_w + current_y_offset)
            Z = start_z + (v * scale_h)
            p_current = [X, Y, Z]
            
            interpolate(last_p, p_current)
            last_p = p_current
            
    current_y_offset += (scale_w + char_spacing)

# ==========================================
# 5. 导出 CSV
# ==========================================
filename = "实验二_立方体2027ZXZ.csv"
with open(filename, 'w', newline='', encoding='ascii') as f:
    writer = csv.writer(f)
    writer.writerows(coords)

# ==========================================
# 6. 生成 3D 效果验证图
# ==========================================
print("正在渲染 3D 验证图...")
coords_np = np.array(coords)
fig = plt.figure(figsize=(12, 6))

ax = fig.add_subplot(111, projection='3d')
ax.plot(coords_np[:, 0], coords_np[:, 1], coords_np[:, 2], 'b-', linewidth=1.5, alpha=0.9)

ax.plot([coords_np[0, 0]], [coords_np[0, 1]], [coords_np[0, 2]], 'ro', markersize=8, label="起点 (立方体)")
ax.plot([coords_np[-1, 0]], [coords_np[-1, 1]], [coords_np[-1, 2]], 'r*', markersize=10, label="终点 (文字)")

ax.set_title("3D 轨迹：立方体 2027ZXZ")
ax.set_xlabel("X (深度 - mm)")
ax.set_ylabel("Y (水平横向 - mm)")
ax.set_zlabel("Z (高度 - mm)")

ax.view_init(elev=20, azim=-35)
ax.legend()

plt.tight_layout()
plt.savefig("实验二.png", dpi=200)
plt.show()

print(f" 生成成功！导出文件为 [{filename}]")