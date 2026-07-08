import numpy as np
import csv

# ==========================================
# 1. PUMA560 标准 D-H 参数模型 (RoboAnalyzer 主界面参数)
# ==========================================
# 参数顺序: [a(m), alpha(rad), d(m)]
dh_params = [
    [0.0,       -np.pi/2,  0.77421 ],
    [0.506628,  np.pi,     0.101592],
    [0.02,      -np.pi/2, -0.0381  ],
    [0.0,       np.pi/2,   0.267969],
    [0.0,       -np.pi/2,  0.0     ],
    [0.0,       0.0,       0.05842 ]
]

def dh_matrix(theta, a, alpha, d):
    c_t, s_t = np.cos(theta), np.sin(theta)
    c_a, s_a = np.cos(alpha), np.sin(alpha)
    return np.array([
        [c_t, -s_t*c_a,  s_t*s_a, a*c_t],
        [s_t,  c_t*c_a, -c_t*s_a, a*s_t],  # 这里已经修复为 s_t
        [0,    s_a,      c_a,     d],
        [0,    0,        0,       1]
    ])

def forward_kinematics(q):
    T = np.eye(4)
    for i in range(6):
        T = T @ dh_matrix(q[i], dh_params[i][0], dh_params[i][1], dh_params[i][2])
    return T

# ==========================================
# 2. 升级版逆向运动学 (阻尼最小二乘法 DLS + 步长限制)
# ==========================================
def ik_dls(target_pos, target_z, q_init, max_iter=500, tol=1e-5):
    q = q_init.copy()
    lam = 0.1  # 阻尼系数
    for _ in range(max_iter):
        T = forward_kinematics(q)
        pos = T[:3, 3]
        z_vec = T[:3, 2] # 末端坐标系的 Z 轴 (接近矢量 Approach)
        
        # 计算位置误差和姿态(矢量)误差
        err_pos = target_pos - pos
        err_z = target_z - z_vec
        err = np.concatenate((err_pos, err_z)) # 拼接为 6 维约束
        
        if np.linalg.norm(err) < tol:
            break
            
        # 计算 6x6 雅可比矩阵 (数值求导)
        J = np.zeros((6, 6))
        delta = 1e-5
        for i in range(6):
            q_step = q.copy()
            q_step[i] += delta
            T_step = forward_kinematics(q_step)
            # 位置导数
            J[:3, i] = (T_step[:3, 3] - pos) / delta
            # Z轴方向导数
            J[3:, i] = (T_step[:3, 2] - z_vec) / delta
            

        dq = np.linalg.solve(J.T @ J + lam**2 * np.eye(6), J.T @ err)
        

        dq = np.clip(dq, -0.1, 0.1) 
        q = q + dq
        
    return q

# ============================================================
# 3. 实验一：垂直五角星轨迹规划 
# ============================================================
print("正在生成五角星空间坐标并进行姿态约束求解...")


center = np.array([0.45, 0.20, 0.50]) # X=0.45 为写字平面
radius = 0.15


target_z_vector = np.array([1.0, 0.0, 0.0]) 


angles = np.linspace(np.pi/2, np.pi/2 + 2*np.pi, 6)[:-1]
star_order = [0, 2, 4, 1, 3, 0]

path_points = []
steps_per_line = 40 # 每条边插入的点数

for i in range(len(star_order)-1):

    start_pt = center + radius * np.array([0, np.cos(angles[star_order[i]]), np.sin(angles[star_order[i]])])
    end_pt = center + radius * np.array([0, np.cos(angles[star_order[i+1]]), np.sin(angles[star_order[i+1]])])
    

    for t in np.linspace(0, 1, steps_per_line, endpoint=False):
        alpha = 3 * t**2 - 2 * t**3
        path_points.append(start_pt * (1 - alpha) + end_pt * alpha)
        
# 补上最后一个闭合点
path_points.append(center + radius * np.array([0, np.cos(angles[star_order[-1]]), np.sin(angles[star_order[-1]])]))

# ============================================================
# 4. 依次求解路径逆运动学
# ============================================================
# 使用全零位姿作为初始猜测
q_current = np.zeros(6) 

# 先给第一点充足的迭代次数，让它找到一个绝对完美的起笔姿态
print("正在寻找完美起笔姿态...")
q_current = ik_dls(path_points[0], target_z_vector, q_current, max_iter=2000, tol=1e-6)

q_path = []
print(f"开始连续求解轨迹点 (共 {len(path_points)} 点)...")
for idx, pt in enumerate(path_points):
    # 使用上一个点的平滑姿态作为当前点的种子 (暖启动)
    q_current = ik_dls(pt, target_z_vector, q_current)
    q_path.append(q_current.copy())

q_path = np.array(q_path)

# 计算运动学参数 (速度、加速度)
total_time = 10.0
dt = total_time / (len(q_path) - 1)
qd = np.gradient(q_path, dt, axis=0)
qdd = np.gradient(qd, dt, axis=0)

# ============================================================
# 5. 严格验证与导出
# ============================================================
# 验证接近矢量是否垂直且背离
z_axes = np.array([forward_kinematics(q)[:3, 2] for q in q_path])
deviations = np.arccos(np.clip(np.dot(z_axes, target_z_vector), -1.0, 1.0))
max_dev = np.rad2deg(np.max(deviations))
print(f"严格验证: 末端接近矢量偏离 [+X] 方向的最大角度为 {max_dev:.6f} 度")

filename = "2024302082027_张熙哲_实验一.csv"
with open(filename, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    for i in range(len(q_path)):
        row = [f"{i * dt:.4f}"]
        for j in range(6):
            row.extend([
                f"{np.degrees(q_path[i,j]):.6f}", 
                f"{np.degrees(qd[i,j]):.6f}", 
                f"{np.degrees(qdd[i,j]):.6f}"
            ])
        writer.writerow(row)

print(f"运行完毕！已输出：{filename}")
