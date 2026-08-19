"""
Build ``caustic_design_tutorial.ipynb`` from a list of cells.

Run with:  python make_notebook.py
"""

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(src):
    cells.append(nbf.v4.new_markdown_cell(src))


def code(src):
    cells.append(nbf.v4.new_code_cell(src))


# --------------------------------------------------------------------------- #
md(r"""# Caustic 透镜设计算法 — Python 实现教程

本教程完整复现 `fast_caustic_design` 项目的核心算法，并用纯 Python（NumPy / SciPy / Pillow）实现，
将一幅目标图像（如 `ring.png`）转化为一块能把平行光聚焦成该图案的 **自由曲面透镜** 的 3D 模型（`.obj`）。

对应 C++ 源码：
- 最优传输求解器：`otlib/otsolver_2dgrid.cpp`
- 法线积分：`apps/normal_integration/normal_integration.cpp`
- 主流程：`apps/caustic_design.cpp`

> 依赖库均优先使用本机已安装的 `numpy / scipy / Pillow / matplotlib`。""")

# --------------------------------------------------------------------------- #
md(r"""## 算法原理概述

生成"能投影出目标图案"的透镜分两步：

1. **最优传输（Optimal Transport, OT）**
   确定光应该如何从透镜表面移动到目标图案。用 OTMap 方法求解传输映射
   $T : u \rightarrow 1$（把目标密度 $u$ 搬到均匀分布），再用其逆映射 $T(1 \rightarrow u)$
   把透镜表面每个顶点映射到目标平面上的对应点。

2. **Fresnel 映射 + 法线积分（Normal Integration）**
   对每个顶点，用逆 Snell 定律算出能把入射光折射到目标点的 **目标法线**；
   再解一个稀疏最小二乘问题，重建出法线匹配这些目标法线的高度场（透镜表面）。

由于透镜变形后目标法线也会变，整个过程迭代 10 次（外迭代）。""")

# --------------------------------------------------------------------------- #
md(r"""## 0. 环境与导入

把本目录加入 `sys.path`，导入本地模块。""")

code(r"""import os, sys
sys.path.insert(0, os.getcwd())  # 让 otmap.py / mesh.py / caustic_design.py 可被导入

import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline

from otmap import OTMapSolver, TransportMap, apply_inverse_map
from mesh import Mesh
from caustic_design import (
    load_density, rotate90_cw_flip_x, scale_and_translate,
    scale_and_translate_points, fresnel_mapping, NormalIntegration, run_caustic,
)

print("numpy", np.__version__)
import scipy
print("scipy", scipy.__version__)

# 可调分辨率参数（越大越精细、越慢）
RES   = 64     # 透镜网格分辨率（res x res 个顶点）
OT_RES = 128   # 最优传输网格分辨率（图像缩放到 ot_res x ot_res）
FOCAL_L = 1.5  # 焦距
THICKNESS = 0.2
REFRACTIVE_INDEX = 1.55

DATA_DIR = os.path.join("..", "caustic_python/data")     # ring.png 所在目录
IMG = os.path.join(DATA_DIR, "ring.png")""")

# --------------------------------------------------------------------------- #
md(r"""## 1. 加载目标图像

读取灰度图并归一化到 $[0,1]$。目标必须是**正方形**图像。""")

code(r"""density = load_density(IMG)
print("原始图像尺寸:", density.shape, "值域:", density.min(), density.max())

plt.figure(figsize=(4, 4))
plt.imshow(density, cmap="gray")
plt.title("目标图案 ring.png")
plt.axis("off")
plt.show()""")

# --------------------------------------------------------------------------- #
md(r"""## 2. 最优传输（OT）求解

与 C++ 一致，先对密度做 `rotate90_cw_flip_x`（方向对齐）并归一化到 $[0,1]$，
再调用 `OTMapSolver.solve()` 求解传输映射 $T(u \rightarrow 1)$。

求解器内部：
- 在 $n \times n$ 的面网格上组装 Laplacian 并预分解；
- 用 **共轭雅可比（conjugate-Jacobian）** 迭代 + **精确四次线搜索** 求解凸势能 $\psi$；
- 传输映射为 $T = \mathrm{id} + \nabla\psi$（把每个顶点移动 $\nabla\psi$）。""")

code(r"""from PIL import Image
# 把图像缩放到 OT 分辨率
if density.shape[0] != OT_RES:
    density = np.asarray(Image.fromarray((density * 255).astype(np.uint8))
                         .resize((OT_RES, OT_RES), Image.LANCZOS), float) / 255.0

rotated = scale_and_translate(rotate90_cw_flip_x(density), 0.0, 1.0)

solver = OTMapSolver(verbose=1)
solver.init(OT_RES)
tmap = solver.solve(rotated)

# 可视化：左 = 目标密度，右 = 传输映射位移场（粗网格上的向量 \nabla\psi）
disp = (tmap.fwd - tmap.origin).reshape(OT_RES + 1, OT_RES + 1, 2)
step = max(1, OT_RES // 20)
ii = np.arange(0, OT_RES + 1, step)   # x 索引
jj = np.arange(0, OT_RES + 1, step)   # y 索引
I, J = np.meshgrid(ii, jj, indexing="ij")
g = disp[np.ix_(ii, jj)]

fig, ax = plt.subplots(1, 2, figsize=(10, 5))
ax[0].imshow(rotated, cmap="gray")
ax[0].set_title("归一化目标密度")
ax[0].axis("off")
ax[1].quiver(I / OT_RES, J / OT_RES, g[..., 0], g[..., 1],
             angles="xy", scale_units="xy", scale=2.0, color="r", width=0.003)
ax[1].set_title("传输映射位移场 $\\nabla\\psi$")
ax[1].axis("equal")
ax[1].set_xlim(0, 1); ax[1].set_ylim(0, 1)
plt.show()""")

# --------------------------------------------------------------------------- #
md(r"""## 3. 透镜网格 + 逆映射

透镜表面是一个 `res x res` 的正则三角网格（顶点索引 `id = y*res + x`）。
先把顶点缩放到 `[margin, 1-margin]`（留边），再通过 **逆映射** $T^{-1}$ 把每个顶点搬到
目标平面上的对应位置 —— 这些位置就是该顶点出射光线的落点。""")

code(r"""mesh = Mesh(1.0, 1.0, RES, RES)
margin = 1.0 / RES
mesh.points[:, :2] = scale_and_translate_points(mesh.points[:, :2], 1.0, 1.0, margin)

vertex_positions = apply_inverse_map(tmap, mesh.points[:, :2].copy())

# 目标点散布图：应集中在环上
plt.figure(figsize=(5, 5))
plt.scatter(vertex_positions[:, 0], vertex_positions[:, 1], s=2, c="k")
plt.title("顶点经 $T^{-1}$ 映射后的目标落点（环）")
plt.axis("equal")
plt.show()""")

# --------------------------------------------------------------------------- #
md(r"""## 4. Fresnel 映射 + 法线积分

- **Fresnel 映射**：入射光为均匀的 $(0,0,-1)$，出射方向指向目标点；由逆 Snell 定律
  得到目标法线 $\mathbf n = -(\mathbf t - \mathbf i \cdot \eta)$（折射率 $\eta=1.55$）。

- **法线积分**：求解稀疏最小二乘，重建高度场 $z(x,y)$。每个顶点有三个残差块：
  - `EDir`：把 $x,y$ 钉在原始位置（边界权重极大）；
  - `EReg`：余切 Laplacian 平滑（只在 $z$ 上）；
  - `EInt`：顶点法线尽量匹配目标法线（仅内部顶点）。

  本实现与 C++ 一样使用 **Ceres Solver**（经 `pyceres` 绑定）：信赖域 Levenberg-Marquardt +
  Schur 补 + ITERATIVE_SCHUR 线性求解，**解析雅可比**（无有限差分），达到机器精度。""")

code(r"""trg_pts = np.concatenate([vertex_positions, np.zeros((len(vertex_positions), 1))], axis=1)
trg_pts[:, 2] -= FOCAL_L

# 第一次外迭代的目标法线
normals = fresnel_mapping(mesh.points, trg_pts, REFRACTIVE_INDEX)
print("目标法线 x,y 分量标准差:", normals[:, :2].std(axis=0))

mesh.calculate_vertex_laplacians()
ni = NormalIntegration()
ni.initialize(mesh)

summary = ni.perform(mesh, normals)
print(f"第 1 次法线积分: cost={summary.final_cost:.3e}, Ceres 迭代 {summary.num_successful_steps} 次")
print(f"透镜表面 z 范围: [{mesh.points[:,2].min():.4f}, {mesh.points[:,2].max():.4f}]")""")

# --------------------------------------------------------------------------- #
md(r"""## 5. 完整流程（外迭代 10 次）

把上面的步骤串起来并迭代：每次先"吸附"表面（最大高度归零），再重算目标法线并重新积分。""")

code(r"""mesh = run_caustic(
    IMG,
    res=RES, ot_res=OT_RES,
    focal_l=FOCAL_L, thickness=THICKNESS,
    refractive_index=REFRACTIVE_INDEX,
    outer_iterations=10,
    output="ring_caustic_py.obj",
    verbose=1,
)

# 可视化最终高度场
z = mesh.points[:, 2].reshape(RES, RES)
plt.figure(figsize=(6, 5))
plt.imshow(z, cmap="viridis", origin="upper")
plt.colorbar(label="z (高度)")
plt.title("透镜表面高度场 (x=列, y=行)")
plt.show()

# 径向剖面：验证环状结构
x = mesh.points[:, 0].reshape(RES, RES)
y = mesh.points[:, 1].reshape(RES, RES)
r = np.sqrt((x - 0.5) ** 2 + (y - 0.5) ** 2)
rr = r.ravel(); zz = z.ravel()
order = np.argsort(rr)
plt.figure(figsize=(6, 3))
plt.scatter(rr[order], zz[order], s=1, alpha=0.3)
plt.xlabel("半径 r"); plt.ylabel("高度 z"); plt.title("高度-半径剖面（环状聚焦）")
plt.show()""")

# --------------------------------------------------------------------------- #
md(r"""## 6. 输出 3D 模型

`run_caustic` 已导出一个**实心（水密）** `.obj` 透镜：
- 上表面：弯曲的自由曲面（`-(z)` 为高度）
- 下表面：平坦底面（`-thickness - min_z`）
- 侧面：连接上下表面的侧壁

可用 Blender / Meshmixer / Windows 3D 查看器打开，或直接 3D 打印。

查看文件信息：""")

code(r"""import os
p = "ring_caustic_py.obj"
print(p, os.path.getsize(p) / 1e6, "MB")
print(open(p, encoding="utf-8").read(400))""")

# --------------------------------------------------------------------------- #
md(r"""## 7. 参数说明

| 参数 | 含义 | 默认 |
|------|------|------|
| `res` | 透镜网格分辨率（顶点数 = res×res） | 64 |
| `ot_res` | 最优传输网格分辨率（图像缩放尺寸） | 128 |
| `focal_l` | 焦距（透镜到投影面距离） | 1.5 |
| `thickness` | 透镜厚度 | 0.2 |
| `mesh_width` | 透镜物理尺寸 | 1.0 |
| `refractive_index` | 折射率（典型玻璃/塑料 1.55） | 1.55 |
| `outer_iterations` | 外迭代次数 | 10 |

> **性能提示**：纯 Python 版比 C++ 版慢。`res=64, ot_res=128` 约 1 分钟；`res=48` 约 30 秒；
> 想要更精细可提高到 `res=96/128`（几分钟）。C++ 版在 `res=512` 下用 Ceres+SuiteSparse 多线程求解。

## 8. 总结

本教程完整复现了算法全流程：**图像 → 最优传输 → 目标落点 → Fresnel 目标法线 → 法线积分 → OBJ 透镜**。

参考文献：
- Nader & Guennebaud, *Instant Transport Maps on 2D Grids*, SIGGRAPH Asia 2018.
- Yue et al., *Poisson-Based Continuous Surface Generation for Goal-Based Caustics*, 2014.""",)

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12"},
}

with open("caustic_design_tutorial.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print("wrote caustic_design_tutorial.ipynb with", len(cells), "cells")
