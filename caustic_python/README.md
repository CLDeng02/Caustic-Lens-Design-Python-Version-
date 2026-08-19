# Caustic 透镜设计 — 纯 Python 实现

这是 `fast_caustic_design`（C++）的纯 Python 复现，算法流程完全一致：

```
目标图像  →  最优传输 OT  →  目标落点  →  Fresnel 目标法线  →  法线积分  →  OBJ 透镜
```

## 文件

| 文件 | 说明 |
|------|------|
| `otmap.py` | 最优传输求解器（OTMap / Instant Transport Maps）+ 逆映射 |
| `mesh.py` | 正则三角网格 + 余切 Laplacian + OBJ 导出 |
| `caustic_design.py` | 主流程：Fresnel 映射、法线积分、`run_caustic()` |
| `run.py` | 命令行入口 |
| `caustic_design_tutorial.ipynb` | Jupyter 教程手册（逐步讲解） |
| `make_notebook.py` | 重新生成上面 notebook 的脚本 |

## 依赖（优先本机已安装）

- `numpy`, `scipy`（稀疏矩阵 / SuperLU / Delaunay）, `Pillow`
- `pyceres`（Ceres Solver 的 Python 绑定，法线积分）
- 可视化（notebook 用）：`matplotlib`

## 运行

```bash
cd caustic_python
python run.py --in_trg ../data/ring.png --res 64 --ot_res 128 --output ring_caustic.obj
```

常用参数：`--res`（透镜网格分辨率）、`--ot_res`（OT 分辨率）、`--focal_l`、`--thickness`、
`--mesh_width`、`--refractive_index`、`--outer_iterations`。

## 与 C++ 版的关系

- 算法、公式、权重（`EINT_WEIGHT=0.01 / EDIR_WEIGHT=5.0 / EREG_WEIGHT=1.0`）与 C++ 源码一一对应。
- 法线积分：与 C++ 一样使用 **Ceres Solver**（经 `pyceres` 绑定）——信赖域 Levenberg-Marquardt +
  Schur 补 + ITERATIVE_SCHUR 线性求解，**解析雅可比**（无有限差分、无阻尼高斯-牛顿、不显式
  存储完整矩阵），达到机器精度，可支持 512 及更高分辨率。
- 逆映射：C++ 用 BVH2D 的双线性四边形查找；本实现用 Delaunay 三角剖分的分片线性查找，
  对光滑映射二者相差 $O(1/n^2)$，可忽略。

## 性能

法线积分由 Ceres（C++）求解，代价函数用 **Numba JIT** 编译（解析雅可比 + 单块合并），
精度与 C++ 一致。实测 `res=64, ot_res=128` 约 21 秒（原始有限差分版约 1.6 分钟，提速约 4.6 倍）；
`res=256, ot_res=512` 约 5–6 分钟；`res=512` 约 20–25 分钟（仍受每个顶点一次 Python 回调的
解释器开销限制，纯 C++ 版约 6 分钟）。
