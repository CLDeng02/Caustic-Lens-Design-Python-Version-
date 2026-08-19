# -*- coding: utf-8 -*-
"""
可视化最优传输（OTMap）求解过程中网格的动态变形，并导出 mp4 动画。

左图：目标密度 u(x)；中图：传输网格（前向网格 = id + ∇ψ），面片按面积着色；
右图：目标面上的当前传输密度（面片面积还原成密度场），逐步收敛到左图的目标密度；
标题显示迭代次数与 L2 残差。

用法示例：
    python visualize_ot.py --image ../data/ring.png --n 64 --output ot_ring.mp4
    python visualize_ot.py --image ../data/einstein.png --n 96 --output ot_einstein.mp4 --fps 4
"""

from __future__ import annotations

import argparse
import shutil

import numpy as np
import matplotlib
matplotlib.use("Agg")  # 无界面直接保存
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.collections import LineCollection, PolyCollection
from PIL import Image

from otmap import OTMapSolver
from caustic_design import load_density, rotate90_cw_flip_x, scale_and_translate

# 中文字体（避免标题中文显示为方块）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 优先使用 PATH 中的 ffmpeg，否则用本机已知路径
_FFMPEG_CANDIDATES = [
    r"D:\ffmpegmanim\ffmpeg-8.0-essentials_build\ffmpeg-8.0-essentials_build\bin\ffmpeg.exe",
]


def _find_ffmpeg() -> str | None:
    p = shutil.which("ffmpeg")
    if p:
        return p
    for c in _FFMPEG_CANDIDATES:
        import os
        if os.path.exists(c):
            return c
    return None


def build_quads(fwd_flat: np.ndarray, n: int) -> np.ndarray:
    """把前向网格顶点组织成 (n*n, 4, 2) 的四边形面片（BL, BR, TR, TL）。"""
    fwd = fwd_flat.reshape(n + 1, n + 1, 2)
    ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    q = np.stack([fwd[ii, jj],          # 左下
                  fwd[ii + 1, jj],      # 右下
                  fwd[ii + 1, jj + 1],  # 右上
                  fwd[ii, jj + 1]],     # 左上
                 axis=2)
    return q.reshape(n * n, 4, 2)


def quad_areas(quads: np.ndarray) -> np.ndarray:
    """Shoelace 公式求每个四边形面积。"""
    x = quads[..., 0]
    y = quads[..., 1]
    return 0.5 * np.abs(np.sum(x * np.roll(y, -1, axis=1) - y * np.roll(x, -1, axis=1), axis=1))


def build_segments(fwd_flat: np.ndarray, n: int) -> np.ndarray:
    """把网格线拆成线段，供 LineCollection 使用。"""
    fwd = fwd_flat.reshape(n + 1, n + 1, 2)
    h = np.stack([fwd[:, :-1, :], fwd[:, 1:, :]], axis=2)    # 固定 i 的横向线
    v = np.stack([fwd[:-1, :, :], fwd[1:, :, :]], axis=2)    # 固定 j 的纵向线
    return np.concatenate([h.reshape(-1, 2, 2), v.reshape(-1, 2, 2)], axis=0)


def main():
    ap = argparse.ArgumentParser(description="导出最优传输网格变形动画 (mp4)")
    ap.add_argument("--image", required=True, help="目标图像")
    ap.add_argument("--n", type=int, default=128, help="OT 网格分辨率（图像缩放到 n x n）")
    ap.add_argument("--output", default="ot_animation.mp4", help="输出 mp4 路径")
    ap.add_argument("--fps", type=float, default=3.0, help="帧率")
    ap.add_argument("--dpi", type=int, default=130, help="输出分辨率")
    ap.add_argument("--hold", type=int, default=3, help="末尾定格帧数")
    ap.add_argument("--ffmpeg", default="", help="ffmpeg 路径（留空自动探测）")
    ap.add_argument("--max_iter", type=int, default=1000)
    ap.add_argument("--substeps", type=int, default=100,
                    help="只细看第 1 次迭代：把线搜索细分为 N 步（0 = 展示全部迭代）")
    args = ap.parse_args()

    ffmpeg = args.ffmpeg or _find_ffmpeg()
    if ffmpeg:
        plt.rcParams["animation.ffmpeg_path"] = ffmpeg
    elif not shutil.which("ffmpeg"):
        raise SystemExit("未找到 ffmpeg：请用 --ffmpeg 指定路径，或把 ffmpeg 加入 PATH")

    # 1) 目标密度
    density = load_density(args.image)
    if density.shape[0] != args.n:
        density = np.asarray(Image.fromarray((density * 255).astype(np.uint8))
                             .resize((args.n, args.n), Image.LANCZOS), float) / 255.0
    upright = scale_and_translate(density, 0.0, 1.0)      # 放正后的目标密度（原始朝向）
    rotated = scale_and_translate(rotate90_cw_flip_x(density), 0.0, 1.0)  # 求解器内部朝向

    # 2) 求解，记录帧
    solver = OTMapSolver(verbose=0)
    solver.init(args.n)
    origin = solver._origin_points()

    frames = []  # (fwd_flat, val, it)；val = 残差（普通模式）或 线搜索进度 frac（细看模式）
    mode = "substeps" if args.substeps > 0 else "normal"

    if mode == "substeps":
        def cb0(it, xk, residual):
            if it == 0:  # 初始（未变形）状态，t = 0
                g = solver.compute_vertex_gradients(xk)
                frames.append(((origin + g)[:, [1, 0]], 0.0, 0))

        def line_cb(it, frac, xk):
            if it == 1:  # 只细看第 1 次迭代
                g = solver.compute_vertex_gradients(xk)
                frames.append(((origin + g)[:, [1, 0]], frac, 1))

        solver.solve(rotated, max_iter=args.max_iter,
                     callback=cb0, line_callback=line_cb, line_substeps=args.substeps)
    else:
        def cb(it, xk, residual):
            g = solver.compute_vertex_gradients(xk)
            frames.append(((origin + g)[:, [1, 0]], residual, it))

        solver.solve(rotated, max_iter=args.max_iter, callback=cb)
        for _ in range(args.hold):  # 末尾定格
            frames.append(frames[-1])

    n_iter = frames[-1][2] if mode == "normal" else 1
    quads = [build_quads(f, args.n) for f, _, _ in frames]
    segs = [build_segments(f, args.n) for f, _, _ in frames]
    areas = [quad_areas(q) for q in quads]
    vmax = max(a.max() for a in areas)

    # 目标面上的“当前传输密度”：把面片面积还原成密度场（放正到原始朝向），
    # 逐帧收敛到左图 upright（同一 [0,1] 色标）。
    sum_rot = float(upright.sum())
    target_imgs = [np.flip(a.reshape(args.n, args.n), axis=0) * sum_rot for a in areas]

    # 3) 组装动画
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    axes[0].imshow(upright, cmap="gray", origin="upper", extent=[0, 1, 0, 1],
                   aspect="equal", vmin=0.0, vmax=1.0)
    axes[0].set_title("目标密度 $u(x)$（放正）")
    axes[0].set_xlim(0, 1); axes[0].set_ylim(0, 1); axes[0].set_xticks([]); axes[0].set_yticks([])

    axes[1].set_xlim(0, 1); axes[1].set_ylim(0, 1); axes[1].set_aspect("equal")
    axes[1].set_xticks([]); axes[1].set_yticks([])
    axes[1].set_title("传输网格（面片面积 → 目标密度）")

    poly = PolyCollection(quads[0], array=areas[0], cmap="magma",
                          edgecolors="none", clim=(0, vmax))
    axes[1].add_collection(poly)
    lines = LineCollection(segs[0], colors="white", linewidths=0.35)
    axes[1].add_collection(lines)
    fig.colorbar(poly, ax=axes[1], fraction=0.046, pad=0.04, label="面片面积")

    axes[2].set_title("目标面上的传输密度（收敛到 $u$）")
    img3 = axes[2].imshow(target_imgs[0], cmap="gray", origin="upper",
                          extent=[0, 1, 0, 1], aspect="equal", vmin=0.0, vmax=1.0)
    axes[2].set_xlim(0, 1); axes[2].set_ylim(0, 1); axes[2].set_xticks([]); axes[2].set_yticks([])
    fig.colorbar(img3, ax=axes[2], fraction=0.046, pad=0.04, label="密度")

    txt = fig.suptitle("", fontsize=11)

    def animate(k):
        poly.set_verts(quads[k])
        poly.set_array(areas[k])
        lines.set_segments(segs[k])
        img3.set_data(target_imgs[k])
        if mode == "substeps":
            txt.set_text(f"第 1 次迭代 · 线搜索 t = {frames[k][1] * 100:.0f}%")
        else:
            txt.set_text(f"迭代 {frames[k][2]} / {n_iter}    L2 残差 = {frames[k][1]:.3e}")
        return poly, lines, img3, txt

    anim = animation.FuncAnimation(fig, animate, frames=len(frames),
                                   interval=int(1000 / args.fps), blit=False)
    anim.save(args.output, writer="ffmpeg", fps=args.fps, dpi=args.dpi)
    if mode == "substeps":
        print(f"已导出 {args.output}（第 1 次迭代细分为 {args.substeps} 步，共 {len(frames)} 帧，fps={args.fps}）")
    else:
        print(f"已导出 {args.output}（{len(frames)} 帧，迭代 {n_iter} 次，fps={args.fps}）")


if __name__ == "__main__":
    main()
