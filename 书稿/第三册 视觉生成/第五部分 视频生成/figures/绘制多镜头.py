"""复算第 21 章图 1、2、6 的数据，绘制四幅图。依赖 curl、numpy、opencv-python、matplotlib 和中文字体。
电影截图取自 ch21-asc，视频取自 ShotAdapter 项目页。可选参数指定视频的缓存目录。
"""
from pathlib import Path
import hashlib
import sys
import tempfile
from subprocess import check_output

import cv2
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

OUT = Path(__file__).resolve().parent
ASC = OUT / "ch21-asc"
VIDEO = "https://shotadapter.github.io/supp/videos/qual_results/3-shot/3-shot.mp4"
INK, TEAL, RED, GRAY = "#172e40", "#087771", "#bd4826", "#506272"
mpl.rcParams.update({"font.sans-serif": ["Noto Sans CJK SC", "Noto Sans CJK JP", "Microsoft YaHei", "PingFang SC"],
                     "text.color": INK, "axes.labelcolor": GRAY, "xtick.color": GRAY,
                     "ytick.color": GRAY, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#aebcc4", "font.size": 13})


def fetch(url, dest):
    if not dest.exists():
        data = check_output(["curl", "-fsSL", "--retry", "2", "--max-time", "45", url])
        dest.write_bytes(data)
    return dest


def save(fig, name):
    fig.savefig(OUT / f"ch21-{name}.png", dpi=160, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)


def still(ax, frame, caption):
    ax.imshow(frame)
    ax.set_axis_off()
    ax.set_title(caption, loc="left", pad=8, fontsize=14, fontweight="bold")


def film_figures():
    frames = {}
    for i in (2, 4, 5, *range(6, 13)):
        fn = f"{i:02}.jpg"
        path = ASC / fn
        if not path.is_file():
            raise FileNotFoundError(f"缺少选图原件 {path}，请核对 ch21-asc 目录。")
        frames[i] = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(2, 3, figsize=(13.2, 5.9))
    fig.subplots_adjust(left=0, right=1, top=.94, bottom=0, wspace=.04, hspace=.25)
    for ax, i, label in zip(axes.flat, (2, 4, 5, 6, 9, 11),
                            ("A　凯走到近处", "B　来人俯身吻手", "B　右侧的人开始关门",
                             "C　凯望向书房", "C　门扇遮住半边脸", "C　门缝里只剩窗帘")):
        still(ax, frames[i], label)
    save(fig, "godfather")

    ids = np.arange(6, 13)
    dark = np.array([(frames[i].sum(axis=2) < 3 * 32).mean() * 100 for i in ids])
    print("选图编号与暗像素占比（%）", dict(zip(ids.tolist(), dark.round(3).tolist())))
    for order in (ids, ids[::-1]):
        distances = [cv2.absdiff(frames[i], frames[j]).mean() for i, j in zip(order, order[1:])]
        print(f"选图 {order[0]:02} 至 {order[-1]:02} 的平均绝对差 {np.mean(distances):.4f}")
    fig = plt.figure(figsize=(12, 5.7))
    grid = fig.add_gridspec(2, 4, height_ratios=[1, 1.7], hspace=.27, wspace=.05)
    for j, i in enumerate([7, 8, 10, 11]):
        still(fig.add_subplot(grid[0, j]), frames[i], f"选图 {i:02}")
    ax = fig.add_subplot(grid[1, :])
    ax.set(xlim=(5.65, 12.35), ylim=(0, 113), xticks=ids, yticks=[0, 25, 50, 75, 100],
           ylabel="暗像素占比（%）", xlabel="美国电影摄影师协会的选图编号")
    ax.set_xticklabels([f"{i:02}" for i in ids])
    ax.grid(axis="y", color="#dfe6e8")
    ax.plot(ids, dark, "o-", lw=2.6, ms=8, color=TEAL)
    for i, v in zip(ids, dark):
        ax.text(i, v + 5, f"{v:.1f}", ha="center", color=INK)
    save(fig, "occlusion")


def frame_differences(cache):
    path = fetch(VIDEO, cache / "3-shot.mp4")
    if hashlib.sha256(path.read_bytes()).hexdigest() != "291a566896ff57d062e8c9e9573fa253071ac03cc266b6473cd2d8d9e12c0ac9":
        raise ValueError("项目页视频与本章使用的文件不同，请核对来源。")
    reader = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, bgr = reader.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    print("帧率", reader.get(cv2.CAP_PROP_FPS))
    reader.release()
    video = np.stack(frames)
    print("视频形状", video.shape)
    lengths = []
    for i in range(1, 4):
        name = f"3-shot-{i}.mp4"
        shot = fetch(VIDEO.replace("3-shot.mp4", name), cache / name)
        reader = cv2.VideoCapture(str(shot))
        count = 0
        while reader.grab():
            count += 1
        reader.release()
        lengths.append(count)
    print("作者分段文件的帧数", lengths)
    if sum(lengths) != len(video):
        raise ValueError("分段总长度与完整视频不符，请核对作者发布的文件。")
    # 转有符号整数，避免两个 uint8 像素相减时发生回绕。
    diff = np.abs(np.diff(video.astype(np.int16), axis=0)).mean(axis=(1, 2, 3))
    x = np.arange(2, len(video) + 1)
    print("帧差中位数", np.median(diff))
    for p in diff.argsort()[:-4:-1]:
        print(f"{p+1} → {p+2} 帧差 {diff[p]:.4f}")
    fig = plt.figure(figsize=(12.6, 6.0))
    grid = fig.add_gridspec(2, 4, height_ratios=[1, 1.5], hspace=.28, wspace=.06)
    for j, n in enumerate([42, 43, 80, 81]):
        still(fig.add_subplot(grid[0, j]), video[n-1], f"第 {n} 帧")
    ax = fig.add_subplot(grid[1, :])
    ax.set(xlim=(1, 128), ylim=(0, 79), ylabel="平均绝对帧差", xlabel="后一帧的帧号",
           xticks=[2, 16, 32, 43, 64, 81, 96, 112, 128], yticks=[0, 20, 40, 60])
    ax.grid(axis="y", color="#dfe6e8")
    ax.plot(x, diff, lw=1.9, color=TEAL)
    for n in [43, 81]:
        v = diff[n - 2]
        ax.plot(n, v, "o", ms=8, color=RED)
        ax.text(n + 2.4, v, f"{n-1} → {n}    {v:.2f}", color=RED, va="center", fontweight="bold")
    save(fig, "framediff")


def mask_figure():
    # 只画视觉查询行。每个镜头用四个时间位置表示，边界用两侧各一个位置示意。
    fig, ax = plt.subplots(figsize=(12, 4.9))
    ax.set(xlim=(-2.7, 13.4), ylim=(8.3, -1.6))
    ax.axis("off")
    for i in range(8):
        for j in range(13):
            color = "#edf1f3"
            if j < 8:
                color = "#48748c" if j // 4 == i // 4 else "#9abac9"
            elif j < 12 and (j-8)//2 == i//4:
                color = TEAL
            elif j == 12 and i in (3, 4):
                color = RED
            ax.add_patch(Rectangle((j, i), 1, 1, fc=color, ec="white", lw=1.6))
    for x, label in [(2, "A 的画面"), (6, "B 的画面"), (9, "A 的文字"), (11, "B 的文字"), (12.5, "切点")]:
        ax.text(x, -.4, label, ha="center", weight="bold")
    for y, label in [(2, "A 的画面"), (6, "B 的画面")]:
        ax.text(-.3, y, label, ha="right", va="center", weight="bold")
    for i in (4, 8, 10, 12):
        ax.plot([i, i], [0, 8], color="white", lw=4)
    ax.plot([0,13], [4,4], color="white", lw=4)
    ax.text(-.3, -.4, "查询  /  键", ha="right", color=GRAY)
    save(fig, "attention")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        cache = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(temp)
        cache.mkdir(parents=True, exist_ok=True)
        film_figures()
        frame_differences(cache)
        mask_figure()
