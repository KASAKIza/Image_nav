"""A map-specific gallery backed by RGB and camera calibration only."""
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk

import numpy as np
from PIL import Image, ImageTk

from ..configuration import DEFAULT_CONFIG
from ..goal import load_goal


EXAMPLES = DEFAULT_CONFIG.parent.parent / "assets" / "examples"
CORRIDOR = {"doorway": "门口", "humanoid": "人形展品",
            "long_lower_hall": "长廊西侧", "long_far_end": "长廊尽头"}


def examples(config):
    scene = Path(config["prepared"]).name
    if scene == "test2_corridor":
        return [(title, EXAMPLES / folder / "goal.png") for folder, title in CORRIDOR.items()]
    return [(f"远景 {i}", path)
            for i, path in enumerate(sorted((EXAMPLES / scene).glob("far_*.png")), 1)]


class GoalPicker:
    def __init__(self, parent, config, select, *, project=False):
        self.config, self.select = config, select
        win = self.win = tk.Toplevel(parent)
        win.title("选择目标照片")
        win.transient(parent)
        win.grab_set()
        win.bind("<Escape>", lambda _: win.destroy())
        body = ttk.Frame(win, padding=16)
        body.pack()
        title = "匹配照片并在地图上标出终点" if project else "选择照片导航的目标图"
        ttk.Label(body, text=title, style="Title.TLabel").pack(anchor="w")
        gallery = ttk.Frame(body)
        gallery.pack(pady=12)
        self.photos = []
        for i, (label, path) in enumerate(examples(config)):
            try:
                with Image.open(path) as image:
                    image.thumbnail((195, 145))
                    photo = ImageTk.PhotoImage(image)
            except OSError:
                continue
            self.photos.append(photo)
            ttk.Button(gallery, text=label, image=photo, compound="top", width=18,
                       command=lambda p=path: self.choose(p)).grid(row=i//2, column=i%2, padx=4, pady=4)
        self.status = tk.StringVar(value="在 Docker 中打开自己的照片，可先把文件放进仓库的 runs 文件夹。")
        ttk.Label(body, textvariable=self.status, wraplength=440).pack(anchor="w", pady=(0, 10))
        ttk.Button(body, text="取消", command=win.destroy).pack(side="right")
        ttk.Button(body, text="从文件选择…", style="Start.TButton", command=self.browse).pack(side="left")
        win.update_idletasks()
        x = parent.winfo_rootx() + (parent.winfo_width() - win.winfo_reqwidth()) // 2
        y = parent.winfo_rooty() + (parent.winfo_height() - win.winfo_reqheight()) // 2
        win.geometry(f"+{max(0, x)}+{max(0, y)}")

    def browse(self):
        path = filedialog.askopenfilename(parent=self.win, title="选择目标照片", initialdir="runs",
                                          filetypes=[("图像", "*.png *.jpg *.jpeg *.PNG *.JPG *.JPEG")])
        if path:
            self.choose(path)

    def choose(self, path):
        try:
            rgb, K = load_goal(path, fallback_fov=self.config["camera"]["horizontal_fov_deg"])
            if not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0 or not np.allclose(K[2], [0, 0, 1]):
                raise ValueError("相机内参无效。")
        except (OSError, ValueError, KeyError, TypeError, OverflowError) as error:
            self.status.set(f"无法读取目标图或相机标定。{error}")
            return
        self.win.destroy()
        self.select(rgb, K)
