"""Compare measured motion for the paired long-navigation trials."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from PIL import Image, ImageDraw, ImageFont

from go2_gs_image_nav.gsnav.route_view import MapView, font
from go2_gs_image_nav.navigation_map import NavigationMap
from go2_gs_image_nav.scripts.verify_navigation import check_pairs


ROOT = Path(__file__).resolve().parents[1]
CJK = next((f for f in ("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
                         "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                         "C:/Windows/Fonts/msyh.ttc") if Path(f).is_file()), None)
INK, MUTED = "#142f42", "#456173"
COLORS = ("#155cbd", "#9e428e", "#008678", "#c0791c", "#6a55bc")
SCENES = {"test2_corridor": ("原走廊 · 西侧门", "Indoor west door"), "atrium": ("中庭 11", "Atrium")}


def data(row, folder):
    track = []
    with (folder / row["trace"]).open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            if event["event"] == "invocation":
                root = Path(event["config"]["prepared"])
            if event["event"] == "tick":
                track.append(event["true"][:2])
    if not (root/"navigation.npz").exists():
        root = ROOT/("assets" if row["scene"] == "test2_corridor" else "runs/new_maps")/row["scene"]
    return root, track


def chart(source, target):
    with source.open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    check_pairs(rows)
    scenes = sorted({r["scene"] for r in rows}, reverse=True)
    if not scenes:
        raise ValueError("No paired trials in this CSV")
    seeds = sorted({int(r["seed"]) for r in rows})
    image = Image.new("RGB", (1432, 130+502*len(scenes)), "#f4f7fa")
    draw = ImageDraw.Draw(image)

    def label(x, y, zh, en, size=19, color=MUTED, anchor="lm"):
        face = ImageFont.truetype(CJK, size) if CJK else font(size, size > 20)
        draw.text((x, y), zh if CJK else en, fill=color, font=face, anchor=anchor)

    label(38, 43, "Go2 长程导航  /  MuJoCo 实测轨迹", "Go2  /  Measured MuJoCo tracks", 31, INK)
    label(1394, 42, "相同起点、目标照片与随机种子    ·    单路线，视觉起点",
          "Matched starts, photos and seeds   /   Single route, visual start", 20, anchor="rm")
    label(38, 93, "深色点为起点，红圈为验收范围，彩色点为结束位置。统计含失败试验。",
          "Dark dot = start, ring = goal, colours = final positions. Failures included.", 18)
    if len(seeds) <= len(COLORS):
        for i, seed in enumerate(seeds):
            x = 1394 - 140*(len(seeds)-i)
            color = COLORS[i]
            draw.line((x, 93, x+27, 93), fill=color, width=5)
            label(x+37, 93, f"种子 {seed}", f"Seed {seed}", 17, color)
    for i, scene in enumerate(scenes):
        y = 125 + 502*i
        trials = [r for r in rows if r["scene"] == scene]
        seed_colors = {s: COLORS[j % len(COLORS)] for j, s in enumerate(seeds)}
        positions = []
        for row in trials:
            root, row["track"] = data(row, source.parent)
            positions.extend(row["track"])
            row["start"] = [float(row[k]) for k in ("start_x", "start_y")]
            row["goal"] = [float(row[k]) for k in ("goal_x", "goal_y")]
            positions.extend([row["start"], row["goal"]])
        grid = NavigationMap.load(root/"navigation.npz")
        view = MapView(grid, (650, 274), focus=positions)
        zh_name, en_name = SCENES.get(scene, (scene, scene))
        for j, (strategy, title) in enumerate((("temporal", "原时序视觉"), ("recovery", "综合与脱困"))):
            group = sorted((r for r in trials if r["strategy"] == strategy), key=lambda r: int(r["seed"]))
            caps = {float(r["command_cap_mps"]) for r in group}
            if len(caps) != 1:
                raise ValueError(f"expected one speed cap per panel ({scene}, {strategy})")
            limit = f"{caps.pop():.2f} m/s"
            left = 36 + j*690
            count = sum(r["status"] == "reached" for r in group)
            color = "#087766" if count == len(group) else "#a04732"
            draw.rounded_rectangle((left, y, left+670, y+479), 13, fill="white", outline="#d3e0ea")
            label(left+17, y+34, f"{zh_name}  /  {title}    ·    限速 {limit}",
                  f"{en_name}   /   {strategy}   /   cap {limit}", 21, INK)
            label(left+651, y+34, f"{count}/{len(group)} 到达", f"{count}/{len(group)} reached", 21, color, "rm")
            panel = view.background.copy()
            pen = ImageDraw.Draw(panel)
            for r in group:
                line = [view.pixel(p) for p in [r["start"], *r["track"]]]
                line_color = seed_colors[int(r["seed"])]
                if len(line) > 1:
                    pen.line(line, fill=line_color, width=3)
                x, h = line[-1]
                pen.ellipse((x-5, h-5, x+5, h+5), fill=line_color, outline="white", width=1)
            x, h = view.pixel(group[0]["start"])
            pen.ellipse((x-6, h-6, x+6, h+6), fill=INK, outline="white", width=2)
            x, h = view.pixel(group[0]["goal"])
            radius = view.scale*float(group[0]["arrival_radius_m"])
            pen.ellipse((x-radius, h-radius, x+radius, h+radius), outline="#d23429", width=2)
            image.paste(panel, (left+335-view.size[0]//2, y+202-view.size[1]//2))
            draw.line((left+15, y+351, left+655, y+351), fill="#d5dee6")
            err = mean(float(r["actual_remaining_m"]) for r in group if r["actual_remaining_m"])
            contacts = sum(r["contact"] == "True" for r in group)
            falls = sum(r["fallen"] == "True" for r in group)
            label(left+19, y+382, f"平均末距   {err:.3f} m        有接触   {contacts} 组        跌倒   {falls} 组",
                  f"Mean stop error   {err:.3f} m       Contacts   {contacts}       Falls   {falls}", 20, INK)
            turn = mean(float(r["yaw_rad_per_m"]) for r in group if r["yaw_rad_per_m"])
            tilt = mean(float(r["rms_tilt_deg"]) for r in group if r["rms_tilt_deg"])
            label(left+19, y+421, f"平均航向变化   {turn:.3f} rad/m        平均机身倾角 RMS   {tilt:.2f}°",
                  f"Heading change   {turn:.3f} rad/m       RMS tilt   {tilt:.2f}°", 18)
            durations = "  /  ".join(f"{float(r['elapsed_s']):.1f}" for r in group)
            label(left+19, y+453, f"各次结束时刻   {durations} s", f"End times   {durations} s", 16)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        image.save(stream, format="PNG")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    chart(args.csv, args.out)


if __name__ == "__main__":
    main()
