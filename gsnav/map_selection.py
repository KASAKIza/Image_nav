"""Prepare the course scan archives for use in the simulator."""
import json
from pathlib import Path
from shutil import copyfileobj
from zipfile import ZipFile

from ..configuration import DEFAULT_CONFIG, load_config


COURSE_MAPS = {
    "曹西501": ("classroom", "曹西501-GS_ply_zup.ply"),
    "中庭11": ("atrium", "中庭11_ply_zup.ply"),
    "走廊11": ("corridor", "走廊11_ply_zup.ply"),
}


def prepare_course_map(name):
    key, member = COURSE_MAPS[name]
    root = DEFAULT_CONFIG.parent.parent
    archive_path = root / "assets/new_map.zip"
    cache = root / "runs/new_maps"
    cache.mkdir(parents=True, exist_ok=True)
    ply = cache / f"{key}.ply"
    config_path = cache / f"{key}.json"
    with ZipFile(archive_path) as archive:
        size = archive.getinfo(member).file_size
        if not ply.is_file() or ply.stat().st_size != size:
            pending = ply.with_suffix(".partial")
            with archive.open(member) as source, pending.open("wb") as output:
                copyfileobj(source, output)
            pending.replace(ply)

    config = load_config(DEFAULT_CONFIG)
    config["map"].update(ply=str(ply), source_up="z", floor_source="auto")
    config["prepared"] = str(cache / key)
    contents = json.dumps(config, indent=2) + "\n"
    if not config_path.exists() or config_path.read_text(encoding="utf-8") != contents:
        config_path.write_text(contents, encoding="utf-8")
    from .atlas import main as prepare
    prepare(["--config", str(config_path),
             "--spacing", str(config["database"]["spacing_m"]),
             "--yaw-views", str(config["database"]["yaw_views"])])
    return config_path
