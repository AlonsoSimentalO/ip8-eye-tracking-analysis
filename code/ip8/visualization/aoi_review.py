"""Create a source-frame review atlas for the supplied Ismini AOIs."""
import argparse
from fractions import Fraction
from io import BytesIO
from pathlib import Path
import re
import subprocess

import numpy as np
from PIL import Image, ImageDraw
from ip8.io.studio_aoi import read_studio_aois
from ip8.io.tables import load_json, write_csv
from ip8.provenance.store import fingerprint, finish_run, new_run
from ip8.visualization.phase4 import setup


def select_frame(obj, last_frame_seconds, width, height, viewport):
    """Choose an active keyframe with the largest visible polygon footprint."""
    left, top, right, bottom = (int(v/4) for v in viewport)
    candidates = []
    for frame in obj["keyframes"]:
        if not frame["active"] or frame["time_us"] > last_frame_seconds * 1e6:
            continue
        mask = Image.new("1", (width//4, height//4))
        ImageDraw.Draw(mask).polygon([tuple(v/4 for v in point) for point in frame["vertices"]], fill=1)
        full = np.asarray(mask)
        candidates.append((int(full[top:bottom, left:right].sum()), int(full.sum()), frame))
    return max(candidates, key=lambda candidate: candidate[:2])


def extract(ffmpeg, movie, seconds):
    process = subprocess.run(
        [str(ffmpeg), "-hide_banner", "-loglevel", "info", "-copyts", "-ss", f"{seconds:.6f}",
         "-i", str(movie), "-an", "-vf", "showinfo", "-frames:v", "1",
         "-c:v", "png", "-threads", "1", "-f", "image2pipe", "pipe:1"],
        capture_output=True, check=True,
    )
    match = re.search(rb"\bn:\s*0\s+pts:.*?pts_time:([0-9.]+)", process.stderr)
    if match is None:
        raise ValueError("Could not read the displayed frame timestamp")
    with Image.open(BytesIO(process.stdout)) as image:
        return np.array(image.convert("RGB")), float(match[1])


def run(root, out):
    plt, _ = setup(out)
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.patches import Polygon, Rectangle
    import pandas as pd

    cfg = load_json(root/"configs/studies/ismini_aoi_pilot.json")
    ffmpeg = Path(load_json(root/"configs/tools.local.json")["ffprobe"]).with_name("ffmpeg.exe")
    links = pd.read_parquet(root/cfg["imagery"]/"all_movie_interval_linkage.parquet")
    probes = pd.read_parquet(root/cfg["imagery"]/"movie_probes.parquet").set_index("file")
    entries, sources = [], {}
    for stimulus, definition in cfg["definitions"].items():
        target = out/stimulus
        target.mkdir()
        link = links[links.stimulus == stimulus+".avi"]
        media = link[["FileName","media_x_px","media_y_px"]].drop_duplicates()
        if len(media) != 1:
            raise ValueError(f"Ambiguous source for {stimulus}")
        row = media.iloc[0]
        movie = root/"Ismini/data/ismini_original_data/Movies"/row.FileName
        probe = probes.loc[row.FileName]
        width, height = int(probe.source_width), int(probe.source_height)
        last_frame_seconds = float((int(probe.frames)-1)/Fraction(probe.fps))
        x, y = int(-row.media_x_px), int(-row.media_y_px)
        viewport = (x,y,x+1280,y+720)
        definition = root/definition
        for path in [movie, definition]:
            sources[path] = fingerprint(path)
        panels = []
        for obj in read_studio_aois(definition):
            visible_area, _, frame = select_frame(obj,last_frame_seconds,width,height,viewport)
            seconds = frame["time_us"]/1e6
            rgb, pts = extract(ffmpeg,movie,seconds)
            if abs(pts-seconds) > .05:
                raise ValueError(f"Frame more than 50 ms from the annotation at {seconds}")
            name = obj["name"]
            image_path = target/(name+".png")
            title = f"{stimulus}:{name}   ·   keyframe {seconds:.3f} s   ·   video frame {pts:.3f} s"
            if visible_area == 0:
                title += "\nPolygon outside the reference viewport at this keyframe"
            panel = (rgb,frame["vertices"],title)
            panels.append(panel)
            fig, ax = plt.subplots(figsize=(13,7.5))
            draw(ax,panel,viewport,Polygon,Rectangle)
            fig.tight_layout()
            fig.savefig(image_path,dpi=150)
            plt.close(fig)
            entries.append({"stimulus":stimulus,"aoi_label":name,"keyframe_seconds":seconds,
                "video_frame_seconds":pts,"inside_viewport_at_review_resolution":bool(visible_area),
                "movie_file":row.FileName,"definition_file":definition.relative_to(root).as_posix(),
                "png":image_path.relative_to(out).as_posix()})
        if len(panels) != 17:
            raise ValueError("Expected 17 original labels per stimulus")
        with PdfPages(out/(stimulus+"_AOI_atlas.pdf")) as pdf:
            for start in range(0,len(panels),4):
                fig, axes = plt.subplots(2,2,figsize=(16,10))
                page = panels[start:start+4]
                for ax,panel in zip(axes.flat,page):
                    draw(ax,panel,viewport,Polygon,Rectangle)
                for ax in list(axes.flat)[len(page):]:
                    ax.axis("off")
                fig.suptitle(f"{stimulus}  |  Magenta AOI polygon  ·  Cyan reference viewport",fontsize=16)
                fig.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)
    for path, fp in sources.items():
        if fingerprint(path) != fp:
            raise ValueError("Source file changed during illustration")
    for entry in entries:
        with Image.open(out/entry["png"]) as image:
            image.verify()
    write_csv(out/"frames.csv",entries)
    lines = ["# Ismini AOI review atlas", "",
             "One active supplied keyframe per original label. The selection favors the largest polygon",
             "footprint inside the reference viewport. When all candidates are outside the viewport,",
             "the largest footprint in the full source frame is shown. Magenta marks the AOI and cyan",
             "marks the reference viewport. Titles give the annotation time and decoded frame time.",
             "The figures show stimulus geometry for visual identification.", ""]
    for stimulus in cfg["definitions"]:
        lines += [f"## {stimulus}", "", f"[Open PDF atlas]({stimulus}_AOI_atlas.pdf)", ""]
        lines += [f"- [{e['aoi_label']} at {e['keyframe_seconds']:.3f} s]({e['png']})"
                  for e in entries if e["stimulus"]==stimulus]
        lines.append("")
    lines.append("[Frame timestamps and source files](frames.csv).")
    (out/"README.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return {"screenshots":len(entries),"atlases":2,
            "max_frame_delta_ms":1000*max(abs(e["keyframe_seconds"]-e["video_frame_seconds"]) for e in entries)}


def draw(ax,panel,viewport,Polygon,Rectangle):
    rgb, vertices, title = panel
    ax.imshow(rgb)
    polygon = Polygon(vertices,closed=True,facecolor=(1,0,1,.15),edgecolor="#ff36df",linewidth=2.2)
    ax.add_patch(polygon)
    x,y,right,bottom = viewport
    ax.add_patch(Rectangle((x,y),right-x,bottom-y,fill=False,edgecolor="#00e9ff",linestyle="--",linewidth=1.4))
    ax.set_xlim(0,rgb.shape[1])
    ax.set_ylim(rgb.shape[0],0)
    ax.set_title(title,fontsize=10)
    ax.axis("off")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True)
    args = parser.parse_args()
    root = Path.cwd()
    out = new_run(root,"ismini","aoi-review-atlas",args.output)
    try:
        result = run(root,out)
        finish_run(out,result)
    except Exception as error:
        finish_run(out,{"error":str(error)},"failed")
        raise
    print(result)


if __name__ == "__main__":
    main()
