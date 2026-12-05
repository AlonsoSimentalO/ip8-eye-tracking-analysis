"""Outcome-blind Ismini questionnaire-frame and dynamic-polygon review."""

from io import BytesIO
from pathlib import Path
import subprocess
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image
from pypdf import PdfReader
from matplotlib.patches import Polygon

from ip8.analysis.aoi_phase4 import visibility_clock
from ip8.features.aoi import polygon_at
from ip8.io.studio_aoi import read_studio_aois
from ip8.visualization.phase4 import setup


FPS = 8
RECT = (320, 180, 1600, 900)


def decode(source):
    raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', str(source), '-an', '-vf',
                                   f'fps={FPS}:start_time=0,scale=240:135', '-threads', '1',
                                   '-pix_fmt', 'rgb24', '-f', 'rawvideo', 'pipe:1'])
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, 135, 240, 3)


def routes(root, out, cfg, media, track):
    imagery = root / media['imagery'] / 'all_movie_interval_linkage.parquet'
    track(imagery)
    mapping = pd.read_parquet(imagery)[['stimulus', 'FileName']].drop_duplicates()
    mapping = mapping[mapping.stimulus.str.fullmatch(r'P[12]M\.avi|P1R\.avi', na=False)]
    frames = {}
    for row in mapping.itertuples():
        file = root / 'Ismini/data/ismini_original_data/Movies' / row.FileName
        track(file)
        frames[row.stimulus[:3]] = decode(file)
    archives = list((root / 'ResourcesFrom13Nov').glob('DocumentsForHandover*.zip'))
    if len(archives) != 1:
        raise ValueError('Handover questionnaire archive is ambiguous')
    track(archives[0])
    plt, save = setup(out)
    evidence = []
    with ZipFile(archives[0]) as archive:
        for stimulus in ('P1M', 'P2M'):
            filename, = [name for name in archive.namelist() if name.endswith(f'/AllConditions/{stimulus}.pdf')]
            de_file, = [name for name in archive.namelist() if name.endswith(f'/AllConditions/{stimulus} - DE.pdf')]
            pdf = PdfReader(BytesIO(archive.read(filename)))
            de = PdfReader(BytesIO(archive.read(de_file)))
            video = frames[stimulus]
            # Equal crops and contrast normalization reduce PDF/video encoding differences.
            mon = video[:, ::3, ::3].mean(axis=3).astype(np.float32).reshape(len(video), -1)
            mon -= mon.mean(axis=1, keepdims=True)
            norms = np.maximum(np.linalg.norm(mon, axis=1), 1e-12)
            fig, axes = plt.subplots(7, 5, figsize=(13, 12))
            motion_fig, motion_axes = plt.subplots(7, 5, figsize=(13, 12))
            for item, row in enumerate(axes, 1):
                page = pdf.pages[item + 7]
                original, = [x.image for x in page.images if x.image.size == (1920, 1080)]
                image = np.asarray(original.convert('RGB').resize((240, 135)))
                q = image[::3, ::3].mean(axis=2).astype(np.float32).ravel()
                q -= q.mean()
                score = (mon @ q) / (norms * np.linalg.norm(q))
                best = int(np.argmax(score))
                remote = np.abs(np.arange(len(video)) - best) >= 2 * FPS
                matches = []
                for dpage, d in enumerate(de.pages, 1):
                    text = d.extract_text()
                    if f'Bilder {item}' not in ' '.join(text.split()) or 'Geradeaus' not in text:
                        continue
                    for obj in d.images:
                        if obj.image.size != (1920,1080):
                            continue
                        vec = np.asarray(obj.image.convert('RGB').resize((240,135)))[::3,::3].mean(axis=2).ravel()
                        vec -= vec.mean()
                        matches.append((float(vec @ q / (np.linalg.norm(vec)*np.linalg.norm(q))),dpage,obj.name))
                if not matches or max(matches)[0] < .95:
                    raise ValueError(f'English and German prompt images did not align: {stimulus} {item}')
                de_match,de_page,de_image = max(matches)
                evidence.append(dict(stimulus=stimulus, item=item, pdf_file=filename, pdf_page=item+8,
                                     video_time_s=best/FPS, normalized_similarity=score[best],
                                     best_similarity_outside_2s=score[remote].max(), de_file=de_file, de_page=de_page,
                                     de_prompt_similarity=de_match, de_image=de_image,
                                     direction=cfg['turns']['direction_from_movie_only'][stimulus][item-1]))
                row[0].imshow(image)
                row[0].set_title(f'Item {item} | form')
                for ax, shift in zip(row[1:], (-1.0, 0, 1.25, 2.5)):
                    number = np.clip(best + round(shift * FPS), 0, len(video)-1)
                    ax.imshow(video[number])
                    ax.set_title(f'{number/FPS:.2f} s')
                for ax in row:
                    ax.axis('off')
                for ax, shift in zip(motion_axes[item-1], (2.5,3.5,4.5,5.5,6.5)):
                    number = np.clip(best + round(shift*FPS),0,len(video)-1)
                    ax.imshow(video[number])
                    ax.set_title(f'{item} | {number/FPS:.2f} s')
                    ax.axis('off')
            fig.suptitle(stimulus + ' | Immediate recall questionnaire and independently matched video frames')
            save(fig, stimulus + '_turn_frame_matches')
            motion_fig.suptitle(stimulus + ' | Camera direction after each matched approach')
            save(motion_fig, stimulus + '_turn_directions')
    visual = []
    for stimulus, names in [('P1M', cfg['targets']), ('P2M', [cfg['facade_comparison']['P2M']])]:
        definition = root / media['definitions'][stimulus]
        track(definition)
        obj = {aoi['name']: aoi for aoi in read_studio_aois(definition)}
        for name in names:
            time, mask, _ = visibility_clock(obj[name], RECT, len(frames[stimulus])*1_000_000//FPS, 1000)
            tick = np.arange(len(frames[stimulus])) * (1_000_000 // FPS)
            selected = np.flatnonzero(mask[np.clip(np.searchsorted(time, tick, 'right')-1, 0, len(mask)-1)])[::2]
            vertices, _ = polygon_at(obj[name], tick[selected])
            route = stimulus[:2]
            variants = (stimulus, 'P1R') if route=='P1' else (stimulus,)
            visual.extend(dict(stimulus=stimulus,aoi=name,frame=int(i),seconds=float(i/FPS)) for i in selected)
            from matplotlib.backends.backend_pdf import PdfPages
            with PdfPages(out / 'figures' / f'{route}_{name}_visible_sequence.pdf') as pdf:
                for start in range(0, len(selected), 15):
                    fig, axes = plt.subplots(5, 6, figsize=(15, 7.8))
                    fig.suptitle(f'{route} {name} | '+ ', '.join(variants) + ' over visible intervals')
                    flat = iter(axes.ravel())
                    for i, poly in zip(selected[start:start+15], vertices[start:start+15]):
                        for render in variants:
                            ax = next(flat)
                            ax.imshow(frames[render][min(i, len(frames[render])-1)])
                            ax.add_patch(Polygon(poly / 8, fill=False, color='#ffad40', linewidth=1.2))
                            ax.set(xlim=(40,200), ylim=(112.5,22.5), title=f'{i/FPS:.2f} s | {render[-1]}')
                            ax.axis('off')
                    for ax in flat:
                        ax.axis('off')
                    fig.tight_layout()
                    pdf.savefig(fig)
                    if start == 0:
                        fig.savefig(out / 'figures' / f'{route}_{name}_visible_sequence.png', dpi=125)
                    plt.close(fig)
    return pd.DataFrame(evidence), pd.DataFrame(visual), frames
