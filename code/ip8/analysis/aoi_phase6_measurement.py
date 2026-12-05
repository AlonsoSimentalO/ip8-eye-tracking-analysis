"""Extend Phase 4 perturbation checks to each AOI and the specified unions."""
from pathlib import Path
import numpy as np
import pandas as pd
from ip8.analysis.aoi_phase4 import cumulative_visible, inside_view, visibility_clock
from ip8.analysis.event_gate_report import records
from ip8.analysis.preparation import write_table
from ip8.features.aoi import polygon_at
from ip8.features.episodes import learning_arrays
from ip8.features.spatial import fuse, support_weights
from ip8.io.studio_aoi import read_studio_aois
from ip8.io.tables import load_json, write_json
from ip8.provenance.store import fingerprint
from ip8.studies import Study


def union_clock(clocks):
    edges = np.unique(np.concatenate([c[0] for c in clocks]))
    midpoint = (edges[1:]+edges[:-1])/2
    mask = np.logical_or.reduce([c[1][np.searchsorted(c[0],midpoint,side="right")-1] for c in clocks])
    return edges, mask, np.r_[0,np.cumsum(np.diff(edges)*mask)]


def run(root, out, cfg):
    pilot = load_json(root/"configs/studies/ismini_aoi_pilot.json")
    phase4 = root/cfg["phase4"]
    inputs = {}

    def track(path):
        inputs[path.relative_to(root).as_posix()] = fingerprint(path)
        return path

    track(root/"configs/studies/ismini_aoi_pilot.json")
    imagery = root/pilot["imagery"]
    links = pd.read_parquet(track(imagery/"all_movie_interval_linkage.parquet")).set_index("media_interval_id")
    movies = pd.read_parquet(track(imagery/"movie_probes.parquet")).set_index("file")
    registry = pd.read_parquet(track(root/cfg["scores"]/"Strict/episode_registry.parquet"))
    definitions = {s:read_studio_aois(track(root/p)) for s,p in pilot["definitions"].items()}
    registry = registry[registry.stimulus.isin(definitions)]
    offsets = [(round(ms*1000),0,0) for ms in pilot["temporal_offsets_ms"]] + [
        (0,x,y) for x,y in pilot["spatial_offsets_px"] if x or y]
    cache, rows = {}, []
    study = Study(root,"ismini")
    for i,(episode,recording,data) in enumerate(learning_arrays(study,records(registry),track),1):
        key = episode["media_interval_id"]
        stimulus = episode["stimulus"]
        link = links.loc[key]
        if link.RecordingId!=episode["recording_id"] or link.stimulus!=stimulus+".avi":
            raise ValueError("Native/media identity mismatch")
        movie = movies.loc[link.FileName]
        end = round(movie.source_duration_s*1e6)
        width,height = [recording.geometry[k] for k in ["display_width_px","display_height_px"]]
        offset = -np.array([link.media_x_px,link.media_y_px])
        rect = (max(0,offset[0]),max(0,offset[1]),min(offset[0]+width,movie.source_width),
                min(offset[1]+height,movie.source_height))
        objects = definitions[stimulus]
        groups = cfg["groups"].get(stimulus,{})
        cache_key = (stimulus,*rect)
        if cache_key not in cache:
            clocks = {o["name"]:visibility_clock(o,rect,end,1000) for o in objects}
            clocks.update({name:union_clock([clocks[member] for member in members]) for name,members in groups.items()})
            cache[cache_key] = clocks
        clocks = cache[cache_key]
        t = data["recording_time_us"]
        weights,_ = support_weights(t,episode["start_us"],episode["stop_us"])
        movie_start = int(link.movie_start_us)
        start = max(0,movie_start)
        stop = min(end,movie_start+episode["stop_us"]-episode["start_us"])
        mt = t-episode["start_us"]+movie_start
        begin,finish = np.maximum(mt,start),np.minimum(mt+weights,stop)
        domain = finish>begin
        begin,finish,mt = begin[domain],finish[domain],mt[domain]
        views = {}
        for policy,code in pilot["policies"].items():
            xy,_,on_screen,_,_ = fuse(data,recording.geometry,max_validity=code)
            xy = xy[domain]*[width,height]+offset
            valid = on_screen[domain] & (xy[:,0]>=rect[0]) & (xy[:,0]<=rect[2]) & (xy[:,1]>=rect[1]) & (xy[:,1]<=rect[3])
            views[policy] = (xy,valid)
        for shift in dict.fromkeys(s for s,_,_ in offsets):
            shifts = [(x,y) for s,x,y in offsets if s==shift]
            times = mt+shift
            time_ok = (times>=start)&(times<stop)
            local_weights = {}
            for name,clock in clocks.items():
                native_weights = cumulative_visible(clock,np.clip(finish+shift,start,stop))-cumulative_visible(clock,np.clip(begin+shift,start,stop))
                local_weights[name] = native_weights if shift==0 else np.where(time_ok,native_weights,0)
            hits = {}
            for obj in objects:
                name = obj["name"]
                test = np.flatnonzero(local_weights[name]>0)
                if len(test):
                    poly,active = polygon_at(obj,times[test])
                for policy,(xy,valid) in views.items():
                    for dx,dy in shifts:
                        hit = np.zeros(len(mt),bool)
                        if len(test):
                            hit[test] = active & valid[test] & inside_view(poly,xy[test]+[dx,dy],rect)
                        hits[name,policy,dx,dy] = hit
            for policy,(_,valid) in views.items():
                for dx,dy in shifts:
                    for name,members in groups.items():
                        hits[name,policy,dx,dy] = np.logical_or.reduce([hits[m,policy,dx,dy] for m in members])
                    for name,clock in clocks.items():
                        weight = local_weights[name]
                        obs = float(weight[valid].sum()/1e6)
                        dwell = float(weight[hits[name,policy,dx,dy]].sum()/1e6)
                        full = float((cumulative_visible(clock,stop)-cumulative_visible(clock,start))/1e6)
                        if not 0<=dwell<=obs+1e-10:
                            raise ValueError("Dwell outside observed visibility")
                        rows.append({"media_interval_id":key,"stimulus":stimulus,"policy":policy,"aoi_name":name,
                            "aoi_id":stimulus+":"+name,"family":"union" if name in groups else "object",
                            "shift_us":shift,"dx_px":dx,"dy_px":dy,"dwell_fraction":dwell/obs if obs else None,
                            "visible_seconds":full,"observed_visible_seconds":obs,
                            "dwell_seconds":dwell if obs else None})
        if i%10==0:
            print(f"AOI robustness measured {i}/161 episodes",flush=True)
    frame = pd.DataFrame(rows)
    expected = (161*17+81*2)*2*len(offsets)
    if len(frame)!=expected:
        raise ValueError("Incomplete perturbation ledger")
    nominal = frame.query("shift_us==0 and dx_px==0 and dy_px==0 and family=='object'")
    max_error = 0.
    for policy in pilot["policies"]:
        src = pd.read_parquet(track(phase4/policy/"dwell.parquet"))
        paired = src.merge(nominal[nominal.policy==policy],on=["media_interval_id","aoi_id"],validate="one_to_one")
        if len(paired)!=2737:
            raise ValueError("Missing Phase 4 nominal reconciliation")
        for col in ["dwell_fraction","visible_seconds","observed_visible_seconds","dwell_seconds"]:
            if not np.allclose(paired[col+"_x"],paired[col+"_y"],atol=1e-10,rtol=0,equal_nan=True):
                raise ValueError(f"Phase 4 nominal mismatch in {col}")
            max_error = max(max_error,float((paired[col+"_x"]-paired[col+"_y"]).abs().max()))
    if not all(fingerprint(root/p)==old for p,old in inputs.items()):
        raise ValueError("Measurement inputs changed")
    write_table(out/"all_perturbations",records(frame))
    write_json(out/"measurement_inputs.json",inputs)
    write_json(out/"measurement_check.json",{"max_phase4_nominal_error":max_error,"perturbation_rows":len(frame)})
    return frame
