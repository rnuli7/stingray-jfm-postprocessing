#!/usr/bin/env python3
"""Screen one small rotation log; no H5 fields or plotting dependencies."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def matrix(row,prefix="r"):
    return np.array([row[f"{prefix}{i}{j}"] for i in range(1,4) for j in range(1,4)]).reshape(3,3)


def proper(r):
    u,_,v=np.linalg.svd(r)
    return u@np.diag([1.,1.,np.linalg.det(u@v)])@v


def vector(row,columns):
    return np.array([row[c] for c in columns])


def rate(r0,r1,dt):
    q0,q1=proper(r0).T,proper(r1).T
    return Rotation.from_matrix(q1@q0.T).as_rotvec()/dt


def fit(observed,predicted):
    observed,predicted=np.asarray(observed),np.asarray(predicted)
    energy=float(np.sum(predicted**2))
    norm=float(np.linalg.norm(observed))
    if energy<1.e-18 or norm<1.e-12:
        return dict(gain=None,unit_relative_error=None,fitted_relative_residual=None)
    gain=float(np.sum(observed*predicted)/energy)
    return dict(gain=gain,unit_relative_error=float(np.linalg.norm(observed-predicted)/norm),
                fitted_relative_residual=float(np.linalg.norm(observed-gain*predicted)/norm))


def analyze(path,expected_steps=None):
    with Path(path).open() as stream:
        rows=[{k:float(v) for k,v in row.items()} for row in csv.DictReader(stream)]
    if not rows or not all(np.isfinite(list(row.values())).all() for row in rows):
        raise ValueError("Empty log or nonfinite logged state")
    groups={}
    for row in rows:
        groups.setdefault(int(row["n"]),[]).append(row)
    integers=sorted(groups)
    if integers!=list(range(integers[0],integers[-1]+1)):
        raise ValueError("Nonconsecutive physical steps in log")
    steps=[]; geom=[]; body=[]; lab=[]; observed_v=[]; predicted_v=[]
    visit_geom=[]; visit_body=[]; visit_lab=[]; orth=[]; det=[]
    max_geometry_mismatch=0.
    excluded=[]
    first_invalid_timestep=None
    for n,group in groups.items():
        starts=[r for r in group if r["stage"]==0]
        ends=[r for r in group if r["stage"]==3]
        if len(starts)!=1 or len(ends)!=1:
            raise ValueError(f"Step {n} lacks unique initial/final state")
        a,b=starts[0],ends[0]
        dt=a["dt"]
        if any(abs(r["dt"]-dt)>1e-12*max(1.,abs(dt)) or abs(r["t"]-a["t"])>1e-12*max(1.,abs(a["t"])) for r in group):
            raise ValueError(f"Step {n} has inconsistent times or dt")
        if dt<=0 and first_invalid_timestep is None:
            first_invalid_timestep=n
        if first_invalid_timestep is not None:
            excluded.append(dict(n=n,t=a["t"],dt=dt,
                                 reason="nonpositive_dt" if dt<=0 else "after_first_nonpositive_dt"))
            continue
        pairs=[]
        for iteration in sorted({int(r["iteration"]) for r in group if r["stage"]==1}):
            before=[r for r in group if r["stage"]==1 and int(r["iteration"])==iteration]
            after=[r for r in group if r["stage"]==2 and int(r["iteration"])==iteration]
            if len(before)!=1 or len(after)!=1:
                raise ValueError(f"Step {n}: unmatched geometry visit")
            pairs.append((before[0],after[0]))
        if not pairs or len(pairs)!=int(b["iteration"]):
            raise ValueError(f"Step {n}: actual geometry count does not match final iteration")
        ra,rb=matrix(a),matrix(b)
        wa=vector(a,["omega_x","omega_y","omega_z"])
        wb=vector(b,["omega_x","omega_y","omega_z"])
        geometric=rate(ra,rb,dt)
        predicted_body=.5*(proper(ra).T@wa+proper(rb).T@wb)
        predicted_lab=.5*(wa+wb)
        geom.append(geometric);body.append(predicted_body);lab.append(predicted_lab)
        observed_v.append((vector(b,["cx","cy","cz"])-vector(a,["cx","cy","cz"]))/dt)
        predicted_v.append(.5*(vector(a,["ux","uy","uz"])+vector(b,["ux","uy","uz"])))
        for r in group:
            rr=matrix(r)
            orth.append(float(np.linalg.norm(rr@rr.T-np.eye(3))))
            det.append(float(np.linalg.det(rr)))
        for before,after in pairs:
            r0,r1=matrix(before),matrix(after)
            w0=vector(before,["omega_x","omega_y","omega_z"])
            w1=vector(after,["omega_x","omega_y","omega_z"])
            visit_geom.append(rate(r0,r1,dt))
            visit_body.append(.5*(proper(r0).T@w0+proper(r1).T@w1))
            visit_lab.append(.5*(w0+w1))
            rg=matrix(after,"geometry_r")
            max_geometry_mismatch=max(max_geometry_mismatch,float(np.linalg.norm(rg-r0)))
        last_geometry=matrix(pairs[-1][1],"geometry_r")
        gap=float(np.linalg.norm(Rotation.from_matrix(proper(rb).T@proper(last_geometry)).as_rotvec()))
        f=fit([geometric],[predicted_body])
        steps.append(dict(n=n,t=a["t"],dt=dt,coupling_visits=len(pairs),omega_norm=float(np.linalg.norm(wb)),
                          body_assumed_step_gain=f["gain"],body_assumed_unit_relative_error=f["unit_relative_error"],
                          geometry_to_saved_angle_rad=gap))
    if not steps:
        raise ValueError("No valid positive-timestep prefix remains; inspect the output clock before rerunning")
    body_fit=fit(geom,body);lab_fit=fit(geom,lab)
    candidates=[("body",body_fit),("lab",lab_fit)]
    usable=[pair for pair in candidates if pair[1]["fitted_relative_residual"] is not None]
    best_frame,best=min(usable,key=lambda pair:pair[1]["fitted_relative_residual"]) if usable else (None,body_fit)
    visits=np.array([r["coupling_visits"] for r in steps])
    per_visit_body=fit(visit_geom,visit_body)
    per_visit_lab=fit(visit_geom,visit_lab)
    per_visit=per_visit_body if best_frame=="body" else per_visit_lab
    status="INCONCLUSIVE"
    reason="Angular signal or iteration-count separation is insufficient."
    if max(orth)>.05 or max(abs(np.array(det)-1))>.05:
        reason="Raw matrices are not sufficiently close to proper rotations; inspect before interpreting gains."
    elif expected_steps is not None and len(groups)!=expected_steps:
        reason=f"Only {len(groups)} of {expected_steps} expected steps were logged."
    elif len(steps)<5:
        reason="Fewer than five valid positive-timestep steps remain."
    elif best["gain"] is not None and np.median(visits)>=2:
        if (best["gain"]>1.5 and best["fitted_relative_residual"]<.1
            and abs(best["gain"]-float(np.median(visits)))<.2
            and per_visit["gain"] is not None and abs(per_visit["gain"]-1)<.05
            and per_visit["unit_relative_error"]<.1):
            status="MULTIPLE_ADVANCE_DETECTED"
            reason="Geometry rotates substantially faster than the reported angular velocity within one physical step."
        elif abs(best["gain"]-1)<.03 and best["unit_relative_error"]<.05:
            status="NO_MULTIPLE_ADVANCE_DETECTED"
            reason="The one-step orientation rate approximately matches the reported angular velocity despite multiple coupling visits."
    timing_warning=(f"Excluded step {first_invalid_timestep} and every later step after a nonpositive DT; "
                    "rotation fits use only the earlier valid prefix.") if excluded else None
    summary=dict(status=status,reason=reason,physical_steps=len(steps),expected_steps=expected_steps,
                 summarizer_version=2,input_log=str(Path(path).resolve()),
                 input_log_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                 logged_physical_steps=len(groups),excluded_physical_steps=len(excluded),excluded_steps=excluded,
                 analyzed_step_range=[steps[0]["n"],steps[-1]["n"]],
                 analyzed_time_range=[steps[0]["t"]-steps[0]["dt"],steps[-1]["t"]],timing_warning=timing_warning,
                 coupling_visits_min=int(visits.min()),coupling_visits_median=float(np.median(visits)),coupling_visits_max=int(visits.max()),
                 angular_velocity_norm_max=float(max(r["omega_norm"] for r in steps)),
                 step_fit_body_assumed=body_fit,step_fit_lab_assumed=lab_fit,best_fitting_reported_frame=best_frame,
                 per_visit_fit_body_assumed=per_visit_body,per_visit_fit_lab_assumed=per_visit_lab,
                 translation_fit=fit(observed_v,predicted_v),raw_orthogonality_error_max=max(orth),
                 raw_determinant_min=min(det),raw_determinant_max=max(det),
                 geometry_matrix_vs_preupdate_max=max_geometry_mismatch,
                 geometry_to_saved_angle_max_rad=max(r["geometry_to_saved_angle_rad"] for r in steps),
                 scope="quick numerical screen; not a validation of all motion physics or a confirmed angular-velocity convention")
    return summary,steps


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--log",required=True,type=Path)
    p.add_argument("--output-dir",required=True,type=Path)
    p.add_argument("--expected-steps",type=int)
    p.add_argument("--manifest",type=Path)
    a=p.parse_args()
    expected=a.expected_steps
    if a.manifest:
        expected=json.loads(a.manifest.read_text())["steps"]
    summary,steps=analyze(a.log,expected)
    a.output_dir.mkdir(parents=True,exist_ok=True)
    (a.output_dir/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    with (a.output_dir/"step_metrics.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(steps[0]))
        writer.writeheader();writer.writerows(steps)
    text=f"{summary['status']}\n{summary['reason']}\n\n"
    text+=f"Physical steps: {summary['physical_steps']} analyzed / {summary['logged_physical_steps']} logged; coupling visits/step: {summary['coupling_visits_median']:g} (median)\n"
    if summary["timing_warning"]:
        text+=f"TIMING WARNING: {summary['timing_warning']}\n"
    for name in ("step_fit_body_assumed","step_fit_lab_assumed","per_visit_fit_body_assumed","translation_fit"):
        text+=f"{name}: {summary[name]}\n"
    text+=f"Raw matrix orthogonality error max: {summary['raw_orthogonality_error_max']:.6g}\n"
    text+=f"Raw determinant range: {summary['raw_determinant_min']:.9g} to {summary['raw_determinant_max']:.9g}\n"
    text+="\nA gain near the coupling count indicates repeated advancement. A small geometry/saved-state gap may be a stage lag; inspect the log.\n"
    (a.output_dir/"summary.txt").write_text(text)
    print(text)


if __name__=="__main__":
    main()
