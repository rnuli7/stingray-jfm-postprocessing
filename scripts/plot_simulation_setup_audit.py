#!/usr/bin/env python3
"""Render the archived grid, placement, trajectory and cycle audit."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull

from stingray_pp.h5_diagnostics.grid import read_grid_in


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--audit-root",type=Path,default=Path("output/simulation_setup_audit"))
    a=p.parse_args()
    root=a.audit_root
    s=pd.read_csv(root/"metadata/case_setup_summary.csv")
    colors=dict(inline="#333333",amp="#b54a2a",phase="#316e9a",freq_v2="#8752a1")
    fig,axes=plt.subplots(1,3,figsize=(15,4.4),constrained_layout=True)
    for row in s.itertuples():
        d=root/"archive_inputs"/row.case
        k=pd.read_csv(d/"KINEMATICS.TXT",sep=r"\s+",header=None)
        # Kinematics records are single-line 16-column records.
        axes[0].plot(k[13],k[15],label=row.case,color=colors[row.case],lw=1.7)
        g=read_grid_in(d/"GRID.IN",(row.nx,row.ny,row.nz))
        axes[1].plot(g.z,g.dz,label=row.case,color=colors[row.case],lw=1.6,
                     ls="--" if row.case=="inline" else "-")
        axes[2].barh(row.case,row.base_cycles,color=colors[row.case],alpha=.75)
    d=root/"archive_inputs/amp"
    lines=[l for l in (d/"geom/fish.UCD").read_text().splitlines() if l.strip() and not l.startswith("#")]
    count=int(lines[0].split()[0])
    v=np.array([[float(t) for t in l.split()[1:4]] for l in lines[1:count+1]])
    footprint=np.column_stack((2.95+.4433-v[:,0]/1100,2.2-v[:,2]/1100))
    hull=ConvexHull(footprint)
    axes[0].fill(footprint[hull.vertices,0],footprint[hull.vertices,1],color="#777777",alpha=.3)
    axes[0].plot([0,4,4,0,0],[0,0,3.6,3.6,0],color="black",lw=1)
    axes[0].axhspan(0,.79636,color="#666666",alpha=.09)
    axes[0].axhspan(2.80364,3.6,color="#666666",alpha=.09)
    axes[0].annotate("Initial tail gap = 0.052 L",xy=(3.95,2.2),xytext=(1.5,3.3),arrowprops=dict(arrowstyle="->"),fontsize=9)
    axes[0].set(xlabel="Lab x",ylabel="Lab z",title="Archived COM paths and initial footprint",xlim=(-.05,4.05),ylim=(-.05,3.65))
    axes[0].set_aspect("equal")
    axes[0].legend(fontsize=8,loc="lower right")
    axes[1].set(xlabel="Lab z",ylabel="Local cell width Δz",title="Spanwise grid distribution",yscale="log")
    axes[1].legend(fontsize=8)
    axes[2].axvline(5,color="black",ls="--",lw=1,label="One joint-gait period")
    axes[2].axvline(10,color="#666666",ls=":",lw=1,label="Two joint-gait periods")
    axes[2].set(xlabel="Base periods elapsed",title="Archived record length",xlim=(0,10.5))
    axes[2].legend(fontsize=8,loc="upper right")
    for ax in axes:
        ax.spines[["right","top"]].set_visible(False)
    fig.suptitle("Previous power_fix runs — design evidence, not corrected-run performance",fontsize=12)
    for suffix in ("png","pdf"):
        fig.savefig(root/f"setup_audit_overview.{suffix}",dpi=200)
    surface_path=root/"metadata/surface_resolution.csv"
    if not surface_path.exists():
        surface_path=root/"metadata/surface_resolution.partial.csv"
    if surface_path.exists():
        surface=pd.read_csv(surface_path)
        fig,axes=plt.subplots(1,3,figsize=(14,4.2),constrained_layout=True)
        summaries=[]
        for case,group in surface.groupby("case",sort=False):
            first=group[group.offset_min_cells==1.].sort_values("time")
            clock=first.base_cycle.to_numpy()
            axes[0].plot(clock,np.minimum(first.x_lower_clearance,first.x_upper_clearance),"o-",ms=3,color=colors[case],label=case)
            axes[1].plot(clock,100*first.y_area_outside_fine_fraction,"o-",ms=3,color=colors[case])
            axes[1].plot(clock,100*first.z_area_outside_fine_fraction,"x--",ms=3,color=colors[case])
            bounds=group.groupby("frame_id").agg(clock=("base_cycle","first"),low=("dy_plus_p95","min"),high=("dy_plus_p95","max"))
            axes[2].fill_between(bounds.clock.to_numpy(),bounds.low.to_numpy(),bounds.high.to_numpy(),color=colors[case],alpha=.18)
            mid=group[group.offset_min_cells==1.5].sort_values("time")
            axes[2].plot(mid.base_cycle,mid.dy_plus_p95,"o-",ms=3,color=colors[case])
            healthy=group[~group.legacy_frequency_after_reported_onset]
            summaries.append(dict(case=case,frames=first.frame_id.nunique(),
                                  minimum_x_plane_clearance=float(np.minimum(first.x_lower_clearance,first.x_upper_clearance).min()),
                                  maximum_y_area_outside_fine=float(first.y_area_outside_fine_fraction.max()),
                                  maximum_z_area_outside_fine=float(first.z_area_outside_fine_fraction.max()),
                                  offset_stress_dy_plus_p95_min=float(healthy.dy_plus_p95.min()),
                                  offset_stress_dy_plus_p95_max=float(healthy.dy_plus_p95.max()),
                                  minimum_valid_sampling_area=float(group.valid_area_fraction.min())))
        for ax in axes:
            ax.axvline(5,color="black",ls=":",lw=1)
            ax.set_xlabel("Base periods elapsed")
            ax.spines[["top","right"]].set_visible(False)
        axes[0].set(title="Actual PSI-surface clearance",ylabel="Minimum distance to either x plane")
        axes[0].legend(fontsize=8)
        axes[1].set(title="Surface outside finest grid region",ylabel="Surface area (%)")
        axes[1].text(.03,.97,"Solid: y grid; dashed: z grid",transform=axes[1].transAxes,va="top",fontsize=8)
        axes[2].set(title="Fluid-side stress screen",ylabel="Area-95th-percentile Δy+ estimate")
        axes[2].text(.03,.97,"Shade: 1--2-cell offset sensitivity\nNot first-fluid-node y+",transform=axes[2].transAxes,va="top",fontsize=8)
        count=surface[["case","frame_id"]].drop_duplicates().shape[0]
        title="Archived surface survey" if surface_path.name=="surface_resolution.csv" else "Partial archived surface survey"
        fig.suptitle(f"{title} — {count} frames retrieved; offset stress is a screening estimate",fontsize=12)
        for suffix in ("png","pdf"):
            fig.savefig(root/f"surface_resolution_screen.{suffix}",dpi=200)
        pd.DataFrame(summaries).to_csv(root/"metadata/surface_resolution_summary.csv",index=False)


if __name__=="__main__":
    main()
