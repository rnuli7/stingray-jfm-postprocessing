# Flow event manifest

`flow_event_manifest.csv` is the common index for prescribed gait, reduced
vehicle/loading histories, HDF5 fields, and ParaView exports.

`flow_event_manifest_physics_ready.csv` contains only selections classified
`clean`. `flow_event_manifest_withheld.csv` retains transition and excluded
events for auditing; these rows must not be used as physical evidence.

Selection families:

- `phase_matched`: the same base phases, $0$, $1/4$, $1/2$, and $3/4$, in the
  latest complete representative cycle common to all requested cases.
- `response_matched`: case-specific extrema of maneuver force, yaw moment,
  yaw acceleration, yaw-rate excursion, and input power in that cycle.
- `gait_matched`: extrema of bilateral trailing-edge velocity activity and
  asymmetry, including a minimum-activity stroke-reversal proxy.
- `beat_matched`: frequency-case samples at relative fin phases $0$,
  $1/4$, $1/2$, and $3/4$ across the retained beat sequence.

The synchronized columns are interpolated on the common base-phase grid.
`source_value` is the value used to select a response/gait extremum; for the
cycle-centered yaw-rate event it is the excursion from that cycle's mean.
`cycle` and `t_over_T` are identical. The bilateral gait reductions use
`q_plus=(q_left+q_right)/2` and `q_minus=(q_left-q_right)/2`, with the same
half-sum/half-difference convention for `d_te` and `v_te`.

HDF5 statuses:

- `matched_h5_time`: nearest frame selected using its stored `T` value.
- `matched_frame_id_cadence`: a discovered frame was matched by filename ID
  because no stored time was available.
- `outside_h5_time_range`: the requested event precedes or follows the H5
  record and the nearest endpoint must not be used for analysis.
- `h5_time_gap`: the event lies inside the nominal record but no frame is
  available within half the configured output cadence.
- `predicted_from_cadence`: HDF5 files were unavailable on this machine; the
  frame ID is provisional and must be regenerated or audited where the case
  `DATA` directory is mounted.

Flow-field validity is independent of reduced-history plot approval:

- `clean`: approved for pressure, vortex, circulation, and wake analysis;
- `transition`: inside a conservative buffer before the observed artifact;
- `exclude`: at or after the observed artifact onset.

`flow_use_for_physics` is true only for `clean` rows. The default
representative cycle is the latest complete cycle that is clean in every case.

No temporary outlier filter is applied. Case-level approved plotting windows
are honored, including the currently retained frequency-modulation interval.
Use `selection_id` as the stable filename/key in Python and ParaView outputs.
