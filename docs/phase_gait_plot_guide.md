# Phase and prescribed-gait plot guide

This document defines the quantities, calculations, and intended physical
interpretation of every figure family currently generated in
`gait_kinematics/` and `phase_analysis/` for the startup-asymmetry study.
Repeated case-specific figures use the same definitions and are documented as
one figure family.

## 1. Coordinates, signs, and clocks

The paper-coordinate convention is

\[
+x:\ \text{forward},\qquad +y:\ \text{vertical},\qquad
+z:\ \text{maneuvering direction}.
\]

The configured maneuver signs are

\[
s_z=+1,\qquad s_{\mathrm{yaw}}=-1.
\]

Thus a positive maneuver-aligned lateral quantity acts in $+z$, whereas a
positive maneuver-aligned yaw quantity acts in the desired clockwise yaw
direction, which is negative about $y$ in paper coordinates.

The base gait clock is taken directly from `gait.F90`:

\[
f_b=2.385\ \mathrm{Hz},\qquad
T_b=f_b^{-1}=0.4192872117400419\ \mathrm{s}.
\]

For time $t$, the continuous cycle, completed-cycle index, and base phase are

\[
c=\frac{t}{T_b},\qquad n=\lfloor c\rfloor,\qquad
\phi_b=c-n\in[0,1).
\]

The current production run uses 32 phase bins. Each complete cycle is
interpolated to the bin centers

\[
\phi_j=\frac{j+1/2}{N_\phi},\qquad j=0,\ldots,N_\phi-1.
\]

This gives every completed cycle equal statistical weight even though the flow
solver uses a nonuniform time step. A cycle is accepted only if both boundaries
are present to within 0.02 cycle. For a given data source, only cycle indices
available to all plotted cases are retained. In the current output:

- aggregate phase profiles use $1\le t/T_b<5$, namely cycles 1--4;
- evolution maps and cycle-resolved gait correlations use
  $0\le t/T_b<5$, namely cycles 0--4;
- the frequency record retains the $t/T_b=5$ boundary for interpolation but
  excludes every sample with $t/T_b>5$. Thus completed-cycle plots retain
  frequency cycles 0--4, with markers at $t/T_b=0.5,\ldots,4.5$, while the
  unaffected cases may continue over their full available records.

At every phase bin, the plotted mean and spread are

\[
\overline q(\phi_j)=\frac{1}{N_c}\sum_n q_n(\phi_j),\qquad
\sigma_q(\phi_j)=
\left[\frac{1}{N_c-1}\sum_n
\left(q_n(\phi_j)-\overline q(\phi_j)\right)^2\right]^{1/2}.
\]

Solid lines in the base phase-profile figures are $\overline q$; translucent
bands are $\overline q\pm\sigma_q$. These bands describe cycle-to-cycle
variability; they are not confidence intervals.

## 2. Flow-response quantities

### 2.1 Force

The transformed force components $F_x,F_y,F_z$ and their pressure and
viscous parts are in paper coordinates. Define

\[
[q]_+=\max(q,0),\qquad [q]_- = \max(-q,0).
\]

The instantaneous thrust plotted in the phase analysis is

\[
T=[F_{p,x}]_+ + [F_{v,x}]_+.
\]

This is the sum of favorable pressure and viscous streamwise contributions; it
is not simply $[F_x]_+$. The complementary drag magnitude is

\[
D=[F_{p,x}]_-+[F_{v,x}]_-,\qquad F_x=T-D.
\]

Two lateral-force definitions are used for different questions:

\[
F_{\mathrm{man}}^+
 =[s_zF_{p,z}]_+ + [s_zF_{v,z}]_+,
\]

is the nonnegative instantaneous maneuvering-force authority used by
`phase_force_moment`, `phase_peak_timing`, the positive-authority
force/acceleration portrait, and the gait-response loading profiles. The signed
net maneuvering force is

\[
F_{\mathrm{man}}^{s}=s_zF_z.
\]

It is used for impulse budgets, waveform-shape analysis, the signed force
vector portrait, and the force/yaw-moment portrait. Positive and negative parts
of $F_{\mathrm{man}}^{s}$ can cancel in a cycle integral.

### 2.2 Moment

With $M_y$ the paper-coordinate yaw moment,

\[
M_{\mathrm{yaw}}^{s}=s_{\mathrm{yaw}}M_y,
\]

is the signed maneuver-aligned yaw moment. The nonnegative yaw authority is

\[
M_{\mathrm{yaw}}^+=[M_{\mathrm{yaw}}^{s}]_+.
\]

`phase_force_moment`, the positive-authority yaw-moment/yaw-rate portrait, and
the gait-response loading profiles use $M_{\mathrm{yaw}}^+$. Integrated
angular-impulse budgets, waveform-shape diagnostics, and the signed
force/yaw-moment portrait use $M_{\mathrm{yaw}}^{s}$.

### 2.3 Power and work

$P,P_x,P_y,P_z$ are the signed total and directional power columns from the
processed solver output. The conservative energetic-cost quantity is

\[
P_{\mathrm{in}}=|P|.
\]

The solver sign convention used by the legacy scripts is retained:

\[
P_{\mathrm{act}}=[-P]_+,
\qquad
P_{\mathrm{ret}}=[P]_+.
\]

Here $P_{\mathrm{act}}$ is positive actuator input and
$P_{\mathrm{ret}}$ is power returned from the fluid. Therefore

\[
P_{\mathrm{in}}=P_{\mathrm{act}}+P_{\mathrm{ret}}.
\]

`phase_power` plots signed $P,P_x,P_z$ and nonnegative
$P_{\mathrm{in}}$. Finwise power plots use the same absolute-power definition
for the total, right fin, and left fin.

### 2.4 Linear and angular kinematics

The processed rigid-body quantities are

\[
U=U_x,\quad V=U_y,\quad W=s_zU_z,
\]

\[
a_x=A_x,\quad a_y=A_y,\quad a_z=s_zA_z,
\]

and

\[
\omega_x=\mathrm{OMG}_x,\quad
\omega_y=s_{\mathrm{yaw}}\mathrm{OMG}_y,\quad
\omega_z=\mathrm{OMG}_z.
\]

Velocity and angular-velocity phase profiles use a prime to remove secular
startup evolution. The centering is performed separately in every cycle:

\[
q_n'(\phi)=q_n(\phi)-\langle q_n\rangle_\phi.
\]

Consequently, $U'$, $V'$, $W'$, and $\omega_i'$ show within-cycle
oscillation and not the changing cycle-mean swimming or turning speed.
Accelerations are not centered.

## 3. Prescribed-gait reconstruction

### 3.1 Geometry and amplitude envelope

The UCD coordinates are transformed exactly as in
`IBM_GEO_READ_COMPLEXGRID`. The coordinates relative to `AMP_CEN_REL` reduce
to

\[
x_{\mathrm{rel}}=0.2048-\frac{x_{\mathrm{UCD}}}{1100},\quad
y_{\mathrm{rel}}=0.022727+\frac{y_{\mathrm{UCD}}}{1100},\quad
z_{\mathrm{rel}}=-\frac{z_{\mathrm{UCD}}}{1100}.
\]

The rigid-body COM cancels from these relative coordinates. The complete UCD
surface is treated as the two pectoral fins:

\[
z_{\mathrm{rel}}\ge0:\ L,\qquad z_{\mathrm{rel}}<0:\ R.
\]

No body region is removed.

The active Fortran amplitude envelope is

\[
\begin{split}
A(x,z)=\big|&a+bx+cx^2+dz^2+ex^3+fxz^2\\
             &+gx^4+hx^2z^2+iz^4\big|,
\end{split}
\]

with

\[
(a,b,c,d,e,f,g,h,i)=
(0.006987,0.007396,0.090721,0.254352,-0.438664,
0.998176,0.568174,0.717056,0.002863).
\]

The curved trailing edge $x_{\mathrm{TE}}(z)$ is obtained by intersecting
every unique mesh edge with 161 spanwise stations and selecting the most
posterior intersection at each station. It is not approximated as a straight
line.

### 3.2 Displacement and velocity

Away from the midline blend, one fin-rule component is

\[
d(x,z,t)=\sigma\alpha A(x,z)S(t)
\cos\left(kx-2\pi ft+\delta\right),
\]

\[
v_y(x,z,t)=\sigma\alpha A(x,z)
\left[S'_{\mathrm{src}}(t)\cos\Theta
+2\pi fS(t)\sin\Theta\right],
\]

where $\Theta=kx-2\pi ft+\delta$, $k=7.565$, $\alpha$ is an
amplitude multiplier, and $\sigma$ is a displacement sign.

The four startup-study gaits are:

| Case | Right fin | Left fin |
|---|---|---|
| Inline | $f=f_b,\delta=0,\alpha=1$ | same |
| Phase | base rule | $f=f_b,\delta=\pi/2,\alpha=1$ |
| Amplitude | base rule | $f=f_b,\delta=0,\alpha=1.2$ |
| Frequency | base rule | $f_L=2.862\ \mathrm{Hz}=1.2f_b$ |

Across a band of half-width (0.05) times the body half-span, the rules are
blended with

\[
w_L(\zeta)=\frac12+\frac54\zeta^3-\frac34\zeta^5,
\qquad -1<\zeta<1,
\]

and $w_L=0$ or $1$ outside the band. The imposed field is

\[
d=w_Ld_L+(1-w_L)d_R,\qquad
v=w_Lv_L+(1-w_L)v_R.
\]

The startup ramp for $0<t\le t_s=0.02\ \mathrm{s}$ is

\[
S(t)=\frac{t^2}{t_s^2-2t_st+2t^2}.
\]

The active source expression used to generate the velocity data is

\[
S'_{\mathrm{src}}(t)=
\frac{2t_st(t_s-t)}{t_s^2-2t_st+2t^2}.
\]

This is not the analytic derivative of $S$, which would contain the square
of the denominator. The plots and gait-response drivers deliberately use the
active source expression; the analytic derivative is retained only in
`gait_startup_ramp.csv` as an audit quantity.

### 3.3 Spatial and trailing-edge reductions

For a surface quantity $g$, the area-weighted RMS over fin $f$ is

\[
g_{\mathrm{rms},f}=
\left(\frac{\int_{S_f}g^2\,\mathrm dS}
{\int_{S_f}\mathrm dS}\right)^{1/2}.
\]

The deformed triangle area is used at each phase. Vertex values are averaged
to each face. The normal velocity is

\[
v_n=v_y n_y,
\]

where $n_y$ is the vertical component of the deformed face normal.

At each phase, the surface table reports

\[
S_f=\sum_{i\in f}\Delta S_i,
\]

\[
d_{\mathrm{rms},f}=\langle d^2\rangle_{S,f}^{1/2},\quad
v_{y,\mathrm{rms},f}=\langle v_y^2\rangle_{S,f}^{1/2},\quad
v_{n,\mathrm{rms},f}=\langle v_n^2\rangle_{S,f}^{1/2}.
\]

It also reports the area-weighted 95th percentile of $|v_y|$ and the
largest vertex value of $|v_y|$. RMS describes distributed fin activity, the
95th percentile is less sensitive than a maximum to one isolated point, and
the maximum identifies the most demanding local motion.

For a trailing-edge quantity $g$,

\[
\langle g\rangle_{s,f}=
\frac{1}{\ell_f}\int_{\mathrm{TE},f}g\,\mathrm ds.
\]

The discrete implementation uses trapezoidal vertex weights constructed from
the curved-edge segment lengths. The reported reductions are

\[
d_{\mathrm{TE,rms},f}=
\langle d^2\rangle_{s,f}^{1/2},\qquad
v_{\mathrm{TE,rms},f}=
\langle v_y^2\rangle_{s,f}^{1/2},
\]

the arc-weighted 95th percentile of $|v_y|$, and the maximum $|v_y|$.

## 4. Prescribed-gait figures

### `gait_geometry_amplitude_envelope`

- **Left panel:** $A(x,z)/L$ over the undeformed planform. It shows where the
  imposed gait permits large displacement before any case-specific asymmetry
  is applied.
- **Right panel:** extracted $x_{\mathrm{TE}}(z)/L$ over the complete
  planform. It documents the actual curved line used for all trailing-edge
  reductions.
- **Use:** establish why a single nominal fin-tip amplitude or velocity cannot
  represent this geometry.

### `gait_surface_fields_<case>`

- Top row: settled $d(x,z,\phi_b)/L$.
- Bottom row: settled $v_y(x,z,\phi_b)$.
- Columns: $\phi_b=0,1/4,1/2,3/4$.
- **Use:** identify where each asymmetry acts spatially and whether the two fins
  differ by timing, magnitude, or accumulating phase slip. These figures use
  $S=1$; startup is isolated in `gait_startup_ramp`.

### `gait_trailing_edge_profiles_<case>`

- Left: $d_{\mathrm{TE}}(z,\phi_b)/L$.
- Right: $v_{\mathrm{TE}}(z,\phi_b)$.
- Four curves show the same four phase landmarks as the surface fields.
- **Use:** expose spanwise variation caused jointly by body shape, the
  amplitude envelope, travelling-wave phase, and the asymmetric fin rule.

### `gait_surface_phase_metrics`

The four panels are left/right $d_{\mathrm{rms}}/L$ and left/right
$v_{n,\mathrm{rms}}$ versus $\phi_b$.

- $d_{\mathrm{rms}}$ measures the area-wide stroke magnitude.
- $v_{n,\mathrm{rms}}$ measures the component of surface velocity that moves
  fluid normal to the instantaneous surface and is therefore more directly
  relevant to fluid loading than vertical velocity alone.
- **Use:** compare the effective whole-fin kinematic effort and imbalance among
  cases.

### `gait_trailing_edge_phase_metrics`

The four panels are left/right $d_{\mathrm{TE,rms}}/L$ and left/right
$v_{\mathrm{TE,rms}}$ versus $\phi_b$.

- **Use:** reduce the curved trailing edge to scalar phase histories while
  retaining separate fins. Peaks supply useful phase landmarks for comparison
  with force, power, and wake snapshots.

### `gait_startup_ramp`

- Left: $S(t)$.
- Right: the active $S'_{\mathrm{src}}(t)$.
- Horizontal axis: $t/T_b$, beginning at zero.
- **Use:** show that the prescribed gait reaches full amplitude within about
  $0.048T_b$, and document the source expression that enters the imposed
  velocity during this interval.

### `frequency_supercycle_trailing_edge`

- Left: $d_{\mathrm{TE}}(z,t)/L$.
- Right: $v_{\mathrm{TE}}(z,t)$.
- Horizontal axis: $0\le t/T_b\le5$.
- **Use:** show the full $5T_b=6T_L$ joint repeat of the 1.2-frequency case.
  The left-right pattern returns only after five base cycles, making the beat
  structure and phase slip directly visible.

## 5. Base-period phase figures

### `phase_force_moment`

Panels show $F_x$, $T$, $F_{\mathrm{man}}^+$, and
$M_{\mathrm{yaw}}^+$ versus $\phi_b$.

- **Meaning:** compares when net streamwise loading, favorable thrust,
  favorable maneuvering force, and favorable yaw authority are produced.
- The distinction between $F_x$ and $T$ reveals phases where thrust and
  drag contributions coexist.
- The final two panels show authority magnitude, not signed cancellation.

### `phase_power`

Panels show signed $P$, $P_{\mathrm{in}}=|P|$, signed $P_x$, and signed
$P_z$.

- **Meaning:** locates costly phases, distinguishes signed fluid/actuator power
  exchange, and indicates whether streamwise or maneuvering motion dominates
  directional power transfer.

### `phase_linear_velocity`

Panels show $U'$, $W'$, and $V'$.

- **Meaning:** shows the oscillatory rigid-body velocity response within a
  cycle after removing the evolving cycle mean. It should not be read as the
  mean swimming-speed history.

### `phase_acceleration`

Panels show $a_x,a_z,a_y$.

- **Meaning:** gives the immediate translational response and permits direct
  comparison with force timing without the integral lag inherent in velocity.

### `phase_angular_velocity`

Panels show $\omega_x',\omega_y',\omega_z'$.

- **Meaning:** separates within-cycle roll, maneuver-aligned yaw, and pitch
  response. Large roll or pitch relative to yaw indicates rotational
  contamination of the intended maneuver.

### `phase_yaw_generation`

The three panels follow the signed yaw-response chain

\[
M_y^s=s_{\mathrm{yaw}}M_y,
\qquad
\alpha_y^+=s_{\mathrm{yaw}}\mathrm{AA}_y,
\qquad
\omega_{y,n}'(\phi_b)=\omega_{y,n}(\phi_b)
-\langle\omega_{y,n}\rangle_\phi.
\]

Here the superscript $+$ denotes the configured maneuver direction rather
than positive-part clipping. Both $M_y^s$ and $\alpha_y^+$ remain signed.

- **Meaning:** panel (a) identifies phases that apply or oppose the intended
  yaw moment, panel (b) shows the immediate angular response, and panel (c)
  shows the within-cycle yaw-rate response after removing the evolving mean
  turn rate.
- The sequence $M_y^s\rightarrow\alpha_y^+\rightarrow\omega_y'$ separates
  yaw generation from accumulated heading. A phase average of yaw angle is
  not used because angle retains the complete time history and is therefore
  not a periodic phase-local response.

### `yaw_cycle_variation`

For completed cycle $n$, the time-weighted maneuver-aligned mean yaw rate and
mean-removed RMS fluctuation are

\[
\langle\omega_y^+\rangle_{T,n}
=\frac{1}{T_b}\int_{nT_b}^{(n+1)T_b}\omega_y^+(t)\,\mathrm{d}t,
\]

\[
\omega_{y,\mathrm{rms},n}'=
\left[\frac{1}{T_b}\int_{nT_b}^{(n+1)T_b}
\left(\omega_y^+(t)-\langle\omega_y^+\rangle_{T,n}\right)^2
\,\mathrm{d}t\right]^{1/2}.
\]

The yaw increment and cumulative heading change are reconstructed consistently
from the cycle means:

\[
\Delta\psi_n=T_b\langle\omega_y^+\rangle_{T,n},
\qquad
\psi^+(nT_b)-\psi^+(n_0T_b)=\sum_{k=n_0}^{n-1}\Delta\psi_k.
\]

- **Meaning:** panel (a) measures net turn production per cycle, panel (b)
  distinguishes a smooth turn from a strongly oscillatory yaw response, and
  panel (c) shows the heading outcome accumulated from those cycles.
- Integer cycle boundaries are inserted by interpolation and all integrals use
  the trapezoidal rule, preventing adaptive solver output spacing from biasing
  the statistics.
- The numerical values are also written to `yaw_cycle_metrics.csv`.

### `yaw_authority_phase_decomposition`

The signed maneuver-aligned moment is separated without cancellation:

\[
M_y^+=[M_y^s]_+,
\qquad
M_y^-=[-M_y^s]_+.
\]

The solid line is $M_y^s$. The case-colored positive area is favorable yaw
authority $M_y^+$, and the gray negative area is plotted as $-M_y^-$.

- **Meaning:** shows not only whether a gait produces net favorable yaw, but
  which phases generate useful and counterproductive moment. Two cases can
  have the same net angular impulse while having very different favorable and
  opposing lobes.

### `yaw_authority_cycle_decomposition`

For complete cycle $n$,

\[
K_{y,n}^+=\int_{nT_b}^{(n+1)T_b}M_y^+\,\mathrm{d}t,
\qquad
K_{y,n}^-=\int_{nT_b}^{(n+1)T_b}M_y^-\,\mathrm{d}t,
\]

and the yaw-directionality index is

\[
\eta_{\mathrm{yaw,dir},n}
=\frac{K_{y,n}^+-K_{y,n}^-}{K_{y,n}^++K_{y,n}^-}.
\]

$\eta_{\mathrm{yaw,dir}}=1$ is entirely favorable, $-1$ entirely opposing,
and $0$ indicates equal favorable and opposing angular impulse. This index
measures directional purity; it is not a measure of absolute authority, so it
must be read together with $K_y^+$ and $K_y^-$.

### `phase_case_minus_inline`

Each asymmetric phase mean has the inline phase mean subtracted at the same
$\phi_b$:

\[
\Delta q(\phi_b)=\overline q_{\mathrm{case}}(\phi_b)
-\overline q_{\mathrm{inline}}(\phi_b).
\]

Panels use $F_x,F_{\mathrm{man}}^+,P_{\mathrm{in}}$, and $\omega_y'$.

- **Meaning:** isolates the phase-local effect of asymmetry from the baseline
  gait. Positive and negative lobes identify phases enhanced or suppressed by
  each strategy.

### `phase_peak_timing`

For each case and selected metric, the marker is

\[
\phi_{\max}=\operatorname*{arg\,max}_{\phi_b}\overline q(\phi_b).
\]

The selected metrics are $F_x,T,F_{\mathrm{man}}^+,M_{\mathrm{yaw}}^+,$
$P_{\mathrm{in}},a_z,W',\omega_y'$. Signals whose peak-to-peak amplitude is
less than $10^{-3}$ of the largest case amplitude for that metric are omitted.

- **Meaning:** gives a compact timing map for choosing wake snapshots and for
  identifying whether force, acceleration, and velocity maxima occur in the
  expected sequence.

### `phase_cycle_<quantity>` maps

Rows are completed cycles $n$, columns are $\phi_b$, and color is the
unaveraged phase-conditioned quantity for that cycle. Maps are produced for
$T,F_{\mathrm{man}}^+,P_{\mathrm{in}}$, and signed $\omega_y$.

- **Meaning:** tests whether an aggregate phase profile is repeatable or hides
  startup evolution, drift, or frequency-case beat modulation.
- Color limits use the pooled 1st and 99th percentiles. Signed fields use a
  symmetric diverging range when they cross zero.

### `finwise_phase_<case>`

The three panels compare right and left fin histories:

1. $F_{x,R}$ and $F_{x,L}$;
2. $F_{z,R}$ and $-F_{z,L}$;
3. $P_{\mathrm{in},R}$ and $P_{\mathrm{in},L}$.

The left lateral force is sign-reflected only for visual comparison because
equal inline fins should generate opposite lateral forces.

- **Meaning:** shows which fin produces a loading difference and at what phase,
  rather than reducing the entire startup interval to one bar.

### `phase_fin_imbalance`

Panels show

\[
F_{x,R}-F_{x,L},\qquad
|F_{z,R}|-|F_{z,L}|,\qquad
P_{\mathrm{in},R}-P_{\mathrm{in},L}.
\]

- **Meaning:** quantifies streamwise, lateral-magnitude, and energetic
  imbalance. The absolute-value lateral definition is deliberate: for the
  inline case, equal and opposite lateral forces should give zero imbalance.

### `phase_cause_response_lags`

For mean-centered phase profiles $x_j$ and $y_j$, the circular correlation
at integer phase shift $m$ is

\[
R(m)=\frac{\sum_j x_jy_{j+m}}
{(\sum_jx_j^2)^{1/2}(\sum_jy_j^2)^{1/2}}.
\]

The reported lag is the shift with maximum positive correlation, mapped to
$[-1/2,1/2)$. Positive lag means the response occurs later than the driver.
Pairs are $T\rightarrow a_x$, $F_{\mathrm{man}}^+\rightarrow a_z$,
$F_{\mathrm{man}}^+\rightarrow W'$,
$M_{\mathrm{yaw}}^+\rightarrow\omega_y'$, and
$P_{\mathrm{in}}\rightarrow T$.

- **Meaning:** quantifies phase ordering between loading and body response.
  These are waveform associations, not proof of causality.

## 6. Base-period phase portraits

Each portrait plots one phase-averaged quantity against another. Line color is
$\phi_b$, so the color progression gives traversal direction.

- `phase_portrait_lateral_force_acceleration`:
  $F_{\mathrm{man}}^+$ versus $a_z$.
- `phase_portrait_yaw_moment_rate`:
  $M_{\mathrm{yaw}}^+$ versus $\omega_y'$.
- `phase_portrait_input_power_thrust`:
  $P_{\mathrm{in}}$ versus $T$.
- `phase_portrait_force_vector`:
  signed $F_x$ versus signed $F_{\mathrm{man}}^s$.
- `phase_portrait_force_yaw_moment`:
  signed $F_{\mathrm{man}}^s$ versus signed $M_{\mathrm{yaw}}^s$.
- `phase_portrait_acceleration_vector`:
  $a_x$ versus $a_z$.

**Meaning:** a narrow nearly single-valued curve indicates a nearly fixed
relationship. A broad loop indicates phase lag or hysteresis; its orientation
gives the ordering. Shape differences expose case-dependent coupling that a
peak value alone cannot show.

## 7. Trailing-edge/response diagnostics

### 7.1 Gait drivers

For fin $f\in\{L,R\}$, define

\[
d_f=\frac{\langle d\rangle_{s,f}}{L},\qquad
v_f=\langle v_y\rangle_{s,f},\qquad
Q_f=\langle v_y^2\rangle_{s,f}.
\]

The combined and imbalance drivers are

\[
d_{\mathrm{TE}}^\pm=\frac{d_L\pm d_R}{2},\quad
v_{\mathrm{TE}}^\pm=\frac{v_L\pm v_R}{2},\quad
Q_{\mathrm{TE}}^\pm=\frac{Q_L\pm Q_R}{2}.
\]

$d^+$, $v^+$, and $Q^+$ represent combined fin motion. Their minus
counterparts represent left-right imbalance. $v^-$ retains motion direction,
whereas $Q^-$ measures an imbalance in velocity-squared activity independent
of the instantaneous velocity sign.

$d_{\mathrm{TE}}^\pm$ is dimensionless, $v_{\mathrm{TE}}^\pm$ has units of
length per time, and $Q_{\mathrm{TE}}^\pm$ has units of length squared per
time squared. $Q$ is a prescribed-kinematic activity proxy, not mechanical
power and not a force coefficient.

The drivers are evaluated from the active Fortran gait at the exact times
$t=(n+\phi_b)T_b$ used by the response samples. Cycle 0 includes the active
startup ramp and source velocity expression. This is essential for the
frequency case because its left-fin phase changes from one base cycle to the
next.

### 7.2 Driver-response pairs

The kinematic comparisons are

\[
Q_{\mathrm{TE}}^+\rightarrow a_x,\quad
Q_{\mathrm{TE}}^+\rightarrow U',\quad
v_{\mathrm{TE}}^-\rightarrow a_z,\quad
Q_{\mathrm{TE}}^-\rightarrow a_z,
\]

\[
Q_{\mathrm{TE}}^-\rightarrow W',\quad
d_{\mathrm{TE}}^-\rightarrow\omega_y'.
\]

The loading comparisons are

\[
Q_{\mathrm{TE}}^+\rightarrow T,\quad
Q_{\mathrm{TE}}^+\rightarrow P_{\mathrm{in}},\quad
Q_{\mathrm{TE}}^-\rightarrow F_{\mathrm{man}}^+,\quad
Q_{\mathrm{TE}}^-\rightarrow M_{\mathrm{yaw}}^+.
\]

These pairs test whether combined trailing-edge activity organizes forward
loading and whether left-right activity imbalance organizes maneuvering
loading and body response.

### `gait_response_kinematics_<case>` and `gait_response_loading_<case>`

Every raw aggregate driver and response profile is first mean-centered over
phase. For pair $p$, profile normalization uses one scale shared by all cases:

\[
\widehat q_{c,p}(\phi)=
\frac{q_{c,p}(\phi)-\langle q_{c,p}\rangle_\phi}
{\max_{c,\phi}|q_{c,p}(\phi)-\langle q_{c,p}\rangle_\phi|}.
\]

- Dashed black: normalized prescribed-gait driver.
- Colored solid: normalized measured response.
- **Meaning:** phase alignment is read horizontally, while line amplitude
  remains comparable among cases because the denominator is study-wide. A
  nearly flat line is physically informative: that scalar driver has little
  phase variation for that case and should not be over-interpreted.

### `gait_response_phase_portraits_<case>`

Representative driver-response pairs are plotted as phase-colored loops. Here
each axis is normalized by that case's own maximum centered amplitude so loop
shape remains visible.

The candidate panels are

\[
Q_{\mathrm{TE}}^+\rightarrow a_x,\qquad
Q_{\mathrm{TE}}^-\rightarrow a_z,\qquad
d_{\mathrm{TE}}^-\rightarrow\omega_y',\qquad
Q_{\mathrm{TE}}^+\rightarrow T.
\]

Only signals with at least 5% of the study-wide maximum driver amplitude and
5% of the study-wide maximum response amplitude are shown. This prevents a
tiny mesh or interpolation residual from being magnified to unit amplitude.

- **Meaning:** loop width and orientation expose lag, sign reversal, and
  nonlinear waveform coupling between prescribed motion and response.

The normalized figure values are intended for shape and timing comparison.
The corresponding `driver_mean` and `response_mean` columns in
`gait_response_phase_profiles.csv` retain the unnormalized calculated values.

### `gait_response_lag_correlation_summary`

This calculation uses the same circular $R(m)$, but selects the shift that
maximizes $|R|$, not only positive $R$. The plot reports

\[
\Delta\phi_{\mathrm{response-driver}},\qquad |R|_{\max},
\]

while the CSV retains the signed $R$ at that lag. The 5% amplitude gate is
applied to both driver and response.

- **Meaning:** $|R|_{\max}\simeq1$ means the waveforms are strongly related
  after a phase shift, either correlated or anti-correlated. The signed CSV
  value is required to distinguish those two possibilities.

### `gait_response_cycle_correlations_startup_freq`

For each frequency-case cycle, the top panel gives the response lag and the
bottom panel gives the signed correlation at the maximum-absolute-correlation
lag. Pairs are

$Q_{\mathrm{TE}}^+\rightarrow a_x$,
$Q_{\mathrm{TE}}^-\rightarrow a_z$,
$d_{\mathrm{TE}}^-\rightarrow\omega_y'$, and
$Q_{\mathrm{TE}}^-\rightarrow F_{\mathrm{man}}^+$.

- **Meaning:** tracks how gait-response coupling evolves as the fast left fin
  slips through relative phase. A changing lag is expected physics for a
  frequency-modulated gait rather than simple sampling noise.

### `normalized_cause_response_chain`

The latest complete base cycle common to every plotted case and every required
response is selected. In the current startup data this is $n=4$. The chain is

\[
Q_{\mathrm{TE}}^-
\longrightarrow F_{\mathrm{man}}^s
\longrightarrow M_y^s
\longrightarrow \alpha_y^+
\longrightarrow \omega_y'.
\]

Within the selected cycle, every stage is normalized independently as

\[
\widehat q(\phi_b)=
\frac{q(\phi_b)-\langle q\rangle_\phi}
{\max_{\phi_b}|q(\phi_b)-\langle q\rangle_\phi|}.
\]

The five profiles are vertically offset, so their horizontal ordering exposes
the phase progression from imposed left-right trailing-edge activity to force,
moment, angular acceleration, and yaw-rate response. The normalization is for
timing and waveform shape only. The CSV retains the dimensional values, cycle
means, and normalization amplitudes. Adjacent-stage circular lag and signed
correlation are written separately. A stage with negligible centered amplitude
is left flat rather than artificially magnified. Specifically, a case-stage
profile must reach at least 5% of the largest centered amplitude for that
quantity across the study; adjacent-stage lag and correlation are reported only
when both profiles pass this gate.

## 8. Integrated impulse, work, and effectiveness

Uniform phase-bin centers are integrated with the midpoint rule. For one
cycle,

\[
\int_{nT_b}^{(n+1)T_b}q(t)\,\mathrm dt
\approx \frac{T_b}{N_\phi}\sum_jq_n(\phi_j)
=T_b\langle q_n\rangle_\phi.
\]

### `phase_cumulative_impulse_work`

The curves begin at zero and accumulate through phase:

\[
J_x(\phi)=\int_0^{\phi T_b}F_x\,\mathrm dt,
\]

\[
J_{\mathrm{man}}(\phi)=\int_0^{\phi T_b}
F_{\mathrm{man}}^s\,\mathrm dt,
\]

\[
K_{\mathrm{yaw}}(\phi)=\int_0^{\phi T_b}
M_{\mathrm{yaw}}^s\,\mathrm dt,
\]

\[
E_{\mathrm{in}}(\phi)=\int_0^{\phi T_b}P_{\mathrm{in}}\,\mathrm dt.
\]

The plotted line is the cycle mean and the band is one cycle-to-cycle standard
deviation. The endpoint at $\phi=1$ is the mean complete-cycle budget.

- **Meaning:** identifies which portions of the stroke add to or undo net
  impulse and where energetic expenditure accumulates.

### `cycle_impulse_work_evolution`

Each marker is one complete-cycle integral:

\[
J_{x,n},\quad J_{\mathrm{man},n},\quad
K_{\mathrm{yaw},n},\quad E_{\mathrm{in},n}.
\]

- **Meaning:** shows startup convergence and whether force, moment, and cost
  continue evolving from cycle to cycle.

### `cycle_effectiveness_evolution`

Panels show

\[
\frac{J_x}{E_{\mathrm{in}}},\qquad
\frac{|J_{\mathrm{man}}|}{E_{\mathrm{in}}},\qquad
\frac{|K_{\mathrm{yaw}}|}{E_{\mathrm{in}}},\qquad
r_{\mathrm{yaw,eff}}=\frac{K_{\mathrm{yaw}}}{J_{\mathrm{man}}}.
\]

The first three measure impulse or angular impulse delivered per conservative
input energy. $r_{\mathrm{yaw,eff}}$ has dimensions of length and acts as an
effective moment arm; it is undefined when $J_{\mathrm{man}}$ is near zero.

### `cycle_work_decomposition_<case>`

The three panels show total, right-fin, and left-fin

\[
W_{\mathrm{in}}^+=\int[-P]_+\,\mathrm dt,
\qquad
W_{\mathrm{ret}}=\int[P]_+\,\mathrm dt.
\]

- **Meaning:** separates actuator work from work returned by the fluid and
  reveals which fin causes a change in energetic exchange.

### `cycle_signed_work_comparison`

Panels show $W_{\mathrm{in}}^+$, $W_{\mathrm{ret}}$,

\[
\chi_{\mathrm{ret}}=
\frac{W_{\mathrm{ret}}}{W_{\mathrm{in}}^++W_{\mathrm{ret}}}
=\frac{W_{\mathrm{ret}}}{E_{\mathrm{in}}},
\]

and $E_{\mathrm{in}}$.

- **Meaning:** distinguishes a genuinely expensive cycle from one with strong
  two-way exchange. $\chi_{\mathrm{ret}}$ is potentially recoverable work,
  not a claim that the numerical swimmer contains an energy-recovery device.

## 9. Waveform shape, harmonics, and uncertainty

### `phase_shape_normalized_waveforms`

For every cycle and each of $F_x,F_{\mathrm{man}}^s,$
$M_{\mathrm{yaw}}^s,P_{\mathrm{in}}$,

\[
q_n^*(\phi)=
\frac{q_n(\phi)-\langle q_n\rangle_\phi}
{\left\langle(q_n-\langle q_n\rangle_\phi)^2\right\rangle_\phi^{1/2}}.
\]

The plot shows the cycle mean and one standard deviation of $q_n^*$.

- **Meaning:** compares waveform shape and timing independently of mean level
  and amplitude. Differences therefore indicate a genuinely altered loading
  pattern, not merely stronger forcing.

### `phase_harmonic_amplitudes`

For each completed cycle, after removing its mean,

\[
c_k=\frac1{N_\phi}\sum_jq(\phi_j)e^{-i2\pi k\phi_j},
\qquad A_k=2|c_k|,
\]

for $k=1,\ldots,4$. The plotted fraction is

\[
\frac{A_k}{\left(\sum_{m=1}^{4}A_m^2\right)^{1/2}},
\]

averaged over cycles.

- **Meaning:** measures waveform complexity. Dominant $k=1$ indicates a
  nearly once-per-cycle response; strong higher harmonics indicate sharper,
  double-peaked, or otherwise nonlinear phase structure.

### `phase_harmonic_angles`

The phase angle is

\[
\frac{\theta_k}{2\pi}=\frac{\arg(c_k)}{2\pi}.
\]

Angles are circular-averaged across cycles.

- **Meaning:** compares the timing of each harmonic component. It should be
  interpreted together with harmonic amplitude; the angle of a negligible
  harmonic is not physically robust.

### `phase_reference_difference_bootstrap`

For each non-inline case, cycle $n$ is paired with inline cycle $n$, and
the phase-wise difference is formed before resampling complete cycle pairs.
The output uses 2000 bootstrap samples, seed 1729, and a 95% percentile
interval.

- Line: mean paired difference.
- Band: 95% bootstrap confidence interval.
- **Meaning:** identifies phase intervals where the case-minus-inline
  difference is consistent across completed cycles. The pairing is by cycle
  number and preserves within-cycle phase covariance.

## 10. Frequency-specific phase figures

For the modified left fin,

\[
r=\frac{f_L}{f_b}=1.2,\qquad
T_L=\frac{T_b}{r},\qquad
\phi_L=\operatorname{mod}\left(\frac{t}{T_L},1\right).
\]

The relative phase at the center of base cycle $n$ is

\[
\Delta\phi_{L-R,n}=
\operatorname{mod}\left[(r-1)(n+1/2),1\right].
\]

### `frequency_local_fin_phase`

Compares right-fin data conditioned on $\phi_R=\phi_b$ with left-fin data
conditioned on its local $\phi_L$, for $F_x$, reflected lateral force, and
$P_{\mathrm{in}}$.

- **Meaning:** compares each fin at the same point in its own stroke. This is
  the cleanest fin-level waveform comparison when the frequencies differ.

### `frequency_left_fin_base_vs_local_phase`

Plots the same left-fin quantities once against $\phi_b$ and once against
$\phi_L$.

- **Meaning:** demonstrates how base-period averaging can smear a fast-fin
  waveform, and separates that sampling effect from a genuine waveform change.

### `frequency_phase_slip_profiles`

Each curve is one base-cycle phase profile for $F_x,P_{\mathrm{in}},$
$F_{\mathrm{man}}^+$, or $M_{\mathrm{yaw}}^+$. Curve color is
$\Delta\phi_{L-R,n}$.

- **Meaning:** shows how loading changes continuously as the fast fin moves
  through relative phase.

### `frequency_beat_cycle_means`

For each base cycle,

\[
\langle q\rangle_n=\frac1{N_\phi}\sum_jq_n(\phi_j)
\]

is plotted against $\Delta\phi_{L-R,n}$; each marker is annotated with its
cycle index.

- **Meaning:** directly links cycle-average force, power, and moment to the
  relative fin phase within the five-cycle beat sequence.

## 11. Phase-matched wake and circulation asymmetry

### `wake_snapshot_manifest.csv`

The manifest requests two complementary sets of cross-stream $y$--$z$ planes
from the latest complete base cycle shared by all cases:

1. phase-matched planes at $\phi_b=0,1/4,1/2,3/4$;
2. response-matched planes at the maximum favorable $M_y^s$, maximum opposing
   $M_y^s$, maximum $\alpha_y^+$, and maximum cycle-centered $\omega_y'$.

The response-matched set links wake structure directly to favorable and
unfavorable portions of the yaw response. The fixed-phase set preserves a
strict gait-phase comparison. For the frequency case, the manifest also stores

\[
\Delta\phi_{L-R}=\operatorname{mod}[(r-1)(n+\phi_b),1],
\]

so every plane has an explicit beat-state label and is never interpreted as a
generic one-cycle frequency average.

### `wake_<match_type>_vorticity`

Each panel shows paper-coordinate streamwise vorticity $\omega_x$ on the same
cross-stream station and uses one symmetric color scale across all cases and
snapshots in the figure. The plotted aspect ratio is one-to-one in $y$ and $z$.

For each half-plane $h\in\{L,R\}$,

\[
\Gamma_h^+=\int_{A_h}[\omega_x]_+\,\mathrm{d}A,
\qquad
\Gamma_h^-=\int_{A_h}[-\omega_x]_+\,\mathrm{d}A,
\]

\[
\Gamma_h^{\mathrm{abs}}=\Gamma_h^++\Gamma_h^-,
\qquad
\Gamma_h^{\mathrm{net}}=\int_{A_h}\omega_x\,\mathrm{d}A.
\]

The $z\ge0$ plane half is left and $z<0$ is right, consistent with the UCD
geometry convention. Integrals use triangle areas from a Delaunay
triangulation of the exported sample coordinates.

### `wake_<match_type>_circulation_asymmetry`

The primary circulation-activity asymmetry is

\[
A_\Gamma=
\frac{\Gamma_R^{\mathrm{abs}}-\Gamma_L^{\mathrm{abs}}}
{\Gamma_R^{\mathrm{abs}}+\Gamma_L^{\mathrm{abs}}}.
\]

Positive $A_\Gamma$ means stronger absolute streamwise-vorticity activity on
the right wake half, negative means stronger activity on the left, and zero is
balanced. The companion panel shows total absolute circulation normalized by
the strongest case at that snapshot. Reading the two together separates wake
asymmetry from wake strength. `wake_export_contract.md` records the exact CSV
column and coordinate requirements.

## 12. CSV quantity dictionary

### Gait-kinematics tables

- `gait_geometry_summary.csv`: mesh counts; $V-E+F$; boundary and
  nonmanifold-edge counts; surface area; signed volume; mesh-volume centroid;
  body length and half-width; coordinate bounds; source frequencies and
  periods; coordinate-transform audit values. The mesh centroid is diagnostic
  only and is not substituted for `RIGID_COM`.
- `gait_trailing_edge_geometry.csv`: the sampled
  $(z_{\mathrm{rel}},x_{\mathrm{TE}})$ curve and left/right assignment.
- `gait_surface_phase_metrics.csv`: all area-weighted surface metrics defined
  in Section 3.3 at each case, fin, and phase.
- `gait_trailing_edge_phase_metrics.csv`: arc length, TE RMS metrics, weighted
  95th percentile, and maximum speed at each case, fin, and phase.
- `gait_trailing_edge_phase_field.csv`: the unreduced $d$ and $v_y$ at every
  sampled TE point and phase.
- `gait_phase_landmarks.csv`: phase and value of the maximum for each surface
  and TE reduction.
- `gait_startup_ramp.csv`: $t,t/T_b,S,S'_{\mathrm{src}}$, and the analytic
  derivative retained for auditing.
- `frequency_supercycle_trailing_edge_field.csv`: unreduced TE field across
  $0\le t/T_b\le5$.
- `frequency_supercycle_trailing_edge_metrics.csv`: finwise TE reductions over
  the same supercycle.

### Base-period statistics

`base_period_phase_statistics.csv` contains, for every plotted metric:

- `phase_mean`: mean of the aggregate phase profile;
- `phase_rms_fluctuation`: RMS about that profile mean;
- `minimum`, `maximum`, `peak_to_peak`;
- `phase_of_minimum`, `phase_of_maximum`;
- `waveform_correlation_inline`: zero-shift correlation with inline;
- `best_circular_lag_from_inline`: shift maximizing positive correlation;
- `best_shifted_correlation_inline`: correlation at that shift;
- `peak_to_peak_ratio_inline`: case range divided by inline range;
- `rms_difference_inline`: RMS phase-wise difference from inline;
- cycle-count and first/last-cycle audit columns.

### Integrated and uncertainty tables

- `phase_cumulative_impulse_work.csv`: cycle-mean cumulative integral, its
  cycle standard deviation, and cycle count at every phase edge.
- `cycle_budget_effectiveness.csv`: every complete-cycle impulse, work,
  energetic ratio, effective moment arm, and finwise signed-work component
  defined in Section 8.
- `phase_shape_normalized_waveforms.csv`: normalized mean, standard deviation,
  and cycle count at every phase.
- `phase_harmonic_coefficients.csv`: cycle-resolved $A_k$, normalized
  amplitude, and phase angle for $k=1,\ldots,4$.
- `phase_reference_difference_bootstrap.csv`: mean difference, 95% interval,
  paired-cycle count, bootstrap count, and confidence level.
- `frequency_phase_metadata.csv`: $T_b,r,T_L$, modified-fin identity, number
  of complete base and local-fin cycles, and joint repeat length.

### Gait-response tables

- `gait_trailing_edge_driver_samples.csv`: cycle/phase/time-resolved left,
  right, plus, and minus $d,v,Q$ drivers.
- `gait_response_phase_profiles.csv`: raw phase means; centered profiles;
  study-wide and case-specific normalization scales; normalized values; and
  relative amplitudes.
- `gait_response_correlations.csv`: aggregate lag, signed correlation,
  $|R|_{\max}$, amplitude ratios, cycle count, and 5% validity flag.
- `gait_response_cycle_correlations.csv`: the same lag and correlation
  quantities evaluated independently for each complete cycle.
- `gait_response_driver_definitions.csv`: compact machine-readable definitions
  of $d_{\mathrm{TE}}^\pm,v_{\mathrm{TE}}^\pm,Q_{\mathrm{TE}}^\pm$.
- `normalized_cause_response_chain_profiles.csv`: dimensional and normalized
  values for the five-stage chain in its selected representative cycle.
- `normalized_cause_response_chain_lags.csv`: adjacent-stage circular phase
  lag, signed correlation, and maximum absolute correlation.
- `yaw_authority_phase_decomposition.csv`: phase means of $M_y^s,M_y^+,M_y^-$.
- `yaw_authority_cycle_decomposition.csv`: $K_y^+,K_y^-$ and
  $\eta_{\mathrm{yaw,dir}}$ for every complete cycle.
- `wake_snapshot_manifest.csv`: requested wake exports with cycle, phase,
  physical time, response event, and frequency beat state.
- `wake_circulation_metrics.csv`: left/right positive, negative, net, and
  absolute circulation plus $A_\Gamma$ for every available wake plane.

## 13. Interpretation cautions

1. Correlation and phase portraits quantify association and timing, not causal
   direction. Flow-field and wake evidence are still required for a mechanism.
2. Positive-authority quantities $F_{\mathrm{man}}^+$ and
   $M_{\mathrm{yaw}}^+$ cannot show cancellation. Use signed impulse and
   signed portraits for net maneuvering effect.
3. $P_{\mathrm{in}}=|P|$ is deliberately conservative. Use the signed-work
   decomposition to discuss actuator input versus returned work.
4. A harmonic phase is unreliable when its harmonic amplitude is small.
5. The frequency case is not strictly periodic over one base cycle. Base-phase
   averages, local-fin phase plots, cycle-slip plots, and the five-cycle
   supercycle answer different questions and should be interpreted together.
6. The standalone surface maps are settled-gait maps. The cycle-resolved
   gait-response drivers include the active startup ramp.
7. The normalized cause-response chain shows temporal ordering and association,
   not proof of causality. The matched wake planes supply the missing flow-field
   evidence, but circulation should still be interpreted together with vortex
   position, sign, and downstream convection.
