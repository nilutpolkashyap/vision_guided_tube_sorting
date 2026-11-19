# Perception-driven tube insertion — pseudocode

Companion to `tube_insertion_baseline` (modules named in brackets). The
controller never reads simulator state: it uses the wrist-camera image and its
calibration, the arm's kinematics (TF), a model of the rack and of the marker
mounted on it, and a fixed routing table. Simulator ground truth is used only to
*spawn* the scene, to put a tube in the gripper (stand-in for the grasping
module), and to *score* the result.

## Notation

| Symbol | Meaning |
|---|---|
| $\mathcal{B}, \mathcal{W}$ | robot base frame (`base_link`, $z$ up, table top at $z=0$); planning frame `world` |
| $\mathcal{C}, \mathcal{T}$ | camera optical frame ($z$ forward, $x$ right, $y$ down); gripper `tool_frame` ($z$ along the fingers) |
| $\mathcal{R}_k, \mathcal{M}_k$ | frame of rack $k$; frame of its ArUco marker (OpenCV convention, $z$ out of the marker) |
| $T^{A}_{B}$ | pose of frame $B$ in frame $A$ |
| $\mathbf{c}_{ij}$ | centre of cell $(i,j)$ in $\mathcal{R}$ (3 × 5 cells, pitch 41 mm, free width 29 mm) |
| $z_f, z_r$ | cell floor / rim height in $\mathcal{R}$ (6 mm / 78 mm) |
| $T^{\mathcal{R}}_{\mathcal{M}}, h_m, s$ | marker mounting on the rack, height of its centre above the table (39 mm), side length (40 mm) |
| $K, \mathbf{d}$ | camera intrinsics and distortion (from `camera_info`) |
| $\mathbf{g}$ | nominal grasp: tube bottom 122 mm along tool $z$ ($= 10$ mm pad offset $+\,112$ mm grasp height) |
| $(x_k, y_k, \psi_k)$ | planar pose of rack $k$ in $\mathcal{B}$ |
| $R_z(\theta)$ | rotation by $\theta$ about $z$ |
| $\mathbf{q}, \mathbf{q}_0$ | arm joint configuration (6 joints, limits $\pm\bar q_j \approx \pm 2.6$ rad); current configuration |

---

## Algorithm 1 — Destination-rack placement *(simulation only)* [`workspace.py`]

The rack is kept at a fixed, convenient pose,
$(x, y, \psi) = (0.31, -0.13, 0^\circ)$ in $\mathcal{B}$ (every cell 0.245–0.428 m
from the base axis), which must pass the same checks as lines 7–10 below. The
controller does not know this pose: it still finds the rack by its marker
(Algorithms 2–3). Random placement (below) is optional, for testing.

```
Require: rack model L, poses of racks already placed P, rules
         (r_min = 0.22 m, r_max = 0.44 m, β_max = 90°, α_max = 30°, margin = 3 cm)
Ensure:  planar pose (x, y, ψ) of the destination rack in B
 1: loop
 2:     r ← sqrt( U(r_min², r_max²) )                 ▷ uniform over the annulus area
 3:     β ← U(−β_max, β_max)                          ▷ bearing: in front of the robot
 4:     (x, y) ← r·(cos β, sin β)
 5:     ψ ← β + U(−α_max, α_max)                      ▷ marker (on rack −x face) faces the base ± α_max
 6:     C ← { (x, y) + R_z(ψ)·c_ij[x,y] : all cells (i, j) }
 7:     if  r_min ≤ ‖c‖ ≤ r_max  ∀ c ∈ C                ▷ every cell inside top-down reach
 8:        and angle(R_z(ψ)·(−1, 0), −(x, y)) ≤ α_max  ▷ marker visible from the robot
 9:        and |atan2(y, x)| ≤ β_max
10:        and ¬Overlap(footprint(x, y, ψ), footprint(p) ⊕ margin)  ∀ p ∈ P   ▷ separating-axis test
11:     then return (x, y, ψ)
```
*Notes.* $r_{\max}$ was validated by IK: with the tube 9 cm above the rim, cells at
0.45 m failed for 4 of 25 sampled racks; at 0.44 m, 30/30 sampled racks had every
cell reachable. The sampled pose is written to the scene file that Gazebo is
launched from; that file is the ground truth used for scoring.

---

## Algorithm 2 — Rack pose from one image [`aruco.py`]

```
Require: image I (time-stamped t), K, d, marker models {k: (s, T^R_M, h_m)},
         camera pose T^B_C(t) from TF at the image time
Ensure:  planar rack estimates {k: (x_k, y_k, ψ_k)}
 1: Q ← DetectMarkers(I)          ▷ AprilTag corner refinement; 8×8 px per bit cell
 2: for each detected marker (k, corners u_1..u_4) ∈ Q do
 3:     {(T^C_M,a , e_a)}_{a=1,2} ← IPPE-Square(u_1..4, s, K, d)     ▷ both planar-pose solutions
 4:     keep candidates with e_a ≤ max(2 px, 3·min_a e_a)
 5:     T^B_M ← argmin over kept a of | asin( n_z(T^B_C · T^C_M,a) ) |   ▷ upright prior: marker face is vertical
 6:     ▷ position from geometry, not from apparent size:
 7:     u_c ← intersection of the diagonals (u_1,u_3) and (u_2,u_4)        ▷ exact image of the marker centre
 8:     ρ ← R^B_C · normalize( K⁻¹ [undistort(u_c); 1] ),   o ← t^B_C
 9:     if ρ_z > −0.17 then discard                                        ▷ ray within ~10° of horizontal
10:     p ← o + ((h_m − o_z) / ρ_z) · ρ                                      ▷ intersect the plane z = h_m
11:     T^B_M ← (p, rotation of T^B_M)
12:     T^B_R ← T^B_M · (T^R_M)⁻¹
13:     (x_k, y_k) ← translation_xy(T^B_R),   ψ_k ← atan2(R_21, R_11)       ▷ rack stands on the table
14: return {k: (x_k, y_k, ψ_k)}
```
*Notes.* A single marker's distance (from its apparent size) is its least
accurate quantity. In Gazebo, using it instead of line 10 put the racks
3.4 mm too far away; the ray–plane intersection reduced the error to
0.5–0.9 mm. The upright prior (line 5) resolves the two-fold ambiguity of a
square seen at an angle.

---

## Algorithm 3 — Active rack localisation [`perception.py`]

```
Require: wanted marker ids W (source + destinations); rolls Φ = {0°, 90°, −90°, 180°}
Ensure:  rack estimates {k: (x_k, y_k, ψ_k)} in B
 1: O ← ∅
 2: for β ∈ {−70°, −35°, 0°, 35°, 70°} do                         ▷ coarse scan of the workspace
 3:     e ← (0.12 cos β, 0.12 sin β, 0.30)                        ▷ camera position (m, in B)
 4:     V ← { LookAt(e, target = (0.30 cos β, 0.30 sin β, 0), φ) : φ ∈ Φ }
 5:     if MoveCamera(V) fails then continue                      ▷ view unreachable at every roll
 6:     wait 0.5 s;  O ← O ∪ Algorithm 2 on 2 new frames
 7:     if all k ∈ W seen then break
 8: Ê ← Fuse(O)                                                     ▷ coarse estimates
 9: add the racks Ê to the planning scene                          ▷ before moving close to them
10: for each k ∈ Ê do                                              ▷ close-up refinement
11:     m ← marker position, n ← horizontal marker normal (from Ê_k and T^R_M)
12:     for (d, ε, γ) ∈ {0.24, 0.20, 0.28, 0.32} × {40°, 50°, 30°, 60°} × {0°, ±20°, ±40°} do
13:         e ← m + d·( cos ε · R_z(γ) n + sin ε · ẑ )             ▷ oblique view facing the marker
14:         if MoveCamera({ LookAt(e, m, φ) : φ ∈ Φ }) succeeds then
15:             O_k ← Algorithm 2 on 5 new frames, restricted to k
16:             if O_k ≠ ∅ then break
17:     E_k ← Fuse(O_k) if O_k ≠ ∅ else Ê_k
18: return E

Fuse(O): x, y ← median;  ψ ← atan2( mean sin ψ, mean cos ψ )

MoveCamera(V):                      ▷ V: one camera position at every roll in Φ
 1: A ← { (Q, T) : T ∈ V,  Q ← NearestIK(T · (T^T_C)⁻¹) exists }   ▷ Algorithm 7
 2: if A = ∅ then fail
 3: (Q*, ·) ← argmin over A of ‖Q − q_0‖₁       ▷ the image rotation is irrelevant to detection;
                                                ▷ a wrist turned by 180° is pure motion
 4: MoveJoints(Q*)                              ▷ Algorithm 7
```
*Note.* Choosing the first reachable roll instead of the nearest one made the
close-up camera moves change the joints by 10–14 rad in total (up to 4.6 rad on
one joint).

---

## Algorithm 4 — Slot memory [`slots.py`]

```
Require: rack estimates E, destination racks D, routing table barcode → k
Ensure:  for each k ∈ D, an ordered list of free cells (targets in B)
 1: for k ∈ D ∩ keys(E) do
 2:     S_k ← [ ( (x_k, y_k) + R_z(ψ_k)·c_ij[x,y],  z_f )  for all cells (i, j) ]
 3:     sort S_k by distance from the base, farthest first   ▷ the arm never reaches over placed tubes
 4:     S_k ← { s ∈ S_k : IK exists above s (tube bottom at rim + 9 cm) and at s (floor + 4 mm),
                          gripper yaw ψ_k + 45° }          ▷ NearestIK, Algorithm 7
 5:     free_k ← S_k;  reserved_k, filled_k, blocked_k ← ∅

Reserve(k):      move the first cell of free_k to reserved_k and return it
Commit(s):       reserved → filled
Release(s):      reserved → front of free     ▷ insertion never reached the cell
Block(s):        reserved → blocked           ▷ cell state unknown after a failure
Neighbours(s):   { s' ∈ filled_k : max(|i−i'|, |j−j'|) = 1 }
```
*Note.* The racks are scanned once; the memory is never refreshed by looking
again, as extra camera motion with a sample in the gripper is extra risk.

---

## Algorithm 5 — Insertion of the held tube [`insertion.py`]

```
Require: cell floor target p ∈ W, rack yaw ψ, release height h (tube bottom above the floor)
 1: q ← TopDown(yaw = ψ + 45°)        ▷ fingers towards the diagonal neighbours
 2: ToolFor(b) := b − R(q)·g          ▷ tool pose that puts the tube bottom at b (nominal grasp)
 3: z_rim ← p_z + (z_r − z_f)
 4: MoveFree(ToolFor(p_xy, z_rim + 0.09), q)            ▷ Algorithm 7; clears placed tubes (68 mm tall)
 5: MoveLinear(ToolFor(p_xy, z_rim + 0.01), q)          ▷ collision-checked
 6: MoveLinear(ToolFor(p_xy, p_z + h), q, v = 3 cm/s)   ▷ open loop, no collision check: walls may guide the tube
 7: Release()                                           ▷ drop the grasp; fingers stay "just clear" of the tube
 8: MoveLinear(up 8 cm)
```
*Notes (measured on the gripper's collision meshes).* At full depth the fingers
are level with the tops of tubes in adjacent cells. With the fingers closed they
span 73 × 24 mm and clear all eight neighbours by only 5 mm, and only at a 45°
gripper yaw (−5 mm at 0°/90°). Opening them to release spans 120 mm and hits a
neighbour at any yaw. Hence line 7 does not open the fingers, and Algorithm 6
chooses $h$.

---

## Algorithm 6 — Sorting run [`pipeline.py`]

```
Require: tubes τ_1..τ_n held one at a time by the grasping module; routing table
 1: planning scene ← table
 2: E ← Algorithm 3 (W = {source} ∪ D)
 3: planning scene ← table ∪ racks(E) ∪ volume above the source rack (full of tubes)
 4: memory ← Algorithm 4 (E)
 5: q_home ← ChooseHome(first, middle and last free cell)   ▷ Algorithm 7, fixed for the run
 6: for τ ∈ (τ_1..τ_n) do
 7:     MoveJoints(q_home);  HoldAtHome(τ)    ▷ same home every time (Alg. 7); grasping module
                                              ▷ (sim: place τ in the gripper)
 8:     b ← ReadBarcode(τ);  k ← route(b)    ▷ barcode module; fixed table
 9:     s ← memory.Reserve(k)                 ▷ if none is free: report "no slot", put τ down
10:     h ← 65 mm if memory.Neighbours(s) ≠ ∅ else 4 mm
            ▷ drop-in: fingertips stay 7 mm above neighbouring tubes; tube bottom 7 mm inside the cell
11:     try
12:         Algorithm 5 (T^W_B · s, ψ_k + yaw(T^W_B), h)
13:         memory.Commit(s);  planning scene ← planning scene ∪ cylinder(τ at s)
14:     catch failure in phase φ
15:         if φ ∈ {descent, release, retreat} then memory.Block(s) else memory.Release(s)
16:         Recover()                         ▷ release, move up 10 cm
```

---

## Algorithm 7 — Free-space motion [`moveit_client.py`]

```
Require: goal tool pose T (in W), current joints q_0, limits q̄, margin μ = 0.3 rad
NearestIK(T):
 1: S ← ∅
 2: for i = 1..12 do                            ▷ the arm has several IK solutions per tool pose
 3:     seed ← q_0 if i = 1;  q_0 + N(0, 0.3²) if i ≤ 6;  else U(−0.8 q̄, 0.8 q̄)
 4:     if KDL-IK(T, seed) finds a collision-free q then S ← S ∪ {q}
 5: if S = ∅ then fail
 6: S' ← { q ∈ S : min_j (q̄_j − |q_j|) ≥ μ }   ▷ room for the straight-line moves that follow
 7: return argmin_{q ∈ S'} ‖q − q_0‖₁   if S' ≠ ∅,   else argmax_{q ∈ S} min_j (q̄_j − |q_j|)

MoveJoints(Q):
 8: plan ← Pilz-PTP(q_0 → Q)                    ▷ all joints along a straight line in joint space,
                                                ▷ synchronised trapezoidal profile; deterministic
 9: if plan is not collision-free then
10:     plan ← OMPL-RRTConnect(q_0 → Q)         ▷ fallback: search around the obstacle
11: Execute(plan)                               ▷ an execution failure is reported, never re-planned

MoveFree(T):  MoveJoints(NearestIK(T))

ChooseHome(cells c_1..c_m):
12: H ← { q ∈ IK-solutions(home pose) : margin(q) ≥ μ }            ▷ 24 seeds
13: for each c_i:  A_i ← { q ∈ IK-solutions(ToolAbove(c_i)) : margin(q) ≥ μ }
14: return argmin_{h ∈ H} Σ_i min_{a ∈ A_i} ‖h − a‖₁   ▷ home in the same arm branch as the insertions
```
*Home.* Every tube starts from the same configuration $\mathbf{q}_{home}$
(Algorithm 6, lines 5 and 7), chosen to be closest to the configurations used
above the destination cells. Two simpler rules were tried and rejected:
re-solving home "nearest to the current joints" gave a different configuration
after the camera scan, which the first insertion had to unwind (10.5 rad); fixing
it from the robot's start pose put home in another arm branch, so every
home ↔ cell move cost ≈ 10 rad and the run's total doubled (97 vs 56 rad).

*Notes.* Previously the goal was the IK solution *farthest* from the joint limits,
found from random seeds, and OMPL RRTConnect planned to it. That goal was often a
different arm configuration (base turned, elbow or wrist flipped), so the arm
swung "around the world" and the joint controller sometimes fell behind and
aborted. With NearestIK + PTP + ChooseHome, the home ↔ above-cell moves (holding
a tube) take 6.7–7.5 s instead of 9.1–16.1 s and change the joints by 2.1–3.2 rad
in total;
PTP found a collision-free plan for every free move tested, so the OMPL fallback
was not used. Straight-line Cartesian moves (Algorithm 5, lines 5, 6, 8) are used
only for the short vertical moves: a Cartesian path is a single interpolated
line with no search, which fails on obstacles, joint limits and singular poses
over longer distances.
