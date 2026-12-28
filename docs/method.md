# Where the points come from

[SpanSfM](../README.md) · [Run the inspector](guide.md#inspect) · [Model format](#model-format)

![One Garden projection with tracks, extra depth points and the complete cloud](images/cover.webp)

*Garden from left to right. Dark points are feature tracks. Orange points are depth additions. The final band shows the combined cloud in photographic color.*

On [Garden](../benchmarks/results/views.csv), the solver registered 185 cameras and returned 277,212 points. The point order records how the geometry was built. Reading the array from the beginning gives three successive reconstructions.

| Point range in `X` | Added | Evidence |
|---|---:|---|
| `[:89011]` | 89,011 | Tracks retained after pose refinement and uncertainty checks |
| `[89011:96635]` | 7,624 | 5,689 recovered from existing tracks and 1,935 from pairs |
| `[96635:]` | 180,577 | Depth candidates supported by additional views |

All three share the final camera poses. The counts above come from the recorded Garden run. For a different model, read `initial_count` and `sparse_count` directly.

![Same viewpoint before and after depth fusion on Garden and Kitchen](images/fusion.webp)

*Garden above, Kitchen below. The left column includes all observed tracks. The right column adds depth samples. Each pair uses the same point size and projection.*

## From photos to poses

1. Probe texture on up to 13 frames. Decode JPEGs in parallel, build the RGB pyramid and detect up to 1,024 SIFT features per view at 448 or 640 pixels wide. [Profiles](../spansfm/config.py) depend on observed corner counts. No scene name enters this decision.
2. Combine nearby frames with candidates from a descriptor search. Enforce local motion consistency and build tracks across at least three views. A two-view seed starts [incremental registration](../spansfm/registration.py). Resection and bundle adjustment grow the map.
3. Refine image locations with optical flow, then sample 64 depth planes and refine patches with photometric and geometric checks. Retry unregistered views against the registered map. If fewer than seven views reach the depth stage, keep the sparse reconstruction and skip depth fusion.

## Recovering tracks

For camera centre $C_i$ and unit bearing $d_i$, let $P_i = I-d_i d_i^T$. The squared distance to the viewing ray is $\|P_i(X-C_i)\|^2$ for a point in front of the camera. The [triangulator](../csrc/cloud/triangulate.cpp) solves a weighted three-variable system

$$
\left(\sum_i w_i P_i\right) X = \sum_i w_i P_i C_i.
$$

Depth, residual and parallax checks reject ambiguous tracks. Unassigned two-view matches must also pass a mutual consistency check. This step leaves the cameras unchanged.

## Reusing the sweep

Garden produced 1,398,600 depth grid locations. The [guided patch search](../spansfm/sweep.py) selected 129,870 seeds for pose refinement. The [fusion stage](../spansfm/fusion.py) can still use the full grid. A sample with an uncertain position along an edge can have a reliable depth when seen from several other cameras.

For an anchor depth, project its point into up to 24 other depth maps, excluding the anchor and the three cameras used by its sweep. Let $z_i$ be the projected depth, $\Delta_i$ the observed minus projected depth and $s_i$ the target correlation. For valid, geometrically consistent projections with $|e_i|<1$, use

$$
e_i = \frac{\Delta_i}{0.03z_i}, \qquad w_i=s_i(1-e_i^2).
$$

A closer surface can occlude a point. A much deeper surface ($e_i>1.5$) instead contributes its score to the free-space conflict sum $F$. The [CUDA kernel](../csrc/cloud/consensus.cu) requires

$$
\sum_i w_i-0.5 F \ge 2.3, \qquad
\sum_i w_i \min(1,25\sin^2\theta_i)\ge 0.75,
$$

where $\theta_i$ is the angle between viewing rays. The second test limits agreement from almost coincident cameras. Different depth maps may share source views.

Only one scalar changes, the depth along the anchor ray. If $\beta_i$ is the derivative of target depth with respect to anchor depth, the regularized solution is

$$
\delta = \underset{x}{\arg\min}\left[x^2+\sum_i w_i(\beta_i x-\Delta_i)^2\right]
= \frac{\sum_i w_i \beta_i \Delta_i}{1+\sum_i w_i \beta_i^2}.
$$

A spatial hash keeps the strongest candidate in each occupied slot. Cell width is 1.4% of the mean camera radius. Hash collisions can drop points. The depth stage adds no feature detection, descriptor matching or bundle adjustment pass.

## Model format

The reconstruction is defined up to a global similarity. Indices start at zero. Pixel coordinates place the first pixel centre at (0, 0).

| Array in `cloud.npz` | Meaning |
|---|---|
| `files`, `K` | Ordered input names and shared 3 × 3 calibration |
| `R`, `t` | World-to-camera transforms, $x_c=RX+t$. Unregistered rows contain NaNs |
| `X`, `rgb` | World points and 8-bit RGB, in the same order as the binary PLY |
| `initial_count`, `sparse_count` | End indices of the original filtered tracks and all sparse tracks |
| `ci`, `pi`, `uv` | Camera ID, point ID and pixel position for each sparse observation |
| `depth_anchor` | For each remaining point, source camera and flattened grid position |
| `depth_votes` | Support, free-space conflict, angular support and anchor score |

The [COLMAP exporter](../tools/export_colmap.py) adds 0.5 to both principal point and observations to match COLMAP's pixel convention. It writes only registered cameras and points with observation tracks. Use the PLY for all points.

## Read a reconstruction

```python
import numpy as np

with np.load("runs/views/garden/cloud.npz", allow_pickle=False) as cloud:
    boundary = int(cloud["sparse_count"])
    tracks = cloud["X"][:boundary]
    depth = cloud["X"][boundary:]
    cameras, votes = cloud["depth_anchor"][:, 0], cloud["depth_votes"]
    assert len(depth) == len(cameras) == len(votes)
    print(len(tracks), len(depth))
```

For one tracked point `j`, use `pi == j` to select the corresponding rows of `ci` and `uv`. For a depth point at index `j`, read row `j - sparse_count` of `depth_anchor` and `depth_votes`. These store the source and aggregate checks. The individual voting cameras are not saved.
