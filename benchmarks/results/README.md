# SpanSfM measurements

[InstantGS](instantgs/README.md) · [Point coverage](#point-coverage) · [Pose robustness](#pose-robustness) · [Latency](#latency) · [Scene details](#scene-details) · [Reproduce](../README.md)

## Point coverage

Across the five ScanNet++ DSLR development scenes, sparse tracks scored **53.66%** mean F1 at 5 cm. Sampling the fused cloud at the same point count gave **63.34%** (+9.68 percentage points). The full cloud scored **72.24%**.

Each scene uses one alignment fitted to camera centres. The full cloud contains tracks and depth points. For the matched count, we average eight uniform draws from the full cloud, each the size of the sparse set.

| Point set | Mean points | Point → mesh | Mesh → point | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Sparse tracks | 34,016 | 4.60 cm | 13.51 cm | 87.45% | 39.04% |
| Matched count | 34,016 | 2.85 cm | 10.49 cm | 90.96% | 48.99% |
| Full cloud | 135,001 | 2.86 cm | 8.03 cm | 90.97% | 60.06% |

Chamfer distance (CD, cm) sums the two mean nearest-neighbour distances to and from laser mesh vertices. Precision, recall and F1 use a 5 cm threshold. [Geometry CSV](geometry.csv)

| Scene | Sparse F1 | Matched F1 | Full F1 | Sparse CD | Matched CD | Full CD |
|---|---:|---:|---:|---:|---:|---:|
| Workshop | 38.88% | 51.46% | 68.06% | 31.86 | 16.39 | 12.47 |
| Bedroom | 55.54% | 64.77% | 69.00% | 18.32 | 15.89 | 13.99 |
| White bathroom | 64.55% | 73.24% | 79.82% | 11.17 | 9.65 | 7.69 |
| Amber bathroom | 52.78% | 54.53% | 64.71% | 13.82 | 12.64 | 10.24 |
| Kitchen | 56.55% | 72.71% | 79.62% | 15.43 | 12.15 | 10.03 |
| **Mean** | 53.66% | 63.34% | 72.24% | 18.12 | 13.35 | 10.88 |

## Pose robustness

All photos are undistorted and calibrated. For each pair, *e* is the larger of the rotation and translation-direction errors. AUC at *t* degrees is the mean of `max(0, 1 − e/t)` as a percentage. Missing cameras score zero on every affected pair. We average scenes equally and pool camera counts.

| Dataset | Complete scenes | Cameras | AUC 1° | 3° | 5° | 10° |
|---|---:|---:|---:|---:|---:|---:|
| Mip-NeRF 360 | 7/9 | 1,935/1,940 | 88.60 | 94.84 | 96.40 | 97.70 |
| ETH3D DSLR | 10/25 | 796/898 | 52.80 | 60.75 | 62.91 | 64.99 |
| Tanks and Temples | 19/21 | 7,442/7,467 | 78.34 | 86.91 | 88.83 | 90.44 |
| **All 55 scenes** | 36/55 | 10,173/10,305 | 68.41 | 76.32 | 78.29 | 80.06 |
| 13 scenes · all views | 10/13 | 2,974/2,980 | 87.05 | 94.45 | 96.22 | 97.67 |
| 13 scenes · training | 9/13 | 2,590/2,602 | 85.38 | 93.11 | 95.01 | 96.58 |
| ScanNet++ DSLR | 5/5 | 2,673/2,673 | 71.99 | 89.39 | 93.45 | 96.66 |

A complete scene registers every camera. The 55-scene total combines only the first three datasets. The separate 13-scene set reuses Mip-NeRF 360 and adds Train and Truck from the 3DGS archive plus two Deep Blending scenes. The training split omits every eighth photo from both reconstruction and scoring.

### Where poses fail

These five scenes have the lowest AUC at 5° in the 55-scene suite. A retained pair has two registered cameras. The last column divides the overall score by the fraction of pairs retained.

| Scene | Cameras | Pairs retained | AUC 5° · all | AUC 5° · retained |
|---|---:|---:|---:|---:|
| `meadow` | 5/15 | 10/105 | 0.00 | 0.00 |
| `botanical_garden` | 7/30 | 21/435 | 4.74 | 98.23 |
| `pipes` | 8/14 | 28/91 | 22.77 | 73.99 |
| `exhibition_hall` | 68/68 | 2,278/2,278 | 23.88 | 23.88 |
| `lecture_room` | 18/23 | 153/253 | 28.77 | 47.57 |

## Latency

Seconds per scene. After one warmup, we select the median-time run of three for all scores and stage timings. The table reports scene means and the median total across scenes. [Individual runs](timings.csv)

| Dataset | Extract | Match | Solve | Mean total | Median total |
|---|---:|---:|---:|---:|---:|
| Mip-NeRF 360 | 0.669 | 0.095 | 1.405 | 2.168 | 1.940 |
| ETH3D DSLR | 0.307 | 0.031 | 0.688 | 1.026 | 0.962 |
| Tanks and Temples | 0.630 | 0.156 | 1.899 | 2.685 | 2.595 |
| **All 55 scenes** | 0.490 | 0.089 | 1.268 | 1.847 | 1.571 |
| 13 scenes · all views | 0.636 | 0.097 | 1.416 | 2.149 | 1.989 |
| 13 scenes · training | 0.554 | 0.085 | 1.301 | 1.940 | 1.936 |
| ScanNet++ DSLR | 1.387 | 0.201 | 2.870 | 4.458 | 3.524 |

Extraction includes manifest reading, JPEG decoding and feature extraction. Solving includes refinement and depth fusion through GPU synchronization. Preparation, process startup, saving and evaluation are excluded.

## Scene details

Sparse and full are point counts before and after depth fusion. Each CSV also includes AUC at 3° and 10°, image dimensions and stage times.

[All views · 13 scenes](views.csv) · [Training split · 13 scenes](train-only.csv) · [ETH3D · 25 scenes](eth3d.csv) · [Tanks and Temples · 21 scenes](tnt.csv) · [ScanNet++ · 5 scenes](scannetpp.csv)

<details>
<summary>All views · 13 scenes</summary>

| Scene | Cameras | AUC 1° | AUC 5° | Sparse | Full | Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| `bicycle` | 194/194 | 91.96 | 98.34 | 39,514 | 81,079 | 1.797 |
| `bonsai` | 292/292 | 90.07 | 98.01 | 47,837 | 193,827 | 2.408 |
| `counter` | 240/240 | 96.46 | 99.29 | 45,147 | 119,570 | 1.792 |
| `drjohnson` | 262/263 | 72.94 | 92.26 | 28,538 | 39,270 | 2.314 |
| `flowers` | 173/173 | 87.95 | 97.56 | 47,867 | 70,993 | 1.940 |
| `garden` | 185/185 | 97.45 | 99.49 | 96,635 | 277,212 | 2.177 |
| `kitchen` | 279/279 | 92.48 | 98.50 | 79,833 | 140,105 | 2.952 |
| `playroom` | 225/225 | 75.25 | 93.96 | 22,314 | 22,544 | 1.965 |
| `room` | 311/311 | 91.79 | 98.35 | 53,598 | 147,197 | 2.971 |
| `stump` | 121/125 | 87.37 | 91.77 | 33,927 | 47,958 | 1.802 |
| `train` | 301/301 | 90.68 | 98.04 | 74,184 | 99,859 | 2.162 |
| `treehill` | 140/141 | 61.89 | 86.26 | 45,056 | 62,767 | 1.671 |
| `truck` | 251/251 | 95.39 | 99.07 | 54,210 | 85,627 | 1.989 |

</details>

<details>
<summary>Training split · 13 scenes</summary>

| Scene | Cameras | AUC 1° | AUC 5° | Sparse | Full | Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| `bicycle` | 169/169 | 91.45 | 98.25 | 34,604 | 66,329 | 1.261 |
| `bonsai` | 255/255 | 90.41 | 98.08 | 44,215 | 176,460 | 2.086 |
| `counter` | 210/210 | 96.60 | 99.32 | 41,003 | 110,075 | 1.888 |
| `drjohnson` | 230/230 | 67.87 | 90.84 | 23,520 | 30,945 | 2.185 |
| `flowers` | 149/151 | 87.81 | 95.41 | 42,190 | 62,293 | 2.158 |
| `garden` | 161/161 | 96.51 | 99.30 | 91,612 | 255,928 | 1.999 |
| `kitchen` | 244/244 | 92.91 | 98.58 | 76,670 | 132,528 | 2.259 |
| `playroom` | 195/196 | 74.82 | 93.18 | 19,041 | 19,288 | 1.886 |
| `room` | 272/272 | 90.15 | 98.02 | 49,051 | 137,359 | 2.681 |
| `stump` | 102/109 | 81.06 | 85.92 | 25,607 | 33,113 | 1.646 |
| `train` | 263/263 | 90.24 | 97.90 | 66,223 | 88,344 | 1.936 |
| `treehill` | 121/123 | 55.13 | 81.33 | 39,542 | 53,191 | 1.607 |
| `truck` | 219/219 | 94.93 | 98.98 | 49,528 | 77,589 | 1.635 |

</details>

<details>
<summary>ETH3D · 25 scenes</summary>

| Scene | Cameras | AUC 1° | AUC 5° | Sparse | Full | Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| `botanical_garden` | 7/30 | 4.40 | 4.74 | 6,207 | 6,207 | 1.079 |
| `boulders` | 26/26 | 88.63 | 97.62 | 17,276 | 18,704 | 0.788 |
| `bridge` | 109/110 | 57.49 | 63.82 | 16,019 | 38,125 | 2.173 |
| `courtyard` | 29/38 | 39.98 | 51.47 | 13,985 | 27,653 | 1.277 |
| `delivery_area` | 44/44 | 92.89 | 98.58 | 9,572 | 15,684 | 0.613 |
| `door` | 7/7 | 35.29 | 81.46 | 4,698 | 4,699 | 0.804 |
| `electro` | 40/45 | 47.50 | 54.70 | 6,388 | 6,408 | 1.134 |
| `exhibition_hall` | 68/68 | 17.70 | 23.88 | 3,742 | 3,749 | 1.248 |
| `facade` | 68/76 | 66.09 | 72.03 | 33,206 | 208,977 | 1.571 |
| `kicker` | 30/31 | 75.72 | 89.44 | 5,454 | 13,044 | 0.969 |
| `lecture_room` | 18/23 | 20.15 | 28.77 | 705 | 708 | 0.880 |
| `living_room` | 57/65 | 64.12 | 74.03 | 6,772 | 21,014 | 1.872 |
| `lounge` | 6/10 | 20.39 | 30.19 | 34 | 34 | 0.478 |
| `meadow` | 5/15 | 0.00 | 0.00 | 3 | 3 | 0.441 |
| `observatory` | 27/27 | 66.56 | 92.68 | 4,505 | 4,844 | 0.738 |
| `office` | 22/26 | 37.05 | 55.86 | 749 | 773 | 0.802 |
| `old_computer` | 54/54 | 47.29 | 60.85 | 2,205 | 2,372 | 0.908 |
| `pipes` | 8/14 | 21.53 | 22.77 | 876 | 902 | 0.962 |
| `playground` | 38/38 | 65.45 | 83.22 | 4,991 | 5,003 | 1.394 |
| `relief` | 27/31 | 69.76 | 74.32 | 7,839 | 25,325 | 1.075 |
| `relief_2` | 25/31 | 50.36 | 57.11 | 8,080 | 13,015 | 1.202 |
| `statue` | 11/11 | 97.33 | 99.47 | 3,493 | 8,310 | 0.628 |
| `terrace` | 23/23 | 91.77 | 98.35 | 3,190 | 4,515 | 0.679 |
| `terrace_2` | 13/13 | 89.06 | 97.75 | 1,529 | 2,364 | 0.673 |
| `terrains` | 34/42 | 53.54 | 59.74 | 5,813 | 11,798 | 1.272 |

</details>

<details>
<summary>Tanks and Temples · 21 scenes</summary>

| Scene | Cameras | AUC 1° | AUC 5° | Sparse | Full | Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| `tnt_advn_Auditorium` | 298/298 | 76.91 | 93.58 | 27,623 | 48,236 | 2.614 |
| `tnt_advn_Ballroom` | 324/324 | 51.70 | 74.20 | 59,418 | 116,968 | 3.753 |
| `tnt_advn_Courtroom` | 301/301 | 71.25 | 86.79 | 58,818 | 90,753 | 2.126 |
| `tnt_advn_Museum` | 301/301 | 64.03 | 82.15 | 41,001 | 74,747 | 2.595 |
| `tnt_advn_Palace` | 484/501 | 26.45 | 33.79 | 74,961 | 107,572 | 3.974 |
| `tnt_advn_Temple` | 294/302 | 55.71 | 65.64 | 33,484 | 57,831 | 1.436 |
| `tnt_intrmdt_Family` | 152/152 | 90.20 | 98.01 | 42,263 | 74,734 | 1.471 |
| `tnt_intrmdt_Francis` | 302/302 | 91.00 | 98.08 | 48,088 | 65,221 | 2.536 |
| `tnt_intrmdt_Horse` | 151/151 | 94.31 | 98.86 | 22,688 | 34,720 | 1.041 |
| `tnt_intrmdt_Lighthouse` | 309/309 | 80.00 | 95.83 | 66,834 | 82,563 | 1.888 |
| `tnt_intrmdt_M60` | 313/313 | 87.86 | 97.54 | 69,042 | 111,224 | 2.757 |
| `tnt_intrmdt_Panther` | 314/314 | 91.60 | 98.28 | 62,485 | 97,946 | 1.919 |
| `tnt_intrmdt_Playground` | 307/307 | 95.80 | 99.15 | 81,757 | 117,150 | 1.289 |
| `tnt_intrmdt_Train` | 301/301 | 86.36 | 97.15 | 72,021 | 97,136 | 1.284 |
| `tnt_trng_Barn` | 410/410 | 86.77 | 95.69 | 89,871 | 114,074 | 2.785 |
| `tnt_trng_Caterpillar` | 383/383 | 92.36 | 98.39 | 79,033 | 122,400 | 2.710 |
| `tnt_trng_Church` | 507/507 | 52.99 | 64.32 | 66,374 | 137,467 | 5.868 |
| `tnt_trng_Courthouse` | 1,106/1,106 | 82.19 | 94.54 | 125,919 | 159,801 | 6.301 |
| `tnt_trng_Ignatius` | 263/263 | 88.69 | 97.70 | 67,891 | 114,927 | 2.641 |
| `tnt_trng_Meetingroom` | 371/371 | 89.83 | 97.91 | 46,896 | 91,906 | 3.472 |
| `tnt_trng_Truck` | 251/251 | 89.04 | 97.79 | 52,252 | 83,303 | 1.935 |

</details>

<details>
<summary>ScanNet++ · 5 scenes</summary>

| Scene | Cameras | AUC 1° | AUC 5° | Sparse | Full | Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| Workshop | 261/261 | 75.59 | 94.67 | 27,353 | 141,754 | 1.652 |
| Bedroom | 795/795 | 80.92 | 95.57 | 55,591 | 141,151 | 7.329 |
| White bathroom | 831/831 | 75.39 | 94.81 | 38,159 | 187,282 | 6.491 |
| Amber bathroom | 430/430 | 48.85 | 86.98 | 24,578 | 84,303 | 3.524 |
| Kitchen | 356/356 | 79.20 | 95.23 | 24,401 | 120,514 | 3.293 |

</details>
