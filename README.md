# SurfInst-GS

**Surface-Aligned Contrastive Instance Gaussian Splatting SLAM with Lightweight Semantic Purification and Multi-Plane Editing**

**Author:** Zhenzhong Cao  
**Paper (Preprint V1):** [Download PDF (IEEE Transactions Regular Paper)](https://zhenzhongcao.github.io/SurfInst-GS/assets/SurfInst_GS_Preprint_V1.pdf)  
**Project Page:** [https://zhenzhongcao.github.io/SurfInst-GS/](https://zhenzhongcao.github.io/SurfInst-GS/)  
**Repository:** [https://github.com/zhenzhongcao/SurfInst-GS](https://github.com/zhenzhongcao/SurfInst-GS)

<p align="center">
  <img src="docs/assets/figures/architecture_surfinst_gs.png" width="100%" alt="SurfInst-GS System Architecture" />
</p>

---

## Highlights

1. **Surface-Aligned Contrastive Gaussian Optimization (~30 FPS Online):** Couples 2DGS-inspired surface flatness regularization with a compact 12-d unit-sphere contrastive instance field and semantic-gradient native splitting, sustained at ~30 FPS via asynchronous keyframe semantics (`FastSAM` + `MobileCLIP`) and 0.33 s exact sensor-depth visibility posterior lifting.
2. **Lightweight Multi-View Semantic & Topological Purification (~4 s Offline):** Eliminates heavy MLLM post-processing (such as AT-MLLM in OpenGS-Fusion) by lifting visibility-ranked Top-3 HD keyframe crops through `SigLIP2-SO400M` + Dual-Space Z-Score fusion, softly demoting leaked structural backgrounds, merging fragmented instances via a single semantic-geometric affinity formula, and removing wall-bleed ghosts via 3D connected components and color-normal bilateral CRF.
3. **Orthogonal Support-Plane Decomposition for 3DGS Editing (~2–3 s Interactive):** Exploits the surface-aligned Gaussian geometry to handle single-plane support removal (floor, wall, ceiling, tilted wall) and seamlessly generalize to 1–3 orthogonal intersecting planes via sequential RANSAC, half-space seam clipping, multi-view LaMa-guided local 3DGS optimization, and physical support-graph co-removal / gravity-drop.
4. **Downstream Embodied Mobile Manipulation (Zero-Training Plug-in):** Directly leverages the purified, metric, surface-aligned 3DGS instance map inside `SurfInst-GS Studio` for language-guided pick-and-place (`Qwen3-VL-2B` instruction parsing + Dual-Space `SigLIP2`/HSV grounding + `2.5D Splat-Nav` collision-free corridors + `C++ GPD` 6-DoF grasp synthesis + physics-aware conformal placement + live CUDA 3DGS first-person rendering).

### Replica 8-Scene Summary

| Method | Mapping FPS | Offline Time | PSNR (dB) | Depth L1 (cm) | Global-102 mIoU | Table-I mIoU (%) | Table-I mAcc (%) | 3D Inst F1@50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DualMap (RA-L'25) | ~12 | Online | -- | -- | 0.2538 | -- | -- | -- |
| OpenGS-Fusion (Repro) | 1.02 | -- | 32.45 | -- | 0.0741 | 18.10 | 31.04 | 0.1799 |
| OpenGS-Fusion* (w/ AT-MLLM) | 1.02 | -- | 32.45 | -- | -- | **35.88** | 49.19 | -- |
| **SurfInst-GS (Ours)** | **~30.0** | **4.07 s** | **37.37** | **3.81** | **0.3219** | 35.40 | **55.13** | **0.4942** |

---

## Repository Structure

```text
SurfInst-GS/
├── slam/         # Surface-aligned contrastive 3DGS SLAM (G-ICP + CUDA rasterizer + multi-plane hole refinement)
├── dualmap/      # Asynchronous keyframe semantic worker, evaluation suite & Viser Studio
│   └── applications/
│       ├── gs_instance_studio.py     # Interactive 3DGS instance query, editing & scene switcher
│       ├── embodied_robot_plugin.py  # Optional toggleable VLM mobile manipulation plugin (Section 5)
│       └── _cuda_fpv_worker.py       # Resident CUDA diff_gaussian_rasterization FPV renderer (~2.5 ms/frame)
├── scripts/      # Portable launchers for Stage I/II/III, Replica-8 benchmark, Viser Studio & demo recorder
├── model/        # Pretrained local checkpoints (download from Google Drive below)
└── docs/         # Static GitHub Pages project website (Full-Pipeline + Embodied demos, 360° comparisons & ablations)
```

---

## 1. Tested Hardware & Software Environment

All reported runtime (~30 FPS online mapping, 4.07 s Stage-II purification, ~2–3 s Stage-III editing) and Replica 8-scene benchmarks were measured on the following workstation:

| Component | Specification |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 5090 D (32 GB VRAM, Driver 580.126.09) |
| **CPU** | Intel Core Ultra 9 285K (24 Cores) |
| **Memory** | 64 GB RAM |
| **OS** | Ubuntu 22.04.5 LTS (Linux 6.8.0) |
| **SLAM Env (`gsicpslam`)** | Python 3.9 · PyTorch 2.7.0 + CUDA 12.8 |
| **Semantic Env (`dualmap`)** | Python 3.10 · PyTorch 2.14.1 + CUDA 13.0 |

---

## 2. Environment Setup

SurfInst-GS uses two isolated Conda environments so the CUDA 3DGS/G-ICP SLAM backend (`gsicpslam`) and the open-vocabulary foundation model worker (`dualmap`) stay cleanly decoupled with zero dependency conflicts.

### 2.1 SLAM & 3DGS Environment (`gsicpslam`)

```bash
conda create -n gsicpslam python=3.9 -y
conda activate gsicpslam

# Install PyTorch matching your CUDA toolkit (tested with CUDA 12.8)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install numpy scipy open3d opencv-python plyfile tqdm pyyaml matplotlib

# Build bundled CUDA / C++ extensions
cd slam/submodules/diff-gaussian-rasterization && pip install --no-build-isolation . && cd ../../..
cd slam/submodules/simple-knn && pip install --no-build-isolation . && cd ../../..
cd slam/submodules/fast_gicp && mkdir -p build && cd build && cmake .. && make -j$(nproc) && cd .. && pip install --no-build-isolation . && cd ../../..
```

### 2.2 Semantic Worker, Stage-II & Viser Studio Environment (`dualmap`)

```bash
conda create -n dualmap python=3.10 -y
conda activate dualmap

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install open_clip_torch ultralytics timm transformers scipy open3d opencv-python plyfile pyyaml tqdm viser
```

*(If your Conda installation is not under `~/miniconda3`, export `GSICP_PY=/path/to/gsicpslam/bin/python` and `DUALMAP_PY=/path/to/dualmap/bin/python` before running the scripts.)*

---

## 3. Pretrained Models

Download the bundled model pack (**`surfinst_gs_models.zip`**, ~312 MB) from Google Drive and extract it into `SurfInst-GS/model/`:

- **Google Drive Link:** [Download `surfinst_gs_models.zip` (~312 MB)](https://drive.google.com/file/d/12UKTDvmyyuIlOGxKGAs4yNn1TldkiKFy/view?usp=drive_link)

Expected `model/` directory layout:
```text
model/
├── FastSAM-s.pt        # (23 MB)  Stage I real-time 2D instance segmentation
├── yolov8l-world.pt    # (92 MB)  Stage I open-vocabulary keyframe detector
├── big-lama.pt         # (197 MB) Stage III single- & multi-plane 3DGS hole inpainting
└── mobile_sam.pt       # (39 MB)  Auto-downloaded on first run if absent
```

The following `open_clip` vision-language models are downloaded automatically from HuggingFace on first run:
- `MobileCLIP-S2` (`datacompdr`) — Stage I online keyframe embeddings
- `SigLIP2-SO400M` (`hf-hub:timm/ViT-SO400M-14-SigLIP2-378`) — Stage II ~4 s offline semantic purification

---

## 4. Dataset Preparation (Replica)

Download the standard Nice-SLAM Replica RGB-D sequences (`room0`–`room2`, `office0`–`office4`) and (optionally, for quantitative semantic/instance evaluation) the Replica GT meshes:

```bash
# Example directory layout
/path/to/Replica/
├── room0/
│   ├── results/        # frame000000.jpg, depth000000.png, ...
│   └── traj.txt
├── room1/
...
└── office4/
```

---

## 5. Running & Reproducing SurfInst-GS

### Stage I: Real-Time Surface-Aligned Contrastive 3DGS SLAM (~30 FPS)

```bash
bash scripts/run_surfinst_online.sh /path/to/Replica/room0 output/surfinst_room0
```

Outputs `output/surfinst_room0/scene_instances.ply`, `scene.ply`, `inst_feat.npy`, `instances.pkl`, and `traj_est.npy`.

### Stage II: Lightweight Semantic & Topological Purification (~4 s)

```bash
conda activate dualmap
python scripts/run_lightweight_stage2.py \
  --data_dir output/surfinst_room0 \
  --dataset_dir /path/to/Replica/room0 \
  --cam_cfg slam/configs/Replica/caminfo.txt
```

Automatically backs up the Stage-I map to `scene_instances_pre_stage2.ply` and writes the purified 3DGS instance map (`scene_instances.ply`) and updated dual-space open-vocabulary features (`instances.pkl`).

### Stage III: Single- & Multi-Plane 3DGS Editing (~2–3 s)

```bash
conda activate gsicpslam
python scripts/run_multiplane_edit.py \
  --data_dir output/surfinst_room0 \
  --target_oid 16 \
  --support_mode co_remove \
  --out_dir output/surfinst_room0/edit_demo
```

Supports automatic 1–3 orthogonal support-plane detection (floor, vertical walls, ceiling, tilted walls) with half-space intersection seam clipping and support-graph dependent handling (`--support_mode co_remove | gravity_drop | none`).

### Full 8-Scene Replica Benchmark (Stage I + Stage II + Evaluation)

```bash
bash scripts/run_replica8_benchmark.sh /path/to/Replica output/replica8
```

### Interactive Viser 3DGS Studio (Segmentation, Open-Vocab Query, Editing & Embodied Robot Mode)

```bash
bash scripts/run_viser_studio.sh output/surfinst_room0 8080
# Open http://localhost:8080 in your browser
```

#### Downstream Application: Embodied Mobile Manipulation (Toggleable Section 5)

The purified, surface-aligned 3DGS instance map produced by **SurfInst-GS** directly supports downstream language-guided mobile manipulation inside Viser Studio without any scene-specific retraining. Toggle **Section 5 → `Enable Embodied Robot`** in the Studio sidebar (disabled by default for zero startup overhead) to activate:

- **Natural-Language Task Planning & Grounding:** Local `Qwen3-VL-2B-Instruct` parses bilingual (EN/ZH) commands (e.g., *"Pick up the blue cushion and place it on the small stool."* / *"Place the blue trash can on the white table."*), grounded via Dual-Space `SigLIP2` + 3DGS HSV color-attribute consistency and visualized on a wall-aligned Stage-0 global semantic/heatmap overview with gravity-aligned 3D OBBs.
- **2.5D Splat-Nav Safe Navigation & Swept-Arm Approach:** Plans collision-free floor-projected convex corridors directly over the live editable 3DGS scene (deleting/moving obstacles in Section 3 updates the free-space map immediately) and selects open-front standoff poses via 36-sector 3D swept-arm line-of-sight checks.
- **6-DoF Grasping & Physics-Aware Conformal Placement:** Synthesizes Top-8 6-DoF grasps with compiled `C++ GPD`, executes high-lift collision-free 4-DoF IK pick-and-place with a Franka Panda gripper, and writes placed objects directly back into `ObjectSplatState` (seamlessly compatible with Section 3 `Geo-IDW` / `LaMa` hole inpainting, Undo, and PLY export).
- **Live CUDA 3DGS First-Person HUD:** Streams real-time head-camera renders via a resident `diff_gaussian_rasterization` worker (~2.5 ms/frame) alongside an aligned top-down localization map and stage-by-stage VLM progress bar.

Optional environment variables for external embodied dependencies:
```bash
export SURFINST_VLM_DIR=/path/to/Qwen3-VL-2B-Instruct
export SURFINST_SPLATNAV_DIR=/path/to/splatnav
export SURFINST_GRASPSPLATS_DIR=/path/to/GraspSplats
export GSICP_PY=/path/to/miniconda3/envs/gsicpslam/bin/python
```

To reproduce the `1600×900` side-by-side Embodied Mobile Manipulation demo videos featured on the [Project Page](https://zhenzhongcao.github.io/SurfInst-GS/#full-demo):
```bash
conda activate dualmap
python scripts/record_embodied_demos.py --scene room0
python scripts/record_embodied_demos.py --scene office3
```

---

## Citation

```bibtex
@article{surfinst_gs_2026,
  title   = {SurfInst-GS: Surface-Aligned Contrastive Instance Gaussian Splatting SLAM
             with Lightweight Semantic Purification and Multi-Plane Editing},
  author  = {Cao, Zhenzhong},
  journal = {Preprint},
  year    = {2026}
}
```

## Acknowledgements

We gratefully acknowledge the open-source codebases that made this project possible:
- [GS-ICP-SLAM](https://github.com/Lab-of-AI-and-Robotics/GS_ICP_SLAM) (ECCV 2024)
- [DualMap](https://github.com/Eku127/DualMap) (IEEE RA-L 2025)
- [OpenGS-Fusion](https://github.com/hustvl/OpenGS-Fusion) (IEEE/RSJ IROS 2025)
