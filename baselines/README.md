# Baselines

One driver per baseline family. Each driver clones the third-party code at a pinned commit, downloads the
third-party weights from their public locations, builds its Python environment under `$DAER_WORK/envs/<name>`,
evaluates the model under the protocols of this repository and writes
`$DAER_RESULTS/baselines/<tag>/<benchmark>/` in the layout of the 3DAlign-DAER test outputs (`scripts/eval_all.sh`).
No third-party code is copied into this repository: `sca3d/patch.py` edits a copy of the SCA3D clone, and
`pointclip_ulip/shims.py` / `openshape_ulip2/encoders.py` register pure-PyTorch replacements for compiled extensions
and unused imports of the official code at run time.

## Prerequisites

- The main environment (`requirements.txt`) as `python` (or `PYTHON=<interpreter>`), `git`, `curl`; a CUDA GPU for
  every row except Text2Shape (CPU). `openshape_ulip2/run.sh setup` compiles CUDA extensions (`nvcc` under
  `CUDA_HOME`, default `/usr/local/cuda`; `TORCH_CUDA_ARCH_LIST`, default `8.0`).
- Evaluation data and Uni3D towers: `bash scripts/download_eval_data.sh` (Uni3D test sets, Text2Shape data and
  captions, Parts2Words data release and test clouds, `uni3d-{b,l,g}`, EVA02-E-14-plus).
- Table 3: the 1M-gallery / query splits of the packed corpus (`scripts/build_retrieval_1m_splits.py`).
- GPUs are taken from `CUDA_VISIBLE_DEVICES`; `NGPU` (+ `PORT`) sets the `torchrun` width where a driver supports it.

## Rows

| Paper row | Benchmarks | Command | Output (`$DAER_RESULTS/baselines/...`) |
|---|---|---|---|
| PointCLIP | Table 1, few-shot | `bash baselines/pointclip_ulip/run.sh setup`; `bash baselines/pointclip_ulip/run.sh pointclip` | `pointclip/{zeroshot,fewshot}/` |
| PointCLIP V2 | Table 1, few-shot | `bash baselines/pointclip_ulip/run.sh pointclip_v2` | `pointclip_v2/{zeroshot,fewshot}/` |
| ULIP | Table 1, few-shot | `bash baselines/pointclip_ulip/run.sh ulip` | `ulip/{zeroshot,fewshot}/` |
| ULIP-2 | Table 1, few-shot | `bash baselines/openshape_ulip2/run.sh setup`; `bash baselines/openshape_ulip2/run.sh ulip2` | `ulip2/{zeroshot,fewshot}/` |
| OpenShape-PointBERT | Table 1, few-shot | `bash baselines/openshape_ulip2/run.sh openshape_pointbert` | `openshape_pointbert/{zeroshot,fewshot}/` |
| OpenShape-SparseConv | Table 1, few-shot | `bash baselines/openshape_ulip2/run.sh openshape_sparseconv` | `openshape_sparseconv/{zeroshot,fewshot}/` |
| Uni3D-B | Tables 1, 2, few-shot | `bash baselines/uni3d/run.sh uni3d_b` | `uni3d_b/{zeroshot,fewshot,text2shape}/` |
| Uni3D-L | Tables 1, 2, few-shot | `bash baselines/uni3d/run.sh uni3d_l` | `uni3d_l/{zeroshot,fewshot,text2shape}/` |
| Text2Shape | Table 2 | `bash baselines/text2shape/run.sh` | `text2shape/text2shape/` |
| Parts2Words | Table 2 | `bash baselines/parts2words/run.sh` | `parts2words/text2shape/` (+ `selected.json`) |
| SCA3D | Table 2 | `bash baselines/sca3d/run.sh` | `sca3d/text2shape/` |
| OpenDlign + KNN | Table 3 | `NGPU=4 bash baselines/opendlign/run.sh` | `opendlign/retrieval_1m/` |
| Uni3D-g (+ KNN) | Tables 1, 2, 3, few-shot | `TAG=uni3d_g CKPT=- GPUS=0 bash scripts/eval_all.sh` | `$DAER_RESULTS/test/uni3d_g/` |
| Uni3D-g + FAISS-IVF / FAISS-HNSW / DiskANN | Table 3 | after the Uni3D-g row: `python scripts/retrieval_1m.py ann --emb-dir $DAER_WORK/emb/uni3d_g/retrieval_1m --methods ivf hnsw diskann --k 200 --threads 32 --out-dir $DAER_RESULTS/test/uni3d_g/retrieval_1m` | rows `ivf`, `hnsw`, `diskann` of `$DAER_RESULTS/test/uni3d_g/retrieval_1m/` |

Drivers take stages as further arguments (default: all, in order), e.g.
`bash baselines/parts2words/run.sh select test`.

Output files:
- `zeroshot/zeroshot.json`: `results.<set>.{n, top1, top3, top5}` for `lvis`, `mn40`, `sonn` (+ model, checkpoint
  sha256, code commit, settings); `<set>.top5.npy` (top-5 classes per object), `<set>.labels.npy`.
- `fewshot/fewshot.json`: `scripts/eval_fewshot.py` on the Objaverse-LVIS embeddings / features of the zero-shot
  stage (`$DAER_WORK/emb/<tag>/zeroshot/lvis.npy`): fixed query set, k = 1, 2, 4, 8, 16, 10 seeds, per-seed accuracies.
- `text2shape/text2shape.json`: `S2T` / `T2S` `{RR@1, RR@5, NDCG@5, MRR}` (one joint chair + table gallery);
  `rankings.npz` (`t2s` top-10 shapes per caption, `s2t` top-10 captions per shape, `caption_shape`), `shape_ids.txt`.
- `retrieval_1m/retrieval_1m.json`: row `knn` `{R@1, R@5, R@10}`; `rankings_knn.npz` (`scripts/retrieval_1m.py`).

## What each driver runs

- `pointclip_ulip/`: `zeroshot.py` imports the official encoders (PointCLIP `PCViews` + CLIP RN50, 6 views;
  PointCLIP V2 `Realistic_Projection` + CLIP ViT-B/16, 10 views, `best_param.py` view weights and prompts; ULIP
  PointBERT + SLIP text tower, `checkpoint_pointbert.pt`) with pure-PyTorch versions of their compiled extensions
  (`shims.py`). PointCLIP / V2 read 1,024 points, ULIP 8,192 farthest points. Few-shot features: concatenated
  normalised view features (PointCLIP / V2), point embedding (ULIP).
- `openshape_ulip2/`: `zeroshot.py` builds OpenShape-PointBERT (`openshape-pointbert-vitg14-rgb`),
  OpenShape-SparseConv (`openshape-spconv-all`) and ULIP-2 (`ULIP-2-PointBERT-10k-xyzrgb-pc-vit_g-objaverse_shapenet`)
  from their official code (`encoders.py`), feeds the test sets in each model's input convention (OpenShape: y/z
  swap, ScanObjectNN resampled to 10,000 points; ULIP-2: rgb 0.4 on ModelNet40) and encodes the class prompts with
  OpenCLIP ViT-bigG-14. `setup` builds Python 3.10 + torch 2.4.1 (CUDA 12.4), DGL 2.4.0, `pointnet2_ops` and
  MinkowskiEngine 0.5.4 (CUDA 12 build edits in `run.sh`).
- `uni3d/`: `scripts/eval_zeroshot.py`, `scripts/eval_fewshot.py` and `scripts/eval_text2shape.py` with
  `configs/daer.yaml` and the `uni3d-b` (EVA02-B, 768-d) / `uni3d-l` (EVA02-L, 1024-d) point towers.
- `text2shape/`: `protocol.py inputs` (test shapes and captions of the Text2Shape protocol, captions in Text2Shape's
  token form via `../t2s_tokens.py`), `embed.py` (TensorFlow 1.15, Python 3.7: the LBA encoders
  `models/encoders/model.ckpt-7500` of `text2shape-data.zip` on the coloured 32^3 voxels
  `nrrd_256_filter_div_32_solid`), `protocol.py score` (cosine retrieval).
- `parts2words/`: `p2w_pairs.py` (protocol pairs, val lists), `p2w_train.py` (the official `train.py` with the
  per-pair OpenCV EMD of the loss in a process pool), epochs 50-89 scored on Text2Shape val by `p2w_score.py`
  (official EMD part-word similarity), the best S2T + T2S NDCG@5 epoch scored on the test protocol.
- `sca3d/`: `patch.py` (drops an unused `torchtext` import, process-pool EMD with the same `cv2.EMD` calls, lazy
  `qpth` import), `export.py` (official `emd_score` similarity of the authors' `checkpoint_78.pth` on the test
  protocol).
- `opendlign/`: `opendlign.py` projects the gallery point clouds to 10 depth maps (PointCLIP V2 realistic
  projection, settings in `projection.json`), embeds them with OpenDlign ViT-H-14 (views 0-4 `rgb_branch`, 5-9
  `depth_branch`, mean of the normalised view embeddings) and the query captions with its text tower; exact KNN by
  `scripts/retrieval_1m.py knn`.

Shared code: `common.sh` (paths, clone / download / environment helpers), `result_files.py` (result files, metrics
from `daer.eval`), `t2s_tokens.py` (Text2Shape CSV captions -> Text2Shape vocabulary tokens). CPU tests:
`python -m pytest -q tests/test_baselines.py`.

## Environment variables

| Variable | Default | Used for |
|---|---|---|
| `DAER_DATA` | `data/` | `test_datasets/`, `text2shape/` (`shapenet/`, `captions.tablechair.csv`, `p2w.test.npz`, `parts2words/`), `corpus/` |
| `DAER_MODELS` | `models/` | `uni3d/uni3d-{b,l}/model.pt`, `eva02_e14p/`, third-party weights under `baselines/` |
| `DAER_WORK` | `work/` | `envs/<name>`, `baselines/repos/` (clones), `emb/<tag>/` (embeddings), `baselines/<row>/` (intermediate files) |
| `DAER_RESULTS` | `results/` | `baselines/<tag>/` |
| `PYTHON` | `python` | main environment |
| `NGPU`, `PORT` | `1`, `29500` | `torchrun` width (Uni3D zero-shot, OpenDlign gallery) |
| `EMD_WORKERS`, `SCA3D_EMD_PROCS` | `16`, `24` | EMD process pools (Parts2Words, SCA3D) |
| `TEST_SETS`, `T2S_DIR`, `T2S_CSV`, `P2W_NPZ`, `P2W_DATA`, `CORPUS` | under `$DAER_DATA` | individual data paths |

## Third-party code and weights

| Project | Source | Commit / file | Licence |
|---|---|---|---|
| PointCLIP | github ZrrSkywalker/PointCLIP | `8656f2c0b275962da5efa6b56c691572e564b5b0`; OpenAI CLIP RN50 | none stated; CLIP: MIT |
| PointCLIP V2 | github yangyangyang127/PointCLIP_V2 | `17df8a269c14cb1601b596b3bc19274964fbd0d9`; OpenAI CLIP ViT-B/16 | MIT |
| ULIP, ULIP-2 | github salesforce/ULIP; HF dataset SFXX/ulip | `95d480fe2b16c06d0558c60b5cfea981b4cdc8eb`; `ULIP-1/.../checkpoint_pointbert.pt`, `ULIP-2/pretrained_models/ULIP-2-PointBERT-10k-xyzrgb-pc-vit_g-objaverse_shapenet-pretrained.pt` | BSD-3-Clause |
| OpenShape | github Colin97/OpenShape_code; HF OpenShape/openshape-pointbert-vitg14-rgb, OpenShape/openshape-spconv-all | `abe5aa42b7c99c037c286ad54313f695a114bf0d`; `model.pt` | Apache-2.0; spconv weights: OpenRAIL |
| OpenCLIP ViT-bigG-14 | HF laion/CLIP-ViT-bigG-14-laion2B-39B-b160k | `open_clip_pytorch_model.bin` | MIT |
| DGL | anaconda.org dglteam/label/th24_cu124 | `dgl-2.4.0.th24.cu124-py310_0` | Apache-2.0 |
| Pointnet2_PyTorch (`pointnet2_ops`) | github erikwijmans/Pointnet2_PyTorch | `b5ceb6d9ca0467ea34beb81023f96ee82228f626` | Unlicense |
| MinkowskiEngine | github NVIDIA/MinkowskiEngine | `02fc608bea4c0549b0a7b00ca1bf15dee4a0b228` | MIT |
| Uni3D | HF BAAI/Uni3D | `modelzoo/uni3d-{b,l,g}/model.pt` | MIT (github baaivision/Uni3D) |
| Text2Shape | github kchen92/text2shape; text2shape.stanford.edu | `2f62ebc15587f171758c71e3daf0235d7380df41`; `text2shape-data.zip`, `nrrd_256_filter_div_32_solid.zip` | MIT |
| Parts2Words | github JLUtangchuan/Parts2Words; data release (Google Drive `11uSuGUxV7WSM3Cogh4tZmt37ZPYCffVE`) | `da51ddebc26f0b4cddaf25d75240678d02bf0a29` | MIT |
| SCA3D | github 3DAgentWorld/SCA3D; checkpoint (Google Drive `1uh_exEcNpB9uTwSheLkAPI6S5LQmradN`) | `f3f77e527eb5f1bd702b6a81cdb4436d9fa1603c`; `checkpoint_78.pth` | MIT |
| OpenDlign | github Yebulabula/OpenDlign; HF OpenDlign/OpenDlign-Models | `91827041b880bc4693bb6f36b778a6157e656acf`; `ViT-H-14-quickgelu.pth` | none stated |

The licence files of the cloned repositories stay in their clones under `$DAER_WORK/baselines/repos/`.
