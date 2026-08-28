# EntitySAM × LIBERO 评测 — 工作 Handoff（08-28）

> 指令：「配置 entitysam 环境，测试在 LIBERO 视频实例分割（全景分割）效果，关注 mask 一致性、是否漏检」
> 主结果已完成（见 OC-VLA/HANDOFF.md §0.2 有详细指标表）；**可视化有一条未闭环的 bug 线**，本文档记录现状 + 精确的下一步命令。

## 1. 环境

| 项 | 路径/值 |
|---|---|
| 仓库（含 eval 脚本） | `/root/work/filestorage/tangqu/EntitySAM` |
| venv | `/root/work/tangqu/envs/entitysam`（py3.10 + torch 2.7.1 + torchvision 0.22.1；`--without-pip` 创建 + pip wheel 手动 bootstrap） |
| Python 调用 | `/root/work/tangqu/envs/entitysam/bin/python` |
| 权重 | `EntitySAM/checkpoints/vit-l/model_0009999.pth`（2.28G）+ `vit-s`（359M），hf-mirror `mqye/entitysam` |
| **DINOv2 hub 缓存（必需）** | `TORCH_HOME=/root/work/filestorage/tangqu/DATA/cache/torch`（hub/ 下有 dinov2 repo clone + `dinov2_vit{l,s}14_pretrain.pth`，来自 hf-mirror `hdtech/*`）。**所有推理命令必须带这个 env**，否则 torch.hub 会尝试访问被 403 的 dl.fbaipublicfiles.com |
| LIBERO 帧 | `EntitySAM/datasets/libero10_frames/{primary,wrist}/episode_%06d/%05d.jpg`（primary 379 集全量；wrist 8 集 = 多物任务 4/5/6/7 各前 2 集；256²@20fps） |
| YOLOE-pf 参考（8×8 标签） | `/root/work/filestorage/tangqu/OC-VLA/results/libero10_yoloe_pf/traj_*.npz`（键 `primary (T,10,8,8) uint8` + `primary_count (T,)` + wrist 对应） |
| ep→task 映射 | `/tmp/libero10_ep_task.json`（若 /tmp 被清：从 LIBERO `meta/episodes.jsonl`+`meta/tasks.jsonl` 重建，ep→task int） |

## 2. 对官方代码的改动（本 repo 内，eval-only，文件内有注释）

1. `sam2/sam2_video_query_iou_predictor.py` `__init__`：`if self.training:` 分支在 nn.Module 初始化时恒真 → 会 import `train` 包（依赖 detectron2）。已包 try/except：import 失败则跳过（eval 无影响；**真训练环境需要装真 detectron2**）。
2. venv site-packages 内有 **stub detectron2**（`structures` 4 类 + 可用 `ImageList.from_tensors`；tuna/pypi 经代理均装不到真包，403）。
3. 推理关键事实（都已实测验证）：
   - 模型输入 1024²（`image_size: 1024`，256 帧 upscale 4×，无额外信息）；
   - `propagate_in_video` yield 的 mask 是 **logits**（官方先 interpolate 再 `.sigmoid()`），二值化 = `logit > 0`；
   - yield 形状 `[K=50, 1, 256, 256]`（EntitySAM 自己的 `MaskQueryIoUDecoder` 输出在 image_size/4，恰等于 LIBERO 原生分辨率）；
   - 官方流含 3 帧 frame-0 padding（`progress_order=[0,0,0]+range(T)`），yield 前 3 帧是 padding 副本要丢弃，`eious` 官方语义是对全部 T+3 帧取均值。

## 3. 脚本（都在 `EntitySAM/eval/`）

| 脚本 | 用途 | 关键参数 |
|---|---|---|
| `eval_libero_entitysam.py` | 推理（官方流复刻，逐帧流式到 CPU，256² bool） | `--shard i --num_shards N` 分片；`--vis_episodes 7,8,9,10,12,13,17,20`（保存 30 采样帧全分辨率 mask + panoptic + iou_sub）；**`--save_all`（vis 集再存全帧 256² `all_bin`，给高质量可视化用）** |
| `eval_libero_metrics.py` | 对 YOLOE 参考的漏检/一致性/碎片化指标 | `--pred_dir --ref_dir --ep_task --camera` |
| `vis_libero_entitysam.py` | 4 面板对比视频（原图 / 全部 entity / 仅 eious≥0.05 / YOLOE ref；entity 标签=真实 query 索引；6s/集，纯 CPU） | 若 npz 有 `all_bin` 键则全帧用全分辨率 mask，否则采样帧全分辨率+其余 8×8 upscale |

### 关键命令

```bash
cd /root/work/filestorage/tangqu/EntitySAM
PY=/root/work/tangqu/envs/entitysam/bin/python
export TORCH_HOME=/root/work/filestorage/tangqu/DATA/cache/torch
REF=/root/work/filestorage/tangqu/OC-VLA/results/libero10_yoloe_pf
VIS=7,8,9,10,12,13,17,20

# A. 出 16 个可视化视频（纯 CPU，~3min，不需要 GPU！）
rm -rf results/libero10_entitysam_vitl/vis_primary results/libero10_entitysam_vitl/vis_wrist
$PY eval/vis_libero_entitysam.py --pred_dir results/libero10_entitysam_vitl/primary \
  --ref_dir $REF --frames_root datasets/libero10_frames/primary \
  --out_dir results/libero10_entitysam_vitl/vis_primary --camera primary
$PY eval/vis_libero_entitysam.py --pred_dir results/libero10_entitysam_vitl/wrist \
  --ref_dir $REF --frames_root datasets/libero10_frames/wrist \
  --out_dir results/libero10_entitysam_vitl/vis_wrist --camera wrist

# B. 16 个 vis 集重跑推理（存全帧 mask，需 GPU ~30GB/进程；8 卡 2 进程/卡 ~10min）
#    GPU 被占时会 OOM —— 等 starVLA 跑完或用户同意让出
for i in $(seq 0 7); do
  pe=$(echo $VIS | cut -d, -f$((i+1)))
  for cam in primary wrist; do
    extra=""; [ $cam = wrist ] && extra="--camera wrist"
    CUDA_VISIBLE_DEVICES=$i nohup $PY eval/eval_libero_entitysam.py \
      --ckpt_dir checkpoints/vit-l --model_cfg configs/sam2.1_hiera_l.yaml --mask_decoder_depth 8 \
      --frames_root datasets/libero10_frames/$cam --out_dir results/libero10_entitysam_vitl/$cam \
      --episodes $pe --vis_episodes $pe --save_all $extra \
      > /tmp/rerun_${cam}_$i.log 2>&1 &
  done
done; wait
#    跑完后再执行 A 出视频（此时全帧都是平滑 256² mask，不再马赛克）

# C. 指标（已完成，结果在 results/libero10_entitysam_vitl/metrics_{primary,wrist}.json）
$PY eval/eval_libero_metrics.py --pred_dir results/libero10_entitysam_vitl/primary \
  --ref_dir $REF --ep_task /tmp/libero10_ep_task.json --camera primary \
  --out_json results/libero10_entitysam_vitl/metrics_primary.json
```

## 4. 已完成结果（摘要，详表在 OC-VLA/HANDOFF.md §0.2）

- 主推理 379/379（primary）+ 8/8（wrist）完成，0 失败，ViT-L，~0.4s/帧/卡
- **漏检≈0**：489,205 个 (帧,物体) 实例 0 漏检；obj/hard-miss/union recall 全 1.0（过滤后仍 1.0）
- **primary 一致性很好**：相邻帧 IoU 0.95、continuity 0.96、闪烁 0.44/实体
- **wrist 一致性差**：IoU 0.77、continuity 0.64、闪烁 5.2/实体、长时 IoU 0.12
- **过度检测是主要问题**：每帧 ~37 entity（参考 ~5 物体），8×8 cell precision 0.49，每个参考物体被 ~10 个 entity 覆盖；官方 score 过滤只砍 4%；官方 VIPSeg panoptic 后处理（0.7 overlap）在 LIBERO 上过严（每集只剩 ~6 entity）

## 5. 当前未闭环问题（★ 下次从这里继续）

### 5.1 用户反馈「可视化效果很差」→ 已定位主因

**磁盘上的 16 个视频是旧版 vis 脚本生成的，overlay 基本没画上去。**

时间线（08-28 UTC）：
- 02:40–03:50 主推理完成；03:50–04:30 旧 vis v1（5.5min/集，慢）
- 04:50 杀掉 v1，重写 v2（向量化 overlay，6s/集）；修过一个 `m8` 变量遮蔽 bug（panel4 局部变量覆盖外层 masks8x8 数组）
- **05:13–05:14 用 v2 生成了现在磁盘上的 16 个 mp4**
- 05:4x 用户反馈「效果很差」
- 06:21 又写了 **v3 = 当前磁盘上的 `eval/vis_libero_entitysam.py`**（4 面板：原图/全部 entity/仅 eious≥0.05/YOLOE ref；支持 `all_bin` 全帧全分辨率；**v3 从未用来生成过视频**）

像素级审计结论（对 05:13 视频 ep12 t=10，`select=eq(n,10)` 精确抽帧）：
- 面板1（原图）对源 jpg 忠实：中位差 4/px，94% 像素差<10 → **cv2→ffmpeg 无 R/B 通道问题**（另做过纯红对照实验证实）
- 面板2/3/4 与面板1 有差异的像素仅 4.5%/8.2%/10.9%，且**恢复出的颜色几乎都不是调色板颜色**（距离 p50≈54）→ **overlay 基本没画上，视频≈原图重复三遍+少量杂讯**。这就是用户看到的「效果很差」
- 用**当前 v3 脚本的函数**（`idmap_from_masks`+`blend`）+ 同一 npz 数据重渲染 t=10：98.4% 像素正常上色 → **v3 代码路径本身是好的**
- 旧 v2 的具体渲染 bug 未逐行复盘（v2 代码已被 v3 覆盖）；不纠结，直接重出即可

**修复动作 = 执行上面命令 A**（纯 CPU，3min）。出完后抽 1 帧用「反解调色板」方法复核（方法见 5.3）。

> ✅ **08-28 07:3x 已闭环**：命令 A 已执行（16 个视频全部重出，帧数与源 npz 一致，ffprobe 可读满）。
> 附带发现：旧 `vis_primary/ep000007_primary.mp4` 是损坏半截文件（`moov atom not found`，1.8MB，无 json）——07:00 那次运行在 ep7 中途崩溃。
> 像素级审计通过（`/tmp/audit_v3/audit_regen.py`）：primary ep12/ep7、wrist ep7 @t=10，panel2/3/4 反解调色板
> close(<20) 91–95%，主覆盖色 [255,128,0] 等距调色板 <12；panel4(YOLOE ref) 恢复出红/绿/紫等 ref 真色。
> **主 bug（overlay 没画上）已修复。**
> 未闭环：**马赛克（5.2）** —— primary npz 无 `masks_sub_full`/`all_bin`，需命令 B（GPU）后才消失；
> starVLA 08-28 07:35 在 2089/40000 步（~5%，~4.3s/步 → 剩余 ~45h），8 卡全占，B 待 GPU 空闲再跑。

### 5.2 可视化次级缺陷（重出视频时若 GPU 可用一并解决）

- 旧数据里每集只存了 30 个采样帧的 256² 全分辨率 mask，其余 ~88% 帧在视频里是 8×8 cell upscale（32px 方块）→ 马赛克感。v3 已支持 `all_bin` 全帧渲染；**需执行命令 B**（16 集重跑推理，`--save_all`）后再执行 A。
- **B 当前被 GPU 阻塞**：starVLA 训练（`/root/work/filestorage/tangqu/VLA-JEPA-before-0727/starVLA/training`，`cosmos_0828.yaml`，accelerate pid 433225，04:39 启动，8 进程 × ~58GB）占满 8 卡。08-28 ~05:25 试跑 16 进程全部 OOM（单进程峰值 ~37GB > 剩余 ~20GB）。**等它跑完（或用户同意让出 10min）再跑 B**。
- 不要杀 starVLA 进程，那是用户/其他会话的活任务。
- SAM2 官方 `offload_state_to_cpu=True` 在 EntitySAM 改过的代码里有 dtype bug（CPU fp32 state 回载后与 bf16 bias 冲突，`RuntimeError: Input type (float) and bias type (c10::BFloat16)`），别指望用它塞进 20GB。

### 5.3 可视化像素级审计方法（可复用）

视频 = 4×256 面板横排。面板1 是原图，叠加像素 = `0.55*orig + 0.45*palette`，可反解：
```python
d = (panel.astype(np.float32) - 0.55*orig_panel.astype(np.float32)) / 0.45
# d 应接近调色板某行（RGB 序）；dist = ||d - PAL||，取 argmin 得 entity 颜色
```
**审计踩过的 4 个坑（前几次审计全错在审计脚本，不在视频）**：
1. 调色板必须 `import vis_libero_entitysam as V; V.PAL`，**手抄调色板必然抄错**（曾因此出现 53k vs 1.4k 两个互相矛盾的"结果"）；
2. 抽帧用 `-vf select=eq(n\,N)`（从片头解码，精确），不要用 `-ss 秒数`（有漂移）；
3. 解码出的字节 = 真 RGB（cv2.VideoWriter 已正确转换），与 cv2 数组对比前要 `frame[:,:,::-1]`；
4. "排除白色文字标签"的 mask 别用 `std<40`（LIBERO 暗色场景几乎全帧命中），用 `(std<12)&(mean>200)` 或直接不排除（文字占比极小）。

## 6. 新诊断线：50-query 点塌缩（08-28 ~08:00 起，★ 下次从这里继续）

> 起因：libeuro ep7 primary 的可视化里多物场景碎片化/重复 mask 严重；怀疑是 query 发现机制退化。两条独立发现汇合为一条根因结论。

### 7.1 决定性发现：query 点在**任何输入上都塌缩**（含自然图）

- 硬件事实（`/tmp/es_diag_libero.py`，CPU bf16 复刻官方流）：LIBERO ep7 primary frame0，`sampled_point_coords`（50 点，1024 尺度）塌缩到 **只有 4 个 128px grid cell**（min pair distance = 0，即多个点逐位相同）；top mask `0.685+0.637` 两两 IoU 0.93，union 覆盖 99.9% 帧。
- **对照实验（`/tmp/es_control_points.py`）已完整闭环，塌缩 = 模型固有（与内容、分辨率均无关）**。6 个 VIPSeg 条件 + LIBERO 参考，frame0 全部塌缩：

| 条件 | 唯一 cells/50 | min 点距 | IoU(top2 mask) | top mask 面积 |
|---|---|---|---|---|
| LIBERO ep7（参考） | 4 | 0.0 | 0.90 | 0.695 / 0.627 |
| vipseg_1003 native | 4 | 0.0 | 0.76 | 0.545 / 0.415 |
| vipseg_1003 r256 | 4 | 0.0 | 0.83 | 0.545 / 0.454 |
| vipseg_1042 native | 3 | 0.0 | 0.0* | 0.364 / 0.317 |
| vipseg_1042 r256 | 3 | 0.0 | 0.0* | 0.362 / 0.333 |
| vipseg_1127 native | 3 | 0.0 | 0.94 | 0.319 / 0.302 |
| vipseg_1127 r256 | 3 | 0.0 | 0.82 | 0.373 / 0.306 |

  （*1042 的 IoU=0.0 表示 top2 mask 不重叠，面积相近但空间互补——塌缩表现在「点」而非「必重复 mask」。度量关键是 cells 3-4/50 + minD=0.0 全中。）
- **定性结论**：LIBERO 「过度检测 37 entity/帧」是模型本身的 query 塌缩碎片化，**不是输入管线/内容域/分辨率问题**，修输入无济于事；mask 精准化方向 = query 分组 / eious score 后处理 / 后处理融合。

### 7.2 根因机制（代码层面已定位）

`sam2/modeling/sam2_query_iou_base.py:337-349` `_build_sam_heads` / init 分支：
```python
attention_weights = F.softmax(attention_scores, dim=1)      # [1,4096,50] 对 64×64 grid 归一化
sampled_point_coords = torch.bmm(attention_weights.permute(0,2,1), coords)  # 每 query=全 grid 坐标的凸组合
```
- 每个 query 点 = 4096 个 backbone patch 坐标的**加权平均**。特征同质 → softmax 近均匀 → 所有点塌向质心；观察是收敛成 4 簇（多个 query 逐位相同）。
- 后续帧的 offset 分支（:370-382）在 `self.sampled_point_coords + offsets` 上继续加偏置，塌缩点集逐帧传播，不会自愈。

### 7.3 打通的关键操作：完全离线的模型构建（网络抖动彻底绕开）

`build_sam2_video_query_iou_predictor` 内部 `torch.hub.load('facebookresearch/dinov2', ...)` 在**读取已缓存 repo 前仍要访问 github tree/**。github 经代理**时好时坏**（瞬时限流 → `RemoteDisconnected`，两次失败均为此）。可靠解法 = 不用代理也不用 github，直接喂本地缓存路径：

```python
import torch, torch.hub
def _local_hub_load(repo_or_dir, *a, **kw):
    if isinstance(repo_or_dir, str) and 'facebookresearch/dinov2' in repo_or_dir:
        return torch.hub.load('/root/work/filestorage/tangqu/DATA/cache/torch/hub/facebookresearch_dinov2_main', *a, source='local', **kw)
    return torch.hub._orig_hub_load(repo_or_dir, *a, **kw)
torch.hub._orig_hub_load = torch.hub.load
torch.hub.load = _local_hub_load
```
（`/tmp/es_control_points.py` 和 `/tmp/es_diag_libero.py` 需要则手工加；dinov2 源码 clone + `dinov2_vitl14_pretrain.pth` 都在 `$TORCH_HOME/hub/`，已确认齐全，离线构建 ≈4min）
- 同时：`cwd` 必须是 `EntitySAM/`（checkpoint 相对路径 `checkpoints/vit-l/model_0009999.pth`），否则 FileNotFoundError（踩过）。
- 推理命令统一：`env -u http_proxy -u https_proxy -u no_proxy -u NO_PROXY TORCH_HOME=/root/work/filestorage/tangqu/DATA/cache/torch PY_TMP_SCRIPT`

### 7.4 诊断脚本与数据

| 文件 | 作用 |
|---|---|
| `/tmp/es_ctl_spec_libero.json` + `/tmp/es_ctl_libero.json` | LIBERO 参考条件（**已完成**：全帧 4/50 cells、minD 0.0、IoUtop2 ~0.90） |
| `/tmp/es_ctl_spec_vipseg.json` + `/tmp/es_ctl_vipseg.json` | VIPSeg 6 条件：3 视频 × {native, r256}（跑了个开头：1003_native 也塌缩，暂停时未跑完） |
| `/tmp/es_control_points.py` | 对照主脚本（离线补丁已内置）。用法：`python es_control_points.py <spec.json> <out.json>`。每条 spec = `{"label", "frames":[f0,f1]}`，内部自动 4×f0+1×f1 合成 5 帧视频 |
| `/tmp/es_diag_libero.py` | 更细的 single-frame 诊断（eious、pairwise IoU、pts 明细） |

VIPSeg 数据状态（`/root/work/filestorage/tangqu/DATA/entitysam_vipseg/`）：
- `VIPSeg_720P.zip`（9.1GB，**下载完整、`unzip -t` 零错误**，08:05 完成）
- **全量解压已中止**：慢盘实测 ~9MB/min → 9GB 要 16+ 小时。已解出 `panomasks/`（396 个视频目录）+ `panoptic_gt_VIPSeg.json`；**`images/` 一个都没解出**
- 已用 `unzip -p` **选择性解出** 3 个视频的头两帧到 `/tmp/vip_sel/{1003_...,1042_...,1127_...}/{f0,f1}.jpg` + `r256_{f0,f1}.jpg`（统共 6 对帧，几百 KB）
- 后续跑官方 VPS 精度（`eval/eval_vipseg_entity_seg.py`）仍需全量 images + `panoptic_gt_VIPSeg_val.json`（本 zip 里只有合并版 `panoptic_gt_VIPSeg.json`，需确认脚本读取名）。全量解压建议放后台过夜跑。

### 7.5 待办（下次继续的精确动作）

1. ✅ **已收齐**（08-28 ~08:4x 完成，exit 0）：`es_control_points.py /tmp/es_ctl_spec_vipseg.json /tmp/es_ctl_vipseg.json`，6 条件全塌缩，表格见 §6.1 → 「塌缩=模型固有」**已固化**。
2. 决定定性去向（写进报告/回复用户）:LIBERO 过度检测不是输入管线问题;若要做掩码精准化,方向是 query 分组或 score 后处理,而不是修分辨率。
3. （可选）反例核实：确认论文在 VIPSeg 上能出合理 VPS 指标（同一塌缩条件下，说明塌缩不阻塞可用 mask——需要 GPU 全量跑 eval_vipseg_entity_seg.py 验证）。

## 7. 其他注意事项

- 代理 `http://10.17.61.39:3128`；`no_proxy=*` 会破坏 pip/git DNS，必须显式清空（`env -u no_proxy -u NO_PROXY`）；`pkill -f` 要用 `[x]pattern` 防自杀。
- **github 经代理会瞬时限流**（`torch.hub` 解析 repo 时 `RemoteDisconnected`，两次踩坑）→ 模型构建一律走 §6.3 的离线 `source='local'` 补丁，别依赖网络。
- `dl.fbaipublicfiles.com` 被代理 403（SAM/DINOv2 官方权重）；tuna pypi、hf-mirror、github（经代理，偶发 503 重试）可用。
- EntitySAM 官方 eval 脚本 `eval/eval_vipseg_entity_seg.py` 的 `load_video_frames` 忽略 `progress_order`（无法做 3 帧 padding）→ 本工作用 JPEG 帧目录复刻官方推理流。
- 磁盘占用：帧 ~1.1G；推理结果 ~81M（`--save_all` 重跑后 16 个 vis 集会 +~2-4G 压缩后）；DINOv2 hub 缓存 2.4G。
- 若 /tmp 被清：`/tmp/rerun_vis_eps.sh`（B 的旧版，已被 5.2 命令取代）、`/tmp/audit_vis.py`（审计脚本旧版，已被 5.3 方法取代）都可按本文档重建；`/tmp/libero10_ep_task.json` 见 §1。
