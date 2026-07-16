# Fast-Slow WAM 代码修改总结

> 本文档记录 [WAM_FAST_SLOW_PROPOSAL.md](WAM_FAST_SLOW_PROPOSAL.md) 方案的落地进展，覆盖已完成的代码改动、设计决策、验证方式与后续待办。
>
> 约定：`dreamzero/` 为仓库根；小脑相关新代码集中在 `groot/vla/model/dreamzero/action_head/fast_cerebellum/`。
> 当前对齐目标为 **DreamZero-DROID 14B**（Wan2.1-I2V-14B，`dim=5120`）；文中早期 5B / 3072 表述已废弃。

---

## 0. 进度总览

| 阶段 | 内容 | 状态 |
|---|---|---|
| P1 | WAN DiT 暴露世界表征 `vl_embs` | ✅ 已完成 |
| P2 | 移植 DiT4DiT cross-attention flow-matching 小脑，冻结 `vl_embs` 跑通前向（M2） | ✅ 已完成 |
| P4-core | 异步分频调度骨架（step%N 门控 + latent 冻结驻留 + state 实时刷新 + receding-horizon k） | ✅ 已完成 |
| §4.2 | `vl_embs` 滚动窗口 buffer（多块视频历史，对齐因果窗口） | ✅ 已完成 |
| §4.2-QFormer | 把滚动窗口压到固定 K 个 `world_tokens`（Perceiver-Resampler + 块序 embedding） | ✅ 已完成（CPU smoke 跑通） |
| 真 `vl_embs` | 加载 DreamZero-DROID 14B，hook 捕获真实世界表征 shape/dtype/CFG | ✅ 已完成（见 §7.2 / §11） |
| P3 | 小脑训练（蒸馏冷启动 / 联合微调，含 QFormer 联合训练） | ⛔ 未做（需定训练策略） |
| P4-serve | 把控制器接进 serve / `infer()` | ⛔ 未做（真 `vl_embs` 格式已确认，可开工） |
| P0 / P5 | 延迟基线、评测消融 | ⛔ 未做（需 GPU） |

编排与小脑/QFormer 前向可在 **CPU** 用随机权重验证形状；真实 `vl_embs` 需 **14B checkpoint + GPU**（已在本机双卡 RTX PRO 6000 / ~98GB 上跑通）。

---

## 1. 文件清单

### 新增

```
groot/vla/model/dreamzero/action_head/fast_cerebellum/
├── __init__.py              # 包导出
├── action_encoder.py        # ActionEncoder + SinusoidalPositionalEncoding + swish（自 DiT4DiT 移植）
├── cross_attention_dit.py   # 小脑主干 DiT + BasicTransformerBlock + AdaLayerNorm + TimestepEncoder（自 DiT4DiT 移植）
├── fast_cerebellum.py       # FastCerebellum + FastCerebellumConfig（改造版 FlowmatchingActionHead）
├── async_scheduler.py       # FastSlowController + FastSlowScheduleConfig（P4 核心；新增 world_tokenizer 注入）
├── world_buffer.py          # VLEmbsRollingBuffer + RollingWindowConfig（§4.2；新增 get_blocks()）
└── world_tokenizer.py       # WorldTokenizer + WorldTokenizerConfig（QFormer，§4.2 / ADR-0001）

scripts/dev/
├── test_fast_slow_forward.py          # M2 前向 smoke（对齐 14B：5120 / action32 / state64）
├── test_fast_slow_scheduler.py        # P4 调度逻辑单测
├── test_fast_slow_world_buffer.py     # §4.2 滚动窗口单测
├── test_fast_slow_world_tokenizer.py  # QFormer 前向 + 联合梯度 + 端到端 + controller 集成
└── verify_vl_embs_droid.py            # 真实 14B vl_embs 捕获（GrootSimPolicy + head pre-hook）
```

### 修改

```
groot/vla/model/dreamzero/modules/wan_video_dit_action_casual_chunk.py   # P1：暴露 vl_embs
```

---

## 2. P1：暴露 `vl_embs`（世界表征出口）

**文件**：`groot/vla/model/dreamzero/modules/wan_video_dit_action_casual_chunk.py`

**出口点**：`CausalWanModel._forward_blocks` 里，在噪声预测头 `self.head` **之前**克隆纯视频 token hidden states：

```python
# _forward_blocks 内，block loop 之后
x_video = x[:, :seq_len]
# World representation for the fast cerebellum
vl_embs = x_video.clone()          # [B, L, 5120]（L 随块变化，见 §11）
x_video = self.head(x_video, ...)  # 原噪声头
return x_video, action_noise_pred, updated_kv_caches, vl_embs   # 新增第 4 返回值
```

该点语义最全（DiT 层 + cross-attn 之后），与 DiT4DiT 的 `hidden_states[-1]` 对齐。`verify_vl_embs_droid.py` 用 `dit.head` 的 forward pre-hook 非侵入捕获同一张量（无需改 sampling 循环传 `return_vl_embs`）。

**接口开关（向后兼容）**：`_forward_inference` 新增可选参数 `return_vl_embs: bool = False`：
- 默认 `False` → 返回原来的 3 元组 `(video_noise_pred, action_noise_pred, updated_kv_caches)`，现有训练/推理/TRT 调用路径**完全不受影响**；
- `True` → 额外返回 `vl_embs`，即 4 元组。

`forward(*args, **kwargs)` 分发天然透传该参数。改动经确认只影响单一内部调用点（`_forward_blocks` 仅被 `_forward_inference` 调用）。

**形状（DreamZero-DROID 14B，实测）**：
- last dim = **5120**（= WAN DiT `dim`）
- 常规视频块 L = **1760**（`num_frame_per_block(2) × frame_seqlen(880)`）
- 首帧 / KV 初始化会出现 L = **880**（见 §11）；滚动窗口 `append` 应以 **1760** 块为准

**时间跨度说明**：P1 只导出当前前向的视频 token；「滚动窗口」由 §4.2 的 buffer 在调度层实现（见 §5）。

---

## 3. P2：小脑（Cross-Attention Flow-Matching ActionDiT）

自 DiT4DiT 移植三份文件并改造。

### 3.1 `cross_attention_dit.py`（小脑主干）
- `DiT` / `BasicTransformerBlock` / `AdaLayerNorm` / `TimestepEncoder`，直接复制自 DiT4DiT（去掉未用的 `SelfAttentionTransformer`）。
- 依赖 `diffusers`（`Attention` / `FeedForward` / `Timesteps` / `TimestepEmbedding` / `SinusoidalPositionalEmbedding`、`ModelMixin` / `ConfigMixin`）。
- `interleave_self_attention=True` 时偶数层 cross-attn 读世界表征、奇数层 self-attn 处理动作序列内部依赖。

### 3.2 `action_encoder.py`
- `swish` / `SinusoidalPositionalEncoding` / `ActionEncoder`（把 (噪声动作, flow 时间步) 编码成 token）。

### 3.3 `fast_cerebellum.py`（改造版 head）
关键改动 vs DiT4DiT 原版：
- **去掉 OmegaConf 依赖**：不再读 `full_config.framework.action_model`，改为显式 dataclass `FastCerebellumConfig`。
- **维度硬约束**：`diffusion_model_cfg.cross_attention_dim = 5120`（= 14B WAN DiT `dim` / 真 `vl_embs` last dim）。小脑 cross-attn 的 K/V 投影维度必须等于 `vl_embs` / `world_tokens` 最后一维，否则前向报错。
- **对齐 DreamZero-DROID 填充约定**：`action_dim=32`（真实 7 joint + 1 gripper，pad/mask 到 32）、`state_dim=64`（`max_state_dim`）、`action_horizon=24`（对齐 `num_action_per_block`）。
- `state_dim=0` 时自动关闭 state 分支。
- 保留 `forward`（训练用，M2 不调用）与 `predict_action`（Euler flow-matching，`num_inference_timesteps` 步）。

**默认规模**：`DiT-B`（inner_dim 768，12 头），16 层，`cross_attention_dim=5120`，`output_dim=2560` → 实测约 **190M** 参数（≪ 14B 大脑）。

**接口**：
```python
FastCerebellum.predict_action(vl_embs: [B, S, 5120], state: [B, 1, state_dim]) -> [B, 24, action_dim]
build_fast_cerebellum(config=None, **overrides) -> FastCerebellum
```

---

## 4. P4-core：异步分频调度器

**文件**：`async_scheduler.py`

用回调注入大脑（`brain_encode`）与小脑（`cerebellum_predict`），与重模型、serve 栈完全解耦，纯编排逻辑、零 torch/diffusers 依赖。

### 4.1 三个时钟

```mermaid
flowchart TD
  exec["execution tick (最高频, 每 tick 出 1 个动作)"]
  replan["cerebellum re-plan (每 k tick, 用最新 state)"]
  brain["brain refresh (每 N 次 re-plan, 刷新 vl_embs)"]
  exec -->|"每 k 步"| replan
  replan -->|"每 N 次"| brain
```

给定执行频率 f：`cerebellum_hz = f / k`，`brain_hz = f / (k·N)`。

### 4.2 `FastSlowScheduleConfig`
- `brain_refresh_interval`（N）：大脑每 N 次小脑重规划刷新一次（step%N 门控）。
- `replan_interval`（k）：每 k 个执行 tick 用**最新 state** 重规划一次（receding horizon）；只消费 chunk 的前 k 步。`k == chunk` 退化为整块开环。
- `action_chunk_size`：chunk 长度。
- 校验 `1 ≤ k ≤ chunk`、`N ≥ 1`；`frequency_summary(exec_hz)` 输出各子系统频率（论文频率表）。

### 4.3 `FastSlowController`
- 事件驱动：每执行 tick 调一次 `select_action(video_obs, state)` 返回单步动作。
- 内部实现：
  - **step%N 大脑门控**：只在 `replan_count % N == 0` 调 `brain_encode`，否则复用；
  - **vl_embs 冻结驻留**：刷新之间冻结旧 latent；
  - **state 每重规划实时刷新**：每次重规划用当次传入的最新 state（本体闭环，视觉世界观 stale）；
  - **receding-horizon k**：每 k 步重规划、只消费前 k 步。
- 可观测计数器：`tick` / `brain_calls` / `cerebellum_calls` / `replan_count`。
- `build_fast_slow_controller(brain_encode, cerebellum, N, k, chunk, world_buffer, world_tokenizer=...)` 工厂（chunk 默认取 `cerebellum.action_horizon`）。

**接入 serve 的方式（后续）**：在 serve / `infer()` 里每控制 tick 调一次 `select_action`，传最新 `state` 和当前 video obs；brain refresh 时把 **1760×5120** 块 append 进 buffer（可选再经 QFormer）。

---

## 5. §4.2：`vl_embs` 滚动窗口 buffer

**文件**：`world_buffer.py`

**动机**：DreamZero 中动作 token 并非只看当前块，而是 attend 当前块 + 历史视频块 KV（截断到 `max_attention_size`）。因此小脑消费的 `vl_embs` 应是「随大脑刷新滚动的多块视频历史」，否则丢失时间上下文（动力学、接触历史）。

### `RollingWindowConfig`
- `max_blocks`：保留最近多少个刷新块（主旋钮，对齐分块因果窗口）。
- `keep_first_block`：额外永久保留第一个块作为 attention **sink**（对应 DreamZero mask 的 `action_to_first` 边）。
- `max_tokens`：可选总 token 硬上限（对齐 `max_attention_size`），裁掉最旧的非 sink token。

### `VLEmbsRollingBuffer`
- `append(block: [B, L, D])`：追加并按块数滚动截断（sink 时保留一格给 sink）。
- `get() -> [B, L_window, D]`：按时间顺序拼接保留块，再按 `max_tokens` 裁剪（保留 sink）。
- `get_blocks() -> List[[B, L, D]]`：保留块边界，供 QFormer 使用。
- `reset()` / `num_blocks` / `num_tokens` / `is_empty`。

### 与控制器集成
`FastSlowController(world_buffer=...)`：大脑刷新时 `append(block)` 后把窗口（或经 QFormer 的 `world_tokens`）喂给小脑；不传则退化为单块。冻结语义保持——buffer 只在刷新时 append，刷新之间窗口不变。`controller.reset()` 同步清空 buffer。

对应方案 §6 Q1 的「表征时间跨度」消融维度（`max_blocks` / `max_tokens` / sink 均为配置项）。

---

## 6. 模块关系图

```mermaid
flowchart LR
  subgraph brain [慢系统 / 大脑]
    dit["CausalWanModel._forward_blocks<br/>(vl_embs @ head pre-hook)"]
  end
  subgraph fast [快系统 / 小脑包 fast_cerebellum]
    buf["VLEmbsRollingBuffer<br/>(滚动窗口)"]
    tok["WorldTokenizer<br/>(QFormer → K=32)"]
    cere["FastCerebellum<br/>(cross-attn flow-matching)"]
    ctrl["FastSlowController<br/>(异步分频调度)"]
  end
  state["实时 state"] --> ctrl
  dit -->|"vl_embs [B,1760,5120]"| ctrl
  ctrl -->|"brain refresh 时 append"| buf
  buf -->|"blocks"| tok
  tok -->|"world_tokens [B,32,5120]"| cere
  ctrl -->|"每 tick"| cere
  cere -->|"action chunk [B,24,32]"| ctrl
  ctrl -->|"单步动作 [B,32]"| exec["开环/receding-horizon 执行"]
```

---

## 7. 验证

### 7.1 CPU smoke（随机权重）

环境：`behavior` conda（torch）+ `diffusers`；从仓库根执行。

```bash
# M2 前向：vl_embs + state -> action，形状/维度对齐（5120 / 32 / 64）
python scripts/dev/test_fast_slow_forward.py --device cpu

# P4 调度：门控次数 / latent 冻结 / state 新鲜度 / receding-horizon / 频率表
python scripts/dev/test_fast_slow_scheduler.py

# §4.2 滚动窗口：增长/饱和 / sink / max_tokens / 与控制器集成
python scripts/dev/test_fast_slow_world_buffer.py

# QFormer：变长窗口→固定 K、块序 embedding、联合梯度、e2e、controller 冻结
python scripts/dev/test_fast_slow_world_tokenizer.py --device cpu
```

**结果（2026-07-16，本机 CPU）**：四个脚本均 `All ... checks passed`。

| 脚本 | 要点 |
|---|---|
| `test_fast_slow_forward` | `vl_embs (2,100,5120) + state (2,1,64) → action (2,24,32)` |
| `test_fast_slow_scheduler` | N/k 门控、冻结、receding-horizon、真实小脑 smoke |
| `test_fast_slow_world_buffer` | 滚动 / sink / max_tokens / controller 集成 |
| `test_fast_slow_world_tokenizer` | 见下表 |

QFormer 分项（`test_fast_slow_world_tokenizer.py`）：

| 检查 | 结果 |
|---|---|
| 变长窗口 1/2/5/9 → 固定 `[B, 32, 5120]`（无 padding） | ✅ |
| 块序 embedding 改变输出；sink 用独立 index | ✅ |
| `add_block_index=False` 消融 | ✅ |
| 与小脑联合反传（query + block-index embedding） | ✅（loss≈1.94） |
| e2e：window → `world_tokens (1,32,5120)` → `action (1,24,32)` | ✅ |
| controller 每 refresh 压一次并冻结固定 K | ✅ |
| 参数量（约） | WorldTokenizer **~41M**；小脑 DiT-B **~190M** |

> 注：早期 smoke 仍硬编码 5B 的 `3072/8`，已与 14B 默认（`5120/32/64`）对齐，否则会在 cross-attn 处 `mat1/mat2` 维度报错。

### 7.2 真实 `vl_embs`（14B GPU）

```bash
# 推荐 RLinf .venv（torch 2.8+cu128，支持 Blackwell sm_120）
export DREAMZERO_PATH=/path/to/dreamzero
export PYTHONPATH="${DREAMZERO_PATH}:${PYTHONPATH}"
export OMEGACONF_MAX_YAML_EXPANDED_NODES=none
# 另需：tianshou==0.5.1 albumentations decord ftfy diffusers

python scripts/dev/verify_vl_embs_droid.py \
  --model_path ./checkpoints/DreamZero-DROID \
  --device cuda:0 \
  --height 180 --width 320   # oxe_droid 期望 (W,H)=(320,180)，默认已改
```

**结果（2026-07-16，RTX PRO 6000 Blackwell 98GB，checkpoint `./checkpoints/DreamZero-DROID`）**：

```
================ vl_embs capture ================
  vl_embs shape=(1, 880, 5120)  dtype=torch.bfloat16 device=cuda:0  (x2 calls)
  vl_embs shape=(1, 1760, 5120) dtype=torch.bfloat16 device=cuda:0  (x16 calls)

================ checks vs Fast-Slow assumptions ================
  last dim (cross_attention_dim): 5120  -> OK 5120
  seq len (first forward):        880   (首帧/KV 初始化；常规块为 1760)
  batch dim:                      1     (single，非 CFG 双份)
  dtype:                          torch.bfloat16

================ action output ================
  action.joint_position:   (24, 7)
  action.gripper_position: (24,)
  video_pred:              (1, 16, 3, 44, 80)
  wall time:               ~5.1s / 次（dummy obs）
```

对 Fast-Slow 的结论见 **§11**。

---

## 8. 环境注意事项

- **`groot` 导入**：本仓库把 `groot` 当已安装包用（`pyproject.toml` 的 `packages.find` 收录 `groot*`）。dev 脚本已自带 `sys.path` 引导，可从仓库根直接 `python scripts/dev/xxx.py`；否则用 `pip install -e .` 或 `PYTHONPATH=.` / `DREAMZERO_PATH`。
- **`diffusers`**：小脑依赖 `diffusers`（DiT4DiT 本就依赖）。若报 `No module named 'diffusers'`，在对应 env `pip install diffusers`。
- **真实 14B 验证额外依赖**：`tianshou==0.5.1`、`albumentations`、`decord`、`ftfy`；YAML 需 `OMEGACONF_MAX_YAML_EXPANDED_NODES=none`。
- **GPU / Blackwell（sm_120）**：需支持 `sm_120` 的 PyTorch（如 RLinf `.venv` 的 `torch 2.8+cu128`）。CPU smoke 不依赖 GPU。
- **主机内存**：`VLA.from_pretrained` 峰值 host RAM 很高（文档曾估 >110GB）；本机 ~354GB 可过。权重本身约 45GB safetensors，GPU resident ~40GB 量级。
- **dummy 观测分辨率**：oxe_droid transform 校验 `(W,H)=(320,180)`；`verify_vl_embs_droid.py` 默认 height 已改为 180。

---

## 9. 后续待办（建议顺序）

1. ~~**QFormer 压缩**（§4.2）~~ ✅ **已完成**（见 §10）。
2. ~~**验证真实 `vl_embs`**~~ ✅ **已完成**（见 §7.2 / §11）：5120 / bf16 / B=1 / 块长 1760（偶发 880 首帧）。
3. **serve 路径接入**（P4）：在 serve / `infer()` 用 flag 切换「原 joint-DiT」/「快慢双系统」；brain refresh 输出按 §11 约定喂 buffer →（可选）QFormer → 小脑。
4. **P3 训练**：14B 联合微调不现实 → 走 **方案 A 蒸馏 / B 冻大脑**；QFormer 必须与小脑**联合训练**，且训练窗口分布须匹配 serve（滚动多块）。写训练脚本。
5. **P0 基线 + P5 评测**：延迟分项 + N-延迟-成功率权衡曲线（论文主图），均需 GPU。

---

## 10. §4.2-QFormer：`WorldTokenizer`（world_tokens 压缩）

**文件**：`fast_cerebellum/world_tokenizer.py`；决策记录 `docs/adr/0001-qformer-world-token-interface.md`；术语见根目录 `CONTEXT.md`。

**定位**：DiT4DiT 的 `num_target_vision_tokens=32` 是**从未使用**的死字段（它直接把 `hidden_states[-1]` 整条喂 cross-attn）。这里净新增一个 Perceiver-Resampler 式 QFormer，把滚动窗口 `[B, L_window, 5120]` 压到固定 `[B, K, 5120]` 的 `world_tokens`——这是小脑真正 cross-attend 的对象，与原始 `vl_embs` 区分。

**运行频率**：每次**大脑刷新**跑一次，输出即冻结 latent，小脑每 tick 只读缓存（成本：小脑 cross-attn KV 从 ~窗口长度 → K；QFormer 自身只在 `1/(k·N)` 频率跑）。

**结构**：
- K 个可学习 query（内维 768 = DiT-B），每层 `[cross-attn(query←window) → query 自注意力 → FFN]`，`num_layers=2`，最后投影到 **5120**（小脑签名不改）。
- **块序 embedding** `nn.Embedding(max_blocks+1, 5120)`：压缩前给每 token 按所属块加索引（按**recency**，最新块=0；sink 块用专属 index=max_blocks），注入跨块时间序——否则滚动窗口退化成无序 token 袋。可用 `add_block_index=False` 关闭（消融旋钮）。
- 默认 `K=32`（消融 {16,32,64}）；变长窗口**不 padding**。实测参数量约 **41M**（cross-attn 从 5120 投影的 K/V 占大头），仍 ≪ ~190M 小脑，快路径合计 ~231M ≪ 14B 大脑。

**集成**：`FastSlowController` 新增可选 `world_tokenizer` 注入点（作为 callable，保持调度层零 torch 依赖）；`build_fast_slow_controller(..., world_tokenizer=tok)` 自动把 buffer 的 `keep_first_block` 包进 `has_sink` 闭包。`VLEmbsRollingBuffer` 新增 `get_blocks()` 保留块边界（QFormer 用），原 `get()` 留给「无 QFormer」退化路径。

**接口**：
```python
WorldTokenizer.forward(blocks: List[[B,L,5120]], has_sink: bool=False) -> [B, K, 5120]
build_world_tokenizer(config=None, **overrides) -> WorldTokenizer
```

**验证**：见 §7.1（`test_fast_slow_world_tokenizer.py`，CPU 全绿）。

**待兑现（P3）**：训练时窗口分布对齐 serve；批内变长窗口的 encoder attention mask。

---

## 11. 真实 `vl_embs` 接口结论（接 serve / 训练）

基于 `verify_vl_embs_droid.py` + DreamZero-DROID 14B 一次因果推理捕获：

| 问题 | 结论 | 对 Fast-Slow 的影响 |
|---|---|---|
| last dim？ | **5120** | 小脑 / QFormer 默认已对齐，无需再改投影维 |
| dtype？ | **bfloat16** | serve 路径保持 bf16；小脑可 bf16 或上转 fp32 |
| CFG 是否翻倍 batch？ | **否**（B=1） | controller **不用**拆 cond/uncond half |
| 常规块长度？ | **1760**（2×880） | buffer `append` / QFormer 单块按 1760 |
| 首帧 880？ | 出现在 KV/初始化前向（×2） | **不要**把 880 当常规 refresh 块写入窗口 |
| 动作布局？ | joint `(24,7)` + gripper `(24,)` | 与小脑 `action_dim=32` pad/mask 约定一致 |
| P1 出口是否等于 head 输入？ | 是（pre-hook 捕获） | 可用 hook 或 `return_vl_embs=True` 两种方式取数 |

**下一步自然动作**：P4-serve——在 brain refresh 回调里取当前块的 `[1, 1760, 5120]` `vl_embs`，`append` →（可选）`WorldTokenizer` → 冻结给小脑；执行 tick 只带最新 state 重规划。
