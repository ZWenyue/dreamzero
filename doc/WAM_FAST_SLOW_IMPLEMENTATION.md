# Fast-Slow WAM 代码修改总结

> 本文档记录 [WAM_FAST_SLOW_PROPOSAL.md](WAM_FAST_SLOW_PROPOSAL.md) 方案的落地进展，覆盖已完成的代码改动、设计决策、验证方式与后续待办。
>
> 约定：`dreamzero/` 为仓库根；小脑相关新代码集中在 `groot/vla/model/dreamzero/action_head/fast_cerebellum/`。

---

## 0. 进度总览

| 阶段 | 内容 | 状态 |
|---|---|---|
| P1 | WAN DiT 暴露世界表征 `vl_embs` | ✅ 已完成 |
| P2 | 移植 DiT4DiT cross-attention flow-matching 小脑，冻结 `vl_embs` 跑通前向（M2） | ✅ 已完成 |
| P4-core | 异步分频调度骨架（step%N 门控 + latent 冻结驻留 + state 实时刷新 + receding-horizon k） | ✅ 已完成 |
| §4.2 | `vl_embs` 滚动窗口 buffer（多块视频历史，对齐因果窗口） | ✅ 已完成 |
| §4.2-QFormer | 把滚动窗口压到固定 K 个 `world_tokens`（Perceiver-Resampler + 块序 embedding） | ✅ 已完成（CPU / 4090 fp32+bf16 跑通） |
| P3 | 小脑训练（蒸馏冷启动 / 联合微调，含 QFormer 联合训练） | ⛔ 未做（需定训练策略） |
| P4-serve | 把控制器接进 `serve_dreamzero_wan22.py::infer()` | ⛔ 未做（需 GPU 验证真大脑输出格式） |
| P0 / P5 | 延迟基线、评测消融 | ⛔ 未做（需 GPU） |

当前所有已完成部分都是**纯前向 / 纯编排**逻辑，可在 **CPU** 上验证（无需训练、无需大 GPU），小脑为随机初始化权重，只验证「形状/维度对齐、逻辑正确」。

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
├── test_fast_slow_forward.py          # M2 前向 smoke
├── test_fast_slow_scheduler.py        # P4 调度逻辑单测
├── test_fast_slow_world_buffer.py     # §4.2 滚动窗口单测
└── test_fast_slow_world_tokenizer.py  # QFormer 前向 + 联合梯度 + 端到端 + controller 集成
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
vl_embs = x_video.clone()          # [B, 100, 3072]（新增）
x_video = self.head(x_video, ...)  # 原噪声头
return x_video, action_noise_pred, updated_kv_caches, vl_embs   # 新增第 4 返回值
```

该点语义最全（30 层 + cross-attn 之后），与 DiT4DiT 的 `hidden_states[-1]` 对齐。

**接口开关（向后兼容）**：`_forward_inference` 新增可选参数 `return_vl_embs: bool = False`：
- 默认 `False` → 返回原来的 3 元组 `(video_noise_pred, action_noise_pred, updated_kv_caches)`，现有训练/推理/TRT 调用路径**完全不受影响**；
- `True` → 额外返回 `vl_embs`，即 4 元组。

`forward(*args, **kwargs)` 分发天然透传该参数。改动经确认只影响单一内部调用点（`_forward_blocks` 仅被 `_forward_inference` 调用）。

**形状（DROID / WAN2.2-TI2V-5B）**：`vl_embs = [B, 100, 3072]`（100 = num_frame_per_block(2) × frame_seqlen(50)，3072 = DiT dim）。

**时间跨度说明**：P1 只导出当前块的 100 token；「滚动窗口」由 §4.2 的 buffer 在调度层实现（见 §4）。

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
- **维度硬约束**：`diffusion_model_cfg.cross_attention_dim = 3072`（= WAN DiT `dim`）。小脑 cross-attn 的 K/V 投影维度必须等于 `vl_embs` 最后一维，否则前向报错。
- **对齐 DROID**：`action_dim=8`（7 joint + 1 gripper）、`state_dim=8`、`action_horizon=24`（对齐 `num_action_per_block`）。
- `state_dim=0` 时自动关闭 state 分支。
- 保留 `forward`（训练用，M2 不调用）与 `predict_action`（Euler flow-matching，`num_inference_timesteps` 步）。

**默认规模**：`DiT-B`（inner_dim 768，12 头），16 层，`cross_attention_dim=3072`，`output_dim=2560` → 约 **164M** 参数（远小于大脑 3072×30 层）。

**接口**：
```python
FastCerebellum.predict_action(vl_embs: [B, S, 3072], state: [B, 1, state_dim]) -> [B, 24, action_dim]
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
- `build_fast_slow_controller(brain_encode, cerebellum, N, k, chunk, world_buffer)` 工厂（chunk 默认取 `cerebellum.action_horizon`）。

**接入 serve 的方式（后续）**：在 `serve_dreamzero_wan22.py::infer()` 里每控制 tick 调一次 `select_action`，传最新 `state` 和当前 video obs。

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
- `reset()` / `num_blocks` / `num_tokens` / `is_empty`。

### 与控制器集成
`FastSlowController(world_buffer=...)`：大脑刷新时 `append(block)` 后把 `get()` 的窗口喂给小脑；不传则退化为单块。冻结语义保持——buffer 只在刷新时 append，刷新之间窗口不变。`controller.reset()` 同步清空 buffer。

对应方案 §6 Q1 的「表征时间跨度」消融维度（`max_blocks` / `max_tokens` / sink 均为配置项）。

---

## 6. 模块关系图

```mermaid
flowchart LR
  subgraph brain [慢系统 / 大脑]
    dit["CausalWanModel._forward_blocks<br/>(return_vl_embs=True)"]
  end
  subgraph fast [快系统 / 小脑包 fast_cerebellum]
    buf["VLEmbsRollingBuffer<br/>(滚动窗口)"]
    cere["FastCerebellum<br/>(cross-attn flow-matching)"]
    ctrl["FastSlowController<br/>(异步分频调度)"]
  end
  state["实时 state"] --> ctrl
  dit -->|"vl_embs [B,100,3072]"| ctrl
  ctrl -->|"brain refresh 时 append"| buf
  buf -->|"滚动窗口 [B,L_win,3072]"| cere
  ctrl -->|"每 tick"| cere
  cere -->|"action chunk [B,24,8]"| ctrl
  ctrl -->|"单步动作 [B,8]"| exec["开环/receding-horizon 执行"]
```

---

## 7. 验证

所有代码 `py_compile` 通过、无 lint 报错。测试脚本（CPU 即可，小脑随机权重）：

```bash
# M2 前向：vl_embs + state -> action，形状/维度对齐
python scripts/dev/test_fast_slow_forward.py --device cpu

# P4 调度：门控次数 / latent 冻结 / state 新鲜度 / receding-horizon / 频率表
python scripts/dev/test_fast_slow_scheduler.py

# §4.2 滚动窗口：增长/饱和 / sink / max_tokens / 与控制器集成
python scripts/dev/test_fast_slow_world_buffer.py
```

三个脚本均已在 CPU 环境下跑通（All ... checks passed）。

---

## 8. 环境注意事项

- **`groot` 导入**：本仓库把 `groot` 当已安装包用（`pyproject.toml` 的 `packages.find` 收录 `groot*`）。dev 脚本已自带 `sys.path` 引导，可从仓库根直接 `python scripts/dev/xxx.py`；否则用 `pip install -e .` 或 `PYTHONPATH=.`。
- **`diffusers`**：小脑依赖 `diffusers`（DiT4DiT 本就依赖）。若报 `No module named 'diffusers'`，在对应 env `pip install diffusers`。
- **GPU / Blackwell（sm_120）**：若用的 PyTorch 只编译到 `sm_90`，在 Blackwell 卡上跑 CUDA 会报 `no kernel image is available`。验证用 `--device cpu` 即可；真正 GPU 运行需换支持 `sm_120` 的 PyTorch（CUDA 12.8+）。

---

## 9. 后续待办（建议顺序）

1. ~~**QFormer 压缩**（§4.2）~~ ✅ **已完成**（见 §10）：`WorldTokenizer` 把滚动窗口压到固定 K 个 `world_tokens`，块序 embedding 注入跨块时间序，作为大脑刷新频率上的冻结 latent。决策见 `docs/adr/0001-qformer-world-token-interface.md`。
2. **验证真实 `vl_embs`**（新加，接 serve/训练前的去风险）：加载真实 DreamZero 权重，`infer(return_vl_embs=True)`，打印真实 shape/dtype/是否带 CFG 双份/窗口长度/state 归一化，喂现有小脑验证维度对齐。单卡 4090 靠 `cpu_offload` 推理可跑。
3. **serve 路径接入**（P4）：在 `serve_dreamzero_wan22.py::infer()` 用 flag 切换「原 joint-DiT」/「快慢双系统」；需 GPU 验证真大脑 `vl_embs` 输出格式与滚动窗口/QFormer 对接。
4. **P3 训练**：单卡 4090 上方案 C（联合微调 5B）不现实 → 走 **方案 A 蒸馏 / B 冻大脑**；QFormer 必须与小脑**联合训练**，且训练窗口分布须匹配 serve（滚动多块）。写训练脚本。
5. **P0 基线 + P5 评测**：延迟分项 + N-延迟-成功率权衡曲线（论文主图），均需 GPU。

---

## 10. §4.2-QFormer：`WorldTokenizer`（world_tokens 压缩）

**文件**：`fast_cerebellum/world_tokenizer.py`；决策记录 `docs/adr/0001-qformer-world-token-interface.md`；术语见根目录 `CONTEXT.md`。

**定位**：DiT4DiT 的 `num_target_vision_tokens=32` 是**从未使用**的死字段（它直接把 `hidden_states[-1]` 整条喂 cross-attn）。这里净新增一个 Perceiver-Resampler 式 QFormer，把滚动窗口 `[B, L_window, 3072]` 压到固定 `[B, K, 3072]` 的 `world_tokens`——这是小脑真正 cross-attend 的对象，与原始 `vl_embs` 区分。

**运行频率**：每次**大脑刷新**跑一次，输出即冻结 latent，小脑每 tick 只读缓存（成本：小脑 cross-attn KV 从 ~900 → K；QFormer 自身只在 `1/(k·N)` 频率跑）。

**结构**：
- K 个可学习 query（内维 768 = DiT-B），每层 `[cross-attn(query←window) → query 自注意力 → FFN]`，`num_layers=2`，最后投影到 3072（小脑签名不改）。
- **块序 embedding** `nn.Embedding(max_blocks+1, 3072)`：压缩前给每 token 按所属块加索引（按**recency**，最新块=0；sink 块用专属 index=max_blocks），注入跨块时间序——否则滚动窗口退化成无序 token 袋。可用 `add_block_index=False` 关闭（消融旋钮）。
- 默认 `K=32`（消融 {16,32,64}）；变长窗口**不 padding**。参数量约 **33M**（cross-attn 从 3072 投影的 K/V 占大头），仍 ≪ 164M 小脑，快路径合计 ~197M ≪ 5B 大脑。

**集成**：`FastSlowController` 新增可选 `world_tokenizer` 注入点（作为 callable，保持调度层零 torch 依赖）；`build_fast_slow_controller(..., world_tokenizer=tok)` 自动把 buffer 的 `keep_first_block` 包进 `has_sink` 闭包。`VLEmbsRollingBuffer` 新增 `get_blocks()` 保留块边界（QFormer 用），原 `get()` 留给「无 QFormer」退化路径。

**接口**：
```python
WorldTokenizer.forward(blocks: List[[B,L,3072]], has_sink: bool=False) -> [B, K, 3072]
build_world_tokenizer(config=None, **overrides) -> WorldTokenizer
```

**验证**（`test_fast_slow_world_tokenizer.py`，CPU / 4090 fp32+bf16 均跑通）：变长窗口→固定 K 输出、块序 embedding 改变输出且 sink 用独立 index、`add_block_index=False` 退化、联合梯度回流（query + 块序 embedding）、端到端 window→world_tokens→action、controller 每刷新压一次且冻结。

**待兑现（P3）**：训练时窗口分布对齐 serve；批内变长窗口的 encoder attention mask。
```
