# 面向 World Action Model 的快慢双系统方案报告

> 目标：在保留 DreamZero 世界模型能力的前提下，为其加装一个"快小脑"，把实时控制回路的动作频率与昂贵的视频/世界建模解耦，显著降低闭环推理延迟。本报告同时作为 World Action Model (WAM) 论文的方法与实验设计草稿。
>
> 三个参考来源：
> - **DreamZero**（本仓库）：联合建模视频动力学与动作的 WAM 大模型（WAN2.2-TI2V-5B 主干）。
> - **DiT4DiT**（`/home/l/Projects/DiT4DiT`）：两个 DiT 用 cross-attention 解耦衔接（视频 DiT + 独立动作 DiT）。
> - **OpenHelix**（`/home/l/Projects/OpenHelix`）：异步分频门控（大脑低频、小脑高频、latent 冻结复用）。

---

## 0. 摘要 (Abstract)

现有 World Action Model 把视频动力学与动作策略在**同一个扩散 Transformer**里联合去噪，动作预测被昂贵的视频 token 计算"绑架"，导致闭环延迟高（DreamZero-5B 报告 ~0.6s@GB200、~3s@H100），难以在消费级/嵌入式算力上做高频实时控制。

本方案提出 **Fast–Slow WAM**：将 WAM 显式拆为
1. **慢系统（大脑）**：WAM 的视频扩散主干，低频运行，输出一份冻结的世界表征 latent；
2. **快系统（小脑）**：一个轻量、独立权重的 cross-attention flow-matching 动作 DiT，高频运行，只读冻结 latent + 实时本体状态，几步去噪即出动作 chunk；
3. **异步分频调度器**：大脑每 N 个控制周期刷新一次 latent，小脑每周期都跑。

其中"衔接机制"取自 DiT4DiT（cross-attention 解耦两 DiT），"分频调度"取自 OpenHelix（门控 + latent 驻留）。目标是在几乎不损失任务成功率的前提下，把动作路径推理提速 **一个数量级**。

---

## 1. 背景与动机 (Motivation)

### 1.1 WAM 的范式与代价
World Action Model / Vision-Action Model (VAM) 的核心思想：用视频生成主干学习环境动力学，同时预测动作，从而获得强零样本泛化（DreamZero、DiT4DiT 均属此类）。代价是：视频生成本身是重扩散过程，而动作只是"搭便车"输出的一小部分。

### 1.2 快慢系统（Fast–Slow / System-1&2）的启发
机器人领域的双系统（如 Helix / OpenHelix）已证明：把**低频语义规划**与**高频动作生成**解耦，可以让高延迟大模型不拖累实时控制回路。OpenHelix 的做法是大脑（MLLM）每 N 步产出一次 latent，冻结复用，小脑（扩散策略）高频拿着同一 latent 连跑（见 `OpenHelix/docs/异步分频门控总结.md`）。

### 1.3 问题陈述
**能否把这套"快慢分频"用到 WAM 上？** 难点在于：OpenHelix 的大脑/小脑本就是两个独立网络；而 WAM（如 DreamZero）是**单一共享权重的联合 DiT**，动作与视频在每一层双向纠缠，无法直接门控出一个"便宜小脑"。DiT4DiT 恰好提供了解耦这两者的架构范式。本方案即把三者结合。

---

## 2. 现状分析：DreamZero 的瓶颈与纠缠 (Problem Analysis)

### 2.1 闭环结构
一次 `infer()` = 一个 image block = 一段 24 步动作 chunk，开环执行（`eval_utils/serve_dreamzero_wan22.py:255-276`）。热路径耗时集中在扩散去噪循环（`groot/vla/model/dreamzero/action_head/wan_flow_matching_action_tf.py:1229-1305`）。

### 2.2 关键参数（DreamZero-5B / WAN2.2-TI2V-5B）

| 项 | 值 | 位置 |
|---|---|---|
| DiT 维度 / 层数 / 头数 | 3072 / 30 / 24 | `configs/.../wan_flow_matching_action_tf_wan22.yaml` |
| 去噪步数 `num_inference_steps` | 16 | `wan_flow_matching_action_tf.py:180` |
| 实跑 DiT 的步数（缓存跳步） | 5–8（`dit_step_mask`） | `:209-222` |
| CFG（cond+uncond） | ×2，`cfg_scale=5.0` | `:182` |
| 每 chunk DiT 前向数 | ≈ 8×2 = 16 | — |
| `num_frame_per_block` / `num_action_per_block` / `num_state_per_block` | 2 / 24 / 1 | `scripts/train/droid_training_wan22.sh:114-116` |
| video token / 块 vs action register / 块 | 100 (2×50) vs 25 | `frame_seqlen=50` |
| 报告延迟 | ~0.6s@GB200, ~3s@H100 | `README.md` |

**结论**：每次 DiT 前向里约 **80% 的 query 是视频 token**，动作只占 20%——存在明确的"分频"空间。

### 2.3 架构纠缠（为什么现在剥不出小脑）
DreamZero 的 `CausalWanModel` 把 `[video tokens | action register(action+state)]` 拼成**一条序列**，过全部 30 层**联合自注意力**：
- 动作 token 在**每一层**都要 attend 全部（当前+历史窗口）视频 K/V（`wan_video_dit_action_casual_chunk.py:1546`，缓存解码 `:1075-1080`）；
- 视频 token 反过来 attend 同块的动作/state（`:1540-1541`）——**双向耦合**；
- `action_decoder` 只是 30 层之后的一个 2 层 MLP（`:1373-1383`, `:1811-1822`），其输入是联合注意力栈的产物，**无法脱离视频独立计算**。

### 2.4 已有加速手段（作为基线）
- DiT 步缓存 `dit_step_mask` / `DYNAMIC_CACHE_SCHEDULE`（`:943-971`）；
- TensorRT（`ENABLE_TENSORRT` / `LOAD_TRT_ENGINE`，`:1379-1384`）；
- **video/action 噪声解耦**开关：`decouple_video_action_noise`（训练）、`decouple_inference_noise` + `video_inference_final_noise=0.8`（推理时视频停在高噪声、动作走完全程，`:1215-1222`）。
  - ⚠️ 这一条很重要：**作者已经在实证上承认"动作不需要清晰视频也能准"**——这是快慢解耦的理论前提，直接支撑本方案。

---

## 3. 参考架构 (Related Systems)

### 3.1 DiT4DiT —— 两个 DiT 的 cross-attention 衔接（借"解耦架构"）
- **大脑**：Cosmos2.5-2B 视频 DiT，取 `hidden_states[-1]` → `vl_embs [B, L, H]`（`DiT4DiT/model/framework/DiT4DiT.py:216`）。
- **小脑**：独立小 DiT（`DiT-B`=768 维/`DiT-L`=1536 维，**12 层**，self-attn + cross-attn 交替；`cross_attention_dit.py:190-300`）。动作+state token 作 `hidden_states`，`encoder_hidden_states = vl_embs`（`ActionDiT.py:303-309`）。
- **衔接 = cross-attention**：小脑去噪循环内**从不重跑视频 DiT**，只反复读冻结的 `vl_embs`（Euler flow-matching，`ActionDiT.py:320-369`）。
- 支持 `training="video"/"action"/"joint"`（`DiT4DiT.py:69`），证明两网络可独立训练。

### 3.2 OpenHelix —— 异步分频门控（借"调度策略"）
- 大脑 `step % N == 0` 才刷新 latent，未命中周期靠**变量驻留**复用旧 latent；小脑每周期跑，action chunking 开环执行 ~19 waypoint（`OpenHelix/docs/异步分频门控总结.md` §2）。
- 换算：动作执行频率 = 小脑频率 × chunk 长度；小脑频率 = 大脑频率 × N。

### 3.3 三者角色对齐

| 角色 | 采用 | 贡献 |
|---|---|---|
| 慢大脑 | DreamZero 的 WAN 视频 DiT（世界模型） | 提供世界表征 latent |
| 快小脑 | DiT4DiT 式 cross-attention ActionDiT | 高频出动作（新训权重） |
| 分频调度 | OpenHelix 式门控 + latent 冻结 | 让两者跑在不同频率 |

---

## 4. 方法设计 (Proposed Method: Fast–Slow WAM)

### 4.1 架构总览

```
             ┌───────────────────────────────────────────┐
指令 + 观测   │  慢系统 / 大脑 (LOW FREQ, every N steps)     │
──────────▶  │  DreamZero WAN 视频 DiT (30L, 3072d)         │
             │  ├─ 视频动力学去噪 (world model)             │
             │  └─ 抽取世界表征  vl_embs = 视频 hidden states│
             └───────────────┬───────────────────────────┘
                             │  vl_embs  (冻结, 驻留 N 周期)
                             ▼
             ┌───────────────────────────────────────────┐
实时 state ─▶│  快系统 / 小脑 (HIGH FREQ, every step)       │
             │  Cross-Attn Flow-Matching ActionDiT         │
             │  (12L, 768~1536d, 少数 flow steps)          │
             │  query=noisy action+state, KV=vl_embs        │
             └───────────────┬───────────────────────────┘
                             │  action chunk [24, action_dim]
                             ▼
                        开环执行 (最快)
```

### 4.2 大脑：世界表征 latent 的接口设计（关键研究点）
候选 `vl_embs`（需消融，见 §6）：
1. **WAN DiT 某中间层的视频 token hidden states**（信息最全，序列长 = 100 token/块 × 3072 维，可能需 QFormer/池化压缩）；
2. **WAN 已有的 action-register 隐状态**（语义更贴动作，但当前与视频纠缠，需谨慎）；
3. **CLIP + 文本 context + 压缩视频 latent 的拼接**（最轻，接近 DiT4DiT 的语义 `vl_embs`）。

建议起点：**方案 1 + 轻量 QFormer 压到固定 K 个 token**（对齐 DiT4DiT 的 `num_target_vision_tokens=32`，`ActionDiT.py:201`），控制小脑 cross-attention 成本。

> ⚠️ **关键点：世界表征是"滚动窗口"而非"单帧块"。** 现状里动作 token 并不是只看当前块的视频——从缓存解码（`wan_video_dit_action_casual_chunk.py:1075-1080`）和 mask（`:1546` 的 `action_to_image ... kv_block <= q_block`）可见，**每个动作块 attend 当前块 + 全部历史视频块的 KV（截断到 `max_attention_size`）**。因此小脑消费的 `vl_embs` 必须是一段**随大脑刷新而滚动的视频历史 buffer**（长度对齐 `max_attention_size` / 因果窗口），而不是单个 100-token 块，否则小脑会丢失时间上下文（动力学、接触历史）。这直接影响 QFormer 的压缩目标：应压缩「窗口内多块」到固定 K token，而非单块。此为 §6 Q1 的一个隐含维度（表征的**时间跨度**，而不仅是"哪一层"）。

### 4.3 小脑：Cross-Attention Flow-Matching ActionDiT
直接移植 DiT4DiT 的 `FlowmatchingActionHead` + `cross_attention_dit.DiT`：
- 输入：噪声动作 chunk + state，`encoder_hidden_states = vl_embs`；
- 结构：12 层，self-attn(attn1) 处理动作序列内部依赖 + cross-attn(attn2) 读世界表征；
- 采样：flow-matching，Euler `num_inference_timesteps` 步（目标 4–10 步）；
- 输出：`action_decoder` MLP → `[B, 24, action_dim]`。
- 规模对比：小脑 768/1536 维 × 12 层 ≪ 大脑 3072 维 × 30 层。

### 4.4 异步分频调度（OpenHelix 式）
```python
if step % N == 0:                       # 大脑门控
    vl_embs = brain.encode(video_obs)   # 重算世界表征
# 未命中周期：vl_embs 驻留复用（冻结）
action_chunk = cerebellum.predict(vl_embs, state_now)  # 小脑每周期跑
execute(action_chunk)                   # 开环执行 24 步
```
- **视觉观测**低频进入大脑（stale N 周期）；**本体 state** 每个快周期实时进小脑 → 小脑对本体保持闭环，只有"视觉世界观"变 stale，与 Helix 分工一致。
- N 与 chunk 长度共同决定动作/视频频率比。

> ⚠️ **兑现"本体闭环"需要 receding-horizon，而不是整 chunk 开环。** 若小脑一次出 24 步、全部开环执行（如 §3.2 的换算 `动作频率 = 小脑频率 × chunk 长度`），则 state 实际上每 24 步才刷新一次，"本体实时闭环"就名不副实。要真正闭环，需让小脑以比 chunk 更高的频率重跑：每消费 `k (<24)` 步就用**最新 state**重规划（receding horizon / 部分消费），此时小脑频率 = 执行频率 / k。代价是小脑前向次数上升，需与 §6 Q3（小脑步数/规模）联合权衡。建议把 `k`（重规划步长）列为独立超参并纳入消融。

### 4.5 训练策略（三选一，建议 C）
- **A. 蒸馏 (distillation)**：冻结现有 DreamZero，用其联合 DiT 输出的动作作 teacher，训练小脑在冻结 `vl_embs` 上模仿。最快，风险最低。
- **B. 冻结大脑单训动作**：借 DiT4DiT `training="action"` 模式，冻结 WAN 主干，只训小脑 flow-matching。
- **C. 两阶段（推荐）**：先 A/B 冷启动小脑 → 再解冻大脑做**少量联合微调**（含 `decouple_video_action_noise`），让世界表征适配"被小脑消费"这一目标，并让小脑适应"stale latent"。

---

## 5. 实现计划 (Implementation Plan)

| 阶段 | 内容 | 主要触点 | 产出 |
|---|---|---|---|
| P0 基线 | 拧满现有旋钮（`NUM_DIT_STEPS=5`+`DYNAMIC_CACHE_SCHEDULE`+`decouple_inference_noise`+TRT），量出 text/image/VAE/diffusion 分项耗时 | `wan_flow_matching_action_tf.py:1328-1336` 打印 | 延迟基线 + 瓶颈确认 |
| P1 latent 出口 | 在 WAN DiT 暴露 `vl_embs`（选定层 + 可选 QFormer 压缩） | `wan_video_dit_action_casual_chunk.py` forward | `vl_embs` 张量接口 |
| P2 移植小脑 | 搬 DiT4DiT `FlowmatchingActionHead`/`cross_attention_dit.DiT` 进 DreamZero，对齐 `cross_attention_dim` 与 `vl_embs` 维度 | 新增 `action_head/fast_cerebellum.py` | 可前向的小脑 |
| P3 训练 | 阶段 C：蒸馏冷启动 → 联合微调 | 训练脚本 + 数据 | 小脑权重 |
| P4 异步 serving | 在 serve 层加 `vl_embs` 缓存 + `step % N` 门控 + state 实时刷新 | `serve_dreamzero_wan22.py` `infer()` | 分频闭环 |
| P5 评测 | DROID sim / RoboArena，延迟 + 成功率 + 消融 | `eval_utils/` | 论文实验表 |

---

## 6. 实验设计 (Evaluation, 论文用)

**指标**
- 延迟：单 chunk 大脑/小脑分项延迟；等效动作频率 (Hz)。
- 性能：任务成功率（DROID sim、RoboArena、真机若有）。
- 效率-性能权衡曲线：不同分频 N 下的 (延迟 ↓ vs 成功率 ↓)。

**基线 (baselines)**
1. 原始 DreamZero（联合 DiT，无分频）；
2. DreamZero + 仅步缓存/TRT（P0）；
3. Fast–Slow WAM (本方案) N∈{1,2,4,8}；
4. 消融：`vl_embs` 层选择、`vl_embs` 时间跨度（单块 vs 滚动窗口块数）、QFormer token 数、小脑规模 (DiT-B vs DiT-L)、小脑 flow steps (4/8/16)、重规划步长 `k`（整 chunk 开环 vs receding horizon）、state 是否实时刷新。

**关键消融/科学问题**
- Q1 世界表征哪一层/哪种形式/多长时间跨度对动作最有用？（decouple 世界模型价值）
- Q2 视觉 latent 能 stale 多久（N 多大）而不掉性能？（快慢边界）
- Q3 小脑能压到多小/多少步、重规划步长 `k` 能放多大而不掉性能？（实时性上限）
- Q4 联合微调 vs 纯蒸馏，对世界表征质量的影响？

---

## 7. 论文贡献点 (Claimed Contributions)

1. **提出 Fast–Slow World Action Model**：将 WAM 的世界建模与动作生成在**推理时按频率解耦**的框架，把"视频动力学"降为低频大脑、"动作策略"升为高频小脑。
2. **cross-attention 世界表征接口**：系统研究 WAM 内部哪种表征最适合作为动作小脑的条件（对世界模型可解释性亦有意义）。
3. **异步分频调度**：给出视觉 latent 可 stale 的定量边界，本体 state 保持闭环的混合频率方案。
4. **实证**：在保持成功率的同时把动作路径提速一个数量级，使 WAM 可在低算力实时闭环。

---

## 8. 风险与开放问题 (Risks & Open Problems)

- **需训练**：小脑权重是新的，DreamZero 现有动作能力搬不过来；蒸馏质量决定上限。
- **latent 接口是研究变量**：视频 hidden states 序列长，cross-attention 成本与信息量需权衡（QFormer 压缩是关键）。
- **stale 视觉的失败模式**：动态/接触密集任务对视觉延迟敏感，N 过大可能掉性能——需 §6 Q2 定界。
- **双向耦合的残留**：若沿用 WAN 内部 register 作 latent，视频→动作反向边可能引入偏差；建议用纯视频 hidden states 作接口以彻底单向化。
- **世界模型价值保持**：分频后仍要保证大脑的视频预测质量（它是 WAM 泛化的来源），不能为了提速把视频退化到无意义。

---

## 9. 里程碑 (Milestones)

1. **M1**：P0 基线 + 瓶颈报告（无需训练，最快出数）。
2. **M2**：P1+P2，小脑接上冻结 `vl_embs` 跑通前向（形状/维度对齐）。
3. **M3**：P3 蒸馏冷启动，小脑成功率追平联合 DiT 的 X%。
4. **M4**：P4 异步 serving，产出 N-延迟-成功率权衡曲线（论文主图）。
5. **M5**：P5 消融 + 真机/RoboArena 验证，成稿。

---

## 附录 A：三仓库关键代码索引

- DreamZero 联合 DiT：`groot/vla/model/dreamzero/modules/wan_video_dit_action_casual_chunk.py`（mask `:1516-1557`，缓存解码 `:1017-1087`，register 拼接/解出 `:1756-1822`）
- DreamZero 推理循环：`groot/vla/model/dreamzero/action_head/wan_flow_matching_action_tf.py:973-1338`（去噪循环 `:1229-1305`，decouple 开关 `:1215-1222`）
- DreamZero serving：`eval_utils/serve_dreamzero_wan22.py`
- DiT4DiT 衔接：`DiT4DiT/model/framework/DiT4DiT.py:216-222`
- DiT4DiT 小脑：`DiT4DiT/model/modules/action_model/ActionDiT.py`（`FlowmatchingActionHead:216`，`predict_action:320-369`）+ `.../flow_matching_head/cross_attention_dit.py:190-300`
- OpenHelix 分频：`OpenHelix/docs/异步分频门控总结.md`
</content>
</invoke>
