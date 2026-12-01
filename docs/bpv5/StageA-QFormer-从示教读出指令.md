# BPV5EX 开发文档

日期：2026-11-28。骨干：`wall-oss-1.0-lite-vlm`（从 `wall-oss-1.0-lite-robodojo-base` 导出，已去掉 248 个动作专家张量）。  
图的画法对齐 `code/conclusion/bpv4CDX/训练框架与流程.md`。指令筛选见 `BPV5EX-预训练指令筛选.md`。

模型输入只有示教图像、当前观测、当前状态。不输入任务指令。示教放在 user 最前面，当前观测和当前状态读它。96 个 query 槽只在预训练时从示教读出一句指令，用来训练示教编码器；动作专家不读这 96 个槽。后训练冻结编码器，不再算 query 损失。

---

## 0. 已定

1. **不输入半截指令，也不另做编码损失。** 同义句留在不同的桶里，互不配对。query 交叉熵只在预训练、只打在桶内本来就只有一句的样本上。哪些叶走 L0、哪些走 L1，见 `BPV5EX-预训练指令筛选.md`。后训练冻结编码器，不再算这路损失。
2. **query 不给动作专家读。** 它只监督示教编码器：交叉熵的梯度停在 Z 和 `q_0 … q_95` 上，不更新语言塔。推理时可以不跑这 96 个槽。
3. **示教放在 user 最前面。** 当前观测和当前状态读 Z。Z 仍不读当前画面，避免编码器靠当前帧猜任务。
4. **示教编码器仍是 Q-Former。** 头、腕在前两层分开，统一层再合成 Z。
5. **`q_0 … q_95` 走完语言塔的 32 层，不走 ViT。** `lm_head` 是词嵌入矩阵 `248320 × 2560`，用在第 32 层和最终 RMSNorm 之后。语言塔权重由动作损失更新，交叉熵不更新它。

---

## 1. 对话模板

除 query 槽以外，沿用 Wall-OSS / BPv5 的聊天包装。没有 `Instruction:`，也没有 `Demonstrated task:` 后面的任务原文。

```text
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
Demonstration:
{demo_start} {Z} {demo_end}
Observation: {face} {left_wrist} {right_wrist}
Proprioception: {当前状态，32 维分桶后的文本}
<|im_end|>
<|im_start|>assistant
{动作 token}
```

`q_0 … q_95` 不写进这条 user 序列。训练时另开一段：同一份 Z 加上 96 个槽，只算交叉熵。

`{face}` 等仍是 `<|vision_start|>`、图像 token、`<|vision_end|>`。Z 和 query 是连续向量，占用位置，但不是词表里的字。动作宽度 **32**，不再使用 `action80d`。chunk 仍是 50 步。当前状态按同一套字段进 `Proprioception:`。

32 维里按各源自己的关节和夹爪从前向后填，空位补 0，损失不算空位。AgiBot 再带上腰和头。MolmoAct 没有关节，用它现成的 7 维末端增量。实现在 `src/lerobot/policies/BPV5EX/action32.py`。

| 源 | 顺序 | 有效维 |
|---|---|---:|
| AgiBot | 关节 14、夹爪 2、腰 2、头 2 | 20 |
| DROID | 关节 7、夹爪 1 | 8 |
| MolmoAct | `action` 的 7 维末端增量 | 7 |
| InternData Franka | 关节 7、夹爪 1 | 8 |
| InternData Genie-1 | 左关节 7、左爪、右关节 7、右爪 | 16 |
| InternData Lift-2 / Split Aloha | 左关节 6、左爪、右关节 6、右爪 | 14 |

---

## 2. 一次前向

```mermaid
%%{init: {"flowchart": {"htmlLabels": false}, "themeVariables": {"fontSize": "16px"}} }%%
flowchart LR
    classDef input fill:#E8F3FF,stroke:#4C84C4,color:#123
    classDef token fill:#EEF8EE,stroke:#5B9B5B,color:#123
    classDef fuse fill:#FFF4E5,stroke:#D9902B,color:#123
    classDef output fill:#F3E8FF,stroke:#8A63D2,color:#123
    classDef train fill:#FFE9E6,stroke:#D1495B,color:#123

    D0["示教三视角
同任务另一条"] --> P5["示教 P5
离线缓存"]
    P5 --> ENC["示教 Q-Former
头 2 层 + 腕 2 层 + 统一"]
    ENC --> Z["Z"]

    O0["当前三视角"] --> VIT["ViT 24 层
冻结
hidden 1024 到 2560"]
    S0["当前状态 32 维"] --> PR["Proprioception 文本"]

    subgraph PRE["user 前缀，示教在最前"]
        SYS["system / user 固定文本"]
        DS["demo_start"]
        Z
        DE["demo_end"]
        VIT
        PR
    end

    subgraph QSEG["query 段，只在训练"]
        Q["q_0 … q_95
输入向量 96 x 2560"]
    end

    subgraph SUF["assistant"]
        NA["noisy action
50 x 32"]
    end

    Z --> Q
    PRE --> VLM["语言塔 32 层
hidden 2560
动作损失更新"]
    Q --> VLM
    VLM --> H["h_0 … h_95
第 32 层输出"]
    H --> HEAD["lm_head
词嵌入矩阵 248320 x 2560
冻结"]
    HEAD --> CE["并行交叉熵
梯度停在 Z 和 q"]
    SUF --> AE["动作专家
宽度按 4B 的 0.4"]
    VLM -.->|"动作读示教、观测、状态
不读 query"| AE
    AE --> OUT["50 x 32 动作"]

    class D0,O0,S0,SYS,DS,DE input
    class P5,VIT,PR,Z token
    class VLM,ENC fuse
    class Q,NA,AE train
    class H,HEAD,CE,OUT output
```

`q_0 … q_95` 仍是语言塔的输入，和 Z 一起走出 `h_i`，再交给冻结的 `lm_head`。交叉熵只把 Z 和这 96 个输入向量拉向那句指令，语言塔的权重留给动作损失。

两个损失在同一步，走两条段：交叉熵只在 query 段；flow 在 user 前缀加动作，前缀里有 Z，没有 query。

---

## 3. 谁能看谁

线性注意力占 24 层（每 4 层里的前 3 层），从左向右累积，布尔掩码拆不开已经扫过的内容。因此分成两段分别做线性注意力：

- **user 段**：`system` 文本，然后 `Demonstration` 与 Z，然后当前观测和当前状态。后面的 token 能读到前面的 Z。
- **query 段**：同一份 Z，加上 `q_0 … q_95`。这段不和 user 段串在同一次线性扫描里，所以观测读不到 query，query 也读不到当前画面。

全注意力层是第 4、8、12、16、20、24、28、32 层（配置里 `layer_types` 的下标 3、7、11、15、19、23、27、31），按下面的表。

```mermaid
%%{init: {"flowchart": {"htmlLabels": false}, "themeVariables": {"fontSize": "16px"}} }%%
flowchart LR
    classDef input fill:#E8F3FF,stroke:#4C84C4,color:#123
    classDef token fill:#EEF8EE,stroke:#5B9B5B,color:#123
    classDef fuse fill:#FFF4E5,stroke:#D9902B,color:#123
    classDef output fill:#F3E8FF,stroke:#8A63D2,color:#123

    ZN["示教 Z
user 最前"] --> OBS["当前观测
当前状态"]
    OBS --> ACT["动作"]
    ZN --> QN["q_0 … q_95
只训练编码器"]
    OBS -.->|"query 不读"| QN
    QN -.->|"动作不读"| ACT

    class OBS input
    class ZN token
    class QN fuse
    class ACT output
```

| 谁在读 | system 文本 | 示教 Z | 当前观测、当前状态 | q_0 … q_95 | 动作 | 指令原文 |
|---|---|---|---|---|---|---|
| system 文本 | 这段内部因果 | 否 | 否 | 否 | 否 | 不在序列里 |
| 示教 Z | 否 | 示教块内部 | 否 | 否 | 否 | 不在序列里 |
| 当前观测、当前状态 | 是 | 是 | 这段内部因果 | 否 | 否 | 不在序列里 |
| q_0 … q_95 | 否 | 是，全部 Z | 否 | 96 槽之间双向 | 否 | 不在序列里 |
| 动作 | 是 | 是 | 是 | 否 | 动作之间因果 | 不在序列里 |

query 之间双向，是因为 96 个槽一次填完，词序靠槽位。padding 槽不计交叉熵，也不做别人的 key。

示教影响动作的路径是 Z 位于观测之前，观测和动作都读 Z。指令句子只出现在交叉熵的标签里，不进入 user 段。

---

## 4. 示教 Q-Former

仍是 Q-Former：可学习 query 对视觉 token 做交叉注意力，再自注意力和 FFN。改的是三路相机不再在第一层共用同一份 KV。

```mermaid
%%{init: {"flowchart": {"htmlLabels": false}, "themeVariables": {"fontSize": "16px"}} }%%
flowchart LR
    classDef input fill:#E8F3FF,stroke:#4C84C4,color:#123
    classDef token fill:#EEF8EE,stroke:#5B9B5B,color:#123
    classDef fuse fill:#FFF4E5,stroke:#D9902B,color:#123
    classDef output fill:#F3E8FF,stroke:#8A63D2,color:#123

    HD["头视角 P5
32 槽 x 5"] --> HE["头部 Q-Former
2 层，单独参数"]
    LW["左腕 P5"] --> WE["腕部 Q-Former
2 层
左右腕共用参数"]
    RW["右腕 P5"] --> WE
    HE --> MG["统一 Q-Former
交叉注意力
三路合成"]
    WE --> MG
    MG --> ZOUT["Z
宽度对齐 2560
交给语言塔的 query"]

    class HD,LW,RW input
    class HE,WE token
    class MG fuse
    class ZOUT output
```

左右腕都是夹爪近景，共用一套前层，用 camera embedding 区分左右。头是场景，单独一套。缺相机用有效位挡住，不进入统一层。96 个 query 不直接读某一路相机。

现有的 `TemporalVideoQFormer` 是三路在第一层就混在一起，BPV5EX 不沿用这一层的混合方式。P5 缓存格式可以沿用。

---

## 5. 损失与验收

预训练有两路损失。动作那一路直接打在 pack 出来的 32 维上，不经过 `action80d`。

| 阶段 | 损失 | 打在哪 | 反向进哪些模块 |
|---|---|---|---|
| 预训练 | 交叉熵 | `lm_head(h_i)` 对桶内那一句的第 i 个 token | 示教 Q-Former、`demo_start` / `demo_end`、`q_0 … q_95`。语言塔权重停梯度 |
| 预训练 | flow | 未来 50×32，只在 mask 为真的维上平均 | 语言塔、动作专家、示教 Q-Former、`demo_start` / `demo_end`。不进 query 槽，不进 ViT，不进 `lm_head` |
| 后训练 | flow | 同上 | 语言塔、动作专家。编码器、query 槽冻结，query 段不跑 |

32 维目标：关节、AgiBot 的腰和头是相对段起点状态的 delta；夹爪是绝对量。MolmoAct 的 7 维在磁盘上已经是末端增量，不再减状态。padding 维不进损失，也不进均值方差。

预训练样本来自 `BPV5EX-预训练指令筛选.md`：L0 是一叶一句，L1 是一叶里同一句精确文本，且条数 > 3。示教从同桶另抽。四源留下 628,859 / 791,024 条。后训练用同一批桶。

| | 有交叉熵的样本上，96 槽拼出的句子 | 动作 |
|---|---|---|
| 匹配示教 | 贴近桶内那一句 | 当前轨迹的动作误差 |
| 换成另一条任务的示教 | 句子跟着变 | 动作误差应上升 |
| Z 置零 | 句子塌掉 | 只说明全零在分布外，不能代替上一行 |

句子变了而动作不变，就是观测和动作没有用到前面的 Z。改的是 user 段里观测对 Z 的读取，以及动作专家对这段前缀的读取。query 段不接到动作上。

---

## 6. 训练配置

学习率各组都是 **5e-5**，warmup 500 步后保持平坦。ViT 和 `lm_head` 不进优化器。

| 模块 | 预训练 | 后训练 |
|---|---|---|
| ViT | 冻结 | 冻结 |
| `lm_head`（词嵌入矩阵） | 冻结 | 冻结 |
| 语言塔 32 层 | 只吃 flow 的梯度 | 可学习 |
| 动作专家，宽度比 0.4 | 可学习 | 可学习 |
| 示教 Q-Former、`demo_start`、`demo_end` | 可学习，两路损失都更新它 | 冻结 |
| `q_0 … q_95` | 可学习，只吃交叉熵 | 冻结，不前向 |

P5 缓存可以继续用，不用重抽。盘上是 `[32, 3, 5, 2560]`，第 2 维就是头、左腕、右腕，另有 `camera_valid [32, 3]`。拆开的编码器按这一维切开，缓存里三路本来就是分开的。

示教配对沿用 Stage B 的 `build_partner_map(storage="shared_bucket")`，启动时建一次。桶的键改成筛选文档里的 L0 / L1：一叶一句的叶保持 L0，一叶多句的叶按精确句覆写成 L1。条数 ≤ 3 的桶不进 map。

归一化按 `(源, robot_type)` 各一份，写在 `norm_stats_bpv5_pt/bpv5ex_action32/`。有效维上的 std 下限是 `1e-2`。分组是 AgiBot 20 维、DROID 8 维、MolmoAct 7 维、InternData Franka 8 维、Genie-1 16 维、Lift-2 与 Split Aloha 各 14 维。统计覆盖这四源的全部轨迹，不限于指令筛选后的桶。
