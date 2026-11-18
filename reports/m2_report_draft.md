# M2 报告：Transformer 前向实现与资源核算

- 姓名：李思成；学号：525033910039（沿用已有 M1 报告）。
- 整理日期：2026-11-18。
- 代码 commit：`ad1605cea3c2817d77ceb7f69dd60ca42efaedfb`。
- Git 中的实际提交说明：`feat(transformer): implement language model forward`。
- 正式累计验收：`68 passed in 0.87s`，包含 M1 回归与 M2；来自此前终端截图，本次未重复运行。
- 状态：M2 代码及验收已完成；本报告为资源核算与阶段收尾草稿。未正式训练模型，未测训练性能或峰值显存。

本报告保留教师模板的三个一级章节“张量形状、理解与验证、资源”，在其内部补充实验目的、实现、计算和总结。

## 张量形状

### 实验目的与整体结构

本阶段将 M1 提供的整数 Token IDs 转换为下一 token 的未归一化分数，实现可供后续训练和生成使用的 Transformer 前向链路。学生亲手补齐基础层、Attention、RoPE、因果 mask、Block 和 LM；反向传播由 PyTorch autograd 完成。

整体顺序：Token IDs → Embedding → L 个 pre-norm Transformer Block → 最终 RMSNorm → 无 bias 的 LM Head → logits。每个 Block 包含一次因果多头 Attention 和一次 SwiGLU，两者均带独立的前置 RMSNorm 与残差连接。RoPE 仅作用于 Q、K。

### 环境、配置与来源

本次读取的课程资料：`docs/m2_transformer.md`、`templates/m2_report.md`、`docs/resources.md`、`configs/m4_pilot.json`、`configs/m5_baseline.json`；同时核对三份 Transformer 源码、课程 M2 行为/接口测试，以及已有 M1 报告中的身份信息。`transformer_lab_code/config.py` 不存在，配置类实际位于 `model.py`。

| 项目 | 记录 |
|---|---|
| 开发方式 | Windows 11、WSL2 Ubuntu、VS Code Remote WSL |
| 当前系统 | Ubuntu 26.04.1 LTS，Linux 6.18.33.2-microsoft-standard-WSL2 |
| 本次统计解释器 | 项目 `.venv/bin/python`，Python 3.13.18 |
| 本次统计 PyTorch | `2.11.0+cu130`；该版本字符串不表示本次使用了 GPU |
| 本次参数核验设备与 dtype | CPU、FP32；只构造模型并统计参数，不执行参考规模前向、反向或训练 |
| 项目目录 | `/home/lisicheng/SJTU-CS2315/LLM-lab/CS336-assignment1-main` |
| 核查时 Git | `main`，工作区在生成报告前干净，与现有本地 `origin/main` 记录一致；未 fetch |

**配置来源与限制：**`docs/resources.md` 明确称配置为可修改示例；`docs/m2_transformer.md` 给出公式，`templates/m2_report.md` 要求“指定配置”，但本次检查的 README、docs、templates、configs 中未找到明确指定给 M2 报告的数值配置。因此采用用户授权的课程参考配置进行核算，不称其为教师指定的 M2 配置。它与 `model.py` 中的默认模型尺寸、`configs/m4_pilot.json` 和 `configs/m5_baseline.json` 的模型部分一致；B=8 来自用户参考值，并与这两个示例的训练 microbatch 相同。引用 M4/M5 配置只用于确认参考数值，不代表开展这些阶段的训练。

| 符号或开关 | 含义 | 本报告参考值 |
|---|---|---:|
| V | 词表大小 | 10,000 |
| D | 隐藏维度 | 256 |
| L | Block 层数 | 4 |
| H | Attention 头数 | 8 |
| Dh=D/H | 每头维度 | 32 |
| F | SwiGLU 中间维度 | 704 |
| T | 本次输入序列长度，等于上下文上限 | 256 |
| B | 单次前向 batch / microbatch | 8 |
| rope_theta | RoPE 基数 | 10,000 |
| use_rope / use_norm | 启用 RoPE / RMSNorm | true / true |
| ffn_type | FFN 结构 | swiglu |
| tie_embeddings | 输入输出权重共享 | false |

本报告 FLOPs 均对应 B=8 的一次完整序列前向。示例中的梯度累积 4 次未计入该口径，不能把 B=8 误当作累积后的 32，也不能将单次前向量称作一次训练更新计算量。参数量与 B、T 无关；RoPE 固定缓存另计，不属于参数。

### 模板要求的张量形状表

| 环节 | 输入形状 | 输出形状 | 哪个维度的含义发生变化 |
|---|---|---|---|
| Embedding | `[B,T]` 整数 ID | `[B,T,D]` | 每个 ID 查为 D 维向量 |
| Q/K/V 投影与拆头 | `[B,T,D]` | 每个投影先 `[B,T,D]`，再 `[B,H,T,Dh]` | 投影学习特征；拆头将 D 重排为 H×Dh |
| Attention 分数和 softmax | Q/K 为 `[B,H,T,Dh]` | 分数及权重 `[B,H,T,T]` | 每个 query 对所有 key 得分，沿最后的 key 维归一化 |
| 对 V 加权 | 权重 `[B,H,T,T]`，V `[B,H,T,Dh]` | `[B,H,T,Dh]` | key 维被加权求和，保留 query 位置 |
| 合头、输出投影 | `[B,H,T,Dh]` | 合头及 O 投影后 `[B,T,D]` | 头与特征重新合并；O 投影混合各头结果 |
| FFN | `[B,T,D]` | 两路 `[B,T,F]`，门控后回到 `[B,T,D]` | 特征 D→F→D，不混合 token 位置 |
| LM head | 最终 Norm 后 `[B,T,D]` | `[B,T,V]` | 隐藏特征变为整个词表的 logits |

RMSNorm、RoPE、残差相加均保持各自输入形状。RoPE 对每头相邻坐标对旋转，输入输出为 `[B,H,T,Dh]`。本次完整 logits 为 `[8,256,10000]`。

## 理解与验证

### 核心实现说明

| 任务 | 实际实现要点 |
|---|---|
| T1-init / T1 | Linear 权重 `[Dout,Din]`，无 bias；均值 0、标准差 √(2/(Din+Dout))、范围 ±3σ 的截断正态初始化；前向计算 XWᵀ |
| T2-init / T2 | Embedding 权重 `[V,D]`，均值 0、标准差 1、范围 [-3,3] 的截断正态初始化；整数张量索引查表 |
| T3-init / T3 | 保存 eps；增益初值全 1；先转 FP32，沿最后一维计算均方根归一化并乘增益，最后恢复输入 dtype；不减均值 |
| T4 | SiLU 为 x·sigmoid(x)，逐元素计算 |
| T5-init / T5 | 三个已有 Linear 子模块：w1、w3 为 D→F，w2 为 F→D；两路分别进行 SiLU(w1(x)) 与 w3(x)，逐元素相乘后经 w2 |
| T6 | 沿调用者指定 dim 减最大值、取 exp、求和归一化；保留归约维度，支持部分 -inf；不用内置 softmax |
| T7 | QKᵀ/√Dk → apply_mask → 自写 softmax（key 维）→ 乘 V；只转置最后两维，支持不同 Q/K 长度和批量/多头前导维 |
| T8 | 相邻偶/奇坐标执行二维旋转；保留教师提供的查缓存、广播、交错拼接；位置 0 不变、旋转保持范数 |
| T9 | 生成 bool 下三角 mask，含对角线，True 允许关注；传递 device |
| T10 | 两段 pre-norm 残差，第二段处理第一段得到的 y；向 Attention 传递 token_positions |
| T11 | 长度检查后 Embedding→顺序遍历 Block→最终 Norm→LM Head；显式生成位置并传入各层，返回全部 logits |

文档曾称初始化全部提供，但实际骨架另有四个 init 任务；这些任务已由学生完成。当前源码中初始化 docstring 保留的 TODO 文字只是说明，未发现未实现异常。原始测试、框架、依赖和配置未因本次报告生成被修改。

### Parameter、buffer、ModuleList

| 机制 | 本模型用途 | 是否计为可学习参数 | 设备移动与保存 |
|---|---|---|---|
| nn.Parameter | Linear/Embedding 权重、RMSNorm 增益 | 是 | 被 parameters() 与 state_dict() 管理，随模块移动 |
| register_buffer | RoPE 的 sin/cos 固定缓存 | 否 | 随模块移动；本实现 persistent=False，不进入 state_dict，可由配置重建 |
| nn.ModuleList | 注册按顺序堆叠的 Block | 本身不新增数值参数，包含子模块参数 | 让子模块可被遍历、迁移和保存；前向仍需显式循环调用 |

### 因果 Mask 与 Softmax 轴

行 i 表示 query，列 j 表示 key，允许条件为 j≤i。例如长度 3 的 mask 为 `[[True,False,False],[True,True,False],[True,True,True]]`。位置 i 的输入用于预测下一 token，当前输入本来就是已知上下文，所以允许对角线不会泄漏下一 token 目标。未来输入 j>i 必须屏蔽。

每个 query 在可见 key 中分配权重，因此 softmax 沿最后的 key 维执行；False 分数在 softmax 前设为 -inf，使其概率为 0。设成 0 分仍可能产生非零概率。课程保证至少有一个可见位置，本实现不扩展处理全 -inf 行。

### Pre-Norm、残差与 Logits

两段数据流为：

- y = x + Attention(RMSNorm₁(x))。
- z = y + FFN(RMSNorm₂(y))。

两条残差分别保留 x 和 y，归一化位于子层之前；第二段不能重新使用 x。子层与残差相加时形状一致。残差提供恒等传播路径，但不保证任意训练一定稳定或收敛。

模型对每个输入位置返回 V 个未归一化分数，不在末尾添加 softmax、不做 argmax、不只保留最后一行。后续训练损失与生成采样各自使用 logits；本阶段没有实现或运行正式训练。

### 测试证据与局限

| 已有运行记录 | 实际结果 | 来源与范围 |
|---|---|---|
| `.venv/bin/python -m lab_tools.check m1` | 49 passed in 0.30s | M1 既有验收记录，用户在本次任务中确认；本次未重跑 |
| RoPE 三项单项测试 | 3 passed in 0.18s | 本对话终端截图：数值、位置零/范数不变量、带 RoPE 多头 |
| Transformer Block 单项测试 | 1 passed in 0.18s | 本对话终端截图 |
| LM 数值、短输入、因果性与梯度、直接接口四项 | 4 passed in 0.57s | 本对话终端截图 |
| `.venv/bin/python -m lab_tools.check m2` | 68 passed in 0.87s | 本对话终端截图；M1+M2 累计正式验收 |

各行有覆盖重叠，不相加作为独立测试总数。先前测试运行时 T11 尚未提交，验收后再提交成上述代码版本；本次确认当前 HEAD，没有重新运行 pytest。

课程 `test_causality_and_gradients` 在微型模型中修改位置 5 及之后的输入，检查前五个位置输出不变，并比较截短输入前缀；之后对输出平方均值执行 backward，逐参数检查 grad 存在且有限。该测试与直接接口的梯度检查均包含在上述通过记录中，支持因果性和 autograd 接线正确，不代表参考规模已经训练或测量过梯度性能。

本次新增实际执行的是：CPU/FP32 构造参考规模模型、逐参数形状及数量核验、构造共享权重对照模型、资源算术一致性检查。未执行参考规模前向/反向或峰值内存采集。没有训练 loss、验证准确率、生成样本质量、训练速度或 GPU 性能数据。

提交说明校正：用户本次材料将 ad1605c 写为 block forward，但实际 Git 说明是 language model forward；Block 提交为 c37d3e09ac539bbc95da20ebfb9b0d5b6c8a9b72。本报告按实际 Git 记录填写。

## 资源

### 计算口径

以下是参考配置下的理论核算，并用实际实例的参数形状和 numel 核验参数量。FLOPs 按一次乘法、一次加法各 1 FLOP，以矩阵乘法约 2mnp 估算，GFLOPs 取 10⁹ FLOPs。仅计一次前向的主要矩阵乘法，不是实测吞吐或训练一步计算量。

Embedding 查表不计入此矩阵乘法 FLOPs；RMSNorm、Softmax、RoPE、SiLU、门控逐元素乘、残差、Mask、数据搬运均不计入。因果 mask 不将当前实现的稠密 T×T 矩阵乘法减半：代码仍计算全部分数再屏蔽。

### 参数量：按实际矩阵逐项核算

| 模块 | 实际权重形状 | 单份参数 | 份数 | 参数合计 |
|---|---|---:|---:|---:|
| Token Embedding | `[10000,256]` | 2,560,000 | 1 | 2,560,000 |
| LM Head（不共享） | `[10000,256]` | 2,560,000 | 1 | 2,560,000 |
| 每 Block 的 Q/K/V/O | 各 `[256,256]` | 65,536 | 4 | 262,144 |
| 每 Block 的 SwiGLU w1/w3/w2 | `[704,256]`、`[704,256]`、`[256,704]` | 180,224 | 3 | 540,672 |
| 每 Block 的两个 RMSNorm | 各 `[256]` | 256 | 2 | 512 |
| 最终 RMSNorm | `[256]` | 256 | 1 | 256 |

每个 Block：4D²+3DF+2D = 262,144+540,672+512 = **803,328**。

四个 Block：4×803,328 = **3,213,312**。

完整模型：

P = 2VD + L(4D²+3DF+2D) + D
  = 5,120,000 + 3,213,312 + 256
  = **8,333,568 参数**。

实际执行 `sum(p.numel() for p in model.parameters())`，结果同为 **8,333,568**。逐层核验四个 Block 的全部参数名称、形状和总数；无 bias；输入 embedding 与 lm_head 是两个不同 Parameter。完整逐参数清单保存在 `m2_resource_audit.json`。

实际构造 tie_embeddings=True 对照模型后，输入输出确为同一个 Parameter，去重计数 **5,773,568**，恰少 VD=2,560,000。共享只减少独立参数和对应存储，不消除 LM Head 的 D→V 矩阵乘法。本报告主配置仍为不共享，没有修改配置文件。

在 D 固定、标准多头投影保持 D→D 时，H×Dh=D，拆头只是重排，故 H 不直接增加可学习参数，也在主要 Attention 矩阵乘法公式中约掉；但 scores 的元素数量 BHT² 会随 H 增长。RoPE 无可学习参数。本实例每层 sin/cos 各 `[256,16]`，四层共 32,768 个 buffer 元素（FP32 共 128 KiB），不计入 P。

### 单个 Block 的主要矩阵乘法 FLOPs

BT=2,048，Dh=32。表中 Attention 的两个批量乘法各有 B×H=64 份。

| 操作 | 矩阵形状 | FLOPs 公式 | 本配置 FLOPs |
|---|---|---|---:|
| Q 投影 | `[2048,256] @ [256,256]` | 2BTD² | 268,435,456 |
| K 投影 | 同上 | 2BTD² | 268,435,456 |
| V 投影 | 同上 | 2BTD² | 268,435,456 |
| QKᵀ | `[8,8,256,32] @ [8,8,32,256]` | 2BHT²Dh = 2BT²D | 268,435,456 |
| Attention × V | `[8,8,256,256] @ [8,8,256,32]` | 2BHT²Dh = 2BT²D | 268,435,456 |
| O 投影 | `[2048,256] @ [256,256]` | 2BTD² | 268,435,456 |
| Gate / w1 | `[2048,256] @ [256,704]` | 2BTDF | 738,197,504 |
| Up / w3 | 同上 | 2BTDF | 738,197,504 |
| Down / w2 | `[2048,704] @ [704,256]` | 2BTFD | 738,197,504 |

| 汇总范围 | FLOPs | GFLOPs |
|---|---:|---:|
| 四个 Q/K/V/O 投影 | 1,073,741,824 | 1.073741824 |
| QKᵀ 与 Attention×V | 536,870,912 | 0.536870912 |
| Attention 全部主要矩阵乘法 | 1,610,612,736 | 1.610612736 |
| SwiGLU 三个投影 | 2,214,592,512 | 2.214592512 |
| **单个 Block 合计** | **3,825,205,248** | **3.825205248** |

单个 Block 公式为：8BTD² + 4BT²D + 6BTDF。这里乘法按转置后的参与计算形状列出，权重实际保存形状见参数表。

### 四层与完整 LM

| 范围 | 计算方式 | FLOPs | GFLOPs |
|---|---|---:|---:|
| L=4 个 Block | 4×单 Block | 15,300,820,992 | 15.300820992 |
| LM Head | `[2048,256] @ [256,10000]`，2BTDV | 10,485,760,000 | 10.485760000 |
| **完整 LM 前向** | **四层 + LM Head** | **25,786,580,992** | **25.786580992** |

完整模型主要矩阵乘法公式：L(8BTD²+4BT²D+6BTDF)+2BTDV。最终 RMSNorm 已包含在参数量里，但其逐元素计算按本口径不计 FLOPs。Embedding 查表同样未计。当前 B=8，完整前向平均每条序列为 3,223,322,624 FLOPs，每个输入位置为 12,591,104 FLOPs；它们是该完整序列前向的均摊值，不是使用 KV cache 单步解码成本，也不是硬件实测。

### 激活规模与理论数据存储

以下计单份张量，元素量由形状相乘得到；FP32 按每元素 4 字节，BF16 按 2 字节。1 MiB=2²⁰ 字节。它们是理想的张量数据存储，不是峰值显存，也不是已经实测的分配量。BF16 列仅说明假设该张量以 BF16 保存时的大小，本次没有运行 BF16；实际混合精度可能保留 FP32 中间结果，例如本实现 RMSNorm 显式升为 FP32。

| Tensor | 本配置 Shape | 元素数量 | FP32 数据存储 | BF16 数据存储 | 固定其他维度时随 T 增长 |
|---|---|---:|---:|---:|---|
| Hidden States（单份） | `[8,256,256]` | 524,288 | 2 MiB | 1 MiB | 线性 |
| Q / K / V（每个） | `[8,8,256,32]` | 524,288 | 2 MiB | 1 MiB | 线性 |
| Attention Scores（每层一份） | `[8,8,256,256]` | 4,194,304 | 16 MiB | 8 MiB | 平方 |
| FFN 中间激活（每份） | `[8,256,704]` | 1,441,792 | 5.5 MiB | 2.75 MiB | 线性 |
| Logits（完整输出） | `[8,256,10000]` | 20,480,000 | 78.125 MiB | 39.0625 MiB | 线性 |

Q/K/V 各为 524,288 元素，三份合计 1,572,864 元素，FP32 共 6 MiB。FFN 的两路投影、SiLU 结果和门控乘积可能各有 `[B,T,F]` 中间值；表中是每份大小，不将它误称为整个 FFN 的总内存。

Attention Scores 每层为 4,194,304 元素，是单份 hidden 的 8 倍。softmax 权重同样为 `[B,H,T,T]`，若各自物化，每份 FP32 为 16 MiB；四层 scores 张量大小之和为 64 MiB，但是否同时保留、是否共享存储由执行和 autograd 决定，不能将这个和称作实测峰值。完整 logits 在本配置下为 78.125 MiB，甚至大于一层 scores；不能笼统认为 Attention 永远是最大张量。

固定 B/H/D/F/V/L 时，hidden、Q/K/V、FFN 中间值、logits 的元素数均随 T 线性增长；scores 和 attention 权重随 T² 增长。例如 T 从 256 增到 512，其余维度不变且另行允许更长上下文时，单层 scores 从 4,194,304 增至 16,777,216 元素，FP32 从 16 增至 64 MiB。对应两个注意力乘法也变为 4 倍；投影、FFN、LM Head 变为 2 倍。此为数学外推，未修改当前 context_length=256 的配置或运行超长输入。

训练反向需要部分前向中间结果来计算梯度，因此多层中间值可能在 forward 后继续存活；另外还需要参数、梯度、优化器状态、临时工作空间和内存分配器开销。不能简单相加表中张量推断训练峰值，更不能把 BF16 元素估算当作混合精度实测。本阶段未测峰值显存。

### 本次核算执行与质量检查

实际执行：

```bash
.venv/bin/python -B reports/m2_resource_audit.py
```

脚本在 CPU 上构造不共享及共享两种模型，只核验参数，不进行训练。参考配置通过读取示例配置获得并核对完整字段，没有为缺失字段补造数值。脚本还验证全部 Block 权重形状、无 bias、共享对象身份、参数总量、FLOPs 分项与总公式一致性。

| 检查项 | 结果与口径 |
|---|---|
| 参数公式与当前结构 | SwiGLU、RMSNorm、无 bias、不共享前提均符合 |
| 理论与实际参数统计 | 8,333,568 = 8,333,568；共享对照 5,773,568 |
| FLOPs 分项完整性 | 含 Q/K/V、QKᵀ、加权 V、O、三路 FFN、LM Head |
| Block 与完整模型区分 | 3.825205248 / 25.786580992 GFLOPs，均为 B=8 单次前向 |
| B、H 与 T² | 两次注意力乘法累加 B×H 份；Dh=D/H，稠密 T² 不减半 |
| 激活元素与字节 | 形状乘积核算；FP32/BF16 分列，未声称峰值显存 |
| 测试真实性 | 使用既有截图/用户记录，本次未重跑验收 |
| Commit 真实性 | 从当前 Git 读取完整哈希和实际提交说明 |
| 文件保护 | 核算前后全部 Git 已跟踪文件 SHA-256 一致；原模板、课程源码、测试、配置未修改 |

复算脚本：`m2_resource_audit.py`。机器可读结果及逐参数形状：`m2_resource_audit.json`。二者与本报告同处 reports 目录；JSON 的 environment 为本次实际运行环境。报告与附属核算文件尚未提交 Git，本次没有执行 add、commit、push。

### 实验总结与待确认项

本阶段完成了 Token IDs 到 logits 的可微 Transformer 链路，数值、因果性、位置旋转不变量和有限梯度检查均有累计验收支持。参考模型实际参数统计与理论一致，主要矩阵乘法中既有随 T 线性的投影与 FFN，也有随 T² 增长的 Attention；大词表 LM Head 同样带来明显计算和激活开销。

待确认的是：教师是否另行给出了必须使用的 M2 资源计算配置。当前按明确标注的课程参考配置完成，若后续收到指定配置应重算资源表，不能将本参考配置冒称为强制要求。姓名与学号沿用 M1 报告，提交前可核对。课程平台提交尚未确认。

报告及计算已生成，停留在 M2 收尾，不进入 M3；没有正式训练模型，不能从当前验收推断训练收敛、生成质量或 GPU 性能。
