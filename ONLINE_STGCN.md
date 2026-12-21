# 因果 ST-GCN 与关节级 Mamba

实验分支为 `codex/online-stgcn-mamba`。入口为 `online_ntu60.py`，默认结果目录为 `work_dir/online_stgcn_mamba/dev_2026/`。

## 旧论文第 1 条 · 方法创新与骨干约束

第 7 个 ST-GCN 块位于两次时间下采样之间，在原始帧率的一半上工作。三组都先用原有骨骼邻接分区和可学习边权做逐帧图卷积，再逐关节归一化并激活。基线保留该块的 9 步因果卷积。Mamba 组将它替换为共享参数的单向 Mamba-1。128 通道投影到 32 通道，经过长度为 4 的因果深度卷积和 8 维选择性状态更新，再投影回 128 通道。每个关节、每个人物槽有自己的状态。输出走原块的归一化、残差和激活，继续进入第 8–10 块。后续图卷积可以组合邻接关节已经累积的运动信息。

动作标签在 25%、50%、75% 和完整观测四个端点计算等权交叉熵，梯度经过分类头、Mamba、该块的图卷积及更早的骨干。两组都从头训练，公共层共享初始参数。架构假设是选择性状态能按当前关节特征调节历史的保留和写入，使较远的动作线索经过后续空间传播，有可能改善短前缀和连续遮挡识别。有限窗口卷积、多层残差以及早期观测质量都可能影响结果，增益须由开发集对照验证。

## 旧论文第 8 条 · Mamba 的作用

旧版在第 7、10 块的探针将关节均值送入冻结骨干上的分类侧支。旧开发记录中，第 7 块 Mamba 比 Reset 的受扰均值高 0.167 个百分点，低于当时的筛选门槛。后续 A 的修复目标与旧 A+B 的完整片段处理属于另一套信息条件。旧结果及 NTU120 锁定迁移只作为背景。

第一轮比较 `conv` 和 `mamba`。预算允许时可从一开始加上 `--variants conv mamba gru`。GRU 使用同一个 32 通道输入投影、22 个隐单元及回到骨干的输出投影，接入位置与 Mamba 相同。报告记录总参数量和第 7 块时间算子参数量。所有组使用相同训练与开发样本、随机顺序、每样本每轮扰动、端点、优化器、轮数及批量。主比较固定增强策略。要测增强的收益，另开结果目录，对全部模型运行同一协议并加 `--clean-train`，然后报告各结构内的增强差和同增强下的结构差。

开发集保留 NTU60 X-Sub 官方训练主体 8、14、27、35，其他官方训练主体用于拟合。默认按类固定抽样，每类训练最多 80 条、开发最多 20 条，种子为 2026。默认 6 轮 AdamW，学习率 0.001，权重衰减 0.01，梯度范数上限 1。最终轮统一评估。训练时每样本每轮从干净、高斯扰动、关节缺失和整帧缺失四项选一，开发和测试分别跑四项。高斯标准差为 0.02 m。两种缺失以 60 帧为周期、每周期连续缺失 12 帧，关节缺失按关节和人物槽独立抽相位，整帧缺失共享相位。相位独立于片段长度和有效段，短片段上的实际缺失比例可能偏离 20%。缺失输入全部置零。模型只接收扰动后的 XYZ。

比较时分别报告各条件的完整序列 Top-1、25%／50%／75% 前缀 Top-1 和第 16／32／64 帧 Top-1。以第 32 帧的三种扰动等权平均 Top-1 比较在线鲁棒性，同时报告该时点的干净准确率和各扰动的单项结果。比例端点取 \(\lceil rT\rceil\)，用于离线统计，每条流的输出函数无需段长。固定时点仅计达到该长度的样本，各分母写入 JSON。可按相同样本顺序对齐各模型的逐条预测，`-1` 表示该固定时点未达到。

## 旧论文第 11 条 · 在线信息与推理开销

| 原路径中的时间操作 | 在线处理 |
| --- | --- |
| 图卷积前的时间投影默认核为 1 | 保留逐帧图卷积 |
| 10 块中核长为 9 的对称时间卷积会读取右侧 4 个该层时间步 | 只保留左侧 8 步，上线时缓存对应的图特征。第 7 块的 Mamba 或 GRU 自带递推状态 |
| 第 5、8 块时间卷积和残差各做一次 stride-2 下采样 | 按原始帧索引 0、2、4… 和 0、4、8… 对齐。块边界保留相位，残差取同一时点 |
| 输入 BatchNorm1d 和块内 BatchNorm2d 在训练时跨时间统计，评估时使用固定运行统计量 | 输入按同帧同一人物的 25 个关节和 XYZ 做 LayerNorm。块内及投影残差按同帧同关节通道做 LayerNorm |
| 完整时间轴和关节轴一次池化 | 关节和人物槽逐步聚合，再用已产生的骨干特征作前缀平均 |
| 旧实时 demo 的断点插值和旧扰动工具对前导缺帧的向后填充 | 新入口直接接收按时间排列的原始观测，缺帧送零并推进时钟 |

调用 `model.eval()` 后使用 `logits, state = model.stream(x, state)`。输入形状是 `[N, 3, T, 25, M]`，返回 `[N, T, 60]`。起流、切换片段或跟踪身份重置时传 `None`。每条流独立保存状态，批处理时槽位顺序须保持稳定。自然缺失、人工遮挡和预报时暂无观测均按输入的零值与当前时钟处理。连续空帧也推进状态。外部采集漏帧时，调用方按缺失时钟补零。评估中的右侧批量填充只为对齐张量，指标索引截止于各样本原始长度。

从第 1 帧即可输出，额外等待 0 帧。第 1、5、9… 帧产生新 logits，其间每帧仍更新必要的早层缓存并返回最近 logits。评估使用一次性因果前向。性能测试使用 FP32、batch=1、两个槽位和已在设备上的合成坐标，先预热，再用同步墙钟记录首帧均值/P95、240 次逐帧更新均值/P95、实际生成新 logits 的 P95、状态张量存储字节数及 CUDA 峰值 allocated/reserved。耗时范围是已获得坐标到模型返回 logits，需另计相机、姿态估计、传输和排队耗时。旧 A+B 的准确率可以并列展示，但应标注整段未来帧可用，旧离线吞吐也应单列。

## AutoDL

从已有项目目录拉取，创建独立检出，保留现有工作树及旧实验文件。已安装 PyTorch 和 NumPy 的 AutoDL 环境可直接运行。显存紧张时用 `--bf16`，在线性能仍以 FP32 测量。同一实验的所有组应共同调整批量或精度。

```bash
cd /root/autodl-tmp/ST-GCN
git fetch https://gh-proxy.com/https://github.com/Howyn/ST-GCN.git refs/heads/codex/online-stgcn-mamba
git worktree add --detach /root/autodl-tmp/ST-GCN-online FETCH_HEAD
cd /root/autodl-tmp/ST-GCN-online
python -m unittest discover -s tests -p 'test_online_stgcn.py' -v
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -u online_ntu60.py develop --device cuda --bf16 --workers 4
```

开发完成后，先检查 `*_dev.json` 的端点准确率和资源开销。选定并固定代码版本、数据清单、模型、检查点和评价规则后，再执行以下两条。锁文件记录开发清单、结果和权重的 SHA-256。测试阶段校验代码版本、锁文件以及官方测试样本 ID，并将结果写入同一运行目录下的 `xsub_test/`。NTU60 X-Sub 历史上已经用于旧论文实验。这一轮称为锁定协议后的正式评估。

```bash
python online_ntu60.py lock
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -u online_ntu60.py test --device cuda --workers 4
```

现有测试覆盖未来帧改写、截断、右侧填充、整段／分块／逐帧一致性、交错流与重置、缺失模拟的前缀不变性、缓存大小及分类梯度。首轮 AutoDL 上 7 项在线测试通过，包括 CUDA 流式一致性与训练步。

## 首轮预测集中诊断

首轮 AutoDL 开发运行中，两组在第 32 帧各有 1,193／1,200 条干净样本集中在两个类别。正式测试保持关闭，先检查已保存权重的输入响应和拟合能力。在原 AutoDL 实验工作树执行以下命令，用原提交的模型和权重运行新增诊断脚本。

```bash
git fetch https://gh-proxy.com/https://github.com/Howyn/ST-GCN.git refs/heads/codex/online-stgcn-mamba
git show 019267d:diagnose_online_ntu60.py | OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -u - --workers 0 --batch 2
```

脚本从原方案训练清单和内部开发清单各取每类最多四条，报告第 32 帧和完整端点的准确率。真实扰动报告输入发生变化的样本数、类别发生变化的样本数，以及去掉类别共同偏移后的 logit 变化。全零输入保留原时间轴，固定坐标输入额外保留各帧的人物槽是否有观测。对照用于检查预测是否主要依赖时间或两人／单人模式，两种输入均可能超出训练时的数据分布。

脚本随后在八条干净训练片段上从头拟合因果卷积基线。该诊断使用 FP32、关闭 dropout，且只监督完整端点，最多更新 160 次。它检查简化条件下基线能否拟合真实样本。所有诊断写到原运行目录的 `diagnostic.json`，不覆写已有训练权重和指标，也不加载正式测试集。

首轮 RTX 3080 Ti 的 FP32 单流模型耗时已测得。因果卷积与 Mamba 的首帧 P95 分别为 5.59／6.20 ms，逐帧更新均值为 3.54／3.84 ms，逐帧 P95 为 5.40／5.99 ms。两组首帧均无需等待未来帧。峰值已分配显存为 48.27／46.54 MiB，状态张量为 2.15／2.02 MiB。该测量使用设备上的合成坐标，耗时范围见上文。

### 诊断结果与输入对照

首轮诊断各抽 240 条训练和开发片段。在第 32 帧和完整端点，保留人物槽占用并把真实骨架换成固定坐标，两组的 Top-1 逐条均一致。开发样本的高斯噪声和关节遮挡确实修改了输入，两组都未改变任何类别。全零输入在第 32 帧使两组各有 239 条预测改变，说明仅保留片段时钟解释不了原预测。简化的 FP32 干净卷积基线在第 60 步达到 8／8。这些结果支持优先排查共同坐标输入，尚未定位导致预测集中的训练机制。

输入对照仅把针对整个 XYZ 向量的输入 LayerNorm 替换为同帧、同人物的可见关节质心中心化。保留各轴的米制尺度及关节间相对坐标。全零关节仍作为缺失，空帧和空人物槽保持全零。中心化会去掉整个人同时平移的信息，可见关节集合的变化也会移动质心。卷积与 Mamba 的其他层、监督端点、增强、数据及训练预算沿用首轮方案。

先跑一个卷积基线对照，正式评估仍关闭。下列命令在现有在线工作树中切到新提交，验证参照运行的训练配置及样本清单，并另存此次结果。新诊断的槽位对照使用一套关节彼此不同的固定坐标，使其经过中心化后仍保留人物槽占用信息。

```bash
cd /root/autodl-tmp/ST-GCN-online
git fetch https://gh-proxy.com/https://github.com/Howyn/ST-GCN.git refs/heads/codex/online-stgcn-mamba
git switch --detach FETCH_HEAD
python -m unittest discover -s tests -p 'test_online_stgcn.py' -v
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -u online_ntu60.py develop \
  --device cuda --bf16 --workers 4 --variants conv --coordinates centered --resume \
  --match-development work_dir/online_stgcn_mamba/dev_2026/protocol.json \
  --run work_dir/online_stgcn_mamba/dev_2026_centered_conv_retry && \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -u diagnose_online_ntu60.py \
  --run work_dir/online_stgcn_mamba/dev_2026_centered_conv_retry --overfit-steps 0
```

原目录 `dev_2026_centered_conv` 曾在未产生权重的状态下挡住重试，因此这里使用新的目录。相同提交和配置下可以重跑该命令。若某组已有完整权重和开发报告，直接复用。只有权重时补跑开发评估。训练在最终权重产生之前中断时，该组从初始种子重训。

比较第 32 帧及完整序列准确率、预测类别分布、替换成固定坐标时的预测变化，以及受扰输入的 logit 变化。只有恢复出可用的基线后，再做同一输入表示的卷积／Mamba 配对开发实验。

### 中心化卷积结果与配对开发

首轮输入与中心化输入在同一 1,200 条开发片段上评估。第 32 帧干净 Top-1 从 3.08% 升到 6.83%，三种扰动等权均值从 3.00% 升到 6.14%。完整序列干净 Top-1 从 7.25% 升到 16.17%，扰动均值从 7.39% 升到 15.28%。中心化模型在 240 条诊断开发片段上，第 32 帧和完整端点分别预测到 11 和 26 类。固定坐标输入令第 32 帧的 233 条、完整端点的 218 条预测改变。两轮固定坐标构造不同，旧轮用所有关节相同的常数，新轮用各关节不同的固定几何。准确率仍偏低，这一轮支持继续做开发筛选。

复用已完成的中心化卷积参考，只拟合中心化 Mamba。入口校验参考坐标、数据和训练配置，记录参考清单、权重和报告的 SHA-256。结果目录下的 `paired_dev.json` 给出第 32 帧和完整端点的等权扰动差、逐条件净变化、各组独自答对数和开销。主比较仍为第 32 帧的三种扰动等权均值。两份单模型运行均用于开发，正式测试暂缓。

```bash
cd /root/autodl-tmp/ST-GCN-online &&
git fetch https://gh-proxy.com/https://github.com/Howyn/ST-GCN.git refs/heads/codex/online-stgcn-mamba &&
git switch --detach FETCH_HEAD &&
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -u online_ntu60.py develop \
  --device cuda --bf16 --workers 4 --variants mamba --coordinates centered --resume \
  --match-development work_dir/online_stgcn_mamba/dev_2026_centered_conv_retry/protocol.json \
  --run work_dir/online_stgcn_mamba/dev_2026_centered_mamba
```

### 中心化配对结果

AutoDL 单种子 2026、训练 4,800 条、开发 1,200 条、两组各 6 轮。单位为 Top-1 %，差值为 Mamba 减因果卷积的百分点。

| 指标 | 因果卷积 | Mamba | 差值 |
| --- | ---: | ---: | ---: |
| 第 32 帧，干净 | 6.83 | 5.08 | −1.75 |
| 第 32 帧，三种扰动等权均值 | 6.14 | 4.94 | −1.19 |
| 完整序列，干净 | 16.17 | 13.50 | −2.67 |
| 完整序列，三种扰动等权均值 | 15.28 | 12.69 | −2.58 |

第 32 帧的三种扰动配对中，Mamba 独自答对 49 次，卷积独自答对 92 次，净少答对 43 次。完整序列分别为 132 和 225，净少答对 93 次。分项差值见 `paired_dev.json`。三种扰动重复使用同一组片段，计数按片段和条件累加。本轮结果用于评估第 7 块替换方案及这套训练配方，正式测试暂缓。终端日志未给出中心化两组的耗时，须从配对文件的 `inference_cost` 读取。

两组第 6 轮训练损失仍在下降。下一项开发检查先把因果卷积延长到固定 18 轮，沿用中心化坐标、种子、数据、扰动、学习率和评价端点。使用 `6d61d80`，从相同初始化开始，另存结果。若卷积在更充分的共同预算下得到明显改善，再考虑给 Mamba 同等预算；届时以同预算的两组作结构比较。

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -u online_ntu60.py develop \
  --device cuda --bf16 --workers 4 --variants conv --coordinates centered \
  --epochs 18 --resume --run work_dir/online_stgcn_mamba/dev_2026_centered_conv_e18
```

### 训练预算检查与 18 轮配对

在同一中心化卷积方案中延长训练后，第 32 帧干净 Top-1 从 6.83% 升至 16.17%，三种扰动等权均值从 6.14% 升至 14.00%。完整序列干净 Top-1 从 16.17% 升至 31.42%，扰动均值从 15.28% 升至 28.75%。逐帧 P95 分别为 5.64 和 5.49 ms。两次性能测量使用同一推理结构，记录为实测波动。

下一组只训练 18 轮 Mamba，复用 `dev_2026_centered_conv_e18` 的卷积权重和开发预测。以第 32 帧的扰动等权均值 **14.00%** 为参照，同时查看完整序列和逐条件差值。在同一提交 `6d61d80` 运行。

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -u online_ntu60.py develop \
  --device cuda --bf16 --workers 4 --variants mamba --coordinates centered \
  --epochs 18 --resume \
  --match-development work_dir/online_stgcn_mamba/dev_2026_centered_conv_e18/protocol.json \
  --run work_dir/online_stgcn_mamba/dev_2026_centered_mamba_e18
```

结果为 `dev_2026_centered_mamba_e18/paired_dev.json`，后续实验决策依据该开发报告。

### 18 轮配对结果

两组使用中心化坐标、种子 2026、相同的 4,800 条训练片段和 1,200 条开发片段，各训练 18 轮。Top-1 单位为 %，差值为 Mamba 减因果卷积的百分点。

| 指标 | 因果卷积 | Mamba | 差值 |
| --- | ---: | ---: | ---: |
| 第 32 帧，干净 | 16.17 | 9.83 | −6.33 |
| 第 32 帧，三种扰动等权均值 | 14.00 | 8.72 | −5.28 |
| 完整序列，干净 | 31.42 | 26.67 | −4.75 |
| 完整序列，三种扰动等权均值 | 28.75 | 22.75 | −6.00 |

第 32 帧三种扰动下，Mamba 独自答对 137 次，因果卷积独自答对 327 次，净少答对 190 次。完整序列分别为 235 和 451，净少答对 216 次。计数按片段和条件累加。18 轮时两组准确率均高于各自的 6 轮结果，第 32 帧扰动差距扩大。开发结论限于第 7 块完全替换和当前训练配方。停止投入该替换配置的正式测试，保留中心化因果卷积作为在线基线。该轮 Mamba 性能开销记录在 `paired_dev.json` 的 `inference_cost`，终端的配对准确率行未包含该字段。

### 历史残差分支筛选

在第 7 块保留原有的 9 步因果卷积。图卷积后的同一组关节特征进入额外的 32 通道分支，分支输出乘固定系数 0.1 后与原时间卷积输出相加。两组共享骨干、输入投影和输出投影的初始权重。卷积分支使用 4 步因果卷积，新增 12,320 个参数。Mamba 分支使用 4 步局部卷积和 8 维状态，新增 12,384 个参数。两组从同一随机初始化策略出发端到端训练，延续 18 轮参考运行的中心化输入、数据、增强和监督端点。此轮先检验历史分支的作用。

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -u online_ntu60.py develop \
  --device cuda --bf16 --workers 4 --variants conv_residual mamba_residual \
  --coordinates centered --epochs 18 --resume \
  --match-development work_dir/online_stgcn_mamba/dev_2026_centered_conv_e18/protocol.json \
  --run work_dir/online_stgcn_mamba/dev_2026_centered_residual_e18
```

入口复用 18 轮无分支卷积参考，只训练两个新组。主比较仍为第 32 帧三种扰动等权平均 Top-1，现有无分支参考为 14.00%。`paired_dev.json` 同时比较两条分支之间以及各自相对无分支基线的逐条预测，记录完整序列结果和批量为一的流式耗时。待该开发对照给出信号，再考虑增加缺失时长门控。

### 部位和全身历史对照

逐关节残差对照在第 32 帧的受扰 Top-1 为无分支 14.00%、卷积分支 14.83%、Mamba 分支 14.42%。Mamba 分支在连续关节遮挡和整帧缺失分别落后匹配卷积分支 0.17 和 1.00 个百分点。新对照借鉴 [Parts-Mamba](https://arxiv.org/html/2511.16860v1) 的部位和全身上下文思路，验证共享部位历史是否有利于在线遮挡识别。

第 7 块原 9 步因果卷积保留。分支在每个时刻用原始 XYZ 的非零观测识别可见关节，对躯干及头部、左右臂、左右腿和全身分别做可见关节特征平均，形成六条时间序列。每个部位和全身独立保存时序状态。回写时，每个关节取所属部位输出和全身输出的等权平均，沿用残差系数 0.1。完全缺失的一组以全零输入推进时钟。未使用未来帧或真实扰动掩码。

卷积和 Mamba 分支使用相同的汇聚、回写、初始化和训练配置。新增参数数仍为 12,320 和 12,384，变化限定在分支使用的时序算子。只复用无分支卷积报告，两条部位分支各训练 18 轮。

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -u online_ntu60.py develop \
  --device cuda --bf16 --workers 4 --variants conv_parts mamba_parts \
  --coordinates centered --epochs 18 --resume \
  --match-development work_dir/online_stgcn_mamba/dev_2026_centered_conv_e18/protocol.json \
  --run work_dir/online_stgcn_mamba/dev_2026_centered_parts_e18
```

优先检查 `paired_dev.json` 中 `mamba_parts_vs_conv_parts` 和 `mamba_parts_vs_conv` 的第 32 帧三种扰动等权平均，同时核对连续关节遮挡、连续缺帧和干净准确率。报告也记录逐帧 P95 和缓存。Mamba 组需要同时超过无分支卷积和同输入、近等参数的部位卷积分支，才有理由给模块 B 分配预算。单种子改善仍需复现。

### 部位和全身历史对照结果

AutoDL 上 `bb0f9de` 的中心化输入开发实验完成，两条新分支各训练 18 轮，种子 2026，复用同协议的无分支卷积参考。前四行单位为 Top-1 %。

| 指标 | 无分支卷积 | 部位卷积分支 | 部位 Mamba 分支 |
| --- | ---: | ---: | ---: |
| 第 32 帧，干净 | 16.17 | 19.58 | 14.33 |
| 第 32 帧，三种扰动等权均值 | 14.00 | 18.58 | 11.75 |
| 完整序列，干净 | 31.42 | 39.08 | 30.33 |
| 完整序列，三种扰动等权均值 | 28.75 | 36.33 | 26.36 |
| FP32、batch=1 逐帧更新 P95（ms） | 5.49 | 6.32 | 6.74 |

部位 Mamba 相对匹配的部位卷积，第 32 帧连续关节遮挡和连续缺帧分别低 7.92 和 5.92 个百分点；完整序列分别低 12.17 和 9.25 个百分点。相对逐关节版分支，同预算下卷积和 Mamba 对六条部位／全身序列的反应方向不同。该消融涉及汇聚、状态单位和等权回写，具体环节的作用尚未分开验证。保留部位卷积分支作为当前最强在线开发对照。部位 Mamba 未达到继续加模块 B 的条件，停止这版开发筛选，正式测试暂缓。
