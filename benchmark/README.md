# GripFlow-DiT 分支评估

想知道同一张首帧能否因动作不同而产生两种正确的视频，可以先跑 8 个独立起点。主要指标只依赖仓库自带的输入、参考轨迹和跟踪器。所有命令从仓库根目录运行。依赖为 NumPy 和 PyTorch，默认 CPU 推理，输出请使用空目录。

~~~bash
python -B benchmark/check.py
python -B benchmark/run.py --split fresh --out work/fresh
~~~

第一条核对权重、输入、参考、评分回执和分支表，重算汇总，不重新生成视频。第二条先对所有起点推理，再打开评分参考。生成的每份 NPZ 包含 RGB 首帧及 192 帧未来视频，以及与未来 192 帧对应的 37 维状态。`work/fresh/predictions` 存预测，`work/fresh/summary.json` 和 `work/fresh/extra.json` 存汇总，逐项 CSV 放在同一目录。已有完整预测可直接重算。

~~~bash
python -B benchmark/run.py --split fresh --pred work/fresh/predictions --out work/fresh-check
~~~

## 输入与划分

| 参数 | 起点编号 | 起点数 | 六支视频 | 用途 |
|---|---|---:|---:|---|
| `dev` | 112000–112011 | 12 | 72 | 选择模型、检查解码质量 |
| `test` | 113000–113023 | 24 | 144 | 已多次使用的回归基准 |
| `fresh` | 117000–117007 | 8 | 48 | 模型冻结后采集的独立复核，已公开 |

每个 `inputs/NNN.npz` 只有一张 `x0` 和一组 `a`。首帧是 128 × 128 × 3 的 uint8 RGB，动作是 6 × 192 × 7 的 float32。相机为 agentview。六条分支从同一仿真起点分别执行，顺序为原动作、回撤 +Y、回撤 −Y、首次延迟闭爪、第二次延迟闭爪、静止张爪。回撤控制连续 9 步改变 Y 分量，后半段回到相同程序。两个延迟分支分别多张爪 21 步。静止支使用已经执行验证的六维零运动加夹爪 −1。动作 `a[t]` 对应图像 `rgb[t]` 到 `rgb[t+1]`，状态 `q[t]` 对应 `rgb[t+1]`。每一步 50 ms。

每组清单提供输入、首帧、动作、初态、仿真文件及评分参考的 SHA-256。测试基准对去除首个时钟元素的积分状态计算初态摘要，另两组使用完整积分状态。参考含真值视频的冻结跟踪坐标、可见性、仿真三维轨迹、末端像素和事件标签。`generate.py` 不读取参考文件。每个起点各支共享同一份初始噪声。采样种子 17，窗口 12 帧，四次欧拉更新。

## 分数的含义

1. 每个起点把原动作分别与回撤 +Y、−Y 配成两对。主表只合并这两类。奶酪盒延迟动作、两种回撤互比等附加对照各自保留。蓝罐看后半段第 98、100、…、192 帧。只有两条真值轨迹都可见，且冻结单帧跟踪器均能定位时，才能比较该时刻的两条轨迹。
2. 连续两个采样时刻的真值轨迹距离都至少 5 像素时，这对动作进入视频判别。对每一支预测，在同一组有效时刻分别算到本支和另一支真实轨迹的平均像素距离。离本支更近计 1，距离差在 1e−8 以内计 0.5，其他计 0。预测跟踪覆盖不足共同可见时刻的 75% 或不足两帧时计零。不可区分、真值缺失、预测失跟、平局分别记录。每个可分对贡献两个方向，对称随机参考为 50%。
3. 判断抬起变化时，仿真真值要求双指抓稳且物体中心升高超过 20 mm。对每支取状态头在对应半段的抬起概率峰值，以 0.5 判断。`changed.exact` 要求本应改变时两支标签同时正确。`same.false_change` 统计本应不变却报改变的比例。`changed.joint` 要求改变判断和两个视频方向同时正确，仅在可区分的改变对上计算。
4. 事件和位置的主表使用每个起点的五条活动支。接触等事件按单段是否发生计算 TP、FP、FN，首次发生时刻误差只在命中段计算。静止漂移另列。`summary.json` 统计整段，`extra.json` 另报奶酪盒前 96 帧与蓝罐后 96 帧。位置误差来自状态头，视频判别只看生成的 RGB。
5. 置信区间按起点整组重抽 10000 次，种子 17。空分母重抽不计，实际有效次数见 `valid_draws`。`controls.py` 用相同起点和共同分母估算配对差。相邻帧和同起点的动作分支不作为独立起点。

## 画质与原位残留

可选的额外诊断需要仿真 RGB 和分割掩码。在发布附件选择相应 `GripFlow-DiT-v1.0.0-truth-<split>.zip`，对照 [附件清单](../data_assets.json) 校验后解压到 `data/`。以 fresh 为例，首份应是 `data/truth/fresh/000.npz`。

~~~bash
python -B benchmark/run.py --split fresh --pred work/fresh/predictions --truth data/truth --out work/fresh-full
~~~

`quality/` 每隔两帧测量像素误差、PSNR、部件漏边及稳定区域闪烁。漏边指真值亮度梯度至少 30，而预测在 3 × 3 范围内的最大梯度小于 15。闪烁统计真值部件内部稳定区域中相邻两次亮度误差增量反向且幅度均至少为 10 的比例。它会受跟踪和位置误差影响。

`footprint/` 用首帧可见蓝罐像素作固定区域。在真值已经抬罐、原位及其外扩一像素都露出背景的时刻，把预测相对真值的 RGB 误差投影到“首帧减真值”向量上。原样保留的系数为 1，准确复现真值为 0。`post_lift` 覆盖第一次抬起到结束，`lifting` 只看正在抬起的时刻。漏抬也会抬高该系数。`correct_lift` 和 `missed_lift` 是按事件预测划分的补充结果。

## 同解码器消融

沿用已有的 `work/fresh`，再执行以下命令。把四处输入输出的 fresh 统一改为 test 可复算旧基准，先独立生成 `work/test`。

~~~bash
python -B benchmark/run.py --split fresh --mode shuffle --out work/fresh-shuffle
python -B benchmark/run.py --split fresh --mode none --out work/fresh-none
python -B benchmark/controls.py --split fresh --matched work/fresh --shuffle work/fresh-shuffle --none work/fresh-none --out work/fresh-actions
~~~

- `matched` 使用原始有序动作与冻结权重。
- `swapped` 在同起点内交换原动作与指定回撤的既有预测，重算距离方向和事件。失跟仍计零。这项是离线错配，无新增仿真。
- `shuffle` 使用固定的时间排列打乱 192 步。乱序控制没有相应仿真真值，仅用于顺序敏感性检查。
- `none` 使用同容量、单独训练的无动作编码器和时空 DiT。只给首帧和时间，在同一起点生成一次并复制为六支。两种模型共用 VAE 编码器与最终解码器。解码校准使用过有动作模型的训练潜变量，结果不能分离每一层的贡献。

可用 `--mode decoder` 评估细节解码器 53022，`--mode base_vae` 评估原始 VAE 解码器 53020。两者共用 53021 的动作条件视频主干。所有这些模式仅做推理。[已发布数值及局限](../results/README.md)。
