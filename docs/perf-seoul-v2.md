# GPT-SoVITS v2 单物理核实测

整篇朗读的计时、CPU 构建和复测命令见[单线程中文长文推理](narrate-v2-cpu.md)。下文的 0.751 只覆盖双线程短句的在线计算。

> **参考音频校正**　后续波形回识别发现，旧 fixture 的 103 个参考码与提示文字不匹配。
> 下文使用该夹具的 CPU 结果可用于同输入性能回归和逐位对拍。旧的语义序列一致率
> 受到参考文字续读的影响，不能据此推断正常使用中的音质和泛化。质量对比改为在
> `quality_probe` 中调用 `prep_reference`，从完整 WAV 同步提取语义码和音色。
> 详见[中文语音质量评测](quality-seoul-v2.md)。

首尔 EPYC 9754 虚拟机有一个物理核、两个 SMT 线程，系统可见内存 1935 MiB。
使用原有 v2 Q8 GPT、FP32 Decoder 和蒸馏 HuBERT。完整参考测试使用已盲听的三层中文 BERT，旧夹具对照使用教师 BERT。
RTF 为计算耗时除以音频时长，低于 1 表示整段生成快于播放。

## 0005 单核对照

2026 年 12 月 28 日，在首尔 VPS 比较应用到 0004 的库和 0005 加末位投影优化。
每次运行限制进程组内存为 900 MiB，禁用交换。单线程绑定逻辑 CPU 0，双线程绑定
同一物理核上的逻辑 CPU 0、1。采用下节的完整参考、三层 BERT、三个目标句和固定种子。
每种组合测三次，新旧版本按 AB、BA、AB 顺序交错。表中各列独立取中位数。
RTF 包含目标 BERT、GPT 和 SoVITS，不计 G2P、参考准备、加载和 HTTP。

| 线程 | 音频 | GPT ms 前 → 后 | SoVITS ms 前 → 后 | RTF 前 → 后 | 新版 RTF 范围 |
|---:|---:|---:|---:|---:|---:|
| 2 | 1.80 s | 1246.9 → 782.6 | 989.6 → 958.1 | 1.250 → 0.974 | 0.971–0.977 |
| 2 | 3.20 s | 1574.0 → 988.3 | 1829.7 → 1761.3 | 1.068 → 0.864 | 0.860–0.869 |
| 2 | 8.16 s | 2819.6 → 1907.4 | 4341.7 → 4181.5 | 0.882 → 0.751 | 0.748–0.765 |
| 1 | 1.80 s | 1311.4 → 895.3 | 1057.4 → 1005.9 | 1.324 → 1.066 | 1.038–1.067 |
| 1 | 3.20 s | 1632.6 → 1090.8 | 1960.0 → 1843.3 | 1.129 → 0.921 | 0.920–0.944 |
| 1 | 8.16 s | 2938.9 → 2311.1 | 4671.6 → 4353.8 | 0.938 → 0.822 | 0.798–0.824 |

双线程短句的 GPT 预填充计算从 902.4 ms 降至 534.0 ms。双线程长句中
SoVITS 占总时间约 68%。单线程短句仍超出实时预算，双线程短句仅余约 46 ms。
36 次进程的峰值 RSS 最大为 582996 KiB。宿主机仍有 1935 MiB 可见内存。

18 组同线程前后对照均逐字节比较了 `GSV_AR_PROB_DUMP` 的每步采样概率和
`ours_engine_wav.f32` 的整段波形。不要混用不同线程数的基准文件，
长上下文的注意力可能随线程数改变归约方式。另用两线程 `quality_probe` 复跑已盲听的
三层学生录音，取主参考第 1–25、36、48、60、72、84、96、108 句（seed 12345），
前四句再用 seed 19 和 387。40 条共 3570 个语义码、142.8 秒音频，
语义码和 PCM16 均与原录音逐字节相同。该组仅用于校验输出，未计入测速。

```bash
# 在已准备好测试输入的独立工作目录中运行。单线程时改用 -c 0 和 --threads 1。
systemd-run --user --pipe --quiet --wait --working-directory="$PWD" \
  -p MemoryMax=900M -p MemorySwapMax=0 -p Nice=10 \
  /usr/bin/taskset -c 0,1 /usr/bin/env GSV_EXACT_GEMM=1 GSV_BERT_MMAP=1 \
  GSV_TIME_CONV=1 GSV_VNNI=1 GSV_AR_PROFILE=1 GSV_AR_PROB_DUMP="$PWD/new.probs" \
  ./build-seoul/probe_v2sovits models/gsv-v2sovits.gguf "$fixture" \
  --models models --threads 2 --bench 1 --ar-bench 1 \
  --ref-wav "$reference_wav" --bert-file "$PWD/epoch3.gguf" --seed 12345
```

## 完整参考音频与三层学生测速

2026 年 12 月 28 日，选取质量评测中主参考的第 1、12、17 句，使用三层初版
`epoch3.gguf`、两个 SMT 线程及 seed 12345。每次从 8.28 秒的参考 WAV
重新提取 221 个参考码。各句独立跑三次，各列取中位数，9 次波形均通过
质量评测中对应 PCM16 的半个量化单位误差检查。RTF 包含目标 BERT、GPT 和
SoVITS，不计参考准备、G2P、HTTP 和模型加载。

| 输出时长 | 目标 BERT ms | GPT ms | SoVITS ms | RTF |
|---|---:|---:|---:|---:|
| 1.80 秒 | 12.8 | 1243.3 | 988.6 | 1.246 |
| 3.20 秒 | 15.3 | 1553.1 | 1830.5 | 1.062 |
| 8.16 秒 | 33.8 | 2807.6 | 4363.9 | 0.882 |

这三句中目标 BERT 耗时占比均低于 0.6%。最短句耗时最多的是 GPT，
最长句耗时最多的是 SoVITS。

## 旧夹具的引擎对照

固定 40 个 BERT 输入 token，74 个目标音素，seed 12345，输出 9.56 秒。
每种配置独立运行三次，表内各列分别取中位数。进程内存上限 900 MiB，禁用进程交换。
计算了目标文本 BERT，参考特征已准备好，未计入 G2P、HTTP 和模型加载。

| 配置 | 目标 BERT ms | GPT ms | SoVITS ms | RTF |
|---|---:|---:|---:|---:|
| 对照组，2 线程 | 625.6 | 2915.5 | 6802.2 | 1.082 |
| FP32 卷积优化，2 线程 | 629.1 | 2876.5 | 5257.6 | 0.917 |
| 再加矩阵乘优化，2 线程 | 431.4 | 2636.2 | 5244.6 | 0.869 |
| 同上，绑定一个逻辑 CPU，1 线程 | 490.3 | 2737.5 | 5655.0 | 0.928 |

对照组与实验组都使用权重映射与按需写入 KV。用 seed 19、387、12345
分别检查 GPT 概率转储和引擎输出的 FP32 波形，优化前后逐字节一致。
直接打开全局 llamafile 会改变浮点规约顺序，实测相同 seed 的时长也会变化。
因此启用下面的专用分派，保留原有浮点累加顺序。

## 0005 HTTP 对照

将 `gsv_server`、独立中文 G2P 进程和本机请求客户端放进同一 900 MiB cgroup，
禁用交换，绑定两个 SMT 线程。两版都使用三层 BERT、同一份 8.28 秒参考音频、
`cut0` 和 seed 12345。每轮新建服务和 G2P 进程，在健康检查后开始计时。
首次请求包含参考处理和首次使用的开销，不含服务启动到健康检查的时间。
每轮依次发五个请求。重复短句命中文本特征缓存，仍执行 GPT 和 SoVITS。

三轮按 AB、BA、AB 交错，以下为耗时中位数，RTF 按 WAV 头的实际音频时长计算。

| 请求 | 音频 | 0004 耗时 | 0005 耗时 | 0005 RTF |
|---|---:|---:|---:|---:|
| 首次短句 | 2.24 s | 4.272 s | 3.625 s | 1.618 |
| 新句 | 4.56 s | 4.440 s | 3.738 s | 0.820 |
| 与参考文本相同 | 8.40 s | 7.479 s | 6.416 s | 0.764 |
| 重复首句 | 2.24 s | 2.699 s | 2.178 s | 0.972 |
| 新长句 | 8.76 s | 7.807 s | 6.699 s | 0.765 |

15 对 HTTP 响应的完整 WAV 逐字节相同。首个短句仍慢于播放。新句的三次耗时
为 3.738、3.738、4.460 秒，压力下的余量随请求波动。六次服务运行均未发生
OOM，交换峰值为零，部分运行触及 900 MiB 限额并出现内存回收。

## 旧版 HTTP 对照

将独立的中文 G2P 进程、服务端和测试客户端放进同一 960 MiB cgroup，禁用交换。
使用两个 SMT 线程、8.28 秒参考音频、固定 seed 和 cut0，按返回 WAV 头计算时长。
以下为一轮顺序请求，两组的五个 WAV 均逐字节一致。

| 请求 | 音频秒数 | 原耗时秒 | 优化耗时秒 | 优化 RTF |
|---|---:|---:|---:|---:|
| 首次短句，包含预热和参考处理 | 2.24 | 6.362 | 5.061 | 2.259 |
| 新短句 | 3.92 | 5.486 | 4.494 | 1.146 |
| 与参考文本相同，命中文本特征缓存 | 8.12 | 9.139 | 7.376 | 0.908 |
| 重复首句 | 2.24 | 3.427 | 2.701 | 1.206 |
| 新长句 | 9.08 | 10.814 | 9.252 | 1.019 |

内存峰值触及限制，未发生 OOM。宿主的文件缓存和系统开销会影响结果。
这些数字不能保证整台 1 GiB 虚拟机上所有新请求都实时。短句仍受到 GPT 预填充成本影响。

## 编译与复测

按 [构建文档](build.zh.md) 准备独立的 llama.cpp 检出，基线为 f0c41e016。
已应用 0001 时从 0002 开始。以下命令使用 Linux x86-64 和 GCC。

```bash
git -C llama.cpp apply ../patches/0001-ggml-audio-patch-port-on-llamacpp.patch
git -C llama.cpp apply ../patches/0002-ggml-conv-direct-1d-vectorised-epilogue.patch
git -C llama.cpp apply ../patches/0003-cpu-fp32-time-conv.patch
git -C llama.cpp apply ../patches/0004-cpu-prefill-f16.patch
git -C llama.cpp apply ../patches/0005-cpu-vnni-ar-time-conv.patch
cmake -S llama.cpp -B llama.cpp/build-seoul -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_AVX512=OFF -DGGML_LLAMAFILE=ON
cmake --build llama.cpp/build-seoul --target ggml -j2
cmake -S . -B build-seoul -DCMAKE_BUILD_TYPE=Release \
  -DGSV_GGML_LIB_DIR="$PWD/llama.cpp/build-seoul/bin"
cmake --build build-seoul --target probe_v2sovits gsv_server test_conv_direct_act test_ar_cpu_exact -j2
export GSV_VERSION=v2 GSV_BERT_MMAP=1 GSV_TIME_CONV=1 GSV_EXACT_GEMM=1 GSV_VNNI=1
build-seoul/test_ar_cpu_exact
build-seoul/test_conv_direct_act --cpu
build-seoul/gsv_server --models models --device cpu --threads 2 --host 127.0.0.1
```

- `GSV_TIME_CONV=1` 在 AVX-512F CPU 上按时间轴计算 FP32 卷积。0005 把每块的
  32 个采样点、8 个输出通道调整为 96 个采样点、4 个输出通道，也覆盖 16 和 32 通道。
  输出通道数不整除 16、时间尾块和 tanh 保留原路径。
- `GSV_VNNI=1` 开启 GPT 快速路径。AVX2 编译的 llamafile 在支持 AVX-512F、DQ、BW、
  VL 和 VNNI 的 CPU 上对动态量化的 Q8 输入进行分派。预填充把八列激活打成四对，
  逐 token 解码预计算激活修正量并连续读取权重。两条路径都保留八路部分和与原规约顺序。
  该开关也启用 AVX2 注意力、KV 复制和 ReLU 优化。单条 CPU Q8 请求的最后一层保留
  全部位置的 K/V，在注意力之后只对最后一个位置做投影和前馈计算。
  关闭该开关即可退回原 GPT 路径。重现 0004 的卷积表现还需使用 0004 版本的库。
- `GSV_EXACT_GEMM=1` 让 Q8 预填充使用 llamafile，满足形状要求的 FP16 乘法
  在 AVX-512F/DQ 上按 AVX2 顺序累加，其余浮点运算回退。若要恢复原基线，
  使用原来关闭 GGML_LLAMAFILE 的库。
- `GSV_BERT_MMAP=1` 在 Linux CPU 上只读映射 GGUF，前向后释放映射页。
  进程运行时保持权重文件不变。换页或慢盘可能拖慢新文本的推理。
- 服务端在模型目录读取 `gsv-bert-f16.gguf`。复测时在独立模型目录用这个名称软链接
  已验收的 `epoch3.gguf`，保留原模型目录。探针的 `--bert-file` 接受 GGUF 绝对路径。将 G2P 结果中的
  `bert_ids` 和 `word2ph` 按小端 int32 存入 fixture 的 `bert_ids.i32`、
  `word2ph.i32`，参考文本的两份文件加 `prompt_` 前缀。核对 phones 一致后查看
  `[ONLINE]`。不传此参数时沿用预计算特征。

## 中文 BERT 蒸馏

T4 上以 hfl/chinese-roberta-wwm-ext-large 的第 22 层为目标，初始化自 hfl/rbt3，
使用三层 768 维编码器和 1024 维输出投影。CLUE 的 AFQMC 和 TNEWS 文本去重，
排除验证集原文后有 116417 条，取 115200 条训练三轮。批大小 32，最大长度 64。

```bash
GSV_EPOCHS=3 GSV_STEPS=3600 python tools/distill_bert.py
python tools/export_gguf/convert_bert.py --student student --spec attn=f16,ffn=f16 \
  --out gsv-bert-rbt3.gguf
```

使用空的输出目录，脚本会覆盖当前目录的 student 检查点。训练依赖见脚本头部，导出另需 gguf。
10800 步后，固定 256 条验证文本的有效 token 平均余弦为 0.916081，MSE 为 0.156677。
导出的 GGUF 为 105.5 MiB。在四条中文样本上，C++ 与同一学生的 PyTorch 特征余弦均超过 0.9999999。
学生与教师产生的语义序列和音频仍有差别。保留原教师作为默认模型，学生只用于对比实验。

### 按 GPT 的预测分布续训

在同一台首尔机器上，用教师生成 65 条训练轨迹。第 0 条同时提供固定参考，
另 64 条取自 CLUE 训练文本。最后 8 条只用于选检查点。用 T4 续训 14 轮，
每轮 57 步。冻结从 v2 Q8 GGUF 解量化的 GPT，以相同前缀下的下一步分布 KL
和投影前后的特征误差为损失。开发集平均 KL 从 0.017690 降到 0.005581。
其中参考侧投影相对 MSE 从 0.1803 降到 0.0145，目标侧从 0.1052 升到 0.1076。
这个训练指标使用 PyTorch 和教师前缀，实际生成另在 CPU 端验收。

### 固定文本的输出层校准

用首尔 CPU 上算出的三层学生隐状态和教师特征做配对，固定偏置，使用 QR 分解拟合
满足训练对的最小范数权重增量。校准只需要 BERT 输入，不读取语义答案。
F32 输出层在初版学生上只让 4 句中的 1 句完全一致。改用 F64 权重和双精度累加，
最后一次舍入到 F32。此路径仅适用于 CPU，普通 F16/F32 模型保留原路径。
样本数按去除 CLS 和 SEP 后的上下文 token 计，最多 768 个，要求隐状态线性无关。
换 CPU、内核或权重后需重新验证。校准集外没有一致性保证。

验收用固定参考，参考和目标均由被测 BERT 计算。GPT 使用原始采样器，
top_k 15、top_p 1、温度 1、重复惩罚 1.35，逐步自由生成至 EOS。
每句单独重置 seed，不传 oracle。下表为 seed 12345，前缀计数在首次分叉处停止，
分母为教师生成的 token 总数，含 EOS，不含参考码。

| 模型 | 校准文本整句一致 | 12 句未见目标整句一致 | 未见目标相同前缀 |
|---|---:|---:|---:|
| 三轮初版 | 0/4 | 0/12 | 13/1783 |
| 仅 GPT 续训 | 0/4 | 0/12 | 193/1783 |
| 续训加 4 句校准 | 4/4 | 0/12 | 278/1783 |

加入 seed 19 和 387 后，4 句校准文本共 12/12 次通过，2479 个 token 全部一致。
未见目标从初版的 0/36 次整句一致提高到 1/36，相同前缀从 329/5476 提高到
1445/5476。初版学生加同样的双精度校准也能
通过 12/12 次固定文本测试。另一次把校准范围扩大到 36 句，共 532 个上下文 token，
在 seed 12345 下这些句子 36/36 通过，5357 个语义 token 全部一致。
扩大校准范围的实验没有使用上述 12 句未见目标。

在前述 9.56 秒样例上重新交错测试各三次。教师与四句校准学生的目标 BERT 耗时中位数
分别为 438.3 和 40.6 ms，在线计算 RTF 中位数分别为 0.876 和 0.826。
每次 GPT 概率转储与最终 FP32 波形都和原对照文件逐字节相同。

### 复现步骤

准备三个 JSON 文件。每个文件含参考语义数组 `codes` 和文本数组 `rows`。
每行存同一 G2P 返回的 `bert_ids`、`word2ph`、`phones`。首行是参考文本，
也参与目标测试。训练集、校准集、测试集使用相同参考。校准文件只放指定文本，
验收文件另加未见文本。探针要求输出目录尚不存在。使用上文 CPU 环境变量。

```bash
cmake --build build-seoul --target semantic_probe
probe=build-seoul/semantic_probe
ar=models/gsv-ar-v2-q8.gguf
teacher=models/gsv-bert-f16.gguf
"$probe" "$ar" "$teacher" train.json trainref 12345

# 在 CUDA 机器上用上节的 student 检查点和训练轨迹续训
python tools/distill_semantic.py student "$ar" train.json semstudent --tokens trainref
python tools/export_gguf/convert_bert.py --student semstudent --spec attn=f16,ffn=f16 \
  --out semstudent.gguf

# 在部署 CPU 上校准并检查实际部署精度
"$probe" --features semstudent.gguf "$teacher" cal.json pairs
python tools/calibrate_bert.py semstudent.gguf pairs calibrated.gguf
"$probe" --features semstudent.gguf calibrated.gguf cal.json check
cmp pairs/teacher.f32 check/teacher.f32

# 先用 cal.json 验证固定文本，再用 cases.json 检查泛化。遇到任意分叉比较器返回 1
"$probe" "$ar" "$teacher" cases.json reference 12345
"$probe" "$ar" calibrated.gguf cases.json actual 12345
python tests/compare_semantics.py reference actual
```

### 跨文本泛化实验

固定参考对结果影响很大。对三轮初版只校准参考文本，旧的 12 句未见目标在
三个 seed 下相同前缀就从 329/5476 增加到 1014/5476，整句仍为 0/36。
因此下列实验保持参考和另三句校准文本不变。旧的 12 句用于模型选择，
另留 24 个新目标作盲测，短、中、长各八句。每个目标都用 seed 12345、19、387
各自由生成一次，统计时排除参考行。三个 seed 共享相同文本。

从三轮初版出发，把 OCNLI、CMNLI 加入 AFQMC 和 TNEWS。使用 96000 条输入，
增加 GPT 输入投影的相对均方误差损失。T4 上续训 6000 步，固定 256 条开发
样本的投影相对误差从 0.26462 降到 0.20420。旧 12 句的实际生成相同前缀
为 1248/5476，整句一致 0/36。前端特征误差和实际生成需要分开评估。

从扩充训练后的同一检查点出发，分别运行以下实验。

- 固定参考的 GPT 训练使用 96 条目标轨迹，另留最后 16 条验证。训练时对
  两侧 GPT 都传入教师的参考特征，消除重复学习同一句参考的影响。
  验收时用同一校准学生计算参考和目标，沿用实际 CPU 采样。
- 前端标点适配把语料中的逗号、句号、问号、感叹号转换为前端的
  BERT ID 117、119、136、106。更新四行词嵌入、LayerNorm 参数和偏置。
  两种实验都没有增加推理层数。

```bash
GSV_EPOCHS=2 GSV_STEPS=3000 python tools/distill_bert.py \
  --resume student --ar "$ar" --out broad
python tools/distill_semantic.py broad "$ar" mixed.json mixed \
  --fixed-reference --dev-size 16 --epochs 10
python tools/distill_punctuation.py broad "$ar" norm
```

`mixed.json` 使用训练 JSON 格式，每条目标行另含教师生成的 `tokens` 数组，
包括 EOS。也可用 `--tokens` 传入对应的探针输出目录。两个检查点分别使用
上面的 F16 导出和 CPU 校准步骤。扩充训练与标点适配的输出目录包含
`train_ids.sha256`，可用 `hashlib.sha256(json.dumps(bert_ids).encode()).hexdigest()`
核对测试行是否和本轮训练输入完全重复。

旧目标上的选型以整句一致次数优先，相同时比较共同前缀总长度。固定参考训练
在 16 条开发轨迹上的 KL 从 0.006240 降至 0.005793，选第 8 轮。标点适配
训练 28800 条，另取 256 条开发样本，投影误差从 0.18939 降至 0.18292。
下列两组只用于选型，盲测前选定固定参考训练的检查点。

| 旧目标，12 句 × 3 个 seed | 完全一致 | 相同前缀 |
|---|---:|---:|
| 上轮四句校准模型 | 1/36 | 1445/5476 |
| 扩充语料后固定参考训练 | 1/36 | 1318/5476 |
| 扩充语料后标点适配 | 0/36 | 1325/5476 |

盲测文件只放第 0 行参考和 24 个新目标。用下面的命令要求参考行匹配，
并且只统计其余目标，防止把已校准的参考句计为泛化成功。

```bash
python tests/compare_semantics.py blind-reference blind-actual --targets-only
```

24 个新目标的 BERT ID 序列和本轮 96000 条扩充语料、28800 条标点适配
语料及 GPT 训练轨迹均无完全相同项。每个模型跑完三个 seed 共 72 次，
按句逐次核对含 EOS 的完整输出。长度误差为生成 token 数与教师的绝对差的均值。

| 盲测 | 完全一致 | 相同前缀 | 前缀中位数 | 长度误差 |
|---|---:|---:|---:|---:|
| 上轮四句校准模型 | 0/72 | 2178/12109 (17.99%) | 26.5 | 9.64 |
| 固定参考训练，主候选 | 0/72 | 1980/12109 (16.35%) | 17 | 9.93 |
| 标点适配，对照 | 0/72 | 2007/12109 (16.57%) | 23 | 8.83 |

与上轮相比，主候选 17 次前缀变长，36 次持平，19 次变短。按文本汇总三个
seed 后，9 句变长，2 句持平，13 句变短。标点适配减小了平均长度偏差，
两种方法都未改善整句一致性。四句校准集上两个候选仍各通过 12/12。
此实验仅覆盖一段固定参考音频。要求新文本语义序列不变时继续使用原教师。
