# 单线程中文长文推理

`tools/gsv_narrate.py` 支持 v2、v2Pro 和 v2ProPlus 的单音色长文朗读。一次启动处理整篇，单独的 G2P 子进程先写分段记录，退出后再加载推理模型。GPT 按批生成语义码，SoVITS 逐段解码，输出按原顺序写入一个 32 kHz 单声道 PCM16 WAV。音色仍由使用者的 S1、S2 权重和参考语音决定。

## 直接运行

准备一个 UTF-8 的 `book.txt` 和准确对应 `ref.wav` 的 `ref.txt`。输入每行可以是一段或多句。超过 96 字符的行默认先按句末标点、再按分句标点切分。分割会影响停顿和韵律。参考音频、提示词和正文分开传入。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 GSV_G2P_BACKEND=g2ps
python3 tools/gsv_narrate.py \
  --engine build-cpu/gsv_narrate --models models/voice \
  --bert-file models/bert-zh-3l.gguf \
  --ref-wav ref.wav --ref-text-file ref.txt \
  --input book.txt --output book.wav \
  --threads 1 --batch-size 6 --cpu-filters q8 --mixed-ffn
```

这条命令保留微调模型的完整解码网络，允许部分算子使用混合精度。默认不覆盖已存在的目标文件。需要重跑时换文件名，或指定 `--force`。在输出目录下的 `.tmp` 中暂存记录和音频，校验 WAV 长度、格式再发布。预留空间按生成秒数乘 64,000 字节计算，覆盖已有音频时还需要容纳旧文件。

| 用途 | 选项 |
|---|---|
| 同条件基线 | 保留线程、批次、BERT、音色和参考，移除 `--cpu-filters`、`--mixed-ffn`、`--decoder-tail` 并加 `--baseline` |
| 完整解码网络 | 使用上面的命令。若要降低频域滤波器的量化强度，试 `--cpu-filters mixed` 或 `bf16` |
| 完整解码网络加速实验 | 将末尾两个精度选项换成 `--cpu-filters q8-fast`。从 0017 起，此配置默认对支持的文本编码器卷积使用 FP32 Winograd。仍使用原音色的 S1、S2，无需再训练。请先留一组短句和长句做对照听测 |
| 共享尾段实验 | 在上面的命令末尾添加 `--decoder-tail models/gsv-tail-std10.gguf`（512 通道）或 `--decoder-tail models/gsv-tail-pro11.gguf`（768 通道） |
| 降低内存 | 先把 `--batch-size` 降到 4 或 2，再试缩短 `--max-chars`。保留相同参考，重新检查音频和内存峰值 |

不要把相同 seed 当作不同设置下语义码必然相同的保证。CLI 使用每段相同的初始 seed，默认 12345。对于疑似跳读、过早结束或到达生成上限的片段，默认允许最多两次额外采样。日志中的 `retry` 列出尝试，时间已计入 RTF。显式传 `--retries 0` 可关闭重试。没有逐字对齐保证。

## 权重和依赖

- 先按[构建文档](build.zh.md)准备中文前端、模型导出环境和 `vocab.txt`。词表目录用 `GSV_BERT_DIR` 指定，或放在项目的 `models/frontend/bert_tokenizer/` 下。
- `--models` 指向同一音色的 `gsv-ar-v2-q8.gguf`、`gsv-v2sovits.gguf`，以及通用的 `gsv-dhubert.gguf` 和 `resampy_kaiser_best.bin`。也支持原 HuBERT 文件 `gsv-hubert-f16.gguf`，占用会变化。三层中文 BERT 通过 `--bert-file` 指定，省略时使用音色目录里的 `gsv-bert-f16.gguf`。
- 微调权重只需转换格式。基准使用 S1 Q8 和 S2 F16 存储。导出及 Pro 系列参考声纹的准备方法见 [v2 支持说明](v2-support.md#怎么跑)。Pro 和 ProPlus 每条参考 WAV 都需要旁边的 `ref.wav.sv.f32`，更换音频后重新生成。可在另一台机器上生成，推理机不需要 PyTorch。
- 服务于整个模型族的共享尾段是可选实验。新音色加载时，用固定探针的原解码结果计算小型线性修正，不更新检查点，不需要录音数据集和逐模型训练。模型结构、通道数、文件和 CPU 后端需要匹配。
- 共享尾段要求探针 SNR 至少 30 dB，在第一段有足够信号的真实语音上再对照原解码器，取最多 128 帧。全带 SNR 低于 25 dB 或高通 SNR 低于 12 dB 时退回完整解码网络。检查 `shared decoder active` 或 `disabled` 日志。文件路径不存在时前端直接报错。探针只覆盖部分数据，仍要用自己的代表性文本听辨音色、齿音、静音底噪和漏读。

## 从源码构建 Linux x86-64 版本

从仓库根目录执行，使用独立且未打过补丁的 llama.cpp 检出。已打过部分补丁时从下一号开始。主机需要 CMake、Git、C++17 编译器和 OpenMP。实测主机有 AVX2、FMA、AVX-512、VNNI 和 BF16 指令支持。运行时会检查部分加速算子的能力，其他机器需要单独测速。编译资源需求与推理不同。

```bash
set -eu
git clone https://github.com/ggml-org/llama.cpp llama-cpu
git -C llama-cpu checkout f0c41e0168dfd4b5ef72b21d1a311b24cc7a894a
for patch in "$PWD"/patches/[0-9][0-9][0-9][0-9]-*.patch
do
    git -C llama-cpu apply --check "$patch"
    git -C llama-cpu apply "$patch"
done
cmake -S llama-cpu -B llama-cpu/build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=OFF -DGGML_BLAS=OFF -DGGML_OPENMP=ON \
  -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build llama-cpu/build --target ggml -j1
cpu_lib=$(find "$PWD/llama-cpu/build" -name libggml-cpu.so -print -quit)
test -n "$cpu_lib"
cmake -S . -B build-cpu -DCMAKE_BUILD_TYPE=Release -DGSV_BUILD_TESTS=ON \
  -DGSV_LLAMA_DIR="$PWD/llama-cpu" -DGSV_GGML_LIB_DIR="$(dirname "$cpu_lib")"
cmake --build build-cpu --target gsv_narrate -j1
```

检查选中的目录是否同时包含 `libggml.so`、`libggml-base.so` 和 `libggml-cpu.so`。测试时一并构建测试目标，运行 `ctest --test-dir build-cpu --output-on-failure`。

## 计时和内存

RTF 按从准备文本到完整 WAV 发布的墙钟耗时除以实际生成的音频秒数。记录日志中的 `segments`、`audio`、`elapsed`、`RTF` 和 `retry`。同一物理核上的两个 SMT 线程与单线程要分开报告。短句在线计时和整篇冷启动计时也要分开。

在带用户级 systemd 和内存控制器的主机上，可以给上面的命令加以下前缀。按当前进程可用的 CPU 列表选择核号，按实际环境设置 Python 和前端依赖路径。

```bash
systemd-run --user --pipe --quiet --wait --working-directory="$PWD" \
  -p MemoryMax=900M -p MemorySwapMax=0 \
  /usr/bin/time -f 'RSS_KiB=%M elapsed=%e' taskset -c 0 \
  env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 GSV_G2P_BACKEND=g2ps \
  python3 tools/gsv_narrate.py "$@"
```

`MemoryMax` 限制整个任务组，包含页缓存。RSS 是进程驻留内存，两个数字不可混用。1 GiB 整机还要给内核和常驻服务留空间。使用同一批输入、同一组参考和同一版本采样器比较，并同时报告音频时长，避免把少读或语速改变算成加速。

## 首尔万字实测

2026 年 12 月 28 日，在 AMD EPYC 9754 VPS 上固定到 CPU 0，单逻辑核、单线程、批量 6、种子 12345。宿主提供 2 GiB 内存。每次启动独立进程，按表中的 cgroup 上限约束整个任务，交换上限设为零。所有行都成功生成 154 段、10,172 个汉字，没有 OOM 或交换。文本以普通话叙事为主。以下是单次整篇结果，机器负载、音色、语速及文本切分都会影响耗时。

两套微调模型均来自用户指定的 GPT-SoVITS 模型合集，分别搭配自己的 S1、S2、参考音频和提示词。基线和加速版共用中文前端、三层 BERT、蒸馏 HuBERT、S1 Q8、S2 F16 和采样器。基线使用 `--baseline`，完整解码使用上面的混合精度命令，共享尾段另加 `--decoder-tail`。加速倍数按同音色的基线 RTF 除以实际 RTF 计算。生成时长另列。

| 音色 | 解码配置 | 耗时（秒） | 音频（秒） | RTF | 加速倍数 | 进程峰值 RSS（MiB） | 任务上限（MiB） |
|---|---|---:|---:|---:|---:|---:|---:|
| 西施 v2 | 基线 | 1969.11 | 2281.28 | 0.86316 | 1.00 | 685 | 900 |
| 西施 v2 | 完整解码 q8，0009 | 544.01 | 2266.92 | 0.23998 | 3.60 | 570 | 768 |
| 西施 v2 | 完整解码 q8-fast，0015 和 GPT 预取 | 476.67 | 2266.92 | 0.21027 | 4.10 | 531 | 768 |
| 西施 v2 | 完整解码 q8-fast，0016，混合精度 FFN | 467.23 | 2266.92 | 0.20611 | 4.19 | 531 | 768 |
| 西施 v2 | 共享 std10 | 495.62 | 2266.92 | 0.21863 | 3.95 | 644 | 900 |
| 三月七 v2ProPlus | 基线 | 3051.91 | 2044.08 | 1.49305 | 1.00 | 720 | 900 |
| 三月七 v2ProPlus | 完整解码 q8，0009 | 714.64 | 2037.84 | 0.35069 | 4.26 | 728 | 800 |
| 三月七 v2ProPlus | 完整解码 q8，0010 | 680.88 | 2037.84 | 0.33412 | 4.47 | 697 | 800 |
| 三月七 v2ProPlus | 完整解码 q8-fast，0012 | 618.23 | 2037.84 | 0.30338 | 4.92 | 726 | 800 |
| 三月七 v2ProPlus | 完整解码 q8-fast，0014 | 612.45 | 2037.84 | 0.30054 | 4.97 | 623 | 768 |
| 三月七 v2ProPlus | 完整解码 q8-fast，0015 和 GPT 预取 | 605.68 | 2037.84 | 0.29722 | 5.02 | 617 | 768 |
| 三月七 v2ProPlus | 完整解码 q8-fast，0016，混合精度 FFN | 596.80 | 2037.84 | 0.29286 | 5.10 | 617 | 768 |
| 三月七 v2ProPlus | 共享 pro11 | 588.81 | 2037.84 | 0.28894 | 5.17 | 711 | 768 |

表中编号是当次构建最后应用的补丁。基线和西施共享尾段用到 0008，西施完整解码和三月七共享尾段用到 0009。0009 组还包含跳过 GPT 预填充的左侧补齐、预取 KV 缓存和提取参考特征后释放参考编码器。任务内存还包括可回收页缓存。部署时要为系统和其他常驻进程预留空间。

0010 让较宽的残差卷积在层间保留相同布局。0011 和 0012 的 `q8-fast` 扩大了混合精度的使用范围，涉及上采样、Winograd 卷积和窄通道残差层。0013 只保存可分块滤波器的变换结果，在遇到短输入等需要回退的情况时再读原权重。0014 让部分三点卷积也使用分块布局。0015 将相位交织和多分支相加并入分块处理。GPT 在计算当前注意力头时预取下一个头的 KV 数据。

三月七使用 0015 和 GPT 预取时，前端耗时 4.93 秒，BERT 16.03 秒，GPT 125.77 秒，SoVITS 457.21 秒，其余为加载、参考准备和写出等开销。对整篇 WAV 和 154 个分段分别校验 SHA-256，0009 与 0010 相同，0012、0014 与 0015 加预取相同。两组之间不能据此推断相同。基线和加速版可以生成不同的语义码。早期双线程短句的 0.751 只覆盖在线计算，见[短句测试](perf-seoul-v2.md)。

0016 合并多行量化，调整窄通道打包和 384 通道卷积的分块方式，并扩大 GPT 注意力的预取范围。两种音色的整篇 WAV 和各自 154 个分段均与 0015 加预取的对应版本哈希相同。西施的 GPT 和 SoVITS 分别用时 142.43 秒、301.93 秒，三月七分别为 122.54 秒、451.43 秒。

0017 增加 FP32 文本编码器前馈层（FFN）卷积，直接读取半精度权重，再用 FP32 做变换和累加。仅在 CPU 指令集、卷积形状和长度受支持时启用。显式传 `--mixed-ffn` 仍可使用先前的混合精度路径。

### 整篇质量对照

把每段输出单独转为 16 kHz，再用 SenseVoice 和 Paraformer 独立转写。下表均为加速版减相应基线。前两列是无调拼音编辑率变化，单位为百分点，负值表示识别错误减少。声纹列是与该音色参考录音的余弦相似度变化，DNSMOS 是总分变化，后三列均为每段等权平均。方法和局限见[中文语音质量评测](quality-seoul-v2.md)。

| 音色与配置 | SenseVoice | Paraformer | CAMPPlus | ERes2NetV2 | DNSMOS |
|---|---:|---:|---:|---:|---:|
| 西施完整解码 q8 | 0.000 | −0.039 | −0.00129 | +0.00052 | +0.00146 |
| 西施完整解码 q8-fast | −0.049 | 0.000 | −0.00170 | +0.00047 | −0.00009 |
| 西施共享 std10 | +0.029 | −0.059 | −0.00450 | +0.00120 | −0.00601 |
| 三月七完整解码 q8 | −0.098 | −0.177 | −0.00022 | −0.00127 | −0.01140 |
| 三月七完整解码 q8-fast | −0.039 | −0.197 | −0.00168 | −0.00155 | −0.01106 |
| 三月七共享 pro11 | −0.020 | −0.108 | −0.00268 | −0.00014 | −0.00944 |

西施的基线、`q8` 和 `q8-fast` 在第 120 段都触发了一次重试，耗时已计入总时间。西施 `q8-fast` 整篇与基线对照，CAMPPlus 变化的 95% 区间为 −0.00358 至 +0.00015，ERes2NetV2 为 −0.00142 至 +0.00241，DNSMOS 为 −0.02173 至 +0.02187。

三月七完整解码 `q8-fast` 相对基线的 CAMPPlus 变化 95% 区间为 −0.00317 至 −0.00015，ERes2NetV2 为 −0.00333 至 +0.00022，DNSMOS 为 −0.02197 至 +0.00020。固定同一批输出比较 `q8-fast` 和 `q8`，154 段时长相同，CAMPPlus 变化为 −0.00147，DNSMOS 为 +0.00034。声纹指标有小幅下降，主观可闻性需要独立盲听。此前对三层 BERT 的投票只覆盖 BERT 对照。

对每个音色按段做 5,000 次配对重采样。西施完整解码的两套声纹、两套拼音编辑率及 DNSMOS 的 95% 区间都包含零。进一步固定西施的语义序列，仅改变尾段，CAMPPlus 变化为 −0.00321（−0.00354 至 −0.00289），ERes2NetV2 为 +0.00068（+0.00007 至 +0.00125），DNSMOS 为 −0.00748（−0.01221 至 −0.00278）。两个声纹模型的判断方向不同。自动分数不能代替盲听，尤其难以判断声调、语气和个别错读。优先保留完整解码，试用共享尾段时要用本人的音色和文本核听。

### 固定语义码的多音色对照

将每段保存的 GPT 语义码和同一组音素分别送入原始 SoVITS 和加速版，检查语义码哈希与解码长度。丹恒、三月七、景元、花火各 16 段，Angela、Chang_E、西施各 8 段。共 88 对、6,081 个汉字、每版 1,324.56 秒，重复使用 16 段中文文本。这一组用来隔离语音解码的影响，不能推断 GPT 采样和未测音色的表现。

| 解码配置 | SenseVoice | Paraformer | CAMPPlus | ERes2NetV2 | DNSMOS | 波形 SNR 中位数 |
|---|---:|---:|---:|---:|---:|---:|
| 0015 完整解码 q8-fast，混合精度 FFN | 0.000 | −0.016 | +0.00014 | +0.00012 | +0.00068 | 28.0 dB |
| 0016 完整解码 q8-fast，FP32 直接卷积 FFN | +0.115 | −0.066 | −0.00006 | +0.00021 | +0.00099 | 30.09 dB |

按文本分组和按音色分组分别重采样 5,000 次。0015 混合精度 FFN 的五个指标变化区间均覆盖零。改用 0016 的 FP32 直接卷积后，88 对中有 85 对波形 SNR 提高，最低值为 23.11 dB。花火有两段在只切换 FFN 精度的单独对照中从 19.68 和 18.06 dB 提高至 28.70 和 26.47 dB。

0016 的 SenseVoice 无调拼音编辑次数比基线多 7 次，按音色重采样的 95% 区间为 +0.033 至 +0.165 个百分点。Paraformer 少 4 次，两者的判断方向不同。音色和文本数量有限，SNR 仅衡量波形差异，仍需盲听核实。
