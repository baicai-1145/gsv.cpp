# v2 / v2Pro / v2ProPlus 支持（VITS 解码链路）

中文长文、单线程参数、批量生成和共享解码尾段见[单线程中文长文推理](narrate-v2-cpu.md)。

`--version v2` 让 gsv.cpp 跑 GPT-SoVITS **v2 家族**的 S2 解码器。它不是 v5 的配置开关：
v2 家族用的是 **VITS**（enc_p → flow → dec 一步出波形），而 v5 是 cond(enc_p+bridge+wns1)
→ DiT/CFM → mel → vocoder。两者共用的只有 HuBERT / BERT / AR / ref_enc。

```
sem codes (25 Hz, 1024 码本)
  └─ quantizer.vq.decode + nearest ×2      → [768, 2Tc]       gsv_v2sovits::decode_codes
  └─ enc_p (ssl_proj, encoder_ssl×3, text_embedding,          gsv_encp（与 v5 逐层同构，直接复用）
           encoder_text×6, MRTE, encoder2×3, proj) → m_p, logs_p [192, T]
  z_p = m_p + ε·exp(logs_p)·noise_scale     （ε~N(0,1), noise_scale 默认 0.5）
  z   = flow(z_p, g=ge, reverse=True)       → [192, T]        gsv_v2sovits::flow_reverse
  wav = dec(z, g=ge)                        → [T·640] @32 kHz gsv_v2sovits::decode_wav
```

参考音频侧（与 v5 相同，`prep_reference`）：

```
16k + 0.3s 零尾 → HuBERT(教师 or 蒸馏) → ssl_proj(k=2,s=2) → VQ → prompt_codes[25 Hz]
32k + maxx    → spectrogram(2048/640) → [:, :704] → ref_enc → ge[512 或 1024]
Pro / ProPlus 另用 ERes2NetV2 声纹 [20480] → sv_emb → 与 ge 相加 → PReLU
（v2 不需要 DiT，所以不再算 mel2）
```

## 文件与职责

| 文件 | 内容 |
| --- | --- |
| `src/gsv_v2sovits.{h,cpp}` | 码本 + ×2、flow（4×ResidualCouplingLayer mean_only）、dec（HiFi-GAN 5 段上采样）；enc_p 复用 `gsv_encp`，ref_enc 复用 `gsv_refenc` |
| `src/gsv_engine.cpp` | `cfg.version` / `cfg.s2_file` / `GSV_VERSION`；`prep_reference` 与 `synthesize` 的 v2 分支；HuBERT 前端选择 |
| `src/gsv_engine.h` | `version()` / `sample_rate()` / `hubert_frontend()` |
| `tests/probe_v2sovits.cpp` | 分段对拍 + 端到端 benchmark |
| `tests/v2_dump_reference.py` | 从 torch（GPT-SoVITS-CPUFast）导出对拍 fixture |

## 权重与 GGUF 约定

`tools/export_gguf/export.py --kind v2sovits --ckpt s2G2333k.pth --out gsv-v2sovits.gguf --version v2`
可省略 `--version`，导出器从权重推断 `v2|v2pro|v2proplus` 并校验显式指定的版本。张量名沿用 checkpoint 的键名。

```
enc_p.*            TextEncoder（与 v5 同构，前缀一样）
ref_enc.*          MelStyleEncoder(704 → 512 或 1024)
ssl_proj.*         Conv1d(768, 768, k=2, stride=2)   ← v2 的 25 Hz 下采样
quantizer.vq.layers.0._codebook.embed   [1024, 768]
flow.flows.{0,2,4,6}.*                 ResidualCouplingLayer（奇数是 Flip，无参数）
dec.{conv_pre,ups.0..4,resblocks.0..14,conv_post,cond}.*
```

加载时做两件**必须**的变换（都在 `gsv_v2sovits.cpp`，形状驱动、失败即报错）：

1. **weight_norm 折叠**。GGUF 存的是 `weight_g` / `weight_v`（torch 布局，未重排）。
   `W = v · g/‖v‖₂`，范数沿 dim0 之外的轴：
   - `Conv1d` v:[OC,IC,K]、g:[OC] → 折叠成 ggml `[K,IC,OC]`
   - `ConvTranspose1d` v:[IC,OC,K]、g:[IC]（**dim0 = in**）→ 同上
   结果统一存 F32（`ggml_conv_direct_1d` 的 CPU 实现要求 F32 核）。约 26.5 M 参数 ≈ 106 MB。
2. **ConvTranspose1d → 相位主序子像素卷积**。推导见 `gsv_v2sovits.cpp` 文件头：
   每个相位 `r` 是输入的一个普通相关，`k = d·s + (r + pad)`，`d` 可能取 −1（用下一帧），
   所以按权重形状自动求 `[d_lo, d_hi]`、`M = d_hi−d_lo+1`、`P = d_hi`，
   将相同区间的连续相位分组，分别执行卷积并交织。CPU 低内存模式直接读取各组的有效前缀，
   避免裁切、拼接和重排的中间副本。

三种配置均为 32 kHz，上采样步长依次为 10、8、2、2、2。标准 v2 的上采样核长
为 16、16、8、2、2，ProPlus 首级核长为 20，初始通道数通常为 768。
带 `sv_emb.weight` 的模型需要 20480 维声纹。引擎在参考准备时将它与
1024 维参考特征合并，并为 enc_p 单独投影到 512 维。标准 v2 仅使用 ref_enc。

## 怎么跑

```bash
# 1) 导出（一次性）
python tools/export_gguf/export.py --kind v2sovits --ckpt s2G2333k.pth \
       --out models/gsv-v2sovits.gguf --version v2 --f16
python tools/export_gguf/export.py --kind ar --ckpt s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt \
       --out models/gsv-ar-v2-q8.gguf --q8          # 或 --f16 出 F16 档

# 2) 模型目录里需要：
#    gsv-v2sovits.gguf  gsv-ar-v2-q8.gguf  gsv-hubert-f16.gguf（或 gsv-dhubert.gguf）
#    gsv-bert-f16.gguf  resampy_kaiser_best.bin（tools/export_resampy_filter.py）

# 3) 仅 Pro 和 ProPlus 需要在参考音频旁生成 ref.wav.sv.f32
python tools/prepare_v2_speaker.py --eres2net-dir /path/to/GPT_SoVITS/eres2net \
       --checkpoint /path/to/pretrained_eres2netv2w24s4ep4.ckpt ref.wav

# 4) 先在独立进程启动 tools/text_sidecar.py，再启动服务
GSV_VERSION=v2 gsv_server --models models --device cpu
```

声纹提取需要 PyTorch、NumPy、SoundFile 和上游 ERes2NetV2 代码，在有充足内存的机器上
离线执行一次即可。更换参考音频时要重算，沿用同一参考的不同音色模型可共用。
上传参考时用 multipart 同时提交 `wav`、`sv`，也可以直接传服务器允许目录下的 WAV 路径。
原有 raw WAV 接口仍可供标准 v2 使用。

```bash
curl -fsS -o .tmp/upload.json -F wav=@ref.wav -F sv=@ref.wav.sv.f32 \
  'http://127.0.0.1:9880/reference?name=ref.wav'
```

把返回的 `path` 作为 `/tts` 请求中的 `ref_audio_path`。参考缓存键包含声纹内容。
下例展示 C++ 调用方式。

```cpp
gsv_engine_cfg c;
c.version   = "v2";                      // 或 "v2pro" / "v2proplus"；空 = 读 GSV_VERSION，再空 = v5
c.model_dir = "models";
c.s2_file   = "gsv-v2sovits.gguf";
c.hubert_frontend = "";                  // "" = 按 GGUF 的 general.architecture 自动识别
                                         //      "distilled" = 蒸馏 HuBERT, "hubert" = 教师
c.v2_noise_scale = 0.5f;
auto * eng = gsv_engine::load(c);
eng->prep_reference(ref_wav, prompt_codes, ge, mel2, mel2_T);   // mel2 留空
eng->ar_generate(phones, bert, prompt_phones, prompt_bert, prompt_codes, 2000, 4, seed, sem);
eng->synthesize(sem, phones, prompt_codes, prompt_phones, ge, mel2, mel2_T,
                0, 0.0f, seed, wav, /*speed=*/1.0);
```

`steps` / `cfg`（DiT 的采样步数与 CFG）在 v2 路径被忽略 —— v2 没有扩散过程，
唯一的随机性是 `noise_scale`。

### 模型需求

| 组件 | v5 | v2 |
| --- | --- | --- |
| AR | `gsv-ar-q8.gguf` | `gsv-ar-v2-q8.gguf`（同一套 `--kind ar`） |
| S2 | cond + DiT + vocoder 三个文件 | `gsv-v2sovits.gguf` 一个文件 |
| HuBERT | 教师 | 教师**或**蒸馏（`GSV_HUBERT_FRONTEND=distilled`） |
| BERT | 必需 | 必需（enc_p 的 text_embedding 输入） |
| ref_enc | 在 cond 文件里 | 在 v2sovits 文件里 |

单物理核部署、在线 BERT 测速和蒸馏模型验证见[首尔 v2 实测](perf-seoul-v2.md)。

## 对拍

`tests/probe_v2sovits.cpp` 逐段比较 torch 与本实现的中间张量（`tests/v2_dump_reference.py`
产出 fixture，同一份 ssl/spec704 两侧共用，因此比较与重采样实现无关）。

见下表（4 vCPU EPYC 7K62，单线程/4 线程 CPU，参考音频 4.2 s）。

用 `tests/v2_dump_reference.py` 生成的夹具包含 4.12 s、32 kHz 的参考音频，103 codes 对应 206 帧。
运行 `probe_v2sovits gsv-v2sovits.gguf .tmp/v2fix --threads 4`。

| 阶段 | 张量 | 元素数 | max_abs | rms_diff | 参考 rms | cos | 判定 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ssl_proj + VQ | codes[103] | 103 | — | — | — | match 103/103 (100.00%) | ✅ |
| ref_enc | ge[512] | 512 | 2.168e-04 | 6.759e-05 | 9.162e-01 | 1.000000 | ✅ |
| enc_p | m_p[192,206] | 39552 | 5.949e-04 | 6.817e-05 | 4.558e-01 | 1.000000 | ✅ |
| enc_p | logs_p[192,206] | 39552 | 1.292e-04 | 3.152e-05 | 4.668e-01 | 1.000000 | ✅ |
| flow | z[192,206] | 39552 | 1.402e-04 | 1.141e-05 | 1.239e+00 | 1.000000 | ✅ |
| dec（修正后在首尔复测） | wav[131840] | 131840 | 4.202e-06 | 1.766e-07 | 8.480e-02 | 1.000000 | ✅ |

单独核对解码器时可加 `--decoder-only`，输入为 `ge_ref.f32`、`z_ref.f32` 和 `wav_ref.f32`。
用 FP32 CPU 卷积对拍，末层 `conv_post` 之前的 LeakyReLU 负半轴斜率应为 0.01，
其余上采样和残差块使用 0.1。修正后，标准夹具的波形 SNR 从 32.88 提高到 113.63 dB，
另两套微调模型的解码器对照分别为 99.90 dB（v2）和 98.75 dB（ProPlus）。
这组数字只衡量固定潜变量下与 PyTorch 的一致程度。

同一设备上的分段耗时（4 线程，4.12 s 音频）：ssl_proj+VQ 6.0 ms、ref_enc 4.6 ms、
enc_p 96.3 ms、flow 45.6 ms、dec 862.1 ms。

## Benchmark

环境：4 vCPU EPYC 7K62 / 3.7 GB RAM，`--threads 4`，CPU 后端，无 GPU。
参考音频 8.00 s（`ref8s.wav`，16 kHz，由 3.84 s 参考音频拼接 + 0.2 s 间隔凑成 8 s），
输出 **7.96 s**（179 个语义 token，`--speed 0.9` 让 179 token 落在 8 s 附近），
`--bench 3 --ar-bench 3` 取平均（三次离散度 < 5%，第 1 次已不含冷启动开销）。

| 段 | q8 AR | f16 AR | 备注 |
| --- | --- | --- | --- |
| AR (T2S) | **2454 ms**（13.5–14.0 ms/token） | **2812 ms**（15.5–15.9 ms/token） | 同一 GPT，只差 AR 的量化档；q8 文件 89 MB，f16 151 MB |
| v2 SoVITS 合计 | 1778 ms | 1801–1861 ms | 与 AR 无关（解码侧同一份权重） |
| ├ enc_p | 155 ms | 155 ms | codes→m_p/logs_p（+speed 缩放） |
| ├ flow | 59 ms | 59 ms | 4×ResidualCouplingLayer(reverse) |
| └ dec | 1575 ms | 1575 ms | HiFi-GAN 5 级上采样，占 SoVITS 的 89% |
| **全链** | **4254 ms → RTF 0.534** | **4673 ms → RTF 0.587** | AR + SoVITS + 波形 |
| 仅合成侧 RTF | 0.223 | 0.226 | 不含 AR |

参考音频侧（`prep_reference`，8 s 输入）：教师 HuBERT 1589 ms，蒸馏 HuBERT 283 ms；两者都产出
214 个 prompt codes，v2 的 `ssl_proj → VQ` 链路都跑通。

结论：

- **SoVITS+解码器在 4 vCPU 上 RTF ≈ 0.22**（8 s 音频 1.78 s），瓶颈是 dec（1575 ms / 7.96 s 波形），
  enc_p+flow 只占 12%。dec 的耗时随帧数线性（4.12 s fixture 时 859 ms）。
- **AR 是整条链的主要成本**：q8 13.7 ms/token，比 f16 快约 15%（2454 vs 2812 ms）；
  但 f16 的译码更接近 torch（无 Q8_0 误差），需要的显存/内存也多 1.7 倍。
- 整链 RTF 0.53（q8 AR）。若要实时（RTF < 1）单路已经满足；多路并发时 dec 是扩展瓶颈。

## 已知差异

- **重采样**：torch 侧（GPT-SoVITS-CPUFast）用 PyAV/FFmpeg 重采样，本工程的 `prep_reference`
  用 resampy kaiser_best 的复刻（与上游 torch 一致）。只有参考音频的重采样这一步受影响，
  对拍时两侧共用同一份 ssl/spec704，所以不影响数值结论。
- **noise_scale 的随机数**：torch 用全局 RNG，本实现用 `gsv_rng(seed)`，逐位不可比；
  对拍时用 fixture 里的 `zp_ref.f32` 固定噪声，端到端听感用 seed 控制。
- **声纹条件**需要外部 ERes2NetV2 生成的 `.sv.f32`。实测涵盖标准 v2 和 ProPlus，普通 Pro 的真实模型覆盖仍不足。
- **GPU**：dec/flow 用 `ggml_conv_direct_1d_fused`（F32 核）+ 相位交织，CPU 走定制的
  direct 卷积；Vulkan 上依赖 `patches/` 里的 `conv_direct_1d.comp`。
