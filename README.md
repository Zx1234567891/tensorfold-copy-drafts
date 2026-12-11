# TensorFold Copy Drafts

双 NVIDIA DGX Spark 上的 DeepSeek V4.1 Flash 推理引擎，基于 Apache 2.0 许可的 TensorFold 和 BertholomusAI 的 TP2 分支。论文校样往往只改几处字，大段正文仍来自输入原稿。Copy Drafts 在当前请求中找到这些原文片段，提出后续 token，由目标模型一轮验证多个位置。[已修改的完整引擎包](engine/) · [解码器源码](engine/src/tensorfold/families/deepseek_v41/cuda/multi.py) · [上游与第三方归属](engine/NOTICE)

克隆后，在具备 Python 3.11+ 和 NumPy 1.26+ 的环境中，从仓库根目录一条命令验证 Copy Drafts。

```bash
python -B tests/test_copy_drafts.py engine
```

![复制原文候选后逐位置验证：目标模型在六月处选择七月，保留此前通过的前缀。词块仅示意，实际匹配基于 token ID。](assets/readme/verification.svg)

在一篇有七处勘误的中文稿上，双机 API 三次逐字校验通过。关闭思考、贪心解码时，完成时间中位数从 **10.71 秒降到 6.03 秒**，验证轮数从 **229 降到 82**。同一组短代码题和数学题两版耗时接近。原创长文的结果随请求而变。[测试条件与完整对照](docs/measurements.md)

## 我们改了什么

本项目基于 BertholomusAI 的 [TensorFold 双机 TP2 分支，固定提交 `8e0966e`](https://github.com/bertholomus/TensorFold/tree/8e0966e2b09250abe2f6d9cc51edc20630e6eb1a)。双机张量并行、RoCE 通信、DSpark 草稿模型、目标模型采样和前缀缓存来自该上游。我们的改动集中在 DeepSeek CUDA 后端。

- **双机运行基线**（`engine.py`、`multi.py`）。使用保留提示前缀的解码器，每次接纳一个活跃请求。内部计算行单独预留对齐空间，工作进程套接字绑定到配置的接口。[补丁 0001](patches/0001-spark-prefix-cache.patch)
- **Copy Drafts**（`multi.py`）。新增请求内原文索引、复制候选、双端候选一致性检查，以及复制轮数和接受 token 数统计。计时对照的两组均使用 0001，差别在此补丁。[补丁 0002](patches/0002-copy-drafts.patch)
- **可选图像适配**（`vision.py`）。在 1,048,576 上下文配置下，按累计视觉 token 数检查输入，取代默认的八张图限制。总请求仍受上下文和服务资源约束。[补丁 0003](patches/0003-vision-1m.patch)

解码时，最近输出的 **至少 8 个 token** 必须与输入中的片段吻合。实现用末四个 token 的指纹定位至多 32 个候选位置，再逐 token 比对，最多回看 64 个。首次提议最多 7 个，如果上次接受了至少 6 个，可扩大到 15 个。两端核对候选后，目标模型验证匹配前缀，遇到分歧就采用自己的下一 token。**未命中时回到 DSpark，含图请求沿用原视觉路径。**

索引只保留到当前请求结束，调用方需要将原文放入模型实际收到的上下文。大量重写、纯原创和长时间思考通常缺少可复制片段。当前部署保持 1,048,576 token 上下文和 393,216 token 输出配置，思考与正文共用额度。已测试的长输入为 104,348 token。

## 在本地验证补丁

直接使用上方的 `engine/` 即可浏览、测试和构建已修改源码。[wheel 构建说明](engine/README.md#构建和使用)

如需独立复核每个改动，可在干净的固定上游上重放补丁。以下命令从本仓库根目录执行，使用 Bash、Git 和 Python 3.11+。

```bash
set -e
PATCH_ROOT="$PWD"
git clone --branch deepseek-v41-tp2 https://github.com/bertholomus/TensorFold.git ../TensorFold
git -C ../TensorFold checkout --detach 8e0966e2b09250abe2f6d9cc51edc20630e6eb1a
for p in "$PATCH_ROOT"/patches/000{1,2}-*.patch; do
  git -C ../TensorFold apply --check "$p"
  git -C ../TensorFold apply "$p"
done
python3 -m pip install 'numpy>=1.26'
python3 -B tests/test_copy_drafts.py ../TensorFold
```

7 项 CPU 测试执行补丁后的轮循环和原生 `Stream.take`，覆盖命中、拒绝、提前结束和长度裁剪。实际部署需要两台具备 TensorFold 运行依赖、模型权重和 RoCE 链路的 Spark。双端运行参数、可选图像补丁、日志字段和回退步骤见[运行说明](docs/operation.md)。

## 项目关系与许可

[Spark Switcher](https://github.com/Zx1234567891/spark-switcher) 负责启停模型和打开客户端。此仓库交付包含 Copy Drafts 的引擎源码与对应补丁。Pico TP2 属于另行评估的移植路线，其思考预算行为与本方案有差异。[Pico 实验概要](docs/measurements.md#pico-tp2)

TensorFold 及其 DeepSeek TP2 分支的原作者、修改记录和适用许可见 [NOTICE](NOTICE)、[Apache License 2.0](LICENSE) 和[第三方声明](THIRD_PARTY_NOTICES.md)。模型权重和基础镜像由各自发布方提供。
