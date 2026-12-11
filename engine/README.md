# TensorFold · DeepSeek TP2 + Copy Drafts

这里是已合入三个补丁的完整 Python 引擎包，包括 CUDA 扩展源码、按需编译的内核、启动入口和运行时数据。TensorFold 包名、版本和 CLI 入口沿用固定上游。此构建的具体内容以本仓库的 Git 提交标识。[模型解码源码](src/tensorfold/families/deepseek_v41/cuda/multi.py) · [补丁对照](../patches) · [优化结果](../docs/measurements.md)

## 构建和使用

在已具备 Python 3.11+、pip、setuptools 69+ 和 wheel 的环境中，从本目录构建 Python wheel。

```bash
python -m pip wheel --no-index --no-build-isolation --no-deps . --wheel-dir dist
```

这条命令只构建本地 Python 包，wheel 中附带 CUDA 源码。运行 CUDA 后端时，仍需准备匹配 DGX Spark 的 PyTorch、Triton、CUDA 工具链、模型权重、Engram 和高速互联。双端实际运行请按[部署与回退说明](../docs/operation.md)准备。

在兼容的 Spark 容器中，若已准备好包含该架构全部适用 Python 依赖的本地 wheel 目录，可将生成的引擎 wheel 单独放进 `dist/`，再执行以下命令安装。使用视觉功能还需准备并安装上游 `vision` 可选依赖。公开的 Python wheel 不能替代双机 GPU 环境。

```bash
python -m pip install --no-index --find-links /path/to/wheelhouse dist/tensorfold-*.whl
```

开发时可从仓库根目录直接执行 `python -B tests/test_copy_drafts.py engine`，需要 NumPy 1.26+。测试使用确定性 CPU logits 检查解码轮的控制逻辑。

## 源码来源与许可

引擎来自 ashhart/TensorFold 及 BertholomusAI 的 DeepSeek TP2 工作，基准提交为 [`8e0966e2b09250abe2f6d9cc51edc20630e6eb1a`](https://github.com/bertholomus/TensorFold/tree/8e0966e2b09250abe2f6d9cc51edc20630e6eb1a)。保留其 `src/` 的全部文件和 `pyproject.toml`。此版本在 `engine.py`、`multi.py` 和 `vision.py` 合入三个可单独审阅的补丁。[改动说明](../README.md#我们改了什么)

主许可证为 Apache License 2.0。第三方组件和上游贡献分别记录在 [LICENSE](LICENSE)、[NOTICE](NOTICE)、[第三方许可](THIRD_PARTY_NOTICES.md) 和 [TP2 实现归属](tools/dsv41/ATTRIBUTION.md)。
