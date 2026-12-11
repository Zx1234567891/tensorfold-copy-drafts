# 在双 Spark 上运行

先按固定版本的[上游 TP2 使用说明](https://github.com/bertholomus/TensorFold/blob/8e0966e2b09250abe2f6d9cc51edc20630e6eb1a/README.md) 配好两端兼容 CUDA 环境、DeepSeek V4.1 Flash 权重、Engram 和网络。本文假定原模型已能在两端正常加载。补丁仅涉及 Python 源文件。原版权重、容器镜像和可用的启动配置可作为回退点。

## 准备运行副本

仓库内的 [engine/](../engine/) 已合入 0001、0002、0003，直接使用即可。也可以从[首页补丁重放步骤](../README.md#在本地验证补丁)得到干净上游加 0001、0002 的检出。把相同的已验证源码提供给两端候选运行环境。在 Spark 使用原有容器时，可给两端各起一个新容器，沿用各自的 GPU、RDMA、权重、Engram 与缓存挂载，并将含有 `src/` 的引擎目录只读挂载到 `/opt/tensorfold-candidate`。维护窗口内先等待请求结束并停止现用服务，待两端退出后再启动候选。

用干净上游重放补丁时，如需复现现场对多轮图片的支持，在同步前另行应用 0003。这个文件按 **1,048,576** 的逻辑上下文生成。采用别的上下文时须同步调整图像预算并复测。

```bash
git -C ../TensorFold apply --check "$PWD/patches/0003-vision-1m.patch"
git -C ../TensorFold apply "$PWD/patches/0003-vision-1m.patch"
```

## 启动两端

下面是候选容器**内部**的启动命令。两端需有相同的已补丁目录和基础环境。分别设置 `RANK` 为 0 和 1，`MASTER_ADDR` 为主节点的节点间链路地址。模型挂载在 `/model`，Engram 挂载在 `/engram`。保留在本机拓扑上已验证的 NCCL、RDMA 和权重缓存设置。先启动 rank 0，再启动 rank 1。

```bash
: "${RANK:?set 0 on the head or 1 on the worker}"
: "${MASTER_ADDR:?set the head node address on the interconnect}"
export PYTHONPATH="/opt/tensorfold-candidate/src${PYTHONPATH:+:$PYTHONPATH}"
export TF_DS_KEEP=1 TF_DS_KEEP_ENTRIES=8 TF_DS_KEEP_MARKS=10 TF_DS_KEEP_SHRINK=1
export TF_DS_DECODE_ROWS=16 TF_DS_PREFILL_CHUNK=2048 TF_DS_REPLAY=1
export TF_DS_ENGRAM=/engram
python3 -c 'from tensorfold.families.deepseek_v41.cuda import multi; print(multi.__file__); assert hasattr(multi,"CopyDrafts")'
python3 -m tensorfold serve /model \
  --tp 2 --rank "$RANK" --master "$MASTER_ADDR" --master-port 29551 \
  --host 127.0.0.1 --port 18888 --name deepseek-v4.1-flash \
  --context 1048576 --max-tokens 393216 --vision --parallel 2 \
  --mtp-drafts 5 --no-update-check
```

应看到打印的模块来自挂载的候选检出。这里直接运行已经打补丁的后端。某些 Spark Switcher 版本在每次启动时会按原始文件摘要动态打补丁；这属于另一种安装方式，启动时重复改写已经预打补丁的文件会触发其版本保护。若沿用该控制器，应使用其对应的原镜像和控制器集成。

`--parallel 2` 选中上游的多流解码路径，0001 将现场的活跃请求数限制为 1。 `--mtp-drafts 5` 控制常规 DSpark 草稿。复制路径单独按 7 或 15 个候选调节，验证批次另含一个待处理行，总行数受 `TF_DS_DECODE_ROWS=16` 与剩余额度限制。

## 验证和回退

等两端就绪后，在主节点本地访问 `/health` 和 `/v1/models`。用含足够原文的长段落发起校样请求，检查返回是否只改了指定位置。rank 0 的请求结束日志会给出以 `[copy-drafts]` 开头的统计。

| 字段 | 含义 |
| --- | --- |
| `eligible` | 当前请求已建立复制索引 |
| `rounds` / `total_rounds` | 使用复制候选的轮数 / 解码总轮数 |
| `proposed` / `accepted` | 提出的复制 token 数 / 在结束标记及长度裁剪后保留的数量 |
| `cached_tokens` | 前缀缓存复用量，和上述复制计数独立 |

索引核心保存两个 64 位数组，每百万输入 token 约占 15.3 MiB，另有原请求、Python 列表和排序临时空间。候选未命中还会增加查找成本。两端运行不同版本可能使集合通信失步，需同时切换。

停止两端候选，回到原容器或去掉候选源码挂载和 `PYTHONPATH` 后，恢复原启动命令。有需要时也可从单独的实验检出逆序撤销补丁；先检查、再撤销，只处理已应用的文件。

```bash
# 保留运行基线和图像配置，只关闭复制优化。
git -C ../TensorFold apply -R --check "$PWD/patches/0002-copy-drafts.patch"
git -C ../TensorFold apply -R "$PWD/patches/0002-copy-drafts.patch"
```

若还要撤销可选图像适配或缓存基线，分别对 0003、0001 做同样的逆向检查与应用。再次启动后，用同一请求复测。本文公开的是源码部署流程，历史双机时延来自采用相同修改的现场控制器运行方式。
