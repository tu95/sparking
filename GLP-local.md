# SparKing GLP-40 本地移植与验收

以高速版 3af445bedfb2808c2f8fe3342bbf87ad06f059b8 为基线。移植自 [kaka86mm 的实现](https://github.com/kaka86mm/dsv41-tp4-dgx-spark/tree/fbbb41adc9f8232d0ecc25f65fa8a49ebb2ac6db/ds41f-4xgx10-switchless/engine/model)，许可见 GLP-NOTICE.txt。本包不含权重。已完成四机部署，确认四个进程均使用新引擎，两个模型名均可通过 /v1/models 查询。

## 从源码启动 / Build and launch

这里假定四台 GB10 已按[部署指南](DEPLOY_AGENT.md)配置 SSH、驱动、环网、基础权重、Engram、API 密钥和 `~/dsgb10/fleet.conf`。GLP 文件仅含投影参数，不能代替 DeepSeek V4.1 Flash 1214。已有 v0.2.1 的前端和引擎需要一起更新。启动脚本不下载或分发权重。

Start with a [configured four-node cluster](DEPLOY_AGENT.md), including the 1214 model, Engram, tokenizer, API key, SSH access and fleet file. The GGUF contains projections only. Build both binaries from this branch. The launcher does not fetch or redistribute weights.

1. 自行在[发布方页面](https://huggingface.co/msuiche/DeepSeek-V4.1-Flash-1214-msuiche-cyber-GLP-L40)申请。获批后，将文件放在每个获授权节点的同一绝对路径，默认是 `$HOME/dsgb10/glp/glp.dsv41-flash-1214-GLP-40-L1-30.gguf`。若各机主目录不同，指定共同的绝对路径。Request access directly from the publisher. Place the approved file at the same absolute path on all four authorized nodes. Set `GLP_FILE` to override the full path.
2. 主节点使用 CUDA 13.5、CMake 3.28+ 和 Rust stable 编译。Build on rank 0 with the [source prerequisites](docs/GUIDE.md#22-building-from-source). Replace the example checkpoint directory with the path containing `tokenizer.json`.

```bash
git clone --branch glp40 --single-branch https://github.com/tu95/sparking.git sparking-glp40
cd sparking-glp40
cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="$HOME/cuda135/bin/nvcc"
cmake --build engine/build --target dsgb10_rank -j2
(cd frontend && cargo build --release --locked)
export CKPT="$HOME/models/DeepSeek-V4.1-Flash-1214"
export FLEET="$HOME/dsgb10/fleet.conf"
export GLP_FILE="$HOME/dsgb10/glp/glp.dsv41-flash-1214-GLP-40-L1-30.gguf"
./scripts/serve-glp40.sh check
```

3. `check` 只读核对四份 SHA-256 和主节点程序。确认检查通过后，在空闲集群执行以下命令。若服务已运行，只在维护窗口使用 `./scripts/serve-glp40.sh restart`。The check reads the four files and inspects both binaries without starting the service. Use `start` on a stopped cluster or `restart` during a maintenance window on a running one. Preserve your existing service paths and options. The GLP build uses a separate spill namespace, so plan for up to 128 GiB of additional storage per node at the defaults.

```bash
./scripts/serve-glp40.sh start
./scripts/serve-tp4-ring-cu135.sh status
```

4. 通过已配置的网关查询 `GET /v1/models`，应同时出现 `deepseek-v4.1-flash` 与 `deepseek-v4.1-flash-weightless`。选择后者启用投影。Check both IDs via the authenticated API. Set the request’s `model` to the second ID for GLP. The engine listens on loopback port 8888 by default. The optional port 8000 gateway has its own [startup steps](DEPLOY_AGENT.md).

## 使用范围

默认不启用。四个节点须使用同一构建，前后端一起升级。启用时给 engine/server/serve-tp4-ring-cu135.sh 传环境变量 GLP_FILE，值为各节点都可读的同一绝对路径。后端对应 --glp-file。若要恢复单模型，请使用普通启动脚本 GLP_FILE=none ./scripts/serve-tp4-ring-cu135.sh restart。仅支持完整 40 层 serve 模式。请先在隔离测试环境验证，不要直接覆盖现网。

[发布者提供的 GGUF](https://huggingface.co/msuiche/DeepSeek-V4.1-Flash-1214-msuiche-cyber-GLP-L40) 需要访问授权。文件名 glp.dsv41-flash-1214-GLP-40-L1-30.gguf，全文件 SHA-256 固定为 8361f1d18f88040a51b604b7c756559f3c4aae9b8f68faabad5f44bd17a6b633。生产入口同时校验文件内的张量摘要、挂点、版本、宽度、单位范数、层号 1 到 30 及 alpha=1。四个进程交换加载状态，任一失败或开关不一致时拒绝启动。

四个 /v1 接口 chat/completions、completions、responses、messages 通过 model 选择 deepseek-v4.1-flash 或 deepseek-v4.1-flash-weightless。省略时用 Base。投影未加载时拒绝第二个名称。保留参考实现的注意力写入和 FFN 后四路折叠投影，解码用独立会话位掩码，避免占用采样 top_k。前端表分离，后端禁止跨类型父会话和混合批预填充。双模式的磁盘索引另加后缀。投影表在前端重启后不恢复。

## 复测

- python3 tests/glp_file.py 验证合成 30 层文件、异常文件与生产摘要拒绝。11 项通过。
- 在 frontend 目录执行 cargo test --locked 和 cargo build --locked。56 项通过。
- 回到根目录执行 python3 tests/glp_api.py frontend/target/debug/dsfront /path/to/tokenizer.json。真实 Rust HTTP 服务配模拟引擎，双模型下 16 次切换、单模型下 8 次 Base 和 8 次拒绝检查通过。只验证协议、模型选择与会话编号。
- CUDA 13.5 / sm_121a 已单独编译 glp.cu 并链接 test_glp。改动的另三个 CUDA 翻译单元通过 nvcc --cuda 转译，三个服务器源文件通过主机语法检查。完整引擎已链接，实际 GGUF 通过校验，四机已启动。未运行独立 GPU 数值测试或双模型生成对照。
- 待验证项目包括四机缺文件与摘要错误时拒绝启动、交错长前缀、混合解码、CED 和 DSpark 对照、重连、Base 单独和双模式的逐 token 结果、显存与首字延迟。Base 专用图不执行投影核，双模式会增加图和方向向量占用。没有实测依据声称性能零开销或缓存绝不串用。
