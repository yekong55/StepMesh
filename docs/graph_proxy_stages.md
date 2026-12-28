# 多 Stage 共享 CPU Proxy

单通道基线为 `d2b5b8b`。本次在同一 GraphProxy 上增加四维布局和批量接口。
每个 A 进程构造一个实例，实例内只创建一个轮询线程。原有 StepMesh 网络、
PushPullWorker 和 F 服务线程仍存在。每个 Stage 最多一批在途，每批可以发往
多个 F。S 个 Stage、P 个 F 最多同时持有 S × P 个定向请求。

## 一次批量发送和统一接收

```mermaid
sequenceDiagram
    participant G as A CUDA Graph
    participant P as 共享 CPU Proxy
    participant X as F0
    participant Y as F1
    G->>P: send_batch(0, [3, 7])
    P->>X: S0 发 3 行
    P->>Y: S0 发 7 行
    G->>P: send_batch(1, [0, 5])
    P->>Y: S1 发 5 行
    Y-->>P: S1 回传
    P-->>G: recv_batch(1) 返回，可复用 S1
    X-->>P: S0 回传
    Y-->>P: S0 回传
    P-->>G: recv_batch(0) 返回，可复用 S0
```

每个 Stage 各有一个映射锁页内存控制块和一个长度为 P 的行数数组。
GPU 单次发布整组行数，CPU 先校验整组，再给每个非空 F 调用一次定向 push_pull。
一次批量调用不会把不同 F 的数据合成一个网络包。轮询线程每轮扫描所有 Stage，
利用 AFTensorWorker::TryWait 非阻塞查询当前请求的全部时间戳。当同一 Stage 中
所有活跃 F 的 push ACK 与 pull 写回都完成后，代理发布该 Stage 的完成序号。
GPU 的 recv_batch 只等待这个序号。空批无需网络通信也会推进序号。

### 缓冲区与 key

| 参数 | 要求 |
| --- | --- |
| send、recv | 连续 CUDA 张量 [S, P, capacity, width]，输入输出列数可不同 |
| counts | 连续 CUDA int64，P 个元素，按本地 server_rank 排列 |
| 每个 F 的行数 | 0 到 capacity，0 跳过该 F |
| push、pull key | 各自 base + stage × P + peer，两个范围必须互不重叠 |
| 复用条件 | 同 Stage 先 recv_batch，消费结果后再更新该 Stage 的收发区 |
| 最大消息 | 每个 Stage 每个 F 的单方向矩阵小于 2 GiB |

收发区显存开销为 S × P × capacity × (输入行字节 + 输出行字节)。
例如四 Stage、四个 F、128 行、双向 BF16 宽度 6144，A 共需 48 MiB。
F 沿用原有接口，每个 Stage 有独立的接收区和应答区，不能在上次发送完成前覆盖。

### 最小接口示例

以下代码展示两 Stage、两个 F 的通信部分。建图前按单通道要求完成初始化、
注册、barrier 和零行预热。真实程序在图中写入输入、生成有效行数，并消费输出。

```python
# A
S, P, R, H = 2, 2, 128, 6144
send = torch.empty((S, P, R, H), dtype=torch.bfloat16, device="cuda")
recv = torch.empty_like(send)
counts = torch.zeros((S, P), dtype=torch.int64, device="cuda")
proxy = mesh.GraphProxy(send, recv, push_base=1000, pull_base=4000)

def exchange():
    proxy.send_batch(0, counts[0])
    proxy.send_batch(1, counts[1])
    proxy.recv_batch(1)
    # 消费 recv[1] 的有效行
    proxy.recv_batch(0)
    # 消费 recv[0] 的有效行
```

```python
# 每个 F，rank 是本组内的 F 编号
inbox = torch.empty((S, R, H), dtype=torch.bfloat16, device="cuda")
for s in range(S):
    mesh.register_recv_buffer(inbox[s], [0], [1000 + s * P + rank])
```

完整示例在 [graph_batch.py](../../tests/fserver/graph_batch.py)。
多流时必须保证读写顺序，同 Stage 不得并发发布。测试在各自流上发送，汇入主流后再等待，
避免先执行等待内核而阻塞 F 依赖的其他发送。不要依赖不同 Stage 的网络到达顺序。
同步所有参与流后调用 proxy.check() 获取累计完成的批次数并检查错误；
proxy.stage_count(s) 仅返回单个 Stage 的序号，包含预热与空批。
错误后丢弃结果并停止使用该代理。销毁所有捕获图后调用 close，再调用 mesh.stop()。
旧的二维缓冲区和 send/recv 接口保持兼容，生命周期和超时约束见
[单通道说明](graph_proxy_cuda.md)。

## CUDA Graph 独立回归

沿用单通道的编译环境。Customer 与 AF 接口有变更，须重编底层库和 Python 扩展。
在仓库根目录设置好 PYTHONPATH、LD_LIBRARY_PATH 和 RDMA_IP 后运行以下命令。
每次启动前检查卡上是否有计算进程。示例仅适用于这些卡空闲时。

```bash
set -e
run_case() {
    local cards=$1 busy
    shift
    nvidia-smi || return 1
    busy=$(nvidia-smi -i "$cards" --query-compute-apps=pid --format=csv,noheader) || return 1
    [ -z "$busy" ] || return 1
    python3 -u tests/fserver/test_directed_cuda.py --host "${RDMA_IP:?}" \
        --gpus "$cards" --port 29963 "$@"
}
for cards in 1,2,3 1,2,3,4,5; do
    for stages in 2 3 4; do
        run_case "$cards" --graph-stages "$stages"
    done
done
run_case 1,2,3 --graph-proxy
run_case 1,2,3 --graph-proxy --mapped-host
run_case 1,2,3
```

### 验证方法

- 每组在单台 H20 服务器上通过 ibverbs 传输 BF16 显存数据，宽度 6144，容量 128。
  每个 Stage 从各自 CUDA 流发布，合流后逆序等待。全零预热一次，捕获一次，
  连续重放 16 次，重放之间无显式主机同步。实际有效行数由 GPU 张量提供。
- 各 F 收齐该轮属于自己的所有非空 Stage 后，只回复最后一个 Stage。
  A 收到该 Stage 的全部回传后，在同一张图中复用此 Stage 再发送一次。
  F 收到复用请求才释放其他 Stage。若代理阻塞在前面的请求上，首轮就无法完成。
- F 校验通信 key、接收地址、数据和尾部。A 在图内保存回传快照，
  校验全部结果、未写入区域和序号。还检查错误形状、收发区重叠、key 冲突、
  Stage 越界、描述符类型与长度、有效行数超容量。
- 一轮会用最后一个 Stage 两次，因此含预热时末 Stage 的序号应为 34，其余为 17。
  表中 F 请求数仅统计真正发出的请求，不含零行。

| 拓扑 | Stage | F 请求数（按 rank） | A 各 Stage 序号 | 日志 |
| --- | --- | --- | --- | --- |
| 1A2F | 2 | 42、42 | 17、34 | check2.log |
| 1A2F | 3 | 52、53 | 17、17、34 | check3.log |
| 1A2F | 4 | 63、63 | 17、17、17、34 | check4.log |
| 1A4F | 2 | 42、42、43、42 | 17、34 | final2.log |
| 1A4F | 3 | 52、53、53、52 | 17、17、34 | final3.log |
| 1A4F | 4 | 63、63、63、63 | 17、17、17、34 | final4.log |

六组多 Stage 测试和原单通道显存、映射锁页内存、Eager 回归均以 0 退出。
后三组日志分别为 single2.log、mapped2.log 和 eager2.log。
这是独立的通信时序验证。未接入 vLLM 的 DBO/XBO 调度、DeepEP 或真实模型，
也没有测试跨机、吞吐量、延迟或通信计算重叠率。
