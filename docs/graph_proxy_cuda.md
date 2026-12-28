# A 端 GPU Doorbell 与 CPU Proxy

本文记录二维缓冲区的单通道接口。四维缓冲区、批量发送和分 Stage 接收见
[多 Stage 共享 CPU Proxy](graph_proxy_stages.md)。

## 范围

第一阶段只改 CUDA 版 fserver_lib。1A 对多个 F，单通道最多一个在途请求。
图中捕获的是发布和等待两个 GPU 内核。RDMA 仍由原 StepMesh CPU 通信栈执行。
F 端沿用 register_recv_buffer、get_batch、respond。这里不依赖 vLLM、DeepEP
或 afd-plugin，也未把该接口接入它们。原 push_pull 与 wait 调用方式不变。

```mermaid
sequenceDiagram
    participant G as A CUDA Graph
    participant P as A CPU Proxy
    participant F as F Service
    G->>G: 写入 send_buffer 与 [peer, rows]
    G->>P: release 发布 posted = N
    P->>P: acquire 读取描述符
    P->>F: push_pull，按实际行数发往指定 peer
    G->>G: 可运行与接收结果无关的算子
    F->>P: respond，原有 ACK 与 RDMA 回写
    P->>G: wait 返回后 release 写 completed = N
    G->>G: acquire 等待 N，标记 consumed，使用回传数据
```

## 最小用法

在 A 端完成 mesh.init() 后建代理。每个 F 在启动时注册来自 A0 的
`1000 + rank`，接收区按最大行数分配。所有进程完成 barrier 后再发请求。

```python
import torch
import fserver_lib as mesh

send = torch.empty((128, 6144), dtype=torch.bfloat16, device="cuda")
recv = torch.empty_like(send)
req = torch.zeros(2, dtype=torch.int64, device="cuda")
proxy = mesh.GraphProxy(send, recv, push_base=1000, pull_base=4000)
mesh.barrier(True, True)
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    proxy.send(req)  # 0 行预热
    proxy.recv()
    s.synchronize()
    proxy.check()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        proxy.send(req)
        proxy.recv()
    for peer, rows in [(1, 3), (0, 128), (1, 0)]:
        req[0].fill_(peer)
        req[1].fill_(rows)
        send[:rows].fill_(1)
        g.replay()
        s.synchronize()
        proxy.check()
        # 只读 recv[:rows]，尾部不清零
    g.reset()
proxy.close()
mesh.stop()
```

## 生命周期和失败语义

- 持久矩阵允许输入输出列数不同，行容量必须相同，连续、无重叠、单张量小于 2 GiB。
  rank 选目标，两个 key 分别为 base + rank。当前要求单 worker、group_size=1。
- 请求张量由调用者持有，地址不可变。代理、请求和缓冲区须覆盖图的整个生命周期。
  每个代理只允许一个有序流，严格配对 send 与 recv。销毁图、关闭代理后再停止通信。
- 控制块使用映射锁页内存，发布和完成通过 system scope acquire/release 同步。
  仅支持本 GPU 原生有序读取 GPUDirect RDMA 写入的设备。数据缓冲区默认用显存。
- 0 行只推进序号。非法请求使代理进入错误状态，必须丢弃该次及后续结果。
  在同步后调用 check() 检查错误和累计序号。图内后续算子不要产生不可撤销的外部副作用。
- 原生网络等待仍沿用 StepMesh 致命超时。GPU 等待超过 timeout_ms 加 5 秒会触发
  trap，需重启该进程，避免后续 GPU 操作复用仍可能被网卡写入的缓冲区。
  代理使用一个忙轮询线程，等待内核占用一个线程块。本阶段不评估性能。

## 容量和实际传输长度

首次测试先发 3 行再发 128 行，旧版 RDMATransport::SendPushRequest
在检查 msg_buf->mrs[0].second 时失败。原因是首次建立连接时缓存的容量等于首包长度。
GraphProxy 现在通过 ReserveGraphBuffer 为两个固定地址分别注册整个矩阵。
A 的 PrepareData 缓存注册容量，首次 RendezvousStart 使用容量协商 F 接收区，
数据写入仍使用本次视图大小，F 按 val_len 构造视图。没有增加预热数据包。
例如 BF16 宽度 6144，3 行每方向 36864 字节，128 行为 1572864 字节（不计元数据）。

同一通信实例中须使用全新、独占的持久缓冲区和 key。注册保留到通信停止，
close 只结束代理线程。不要在 stop 前将地址或 key 用于其他请求，也不要释放底层存储。
若代理构造期间注册失败，应停止通信并重新初始化。Van 新增虚函数，需要完整重编
StepMesh 和 fserver_lib，不能将旧 libaf 与新绑定混用。

## 单机独立验证

在 vLLM 0.34 容器中使用 CUDA 13.0、三张 H20、ibverbs、1A2F。
设置 RDMA_IP 为本机 RDMA 网卡的 IPv4 地址。用 Ninja 重编全部对象。nvcc 使用 toolkit 自带的
crt/host_runtime.h，避免 Python 包的 cu13/include 覆盖它。执行前检查显卡与计算进程。
在编译目录设置 PYTHONPATH 指向 fserver_lib.so 所在目录。

```bash
export PYTHONPATH="$PWD:$PYTHONPATH"
test_sm() {
    nvidia-smi || return 1
    local processes
    processes=$(nvidia-smi -i 1,2,3 --query-compute-apps=pid --format=csv,noheader) || return 1
    [ -z "$processes" ] || return 1
    python3 -u tests/fserver/test_directed_cuda.py --host "${RDMA_IP:?}" \
        --gpus 1,2,3 --port 29963 "$@"
}
test_sm --graph-proxy
test_sm --graph-proxy --mapped-host
test_sm
```

测试只有 A 使用图。A 在同一流上依次写请求和输入，连续提交 48 次 replay，
中间不显式同步，图内在 recv 后立即复制输出。逐次检查完整矩阵、短包尾部哨兵、
F 接收地址、路由、长度、数据和完成序号。8 次零行不发包，两台 F 各收 20 次，
每次执行 BF16 加法。最后额外重放一次非法行数，确认 check 报错。
未测试多通道并发、异常断链、超时恢复或真实模型。

| 日志 | 路径 | 结果 |
| --- | --- | --- |
| final_graph.log | 显存 GPUDirect RDMA | 48 次重放通过，退出码 0 |
| final_mapped.log | CUDA 映射锁页内存 | 48 次重放通过，退出码 0 |
| final_eager.log | 原显存 Eager 用例 | 定向、并发、短包、分片、广播通过，退出码 0 |

graph1.log 是修复容量协商前的失败样例。
