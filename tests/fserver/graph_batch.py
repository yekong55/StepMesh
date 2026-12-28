"""1A multi-F CUDA graph validation using the existing directed test launcher."""

import torch
import fserver_lib as mesh

ROWS, WIDTH, WAVES = 128, 6144, 16


def rows(wave, stage, peer, stages):
    if stage == stages:  # Second use of the last stage before stage 0 returns.
        return 1 + wave
    if stage == stages - 1:
        return 3 if wave == 0 else ROWS
    if wave == 0:
        return 1 + stage
    if wave == 1:
        return 0
    return (0, 7, ROWS, 0, 1, 9)[(wave + stage + peer) % 6]


def value(wave, stage, peer):
    return 1 + 10 * wave + stage + 2 * peer


def server(rank, peers, stages):
    shape = (stages, ROWS, WIDTH)
    inbox = torch.full(shape, -3, dtype=torch.bfloat16, device="cuda")
    previous, out = inbox.clone(), torch.empty_like(inbox)
    keys = [1000 + s * peers + rank for s in range(stages)]
    for key, buf in zip(keys, inbox):
        mesh.register_recv_buffer(buf, [0], [key])
    torch.cuda.synchronize()
    mesh.barrier(True, True)
    seen = 0

    def receive(wave, allowed):
        nonlocal seen
        [(handle, [x], [key])] = mesh.get_batch()
        lane = keys.index(key)
        logical = stages if allowed == {stages} else lane
        assert logical in allowed and lane == min(logical, stages - 1)
        n = rows(wave, logical, rank, stages)
        assert x.data_ptr() == inbox[lane].data_ptr() and x.shape == (n, WIDTH)
        previous[lane, :n].fill_(value(wave, logical, rank))
        assert torch.equal(inbox[lane], previous[lane]), (wave, rank, logical)
        out[lane, :n].copy_(x + rank + 1)
        seen += 1
        return logical, (out[lane, :n], handle)

    for wave in range(WAVES):
        waiting = {s for s in range(stages) if rows(wave, s, rank, stages)}
        pending = {}
        # Hold replies until this peer has seen every active stage. Then require
        # last-stage reuse while the earlier replies are still outstanding.
        while waiting:
            s, response = receive(wave, waiting)
            waiting.remove(s)
            pending[s] = response
        y, h = pending.pop(stages - 1)
        mesh.respond([y], h, need_event=True)
        _, (y, h) = receive(wave, {stages})
        mesh.respond([y], h, need_event=True)
        for s in sorted(pending, reverse=True):
            y, h = pending[s]
            mesh.respond([y], h, need_event=True)
    print(f"F{rank}: {seen} requests, {WAVES} last-stage reuses", flush=True)


def worker(peers, stages):
    shape = (stages, peers, ROWS, WIDTH)
    src = torch.empty(shape, dtype=torch.bfloat16, device="cuda")
    dst = torch.empty_like(src)
    payload = torch.empty((stages + 1, *shape[1:]), device="cuda", dtype=src.dtype)
    snapshot = torch.empty_like(payload)
    expected = torch.empty_like(payload)
    counts = torch.zeros((stages + 1, peers), dtype=torch.int64, device="cuda")
    for bad_src, bad_dst, pull in (
        (src[:, :-1], dst, 4000),
        (src, dst[:, :, :-1], 4000),
        (src, dst, 1001),
        (src, src, 4000),
    ):
        try:
            mesh.GraphProxy(bad_src, bad_dst, 1000, pull)
        except RuntimeError:
            continue
        raise AssertionError("invalid buffer layout or overlapping keys accepted")
    proxy = mesh.GraphProxy(src, dst, 1000, 4000)
    mesh.barrier(True, True)
    stream = torch.cuda.Stream()
    lanes = [torch.cuda.Stream() for _ in range(stages)]
    stream.wait_stream(torch.cuda.current_stream())

    def exchange():
        for s, lane in enumerate(lanes):
            lane.wait_stream(stream)
            with torch.cuda.stream(lane):
                src[s].copy_(payload[s])
                dst[s].fill_(-1)
                proxy.send_batch(s, counts[s])
        # All posts must be runnable before the first wait, even if CUDA
        # schedules graph nodes in serial order.
        for lane in lanes:
            stream.wait_stream(lane)
        last = stages - 1
        proxy.recv_batch(last)
        snapshot[last].copy_(dst[last])
        src[last].copy_(payload[stages])
        dst[last].fill_(-1)
        proxy.send_batch(last, counts[stages])
        proxy.recv_batch(last)
        snapshot[stages].copy_(dst[last])
        for s in reversed(range(last)):
            proxy.recv_batch(s)
            snapshot[s].copy_(dst[s])

    with torch.cuda.stream(stream):
        for stage, bad in [
            (-1, counts[0]), (stages, counts[0]),
            (0, counts[0, :-1]), (0, counts[0].int()),
        ]:
            try:
                proxy.send_batch(stage, bad)
            except RuntimeError:
                continue
            raise AssertionError("invalid descriptor accepted")
        exchange()  # All-zero warmup sends nothing.
        stream.synchronize()
        assert proxy.check() == stages + 1
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            exchange()
        assert proxy.check() == stages + 1
        checks = []
        for wave in range(WAVES):
            expected.fill_(-1)
            for s in range(stages + 1):
                for p in range(peers):
                    n = rows(wave, s, p, stages)
                    counts[s, p].fill_(n)
                    payload[s, p].fill_(value(wave, s, p))
                    expected[s, p, :n].fill_(value(wave, s, p) + p + 1)
            graph.replay()
            checks.append((snapshot == expected).all())
        stream.synchronize()
        assert proxy.check() == (stages + 1) * (WAVES + 1)
        totals = [proxy.stage_count(s) for s in range(stages)]
        assert totals == [WAVES + 1] * (stages - 1) + [2 * (WAVES + 1)]
        assert torch.stack(checks).all().item()
        print(f"A: stages={stages} replay={WAVES} sequences={totals}", flush=True)
        graph.reset()
        counts[0].fill_(1)
        counts[0, -1].fill_(ROWS + 1)
        proxy.send_batch(0, counts[0])
        proxy.recv_batch(0)
        stream.synchronize()
        try:
            proxy.check()
        except RuntimeError as exc:
            assert "invalid GraphProxy rows" in str(exc)
        else:
            raise AssertionError("oversized batch accepted")
    proxy.close()
