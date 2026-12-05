"""Round 10 copy of r3_net.py (r3_net unchanged) with three optional Linux TCP mechanisms (defaults = r3_net exactly):
  delack: the ACK of the last chunk of every message is held delack s (delayed-ACK upper bound: Linux holds at most
          the final odd segment, TCP_DELACK_MIN 40 ms);
  drs:    receive-window autotuning restarted every phase (upper bound; Linux never shrinks sk_rcvbuf): the allowed
          sent - read starts at rb0 bytes and, once per RTT, grows to max(current, 2 x bytes read in the last RTT), capped
          at RB (tcp_rcv_space_adjust);
  cwv:    RFC 2861 cwnd validation (tcp_cwnd_application_limited): after an RTO without being cwnd-limited and with
          sender-buffer space, cwnd -> max(iw, (cwnd + max in-flight used) / 2).

Round 3: event simulation of one GPipe phase of one pipeline replica including the testbed's tc setup.

k8s/test.py shapes egress per pod with one netem qdisc ("delay d rate bw", huge limit) per DISTINCT (delay, bw) pair;
all destinations with the same pair share that FIFO. netem (sch_netem.c, netem_enqueue with rate):
    time_to_send = max(last_in_queue.time_to_send, now + delay) + pkt_len / rate
so a packet that joins a backlogged queue waits for the backlog instead of (not on top of) its delay.
TCP ACKs of an incoming hop leave through the receiver's egress; if the receiver's outgoing hop uses the same
(delay, bw) class, the ACKs wait behind its outgoing activation data.

Entities (forward phase; backward = reversed stage order):
  hop h: TCP connection stage h -> h+1 (pods a -> b). Sender may have at most W bytes unacked (cwnd/rwnd cap).
         Sender-side buffer (NCCL send FIFO + socket sndbuf) holds unacked + unsent data, capacity SB bytes:
         the GPU send kernel writes a chunk only when buffer space is free; the kernel ends when its last chunk is written.
  ACK:   generated when a data chunk arrives; enqueued on the receiver pod's egress class towards the sender.
  NCCL kernels per stage are serialized in launch order (recv i, send i, recv i+1, ...) if serial=True.
  Recv kernel ends when the last chunk of its message has arrived (receiver socket buffer assumed large).
  Compute (default stream): starts at max(recv i end, compute i-1 end), lasts c_s.
"""
import heapq
import math

MiB = 1 << 20
CWV_CUTS = [0]   # number of RFC 2861 cwnd reductions (diagnostic)


class Cls:
    __slots__ = ("d", "rate", "last")

    def __init__(self, d, rate):
        self.d, self.rate, self.last = d, rate, -1.0

    def enqueue(self, now, nbytes):
        t = max(self.last, now + self.d) + nbytes / self.rate
        self.last = t
        return t


def phase(pods, delay, bw, comp, M=64, act=8 * MiB, u=MiB, W=8 * MiB, SB=8 * MiB, serial=True, shared=True,
          ack_bytes=0.0, eff=1.0, trace=False, RB=None, NF=MiB, ss=False, iw=10 * 1448, rto_min=0.2,
          jit=0.0, seed=0, delack=0.0, drs=False, rb0=64 * 1024, cwv=False):
    """RB: receiver socket buffer (bytes; None = unbounded): the sender may have at most RB bytes beyond what the
    receiving application (NCCL proxy) has read, as known from the last window update (sent back through the receiver's
    egress class). NF: NCCL recv FIFO the proxy can fill before the recv kernel of the message runs (irecvs are posted at
    host launch time; proxy steps x p2p chunk ~ 8 x 128 KiB = 1 MiB)."""
    """pods: pod index per stage in data-flow order; delay[a][b] s, bw[a][b] bytes/s (one-way, egress of a).
    Returns (finish time per stage of its last compute, list of last-stage compute end times)."""
    S = len(pods)
    H = S - 1
    n = int(math.ceil(act / u))
    nW = max(1, int(W // u))
    nSB = max(1, int(SB // u))
    classes = {}

    def cls(a, b):
        key = (a, delay[a][b], bw[a][b]) if shared else (a, b)
        c = classes.get(key)
        if c is None:
            c = classes[key] = Cls(delay[a][b], bw[a][b] * eff)
        return c

    data_cls = [cls(pods[h], pods[h + 1]) for h in range(H)]
    ack_cls = [cls(pods[h + 1], pods[h]) for h in range(H)]
    # per hop state
    written = [0] * H      # chunks written by the GPU into the sender buffer (global count on the hop)
    sent = [0] * H         # chunks enqueued on the wire
    acked = [0] * H        # cumulative acked chunks
    arrived = [0] * H      # cumulative arrived chunks (in order: FIFO classes keep order)
    readc = [0] * H        # chunks read by the receiving proxy (left the socket buffer)
    rknown = [0] * H       # sender's view of readc (window updates)
    msgs_done = [0] * H    # messages fully consumed by recv kernels on the receiver of hop h
    nRB = None if RB is None else max(1, int(RB // u))
    nNF = int(NF // u)
    # TCP congestion window (ss=True): every connection starts the phase cold (initial window iw; the connection was
    # idle for the whole previous phase, Linux tcp_slow_start_after_idle=1), grows by the acked amount per ACK (slow
    # start; netem's queue never drops, so no loss exits it) up to the window cap W, and after an idle period longer than
    # RTO = srtt + rto_min (Linux: rttvar >= tcp_rto_min) is halved once per elapsed RTO, down to iw (tcp_cwnd_restart).
    iwc = iw / u
    # jit > 0: each send of a message on hop h starts after an extra random hold ~ Exp(mean jit * RTT_h) (stochastic
    # per-message transfer time; with ~1 message of buffering the stages are tightly coupled).
    import random
    rng = random.Random(seed)
    cwnd = [iwc if ss else float(nW)] * H
    rbcur = [(max(1, int(rb0 // u)) if drs else nRB) for _ in range(H)]
    drs_t0 = [0.0] * H; drs_r0 = [0] * H
    cwv_stamp = [0.0] * H; cwv_used = [0] * H; cwv_lim = [False] * H
    last_send = [-1e9] * H
    srtt = [2 * delay[pods[h]][pods[h + 1]] for h in range(H)]
    sendt = [dict() for _ in range(H)]
    # kernel state per stage: queue of kernels in launch order; each kernel = ('R', i) or ('S', i)
    kq = []
    for s in range(S):
        q = []
        for i in range(M):
            if s > 0:
                q.append(("R", i))
            if s < S - 1:
                q.append(("S", i))
        kq.append(q)
    kpos = [0] * S
    kstart = [None] * S     # start time of the currently running kernel at kpos (None = not started)
    comp_end = [[None] * M for _ in range(S)]
    recv_end = [[None] * M for _ in range(S)]
    send_end = [[None] * M for _ in range(S)]
    # independent streams (serial=False): next recv / send index per stage
    nr = [0] * S
    ns = [0] * S
    send_active = [None] * S   # (i, start) of the send currently writing (serial=False path too)
    ev = []
    seq = [0]

    def push(t, kind, a, b=0):
        seq[0] += 1
        heapq.heappush(ev, (t, seq[0], kind, a, b))

    last_comp_free = [0.0] * S

    def schedule_compute(s, i, t):
        start = max(t, last_comp_free[s])
        end = start + comp[s]
        last_comp_free[s] = end
        comp_end[s][i] = end
        push(end, "C", s, i)

    # stage 0 computes back to back
    for i in range(M):
        schedule_compute(0, i, 0.0)

    def try_write(s, now):
        """Active send kernel on stage s (hop s) writes chunks while sender-buffer space is free."""
        if send_active[s] is None:
            return
        i, _ = send_active[s]
        h = s
        target = (i + 1) * n
        while written[h] < target and written[h] - acked[h] < nSB:
            written[h] += 1
        try_send(h, now)
        if written[h] == target:
            send_active[s] = None
            send_end[s][i] = now
            if serial:
                kpos[s] += 1
                kstart[s] = None
                advance(s, now)
            else:
                ns[s] += 1
                start_send_indep(s, now)

    def try_send(h, now):
        if ss and sent[h] == acked[h] and sent[h] < written[h]:
            rto = srtt[h] + rto_min
            k = int((now - last_send[h]) / rto)
            if k > 0:
                cwnd[h] = max(iwc, cwnd[h] / 2 ** min(k, 60))
        if cwv and ss:
            if now - cwv_stamp[h] >= srtt[h] + rto_min:
                if not cwv_lim[h] and written[h] - acked[h] < nSB and cwv_used[h] < cwnd[h]:
                    cwnd[h] = max(iwc, (cwnd[h] + max(cwv_used[h], iwc)) / 2); CWV_CUTS[0] += 1
                cwv_stamp[h], cwv_used[h], cwv_lim[h] = now, 0, False
        while sent[h] < written[h] and sent[h] - acked[h] < nW and (nRB is None or sent[h] - rknown[h] < rbcur[h]) and \
                (not ss or sent[h] == acked[h] or sent[h] - acked[h] + 1 <= cwnd[h] + 1e-9):
            t = data_cls[h].enqueue(now, u)
            if ss:
                sendt[h][sent[h] + 1] = now
                last_send[h] = now
            sent[h] += 1
            push(t, "D", h, sent[h])
            if cwv:
                cwv_used[h] = max(cwv_used[h], sent[h] - acked[h])
        if cwv and ss and sent[h] < written[h] and sent[h] - acked[h] + 1 > cwnd[h] + 1e-9 and sent[h] - acked[h] < nW:
            cwv_lim[h] = True

    def do_read(h, now, limit):
        lim = max(limit, msgs_done[h] * n + nNF)
        new = min(arrived[h], lim)
        if new > readc[h]:
            readc[h] = new
            if drs and now - drs_t0[h] >= srtt[h]:
                rbcur[h] = min(nRB, max(rbcur[h], 2 * (readc[h] - drs_r0[h])))
                drs_t0[h], drs_r0[h] = now, readc[h]
            if nRB is not None:
                push(ack_cls[h].enqueue(now, 0.0), "U", h, new)

    def recv_done_check(s, now):
        """Recv kernel for message i on stage s ends when all its chunks arrived (and it has started)."""
        if serial:
            if kpos[s] >= len(kq[s]):
                return
            kind, i = kq[s][kpos[s]]
            if kind != "R" or kstart[s] is None:
                return
        else:
            i = nr[s]
            if i >= M:
                return
        h = s - 1
        do_read(h, now, (i + 1) * n)
        if readc[h] >= (i + 1) * n:
            msgs_done[h] = i + 1
            do_read(h, now, 0)
            recv_end[s][i] = now
            schedule_compute(s, i, now)
            if serial:
                kpos[s] += 1
                kstart[s] = None
                advance(s, now)
            else:
                nr[s] += 1
                recv_done_check(s, now)

    def advance(s, now):
        """Start the next kernel in launch order on stage s if its dependencies allow."""
        if kpos[s] >= len(kq[s]) or kstart[s] is not None:
            return
        kind, i = kq[s][kpos[s]]
        if kind == "R":
            kstart[s] = now
            recv_done_check(s, now)
        else:
            if comp_end[s][i] is None or comp_end[s][i] > now + 1e-12:
                return      # will be retried at compute end
            kstart[s] = now
            if jit > 0:
                push(now + rng.expovariate(1.0 / (jit * 2 * delay[pods[s]][pods[s + 1]] + 1e-12)), "K", s, i)
                return
            send_active[s] = (i, now)
            try_write(s, now)

    def start_send_indep(s, now):
        i = ns[s]
        if i >= M or send_active[s] is not None:
            return
        if comp_end[s][i] is None or comp_end[s][i] > now + 1e-12:
            return
        send_active[s] = (i, now)
        try_write(s, now)

    for s in range(S):
        if serial:
            advance(s, 0.0)
    while ev:
        t, _, kind, a, b = heapq.heappop(ev)
        if kind == "K":
            send_active[a] = (b, t)
            try_write(a, t)
            continue
        if kind == "C":
            s, i = a, b
            if s < S - 1:
                if serial:
                    advance(s, t)
                else:
                    start_send_indep(s, t)
        elif kind == "D":
            h = a
            arrived[h] = max(arrived[h], b)
            tq = t + delack if (delack > 0 and b % n == 0) else t
            ta = ack_cls[h].enqueue(tq, ack_bytes) if ack_bytes > 0 else ack_cls[h].enqueue(tq, 0.0)
            push(ta, "A", h, b)
            do_read(h, t, 0)
            recv_done_check(h + 1, t)
        elif kind == "U":
            h = a
            if b > rknown[h]:
                rknown[h] = b
                try_send(h, t)
        elif kind == "A":
            h = a
            if b > acked[h]:
                if ss:
                    cwnd[h] = min(float(nW), cwnd[h] + (b - acked[h]))
                    t0 = sendt[h].pop(b, None)
                    if t0 is not None:
                        srtt[h] = 0.875 * srtt[h] + 0.125 * (t - t0)
                acked[h] = b
                try_write(h, t)     # sender stage of hop h is stage h
                try_send(h, t)
    fin = [max(x for x in comp_end[s] + send_end[s] if x is not None) for s in range(S)]   # GPU idle (tidy_profiling syncs)
    return fin, comp_end[S - 1]


if __name__ == "__main__":
    import time
    import numpy as np
    t0 = time.time()
    for d in (0.0, 0.01, 0.05, 0.1):
        D = np.full((4, 4), d); B = np.full((4, 4), 125e6)
        fin, last = phase([0, 1, 2, 3], D, B, [0.03] * 4)
        print("homo", d, round((last[-1] - last[-17]) / 16 * 1e3, 1), round(fin[-1] / 67 * 1e3, 1))
    D = np.full((4, 4), 0.002); B = np.full((4, 4), 500e6)
    D[2, 3] = D[3, 2] = 0.03; B[2, 3] = B[3, 2] = 100e6
    fin, last = phase([0, 1, 2, 3], D, B, [0.03] * 4)
    print("T4", round((last[-1] - last[-17]) / 16 * 1e3, 1))
    print("time", time.time() - t0)
