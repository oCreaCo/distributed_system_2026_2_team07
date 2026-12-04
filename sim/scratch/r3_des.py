"""Round 3: chunk-level event simulation of one GPipe phase (forward or backward) of one pipeline replica,
following DT-FM's GpipeAsync + NCCL p2p semantics.

Per hop (sender stage -> receiver stage), message = act bytes split in chunks of u bytes. Global chunk index k on the hop.
  w[k]   sender kernel has written chunk k into its send-side buffer (NCCL FIFO + socket sndbuf), capacity Ns chunks
  dep[k] chunk k starts on the wire: after w[k], after dep[k-1] + u/bw (serialization), and TCP window: after
         acc[k-Nw] + l (receiver took chunk k-Nw out of the socket; the window update needs l to reach the sender)
  acc[k] receiver proxy moves chunk k from the socket into NCCL's recv FIFO (capacity Nr chunks): after arrival
         dep[k] + u/bw + l, after acc[k-1], and after dr[k-Nr] (FIFO slot freed by the recv kernel)
  dr[k]  recv kernel copies chunk k out: after acc[k], dr[k-1], and the kernel start of its message
Per stage s (NCCL kernels of one communicator are serialized in host launch order when serial=True; DT-FM launch order
per micro-batch is recv(i), send(i); compute runs on the default stream, waits for recv(i)):
  Rstart_i(s) >= Send_{i-1}(s) (serial) or Rend_{i-1}(s) (separate streams, no serialization)
  comp_i(s) ends at max(Rend_i(s), comp_{i-1}(s)) + c_s
  Sstart_i(s) >= comp_i(s) end, and Rend_i(s) (serial; implied by compute anyway), Send_{i-1}(s)
Returns per-stage completion time of the last compute, and per-message timing of the last stage.
Backward = same with the stage order reversed (data flows from stage S-1 to 0).
"""
import math

MiB = 1 << 20


def phase(lat, bw, comp, M=64, act=8 * MiB, u=MiB, Ns=4, Nw=8, Nr=4, serial=True, ovh=0.0, rtt_ack=None):
    """lat[h], bw[h] (s, bytes/s) for hop h = stage h -> h+1 in data-flow order; comp[s] per-micro-batch compute.
    Ns / Nw / Nr in chunks. ovh: fixed per-message overhead added to each kernel (s). Returns (finish times per stage,
    last-stage compute end per message)."""
    S = len(comp)
    H = S - 1
    n = int(math.ceil(act / u))
    # per hop histories (lists, indexed by global chunk index)
    W = [[] for _ in range(H)]
    DEP = [[] for _ in range(H)]
    ACC = [[] for _ in range(H)]
    DR = [[] for _ in range(H)]
    tx = [u / bw[h] for h in range(H)]
    prev_send_end = [0.0] * S
    prev_recv_end = [0.0] * S
    prev_comp = [0.0] * S
    last_kernel_end = [0.0] * S
    out_last = []
    for i in range(M):
        recv_end_here = 0.0     # Rend_i of the stage currently being processed (from hop h-1)
        for s in range(S):
            # receive of message i (stage s > 0) was computed while processing hop s-1 below; compute:
            if s == 0:
                cend = prev_comp[0] + comp[0]
            else:
                cend = max(recv_end_here, prev_comp[s]) + comp[s]
            prev_comp[s] = cend
            if s == S - 1:
                out_last.append(cend)
                break
            # send of message i on hop s
            h = s
            sstart = max(cend, prev_send_end[s])
            if serial:
                sstart = max(sstart, last_kernel_end[s])
            sstart += ovh
            # receiver kernel start for message i on stage s+1
            if serial:
                rstart = last_kernel_end[s + 1]          # its previous kernel = send of i-1 (or recv i-1 on last stage)
            else:
                rstart = prev_recv_end[s + 1]
            rstart += ovh
            w, dep, acc, dr = W[h], DEP[h], ACC[h], DR[h]
            l = lat[h]; t = tx[h]
            for j in range(n):
                k = len(w)
                wk = sstart if j == 0 else w[-1]
                if k >= Ns:
                    wk = max(wk, dep[k - Ns])
                w.append(wk)
                dk = wk
                if k:
                    dk = max(dk, dep[k - 1] + t)
                if k >= Nw:
                    dk = max(dk, acc[k - Nw] + l)
                dep.append(dk)
                ak = dk + t + l
                if k:
                    ak = max(ak, acc[k - 1])
                if k >= Nr:
                    ak = max(ak, dr[k - Nr])
                acc.append(ak)
                rk = max(ak, rstart)
                if k:
                    rk = max(rk, dr[k - 1])
                dr.append(rk)
            send_end = w[-1]
            recv_end = dr[-1]
            prev_send_end[s] = send_end
            last_kernel_end[s] = send_end
            prev_recv_end[s + 1] = recv_end
            last_kernel_end[s + 1] = recv_end
            recv_end_here = recv_end
    return prev_comp, out_last


if __name__ == "__main__":
    import time
    t0 = time.time()
    c = [0.04] * 4
    for d in (0.0, 0.01, 0.05, 0.1):
        fin, last = phase([d] * 3, [125e6] * 3, c)
        print(d, (last[-1] - last[-17]) / 16, fin[-1] / 67)
    print("T4", (lambda r: (r[1][-1] - r[1][-17]) / 16)(phase([0.002, 0.002, 0.03], [500e6, 500e6, 100e6], c)))
    print("time", time.time() - t0)
