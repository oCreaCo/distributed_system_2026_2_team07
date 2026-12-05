# Simulator v3 exploration registry (rounds 1-10, 2026-12-05)

## Status (after round 10; model reference: docs/simulator.md, round summary: docs/worklog/2026-12-05_1025_simulator-v3-summary.md, round 10: docs/worklog/2026-12-05_1100_simulator-v3-round10.md)

- **Current default: v3.1** = `sim/stepsim.py` + `sim/theta.json` (13 entries, rank0 fit targets; pipeline has no fitted
  parameter: `sock_buf_mb` 4.5 and `fill_k` 14 fixed). 120-run LOTO MAPE 4.2% (PP8 6.7%), pairs 417/438, Spearman 0.947,
  top-1 regret max 1.99%; fit without PP8 -> PP8 6.1%; 11-03 only -> 11-15 3.6%; holdout 3.6%.
  Options kept but not default: `theta_v31_phase.json` (phase targets, LOTO 3.8%, ranking within noise; recommended target
  for the next refit), `theta_v31_deploy.json` (uncontended optimizer rate 2.10 s/Gparam, prediction only; rankings and
  scores unchanged within noise). v3 / v2 remain selectable by theta length (11 / 10).
- **New version v3.2 (round 10, not the default)** = `sim/theta_v32.json` (15 entries): v3.1 + TCP in-flight limit per
  connection `inflight_mb` 4 (Linux tcp_wmem max; sender capacity = that + NCCL FIFO 1 MiB) + netem wire bytes `wire_eff`
  1448/1514, both fixed. LOTO 3.6% (PP8 5.4%), pairs 422 (band 422-423 vs v3.1 416-420), Spearman 0.952, regret max 1.99%;
  PP8-excluded 4.9%; date split 2.67% 100/101; big-N vs the round-10 event model tau 0.891, 8/12. Scores under v3.2:
  agent_cc 1.207 / 1.212, EvoX 1.207 / 1.209, adaevolve 1.244 / 1.308 (train / held-out;
  v3.1 1.191 / 1.188, 1.192 / 1.176, 1.230 / 1.304), same order; caches `output/sim_v32/`, `score_ver.py ... v32`.
- **Open problems, and the data that would close them**
  1. NCCL p2p channels per peer (2 for PP <= 4, 1 for PP8) is assumed, not observed on the pods; it carries v3.1's PP8
     accuracy. -> calib3 `c3_p8_T1rev_ch2` / `c3_p4_T1rnd0_ch1` (v3.1 predicts 26.9 / 44.6 s vs 39.2 / 29.5 s with the
     default rule) and `c3_p8_T1rev_bigbuf` (23.2 s), with NCCL_DEBUG logs of the channel count (`k8s/calib3/`).
  2. kappa: PP8 periods show about half of the middle-stage compute (paired phases 0.41-0.61, model 1.00); NCCL kernel
     serialization (round 6) and proxy buffering (round 7) do not explain it. -> per-rank tidy traces of the existing and
     calib3 PP8 runs (fields in `k8s/calib3/README.md`: backward - forward of the middle-stage `comp.dur`, R(i+1) = recv end
     - send end) and `ss -tinm` socket state during a phase; `c3_p8_T1rev_b16` separates steady state from fill.
  3. DP8 chain and NCCL ring order are unmeasured (8 GPUs only); chain vs star moves N64 decisions by up to 12% (tau 0.85).
     -> calib3 `c3_p2d4_c2s305_chainA/B` (DP4 chain vs star: 63.4 / 86.1 s vs star 90.9 / 66.6 s) and NCCL ring logs; DP8
     needs more GPUs.
  4. Long-RTT window limit: explained in round 10 as in-flight (send buffer, 4 MiB) != message capacity (v3.2; T2_dplocal
     -9.9 -> -4.3%, homo_d100 -7.9 -> -5.1%). Assumed, not observed: tcp_wmem max 4 MiB and receive window >= 4.5 MiB per
     connection on the pods, netem counting header bytes. -> `ss -tinm` (snd_wnd, wmem_queued, rcv_space), sysctl and
     `uname -r` on the pods; iperf3 goodput / tc rate on one hop.
  4b. PP2 vs v3 (round 10): the slow-start fill (14 d per phase) is not visible in measured PP2 phases; the 12-layer stage
     compute is off. -> per-stage compute of a PP2 run (tidy traces).
  5. Optimizer CPU contention: calibration pods shared one host (opt_per_gparam 13.49 is the contended rate); the scored
     setting has no host notion. -> runs with known host placement (node CPU count, pod placement, per-rank optimizer windows).
  6. Extrapolation: calibration is N = 8 only, scoring goes to N = 64 (PP8 x DP8); no measurement can close this on 8 GPUs.


Running log of every hypothesis tried. All LOTO numbers use the same procedure as `sim/compare_versions.py`
(`fit_two_stage` on all 120 runs from v1 theta + `dp_bw_eff` 0.9 (+ candidate extras), then per held-out topology a refit
started from that point). Harness: `sim/scratch/harness.py` (reproduces v2 exactly), candidates `sim/scratch/cands2.py`.
Ranking: within (topology, PP x DP) groups, pairs with |measured diff| < 1% skipped. MAPE in %.

Baseline **v2**: MAPE 10.8 (11-03 8.3, 11-15 14.5, PP8 26.0, PP4 9.3, PP2 10.0) | pairs 391/438 | Spearman 0.854 |
top-1 regret mean 1.19% / max 6.66% (misses: s100 6.7, c2s305/pp4 3.2, c2s305/pp2 5.6).

## Phase-level evidence (diagnostic, in-sample; `sim/scratch/phase.py`, `phasefit2.py`, `lam_by_group.py`)

Per-micro-batch forward period = forward phase of the last stage of the slowest replica / (M+S-1).

- Homogeneous PP4 sweep: period ~= 2*l + x (l one-way delay, x = 8.39 MB / bw) for d = 0/10/50/100 ms, b = 0.3/1/3 Gbit.
- T4 (one 30 ms / 0.8 Gbit hop between 2 ms hops): period = x + 0.012 s, *less* than l + x (v2's link time). The bottleneck
  hop's own latency is mostly hidden (messages pipeline on it).
- Same topology c2s305: PP8 best (6 other slow hops, sum of their delays 0.157 s) period 0.234 s vs PP4 best
  (2 other slow hops, 0.058 s) 0.133 s with the same bottleneck hop (29 ms / 0.79 Gbit, x = 0.085). Difference 0.10 s
  ~= difference of the other hops' delay sums (0.099 s). T1 PP8 reversed (7 hops of 11 ms) vs identity (1 slow hop):
  0.125 vs 0.065 s; 6 extra hops * 11 ms = 0.066 s.
- => period ~= x_bottleneck + lambda * (sum of the other hops' one-way delays). Implied lambda per run: PP8 0.8-1.6,
  PP4 0.4-1.0 (11-03 T-family mostly 0.5-0.6). Regression of the excess on upstream / downstream delay sums shows no
  clear direction asymmetry (PP4 up 0.34 / down 0.50; PP8 0.94 / 0.88).
- Phase-level in-sample fits (forward only, MAPE): v2 form 14.7%, x_b + 0.09 l_b + 0.61 sum_rest 6.9%,
  stage max+k*min (LINK_SUM partial) 8.4% (PP8 31.6%), sum of all link times 7.0%.

## LOTO candidates (pipeline term only; DP / optimizer model unchanged unless noted)

| # | candidate | extra params | MAPE all (03/15/PP8) | pairs | Spearman | regret mean/max | verdict |
|---|---|---|---|---|---|---|---|
| 0 | v2 | - | 10.8 (8.3/14.5/26.0) | 391 | 0.854 | 1.19/6.66 | baseline |
| 1 | v2 link time + lam*sum(all hop l) | 1 | 10.4 (7.9/13.9/26.1) | 389 | 0.843 | 1.73/8.69 | rejected: fit drives lam -> 0 (from 0.1 and 0.5) |
| 2 | v2 link time + lam*(sum l - l_bottleneck) | 1 | 10.3 (7.9/13.7/23.8) | 396 | 0.866 | 0.77/5.65 | lam 0.056; small gain |
| 3 | #2 + mu*l_bottleneck (mu free) | 2 | 5.9 (4.3/8.3/19.7) | 407 | 0.897 | 0.58/5.65 | mu -> -1 (bound) = bottleneck latency removed; leads to #5 |
| 4 | link time x only, + lam*sum(all l) | 1 | 8.1 (5.5/12.0/33.8) | 396 | 0.872 | 0.58/5.65 | lam 0.16; PP8 worse |
| **5** | **link time x only (no latency), + lam*(sum l - l_bottleneck)  ("x_rest")** | **1** | **6.7 (5.4/8.7/21.2)** | **408** | **0.888** | **0.58/5.65** | **best; lam 0.524, W 8.35 MB** |
| 6 | #5 + mu*l_bottleneck | 2 | 6.7 (same) | 408 | 0.888 | 0.58/5.65 | mu -> 0 |
| 7 | #5 with separate pipeline TCP window W_pp | 2 | 7.3 (6.6/8.4/19.6) | 399 | 0.871 | 2.43/29.5 | rejected: unstable (T2 fold) |
| 8 | #4 with separate W_pp | 2 | 8.2 | 391 | 0.860 | 2.42/29.5 | rejected |
| 9 | #5 + k*sum(other hops' x) | 2 | 6.7 | 408 | 0.897 | 0.58/5.65 | k -> 0 |
| 10 | #5 + eps per hop | 2 | 6.3 (4.8/8.5/20.5) | 405 | 0.887 | 1.13/8.88 | rejected: regret T1 8.9% |
| 11 | #5 + stage pair coupling k*min(in,out) | 2 | 6.7 | 408 | 0.897 | 0.58/5.65 | k -> 0 |
| 12 | #5 with no TCP window (W = 1000 fixed) | 1 | 9.3 (10.4/7.7/14.0) | 399 | 0.863 | 0.78/5.65 | rejected: 11-03 worse |
| 13 | #4 with no TCP window | 1 | 10.2 | 395 | 0.866 | 0.77/5.65 | rejected |
| 14 | #5, other hops weighted by x_h / x_b ("restw") | 1 | 7.9 (7.0/9.3/22.0) | 404 | 0.889 | 0.58/5.65 | rejected |
| 15 | #14 with lam fixed 1 / 0.8 | 0 | 8.4 / 7.6 (PP8 12.1 / 17.3) | 400 / 405 | 0.841 / 0.847 | 1.66/14.1 | rejected: c2s305/pp8 regret 14% |
| 16 | #5, hop penalty min(l, s*x_h) | 2 | 6.9 | 408 | 0.897 | 0.58/5.65 | no gain |
| 17 | #5, hop penalty l*min(1, x_h/x0) | 2 | 6.7 | 401 | 0.881 | 0.58/5.65 | no gain |
| 18 | #5, hop penalty min(l, cap) | 2 | 6.7 | 408 | 0.888 | 0.58/5.65 | cap -> 71 ms (inactive) |
| 19 | global in-flight window: period >= kappa*sum_h(2 l_h + x_h) (no hop term) | 1 | 6.8 (5.8/8.3/13.8) | 408 | 0.848 | 1.46/14.1 | rejected: c2s305/pp8 top-1 miss 14% (sum is placement-blind to the bottleneck) |
| 20 | #19 with a=1 | 1 | 6.7 (5.6/8.4/14.2) | 410 | 0.855 | 1.33/14.1 | rejected (same) |
| 21 | #19 + #5 | 2 | 6.8 | 408 | 0.848 | 1.46/14.1 | lam -> 0 |
| 22 | #5 with bottleneck = argmax_h (x_h - lam*l_h) ("restv", deterministic tie-breaking) | 1 | 6.7 (5.4/8.7/21.2) | 408 | 0.888 | 0.58/5.65 | identical to #5; preferred definition |

Robustness of #5:
- LOTO refits started from the fixed start point instead of the fit-on-all point: v2 unchanged (10.8, 391, 0.854,
  1.19/6.66); #5 MAPE 7.4 (6.4/8.7/21.3), pairs 407, Spearman 0.896, regret 0.58/5.65.
- lam fixed (not fitted), pairs / MAPE all / PP8: 0.0: 389 / 10.1 / 40.2; 0.3: 403 / 7.3 / 28.2; 0.4: 406 / 6.7 / 24.1;
  0.5: 407 / 6.5 / 19.9; 0.6: 406 / 7.1 / 15.8; 0.7: 408 / 7.0 / 11.7; 0.8: 410 / 7.1 / 8.5; 1.0: 401 / 8.2 / 5.9.
  Ranking gain is not a knife-edge: 403-410 pairs for lam in [0.3, 0.8]. lam = 0 (only dropping the latency from the link
  time) gives no gain, so the hop-sum term is what helps.
- Phase residual targets (fit procedure variant, both models): with pipeline-wide phase times (max over ranks) instead of
  rank 0: v2 10.4 / 387 / 0.846; #5 7.5 (7.1/8.0/14.9) / 410 / 0.884, lam 0.68. Without phase residuals: v2 9.6 / 389;
  #5 7.5 / 408. Kept the original procedure (rank 0 phases) for comparability.

## DES protocol models (diagnostic; `sim/scratch/des.py`, `des2.py`)

Discrete-event GPipe forward with per-message protocols, no fitted parameters, vs measured forward period:
- P3 independent send/recv streams, receiver posts next recv when the previous one completes, CTS one-way: period = 2l+x
  per link. Fits homo exactly, but T4 +45%, PP8 -41% (c2s305 best). MAPE 29%.
- P1 NCCL ops serialized per GPU (R_i, S_i, R_i+1, ...), CTS rendezvous: fits PP8 (c2s305 -4%, T1 rev +17%) but PP4 +84%,
  homo +50-130%. MAPE 67%.
- P1 with a receive buffer taking a fraction q of the message before the receiver's kernel runs: q in 0..1 -> MAPE 67 ->
  22%, always overestimates PP4 (+23-76%) while PP8 is best at q = 0.5 (9.5%). No single q fits both.
- Conclusion: neither pure protocol explains PP4 and PP8 together; the phenomenological hop-sum term does better.

## DP model: NCCL ring chain instead of a star (adopted)

DT-FM's `CentralPSDP` (`DT-FM/data_parallel/dist_dp_central_ps.py`) does `dp_comm.reduce(grad, dst=0)` and then
`dp_comm.broadcast(grad, src=0)` on one flattened tensor. NCCL runs reduce / broadcast as a chunk-pipelined chain along
its ring; assumed ring order = DP rank order (NET-only topology). Time per collective = grad_bytes / (slowest chain link)
+ sum of the chain latencies; reduce chain 1 -> 2 -> ... -> D-1 -> 0, broadcast chain 0 -> 1 -> ... -> D-1.
v2's star (every replica <-> replica 0, max of 2(l + g/bw)) is identical for DP = 2, so only the PP2 x DP4 runs move.

Measured rank-0 optimizer phase vs T_dp (v2 theta, no refit; optimizer alone ~9 s):

| run | measured O | star T_dp | chain T_dp |
|---|---|---|---|
| p2d4_c2s305_best | 43.3 | 27.1 | 44.6 |
| p2d4_c2s305_bestrev | 47.9 | 29.8 | 48.9 |
| p2d4_c2s305_median | 39.5 | 48.8 | 39.3 |
| p2d4_c2s305_worst | 52.0 | 48.8 | 48.9 |
| p2d4_c2s323_best | 64.5 | 64.2 | 65.8 |
| p2d4_c2s323_bestrev | 71.1 | 64.2 | 72.2 |
| p2d4_c2s323_median | 63.6 | 65.7 | 65.8 |
| p2d4_c2s323_worst | 65.4 | 72.1 | 68.3 |

This also explains the PP2 x DP4 direction effect (bestrev / best measured 1.062 and 1.076): reversing the stage order
changes which DP chains carry the larger stage-0 gradients.

| # | candidate | extra params | MAPE all (03/15/PP8/PP2) | pairs | Spearman | regret mean/max | verdict |
|---|---|---|---|---|---|---|---|
| 23 | #22 + DP ring chain | 1 (hop_lat) | 6.3 (5.3/7.8/21.1/3.5) | 411 | 0.928 | 0.23/1.99 (no group > 2%) | superseded by #26 |
| 24 | #23 with the ring in reverse order | 1 | identical | 411 | 0.928 | 0.23/1.99 | not identifiable (symmetric matrices give the same link multiset) |
| 25 | v2 pipeline + DP ring chain (ablation) | 0 | 10.5 (8.3/13.8/26.0/6.9) | 394 | 0.895 | 0.84/6.66 | DP part alone: +3 pairs, fixes c2s305/pp2 top-1 |

Ablation summary vs v2 (391 pairs, Spearman 0.854): pipeline hop term only (#22) 408 / 0.888; DP chain only (#25)
394 / 0.895; both (#23) 411 / 0.928.

## Checks of #23 (intermediate candidate, before the S scaling)

- `sim/compare_versions.py` (same procedure as v2): v3 LOTO MAPE 6.3% (11-03 5.3, 11-15 7.8, PP8 21.1), pairs 411/438,
  Spearman 0.928, top-1 regret 0.23% mean / 1.99% max (v2: 10.8%, 26.0% PP8, 391, 0.854, 1.19/6.66).
- Per group (LOTO, pairs v2 -> v3): T1 176 -> 186/201, T2 40 -> 39/41, T3 13 -> 14/15, homo 13 -> 14/14,
  s100 30 -> 33/35 (top-1 regret 6.66% -> 0), s102 11 -> 14/17, c2s305/pp2 4 -> 6/6 (regret 5.65% -> 0),
  c2s323/pp2 5 -> 6/6, c2s305/pp4 regret 3.18% -> 0; c2s305/pp8 regret 0 -> 0.14%; PP8 MAPE c2s305 34.5 -> 26.2,
  c2s323 18.5 -> 20.7 (worse).
- LOTO from the fixed start point: 6.8%, 409 pairs, 0.924, 0.23/1.99.
- Date split (fit on the 74 runs of 11-03 only, test on the 46 runs of 11-15): v2 MAPE 14.5%, PP8 26.6%, pairs 87/101,
  Spearman 0.817, regret 2.12/6.66; v3 10.5%, PP8 **30.9%** (worse), 96/101, 0.924, 0.40/1.99; hop_lat fitted 0.30.
- hop_lat fixed (not fitted): 0.3: 406 pairs, PP8 28.2%; 0.7: 410, PP8 11.7%, regret max 3.18%; 1.0: 392, PP8 5.9%,
  one fold blows up (T5 regret 41%). PP8 alone wants ~1, the PP4-heavy 11-03 data ~0.5; the fit takes 0.53.
- Theta start-point sensitivity: default start vs v1-theta start: beta -8.8%, opt_per_gparam +1.1%, the rest < 0.5%
  (hop_lat -0.07%).
- Untouched holdout (17 runs, run once for the chosen candidate, not tuned on): see the worklog / compare_versions:
  v2 MAPE 11.6%, ratio |err| 7.1%, sign 8/10, geomean 1.175 (measured 1.139); v3 5.2%, 4.4%, 10/10, 1.122.
  (The pipeline-only candidate #22 was checked once before the DP change: 5.1%, 4.3%, 10/10, 1.124; the holdout runs are
  all PP4 x DP2, so the DP chain does not touch them.)
- predict cost (pure Python, same machine): N8 0.022 ms (v2 0.015), N64 PP8xDP8 0.160 ms (v2 0.123).

## Not explained / open (written for #23; see the update below)

- PP8 still under-predicted (LOTO 21%): implied hop_lat for PP8 is 0.8-1.6 vs 0.4-0.9 for PP4. Not explained by
  hop-count, bandwidth weighting, saturation, compute hiding, global in-flight window or serialized-NCCL DES models
  (all above). Needs a per-message trace: DT-FM has `--profiling tidy_profiling` (per micro-batch recv / comp / send
  CUDA events) - one PP8 and one PP4 run on the same topology would show which wait grows with the hop count.
- Pipeline direction effect in PP4 / PP8 (up to 3%) is not modelled; in PP2 it is now explained by the DP chain.

## Hop penalty proportional to the pipeline size (adopted: final v3)

Implied lambda per run was ~2x larger in PP8 than in PP4 on the same topology. Hypothesis: the per-hop latency penalty
scales with the pipeline communicator size S, lam = hop_lat * S / 4 (no extra parameter). A possible cause: NCCL master
(`src/graph/paths.cc`, ncclTopoComputeP2pChannels) halves `p2pnChannelsPerPeer` on multi-node communicators until
peers x channels fit `p2pnChannels`, i.e. fewer p2p channels (less data in flight) per peer with more ranks. Not verified
for the NCCL version in the pods (assumption).

| # | candidate | extra params | MAPE all (03/15/PP8/PP4/PP2) | pairs | Spearman | regret mean/max | verdict |
|---|---|---|---|---|---|---|---|
| **26** | **#23 with lam = hop_lat * S/4 = final v3** | **1** | **5.0 (4.6/5.5/8.4/4.7/3.6)** | **418** | **0.943** | **0.22/1.99** | **adopted; hop_lat 0.413** |
| 27 | #23 with lam = hop_lat * (S/4)^gamma, gamma free | 2 | 5.3 (4.3/6.7/5.9/5.4/3.8) | 415 | 0.914 | 0.23/1.99 | gamma 1.9; worse ranking than gamma = 1 |
| 28 | #22 (star DP) with S scaling (ablation) | 1 | 5.3 (4.6/6.4/8.4/4.7/7.9) | 414 | 0.884 | 0.58/5.65 | DP chain still needed for PP2 |

Checks of #26 (`sim/scratch/audit2.py`):
- Per group vs #23: T1 186 -> 190/201, T2 39 -> 40/41, s100 33 -> 35/35, c2s305/pp8 MAPE 26.2 -> 7.4, c2s323/pp8
  20.7 -> 11.5, c2s305/pp8 regret 0.14 -> 0; c2s305/pp4 MAPE 7.7 -> 8.9, s102 6.1 -> 7.2. No group loses pairs vs v2.
- Date split (fit 11-03 only -> 11-15): MAPE 8.1% (PP8 17.1%), pairs 96/101, Spearman 0.907, regret 0.41/1.99
  (v2: 14.5%, 26.6%, 87, 0.817, 2.12/6.66; #23: 10.5%, 30.9%, 96, 0.924, 0.40/1.99).
- Fit with every PP8 run removed, predict the 10 PP8 runs: v2 26.0% (bias -24.2%), #23 30.3% (-30.3%), #26 19.9% (-19.9%).
  The S scaling is not fitted to PP8 data and still moves PP8 the right way.
- LOTO from the fixed start point: 5.0%, 417 pairs, 0.934, 0.22/1.99.
- Theta start-point sensitivity: beta -9.1%, opt_per_gparam +1.1%, rest < 0.5%.
- Holdout (17 runs; third and final look, after the choice; holdout is PP4 x DP2 only, so it sees the change only through
  the refitted theta): MAPE 5.2%, ratio |err| 3.9%, sign 10/10, geomean 1.143 (measured 1.139). v2: 11.6%, 7.1%, 8/10,
  1.175.
- predict cost: 1.3-1.5x v2 (N8 ~0.02-0.04 ms, N64 PP8xDP8 ~0.16-0.32 ms depending on machine load).

Open after #26:
- PP8 with no PP8 data in the fit is still under-predicted by 20%; the S scaling is a fitted form, not a derived mechanism.
  Needs tidy_profiling traces + NCCL_DEBUG=INFO (channels per peer) for PP8 and PP4 on one topology.
- DP chain verified on DP4 only (8 runs); DP8 (N64) is extrapolation. A PP1 x DP8 run on 8 GPUs would test it.
- Pipeline direction effect in PP4 / PP8 (1-3%) not modelled.

# Round 2 (2026-12-05 04:45-12:00): robustness, PP8 / direction follow-ups, scoring under v3

Scripts: `sim/scratch/cands3.py` (v3-based candidate family + `strict()`: PP8-excluded fit -> PP8 runs, and 11-03-only fit ->
11-15 runs), `r2_groups.py` (per group), `r2_noise.py` (start-point noise), `r2_folds.py` (per-fold theta),
`r2_implied.py` (per-run implied lambda), `r2_variants.py` / `r2_reopt.py` / `r2_rank.py` (big-N sensitivity),
`score_ver.py` + `r2_score_all.sh` (v2 vs v3 scoring). Holdout (17 runs) not used for any choice in this round.

## Measurement noise of the LOTO ranking metrics (`r2_noise.py`)

The same model refitted from hop_lat start 0.3-0.7 gives identical MAPE / regret but pairs 417-418 and Spearman
0.934-0.943 (one near-tie pair flips; the v3 numbers 418 / 0.943 are the upper end). Differences of 1 pair / 0.01 rho
between candidates are noise. Compare candidates over the same 5 starts.

## Per-fold theta (v3 LOTO, `r2_folds.py`)

Compute parameters identical across folds (stage-1 notc fit). Spread (max-min)/fit-on-all over the 12 folds: hop_lat 0.393-0.422
(7%), tcp_window_mb 7.79-8.37 (7%), dp_bw_eff 0.891-0.912 (2%), beta 0.030-0.140 (97%, T5 fold low; beta only matters
where DP and optimizer overlap), alpha and lat_fixed ~0 in every fold. Note: refitting stage 1 from theta_all moves
opt_per_gparam 13.48 -> 13.71 (+1.7%): the notc fit is flat in that direction (start-point dependence, already known).

## Implied lambda per run (`r2_implied.py`, v3 theta)

PP4 median 0.48 (IQR 0.40-0.64), PP8 median 1.00 (IQR 0.89-1.06). Runs with a single long-latency hop and nearly no
other slow hop (T4, T5_paper, s100/s102 dtfm, s101 adaevolve/evox, c2s323 PP4 median) have implied lambda 1.7-3.0, i.e. are
under-predicted: part (~0.07-0.24) of the bottleneck's own latency is visible. Runs whose hops are all near-saturated
(c2s305 PP4 best 0.93, s100 sim375 0.87, and the holdout N8_s1 agentcc slow replica ~0.9 from its fwd phase) have high lambda;
hops with slack have ~0.4-0.5. Within PP8 lambda falls with the rest-latency sum (corr -0.67).

## Candidates (LOTO from the v3 start, strict checks; v3 reference: 5.0 (PP8 8.4) | 417-418 | 0.934-0.943 | 0.22/1.99 |
PP8-excluded 19.9% (bias -19.9) | date split 8.05% (PP8 17.1) 96/101 0.924 0.40/1.99)

| # | candidate | extra | LOTO MAPE (PP8) | pairs | rho | regret | PP8-excl | date split MAPE (PP8) pairs rho regret | verdict |
|---|---|---|---|---|---|---|---|---|---|
| 29 | + mu * l_b (bottleneck latency, x S/4 or not) | 1 | 5.0 (8.4) | 418 | 0.943 | 0.22/1.99 | 19.9 | same | mu -> 0 again |
| 30 | lam ~ (S-1)/3 (hop count) | 0 | **4.9 (6.5)** | 417-418 | 0.934-0.943 | 0.22/1.99 | 16.5 | 7.6 (13.8) 95 0.907 0.40/1.99 | small MAPE gain, ranking equal; not adopted |
| 31 | lam ~ (S/4)^2 | 0 | 5.3 (6.0) | 414 | 0.914 | 0.22/1.99 | **5.9 (bias +0.9)** | 7.1 (6.8) 95 0.912 | extrapolates PP8 but loses s102 pairs (14 -> 11); the exponent is chosen knowing PP8, so the PP8-excluded number is not out of sample |
| 32 | lam constant (= #23) | 0 | 6.3 (21.1) | 410 | 0.928 | 0.22/1.99 | 30.3 | 10.5 (30.9) | rejected (as round 1) |
| 33 | + c0 per non-bottleneck hop | 1 | 4.9 (8.3) | 418 | 0.943 | 0.22/1.99 | 18.2 | 7.2 (14.5) | c0 -> 0 |
| 34 | upstream / downstream of bottleneck: lam, r*lam | 1 | 5.0 (6.6) | 414 | 0.914 | 0.30/3.18 | 8.4 | 8.7 (19.5) 94 0.811 | r = 3.0; worse ranking |
| 35 | only hops upstream of the bottleneck | 0 | 5.2 (5.9) | 415 | 0.926 | 0.14/1.99 | 21.2 | 8.3 93 0.828 regret max 14.1 | rejected |
| 36 | only hops downstream | 0 | 5.2 (6.4) | 410 | 0.885 | 1.17/14.1 | 7.1 | 7.5 (12.1) 95 0.921 | rejected: c2s305 PP8 top-1 14% |
| 37 | absolute position weights (h+1)/2 fwd, (S-1-h)/2 bwd | 0 | 5.2 (10.2) | 415 | 0.929 | 0.22/1.99 | 16.6 | 8.4 (18.1) | no gain |
| 38 | #37 reversed | 0 | 5.3 (10.7) | 417 | 0.939 | | 20.6 | 8.2 | no gain |
| 39 | #37 squared | 0 | 5.7 (7.9) | 414 | 0.926 | 0.10/1.38 | 17.9 (bias +) | 8.0 (11.2) | no gain |
| 40 | other hops weighted by load min(1, x_h/x_b) | 0 | 5.5 (10.5) | 416 | 0.941 | 0.22/1.99 | 12.7 | 8.8 (20.0) 96 0.878 regret max 14.1 | hop_lat stable without PP8 (0.43 vs 0.48) but worse MAPE |
| 41 | load weights squared | 0 | 6.0 (13.8) | 417 | 0.934 | 0.23/1.99 | 8.7 (bias +3.3) | **7.6 (11.6) 98/101 0.948 0.40/1.99** | best date split, worst LOTO MAPE; not adopted |
| 42 | plain lam + load-weighted lam2 | 1 | = #40 | | | | | | plain lam -> 0 (data prefer load weighting) |
| 43 | #40 / #41 without S scaling | 0 | 7.2 / 7.5 (21.7 / 22.0) | 408 / 403 | | | 28.1 / 26.1 | | load weighting does not replace the S scaling |
| 44 | DP chain + 4 MB chunk fill per chain link | 0 | 5.0 (8.3) | 418 | 0.943 | 0.22/1.99 | 19.9 | 8.07 | no effect at DP <= 4 |
| 45 | star DP with S scaling (= #28) | 0 | 5.3 (8.4) | 415 | 0.902 | 0.58/5.65 | 20.2 | 9.1 93 0.851 | rejected (as round 1) |
| 46 | **DP head start**: T_dp = max_s (DP_s - s * P_bwd) | 0 | 5.1 (8.3) | 417-418 | **0.938-0.947** | **0.13/1.99** | 19.8 | 8.2 (17.1) 96 **0.931 0.23/1.99** | consistent small gain (fixes c2s323 PP4 top-1 1.38% -> 0); see below |
| 47 | #46 per stage: max_s [overlap(opt_s, DP_s, beta) - s * P_bwd] | 0 | 5.1 (8.3) | 418 | 0.947 | 0.13/1.99 | 19.8 | 8.2 96 0.931 0.23 | same as #46 |
| 48 | #30 + #46 | 0 | 5.0 (6.4) | 417-418 | 0.939-0.948 | 0.13/1.99 | 16.4 | 7.7 (13.8) 95 0.919 0.23/1.99 | best LOTO overall but every delta is within ~1 noise band; not adopted |

#46 mechanism: GPipe backward ends at stage S-1 first; stage s finishes s backward periods before stage 0, and DT-FM calls
the DP reduce / optimizer right after its own backward (no barrier in between: `sgd_iter` barrier is after optimizer_step).
So the DP sync of a later stage has a head start of s * P_bwd. Zero parameters, physically grounded, but only a few
tenths of a second at PP4 and the measured PP4 direction effect is larger (below).

## Direction effect (PP4 / PP8), from per-rank phases

| pair | measured rev/best | v3 | rank-0 opt phase best / rev (measured) | v3 opt |
|---|---|---|---|---|
| p4d2 c2s305 | 0.969 | 0.987 | 16.41 / 14.65 | 14.64 / 14.09 |
| p4d2 c2s323 | 0.986 | 1.000 | 13.29 / 12.83 | 13.65 / 13.65 |
| p8 c2s305 | 1.001 | 1.000 | 0.80 / 1.30 | 2.89 |
| p8 c2s323 | 0.980 | 1.000 | 2.07 / 0.91 | 2.89 |

The PP4 x DP2 difference sits in the optimizer phase (fwd / bwd per GA step agree within 0.1-0.3 s), i.e. in the DP sync: v3
gets the c2s305 direction (the 0.72 Gbit DP link carries stage 1 in best, stage 2 in rev) but 1/3 of the size. PP8 x DP1
has no DP; its 2% difference also shows up only in rank 0's "optimizer" phase, which for DP1 is CPU optimizer + the
final barrier wait and is affected by host-side timing (the host returns from backward_stage before the GPU finishes),
so it cannot be attributed. Not modelled.

## Scoring under v3 (problem 4)

v2 caches backed up to `adrs/dtfm_placement/output/sim_v2/` (reference.json, baselines.json identical to the main
checkout's; theta.json = git dae7feb). `reference.py` (14 min) and `baselines.py` (7 min) rerun under v3 with
`taskset -c 9-11`. paper_ga placements are unchanged (GA on the paper cost model); their v3 times are 4-21% lower than v2
except N32_s1 (+0.1%), N32_s102 (+2.6%), N64_s102 (+7.2%). Random-best (2000 random placements) is much worse under v3
at N32/N64 (114-134 s vs 58-88 s for paper_ga): the PP8 hop-latency term punishes pipelines that cross regions.
ga_sim (GCMA with simulator calls) now beats paper_ga by 15-35% at N64.

Scoring: `sim/scratch/score_ver.py` = evaluator code with the candidate in a 3-process pool (each topology still has its
own 30 s alarm), v2 by swapping theta / caches in-process. v2 numbers reproduce policies.md (agent_cc 1.2690 / 1.3044 vs
1.2694 / 1.3057, EvoX 1.2592 / 1.3004, adaevolve 1.2506 / 1.2781). Official CLI (`evaluator.py <prog> <split>`, 14
processes on 3 cores) gives identical numbers for EvoX and adaevolve; agent_cc (wall-clock capped search) drops to
1.137 train / 1.201 heldout under CPU contention, no timeouts in any run.

| program | v2 train / heldout | v3 train / heldout | v3 vs ga_sim (train / heldout) | v3 N8 / N16 / N32 / N64 (train) |
|---|---|---|---|---|
| agent_cc | 1.269 / 1.304 | 1.172 / 1.200 | 0.962 / 0.958 | 1.257 / 1.097 / 1.094 / 1.250 |
| EvoX | 1.259 / 1.300 | 1.157 / 1.195 | 0.949 / 0.953 | 1.257 / 1.131 / 1.044 / 1.207 |
| adaevolve | 1.251 / 1.278 | **1.229 / 1.294** | **1.008 / 1.033** | 1.257 / 1.129 / 1.200 / 1.337 |

The order flips: under v3 adaevolve is best and the only program above ga_sim; agent_cc and EvoX fall below the
same-budget GA baseline (agent_cc's construction assumes v2's slowest-link + star-hub DP structure, per its docstring;
EvoX's construction not inspected; their cost_fn refinement does
not recover). N8 is the exhaustive optimum for all three.

## Big-N sensitivity (problem 3; `r2_variants.py`, `r2_reopt.py`, `r2_rank.py`, `r2_rank_folds.py`)

Variants (each refitted on all 120 runs, same procedure): S1, S2, const lam, star DP, load-weighted w2, DP chunk fill,
DP head start, S1 + head start, and v2. Placement set per N32 / N64 topology (6 + 6, train + heldout): paper_ga,
random-best and ga_sim (v2 and v3 searches), greedy, the three programs' placements (searched under v2 and v3), and
agent_cc re-run with each variant as cost_fn: about 21 distinct placements per topology.

| truth = | Kendall tau vs v3 (mean / min) | v3's best = variant's best | regret of v3's best under variant (mean / max) | agent_cc / EvoX / adaevolve N64 score |
|---|---|---|---|---|
| v3 | 1 | 12/12 | 0 | 1.127 / 1.117 / 1.318 |
| v3 with the 12 LOTO fold thetas | 0.991 / 0.890 (144 cases) | 139/144 | 0.01 / 0.62% | adaevolve per-topology score within 3.4% |
| S1 (lam ~ (S-1)/3) | 0.985 / 0.926 | 11/12 | 0.01 / 0.10% | 1.116 / 1.109 / 1.314 |
| S2 (lam ~ (S/4)^2) | 0.976 / 0.895 | 9/12 | 1.33 / 7.73% | 1.096 / 1.090 / 1.284 |
| const lam | 0.883 / 0.752 | 10/12 | 0.01 / 0.14% | 1.197 / 1.165 / 1.325 |
| DP chunk fill 4 MB | 0.968 / 0.890 | 10/12 | 0.01 / 0.17% | 1.133 / 1.119 / 1.323 |
| DP head start | 0.900 / 0.726 | 9/12 | 0.30 / 1.66% | 1.136 / 1.120 / 1.320 |
| star DP | 0.845 / 0.639 | 6/12 | 1.77 / 12.0% | 1.056 / 1.076 / 1.164 |
| load-weighted w2 | 0.766 / 0.269 | 5/12 | 4.59 / 20.5% | 0.958 / 0.971 / 1.212 |
| v2 | 0.069 / -0.134 | 0/12 | 11.2 / 19.8% | 1.197 / 1.205 / 1.186 |

- Within the v3 family the uncertain lambda-vs-S form (the PP8 question) barely changes rankings (tau >= 0.976, regret
  <= 7.7% max, mostly 0). The DP model (chain vs star at DP8) and a saturation-dependent hop penalty are the two pieces
  that can move N64 decisions by 10-20%. v2 and v3 disagree almost completely at N32 / N64 (tau 0.07).
- w2 is contradicted by the PP8 data: LOTO bias c2s305 PP8 +14.0% vs c2s323 PP8 -19.2% (v3: -7.4 / -9.7%), so its large
  sensitivity is the least credible of the list. The DP chain at DP8 is the most important unverified assumption.
- Under every v3-family variant adaevolve > agent_cc > EvoX at N32 / N64; under v2 agent_cc ~ EvoX > adaevolve at N64.
- agent_cc's own search is noisy at N64: re-searching with a slightly different cost_fn gives placements up to 12%
  better or worse under the same model (`r2_reopt.py`, negative regrets), so per-topology regrets from a single search
  are search noise + model difference; `r2_rank.py` therefore compares against the best of the whole placement set.

# Round 3 (2026-12-05 05:30-): event-level model derived from the code (no λ)

Scripts (`sim/scratch/`): `r3_data.py` (per-replica hops + per-rank phases), `r3_des.py` (chunk-level max-plus DES),
`r3_net.py` (event simulation with netem / TCP / NCCL), `r3_eval.py` / `r3_eval2.py` / `r3_grid3.py` / `r3_chan.py`
(phase-level scoring), `r3_iter.py` (iteration-level candidate, LOTO + strict), `r3_cmp.py` (per-run comparison),
`r3_holdout.py`, `r3_bigN.py`, `r3_forms.py` (closed forms at the phase level), `cands4.py` (nominal-bandwidth family).

## Facts from the code and the logs (new this round)

- DT-FM `GpipeAsync`: recv and send on two separate CUDA streams, compute on the default stream, one NCCL communicator
  per pipeline group. Host launch order per micro-batch is recv(i), compute(i), send(i).
- NCCL 2.20.5 runs in the pods (torch watchdog message in an 11-14 log).
  - NCCL kernels of one communicator are serialized in host launch order (strong-stream deviceStream). So recv(i+1)
    waits for send(i).
  - Socket transport (`net_socket.cc`): no CTS. The size goes on the control socket, then the data. The only flow
    control is TCP.
  - Recv proxy (`net.cc`): posts irecv at host launch time, up to NCCL_STEPS slots.
  - p2p channels per network peer: start at 2, halved while 2·nRanks > 4·p2pnChannels (`paths.cc`,
    ncclTopoGetNchannels). Assuming p2pnChannels = 2, that gives 2 at PP2 / PP4 and 1 at PP8. Not verified on the pods
    (netCountByBw unknown).
- `k8s/test.py`: one netem qdisc per distinct (delay, bw) pair per pod, shared by all destinations with that pair.
  `limit` is huge, so there is no loss. netem with rate: `time_to_send = max(last.tts, now + delay) + len / rate`.
  TCP ACKs of an incoming hop can wait behind the pod's outgoing activation data.
- `dist_runner.py` defaults to `--profiling tidy_profiling`, so every calibration run ran with it.
  - `forward_stage` / `backward_stage` end with `torch.cuda.synchronize()`. The per-rank fwd / bwd phase times are
    therefore GPU-complete times (sends included), and the gloo barrier cleanly separates the phases.
  - The traces (per micro-batch CUDA events) were written to `/workspace/DT-FM/trace_json/*_<tag>.json` on the pods
    and never collected.
- NCCL pair bench (c2s305): small-message ping-pong latency = d exactly (no handshake). 64 MiB bandwidth / nominal
  depends on delay, not bandwidth: 0.87 (1.5 ms), 0.83 (10 ms), 0.65 (29 ms, both 0.79 and 1.05 Gbit), 0.62 (39 ms),
  0.55 (54-62 ms). That is 4-8 extra RTTs per transfer, consistent with a cold TCP slow-start ramp.
- Identical local conditions, different S (T1, every hop crossing the 11 ms / 1.12 Gbit boundary): PP4 T1_rnd0
  forward period 83 ms = x + 2·11.5, PP8 p8d1_T1_rev 125 ms = x + 6·10.8. The extra cost per hop is the same; the
  S-dependence comes from the number of hops times something per hop that is larger at PP8. With nominal x it is not
  local to one hop: implied λ_nominal is ≈ 1 in both on these links.

## Phase-level candidates (target: forward period per replica, last-stage fwd / (M+S−1); 251 replica targets;
MAPE all / PP4 / PP8 (bias); reference: v3 closed form fitted in-sample 9.9 / 8.5 / 7.8)

| # | event model | params | all | PP4 | PP8 (bias) | verdict |
|---|---|---|---|---|---|---|
| 49 | chunk DES (`r3_des`): serialized NCCL kernels, send / recv buffers, in-flight window | Ns, Nw, Nr grid | 10.8 | 9.1 | 36.2 (−36) | rejected: no setting reaches PP8 |
| 50 | `r3_net`: + per-pod netem classes (shared per (d, bw)), ACKs through them, cwnd cap, unbounded rcvbuf | W, SB grid | 9.4 | 7.6 | 37.1 (−37) | rejected. Sharing raises PP8 slightly (T1_rev 66 → 84 ms at W 4 MiB) |
| 51 | #50 + bounded receive buffer with window updates (RB) + NCCL FIFO before the recv kernel | RB, SB, NF, W grid | 9.2 | 6.9 | 33.8 (−34) | rejected for PP8, but per-rank lags now match (below) |
| 52 | #51 + TCP slow start at phase start and idle restart (IW 10 MSS, RTO = srtt + 200 ms) | 2 connections per hop, 4 / 4 MiB | 9.9 | 7.8 | 35.2 (−35) | homo sweep reproduced with no λ (d10/50/100: 90/162/275 vs 88/164/273), PP8 not |
| 53 | #52 + random per-message hold Exp(κ·RTT) in a tightly coupled line | κ 0.25-1 | – | – | T1_rev/T1_rnd0 ratio 1.00 → 1.06 (measured 1.51) | rejected: stochastic coupling gives almost no S-dependence |
| **54** | **#52 with p2p channels per peer from the NCCL rule (2 at PP ≤ 4, 1 at PP8); one TCP connection per channel, each with 4 MiB send / receive buffers** | buffer per connection | **8.7** | **7.8** | **5.3 (+2.5)** | **reproduces PP8 without λ**. Same buffers with 2 channels everywhere: PP8 −35%. With 1 channel everywhere: PP4 +50% |

Per-rank evidence (item 2): forward-phase end lags between consecutive ranks.
- Measured lags are about one period per stage, even across 2 ms hops: T4 258 / 259 / 150 ms, c2s305 PP8 best ~220-290.
- With an unbounded receive buffer (#50), the stages upstream of the bottleneck finish seconds early (T4 hop 1: 3.7 s).
  The bounded-buffer models (#51-#54) give T4 234 / 233 / 92.
- So there is no more than about one message of buffering per hop.

## Iteration-level event candidates (`r3_iter.py`)

T_iter = G·(T_fwd + T_bwd) + T_opt.
- The phase times come from the event model, as the max over replicas and stages, since tidy_profiling syncs the GPU
  and a barrier follows each phase.
- T_opt is v3's DP chain plus optimizer overlap.
- Compute parameters are frozen at `sim/theta.json`. They are fitted on no-tc runs only and are identical in every fold.
- Fitted per fold: opt_per_gparam (stage 1), beta, W (DP only), dp_eff. There is no pipeline parameter.
- b = socket buffer per TCP connection (send = receive window). The channel rule is as in #54.

Same metrics as above. v3 reference: 5.0 (03 4.6, 15 5.5, PP8 8.4, PP4 4.7, PP2 3.6), pairs 417-418, rho 0.934-0.943,
regret 0.22/1.99. PP8-excluded fit gives 19.9 (bias −19.9). Date split gives 8.05 (PP8 17.1), 96/101, 0.924, 0.40/1.99.

| # | candidate | LOTO MAPE (PP8, PP4, PP2) | pairs | rho | regret | PP8-excluded (bias) | date split MAPE (PP8) pairs rho regret |
|---|---|---|---|---|---|---|---|
| 55a | b 3.5 MiB | 10.4 (25.6, 9.7, 2.6) | 400 | 0.822 | 0.54/6.30 | 25.5 (+25.5) | 10.36 (27.1) 96 0.933 0.26/1.99 |
| 55b | b 4 | 4.1 (10.9, 3.4, 3.4) | 414 | 0.948 | 0.14/1.99 | 10.8 (+10.8) | 4.23 (9.7) 99 0.963 0.24/1.99 |
| **55c** | **b 4.5** | **3.7 (6.5, 3.4, 3.9)** | **420** | **0.941** | **0.14/1.99** | **6.4 (+6.2)** | **3.44 (5.3) 99 0.941 0.26/1.99** |
| 55d | b 5 | 3.8 (3.4, 3.8, 4.2) | 417 | 0.935 | 0.14/1.99 | 3.4 (+1.5) | 3.46 (2.5) 100 0.942 0.26/1.99 |
| 55e | b 6 | 5.4 (7.9, 5.2, 4.6) | 406 | 0.913 | 1.87/29.5 (T2) | 7.9 (−7.2) | 5.55 (9.2) 98 0.940 0.04/0.14 |
| 55f | b 8 | 8.6 (29.7, 6.7, 4.9) | 393 | 0.902 | 1.86/29.5 | 29.7 (−29.7) | 10.71 (33.6) 94 0.927 |
| 55g | send 4 / recv 3, 4 / 5, 3 / 4, 5 / 4 MiB | 12.3 / 3.7 / 11.9 / 3.5 | 411 / 421 / 377 / 417 | 0.861 / 0.940 / 0.816 / 0.887 | | 37.2 / 6.6 / 27.4 / 5.9 | |
| 56a | ablation: b 4, 2 channels at every S | 5.8 (29.7) | 414 | 0.961 | 0.01/0.11 | 29.7 (−29.7) | 8.38 (33.6) 100 0.985 0.02/0.11 |
| 56b | ablation: b 5, 2 channels at every S | 6.3 (31.5) | 408 | 0.957 | 0.01/0.11 | 31.5 (−31.5) | 9.14 (35.1) 101 0.987 0.02/0.11 |
| 56c | ablation of 55c: no slow start / idle restart | 5.5 (4.9) | 412 | 0.925 | 1.99/29.5 (T2) | 4.9 (−0.7) | 6.26 (4.1) 98 0.937 |
| 56d | ablation of 55c: one netem queue per destination (not shared) | 4.4 (6.2) | 411 | 0.903 | 0.14/1.99 | 6.2 (+5.4) | 4.83 (5.4) 93 0.881 |
| 56e | ablation of 55c: NCCL kernels not serialized | 7.3 (23.4) | 395 | 0.912 | 0.14/1.99 | 23.5 (−23.5) | 9.24 (24.2) 95 0.924 |
| 56f | ablation of 55c: unbounded receive buffer | 6.5 (21.2) | 398 | 0.916 | 0.43/6.66 | 21.3 (−19.5) | 8.44 (21.9) 93 0.927 |

- Every mechanism is needed: channel halving, serialization, bounded receive buffer, slow start, shared netem queue.
  Removing any one costs MAPE or ranking.
- The 2-channel ablations rank best within groups (rho 0.96, regret 0.01/0.11), because the PP8 level does not enter
  within-group ranking. Their absolute PP8 error is −30%.
- **Sensitivity:** b is a cliff parameter. Below about 4 MiB per connection (2 × b < one 8 MiB activation at PP4),
  PP4 latency exposure explodes. Above about 5.5 MiB the PP8 penalty disappears, and T2's long high-bandwidth hops
  become too cheap (regret 29.5%).
- **Which b counts as out of sample:**
  - The phase-level grid that suggested 4 MiB used PP8 data.
  - Choosing b by non-PP8 LOTO MAPE alone gives b = 4 (PP4 + PP2 MAPE 6.8 vs 7.3 at 4.5). With b = 4 the PP8-excluded
    error is 10.8% (bias +10.8).
  - b = 4.5 is the middle of the non-PP8 plateau (4-5 MiB). It was fixed as the candidate before the holdout check.
  - Linux defaults for comparison: tcp_wmem max 4 MiB, tcp_rmem max 6 MiB (window ≈ ½–⅔ of it). So 4-5 MiB per
    connection is physically plausible. The fitted DP window W ≈ 7.5 MiB ≈ 2 connections × b, which is consistent.

Checks of 55c (b 4.5):
- **Open (c), single long-latency hop runs:** the event model removes the bias.
  - LOTO mean error −2.7% → −0.2%; mean |err| 4.5 → 3.2.
  - T4: −4..−5% → +1..+2%. s100 / s102 dtfm: −6.8 / −4.0 → −3.5 / −2.6.
- **Open (b), direction:**
  - p4d2_c2s305 rev / best: measured 0.969, v3 0.989, event 0.971.
  - c2s323: 0.986 / 1.000 / 0.997.
  - p8: 1.001 / 1.000 / 0.998 and 0.980 / 1.000 / 1.001.
  - So the event model explains the c2s305 PP4 case, but not c2s323 or PP8.
- **PP8 per run (LOTO):** c2s305 −0.3 … +6.7%, c2s323 +6 … +9.5%, T1_rev +5.5%. The worst is T1_identity at +16.1%:
  one slow hop and six 1 ms hops, over-predicted.
- **Holdout (17 runs; the only look for the event model, b fixed before):**
  - event: MAPE 3.2%, ratio |err| 1.7%, sign 10/10, geomean 1.147 (measured 1.139).
  - v3 (same script): 5.2%, 3.9%, 10/10, 1.143.
- **Big N (`r3_bigN.py`, same 218 placements as `r2_rank.py`, N32 / N64 train + heldout):**
  - v3 vs event: Kendall tau mean 0.666 (min 0.284). Top-1 same 4/12. Regret of v3's choice under the event model is
    1.42% mean, 3.87% max.
  - The event model gives paper_ga 6-45% longer times than v3.
  - Program scores (paper_ga / program, N32 / N64): agent_cc 1.180 / 1.060, EvoX 1.143 / 1.048, adaevolve 1.316 /
    1.223. Under v3: 1.234 / 1.127, 1.181 / 1.117, 1.327 / 1.318. Same order.
- **Implied λ of the event model** (forward periods, v3's window-limited x): PP4 median 0.30, PP8 median 1.07.
  Measured on the same targets: 0.63 and 1.09.
- **Cost:** about 0.4 s CPU per N8 run, about 1.7 s per N32 / N64 placement (128 KiB chunks). That is about 10^4 × v2
  (0.12 ms) and far over the ~0.3 ms budget. Coarser chunks give at most ~8×. **Not usable as cost_fn: offline
  reference model.**
- **Closed form that approximates it:** v3 itself.
  - The event model's S-dependence comes from the channel count: λ_S = hop_lat · 2 / c(S), c = 2 for S ≤ 4, 1 for S ≥ 5.
  - This equals v3's hop_lat · S/4 for the scored S ∈ {4, 8} (PP2 has no non-bottleneck hop).
  - The event model gives v3's fitted λ ∝ S form a mechanism. The model code stays unchanged.

## Closed-form side results

- `r3_forms.py`, phase level, in-sample, PP8-excluded fit → PP8:
  - v3 form (window-limited x, λ·S/4): PP8 +8.3% bias.
  - Nominal x, constant λ: −11%.
  - Slack- or load-hidden latencies: −13 … −16%.
- `cands4.py` (iteration LOTO), pipeline x at nominal tc bandwidth × e_pp (no TCP window; DP keeps it):

  | λ scaling | LOTO MAPE (PP8) | pairs | rho | regret | PP8-excluded | date split |
  |---|---|---|---|---|---|---|
  | constant | 7.1 (16.0) | 401 | 0.915 | 2.07/29.5 (T2) | 21.8 | 6.73 (18.3) |
  | S/4 | 6.1 (6.1) | 405 | 0.910 | | 5.8 (bias −2.9) | 4.77 (7.6) |
  | (S−1)/3 | 6.4 (7.1) | 405 | 0.916 | | 7.1 | 5.35 (11.0) |

  - e_pp goes to its bound 1.0 in all three.
  - All are rejected: T2_dplocal (three 52 ms / 1 Gbit hops) is predicted best and measured 4th (29.5% regret). Long
    high-bandwidth hops need the window-limited x.
  - The better PP8 extrapolation of nominal x × S/4 comes from x no longer absorbing latency in PP4. In the event model
    slow start plays that role.

## Further checks of 55c (`r3_ranks.py`, `r3_distill.py`, `r3_dpcheck.py`, `r3_bigN.py <variant>`)

- **Per-rank phase targets** (960 rank-phases).
  - Measured per-rank fwd and bwd are GPU-complete times because of tidy_profiling; bwd includes the barrier wait.
  - Event model: fwd MAPE 8.7% (PP4 8.5, PP8 3.8), bwd 9.9% (PP8 6.0).
  - v3's rank-independent (M+S−1)·P: 21.0%, 14.7%.
  - Spread of forward-end times first → last stage, as a fraction of the phase: measured median 0.092, event 0.069,
    correlation 0.72.
- **Big-N disagreement with v3 is structural, not noise.**
  - Event b4.5 vs other event variants: b5 tau 0.967 (top-1 10/12, regret max 0.7%), unshared netem 0.998,
    no slow start: tau vs v3 0.642. Unbounded receive buffer: tau vs v3 0.470.
  - Refitting v3's hop_lat, W and alpha to the event times (leave one topology out) lowers MAPE vs event from 20.2% to
    7.8%. It does not raise tau (0.666 → 0.658).
  - The disagreement sits mostly in the pipeline term. v3's pipeline-only tau vs event is 0.05–0.86 per topology.
  - So no refit of v3's closed form reproduces the event model's ordering at N32 / N64. Its regret is small, though:
    v3's choice costs ≤ 3.9% under the event model.
- **Not identified:** which event-model feature v3 lacks at big N. Candidates are the buffer-deficit per hop
  (nonlinear in bw·RTT) and the stage-level serialization coupling.

# Round 4 (2026-12-05 06:25-): fast closed form distilled from the event model -> v3.1 (adopted)

Scripts (`sim/scratch/`): `r4_data.py` (per-replica event data: `bigN` = the 218 placements, `meas` = measured runs,
`fresh s0 s1 [8,16]` = random + region-sorted placements on generated topologies; -> `r4_rep_*.json`), `r4_an.py` (rows),
`r4_diag*.py` / `r4_fill.py` (big-N decomposition), `r4_sweep.py` (homogeneous-line sweeps), `r4_pp4*.py` (PP4-regime
cycles), `r4_model.py` (first PP8 form), `r4_v31.py` + `r4_v31_check.py` (final form vs event), `r4_cand.py` (LOTO +
strict, candidates `hyb`, `hybS`, `hybF`, `v31`), `r4_cmp.py` (per group), `r4_sens.py` (b / k_f sensitivity, start band),
`r4_rank.py` / `r4_rank31.py` / `r4_rank_fresh.py` (ranking vs event), `r4_verify.py` (v2/v3 unchanged, speed).
Event model = r3 config b4.5 everywhere. Compute parameters for the event runs: v3 theta (now `sim/theta_v3.json`).
Holdout not used for any choice (compare_versions printed it once after the adoption decision).

## Diagnosis of the big-N gap (approach 1)

Per replica-phase event data at N32 / N64 (2640 replica-phases of the 218 placements; PP8, layers 3, c = 1 channel,
w = 4.5 MiB < A = 8 MiB): phase time = fill + (M - 1) P, fill median 12% of the phase. Forms for the period P:

| period form (no fit) | MAPE vs event | bias |
|---|---|---|
| max c + max x | 29.1 | -25.9 |
| v3 structure: max(c, x) + 0.83 (sum d - d_b) | 21.3 | -18.5 |
| max_s c_s + x_in + x_out | 17.6 | -6.1 |
| **local serialized stage: max_s [c_s + g_r(in) + g_s(out)]**, g_s = 2d + (A - w)/B, g_r = 2d + (A - w - NF)/B | **2.6** | -1.5 |
| + first / last stage overlap (max(c_0, g_s), max(c_last, g_r)) | 2.5 (unshared stages 0.8) | -2.3 |
| + shared netem class: q = max(0, w - 2 d B_out)/B_out on the stage cycle | 1.43 | -0.9 |

- **What v3 lacks:** at PP8 the message (8 MiB) is larger than the per-peer buffer (4.5 MiB), so each NCCL send kernel
  blocks until A - w bytes are acked and each recv kernel waits for a window update: both cost a full round trip of the
  *adjacent* hop. Because the kernels of one communicator are serialized (recv(i+1) after send(i), send(i) after
  compute(i)), a middle stage's cycle is the **sum** c_s + recv block + send block (no compute overlap). The slowest
  stage sets the period: the latency exposure is local (4 one-way delays of the two adjacent hops), not v3's sum over
  all non-bottleneck hops on top of max(c, x). v3 therefore over-penalizes placements with many moderately long hops
  spread along the pipeline and under-penalizes a stage between two long hops; refitting v3's lambda cannot fix this.
- DP / optimizer terms are identical in both models (v3 chain); the gap is entirely in the pipeline term.
- Fill: event fill ~ sum_s c_s + 13-14 sum_h d_h in every regime (`r4_fill.py`, PP4 and PP8; T-equivalent error
  0.6-1.2%): the first micro-batch crosses every hop in TCP slow start (cold window each phase, ~7 RTT per hop).
- PP4 regime (A <= w = 9 MiB; sweeps `r4_sweep.py` on a homogeneous 4-stage line): unshared P ~ (4d + c + 13.2 MiB/B)/3,
  shared P ~ (2d + c + 14 MiB/B)/2 (slopes 4/3 and 1 per ms of delay; independent of c up to the c/3, c/2 offsets).
  Heterogeneous data add a 2-token sender cycle (2 d_out + c + (2A - w)/B_out)/2 (single slow hop after a heavy stage).
  These are max-plus cycle means with 2-3 messages (tokens) in the cycle: the send kernel waits for the previous
  message's ACKs beyond the buffer, the shared queue delays the ACKs of the incoming hop.

## Candidates (#57-#62)

| # | candidate | vs event at big N (218): tau / top-1 / regret / MAPE | LOTO MAPE (PP8, PP4, PP2) pairs rho regret | PP8-excluded | date split | verdict |
|---|---|---|---|---|---|---|
| ref | v3 | 0.666 / 4/12 / 1.42, 3.87 / 20.2 | 5.0 (8.4, 4.7, 3.6) 418 0.943 0.22/1.99 | 19.9 (-19.9) | 8.05 (17.1) 96/101 0.907 | |
| ref | event b4.5 (offline) | 1 | 3.7 (6.5, 3.4, 3.9) 420 0.941 0.14/1.99 | 6.4 | 3.44 (5.3) 99/101 | |
| 57 | PP8 local form (`r4_model.py`, + v3 DP with the event theta) | 0.882 / 9/12 / 0.08, 0.46 / 1.8 | - | - | - | basis of 58-60 |
| 58 | hyb: v3 for PP <= 4, #57 for PP8, fill (M-1)P + sum c + 13 sum d | same as 57 | 5.3 (6.1, 5.4, 3.7) 413 0.920 0.22/1.99 | 5.8 (+5.3) | 7.24 (5.4) 93/101 0.906 | rejected: PP4 loses (hop_lat refits to 0.25 without the PP8 runs' pull; pairs -5) |
| 58b | hyb with fill (M + S - 1) P | | 5.5 (7.6, 5.4, 3.8) 415 0.923 | 7.2 (+4.3) | 7.52 (7.1) 93/101 | rejected |
| 58c | hyb + slow-start fill also for PP4 (v3 period) | | 5.2 (6.5, 5.2, 4.3) 416 0.927 | 6.1 (+6.0) | 6.01 (5.8) 95/101 | rejected (hop_lat -> 0, PP4 still worse) |
| 59 | PP4-regime cycle forms vs event periods (`r4_pp4*.py`, fresh N8/N16 seeds 1000-1009 / measured runs) | max(c, xw) 6.2 / 4.8; + shared stall variants 5.2-5.8; + 2-token shared 3.4 / 2.0; + 3-token stage 0.84 / 0.73 (K3 13.2 MiB) | | | | structure for 60 |
| **60** | **v3.1 (`r4_v31.py` = `stepsim._pipe_v31`): one cycle-mean form for both regimes, fill sum c + 14 sum d, b = 4.5 MiB and k_f = 14 fixed, no fitted pipeline parameter** | **0.897 / 9/12 / 0.08, 0.46 / 1.0** | **4.2 (6.7, 3.9, 3.9) 417 0.947 0.22/1.99** | **6.1 (+6.0)** | **3.64 (5.8) 99/101 0.938 0.41/1.99** | **adopted** |
| 61 | v3.1 sensitivity: b 4.0 / 5.0; k_f 10 / 18 / 0 | | 4.3 (11.1) 413 / 4.2 (3.3) 411; 4.5 (5.1) 414 / 4.2 (9.9) 419 / 6.6 (6.7) 407, T2 regret 29.5% | 10.5 / 2.9; 4.7 / 9.3 / 6.5 | 4.31 / 3.58; 4.41 / 3.78 / 7.59 | b is the cliff parameter (as in the event model); the fill term is needed |
| 62 | v3.1 optimizer start band (W 4 / 8 / 12, dp_eff 0.7, beta 0.5 starts) | | 4.2 (6.4-6.7) 416-420 0.937-0.955 0.22/1.99 | | | band of v3.1 |

v3.1 vs the event model per replica-phase (`r4_v31_check.py`), phase-time MAPE (bias): measured runs PP2 0.41 (-0.4),
PP4 1.29 (-0.9), PP8 1.50 (+0.6); fresh N8/N16 seeds 1000-1009 1.20, N32/N64 1.83; big-N set 1.41 (0.0).
**Out-of-derivation check** (fresh seeds 2000-2009, generated after the form was fixed): N32/N64 period 0.80 / phase
1.54%, N8/N16 1.03 / 1.28%.

Ranking vs the event model (iteration level, same DP / optimizer):

| set | v3 tau / top-1 / regret mean, max | v3.1 tau / top-1 / regret mean, max |
|---|---|---|
| 218 big-N placements (12 topologies) | 0.666 / 4/12 / 1.42, 3.87% | 0.897 / 9/12 / 0.08, 0.46% |
| fresh N32/N64, seeds 1000-1009 (20 topologies x 24 placements) | 0.847 / 18/20 / 0.67, 8.45% | 0.964 / 20/20 / 0, 0% |
| fresh N8/N16, seeds 1000-1009 | 0.834 / 17/20 / 0.09, 0.81% | 0.977 / 20/20 / 0, 0% |
| fresh N32/N64, seeds 2000-2009 (out of derivation) | 0.798 / 15/20 / 0.90, 6.12% | 0.930 / 18/20 / 0.10, 1.37% |
| fresh N8/N16, seeds 2000-2009 (out of derivation) | 0.858 / 15/20 / 0.98, 10.8% | 0.990 / 19/20 / 0.05, 1.02% |

The remaining tau gap on the 218 set is near-ties (e.g. N32_s2: 12 placements within 0.3% under the event model);
event b4.5 vs b5 itself gives tau 0.967.

Per measured group (LOTO, v3 -> v3.1 MAPE): T4 5.0 -> 1.1, c2s305 PP4 8.9 -> 2.9, s102 7.2 -> 3.5, s100 4.0 -> 1.8,
c2s305 PP8 7.4 -> 3.4, c2s323 PP8 11.5 -> 8.6 (bias -9.7 -> +8.6), T1 PP8 3.9 -> 9.4 (p8d1_T1_identity +14.7%, event
+16.1%), T2 3.2 -> 4.7 (T2_dplocal -9.9%), T3 1.5 -> 2.8, PP2 groups +0.5-1.0 worse. Same failure cases as the event model.

Speed (`r4_verify.py`, same machine): v2 0.117, v3 0.164, **v3.1 0.154 ms per N64 call** (all replicas and both phases
vectorized in numpy). v2 and v3 predictions are bit-identical to HEAD over 338 specs; stepsim v3.1 equals the scratch
form exactly.

Approach 3 (surrogate fitted to event outputs) was not needed: the derived form is within ~1-2% of the event model.

## Adopted: v3.1 (theta length 13)

- `sim/stepsim.py`: `_pipe_v31`, selected by a 13-entry theta (v2 = 10, v3 = 11 unchanged). `PARAM_NAMES` +=
  `sock_buf_mb`, `fill_k`; `NET_IDX_V31 = [5, 7, 8, 9]` (beta, lat_fixed_ms, tcp_window_mb, dp_bw_eff are refitted;
  alpha, hop_lat unused; sock_buf_mb, fill_k fixed).
- `sim/theta.json` = compare_versions' v3.1 fit on all 120 runs from v1 theta + dp_bw_eff 0.9 + [hop_lat 0,
  sock_buf_mb 4.5, fill_k 14]. v3 theta kept as `sim/theta_v3.json` (= git a74a5cf `sim/theta.json`); round 3/4 scratch
  scripts and `k8s/make_calib3_configs.py` now read that file. v3 caches backed up to `adrs/dtfm_placement/output/sim_v3/`.
- compare_versions.py (v3.1 row): LOTO 4.2% (11-03 4.5, 11-15 3.6, PP8 6.7), pairs 417/438, Spearman 0.947, regret
  0.22/1.99. Holdout (printed after the decision, third look overall, not used): MAPE 3.6%, ratio |err| 1.8%, sign 10/10,
  geomean 1.146 (measured 1.139); v3 5.2 / 3.9 / 10/10 / 1.143.

Added / inherited assumptions (all from the event model, none verified on the pods): NCCL p2p channels per peer 2 at
S <= 4 and 1 at S = 8 (p2pnChannels = 2 assumed); 4.5 MiB socket buffer per connection (cliff parameter: 4 MiB gives
PP8 LOTO 11%); NCCL read-ahead NF = 1 MiB; netem class shared per (delay, bw) per pod (exact equality of the matrix
entries decides sharing); cold TCP window per phase (fill_k = 14 from event regressions, not from measurements); the
cycle constants 2A - w, 3A - w - NF, 4A - 2w - NF are my reading of the sweep fits (13.2 / 14.0 MiB fitted vs 13 / 14
derived). The regime switch c(S) b vs A makes v3.1 discontinuous in b and, for this model size, in S (PP <= 4 vs PP8).

## Rescoring under v3.1 (`r4_score_all.sh` -> `sim/scratch/r4_scores/`)

Caches regenerated with `taskset -c 9-11` (`reference.py` 16 min, `baselines.py` 7 min; log `sim/scratch/rebuild_v31.log`).

| program | v3 train / held-out (vs_ga_sim) | v3.1 train / held-out (vs_ga_sim) | v3.1 held-out N8 / N16 / N32 / N64 |
|---|---|---|---|
| agent_cc | 1.172 / 1.200 (0.962 / 0.958) | 1.191 / 1.188 (0.975 / 0.939) | 1.186 / 1.224 / 1.389 / 0.987 |
| EvoX | 1.157 / 1.195 (0.949 / 0.953) | 1.192 / 1.176 (0.976 / 0.929) | 1.186 / 1.224 / 1.339 / 0.983 |
| adaevolve | 1.229 / 1.294 (1.008 / 1.033) | 1.230 / 1.304 (1.007 / 1.031) | 1.186 / 1.233 / 1.597 / 1.237 |

- Same order as v3 (adaevolve first and the only one above ga_sim; agent_cc and EvoX tie on train within agent_cc's
  +-0.003 time-limit noise). Shifts: N32 train up (agent_cc 1.094 -> 1.165, EvoX 1.044 -> 1.140), held-out N64 down
  (agent_cc 1.017 -> 0.987, EvoX 1.033 -> 0.983, adaevolve 1.299 -> 1.237).
- `sim/fit.py --init` reproduces `sim/theta.json` (v3.1 start) and `sim/theta_v3.json` (v3 start) with zero difference.
- `r4_mono.py`: slowing one link (delay +20% or bw -20%, 800 random cases N8-N64) lowered the v3.1 prediction in 2 cases,
  both where the link left a shared netem class (a property of the tc rule, not a bug).
- Bookkeeping: `sim/theta_v3.json` is matched by the `sim/*.json` gitignore rule (like `sim/theta.json`, it needs
  `git add -f`). `r2_rank.placements()` now reads the v3 placements from `output/sim_v3/` (the regenerated caches in
  `adrs/dtfm_placement/` are v3.1), so `r3_bigN.py` / `r4_rank*.py` still see the same 218 placements (re-run: identical).
- Timing repeated under a loaded machine (load ~8-10): v2 0.240, v3 0.320, v3.1 0.296 ms per N64 call (v3.1 = 1.2x v2).

# Round 5 (2026-12-05 07:20-): residual cases, smoothness, A100 plan for v3.1 (model unchanged)

Scripts (`sim/scratch/`): `r5_steps.py` (phase times from absolute per-rank timing -> `r5_phases.json`), `r5_fb.py`,
`r5_resid.py`, `r5_decomp.py`, `r5_pp8P.py`, `r5_stagger.py`, `r5_Pres.py` (diagnosis), `r5_cand.py` (LOTO + strict +
start band for candidates, same procedure as r4_cand / compare_versions), `r5_forms.py` (kappa candidate), `r5_soft.py`
(sharing-rule variants), `r5_rank.py` (big-N ranking vs the event model), `r5_smooth.py` / `r5_bsens.py` (smoothness),
`r5_calib3_kc.py`, `r5_verify.py` (stepsim unchanged vs HEAD). Holdout not used. Default model and `sim/theta.json`
unchanged.

## Measurement definition (diagnosis D1)

- DT-FM logs per rank and GA step: `forward pass k/G takes` (from the previous phase end to this rank's GPU-complete
  forward), `backward pass` (includes the pipeline barrier after the forward), `optimizer step` (incl. the final barrier).
  All ranks leave the iteration-start barrier together, so cumulative sums give absolute end times per rank.
- `fit.py` (all versions) compares the model's `fwd` / `bwd` (= whole phase, stage 0 start -> last stage end) with rank 0's
  logged fwd / bwd. Rank 0's fwd ends before the last stage's; its bwd includes the wait for the last stage's forward.
  The model's phase split is therefore compared with a target that moves (M - 1)-independent fill from fwd into bwd.
- The summary's per-rank means are also not phase times: the last rank's step-1 forward includes the wait for rank 0's
  backward (the backward-end stagger, 0.3-3.5 s). The earlier "rank maximum" retarget (simulator.md 5) had this bias.
- `r5_steps.py`: Tf_k = max over replica-0 ranks of the forward end - rank 0's forward start; Tb_k = rank 0's backward
  end - that. rank-0 iteration = sum_k (Tf_k + Tb_k) + opt_0 exactly. Tf is now equal across steps in every tc run
  (e.g. p8d1_T1_identity 4.404 / 4.404 s); in no-tc runs step 1's forward is 0.4-0.6 s longer than step 0's (not explained).

## Residual cases (D2-D5)

- **D2, PP8 decomposition** (in-sample, v3.1 refitted on the phase targets, `r5_decomp.py`; error in % of the measured
  iteration = forward + backward + optimizer): p8d1_T1_identity +13.7 = +2.4 +8.6 +2.7; c2s323 PP8 +7.1..+9.6 =
  +1.5..+4.6, +2.9..+4.6, +1.3..+3.1; p8d1_T1_rev +3.4 = -0.7 +1.8 +2.3. Mean over the 10 PP8 tc runs: +1.3 / +2.8 / +2.2.
  So about one third of the PP8 over-prediction is the optimizer step and two thirds the pipeline phases.
- **D3, PP8 optimizer step = CPU contention, and this is the c2s323 / PP8 direction effect.** With DP = 1 there is no
  gradient sync, yet rank 0's optimizer step varies 0.63-2.78 s for the same parameter count. It is monotone in the
  backward-end stagger (how much earlier the last stage finished its backward than rank 0; Spearman -0.945, n = 11,
  `r5_stagger.py`): stagger 0.37 s (no tc) -> 2.78 s, 0.41 -> 2.33, 3.54 -> 0.63. Reading: the 8 pods' CPU-offload
  optimizers (torch Adam on CPU) share one host; when the backward ends are spread out, rank 0's optimizer runs alone.
  The direction pairs differ only here: c2s323 best / bestrev stagger 0.88 / 1.70 s, opt 2.07 / 0.91 s; their
  pipeline phases are equal within 0.4% (Tf 15.48 / 15.48 s, Tb 16.21 / 16.15 s from absolute timing; iteration
  65.44 / 64.17 s, the 1.27 s difference is the optimizer step 2.07 / 0.91 s plus the 2 x 0.06 s backward difference). The stagger depends on where the
  binding stage sits (upstream stages finish about one period per stage earlier), not on the sum of hop values
  (best / bestrev have the same sums). Not modelled: the effect is a property of the single-host testbed (the scored
  N16-N64 settings have no corresponding testbed), and it would need per-stage end times. Shared with the event model,
  which uses the same optimizer term.
- **D4, PP8 periods.** Measured per-micro-batch periods (phase - v3.1 fill)/(M - 1) vs v3.1 (`r5_pp8P.py`): v3.1 is
  higher in 15 of 20 PP8 phases (mean +4.7%, max +20.4% = p8d1_T1_identity backward 85.6 vs 71.1 ms). Measured backward
  - forward period difference: mean 10.8 ms (median 8.6); v3.1 15.1 ms; the middle-stage compute difference is 19.3 ms.
  So less of the compute appears in the period than the serialized cycle c_s + recv wait + send wait implies. The event
  model has the same structure and fails the same way. Mechanism not identified (candidates: partial overlap of the
  recv kernel of i+1 with compute i, i.e. weaker NCCL serialization than assumed; send-side FIFO). The existing tidy
  traces would answer it directly (recv(i+1) start vs comp(i) end per micro-batch).
- **D5, long-RTT hops (T2, homo d50 / d100).** T2_dplocal -10% = forward -4.7, backward -5.7, opt +0.4 (pipeline
  under-predicted). Its forward is window-limited on the 67 ms / 1.15 Gbit hop: measured period about 138 ms vs
  xw = A 2d / w = 119 ms; homo_d100 216 vs 178 ms. Equivalent per-connection buffer at these RTTs 3.7-3.9 MiB instead of
  4.5. A RTT-dependent buffer is not identifiable from the data (the short-RTT PP8 runs want a larger one) and the event
  model shares the error. Recorded only. Per-cycle grouping (`r5_Pres.py`) is too noisy to say more (sd 20-30%).

## Candidates (#63-#65)

Same LOTO / strict / band procedure as round 4 (`r5_cand.py`; band = optimizer start W 4 / 8 / 12, dp_bw_eff 0.7,
beta 0.5). "residual" = LOTO errors of p8d1_T1_identity / p8d1_T1_rev / c2s323 PP8 mean / T2 MAPE.

| # | candidate | LOTO MAPE (PP8, PP4, PP2) pairs rho regret | band pairs / rho | PP8-excluded | date split | residual | big N vs event: tau / top-1; tau vs v3.1 | verdict |
|---|---|---|---|---|---|---|---|---|
| ref | v3.1 (rank-0 targets) | 4.2 (6.7, 3.9, 3.9) 417 0.947 0.22/1.99 | 416-420 / 0.937-0.955 | 6.1 (+6.0) | 3.64 (5.8) 99/101 0.938 | +14.7 / +4.0 / +8.6 / 4.7 | 0.897 / 9/12 | |
| 63a | v3.1, targets = rank maximum of the summary means (biased by the stagger) | 3.4 (6.2, 3.2, 2.7) 419 0.942 | 419-420 / 0.942-0.958 | 5.8 (+5.6) | 3.34 (5.6) 101/101 0.972 | +13.3 / +3.2 / +8.2 / 3.6 | | not used: biased target (lucky) |
| 63 | v3.1, phase targets from absolute timing (`r5_steps.py`) | 3.8 (6.5, 3.5, 3.2) 420 0.951 0.22/1.99 | 419-420 / 0.942-0.955 | 6.0 (+5.9) | 3.48 (5.7) 100/101 0.956 | +14.2 / +3.7 / +8.4 / 4.2 | 0.899 / 9/12; 0.997 | better fit, ranking unchanged; not adopted now (see below) |
| 63b | v3 with the same phase targets | 4.4 (6.7, 4.3, 2.9) 416 0.940 (v3 rank-0: 5.0, 418, 0.943) | | 14.9 (-14.9) (19.9) | 6.81 (13.6) 95/101 0.907 (8.05) | | | the fix helps every version |
| 63c | 63 without the opt target | 3.7 (6.9, 3.5, 3.0) 415 0.948 | | 6.3 | 3.44, 101/101 | | | rejected (pairs -5) |
| 64 | 63 + kappa: A > w middle cycle kappa c_s + recv wait + send wait + q (kappa fitted per fold; all-run fit 0.53) | 3.6 (4.4, 3.5, 3.2) 419 0.951 0.22/1.99 | 419-420 / 0.933-0.955 | 6.0 (+5.9) (kappa not identifiable without PP8) | 3.25 (4.4) 100/101 0.956 | -1.9 / -5.3 / +5.5 / 4.2 | 0.909 / 10/12; 0.981 | **ready, not adopted**: passes the stated checks, but kappa is a fitted correction without an identified mechanism, the strict PP8-excluded check cannot test it, and it departs from the event model. A100 discriminator: c3_p4_T1rnd0_ch1 v3.1 44.6 s vs kappa 39.1 s |
| 64b | kappa fixed 0.5 / rank-0 targets (kappa 0.56) | 3.5 (3.8) 419 0.933 / 3.9 (4.1) 416 0.941 | | 3.7 (+1.0) / 6.1 | 3.20 / 3.40 | +0.8 / -3.8 / +4.7 / 4.2 | | kappa robust to the target choice |
| 65a | sharing rule: never shared | 4.8 (6.6, 4.7, 4.3) 409 0.917 | | 6.3 | 5.01, 93/101 0.877 | | N8/N16 fresh tau 0.908, regret max 12.9% | rejected: sharing is supported by the data |
| 65b | soft sharing, weight max(0, 1 - r/0.1) (r = relative (delay, bw) difference of in- and out-hop) | 4.2 417->416 0.937 | | 6.1 | 3.74, 99/101 | unchanged | 0.899; 0.997 | rejected: rho at the band edge and still 0.34% jumps > 6% |
| 65c | soft sharing, eps 0.3 | 4.3 407 0.904 | | 6.1 | 3.84, 94/101 0.908 | | | rejected (smooth, but pairs -10) |

Why #63 is not adopted although it is better on every number: it changes the fitted theta of every version (v2 / v3 /
v3.1 reproducibility by `fit.py --init` and all quoted numbers), the ranking gain is inside the noise band (tau vs
v3.1 0.997 on the 218 placements), and the residual cases do not move. Recommended for the next recalibration
(with the calib3 data): switch `fit.py` breakdown targets to `r5_steps.phases()` for all versions at once.

## Smoothness (goal 2, `r5_smooth.py`, `r5_bsens.py`)

24,000 perturbations: seeds 1000-4999 (1000 topologies per N in 8 / 16 / 32 / 64), a random and a region-sorted
placement each, 3 changes of one symmetric pod pair (pipeline hop 2/3, DP-chain pair 1/3), delay or bandwidth +-5%.
A bandwidth-bound time can move by 5.26% for a 5% change, so > 6% is excess.

| model | > 5% | > 6% | > 10% | p99 | max | > 6% by N (8 / 16 / 32 / 64) |
|---|---|---|---|---|---|---|
| v2 | 0 | 0 | 0 | 2.82% | 4.2% | 0 |
| v3 | 0 | 0 | 0 | 2.84% | 6.1% | 0 / 0 / 0.02% / 0 |
| v3.1 | 1.05% | 1.00% | 0.52% | 5.84% | 16.6% | 2.78 / 1.20 / 0 / 0% |
| v3.1, sharing decided on the unperturbed matrices | 0 | 0 | 0 | 2.12% | 4.2% | 0 |
| v3.1 soft 0.1 / 0.3 | 0.59 / 0 | 0.34 / 0 | 0 / 0 | 3.69 / 2.43% | 9.1 / 4.2% | |

- Every v3.1 jump comes from the netem-class rule (a stage "shares" when its in- and out-hop have exactly equal
  (delay, bw), as `k8s/test.py` builds one qdisc per distinct pair). With the classes frozen, v3.1 is as smooth as v2.
- This is the testbed's behaviour, not a model artefact, and it is supported by the measured runs (#65a). An optimizer
  cannot perturb link values; in the benchmark topologies equal values come from equal region pairs (rounded matrix
  entries), so the rule acts on placements as a discrete property (stage between two hops of the same region pair).
- Regime switch: S is fixed per N (`PARALLELISM`: N8 / N16 PP4, N32 / N64 PP8), so an optimizer cannot cross it.
- Socket buffer b (fixed): +-5% moves predictions by 1.2-1.3% on average (max 4.2%, never > 6%). The cliff is at
  b = 4.0 MiB for PP <= 4 (2b = A): crossing it (4.0 -> 3.99) changes N8 / N16 predictions by 14.7-15.3% on average,
  max 47%; b = 4.5 sits 12.5% above it. The PP8 cliff (b = A = 8 MiB) is far.
- Conclusion: keep v3.1 as is; no smooth variant matches it (#65).

## A100 plan with v3.1 (goal 3)

- `stepsim.RunSpec(..., p2p_channels=None)`: v3.1-only, prediction-only override of the NCCL p2p channels per peer
  (None = rule c(S)). v2 / v3 / v3.1 predictions are bit-identical to HEAD over 338 specs (`r5_verify.py`).
- `k8s/make_calib3_configs.py` now also writes `v3.1` (sim/theta.json) and `v3.1_mech` (with the run's channel count, or
  sock_buf_mb 16 for the sysctl run, as `event_mech`) into `k8s/calib3/predictions.json`. Configs unchanged.

| run | measured before | v3 | event | event_mech | v3.1 | v3.1_mech | kappa (#64) |
|---|---|---|---|---|---|---|---|
| c3_p8_T1rev | 37.8 | 35.4 | 39.8 | | 39.2 | | 36.4 |
| c3_p8_T1rev_ch2 | | 35.4 | 39.8 | 27.6 | 39.2 | 26.9 | 26.9 |
| c3_p4_T1rnd0_ch1 | | 27.3 | 29.8 | 44.9 | 29.5 | 44.6 | 39.1 |
| c3_p8_T1rev_b16 | | 13.4 | 16.2 | | 15.5 | | 14.8 |
| c3_p8_T1rev_bigbuf | | 35.4 | 39.8 | 23.9 | 39.2 | 23.2 | 23.2 |
| c3_p4_T1rnd0 | 28.4 | 27.3 | 29.8 | | 29.5 | | 29.4 |
| c3_p2d4_c2s305_chainA | | 62.1 | 63.4 | | 63.4 | | 62.4 |
| c3_p2d4_c2s305_chainB | | 83.8 | 86.3 | | 86.1 | | 85.1 |
| c3_p4d2_c2s305_best | 52.2 | 44.1 | 52.9 | | 53.0 | | 53.1 |
| c3_p4d2_c2s305_bestrev | 50.6 | 43.5 | 51.4 | | 51.4 | | 51.4 |

- v3.1_mech reproduces event_mech within 3% on all three mechanism runs: the two decisive channel runs test v3.1's
  core assumption the same way as the event model's (v3: no change).
- c3_p4_T1rnd0_ch1 separates the serialized cycle (v3.1 44.6 s) from the kappa reading (39.1 s).
- Trace questions added for step 0 (existing tidy traces): recv(i+1) start vs comp(i) end (D4), per-rank opt_comp
  duration vs the backward-end stagger and the pod's CPU count (D3).

# Round 6 (2026-12-05 07:45-): corrected phase targets for every version (#63 done properly), kappa mechanism search

Scripts (`sim/scratch/`): `r6_cand.py` (LOTO / strict / start band / strict band per version and target, same procedures as
r5_cand), `r6_rank.py` (big-N ranking vs the event model and vs uncorrected v3.1, from the stored theta files),
`r6_rankband.py` (start band of the big-N ranking), `r6_lags.py` (per-stage drain lags), `r6_kappa.py` (compute
sensitivity of the PP8 period). `sim/compare_versions.py` printed the holdout once, after the adoption decision below.

## Code

- `sim/fit.py`: `load(targets="rank0" | "phase")`, `--targets` (default `rank0`). `phase_targets(tag, pp)` = the
  `r5_steps.py` computation (fwd = last forward end over replica 0's ranks - rank 0's forward start, bwd = rank 0's backward
  end - that, means over iterations >= 1 and GA steps); the opt target stays rank 0's (identical to r5_steps' opt0).
  Equal to `r5_phases.json` within 7e-15 s; G (fwd + bwd) + opt = rank-0 iteration within 0.03% (log rounding).
  `stepsim.fit_two_stage` unchanged (the targets are data).
- Old thetas reproduce exactly with `--targets rank0` (difference 0.0): `sim/theta.json` (v3.1 start),
  `sim/theta_v3.json` (v3 start), `output/sim_v2/theta.json` (v1 theta + dp_bw_eff 0.9).
- New theta files (`fit.py --targets phase`, same documented starts; equal to compare_versions' "... phase" fit-on-all):
  `sim/theta_v31_phase.json`, `sim/theta_v3_phase.json`, `sim/theta_v2_phase.json`. Gitignored by `sim/*.json` (need
  `git add -f`). Compute parameters move the same way for every version (stage-1 notc fit):
  f_layer 0.0041 -> 0.0045, b_layer 0.0111 -> 0.0104, f_emb 0.0124 -> 0.0142, b_emb 0.0211 -> 0.0202 (v3.1).
- `sim/compare_versions.py`: rows "v2 phase", "v3 phase", "v3.1 phase"; prints PP4 / PP2 MAPE too. Old rows unchanged
  (loto_versions.json identical for v1 / P only / v2 / v3 / v3.1).

## Results (band = r5_cand start band W 4 / 8 / 12, dp_bw_eff 0.7, beta 0.5)

| version / targets | LOTO MAPE all (03 / 15 / PP8 / PP4 / PP2) | pairs (band) | rho (band) | regret mean/max (band) | PP8-excluded (band) | date split MAPE, pairs (band) | big N vs event tau / top-1 (band) | tau vs v3.1 rank0 |
|---|---|---|---|---|---|---|---|---|
| v2 rank0 | 10.8 (8.3 / 14.5 / 26.0 / 9.3 / 10.0) | 391 (389-391) | 0.854 (0.843-0.854) | 1.19/6.66 | 26.0 (-24.2) | 14.47, 87/101 | 0.189 / 1/12 | 0.164 |
| v2 phase | 10.4 (7.8 / 14.2 / 26.0 / 8.9 / 9.3) | 391 (389-392) | 0.854 (0.843-0.855) | 1.19/6.66 | 26.0 (-24.2) | 14.18, 87/101 | 0.190 / 1/12 | 0.165 |
| v3 rank0 | 5.0 (4.6 / 5.5 / 8.4 / 4.7 / 3.6) | 418 (417-418) | 0.943 (0.924-0.943) | 0.22/1.99 | 19.9 (19.8-20.5) | 8.05 (8.03-8.19), 96 (95-96) | 0.666 / 4/12 | 0.736 |
| v3 phase | 4.4 (4.1 / 4.9 / 6.7 / 4.3 / 2.9) | 415 (415-416) | 0.921 (0.921-0.940) | 0.23/1.99 | 14.9 (14.8-15.8) | 6.81 (6.79-6.96), 96 (95-96) | 0.669 / 5/12 | 0.734 |
| v3.1 rank0 | 4.2 (4.5 / 3.6 / 6.7 / 3.9 / 3.9) | 417 (416-420) | 0.947 (0.937-0.955) | 0.22/1.99 | 6.1 (5.7-6.2) | 3.64 (3.60-3.85), 99 (99-101) | 0.897 (0.897-0.899) / 9/12 | 1 |
| v3.1 phase | 3.8 (4.0 / 3.4 / 6.5 / 3.5 / 3.2) | 420 (419-420) | 0.951 (0.945-0.958) | 0.22/1.99 (0.10/1.38 at one start) | 6.0 (5.6-6.1) | 3.48 (3.44-3.70), 101 (99-101) | 0.900 (0.890-0.900) / 9/12 | 0.996 (min 0.989) |

- Residual cases (LOTO, p8d1_T1_identity / p8d1_T1_rev / c2s323 PP8 mean / T2 MAPE): v3.1 +14.7 / +4.0 / +8.6 / 4.7 ->
  +14.2 / +3.7 / +8.4 / 4.2; v3 +0.9 / -6.9 / -9.7 / 3.2 -> +1.2 / -4.7 / -7.9 / 2.2; v2 unchanged within 0.6.
- Fresh topologies vs the event model, v3.1 rank0 -> phase: seeds 1000-1009 N32/N64 tau 0.964 -> 0.963 (20/20 both),
  N8/N16 0.977 -> 0.974 (20/20 both); seeds 2000-2009 N32/N64 0.930 -> 0.930 (18/20 both); **N8/N16 0.990 -> 0.984-0.987
  over the band, top-1 19-20/20 -> 18/20, regret max 0-1.02 -> 1.02% (phase slightly worse at every start)**. Caveat: the
  event reference uses compute parameters fitted with rank-0 targets (r3_bigN TH_EV from v3 theta), so agreement with it
  slightly favours rank0-calibrated compute; this check cannot judge the compute split.
- Measurement noise is larger than thought: r6_cand.py (targets from fit.load) and r5_cand.py (targets from
  r5_phases.json, equal within 7e-15 s) give v3 phase pairs 415 vs 416, rho 0.921 vs 0.940, and v3.1 phase date split
  101/101 rho 0.978 vs 100/101 rho 0.956. A 1e-14 change of the targets moves a near-tie pair; rho moves up to 0.02.
- Holdout (printed once by compare_versions after the decision; not used): v3.1 phase MAPE 3.5%, ratio |err| 1.7%, sign
  10/10, geomean 1.145 (rank0: 3.6 / 1.8 / 10/10 / 1.146); v3 phase 4.8 / 3.9 / 10/10 / 1.138 (5.2 / 3.9 / 1.143);
  v2 phase 11.3 / 7.3 / 8/10 / 1.170 (11.6 / 7.1 / 8/10 / 1.175).

## Decision: phase targets not made the default; `sim/theta.json` unchanged

Rule given for this round: overwrite `sim/theta.json` only if corrected v3.1 wins on every check beyond the noise band.
It wins beyond the band only on LOTO MAPE (4.2 -> 3.8, every start). Pairs, rho, regret, PP8-excluded, date split and
big-N tau all overlap their bands, and the fresh N8/N16 set vs the event model is slightly worse at every start (see
caveat). So no adoption, no cache regeneration, no rescoring. The corrected targets are available as
`fit.py --targets phase` and the theta files above; they are the better-defined targets and the recommended choice for
the next recalibration with new data, where the comparison is not against references built on the old compute split.
For v3, the phase target clearly improves MAPE and the strict PP8-excluded check (19.9 -> 14.9) at a cost of 2-3 pairs
(at the band edge); v3 is not the default either way.

## kappa (#64): mechanism search from per-rank timing

- NCCL 2.20.5 `src/enqueue.cc` (ncclLaunchPrepare, lines ~1247-1267 / 1405-1421): every kernel of a communicator waits on
  the communicator's deviceStream and deviceStream waits on it, so recv(i+1) cannot start before send(i) ends on the GPU,
  whatever stream it is launched on. DT-FM uses one cupy NCCL communicator per pipeline group for both directions
  (`comm/nccl_backend.py`, `GpipeAsync`). So "recv(i+1) kernel overlapping compute(i)" is ruled out by the code (the
  round 5 candidate mechanism); only proxy-side (CPU) data movement can overlap compute.
- **Model-free compute sensitivity** (`r6_kappa.py`): pairs of PP8 phases with the identical hop sequence (same hops,
  direction and netem sharing; only forward vs backward compute differs): T1_identity F/B, T1_rev F/B, c2s305 best F vs
  bestrev B and bestrev F vs best B, the same for c2s323. dP / d(c_b - c_f) = 0.41, 0.57, 0.43, 0.61, 0.47, 0.52, mean
  0.50 (with the rank0 compute split, c_b - c_f = 20.9 instead of 17.7 ms: mean 0.42). v3.1 and the event model give 1.00,
  kappa 0.53 gives 0.53. This confirms #64's kappa without any model of the communication.
  (Correction to round 5 D4: "middle-stage compute difference 19.3 ms" was the mean over all 8 stages; the middle-stage
  difference is 17.7 ms with the phase theta, 20.9 ms with the rank0 theta.)
- The period level, however, matches 1-token cycles: v3.1's A <= w (2-/3-token) forms applied at PP8 give the right
  sensitivity class (0.22-0.50) but periods 23% (w 4.5 MiB) or 39% (w 9 MiB = send + receive buffer) too short. v3.1 1-token:
  period MAPE 6.3% (bias +4.7), kappa 0.53: 4.4% (-1.0). So the data want "1-token comm cost, half the compute": no cycle
  of the current protocol model has that (sensitivity = computes / tokens on the binding cycle; 1/2 needs 2 tokens).
- Drain lags (`r6_lags.py`, end-time differences of neighbouring ranks): notc PP8 forward middle stages 15-21 ms
  (= c_f 13.5 + ~6 ms tails at the measured 8-14 Gbit notc bandwidth, so the forward compute itself is right); backward
  42-53 ms, rising toward stage 1, and 95 ms after the last stage (backlog behind the 51 ms last stage, not clean compute).
  tc runs: lags are dominated by buffered backlog and include negatives (-162 ... +745 ms); not usable for kappa.
- Not identified. The only consistent statement: in PP8 tc phases about half of a middle stage's compute is hidden while
  the communication cost per message stays that of a 1-token cycle. Candidate to test with the tidy traces (per
  micro-batch recv / comp / send events of one PP8 run): does send(i)'s duration shrink when comp(i) is longer (proxy
  drains buffered bytes during compute), or does recv(i+1)'s duration shrink (bytes of i+1 arrive during comp(i) beyond
  the w + NF the model allows)? kappa not adopted.

# Round 7 (2026-12-05 08:00-): proxy-side model of kappa, CPU contention of the PP8 optimizer step

Scripts (`sim/scratch/`): `r7_ev_sens.py` (event-model compute sensitivity on the 6 PP8 same-hop-sequence pairs + period
level, any `r3_net.phase` kwargs), `r7_grid.py` / `r7_grid2.py` (156 buffer configurations, logs `r7_grid*.log`), `r7_jit.py`
(stochastic per-message hold), `r7_net.py` (= r3_net + per-kernel times, `detail=True`), `r7_trace.py` (per-stage recv /
compute / send of one micro-batch in the event model), `r7_bounds.py` (v3.1 period split into non-compute bound and
middle cycle), `r7_lam.py` / `r7_lamF.py` (compute weight per PP group), `r7_opt.py` (optimizer step vs host contention).
NCCL 2.20.5 sources read: `src/transport/net.cc` (send / recvProxyProgress), `src/transport/net_socket.cc`,
`src/proxy.cc` (ProxyAppend), `src/init.cc` (p2p chunk size), `src/misc/profiler.cc`. No model change, holdout not used.

## kappa: proxy (CPU-side) asynchrony as implemented in NCCL 2.20.5 (#66)

What the proxy can move, from the code (socket transport, nNodes = 8 so `p2pChunkSize` = NCCL_P2P_NET_CHUNKSIZE 128 KiB;
p2p connections use shared buffers; NCCL_SOCKET_NTHREADS / NSOCKS_PERTHREAD auto = 0 / 1 on a veth, so the data goes on
the request's control socket: one TCP connection per channel and direction; NCCL sets TCP_NODELAY only, no SO_SNDBUF /
SO_RCVBUF, so Linux autotuning applies):
- Proxy ops of one connection run strictly in order (`ProxyAppend`: a new op on a busy connection becomes `nextPeer` and is
  started only when the previous op is freed).
- Send op i: posts at most min(NCCL_STEPS 8, 16 / nsubs) credits of 128 KiB to the GPU (`posted < done + maxDepth`), isends
  a slot when the GPU filled it, frees the slot when `test` reports the isend complete, i.e. when the 128 KiB were
  accepted into the socket send buffer. Op i+1 (its GPU credits) starts only after every isend of op i completed.
- Recv op i+1: posts at most 8 irecvs of 128 KiB (= NF, 1 MiB) and only after op i is done, i.e. after the GPU consumed
  message i (recv kernel i end). Bytes beyond the posted irecvs stay in the kernel receive buffer (TCP window).
- So while stage s computes micro-batch i (and while its send(i) kernel runs), the proxy can pre-load message i+1 by at
  most NF + receive window on the incoming hop (+ the upstream's sender-side FIFO / sndbuf), and drain at most the
  residual (FIFO + sndbuf) of the previous send on the outgoing hop. These are capacities, fixed per hop; compute time
  only decides whether they are reached. This is exactly what `r3_net` simulates (SB = FIFO + sndbuf, RB = window,
  NF, ACK on arrival, window update on read, kernels serialized).
- Derivation: the middle stage's GPU chain is recv(i+1) -> comp(i+1) -> send(i+1) -> recv(i+2) for every i (NCCL
  serialization + the event waits), so P = c_s + R_s + S_s at the binding stage. A wait can only shrink with c if it is
  rate-limited (a buffer still filling / draining at the end of the compute); then it shrinks by the full delta-c and the
  binding bound becomes a hop bound (A / B type). If capacity-limited, it does not shrink. Per binding cycle dP/dc is 0 or
  1. A uniform 1/2 needs a cycle of 2 tokens with one compute, which needs per-hop buffering >= A (A <= w forms), whose
  level is 23-39% too short (round 6). **The proxy model does not give "1-token cost, half the compute".**
- Check with the event model (all of the above at 128 KiB chunks), 156 configurations SB 3.5-9, RB 2.5-8, W 4.5-16, NF 1-2 MiB
  (`r7_grid*.log`); measured per-pair sensitivity 0.41-0.61 (sd 0.07):
  - default b 4.5: 1.00 on all 6 pairs, period MAPE 6.3% (bias +4.7);
  - configurations with mean sensitivity 0.3-0.7 (31): per-pair sd >= 0.26 (mixtures of ~0 and ~1, e.g. SB 6.5 / RB 6:
    0.26 0.89 0.96 0.96 0.61 0.50) and |period bias| 23-32% unless SB >= 7.5 MiB;
  - configurations with |period bias| < 10% (76): mean >= 0.33, again 0/1 mixtures (SB 9 / RB 3: 1, 1, 0.06, 0, 0, -0.04);
    SB 7.5 / RB 3.5 (mean 0.63, MAPE 6.1) needs 6.5 MiB of sndbuf payload behind the 1 MiB FIFO, above the per-netns
    default tcp_wmem max 4 MiB.
- Stochastic smoothing (`r7_jit.py`, per-message hold Exp(j RTT), 3 seeds): j 0.1 / 0.3 / 0.6 -> mean sensitivity 0.99 /
  0.98 / 0.90, period bias +8 / +15 / +27%. Not it.
- T1_identity is the one pair near a kink (hop bound 59.9 ms vs middle cycle 68.0 F / 85.6 B, `r7_bounds.py`); all other
  PP8 phases sit 56-156 ms above the hop bound, so a max-type switch cannot explain them.

## kappa is PP8-specific (#67)

Compute weight lambda in the v3.1 cycle terms (fill unscaled), forward phase of replica 0 only (clean target also for
DP 2; `r7_lamF.py`), MAPE / bias %:

| group | lambda 0 | 0.5 | 0.75 | 1.0 | 1.25 | model dP/dc |
|---|---|---|---|---|---|---|
| PP4 (93) | 14.4 / -14.4 | 11.5 / -11.5 | 8.3 / -8.2 | **5.8 / -4.2** | 8.2 / +0.1 | 0.36 |
| PP8 (10) | 5.0 / -3.2 | **4.5 / -0.6** | **4.3 / +1.1** | 5.0 / +2.8 | 5.8 / +4.5 | 1.00 |
| PP2 (10) | 25.4 | 13.4 | **7.9 / -3.1** | 17.5 / +9.0 | 30.2 | 0.63 |

PP4 wants the full compute weight (or more), so "compute runs faster in tc runs than in the no-tc fit" is not a general
explanation; the effect is tied to PP8 (1 p2p channel, A > w regime). The per-phase B targets of DP 2 runs include
the wait for the other replica (barrier), so they are not usable for this test (`r7_lam.py`: B - F residual +20 / +33 ms
per micro-batch at PP4 / PP2).

Status: **kappa unexplained; not adopted** (#64 stays "ready, not adopted"). Remaining candidates, all outside the
modelled protocol: the compute of PP8 middle stages in tc phases (c_b - c_f smaller than the no-tc 17.7 ms), Linux TCP
behaviour not in the event model (receive-window update threshold, autotuning of rcvbuf / sndbuf that follows cwnd).
Decisive trace fields: `k8s/calib3/README.md` (round 7 section).

## PP8 optimizer step: CPU contention (#68)

- Placement: every pod log of all 17 jobs (118 logs, `A100_results/jobs/*/pod*.log`) prints `ip=10.42.0.x`; the cluster
  CIDR 10.42.0.0/16 with a /24 per node (k3s / flannel default, assumed) means **all pods ran on one node**.
  `experiment.yaml` sets no CPU request / limit (GPU limit only). No log records nproc or the node's CPU count.
- Absolute per-rank timing (`r7_opt.py`, PP8 x DP1, 11 runs, 55 iterations): "optimizer step" = offloaded Adam +
  cuda sync + final barrier, so all ranks end together (spread <= 0.13 s) and rank 0 (always the last to finish its
  backward) logs T_end - Be_0. Rank 7 finishes first; the backward-end spread equals the stagger.
  - No contention (T_end = max_r (Be_r + w P_r), P_r from `spec.params`, rank 0 0.215 Gparam, middle 0.151, rank 7
    0.155): rms 0.68 s, corr 0.70; with an offset: leave-one-run-out run-mean error rms 0.74 s. It predicts a constant
    rank-0 time (rank 0 has the most parameters and finishes last), so it cannot produce 0.63-2.78 s.
  - Processor sharing (rate min(1, k / n_active)): fitted w 1.77 s/Gparam, k 0.84: leave-one-run-out rms **0.28 s** (max
    0.54); k = 2 fixed: rms 0.29, corr 0.96. It reproduces the direction pairs (c2s305 best / bestrev measured 0.80 /
    1.30, PS-2 1.19 / 1.69; c2s323 2.07 / 0.91 vs 1.87 / 1.23).
  - Rates: alone 0.63 s / 0.215 Gparam = 2.9 s/Gparam (c2s323_worst, stagger 3.5 s); all 8 together (p8 notc, stagger
    0.37 s) 12.9 s/Gparam; theta's opt_per_gparam 13.5 s/Gparam is the contended rate. PP4 x DP2 notc offload vs
    no-offload: 5.9 vs 1.15 s. The host behaves as if it ran about 1-2 offloaded optimizers at full speed.
- Conclusion: supported (shared host resource: CPU or host memory / PCIe, not distinguishable from the logs). **Not
  modelled**: it depends on how many pods share a host and on per-stage end times; the scored N16-N64 settings have no
  host layout. Recorded consequence: the fitted optimizer rate is ~4.6x the solo rate, so for a deployment with one pod
  per host the optimizer term (and the DP time it hides through beta) is overstated; placement ranking at DP > 1 could
  shift through the overlap term (not quantified).

## Registry (#66-#68)

| # | idea | result | verdict |
|---|---|---|---|
| 66 | kappa from proxy-side asynchrony (NCCL 2.20.5 op serialization, 8 x 128 KiB slots, socket buffers) | derivation: dP/dc in {0, 1} per binding cycle; event model over 156 buffer configs never gives per-pair ~0.5 at the right level; jitter does not either | rejected as the kappa mechanism |
| 67 | kappa = compute weight in tc runs (all PP) | PP4 forward wants lambda 1.0-1.25, PP8 0.5-0.75 | rejected as a general effect; kappa is PP8-specific |
| 68 | PP8 optimizer step = host contention of the 8 offloaded optimizers | one node (10.42.0.x), PS model LORO rms 0.28 s vs 0.74 s without contention | supported; documented, not modelled |

# Round 8 (2026-12-05 08:25-): deployment variant (uncontended optimizer rate), effect on rankings and scores

Question: round 7 (#68) found that the fitted `opt_per_gparam` 13.49 s/Gparam is the rate of 8 offloaded optimizers
contending on one host. The scored settings (geo-distributed pods) imply one pod per host. How much do conclusions change if
the optimizer term uses the uncontended rate? Default model and `sim/theta.json` unchanged (prediction-only variant).
Scripts (`sim/scratch/`): `r8_opt_rate.py` (rate + uncertainty), `r8_dep.py` (decomposition helper, self-check),
`r8_rank.py` (218 big-N + fresh N16-N128 + local search), `r8_n8exact.py`, `r8_char.py`, `r8_search_an.py`,
`r8_fixed.py`, `r8_build_dep.py` (variant caches), `r8_score_all.sh` (-> `r8_scores/`). Holdout not used.

## Variant definition (#69)

- Deployment variant = v3.1 theta with `opt_per_gparam` replaced by the solo (one optimizer per host) rate w_solo of the
  round-7 processor-sharing fit: rank r needs w P_r s alone; with n optimizers active each runs at min(1, k/n), so
  w_solo = w / min(1, k). Everything else (beta = 0.047 overlap rule, pipeline, DP chain) is unchanged.
  File `sim/theta_v31_deploy.json` (+ copy `adrs/dtfm_placement/output/sim_v31_deploy/theta.json`); no code change in
  `stepsim.py`; `score_ver.py` gained version `v31_deploy` (reads that folder).
- `r8_opt_rate.py` (PP8 x DP1, 11 runs, 55 iterations, rank-0 optimizer step):

  | k (fixed) | 0.5 / 1 | 1.5 | 2 | 2.5 | 3 | 4 |
  |---|---|---|---|---|---|---|
  | w_solo s/Gparam | 2.10 | 2.98 | 3.81 | 4.50 | 5.16 | 6.14 |
  | fit rms s | 0.258 | 0.281 | 0.293 | 0.328 | 0.357 | 0.441 |
  | leave-one-run-out rms s | 0.278 | 0.302 | 0.314 | 0.349 | 0.380 | 0.470 |

  Free (w, k): w 1.95, k 0.93 -> w_solo **2.10**. Run bootstrap (200): w_solo 5/50/95% = 1.98 / 2.12 / 2.27, k 0.73-1.08
  (k > 1 in 17%). For k <= 1 only w / k is identified (the host acts as one optimizer shared by all active pods).
  Statistical band 2.0-2.3; structural band (k up to 2, LORO +0.04 s) up to 3.8. Adopted central value 2.10; checked
  at 3.81 as the high end. Contention factor of the default: 13.49 / 2.10 = 6.4 (13.49 / 3.81 = 3.5). The round-7
  "alone 2.9" (c2s323_worst) had one other optimizer active, so it is itself mildly contended.
- Caveat: w_solo is identified from PP8 (0.15-0.21 Gparam per rank); the scored N8/N16 stages hold 0.37 Gparam
  (linear scaling assumed). The rank-0 "optimizer step" also contains cuda sync and the final barrier.

## Why the effect is small: DP sync hides the optimizer, not the reverse

T_opt = max(opt0, T_dp) + beta min(opt0, T_dp). The rate only matters through opt0 = rate x Gparam(max stage):
v3.1 4.93 s (PP4, 6 layers) / 2.90 s (PP8, 3 layers); variant 0.77 / 0.45 s. In the geo-distributed topologies T_dp is
usually far larger (fresh sets, median 12-34 s, min 1.5-2.6 s), so T_opt = T_dp + beta opt0 and the variant only
subtracts the constant beta (13.49 - 2.10) Gparam = 0.196 s (PP4) / 0.115 s (PP8) per iteration. Only placements with
T_dp < opt0 ("DP hidden" under v3.1: all DP replicas of each stage within fast intra-region links) change otherwise; they
gain 0.15-2.4 s more under the variant.

| set | DP hidden under v3.1 | at rate 3.81 |
|---|---|---|
| 218 big-N placements (N32/N64 scored topologies) | 0 / 218 (T_dp / opt0 >= 1.78) | 0 |
| fresh N16 (seeds 1000-4999, 24 placements each) | 0.89% | 0 |
| fresh N32 / N64 / N128 | 0.92 / 0.47 / 0.19% | 0 |
| fresh N8 | 6.1% | 0 |
| DP-local (stage-major region-sorted) placements only, N16 / N32 / N64 / N128 | 3.6 / 3.7 / 1.9 / 0.8% | |

## Rankings (#70; v3.1 vs variant, `r8_rank.py report`, `r8_n8exact.py`, `r8_search_an.py`)

| set | tau mean / min | top-1 same | regret of v3.1's pick under the variant mean / max |
|---|---|---|---|
| 218 big-N placements | 1.000 / 1.000 | 12/12 | 0 / 0 |
| fresh N16, 4000 topologies x 24 | 0.999 / 0.701 | 3993/4000 | 0.00 / 2.87% |
| fresh N32, N64 | 1.000 / 1.000 | 4000/4000 each | 0 / 0 |
| fresh N128 | 1.000 / 0.707 | 3999/4000 | 0.00 / 4.58% |
| fresh N8 (not asked; scored set has N8) | 0.996 / 0.575 | 3954/4000 | 0.02 / 5.37% |
| N8 exhaustive optimum, seeds 1000-1099 | | 95/100 | 0.054 / 2.52% |
| swap local search (2000 calls) N16/32/64/128, seeds 1000-1099 | | identical placement 400/400 | 0 |

Same numbers at rates 2.9, 3.81, 5.16 (identical to 2 decimals). The local searches under both objectives (same RNG and
start) took the same path in all 400 topologies: every accept decision agreed.

## Character of the changes (`r8_char.py`, `r8_n8exact.json`)

- Every flipped placement pair in the fresh sets (N16 252 pairs, N128 36, N32/N64 none) is a DP-local vs a
  pipeline-local placement, and the DP-local member always has hidden DP under v3.1. The variant moves DP-local placements
  up: under v3.1 their DP sync is free up to opt0 (a DP group at 4 s and one at 1.5 s cost the same 4.93 s), under the
  variant it costs T_dp.
- N8 optimum changes (5/100): three are within the DP-local family (T_dp 3.5-5.4 -> 3.2-4.5 s, T_pipe +0.2-0.6 s,
  regret 0.35-1.24%); two switch family (seed 1045 / 1077: v3.1 picks a region-local pipeline with cross-region DP,
  T_pipe 17.3 s + T_dp 26-31 s; the variant picks region-local DP, T_dp 3.5-3.7 s + T_pipe 40-44 s; the two were within
  0.5% under v3.1; regret 0.8 / 2.5%).
- So the hypothesis "DP spread across far regions becomes more costly" holds only relatively: far-DP placements cost the same in
  both models (T_dp already exposed); what changes is that fast, region-local DP stops being charged the 4.9 / 2.9 s
  contended optimizer floor. The effect is confined to topologies where a DP-local and a pipeline-local layout are
  near-tied, which happens mostly at N8 (PP4, 6 layers per stage, only 2 replicas).

## Program scores (#71; `r8_score_all.sh` -> `r8_scores/`, `r8_fixed.py`)

Variant caches: `r8_build_dep.py 2.10` re-ran reference.py / baselines.py with `load_theta` and `CACHE` redirected to
`adrs/dtfm_placement/output/sim_v31_deploy/` (log `r8_build_dep.log`; the v3.1 caches and `sim/theta.json` hash-checked
unchanged). All 24 paper_ga, random-best, ga_sim and greedy placements and all 6 N8 optima are the same placements as
under v3.1 (only their times change). Policy agent's program: read-only copy of
`team07_wt/policy/adrs/dtfm_placement/opt_v2/best_program.py` (sha256 e08d6ba2..., copied 08:25) as
`sim/scratch/r8_policy_opt_v2.py`; that program was tuned against v2 (its log: train 1.270 / held-out 1.314 under v2).

| program | v3.1 train / held-out (vs ga_sim) | variant train / held-out (vs ga_sim) | v3.1 placements re-timed under the variant |
|---|---|---|---|
| agent_cc | 1.191 / 1.188 (0.975 / 0.939); rerun held-out 1.196 | 1.195 / 1.200 (0.977 / 0.948); rerun held-out 1.188 | 1.193 / 1.188 |
| EvoX | 1.192 / 1.176 (0.976 / 0.929) | 1.194 / 1.176 (0.976 / 0.929) | 1.194 / 1.176 |
| adaevolve | 1.230 / 1.304 (1.007 / 1.031) | 1.230 / 1.304 (1.005 / 1.031) | 1.232 / 1.304 |
| policy opt_v2 | 1.188 / 1.200 (0.973 / 0.949); rerun held-out 1.186 | 1.187 / 1.190 (0.970 / 0.940); rerun held-out 1.187 | |

- Model effect on fixed placements: +0.000 to +0.002 (both times shrink by the same ~0.1-0.2 s; N8 +0.009 at train
  because N8_s0's best placements have hidden DP).
- Re-search differences are run-to-run noise of the time-limited programs: held-out N32_s102 alternates between 61.2 and
  66.6-67.8 s for agent_cc / policy in repeated runs under the same model (held-out score +-0.008).
- Order unchanged: adaevolve first and the only program above ga_sim; agent_cc, EvoX and the policy agent's opt_v2 are
  within noise of each other under both models. opt_v2's v2 gain (+0.001 / +0.006 over agent_cc) does not carry over to
  v3.1 (it was optimized for v2's (C, D) structure).

## Decision (#72)

Keep v3.1 (contended rate) as the default; ship the variant as a prediction-only option. Reasons: the rate change moves
rankings only where a DP-local and a pipeline-local layout are near-tied (N8 5/100 optima, max regret 2.5%; N16-N128
<= 0.2% of fresh topologies, 0/400 search optima, 0/12 on the big-N set), program scores move <= 0.002 on fixed
placements and the program order is the same; the contended rate is what the calibration data measured, while the
uncontended rate rests on an 11-run PS fit with a structural range of 2.1-3.8 s/Gparam and unverified linear scaling to
0.37 Gparam stages. Scoring assumption to state: one host's CPU is shared by the 8 pods as in the testbed; the
optimizer time is a floor (4.9 s PP4 / 2.9 s PP8) under which DP sync is free.

## Registry (#69-#72)

| # | idea | result | verdict |
|---|---|---|---|
| 69 | deployment variant: opt_per_gparam = uncontended rate from the round-7 PS fit | w_solo 2.10 s/Gparam (bootstrap 90% 1.98-2.27; k-profile up to 3.81 at k = 2, LORO +0.04 s); `sim/theta_v31_deploy.json` | built (prediction-only option) |
| 70 | ranking effect of #69 | 218 big-N tau 1.000, 12/12; fresh N16-N128 tau >= 0.999, top-1 >= 3993/4000, regret max 4.6%; local-search optima 400/400 identical; N8 exact 95/100, regret mean 0.05% max 2.5%; same at 2.9-5.2 | negligible except N8 near-ties |
| 71 | score effect of #69 (variant caches regenerated) | fixed placements +0.000-0.002; re-search changes within +-0.01 run noise; order unchanged | negligible |
| 72 | make the variant the default | not justified by the effect size and the weaker evidence for the rate | rejected; documented as a scoring assumption |

# Round 10 (2026-12-05 10:25-): long-RTT window limit and PP2 -> v3.2 (new version, theta length 15)

Scripts (`sim/scratch/`): `r10_diag.py` (replica-0 forward period vs v3.1 per run, implied in-flight bytes),
`r10_net.py` (= r3_net + optional delayed ACK / receive autotuning restart / RFC 2861 cwnd validation; defaults = r3_net),
`r10_ev.py` (event model per run, replica-0 forward phase vs measured Tf = clean target, any W / SB / RB / flags),
`r10_data.py` (= r4_data with the round-10 event config `h16`, -> `r4_rep_*_h16.json`), `r10_v32.py` (closed form),
`r10_check.py` (closed form vs event per replica-phase), `r10_iter.py` (event iteration LOTO, r3_iter procedure),
`r10_cand.py` (LOTO / strict / start band, r5_cand procedure), `r10_strictband.py`, `r10_groups.py`, `r10_rank.py`
(ranking vs the event model), `r10_verify.py` (old theta files bit-identical), `r10_build_v32.py` + `r10_score_all.sh`
(v3.2 caches in `output/sim_v32/`, scores -> `r10_scores/`). Holdout not used for any choice (printed once by
compare_versions after the decision).

## Diagnosis (`r10_diag.py`, phase theta compute, replica-0 forward period P = (Tf - fill) / (M - 1))

- Window-bound phases (BDP per connection > 4.5 MiB): T2_dplocal / T2_identity / T2_rnd0 +15.8 / +15.7 / +18.8% above
  v3.1's period, homo_d100 +20.9%, and also **PP2** p2d4_c2s305_best / bestrev +19.5 / +18.6% (39 ms / 1.02 Gbit hop).
  Implied in-flight bytes per TCP connection 3.77-3.89 MiB in all seven (homo_d100 3.70). The fitted DP window
  `tcp_window_mb` 7.55 MB = 7.2 MiB over 2 connections = 3.6 MiB each: the long DP transfers say the same.
- Rate-bound phases (A / B binding, mostly PP4 on 0.33-0.5 Gbit hops): measured +4 ... +8% above v3.1 (mean about +6%),
  with no RTT dependence. Separate effect (H6 below).
- Short-RTT PP8 phases are capacity-bound (A > w forms) and want w >= 4.5 MiB: not the same quantity as the in-flight
  limit.

## Hypotheses (event model first; replica-0 forward phase of 113 tc runs, MAPE / bias %, "win" = the 7 window-bound runs)

Linux defaults assumed (Documentation/networking/ip-sysctl.rst and net/ipv4/tcp.c, master): tcp_wmem max 4 MiB
(min(4 MiB, memory share)), tcp_rmem default 128 KiB / max 6 MiB (older kernels; 32 MiB on current master),
tcp_adv_win_scale 1 (obsolete since 6.6: receive window = rcvbuf x measured payload / truesize ratio),
tcp_slow_start_after_idle 1, tcp_notsent_lowat unlimited, delayed ACK min 40 ms (TCP_DELACK_MIN), RTO min 200 ms,
CUBIC; netem's rate uses qdisc_pkt_len(skb) (sch_netem.c, verified), which for GSO packets counts the headers of every
segment (qdisc_pkt_len_init; recalled, not re-read): 1514 wire bytes per 1448-byte MSS segment (MTU 1500, timestamps).
The pod kernel version is not in any log.

| # | mechanism | event model change | all | PP4 | PP8 | win | verdict |
|---|---|---|---|---|---|---|---|
| ref | event b4.5 (W = SB = RB = 4.5 MiB / conn) | - | 6.2 / -1.9 | 5.2 / -3.6 | 4.5 / +2.2 | 9.7 / -9.7 | |
| 73 | **H1: in-flight limit = send buffer (tcp_wmem max 4 MiB) separate from the capacities** (SB = sndbuf + NCCL send FIFO 8 x 128 KiB = 5 MiB, RB unchanged 4.5) | W 4, SB 5, RB 4.5 | 5.7 / -1.9 | 5.0 / -3.5 | 3.0 / -0.8 | 3.3 / -3.3 | **supported** |
| 73b | H1 variants: W 4 / SB 4.5; W 3.5 / SB 4.5 (FIFO subtracted from b); W 4 / SB 5 / RB 5 | | 5.7; 6.3; 6.3 | 4.8; 5.2; 5.7 | 4.7; 5.7; 3.2 | -3.1; +7.5; -4.0 | W 3.5 over-corrects |
| 74 | H2: receive-window autotuning (tcp_rcv_space_adjust), restarted every phase from 128 KiB rcvbuf (upper bound: Linux never shrinks sk_rcvbuf, so in iterations >= 1 it is at its cap) | drs, rb0 64 KiB / conn | 5.2 / +0.7 | 4.0 / -1.0 | 6.0 / +5.5 | 5.6 / -4.5 | rejected: only as a per-phase reset, which Linux does not do; PP8 +5.5; T2 still -5.5 ... -6.2 |
| 74b | H2': receive window capped at 3 MiB (6 MiB rmem x adv_win_scale 1, pre-6.6 defaults) | RB 3 | 14.1 / +10.3 | 11.6 | 31.2 | +26.4 | rejected; the receive window per connection is >= ~4.5 MiB (kernel >= 6.6 ratio or larger rmem), so it is not the limit |
| 75 | H3: delayed ACK of the last segment of every message (upper bound: whole 128 KiB chunk held 40 ms) | delack 0.04 | 8.8 / +3.5 | 7.8 / +1.6 | 10.1 / +10.1 | 6.6 / -2.9 | rejected (Linux holds at most one odd MSS, and the bound already over-predicts) |
| 76 | H4: cwnd validation after app-limited periods (RFC 2861, tcp_cwnd_application_limited) | cwv | 6.2 / -1.9 | 5.2 | 4.5 | 9.6 / -9.6 | rejected: no effect (window-bound connections are rwnd / sndbuf-limited and cwnd never decays below the window in use; gaps < RTO) |
| 77 | H5: ACK bytes on the shared netem queue (45 ACKs x 66 B per 128 KiB) | ack_bytes 3000 | 6.2 / -1.9 | 5.2 | 4.5 | -9.7 | rejected: no effect; the ACK-path queue delay itself is already modelled (shared class) |
| 78 | **H6: netem rate counts wire bytes**: payload rate = 1448 / 1514 x tc rate | eff 0.9564 | 4.6 / +0.6 | 3.2 / -0.9 | 5.7 / +3.8 | 9.4 / -9.4 | **supported** (rate-bound phases), does not touch the window limit |
| 79 | **H1 + H6 (config `h16`)** | W 4, SB 5, RB 4.5, eff 0.9564 | **3.9 / +0.5** | **2.8 / -0.8** | **3.6 / +0.6** | **3.0 / -3.0** | **adopted for the event model** |
| 79b | h16 with RB 5 / 6 | | 4.3 / 5.3 | 3.4 / 4.3 | 3.1 / 6.1 | -3.7 / -5.1 | RB kept at v3.1's 4.5 (not re-chosen) |

- Iteration-level event LOTO (`r10_iter.py h16`): 3.1% (PP8 5.4, PP4 2.8, PP2 4.0), pairs 419, rho 0.937, regret
  0.14/1.99, PP8-excluded 5.4 (+4.9), date split 2.43 (PP8 4.7) 98/101; b4.5 (round 3): 3.7 (6.5, 3.4, 3.9), 420, 0.941,
  6.4, 3.44 99/101.

## Closed form v3.2 (`r10_v32.py`, `stepsim._pipe_v31` with inflight_mb / wire_eff)

v3.1 cycle forms with: B -> wire_eff x B on tc hops; window limit A 2d / wf and shared-queue backlog q_s with the
in-flight bytes wf = c(S) x inflight_mb; A > w send-side terms (A - sb) / B_0, (A - sb) / B_out with the sender
capacity sb = c(S) x (inflight_mb + 1 MiB FIFO); every other term keeps w = c(S) x sock_buf_mb (= RB). The A <= w cycle
forms with the receiver capacity only ("mix") match the event model better than with sb in the send-side terms ("split";
measured runs PP4 1.44 vs 1.55%), so "mix" was taken (choice against the event model, as in round 4).

Closed form vs event h16 per replica-phase, phase-time MAPE (bias): measured runs PP2 0.40 (-0.4), PP4 1.44 (-0.3),
PP8 1.59 (+0.4); big-N 218 placements 1.33 (-0.3); fresh 1000-1009 N32/N64 1.60, N8/N16 1.82; fresh 2000-2009
(out of derivation) N32/N64 1.48, N8/N16 1.77. v3.1 vs h16: 2.1 / 3.4 / 2.0 / 3.1 / 3.4 / 3.5 / 2.7 / 3.6.

## Candidates on the measured runs (r5_cand procedure; band = optimizer start W 4 / 8 / 12, dp_bw_eff 0.7, beta 0.5)

| # | candidate | LOTO MAPE (03 / 15 / PP8 / PP4 / PP2) | pairs (band) | rho (band) | regret | PP8-excluded (band) | date split MAPE, pairs (band) | verdict |
|---|---|---|---|---|---|---|---|---|
| ref | v3.1 rank0 | 4.2 (4.5 / 3.6 / 6.7 / 3.9 / 3.9) | 417 (416-420) | 0.947 (0.937-0.955) | 0.22/1.99 | 6.1 (5.7-6.2) | 3.64 (3.60-3.85), 99 (99-101) | |
| 80 | **v3.2 = H1 + H6, rank0** | **3.6 (4.2 / 2.7 / 5.4 / 3.4 / 3.8)** | **422 (422-423)** | 0.952 (0.952-0.961) | 0.22/1.99 | **4.9 (4.7-5.0), bias +4.5** | **2.67 (2.66-2.82), 100 (100-101)** | **adopted (new version)** |
| 80a | H1 only (wire_eff 1) | 3.8 (4.1 / 3.3 / 4.6 / 3.7 / 3.9) | 422 (421-422) | 0.961 (0.948-0.961) | 0.22/1.99 (0.10/1.38 one start) | 4.3 (+3.2) | 3.37, 100 | ranking gain is H1's |
| 80b | H6 only (inflight = sock_buf) | 4.0 (4.7 / 3.1 / 8.1 / 3.6 / 3.9) | 417 | 0.939 | 0.23/1.99 | 7.4 (+7.4) | 3.03, 101 | MAPE gain is mostly H6's; PP8 worse alone |
| 80c | v3.2 "split" | 3.5 (4.0 / 2.7 / 5.4 / 3.2 / 4.1) | 422 (422-423) | 0.955 (0.943-0.961) | 0.22/1.99 | 4.9 | 2.63, 100 | same within noise; mix kept (event check) |
| 80d | v3.2 phase targets | 3.1 (3.5 / 2.5 / 5.2 / 2.8 / 3.1) | 423 | 0.961 | 0.22/1.99 | 4.8 (+4.4) | 2.50, 101 | v3.1 phase: 3.8, 420, 0.951, 6.0, 3.48 |
| 81 | sensitivity inflight_mb 3.5 / 3.75 / 4.25 / 4.5 (sb = inflight + 1) | 3.6 / 3.5 / 3.6 / 3.6 (PP8 7.6 / 6.4 / 4.5 / 3.8) | 422 / 423 / 418 / 416 | 0.955 / 0.964 / 0.954 / 0.948 | 0.22/1.99 | 6.9 / 5.8 / 4.2 / 3.4 | 3.05 / 2.81 / 2.53 / 2.40 | ranking plateau 3.5-4.0 MiB; the derived 4.0 (= tcp_wmem max; payload cannot exceed it) is its upper edge |
| 81b | sensitivity sock_buf (RB) 4 / 5; wire_eff 0.94 / 0.97 | 4.0 / 3.4; 3.6 / 3.6 | 415 / 423; 422 / 423 | 0.930 / 0.964; 0.956 / 0.964 | | 6.8 / 3.8; 5.3 / 4.7 | 3.12 / 2.41; 2.46 / 2.88 | RB 5 looks better but is not re-chosen (round 3 choice stands) |

- Per group (LOTO pairs v3.1 -> v3.2): T2 39 -> 40/41, T3 14 -> 15/15, T5 37 -> 40/44, homo 13 -> 14/14,
  c2s323/pp8 6 -> 5/6, all others equal. MAPE: T3 2.8 -> 0.9, s101 3.6 -> 1.4, s102 3.5 -> 1.9, c2s323/pp4 2.9 -> 0.8,
  T2 4.7 -> 3.3, T4 1.1 -> 2.2 (worse), c2s323/pp8 8.6 -> 7.3.
- Residual cases (LOTO): T2_dplocal -9.9 -> -4.3, T2_identity -4.1 -> -0.2, T2_rnd0 -5.0 -> -0.5, homo_d100 -7.9 -> -5.1,
  p8d1_T1_identity +14.7 -> +11.7, p8d1_T1_rev +4.0 -> +1.2.
- Ranking vs the event model (iteration, same compute and DP / opt; tau mean / top-1 / regret mean, max %):

  | set | v3.1 vs event b4.5 | **v3.2 vs event h16** | v3.1 vs event h16 | v3.2 vs event b4.5 |
  |---|---|---|---|---|
  | 218 big-N placements | 0.893 / 9/12 / 0.08, 0.46 | **0.891 / 8/12 / 0.12, 0.83** | 0.837 / 5/12 / 0.67, 3.51 | 0.849 / 6/12 / 1.03, 3.22 |
  | fresh 1000-1009 N32/N64 | 0.963 / 20/20 / 0 | 0.957 / 20/20 / 0 | 0.957 / 20/20 / 0 | 0.963 / 20/20 |
  | fresh 1000-1009 N8/N16 | 0.977 / 20/20 / 0 | 0.954 / 19/20 / 0.00, 0.06 | 0.950 / 19/20 / 0.06 | 0.981 / 20/20 |
  | fresh 2000-2009 N32/N64 (out of derivation) | 0.931 / 18/20 / 0.10, 1.37 | 0.936 / 18/20 / 0.10, 1.36 | 0.922 / 17/20 / 0.22, 2.26 | 0.943 / 19/20 |
  | fresh 2000-2009 N8/N16 | 0.990 / 20/20 / 0 | 0.958 / 18/20 / 0.00, 0.02 | 0.957 / 17/20 / 0.06, 1.10 | 0.989 / 19/20 |

  The two mechanisms change big-N rankings (v3.1 vs h16 regret max 3.5% on the 218 set). v3.2 tracks h16 at N32/N64 as
  well as v3.1 tracked b4.5; at N8/N16 (PP4) both closed forms agree less with h16 (tau 0.95-0.96, regret <= 0.06% for
  v3.2) than v3.1 with b4.5 (0.98-0.99): with W < SB the PP4 cycles of the event model differ slightly from the round-4
  forms. Not pursued further (regrets are near-ties).
- Old theta files bit-identical (`r10_verify.py`: 7 files, 530 specs, v3.1 files also with p2p_channels 1/2/3, all four
  predict_breakdown values, 0 differ); stepsim v3.2 = r10_cand v3.2 exactly on the tc runs; v3.2 does not scale the
  no-tc 10 Gbit link (no netem there). `sim/loto_versions.json`: old rows identical. Speed: same as v3.1 (0.588 vs
  0.583 ms per N64 call on a loaded machine).
- compare_versions (after the decision): v3.2 LOTO 3.6% / 422 / 0.952 / 0.22, 1.99; v3.2 phase 3.1% / 423 / 0.961.
  Holdout (spent, printed only): v3.2 MAPE 2.1%, ratio |err| 1.6%, sign 10/10, geomean 1.141 (measured 1.139);
  v3.1 3.6 / 1.8 / 10/10 / 1.146.

## PP2 (target 2): why v3.1 is 0.3-2 points worse than v3 on PP2 x DP4

- Per run LOTO error (v3 / v3.1 / v3.2): c2s305 best +4.9 / +6.9 / +6.7, bestrev +4.4 / +6.4 / +6.1, median +3.2 / +5.3
  / +5.2, worst -3.9 / -1.0 / +0.3; c2s323 best +4.9 / +6.2 / +5.7, bestrev +4.0 / +5.2 / +4.6, median -1.5 / +0.6 / +1.5,
  worst -1.7 / +0.6 / +1.7; T1 dplocal +0.1 / +0.8 / +1.2, identity +7.7 / +6.0 / +5.3.
- The 2-stage cycle forms are the right special case: with one hop there is no middle stage; P = max(c_s, xw) (+ the
  first / last-stage forms when A > w). The closed form equals the event model on every PP2 replica-phase within 0.4%
  (round 4: 0.41%; h16: 0.40%), so the PP2 difference to v3 is not a closed-form error.
- The difference is the slow-start fill (fill_k x d = 14 d per phase, 0.4-1.0 s on the 29-69 ms hops), which v3 does not
  have ((M + S - 1) P). Diagnostic (not adopted): no fill for S = 2 only -> PP2 LOTO 3.9 -> 3.6 (v3.1) and 3.8 -> 3.0
  (v3.2), per-run errors back to v3's level. In the event model the fill is real here because both PP2 stages have the
  same compute (f_emb / b_emb on both ends), so the receiving stage has no slack to absorb the late first message.
- The measured PP2 phases do not show it: compute-bound PP2 backward phases in tc runs are as fast as or faster than in
  the no-tc PP2 run (rank-0 bwd c2s305_best 9.17 s vs notc 9.71 s; model +0.55 s), and the measured PP2 forward periods are
  below the modelled 12-layer compute (c2s323_best 42.5 vs 68.6 ms). So the 12-layer stage compute (fitted mostly on
  6-layer PP4 stages) and the first / last-stage compute split are off for PP2; with real per-stage compute the receiving
  stage may have slack and hide the fill. Mechanism not identified -> no PP2-specific change. Data that settles it:
  per-stage compute of a PP2 notc run (tidy traces: comp durations per stage) and recv-end of micro-batch 0 vs stage-1
  compute start in a PP2 tc run.
- The PP2 window-bound forward phases (c2s305 best / bestrev, +19% over v3.1's window limit) are H1 (in-flight 3.8 MiB
  per connection); v3.2 moves those phases but the iteration error of these runs is dominated by the over-predicted
  12-layer compute and DP / optimizer phase.

## Decision (#82)

v3.2 is adopted as a new model version, selected by a 15-entry theta (`sim/theta_v32.json`, rank0 targets;
`sim/theta_v32_phase.json`). Reasons: two mechanisms derived from Linux / netem defaults with no fitted parameter
(inflight_mb = tcp_wmem max, wire_eff = MSS / wire bytes), each confirmed in the event model first; against v3.1, LOTO
MAPE (4.2 -> 3.6 at every start), pairs (416-420 -> 422-423, bands do not overlap), PP8-excluded (5.7-6.2 -> 4.7-5.0) and
date split (3.60-3.85 -> 2.66-2.82) improve beyond the noise bands; rho and regret are equal within noise; big-N
agreement with its event model equals v3.1's with the round-3 event model (N32/N64). `sim/theta.json` (v3.1) stays the
default for now: switching the default changes every cached score, so the effect on the scores is measured with
separate caches first (`output/sim_v32/`, below).

## Registry (#73-#82)

| # | idea | result | verdict |
|---|---|---|---|
| 73 | H1 in-flight limit = tcp_wmem max (4 MiB / conn), capacity = sndbuf + NCCL FIFO | event Tf win-bound -9.7 -> -3.3%, PP8 4.5 -> 3.0 | adopted (v3.2) |
| 74 | H2 receive autotuning per phase / rwnd 3 MiB | needs a per-phase reset Linux does not do; rwnd 3 MiB +26% | rejected |
| 75 | H3 delayed ACK at message ends | upper bound over-predicts everything | rejected |
| 76 | H4 RFC 2861 cwnd validation | no effect | rejected |
| 77 | H5 ACK bytes / ACK path through shared netem queue | no effect beyond the existing shared-queue term | rejected |
| 78 | H6 netem counts header bytes (1448 / 1514) | rate-bound bias -3.6 -> -0.9 (PP4), event Tf 6.2 -> 4.6% | adopted (v3.2) |
| 79 | event model config h16 = 73 + 78 | Tf 6.2 -> 3.9%, iteration LOTO 3.7 -> 3.1% | new offline reference |
| 80 | v3.2 closed form | LOTO 3.6, pairs 422-423, PP8-excl 4.9, date 2.67; big-N vs h16 0.891 | adopted as version |
| 81 | inflight / RB / eff sensitivity | inflight plateau 3.5-4.0 for pairs; RB 5 better but not re-chosen | recorded |
| 82b | scores under v3.2 (`output/sim_v32/` caches, `r10_scores/`) | agent_cc 1.207 / 1.212 (vs ga_sim 0.985 / 0.940), EvoX 1.207 / 1.209 (0.985 / 0.938), adaevolve 1.244 / 1.308 (1.016 / 1.014); v3.1 caches hash-checked unchanged | order unchanged |
| 82 | PP2 vs v3 | slow-start fill 14 d in compute-bound PP2 phases; measured PP2 phases do not show it; compute model for 12-layer stages off | diagnosed, not changed |
