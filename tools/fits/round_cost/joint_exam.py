"""The speculation price's exam against stand sweeps (#1471): what a round costs at one request
and at C requests decoded together, measured on the stands, beside what the plan prices.

    python joint_exam.py --build LXDIR LOGDIR [LOGDIR ...]   # fixtures from the sweeps and logs
    python joint_exam.py                                     # the exam from the fixtures

--build reads each sweep of SWEEPS (an lx.sh run: short_chat_20req at C = 1..8 streams, every
configuration twice, forward and reversed; LXDIR/<lx>) and the server logs grabbed while it ran
(LOGDIR/<prefix>NN_<config>.log, one per configuration run), and writes
tests/fixtures/spec_load/lx_<host>_<model>.json: the aggregate tok/s of each configuration and C,
and from the logs each run's first block (C = 1, the 16-token warm-ups split them) as tokens a
round E = (accepted + rounds) / rounds and decode tok/s a request (token-weighted).

It also writes tests/fixtures/spec_load/load_<host>_<model>.json from LOAD_SWEEPS: sweeps of the
automatic choice (`auto`, with the load table its server logged) beside forced configurations at
C streams, the cells a price change must not make slower than the table the sweep's build ran.
A LOAD_SWEEPS entry whose file ends in "/" is a served oracle instead (ab1511.sh: the default start
twice, first and last, around forced configurations, 12 prompts x 256 tokens at C = 1, 2, 4, 8; a
directory of ab.out, req_NN<label>.txt and the first default server's log srv_01def.log): its
default arms are `auto`, the table they ran the one their server built graphs for ("graphs depth D
batches A-B, ...": what it served, which may be a measured class table over the priced one the
log's "load bounds" names), and the build is the entry's sixth field.

    python joint_exam.py --build-load LXDIR                  # only the load fixtures

Without --build it reads those fixtures and writes tests/fixtures/spec_load/joint_exam.json, the
measured side of tests/test_spec_joint_exam.cpp:
  - per configuration the one-request gain g1 (its rate over plain decode's at C = 1) and, where
    the logs hold it, R_1 = E x plain decode's tok/s a request / the configuration's (a round's
    seconds in plain decode steps);
  - per C >= 2 the joint verify's R_1 / R_C = (g_C / g_1): the gain at C streams over the gain at
    one;
  - per C the rate a stream decodes at with exactly C streams (the depth pick's regret).
The tail of fewer streams: C workers share 20 requests, so the last requests run on fewer streams
(C3: 7, 7, 6; C8: 3, 3, 3, 3, 2, 2, 2, 2). The aggregate over-states a step's price at C3/C6/C8
(RTX 3060 plain C8: 1.50 one-request steps from the aggregate, 1.29 at eight streams). The rate at
exactly C streams r_C is solved from 20 / A_C = sum over the rounds of requests of 1 / r(streams
in that round), the requests of equal length (512 tokens), the rounds of fewer streams at the
smaller C's rates (true_rates).
No GPU; the exam's numbers come from this script only, never typed by hand.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = ROOT / "tests" / "fixtures" / "spec_load"
REQUESTS = 20  # short_chat_20req

Q9 = {"repo": "unsloth/Qwen3.5-9B-MTP-GGUF", "commit": "9716a636ee4bddc3fed678220b7a33dd2a4160ae",
      "quant": "Q4_K_M", "engine": "qwen3_5", "kinds": ["mtp"]}
# The stand's revision of unsloth/Qwen4-35B-A3B-GGUF: refs/main 252c8a4e ("Fix script" over
# 400b9113: the weights unchanged), UD-IQ1_S's two parts by their LFS digests (the hub's listing).
Q4 = {"repo": "unsloth/Qwen4-35B-A3B-GGUF", "commit": "252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c",
      "quant": "UD-IQ1_S", "engine": "qwen4", "kinds": ["mtp"],
      "weights": "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4,"
                 "4356054864a5999aabbf931e13198f0c05bc3e9a65f95ab625caa412a2ce25ee"}
Q4X = {"repo": "unsloth/Qwen4-35B-A3B-GGUF", "commit": "400b9113d44de8dfb8541a690aebbeaf8f597d3b",
       "quant": "UD-IQ3_XXS", "engine": "qwen4", "kinds": ["mtp"],
       "weights": "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4,"
                  "baf836c679dd4613b4a91948a70e9aa7ca7ce4f5195083f9e46b60b6c0cd9f30"}
# Qwen3.5-9B Q4_K_M with z-lab's DFlash drafter (the registry's pairs of its revision).
Q9D = {"repo": "unsloth/Qwen3.5-9B-GGUF", "commit": "3885219b6810b007914f3a7950a8d1b469d598a5",
       "quant": "Q4_K_M", "engine": "qwen3_5", "kinds": ["dflash"]}
# Qwen3.5-9B-MTP Q4_K_M as the default start serves it: its MTP and the DFlash drafter beside it.
Q9W = dict(Q9, kinds=["mtp", "dflash"])
# gemma-4 12B-it Q4_K_M with Google's assistant drafter (the registry's pairs of its revision).
G12 = {"repo": "unsloth/gemma-4-12b-it-GGUF", "commit": "fc034cfff751157913579611efad8462ac1be606",
       "quant": "Q4_K_M", "engine": "gemma4", "kinds": ["gemma4_assistant"]}
# gemma-4 26B-A4B-it UD-IQ4_NL (the MoE gemma) with Google's assistant drafter (the registry's pair).
G26 = {"repo": "unsloth/gemma-4-26B-A4B-it-GGUF", "commit": "c099eb48e663fd284577b04978a94ffccb261841",
       "quant": "UD-IQ4_NL", "engine": "gemma4", "kinds": ["gemma4_assistant"]}
# Registry siblings (their quantization not in the registry; the weights by their LFS digests):
# Qwen3.8-27B UD-Q4_K_XL (MTP and z-lab's DFlash2), Qwen3.6-35B-A3B UD-Q4_K_M (z-lab's DFlash),
# gemma-4 31B-it UD-Q4_K_XL (Google's assistant).
Q27 = {"repo": "unsloth/Qwen3.8-27B-GGUF", "commit": "4ca720788d1e01f1bff70c033e0d0028fd02e502",
       "quant": "UD-Q4_K_XL", "engine": "qwen3_5", "kinds": ["mtp", "dflash2"],
       "weights": "3f227079003add2511437e5b1e94812e363385225bf6a9b47b0054a72bc8b01e"}
Q35 = {"repo": "unsloth/Qwen3.6-35B-A3B-GGUF", "commit": "a483e9e6cbd595906af30beda3187c2663a1118c",
       "quant": "UD-Q4_K_M", "engine": "qwen3_5", "kinds": ["dflash"],
       "weights": "ac0e2c1189e055faa36eff361580e79c5bd6f8e76bffb4ce547f167d53e31a61"}
G31 = {"repo": "unsloth/gemma-4-31B-it-GGUF", "commit": "c1ac76e99d5513b141e8adde7288b85c3f9c32ec",
       "quant": "UD-Q4_K_XL", "engine": "gemma4", "kinds": ["gemma4_assistant"],
       "weights": "9e92cb6236044c6a9870af406029c74a76e0571c157a6f95df724dcc8c7a1575"}
G31Q3 = dict(G31, quant="UD-Q3_K_XL",
             weights="73f1de2bde15da19362e5760febc01cd31e4e72f5c29561b7ead63ee2a28c716")
# (host, its board's PCI product id, model, model's name in the fixture, lx file, log prefix)
SWEEPS = [
    ("l5090", "0x2B85", Q9, "q9b", "pr1471_l5090.txt", "l5090_"),
    ("l5070", "0x2C05", Q9, "q9b", "pr1471_l5070.txt", "l5070_"),
    ("l3090", "0x2204", Q9, "q9b", "pr1471_l3090.txt", "l3090_"),
    ("l3060", "0x2504", Q9, "q9b", "pr1471_l3060.txt", "l3060_"),
    ("l4070", "0x2782", Q9, "q9b", "pr1471_l4070.txt", "l4070_"),
    ("l4070s", "0x2705", Q9, "q9b", "pr1471_l4070s.txt", "l4070s_"),
    ("l2080", "0x1E07", Q9, "q9b", "pr1471_l2080.txt", "l2080_lx_pr1471_"),
    ("l4070", "0x2782", Q4, "q4iq1", "pr1471q4_l4070.txt", "l4070_lx_pr1471q4_"),
    # Step 2 of #1471, the joint verify past 8 rows (DECISIONS 119): the RC's DFlash sweeps (dflash:3,
    # 5, 7 at C 1-4, 6, 8) and the branch sweeps of 08.12 (C 1, 2, 4, 8, or 1-4, 6, 8): the RTX 5090's
    # and 5070 Ti's MTP (mtp:2, 3 and 5), the RTX 3090's and 4070 Ti SUPER's DFlash (dflash:3 and 7;
    # the SUPER's dflash:1 too). No logs: the rates alone (the DFlash logs count drafts otherwise than
    # k a round, so no E and no R_1 from them).
    ("l5090", "0x2B85", Q9, "q9b_f1", "f1q9mtp_l5090.f1", None),
    ("l5070", "0x2C05", Q9, "q9b_f1", "f1q9mtp_l5070.f1", None),
    ("l5090", "0x2B85", Q9D, "q9d", "pr1471d_l5090.txt", None),
    ("l5070", "0x2C05", Q9D, "q9d", "pr1471d_l5070.txt", None),
    ("l3090", "0x2204", Q9D, "q9d", "pr1471d_l3090.txt", None),
    ("l3090", "0x2204", Q9D, "q9d_f1", "f1q9d_l3090.f1", None),
    ("l4090", "0x2684", Q9D, "q9d", "pr1471d_l4090.txt", None),
    ("l4070s", "0x2705", Q9D, "q9d", "pr1471d_l4070s.txt", None),
    ("l4070s", "0x2705", Q9D, "q9d_f1", "f1q9_l4070s.f1", None),
]
# The automatic choice's cells (host, board, model, name, lx file): what `auto` ran at each C, its
# load table, and the forced configurations beside it.
#   l2080 q9dflash16k: RTX 2080 Ti, 16K, branch E1 auto dflash:7 at C8 348 tok/s, dflash:3 422, plain 407;
#   l2080 q9mtp:       RTX 2080 Ti, 32K, branch E1 auto mtp:3+head at C8 581, mtp:3 627;
#   l2080 q9mtp_rc:    the same on the RC (the #1471 sweep: every depth 2..5 forced);
#   lgv100 q9dflash:   Quadro GV100, 32K, RC auto dflash:7 at C8 307, plain 359;
#   l4070 q4iq1c16:    RTX 4070 Ti, Qwen4 UD-IQ1_S 16K, branch E1 auto at C4 421, mtp:3 556;
#   l2080 q9dflash16k_f1: RTX 2080 Ti, 16K, the 08.12 branch sweep (C 2, 4, 8; plain, dflash:3 and 7).
#   l3060 q9w_o1523:   RTX 3060, 8 x 8192, the default start with drafters (dflash:7+head on the
#                      class's measured table 2:7,4:5,6:3,9:0) beside mtp:4+head, dflash:7+head,
#                      dflash:3+head and plain (#1523, #1511): dflash:3+head +6.7 % at C2, +11.1 % at C4;
#   l5090 q9w_o1523:   RTX 5090, the same arms (default mtp:5+head on 2:2,9:0);
#   l2080 q9w_o1523:   RTX 2080 Ti, the same arms (default dflash:7+head on 2:3,9:0): plain 558 at C8
#                      against the default's 471;
#   l2080 q9w_o2080d:  the same start at C4/C8 beside plain, mtp:1/2+head and dflash:1/2+head:
#                      mtp:1+head 438.5 / 610.1 against the default's 354.8 / 475.4;
#   l4070s q9w_o1523:  RTX 4070 Ti SUPER, the o1523 arms (default MTP on the priced 2:3,9:0);
#   l3090 q9w_x:       RTX 3090 (default dflash:7+head on the Ampere median 2:7,4:5,6:3,9:0) beside
#                      mtp:3/4+head, dflash:3/7+head, plain: mtp:3+head 458.5 / 667.8 / 1024.9 at
#                      C2 / C4 / C8 against the default's 374.4 / 555.1 / 842.9.
LOAD_SWEEPS = [
    ("l2080", "0x1E07", Q9D, "q9dflash16k", "e1q9c16k_l2080.e1"),
    ("l2080", "0x1E07", Q9, "q9mtp", "e1turrc_l2080.e1"),
    ("l2080", "0x1E07", Q9, "q9mtp_rc", "pr1471_l2080.txt"),
    ("lgv100", "0x1DBA", Q9D, "q9dflash", "pr1471d_lgv100.txt"),
    ("l4070", "0x2782", Q4, "q4iq1c16", "e1q4c16_l4070.e1"),
    ("l2080", "0x1E07", Q9D, "q9dflash16k_f1", "f1q9c16k_l2080.f1"),
    ("l3060", "0x2504", Q9W, "q9w_o1523", "o1523_l3060/", "d6b9cc899"),
    ("l5090", "0x2B85", Q9W, "q9w_o1523", "o1523_l5090/", "d6b9cc899"),
    ("l2080", "0x1E07", Q9W, "q9w_o1523", "o1523_l2080/", "d6b9cc899"),
    ("l2080", "0x1E07", Q9W, "q9w_o2080d", "o2080d_l2080/", "d6b9cc899"),
    ("l4070s", "0x2705", Q9W, "q9w_o1523", "o1523_l4070s/", "d6b9cc899"),
    ("l3090", "0x2204", Q9W, "q9w_x", "q9x3090_l3090/", "d6b9cc899"),
    ("l4070", "0x2782", Q9W, "q9w_x", "q9x4070_l4070/", "d6b9cc899"),
    ("l5070", "0x2C05", Q9W, "q9w_x", "q9x5070_l5070/", "97cedbd65"),
    ("l4090", "0x2684", Q9W, "q9w_x", "q9x4090_l4090/", "d6b9cc899"),
    # Each MTP depth forced at C 3 and 4 (#1526: the depth-1 cells the sweeps above never forced).
    ("l5090", "0x2B85", Q9, "q9mtp_k1526", "k1526_l5090/", "1b326e7d1"),
    ("l5070", "0x2C05", Q9, "q9mtp_k1526", "k1526_l5070/", "1b326e7d1"),
    ("l4070", "0x2782", Q9, "q9mtp_k1526", "k1526_l4070/", "1b326e7d1"),
    ("l3060", "0x2504", Q9, "q9mtp_k1526", "k1526_l3060/", "1b326e7d1"),
    ("l3090", "0x2204", Q9, "q9mtp_k1526", "k1526_l3090/", "1b326e7d1"),
    ("l4090", "0x2684", Q9, "q9mtp_k1526", "k1526_l4090/", "1b326e7d1"),
    ("l4070s", "0x2705", Q9, "q9mtp_k1526", "k1526_l4070s/", "1b326e7d1"),
    ("l2080", "0x1E07", Q9, "q9mtp_k1526", "k1526_l2080/", "1b326e7d1"),
    # Each MTP depth 2..5 forced at C 5-8 (the deep cells; the pr1471 sweeps are an older engine's).
    ("l5070", "0x2C05", Q9, "q9mtp_k1526b", "k1526b_l5070/", "1b326e7d1"),
    ("l4090", "0x2684", Q9, "q9mtp_k1526b", "k1526b_l4090/", "1b326e7d1"),
    ("l4070", "0x2782", Q9, "q9mtp_k1526b", "k1526b_l4070/", "1b326e7d1"),
    ("l3090", "0x2204", Q9, "q9mtp_k1526b", "k1526b_l3090/", "1b326e7d1"),
    ("l4070s", "0x2705", Q9, "q9mtp_k1526b", "k1526b_l4070s/", "1b326e7d1"),
    ("l2080", "0x1E07", Q9, "q9mtp_k1526b", "k1526b_l2080/", "1b326e7d1"),
    ("l3060", "0x2504", Q9, "q9mtp_k1526b", "k1526b_l3060/", "1b326e7d1"),
    ("l5090", "0x2B85", Q9, "q9mtp_k1526b", "k1526b_l5090/", "1b326e7d1"),
    # The RTX 2080 Ti at C 4, 6, 8: plain, mtp:1/2+head, dflash:1+head (mtp:1+head the fastest).
    ("l2080", "0x1E07", Q9, "q9mtp_k1526c", "k1526c_l2080/", "1b326e7d1"),
    # gemma-4 12B: each assistant depth 1..5 forced at C 3-8, and 3..7 at C 1-2 (10.12).
    ("l5090", "0x2B85", G12, "g12_kg", "kg_l5090/", "1b326e7d1"),
    ("l5070", "0x2C05", G12, "g12_kg", "kg_l5070/", "1b326e7d1"),
    ("l4090", "0x2684", G12, "g12_kg", "kg_l4090/", "1b326e7d1"),
    ("l4070s", "0x2705", G12, "g12_kg", "kg_l4070s/", "1b326e7d1"),
    ("l4070", "0x2782", G12, "g12_kg", "kg_l4070/", "1b326e7d1"),
    ("l3090", "0x2204", G12, "g12_kg", "kg_l3090/", "1b326e7d1"),
    ("l3060", "0x2504", G12, "g12_kg", "kg_l3060/", "1b326e7d1"),
    ("l2080", "0x1E07", G12, "g12_kg", "kg_l2080/", "1b326e7d1"),
    ("l5090", "0x2B85", G12, "g12_kj", "kj_l5090/", "1b326e7d1"),
    ("l5070", "0x2C05", G12, "g12_kj", "kj_l5070/", "1b326e7d1"),
    ("l4090", "0x2684", G12, "g12_kj", "kj_l4090/", "1b326e7d1"),
    ("l4070s", "0x2705", G12, "g12_kj", "kj_l4070s/", "1b326e7d1"),
    ("l4070", "0x2782", G12, "g12_kj", "kj_l4070/", "1b326e7d1"),
    ("l3090", "0x2204", G12, "g12_kj", "kj_l3090/", "1b326e7d1"),
    ("l2080", "0x1E07", G12, "g12_kj", "kj_l2080/", "1b326e7d1"),
    # Qwen3.5-9B + DFlash: the window 3/5/7 forced at C 2-8 and 3/5/7/9 with the head at C 1-2.
    ("l5090", "0x2B85", Q9D, "q9d_kd", "kd_l5090/", "1b326e7d1"),
    ("l5070", "0x2C05", Q9D, "q9d_kd", "kd_l5070/", "1b326e7d1"),
    ("l4090", "0x2684", Q9D, "q9d_kd", "kd_l4090/", "1b326e7d1"),
    ("l5090", "0x2B85", Q9D, "q9d_kf", "kf_l5090/", "1b326e7d1"),
    ("l5070", "0x2C05", Q9D, "q9d_kf", "kf_l5070/", "1b326e7d1"),
    ("l4090", "0x2684", Q9D, "q9d_kf", "kf_l4090/", "1b326e7d1"),
    ("l4070s", "0x2705", Q9D, "q9d_kf", "kf_l4070s/", "1b326e7d1"),
    ("l4070", "0x2782", Q9D, "q9d_kf", "kf_l4070/", "1b326e7d1"),
    ("l3090", "0x2204", Q9D, "q9d_kf", "kf_l3090/", "1b326e7d1"),
    ("l3060", "0x2504", Q9D, "q9d_kf", "kf_l3060/", "1b326e7d1"),
    ("l2080", "0x1E07", Q9D, "q9d_kf", "kf_l2080/", "1b326e7d1"),
    # Qwen3.5-9B + DFlash: depths 2-5 at C 4-8 (GA102) and windows 3/5/7 at C 3-8 (AD104), with the head.
    ("l3090", "0x2204", Q9D, "q9d_kd2", "kd2_l3090/", "1b326e7d1"),
    ("l4070", "0x2782", Q9D, "q9d_kd2", "kd2_l4070/", "1b326e7d1"),
    # Qwen3.5-9B-MTP, the drafter pick at C 1-2: plain, mtp:3/4+head, dflash:7+head (#1523).
    ("l5090", "0x2B85", Q9W, "q9w_ke", "ke_l5090/", "1b326e7d1"),
    ("l5070", "0x2C05", Q9W, "q9w_ke", "ke_l5070/", "1b326e7d1"),
    ("l4090", "0x2684", Q9W, "q9w_ke", "ke_l4090/", "1b326e7d1"),
    ("l4070s", "0x2705", Q9W, "q9w_ke", "ke_l4070s/", "1b326e7d1"),
    ("l4070", "0x2782", Q9W, "q9w_ke", "ke_l4070/", "1b326e7d1"),
    ("l3090", "0x2204", Q9W, "q9w_ke", "ke_l3090/", "1b326e7d1"),
    ("l3060", "0x2504", Q9W, "q9w_ke", "ke_l3060/", "1b326e7d1"),
    ("l2080", "0x1E07", Q9W, "q9w_ke", "ke_l2080/", "1b326e7d1"),
    # gemma-4 26B-A4B: assistant depths 2-5 at C 1, 2, 4, 8 (GB203) and 1-4, 8 (AD103).
    ("l5070", "0x2C05", G26, "g26_kg", "kg26_l5070/", "1b326e7d1"),
    ("l4070s", "0x2705", G26, "g26_kg", "kg26_l4070s/", "1b326e7d1"),
    # gemma-4 12B on AD104 at C2: depths 1-5 forced (the 8-row tile step, #1537).
    ("l4070", "0x2782", G12, "g12_k12c2", "k12c2_l4070/", "1b326e7d1"),
    # Qwen3.5-9B-MTP on TU102 at C4/C6/C8: plain, mtp:1/2+head, dflash:1+head (o2080d's cell).
    ("l2080", "0x1E07", Q9W, "q9w_ks", "ks_l2080/", "1b326e7d1"),
    # GV100: the 9B + DFlash's windows at C1-C8 and C3-C5, the 9B-MTP's depths at C2/C4/C8 (#1527).
    ("lgv100", "0x1DBA", Q9D, "q9d_kv", "kv_lgv100/", "3bdfe7749"),
    ("lgv100", "0x1DBA", Q9D, "q9d_kve", "kve_lgv100/", "3bdfe7749"),
    ("lgv100", "0x1DBA", Q9W, "q9w_kvm", "kvm_lgv100/", "3bdfe7749"),
    # Qwen3.8-27B: DFlash2 windows beside the default MTP at C1/C2/C4 (#1523, E2).
    ("l5090", "0x2B85", Q27, "q27_kdr", "kdr_l5090/", "1b326e7d1"),
    ("l4090", "0x2684", Q27, "q27_kdr", "kdr_l4090/", "1b326e7d1"),
    ("l3090", "0x2204", Q27, "q27_kdr", "kdr_l3090/", "1b326e7d1"),
    ("lgv100", "0x1DBA", Q27, "q27_kdr", "kdr_lgv100/", "3bdfe7749"),
    # Qwen3.6-35B-A3B MoE: DFlash windows 2/3/5/7 with the head at C1/C2/C4/C8.
    ("l5090", "0x2B85", Q35, "q35_km", "km35c_l5090/", "1b326e7d1"),
    # gemma-4 31B: assistant depths 2-5 at C1/C2/C4/C8.
    ("l5090", "0x2B85", G31, "g31_kg", "kg31_l5090/", "1b326e7d1"),
    # The release candidate's rows (master dc86dd1f7, 10.12 morning): depths forced beside its
    # default start, the build each sweep served named.
    ("l5070", "0x2C05", Q9W, "q9w_rc34", "k43_l5070/", "dc86dd1f7"),
    ("l5070", "0x2C05", Q9W, "q9w_rc12", "k12_l5070/", "dc86dd1f7"),
    ("l5070", "0x2C05", Q9W, "q9w_rc58", "k58_l5070/", "dc86dd1f7"),
    ("l5090", "0x2B85", Q9W, "q9w_rc58", "k58_l5090/", "dc86dd1f7"),
    ("l5090", "0x2B85", Q9W, "q9w_rc24", "k24_l5090/", "dc86dd1f7"),
    ("l4070s", "0x2705", Q9W, "q9w_rc38", "k38_l4070s/", "dc86dd1f7"),
    ("lgv100", "0x1DBA", Q9W, "q9w_rc", "kv9_lgv100/", "dc86dd1f7"),
    ("l5090", "0x2B85", G12, "g12_rc36", "k12g_l5090/", "dc86dd1f7"),
    ("l4070s", "0x2705", G12, "g12_rc36", "k12g_l4070s/", "dc86dd1f7"),
    ("l4070s", "0x2705", G26, "g26_rc56", "k26c5_l4070s/", "dc86dd1f7"),
    ("l5090", "0x2B85", Q27, "q27_rc", "k27e_l5090/", "dc86dd1f7"),
    # Qwen4-35B-A3B UD-IQ3_XXS (master c0cdeb576, 15.12, #1561): its default start (the facts-priced
    # load table) beside mtp:1..4 at C1/C2/C4/C8 on three cards, and the counts where the priced
    # depth rises again (C3 on the 3090, C6 on the 4090 and 5090) beside mtp:2 and mtp:3, and the 3090's
    # C3/C5/C6/C7 beside mtp:1..3.
    # gemma-4 31B UD-Q3_K_XL on the 3090 (master c0cdeb576, 15.12): its default start beside
    # the assistant's depths 2-5 at C1/C2/C4/C8.
    ("l3090", "0x2204", G31Q3, "g31q3_rc", "og31_3090/", "c0cdeb576"),
    ("l3090", "0x2204", Q4X, "q4x_rc", "oq4_3090/", "c0cdeb576"),
    ("l3090", "0x2204", Q4X, "q4x_rc3", "oq4c3_3090/", "c0cdeb576"),
    ("l3090", "0x2204", Q4X, "q4x_rc57", "oq4c57_3090/", "c0cdeb576"),
    ("l4090", "0x2684", Q4X, "q4x_rc", "oq4_l4090/", "c0cdeb576"),
    ("l4090", "0x2684", Q4X, "q4x_rc6", "oq4c6_l4090/", "c0cdeb576"),
    ("l5090", "0x2B85", Q4X, "q4x_rc", "oq4_l5090/", "c0cdeb576"),
    ("l5090", "0x2B85", Q4X, "q4x_rc6", "oq4c6_l5090/", "c0cdeb576"),
]
LOG_DONE = re.compile(r"req#(\d+) done .*?\| output (\d+) .*?\| decode ([\d.]+)(k?) tok/s")


def parse_lx(path):
    """lx.out: {config: {C: [tok/s of each pass]}}, the build's SHA from its header, and whether its
    forced configurations drafted with the proposal head (the header's "head 0/1"; None where the
    header does not say: the sweeps before 08.12, MTP with it and DFlash without)."""
    out, cfg, sha, head = {}, None, "", None
    for line in open(path, encoding="utf-8", errors="replace"):
        if line.startswith("# lx "):
            m = re.search(r"build_\w+?_([0-9a-f]{7,})_", line)
            sha = m.group(1) if m else ""
            m = re.search(r" head ([01]) ", line)
            head = bool(int(m.group(1))) if m else None
        m = re.match(r"== (\S+) ", line)
        if m:
            cfg = m.group(1)
            continue
        m = re.match(r"\s+C (\d+) ([\d.]+) ", line)
        if m and cfg:
            out.setdefault(cfg, {}).setdefault(m.group(1), []).append(float(m.group(2)))
    return out, sha, head


def auto_table(path):
    """The load table the sweep's `auto` server logged ("load bounds 2:3,3:7,4:3,7:0"); "" none."""
    for line in open(path, encoding="utf-8", errors="replace"):
        m = re.search(r"load bounds (\S+) ", line)
        if m:
            return m.group(1)
    return ""


def served_table(path):
    """The load table a server ran, from the graphs it built ("graphs depth 3 batches 6-8, depth 5
    batches 4-5, depth 7 batches 1-3" -> "4:5,6:3"): at each count of streams the deepest depth
    built for it, a bound where it drops below the count before's; "" where the log has no such
    line."""
    for line in open(path, encoding="utf-8", errors="replace"):
        m = re.search(r"graphs ((?:depth \d+ batches \d+-\d+(?:, )?)+)", line)
        if not m:
            continue
        ranges = [(int(d), int(lo), int(hi)) for d, lo, hi in
                  re.findall(r"depth (\d+) batches (\d+)-(\d+)", m.group(1))]
        widest = max(hi for _, _, hi in ranges)
        bounds, last = [], None
        for n in range(1, widest + 1):
            d = max((d for d, lo, hi in ranges if lo <= n <= hi), default=0)
            if last is not None and d < last:
                bounds.append(f"{n}:{d}")
            last = d
        return ",".join(bounds)
    return ""


def runtime_table(path):
    """The table a served oracle's default server ran: its speculation summary's "| load X" field
    (what the engine runs, after the price, a measured class table or the server's own cuts), else
    the graphs' table (served_table). The priced "load bounds" alone under-read it (k1526 on
    AD102: priced 3 at C5, run 2) and the graphs alone over-read it (a newer build also builds the
    choice's own depth a count past where its table cuts it: "depth 5 batches 1-2" beside "2:3",
    which served 2.79 tokens a round at two streams, depth 3's)."""
    for line in open(path, encoding="utf-8", errors="replace"):
        m = re.search(r"speculation \| .*\| load (\d+:\d+(?:,\d+:\d+)*)", line)
        if m:
            return m.group(1)
    return served_table(path)


def parse_ab(path):
    """A served oracle (ab1511.sh): {config: {C: [aggregate tok/s of each arm]}} with the default
    arms as `auto`, and {C: the configuration the default arms served}."""
    labels = {}
    for line in open(os.path.join(path, "ab.out"), encoding="utf-8", errors="replace"):
        m = re.match(r"arm (\d\d)(\S+) args ", line)
        if m:
            labels[m.group(1)] = m.group(2)
    speeds, served = {}, {}
    for f in sorted(glob.glob(os.path.join(path, "req_[0-9][0-9]*.txt"))):
        label = labels[os.path.basename(f)[4:6]]
        # Every arm drafts as the default start does, with the proposal head where the model has
        # one; the exam names a run by its configuration and depth alone (run_label), as the lx
        # sweeps do.
        cfg = "auto" if label == "def" else label.removesuffix("+head")
        for line in open(f, encoding="utf-8", errors="replace"):
            if not line.startswith("{"):
                continue
            r = json.loads(line)
            speeds.setdefault(cfg, {}).setdefault(str(r["C"]), []).append(r["agg_tok_s"])
            if cfg == "auto" and r.get("config"):
                served[str(r["C"])] = r["config"][0]
    return speeds, served


def first_block(path):
    """A server log's first block of requests (C = 1: the run's requests before the second
    16-token warm-up): (tokens, decode tok/s a request, token-weighted; E; requests)."""
    starts, done = [], {}
    for line in open(path, encoding="utf-8", errors="replace"):
        m = re.search(r"req#(\d+) started .*max output (\d+)", line)
        if m:
            starts.append((int(m.group(1)), int(m.group(2))))
        m = LOG_DONE.search(line)
        if m:
            done[int(m.group(1))] = line
    block, seen = [], 0
    for r, mx in starts:
        if mx == 16:
            seen += 1
            if seen > 1:
                break
            continue
        if seen == 1 and r in done:
            block.append(done[r])
    tok = sec = acc = rounds = 0.0
    for line in block:
        m = LOG_DONE.search(line)
        n, d = int(m.group(2)), float(m.group(3)) * (1000 if m.group(4) else 1)
        tok += n
        sec += n / d
        k = re.search(r"(?:mtp|dflash) K=(\d+)|(?:mtp|dflash):(\d+)", line)
        a = re.search(r"(?:mtp|dflash) accepted (\d+)/(\d+)", line)
        if a and k:
            kk = int(k.group(1) or k.group(2))
            acc += int(a.group(1))
            rounds += int(a.group(2)) / kk
    return {"requests": len(block), "tokens": int(tok), "decode": tok / sec if sec else 0.0,
            "E": (acc + rounds) / rounds if rounds else 1.0}


def build(lxdir, logdirs):
    registry = json.loads((ROOT / "src/spec/data/drafter_registry.json").read_text(encoding="utf-8"))
    FIXTURES.mkdir(parents=True, exist_ok=True)
    for host, board, model, name, lx, prefix in SWEEPS:
        speeds, sha, head = parse_lx(os.path.join(lxdir, lx))
        model = dict(model)
        if "weights" not in model:
            at = f'{model["repo"]}@{model["commit"]} {model["quant"]}'
            model["weights"] = next(p["target"] for p in registry["pairs"] if p["target_repo"] == at)
        logs = {}
        for d in logdirs if prefix else []:
            for f in sorted(glob.glob(os.path.join(d, prefix + "[0-9][0-9]_*.log"))):
                m = re.match(r"(\d\d)_(.+)\.log$", os.path.basename(f)[len(prefix):])
                cfg = m.group(2).replace("_", ":")
                if cfg == "auto":
                    continue
                logs.setdefault(cfg, []).append(first_block(f))
        doc = {"host": host, "board": board, "build": sha, "bench": "short_chat_20req", "lx": lx,
               "model": model, "speeds": speeds, "logs": logs}
        if head is not None:
            doc["head"] = head
        out = FIXTURES / f"lx_{host}_{name}.json"
        out.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        print(f"{out.relative_to(ROOT)}: {len(speeds)} configurations, {sum(map(len, logs.values()))} logs")
    build_load(lxdir, registry)


def build_load(lxdir, registry):
    FIXTURES.mkdir(parents=True, exist_ok=True)
    for host, board, model, name, lx, *build_sha in LOAD_SWEEPS:
        model = dict(model)
        if "weights" not in model:
            at = f'{model["repo"]}@{model["commit"]} {model["quant"]}'
            model["weights"] = next(p["target"] for p in registry["pairs"] if p["target_repo"] == at)
        if lx.endswith("/"):
            speeds, served = parse_ab(os.path.join(lxdir, lx))
            # A copied oracle without its req_*.txt files would enter the exam with no rates and
            # judge nothing, silently (10.12: ten rows lost so).
            if "auto" not in speeds or len(speeds) < 2:
                raise SystemExit(f"{lx}: no default and forced rates (req_*.txt missing?)")
            sha, table = build_sha[0], runtime_table(os.path.join(lxdir, lx, "srv_01def.log"))
        else:
            speeds, sha, _ = parse_lx(os.path.join(lxdir, lx))
            table = auto_table(os.path.join(lxdir, lx))
            served = {}  # what `auto` reported it served at each C (its choice's label)
            cfg = None
            for line in open(os.path.join(lxdir, lx), encoding="utf-8", errors="replace"):
                m = re.match(r"== (\S+) ", line)
                if m:
                    cfg = m.group(1)
                m = re.match(r"\s+C (\d+) [\d.]+ (\S+)", line)
                if m and cfg == "auto":
                    served[m.group(1)] = m.group(2)
        doc = {"host": host, "board": board, "build": sha, "lx": lx, "model": model,
               "auto_table": table, "auto_served": served, "speeds": speeds}
        out = FIXTURES / f"load_{host}_{name}.json"
        out.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        print(f"{out.relative_to(ROOT)}: {len(speeds)} configurations, auto table {doc['auto_table']}")


def rounds_of(C):
    """The streams of each round of requests when C workers share REQUESTS requests."""
    n = [len(range(w, REQUESTS, C)) for w in range(C)]
    return [sum(1 for x in n if x > j) for j in range(max(n))]


def true_rates(agg):
    """{C: aggregate tok/s} -> {C: a stream's rate at exactly C streams} (the tail corrected)."""
    r = {}
    for C in sorted(agg):
        a = rounds_of(C)
        if any(x != C and x not in r for x in a):
            continue
        tail = sum(1 / r[x] for x in a if x != C)
        r[C] = a.count(C) / (REQUESTS / agg[C] - tail)
    return r


def exam_row(doc):
    agg = {cfg: {int(C): statistics.mean(v) for C, v in by.items()} for cfg, by in doc["speeds"].items()
           if cfg != "auto"}
    tr = {cfg: true_rates(v) for cfg, v in agg.items()}
    plain = tr["plain"]
    logs = doc["logs"]
    usable = lambda cfg: [b for b in logs.get(cfg, []) if b["requests"] >= 15]
    d_plain = statistics.mean(b["decode"] for b in usable("plain")) if usable("plain") else None
    configs = {}
    for cfg in sorted(tr, key=lambda c: (c.split(":")[0], int(c.split(":")[1]) if ":" in c else 0)):
        if cfg == "plain":
            continue
        k = int(cfg.split(":")[1])
        g1 = tr[cfg][1] / plain[1]
        head = doc.get("head", cfg.startswith("mtp:"))
        row = {"label": cfg + ("+head" if head else ""), "k": k, "gain": round(g1, 4),
               "rate": {str(C): round(v, 3) for C, v in sorted(tr[cfg].items())},
               "r1_rc": {str(C): round((tr[cfg][C] / plain[C]) / g1, 4)
                         for C in sorted(tr[cfg]) if C > 1 and C in plain}}
        if usable(cfg) and d_plain:
            E = statistics.mean(b["E"] for b in usable(cfg))
            d_k = statistics.mean(b["decode"] for b in usable(cfg))
            row["E"] = round(E, 4)
            row["r1"] = round(E * d_plain / d_k, 4)
        configs[cfg] = row
    return {"host": doc["host"], "board": doc["board"], "build": doc["build"], "model": doc["model"],
            "sweep": doc["lx"].split("_")[0],
            "plain_rate": {str(C): round(v, 3) for C, v in sorted(plain.items())}, "configs": configs}


def load_row(doc):
    """The mean tok/s of each configuration at each C (`auto` beside the forced ones): the cells
    compare configurations on one sweep, whose tail every configuration shares."""
    rates = {}
    for cfg, by in doc["speeds"].items():
        for C, v in by.items():
            rates.setdefault(C, {})[cfg] = round(statistics.mean(v), 3)
    return {"host": doc["host"], "board": doc["board"], "build": doc["build"], "model": doc["model"],
            "auto_table": doc["auto_table"], "auto_served": doc["auto_served"], "rates": rates}


def exam():
    rows = [exam_row(json.loads(p.read_text(encoding="utf-8")))
            for p in sorted(FIXTURES.glob("lx_*.json"))]
    load_rows = [load_row(json.loads(p.read_text(encoding="utf-8")))
                 for p in sorted(FIXTURES.glob("load_*.json"))]
    out = FIXTURES / "joint_exam.json"
    doc = {"note": "generated by tools/fits/round_cost/joint_exam.py from tests/fixtures/spec_load/lx_*.json "
                   "and load_*.json; do not edit", "rows": rows, "load_rows": load_rows}
    out.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    for r in rows:
        print(f'{r["host"]:7s} {r["model"]["quant"]:9s} ' + "  ".join(
            f'{c}: g1 {v["gain"]:.3f}' + (f' E {v["E"]:.2f} R1 {v["r1"]:.3f}' if "r1" in v else "")
            for c, v in r["configs"].items()))
    return 0


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--build", nargs="+", metavar="DIR", help="LXDIR LOGDIR [LOGDIR ...]")
    ap.add_argument("--build-load", metavar="LXDIR", help="only the load fixtures (LOAD_SWEEPS)")
    args = ap.parse_args(argv)
    if args.build_load:
        registry = json.loads((ROOT / "src/spec/data/drafter_registry.json").read_text(encoding="utf-8"))
        build_load(args.build_load, registry)
    elif args.build:
        if len(args.build) < 2:
            ap.error("--build takes the lx directory and one log directory or more")
        build(args.build[0], args.build[1:])
    return exam()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
