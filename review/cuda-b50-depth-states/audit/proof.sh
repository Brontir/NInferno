#!/usr/bin/env bash
# From the packet root, rebuild the stock and proposed depth-mix machine code.
set -euo pipefail
pack=$PWD
arm=H
mkdir -p built
cd built
tar xzf "$pack/audit/sources.tgz"
for study in live rep;do
    mkdir -p "$study"
    (cd "$study"; tar xzf "$pack/kits/$study.tgz"; cp unit.cuh unit.old; python3 gen.py; cmp unit.old unit.cuh)
done
for sm in 86 89 120a;do
    n=$(echo "$sm" | tr -d a)
    args=(-std=c++20 -O3 -DNDEBUG -arch=sm_"$sm" -DNINFERNO_BUILD_ARCH="$n" -DNINFERNO_BUILD_ARCH_LABEL="\"$sm\"" -Xptxas=-v -Iinclude -Isrc -Igenerated)
    tag=$n
    if (( n < 100 ));then
        args+=(-DNINFERNO_WITHOUT_NVFP4 -rdc=true)
    else
        tag=""
        args+=(-DNINFERNO_BUILD_ARCH_SPECIFIC -rdc=false -lineinfo)
    fi
    for study in live rep;do
        (cd "$study"; nvcc "${args[@]}" -c main.cu -o "../cpe$tag$study.obj")
    done
    for src in stock "$arm";do
        (cd stock; nvcc "${args[@]}" -c "../$src/src/ops/inkling2/inkling2.cu" -o "../cpo$tag$src.obj")
    done
done
for study in live rep;do
    python3 "$pack/audit/audit_live.py" "$arm" "$study"
done
python3 "$pack/audit/costs.py"
