#!/usr/bin/env bash
# device_link.sh NVCC ARG... -dlink OBJECT... -o TARGET ARG...: CMake's device link of a library
# (CMAKE_CUDA_DEVICE_LINK_LIBRARY), in parts that run side by side.
#
# The device linker runs in one thread, and its time grows faster than the code it links: the 339
# CUDA objects of ninferno_ops take 85 to 150 seconds at once, up to eight minutes beside another
# build, and four to six seconds in sixteen parts (sm_86 and sm_89, 28 cores). No object of these
# libraries names a device symbol of another (ninferno_cuda_archive), so a part of them links
# alone. `ld -r` makes the parts one object again.
set -euo pipefail

per_part=20 # objects, at least
most_parts=16

before=() objects=() after=() target='' at=before
for arg in "$@"; do
    case $at in
    before)
        before+=("$arg")
        [ "$arg" = -dlink ] && at=objects
        ;;
    objects)
        if [ "$arg" = -o ]; then at=target; else objects+=("$arg"); fi
        ;;
    target)
        target=$arg
        at=after
        ;;
    after) after+=("$arg") ;;
    esac
done

parts=$((${#objects[@]} / per_part))
[ "$parts" -gt "$most_parts" ] && parts=$most_parts
for object in "${objects[@]}"; do
    case $object in
    *.o) ;;
    *) parts=1 ;; # a response file: not this script's to read
    esac
done
[ "$parts" -gt 1 ] || exec "$@"

pids=() files=()
trap 'rm -f "${files[@]}"' EXIT
for ((part = 0; part < parts; ++part)); do
    share=()
    for ((i = part; i < ${#objects[@]}; i += parts)); do share+=("${objects[i]}"); done
    files+=("$target.$part")
    "${before[@]}" "${share[@]}" -o "$target.$part" "${after[@]}" &
    pids+=($!)
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
[ "$failed" = 0 ] || exit 1
ld -r -o "$target" "${files[@]}"
