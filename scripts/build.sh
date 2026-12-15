#!/usr/bin/env bash
# Build a firmware image (main.signed.bin) and copy it to OUT_DIR.
#
#   build.sh TIKU_ROOT OUT_DIR APP [EXTRA_CFLAGS]
#
# APP is the image to build:
#   harness     the serial harness (harness_protocol.md)
#   edge-bench  the pipeline bench (edge_bench_plan.md)
#
# EXTRA_CFLAGS carries the build-time settings, e.g.
#   -DHS_MODEL_CRC=0x44EA5DCAUL -DHS_MAX_DET=100 -DEDGE_PP_MAX_OUT=101
#   -DEDGE_BENCH_RUNS=100U -DEDGE_BENCH_PERIOD_MS=1000U
# tikuharness.board builds this string and writes the build manifest; the
# script itself only runs make.  A make run with different flags rebuilds
# everything (about 2.5 min), so build once per model, not per testcase.
here=$(cd "$(dirname "$0")" && pwd)
source "$here/common.sh"

[ $# -ge 3 ] || { echo "usage: $0 TIKU_ROOT OUT_DIR APP [EXTRA_CFLAGS]" >&2; exit 2; }
tiku_root=$1
out_dir=$2
app=$3
extra=${4:-}

cd "$tiku_root"
case "$app" in
    harness)
        app_args=(TIKU_STM32N6_DK_HARNESS_ENABLE=1 TIKU_SHELL_ENABLE=0
                  TIKU_PROF_ENABLE=1) ;;
    edge-bench)
        # The shell stays on, as in the verified bench runs; the app only
        # prints to USART1.
        app_args=(TIKU_STM32N6_DK_EDGE_BENCH_ENABLE=1) ;;
    *)
        echo "build.sh: unknown APP '$app' (harness or edge-bench)" >&2
        exit 2 ;;
esac
args=(MCU=stm32n6 BOARD=stm32n6570_dk "STM32N6_CUBE=$STM32N6_CUBE" "${app_args[@]}")
# Leave EXTRA_CFLAGS off the line when empty, so it matches a plain build.
[ -n "$extra" ] && args+=("EXTRA_CFLAGS=$extra")

make "${args[@]}" main.signed.bin

mkdir -p "$out_dir"
# -f: the signing tool writes main.signed.bin read-only and cp keeps the mode,
# so a second build into the same folder must replace, not overwrite.
cp -f main.signed.bin main.elf "$out_dir/"
echo "build.sh: $out_dir/main.signed.bin"
