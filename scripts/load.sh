#!/usr/bin/env bash
# Load the harness and leave the board running it.
#
#   load.sh IMAGE [MODEL_BLOB]
#
# IMAGE is the signed firmware (main.signed.bin).  It runs from RAM: the board
# is reset into the boot ROM over SWD (dev-boot switches), then the image is
# downloaded and started over USB DFU (the board's USB1 cable).  Any later
# reset loses it, so recovery means running this script again.
#
# MODEL_BLOB, if given, is first written to the NOR model slot through the
# DK's external loader.  After that session the board usually drops out of
# USB DFU until it is power-cycled; the script then stops with exit status 3.
# Flash the model once, power-cycle, and load the firmware without it.
#
# Exit status 0 only when the DFU download completed.
here=$(cd "$(dirname "$0")" && pwd)
source "$here/common.sh"

[ $# -ge 1 ] || { echo "usage: $0 IMAGE [MODEL_BLOB]" >&2; exit 2; }
image=$1
model=${2:-}
[ -f "$image" ] || { echo "load.sh: no image $image" >&2; exit 2; }

if [ -n "$model" ]; then
    [ -f "$model" ] || { echo "load.sh: no model blob $model" >&2; exit 2; }
    "$PROG" -c port=SWD mode=HOTPLUG -el "$DK_LOADER" -hardRst \
        -w "$model" "$MODEL_ADDR" -v
fi

"$PROG" -c port=SWD mode=UR -hardRst
sleep 8

if "$PROG" -l usb | grep -q "No STM32 device in DFU mode"; then
    echo "load.sh: no USB DFU device; check the USB1 cable and the boot" \
         "switches, or power-cycle the board" >&2
    exit 3
fi

# The CLI reports an error after -g ("Unable to reconnect"), which is normal:
# the image is running.  Success is judged on the download itself.
log=$(mktemp)
"$PROG" -c port=usb1 -d "$image" 0x01 -g 0x01 2>&1 | tee "$log" || true
if grep -q "File download complete" "$log"; then
    rm -f "$log"
    echo "load.sh: running $image"
    exit 0
fi
rm -f "$log"
echo "load.sh: DFU download failed" >&2
exit 1
