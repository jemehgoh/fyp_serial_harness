#!/usr/bin/env bash
# Load the harness firmware and leave the board running it.
#
#   load.sh IMAGE
#
# IMAGE is the signed firmware (main.signed.bin).  It runs from RAM: the board
# is reset into the boot ROM over SWD, then the image is downloaded and
# started over USB DFU (the board's USB1 cable, boot switches in the DFU
# position).  Any later reset loses it, so recovery means running this script
# again.
#
# This script never writes the model.  That is load_model.sh, a separate step:
# after a model write the board drops out of USB DFU until it is power-cycled.
#
# Exit status 0 only when the DFU download completed; 3 when no DFU device
# is present.
here=$(cd "$(dirname "$0")" && pwd)
source "$here/common.sh"

[ $# -eq 1 ] || { echo "usage: $0 IMAGE" >&2; exit 2; }
image=$1
[ -f "$image" ] || { echo "load.sh: no image $image" >&2; exit 2; }

"$PROG" -c port=SWD mode=UR -hardRst

# The boot ROM's DFU device takes a few seconds to enumerate after the reset.
found=0
for _ in $(seq 1 15); do
    sleep 2
    if ! "$PROG" -l usb | grep -q "No STM32 device in DFU mode"; then
        found=1
        break
    fi
done
if [ "$found" -ne 1 ]; then
    echo "load.sh: no USB DFU device after 30 s; check the USB1 cable and the" \
         "boot switches, or power-cycle the board" >&2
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
