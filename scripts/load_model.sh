#!/usr/bin/env bash
# Write the NPU model to the NOR model slot.  Separate from load.sh on purpose.
#
#   load_model.sh MODEL_BLOB
#
# The model survives resets, so this is needed only when the model changes.
# The board is first reset into the boot ROM: the external loader can't write
# the NOR while the harness is running (HOTPLUG can't attach, and under reset
# the erase fails).  With no application running, HOTPLUG works.
#
# After this the board usually drops out of USB DFU and the harness is gone:
# power-cycle the board, then run load.sh to load the firmware.
#
# Exit status 0 only when the write was verified.
here=$(cd "$(dirname "$0")" && pwd)
source "$here/common.sh"

[ $# -eq 1 ] || { echo "usage: $0 MODEL_BLOB" >&2; exit 2; }
model=$1
[ -f "$model" ] || { echo "load_model.sh: no model blob $model" >&2; exit 2; }
[ -f "$DK_LOADER" ] || { echo "load_model.sh: no external loader $DK_LOADER" >&2; exit 2; }

"$PROG" -c port=SWD mode=UR -hardRst
sleep 3

log=$(mktemp)
"$PROG" -c port=SWD mode=HOTPLUG -el "$DK_LOADER" -hardRst \
    -w "$model" "$MODEL_ADDR" -v 2>&1 | tee "$log" || true
if grep -q "Download verified successfully" "$log"; then
    rm -f "$log"
    echo "load_model.sh: model written and verified; power-cycle the board" \
         "before loading the firmware"
    exit 0
fi
rm -f "$log"
echo "load_model.sh: model write failed" >&2
exit 1
