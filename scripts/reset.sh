#!/usr/bin/env bash
# Reset the board through the ST-LINK (SWD hardware reset).
#
#   reset.sh
#
# The harness runs from RAM, so after this the board sits in the boot ROM's
# DFU mode with no harness: follow it with load.sh.  The host's recovery
# (section 9.4 of harness_protocol.md) therefore calls load.sh, which resets
# the board itself; this script is for stopping a board by hand.
here=$(cd "$(dirname "$0")" && pwd)
source "$here/common.sh"

"$PROG" -c port=SWD mode=UR -hardRst
