# Shared settings for build.sh, load.sh and reset.sh.  Sourced, not run.
#
# These scripts run in an MSYS2 MINGW64 login shell, where make lives
# (tikuharness.board runs them that way).  They are deliberately not make
# targets: the host harness stays separate from the tikuOS Makefile.

set -euo pipefail

STM32N6_CUBE=${STM32N6_CUBE:-"/c/Program Files/STMicroelectronics/STM32Cube/STM32CubeProgrammer/bin"}
PROG="$STM32N6_CUBE/STM32_Programmer_CLI"
[ -x "$PROG" ] || [ -x "$PROG.exe" ] || {
    echo "STM32_Programmer_CLI not found in $STM32N6_CUBE (set STM32N6_CUBE)" >&2
    exit 2
}
# The DK's octo-SPI NOR (not the NUCLEO loader the Makefile defaults to).
DK_LOADER="$STM32N6_CUBE/ExternalLoader/MX66UW1G45G_STM32N6570-DK.stldr"
MODEL_ADDR=${MODEL_ADDR:-0x70880000}
