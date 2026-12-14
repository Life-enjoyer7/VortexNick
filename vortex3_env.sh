#!/usr/bin/env bash
export LC_ALL=C

DRIVER="${1:-simx}"
case "$DRIVER" in
    simx)         VX_DRIVER=simx ;;
    rtl|rtlsim)   VX_DRIVER=rtlsim ;;
    *)
        echo "[vortex3_env] ERROR: неизвестный драйвер '$DRIVER'. Используй 'simx', 'rtl' или 'rtlsim'." >&2
        return 1 2>/dev/null || exit 1
        ;;
esac

unset VORTEX_HOME VORTEX_PREFIX POCL_PREFIX LLVM_PREFIX \
      OCL_ICD_VENDORS OCL_ICD_FILENAMES \
      POCL_VORTEX_XLEN POCL_VORTEX_BINTOOL POCL_VORTEX_CFLAGS POCL_VORTEX_LDFLAGS VORTEX_DRIVER

V3=/home/nikita/coursework/vortex3
V3T=/home/nikita/coursework/vortex3-tools

export POCL_CACHE_DIR=$V3/build/pocl-cache
mkdir -p "$POCL_CACHE_DIR"

export LD_LIBRARY_PATH=$V3T/pocl/lib:$V3/build/sw/runtime:$V3T/llvm-vortex/lib
export OCL_ICD_VENDORS=$V3T/pocl/etc/OpenCL/vendors

export VORTEX_DRIVER=$VX_DRIVER

export VORTEX_NUM_THREADS=$(grep -m1 'VX_CFG_NUM_THREADS' "$V3/VX_config.toml" | grep -oE '[0-9]+' | head -1)
export VORTEX_NUM_THREADS=${VORTEX_NUM_THREADS:-8}

export POCL_VORTEX_XLEN=64
export LLVM_PREFIX=$V3T/llvm-vortex
export POCL_VORTEX_BINTOOL="OBJCOPY=$V3T/llvm-vortex/bin/llvm-objcopy $V3/sw/kernel/scripts/vxbin.py"
export POCL_VORTEX_CFLAGS="-march=rv64imafd -mabi=lp64d --target=riscv64-unknown-elf -O3 -mcmodel=medany --sysroot=$V3T/riscv64-gnu-toolchain/riscv64-unknown-elf --gcc-toolchain=$V3T/riscv64-gnu-toolchain -fno-rtti -fno-exceptions -nostartfiles -nostdlib -fdata-sections -ffunction-sections -I$V3/build/sw -I$V3/build/hw -I$V3/sw/kernel/include -DVX_CFG_XLEN=64 -DVX_CFG_XLEN_64 -DNDEBUG -D__VORTEX__ -Xclang -target-feature -Xclang +xvortex -Xclang -target-feature -Xclang +zicond -mllvm -disable-loop-idiom-all"
export POCL_VORTEX_LDFLAGS="-fuse-ld=lld -Wl,-z,norelro -Wl,-Bstatic,--gc-sections,-T$V3/sw/kernel/scripts/link64.ld,--defsym=STARTUP_ADDR=0x80000000 $V3/build/sw/kernel/libvortex2.a -L$V3T/libc64/lib -lm -lc $V3T/libcrt64/lib/baremetal/libclang_rt.builtins-riscv64.a"

mkdir -p trace
for i in 0 1 2 3 4 5 6 7; do ln -sf /dev/null trace/ramulator.log.ch$i 2>/dev/null; done

echo "[vortex3_env] ready: VORTEX_DRIVER=$VORTEX_DRIVER  OCL_ICD_VENDORS=$OCL_ICD_VENDORS"
