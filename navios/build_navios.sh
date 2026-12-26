#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_LD="${SCRIPT_DIR}/navi-sdk/app.ld"
KERNEL_LD="${SCRIPT_DIR}/navi-kernel/kernel.ld"
KERNEL_MANIFEST="${SCRIPT_DIR}/navi-kernel/Cargo.toml"
KERNEL_ELF_SRC="${SCRIPT_DIR}/navi-kernel/target/riscv32im-unknown-none-elf/release/navi_kernel"
KERNEL_ELF_DST="${SCRIPT_DIR}/build/navi_kernel.elf"
APPS_MANIFEST="${SCRIPT_DIR}/apps/Cargo.toml"
MKFS_MANIFEST="${SCRIPT_DIR}/navifs-mkfs/Cargo.toml"
TARGET="riscv32im-unknown-none-elf"
TARGET_DIR="${SCRIPT_DIR}/apps/target/${TARGET}/release"
ROOTFS_DIR="${SCRIPT_DIR}/build/rootfs"
DISK_IMG="${SCRIPT_DIR}/build/navios_disk.img"
DISK_SIZE_KB="${NAVIOS_DISK_SIZE_KB:-2048}"
MKFS_BIN="${SCRIPT_DIR}/navifs-mkfs/target/release/navifs-mkfs"

APPS=(httpd hello queens calc life chat)

for tool in cargo llvm-objdump llvm-readelf llvm-strip python3; do
    if ! command -v "${tool}" >/dev/null 2>&1; then
        echo "error: required tool '${tool}' not found in PATH" >&2
        exit 1
    fi
done

if [[ ! -f "${KERNEL_LD}" ]]; then
    echo "error: kernel linker script not found: ${KERNEL_LD}" >&2
    exit 1
fi

if [[ ! -f "${APP_LD}" ]]; then
    echo "error: app linker script not found: ${APP_LD}" >&2
    exit 1
fi

echo "==> Building navifs-mkfs"
cargo build --manifest-path "${MKFS_MANIFEST}" --release

if [[ ! -x "${MKFS_BIN}" ]]; then
    echo "error: navifs-mkfs binary not found or not executable: ${MKFS_BIN}" >&2
    exit 1
fi

echo "==> Building RV32IM NAVI kernel"
RUSTFLAGS="-C link-arg=-T${KERNEL_LD} -C link-arg=--no-relax -C opt-level=s" \
    cargo build \
        --manifest-path "${KERNEL_MANIFEST}" \
        --target "${TARGET}" \
        --release

mkdir -p "${SCRIPT_DIR}/build"
if [[ ! -f "${KERNEL_ELF_SRC}" ]]; then
    echo "error: built kernel ELF missing: ${KERNEL_ELF_SRC}" >&2
    exit 1
fi
cp "${KERNEL_ELF_SRC}" "${KERNEL_ELF_DST}"

echo "==> Auditing RV32IM kernel ELF"
python3 - "${KERNEL_ELF_DST}" <<'PY'
import os
import re
import subprocess
import sys

path = sys.argv[1]
elf_bytes = os.path.getsize(path)
INSN_RE = re.compile(r"^\s*[0-9a-fA-F]+:\s+([0-9a-fA-F]+)\s+([a-z0-9_.]+|(<unknown>))")
ATOMIC_RE = re.compile(r"^(lr\.w|sc\.w|amo[a-z]+\.w)(\.[a-z]+)?$")
MDU_SET = {"mul", "mulh", "mulhsu", "mulhu", "div", "divu", "rem", "remu"}
PT_LOAD_RE = re.compile(
    r"^\s*LOAD\s+(0x[0-9a-fA-F]+)\s+(0x[0-9a-fA-F]+)\s+(0x[0-9a-fA-F]+)\s+(0x[0-9a-fA-F]+)\s+(0x[0-9a-fA-F]+)",
    re.MULTILINE,
)

failed = False
hdr_out = subprocess.check_output(["llvm-readelf", "-h", path], text=True)
if "ELF32" not in hdr_out or "EXEC (Executable file)" not in hdr_out or "RISC-V" not in hdr_out:
    print("FAIL navi_kernel.elf: unexpected ELF header", file=sys.stderr)
    failed = True
if not re.search(r"Entry point address:\s+0x0\b", hdr_out):
    print("FAIL navi_kernel.elf: expected e_entry == 0x0", file=sys.stderr)
    failed = True

ph_out = subprocess.check_output(["llvm-readelf", "-l", path], text=True)
loads = PT_LOAD_RE.findall(ph_out)
if not loads:
    print("FAIL navi_kernel.elf: no PT_LOAD segments found", file=sys.stderr)
    failed = True
    file_sz = 0
    mem_end = 0
else:
    file_sz = sum(int(l[3], 16) for l in loads)
    mem_end = max(int(l[1], 16) + int(l[4], 16) for l in loads)

dis_out = subprocess.check_output(["llvm-objdump", "-d", "--mattr=+m", path], text=True)
insns = 0
mdu = 0
ebreak = 0
c_cnt = 0
a_cnt = 0
unk_cnt = 0
for line in dis_out.splitlines():
    m = INSN_RE.match(line)
    if not m:
        continue
    hex_word = m.group(1)
    mnem = m.group(2)
    insns += 1
    if len(hex_word) == 4:
        c_cnt += 1
    elif len(hex_word) != 8:
        unk_cnt += 1
    if mnem == "<unknown>" or "<unknown>" in line:
        unk_cnt += 1
    if ATOMIC_RE.match(mnem):
        a_cnt += 1
    if mnem in MDU_SET:
        mdu += 1
    if mnem == "ebreak":
        ebreak += 1

ok = (not failed and c_cnt == 0 and a_cnt == 0 and unk_cnt == 0)
header = f"{'binary':<18} {'elf_B':>7} {'load_fsz':>9} {'mem_end':>9} {'insns':>7} {'mdu':>5} {'ebrk':>5} {'C':>3} {'A':>3} {'unk':>4}  status"
print(header)
print("-" * len(header))
print(
    f"{'navi_kernel.elf':<18} {elf_bytes:>7} {file_sz:#9x} {mem_end:#9x} "
    f"{insns:>7} {mdu:>5} {ebreak:>5} {c_cnt:>3} {a_cnt:>3} {unk_cnt:>4}  {'OK' if ok else 'FAIL'}"
)
if not ok:
    sys.exit(1)
PY

echo "==> Building RV32IM PIE apps (${APPS[*]})"
RUSTFLAGS="-C relocation-model=pic -C link-arg=-pie -C link-arg=-Bsymbolic -C link-arg=--no-dynamic-linker -C link-arg=-T${APP_LD} -C opt-level=s" \
    cargo build \
        --manifest-path "${APPS_MANIFEST}" \
        --target "${TARGET}" \
        --release \
        --bins

echo "==> Auditing RV32IM opcodes, ELF headers, and relocations"
mkdir -p "${ROOTFS_DIR}/bin" "${ROOTFS_DIR}/www"
# Clean stale files under bin/ and www/ only; leave navios/build/navi_kernel.elf untouched.
rm -f "${ROOTFS_DIR}/bin/"*.elf
rm -f "${ROOTFS_DIR}/www/"*

for app in "${APPS[@]}"; do
    src="${TARGET_DIR}/${app}"
    dst="${ROOTFS_DIR}/bin/${app}.elf"
    if [[ ! -f "${src}" ]]; then
        echo "error: built ELF missing: ${src}" >&2
        exit 1
    fi
    cp "${src}" "${dst}"
    llvm-strip --strip-all "${dst}"
done

cp -r "${SCRIPT_DIR}/www/." "${ROOTFS_DIR}/www/"

python3 - "${ROOTFS_DIR}/bin" "${APPS[@]}" <<'PY'
import os
import re
import subprocess
import sys

bin_dir = sys.argv[1]
apps = sys.argv[2:]

INSN_RE = re.compile(r"^\s*[0-9a-fA-F]+:\s+([0-9a-fA-F]+)\s+([a-z0-9_.]+|(<unknown>))")
ATOMIC_RE = re.compile(r"^(lr\.w|sc\.w|amo[a-z]+\.w)(\.[a-z]+)?$")
MDU_SET = {"mul", "mulh", "mulhsu", "mulhu", "div", "divu", "rem", "remu"}
PT_LOAD_RE = re.compile(
    r"^\s*LOAD\s+(0x[0-9a-fA-F]+)\s+(0x[0-9a-fA-F]+)\s+(0x[0-9a-fA-F]+)\s+(0x[0-9a-fA-F]+)\s+(0x[0-9a-fA-F]+)",
    re.MULTILINE,
)
RELOC_ENTRY_RE = re.compile(r"^\s*([0-9a-fA-F]{8})\s+([0-9a-fA-F]{8})\s+(\S+)")

header = f"{'app':<12} {'elf_B':>7} {'file_sz':>9} {'mem_sz':>9} {'insns':>7} {'mdu':>5} {'relocs':>7} {'C':>3} {'A':>3} {'unk':>4}  status"
print(header)
print("-" * len(header))

failed = False
for app in apps:
    path = os.path.join(bin_dir, f"{app}.elf")
    elf_bytes = os.path.getsize(path)

    # 1. ELF header check
    hdr_out = subprocess.check_output(["llvm-readelf", "-h", path], text=True)
    if "ELF32" not in hdr_out or "DYN (Shared object file)" not in hdr_out or "RISC-V" not in hdr_out:
        print(f"FAIL {app}: unexpected ELF header", file=sys.stderr)
        failed = True
    if not re.search(r"Entry point address:\s+0x0\b", hdr_out):
        print(f"FAIL {app}: expected e_entry == 0x0", file=sys.stderr)
        failed = True

    # 2. Program headers (PT_LOAD)
    ph_out = subprocess.check_output(["llvm-readelf", "-l", path], text=True)
    loads = PT_LOAD_RE.findall(ph_out)
    if len(loads) != 1:
        print(f"FAIL {app}: expected 1 PT_LOAD segment, got {len(loads)}", file=sys.stderr)
        failed = True
        file_sz = 0
        mem_sz = 0
    else:
        _, _, _, fsz, msz = loads[0]
        file_sz = int(fsz, 16)
        mem_sz = int(msz, 16)

    # 3. Relocations check (ONLY R_RISCV_RELATIVE)
    rel_out = subprocess.check_output(["llvm-readelf", "-r", path], text=True)
    relocs = 0
    bad_relocs = []
    for line in rel_out.splitlines():
        m = RELOC_ENTRY_RE.match(line)
        if not m:
            continue
        rel_type = m.group(3)
        relocs += 1
        if rel_type != "R_RISCV_RELATIVE":
            bad_relocs.append(rel_type)
    if bad_relocs:
        print(f"FAIL {app}: disallowed relocations: {bad_relocs}", file=sys.stderr)
        failed = True

    # 4. Disassembly opcode check
    dis_out = subprocess.check_output(["llvm-objdump", "-d", "--mattr=+m", path], text=True)
    insns = 0
    mdu = 0
    c_cnt = 0
    a_cnt = 0
    unk_cnt = 0
    for line in dis_out.splitlines():
        m = INSN_RE.match(line)
        if not m:
            continue
        hex_word = m.group(1)
        mnem = m.group(2)
        insns += 1
        if len(hex_word) == 4:
            c_cnt += 1
        elif len(hex_word) != 8:
            unk_cnt += 1
        if mnem == "<unknown>" or "<unknown>" in line:
            unk_cnt += 1
        if ATOMIC_RE.match(mnem):
            a_cnt += 1
        if mnem in MDU_SET:
            mdu += 1

    # Also confirm DT_RELACOUNT == relocs when PT_DYNAMIC is present
    dyn_out = subprocess.check_output(["llvm-readelf", "-d", path], text=True)
    m_cnt = re.search(r"\(RELACOUNT\)\s+(\d+)", dyn_out)
    if m_cnt and int(m_cnt.group(1)) != relocs:
        print(f"FAIL {app}: DT_RELACOUNT={m_cnt.group(1)} != parsed relocs={relocs}", file=sys.stderr)
        failed = True

    ok = (c_cnt == 0 and a_cnt == 0 and unk_cnt == 0 and not bad_relocs and len(loads) == 1)
    if not ok:
        failed = True
    status = "OK" if ok else "FAIL"
    print(
        f"{app + '.elf':<12} {elf_bytes:>7} {file_sz:#9x} {mem_sz:#9x} "
        f"{insns:>7} {mdu:>5} {relocs:>7} {c_cnt:>3} {a_cnt:>3} {unk_cnt:>4}  {status}"
    )

if failed:
    sys.exit(1)
PY

echo "==> Packing NAVI FS image (${DISK_IMG}, ${DISK_SIZE_KB} KiB)"
rm -f "${DISK_IMG}"
"${MKFS_BIN}" pack "${DISK_IMG}" --size-kb "${DISK_SIZE_KB}" --root "${ROOTFS_DIR}"

echo "==> Verifying NAVI FS contents and integrity"
"${MKFS_BIN}" ls "${DISK_IMG}"
"${MKFS_BIN}" ls "${DISK_IMG}" /bin
"${MKFS_BIN}" ls "${DISK_IMG}" /www
"${MKFS_BIN}" fsck "${DISK_IMG}"

echo "==> Done"
