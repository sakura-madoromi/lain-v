.section .text.init
.globl _start
_start:
    li   sp, 0x0000fff0
    call main
    ebreak
