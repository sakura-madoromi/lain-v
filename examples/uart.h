#ifndef LAINV_UART_H
#define LAINV_UART_H

#include <stdint.h>

#ifdef LAINV_HOST
#include <stdio.h>
static inline void uart_putc(char c) {
    putchar((unsigned char)c);
}
#else
#define LAINV_UART_TX ((volatile uint8_t *)0x10000000u)
static inline void uart_putc(char c) {
    *LAINV_UART_TX = (uint8_t)c;
}
#endif

static inline void uart_puts(const char *s) {
    while (*s) {
        uart_putc(*s++);
    }
}

/* Pure RV32I unsigned 32-bit decimal printer (no RV32M div/rem required). */
static inline void uart_putu32(uint32_t u) {
    static const uint32_t powers[10] = {
        1000000000u, 100000000u, 10000000u, 1000000u, 100000u,
        10000u, 1000u, 100u, 10u, 1u
    };
    int started = 0;
    for (int i = 0; i < 10; i++) {
        uint32_t p = powers[i];
        int digit = 0;
        while (u >= p) {
            u -= p;
            digit++;
        }
        if (digit != 0 || started || i == 9) {
            uart_putc((char)('0' + digit));
            started = 1;
        }
    }
}

/* Pure RV32I signed 32-bit decimal printer (handles INT32_MIN safely). */
static inline void uart_putint(int32_t v) {
    uint32_t u;
    if (v < 0) {
        uart_putc('-');
        u = (uint32_t)(-(v + 1)) + 1u;
    } else {
        u = (uint32_t)v;
    }
    uart_putu32(u);
}

#endif
