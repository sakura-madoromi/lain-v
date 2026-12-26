#include "uart.h"

static uint8_t is_comp[101];

int main(void) {
    /* Relies on ELF loader zeroing .bss for `is_comp` */
    for (int p = 2; p <= 10; p++) {
        if (!is_comp[p]) {
            for (int m = p + p; m <= 100; m += p) {
                is_comp[m] = 1;
            }
        }
    }
    uart_puts("primes<=100:");
    int count = 0;
    for (int i = 2; i <= 100; i++) {
        if (!is_comp[i]) {
            uart_putc(' ');
            uart_putint(i);
            count++;
        }
    }
    uart_putc('\n');
    return count;
}
