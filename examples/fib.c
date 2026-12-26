#include "uart.h"

static int fib_rec(int n) {
    if (n <= 1) {
        return n;
    }
    return fib_rec(n - 1) + fib_rec(n - 2);
}

int main(void) {
    uart_puts("fib:");
    for (int i = 0; i <= 10; i++) {
        uart_putc(' ');
        uart_putint(fib_rec(i));
    }
    uart_putc('\n');
    return fib_rec(10);
}
