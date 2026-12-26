#include "uart.h"

static void qsort_rec(int32_t *a, int lo, int hi) {
    if (lo >= hi) {
        return;
    }
    int32_t pivot = a[(lo + hi) >> 1];
    int i = lo;
    int j = hi;
    while (i <= j) {
        while (a[i] < pivot) i++;
        while (a[j] > pivot) j--;
        if (i <= j) {
            int32_t tmp = a[i];
            a[i] = a[j];
            a[j] = tmp;
            i++;
            j--;
        }
    }
    if (lo < j) qsort_rec(a, lo, j);
    if (i < hi) qsort_rec(a, i, hi);
}

static int32_t arr[10] = {42, -7, 19, 0, 105, -33, 8, 8, 99, -1};

int main(void) {
    qsort_rec(arr, 0, 9);
    uart_puts("sorted:");
    for (int i = 0; i < 10; i++) {
        uart_putc(' ');
        uart_putint(arr[i]);
    }
    uart_putc('\n');
    return arr[9];
}
