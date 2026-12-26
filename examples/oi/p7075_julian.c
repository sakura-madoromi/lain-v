/* P7075 [CSP-S 2020 T1] 儒略日 / julian (Epic Calendar Simulation)
 *
 * Exact O(1) Julian Day -> (day, month, year, is_bc) converter exercising:
 * - Julian calendar from 4713 BC Jan 1 (r = 0) through 1582 AD Oct 4 (r = 2299160)
 * - No year 0 transition (1 BC Dec 31 -> 1 AD Jan 1)
 * - 10-day Gregorian jump (1582 Oct 4 -> 1582 Oct 15, r = 2299161)
 * - Gregorian 4 / 100 / 400 leap year rules (1600, 1700, 1900, 2000, 2100, 2400)
 * - Heavy pure-RV32I software division/modulo (__udivsi3 / __umodsi3).
 */

#include "../uart.h"
#include <stdint.h>

typedef struct {
    int32_t year; /* positive magnitude (with is_bc=1 for BC, 0 for AD) */
    int month;    /* 1..12 */
    int day;      /* 1..31 */
    int is_bc;    /* 1 = BC, 0 = AD */
} JulianDate;

static int julian_is_leap_greg(int32_t y) {
    return ((y % 4 == 0) && (y % 100 != 0)) || (y % 400 == 0);
}

static void day_of_year_to_md(int doy, int leap, int *month_out, int *day_out) {
    static const uint8_t MDAYS[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    int m = 0;
    while (m < 12) {
        int dm = (int)MDAYS[m] + ((m == 1 && leap) ? 1 : 0);
        if (doy < dm) {
            *month_out = m + 1;
            *day_out = doy + 1;
            return;
        }
        doy -= dm;
        m++;
    }
    *month_out = 12;
    *day_out = 31;
}

static JulianDate solve_julian(uint32_t r) {
    JulianDate res;
    if (r <= 2299160u) {
        /* Julian calendar: 4-year cycle = 1461 days starting at 4713 BC (leap year!) */
        uint32_t c4 = r / 1461u;
        uint32_t rem = r % 1461u;
        int32_t dy = 0;
        int leap = 0;
        if (rem < 366u) {
            dy = 0;
            leap = 1;
        } else {
            rem -= 366u;
            dy = 1 + (int32_t)(rem / 365u);
            rem = rem % 365u;
            leap = 0;
        }
        /* Astro year: -4712 corresponds to 4713 BC, 0 -> 1 BC, 1 -> 1 AD */
        int32_t astro_y = -4712 + (int32_t)(c4 * 4u) + dy;
        if (astro_y <= 0) {
            res.year = 1 - astro_y;
            res.is_bc = 1;
        } else {
            res.year = astro_y;
            res.is_bc = 0;
        }
        day_of_year_to_md((int)rem, leap, &res.month, &res.day);
        return res;
    }

    /* Gregorian calendar starting 1582-10-15 (r = 2299161) */
    res.is_bc = 0;
    if (r < 2305448u) {
        /* 1582-10-15 .. 1599-12-31 */
        uint32_t rem = r - 2299161u;
        if (rem < 17u) {
            res.year = 1582; res.month = 10; res.day = 15 + (int)rem;
            return res;
        }
        rem -= 17u;
        if (rem < 30u) {
            res.year = 1582; res.month = 11; res.day = 1 + (int)rem;
            return res;
        }
        rem -= 30u;
        if (rem < 31u) {
            res.year = 1582; res.month = 12; res.day = 1 + (int)rem;
            return res;
        }
        rem -= 31u;
        int32_t y = 1583;
        while (1) {
            int leap = julian_is_leap_greg(y);
            uint32_t dy = leap ? 366u : 365u;
            if (rem < dy) {
                res.year = y;
                day_of_year_to_md((int)rem, leap, &res.month, &res.day);
                return res;
            }
            rem -= dy;
            y++;
        }
    }

    /* Rebased to 1600-01-01 (r = 2305448): exact 400-year Gregorian period = 146097 days.
     * Inside [0..399] from 1600: century 0 (1600..1699) has 36525 days;
     * centuries 1, 2, 3 (1700..1999) each have 36524 days. */
    uint32_t g = r - 2305448u;
    uint32_t c400 = g / 146097u;
    uint32_t rem = g % 146097u;
    int32_t y = 1600 + (int32_t)(c400 * 400u);

    int32_t cent = 0;
    if (rem >= 36525u) {
        rem -= 36525u;
        cent = 1 + (int32_t)(rem / 36524u);
        rem = rem % 36524u;
    }
    y += cent * 100;

    /* Inside a century:
     * - If cent == 0 (e.g. 1600): every 4-year block starts with a leap year (1461 days).
     * - If cent > 0 (e.g. 1700): first 4 years (xx00..xx03) have NO leap year (1460 days),
     *   remaining 4-year blocks have 1461 days starting with leap year xx04, xx08, ... */
    int leap = 0;
    if (cent > 0 && rem < 1460u) {
        y += (int32_t)(rem / 365u);
        rem = rem % 365u;
        leap = 0;
    } else {
        if (cent > 0) {
            rem -= 1460u;
            y += 4;
        }
        uint32_t c4 = rem / 1461u;
        rem = rem % 1461u;
        y += (int32_t)(c4 * 4u);
        if (rem < 366u) {
            leap = 1;
        } else {
            rem -= 366u;
            y += 1 + (int32_t)(rem / 365u);
            rem = rem % 365u;
            leap = 0;
        }
    }

    res.year = y;
    day_of_year_to_md((int)rem, leap, &res.month, &res.day);
    return res;
}

#ifndef LAINV_NO_MAIN
int main(void) {
    /* 10 adversarial Julian Days covering every single calendar trap:
     * 0:       1 1 4713 BC
     * 1721423: 31 12 1 BC
     * 1721424: 1 1 1 (AD, no year 0!)
     * 2299160: 4 10 1582 (last Julian day)
     * 2299161: 15 10 1582 (first Gregorian day, 10-day jump)
     * 2305507: 29 2 1600 (400-year leap day)
     * 2342031: 1 3 1700 (100-year non-leap trap!)
     * 2415079: 1 3 1900 (100-year non-leap trap!)
     * 2451604: 29 2 2000 (400-year leap day)
     * 2461400: 23 12 2026 (today!) */
    static const uint32_t QUERIES[10] = {
        0u, 1721423u, 1721424u, 2299160u, 2299161u,
        2305507u, 2342032u, 2415080u, 2451604u, 2461398u
    };

    uart_puts("P7075_julian:");
    int32_t checksum = 0;
    for (int i = 0; i < 10; i++) {
        JulianDate d = solve_julian(QUERIES[i]);
        uart_putc(' ');
        uart_putint(d.day);
        uart_putc('/');
        uart_putint(d.month);
        uart_putc('/');
        uart_putint(d.year);
        if (d.is_bc) uart_puts("BC");
        checksum = checksum * 131 + d.year * 17 + d.month * 5 + d.day + d.is_bc;
    }
    uart_putc('\n');
    return checksum & 0x7FFFFFFF;
}
#endif
