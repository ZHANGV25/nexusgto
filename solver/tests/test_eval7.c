/*
 * test_eval7.c - eval7 against eval7_by_fives, its 21-combination reference.
 *
 * Compares every 61st of the C(52,7) = 133,784,560 seven-card sets, in a card
 * order that changes from set to set, and requires every hand category to
 * appear. `build/test_eval7 1` compares all of them (under a minute).
 */
#include <stdio.h>
#include <stdlib.h>
#include "hand_eval.h"

int main(int argc, char **argv) {
    int step = argc > 1 ? atoi(argv[1]) : 61;
    if (step < 1) return 2;
    poker_eval5_table_init();   /* only the reference reads it */

    long long sets = 0, compared = 0, bad = 0;
    long long seen[HC_STRAIGHT_FLUSH + 1] = {0};
    int c[7];
    for (c[6] = 6; c[6] < 52; c[6]++)
    for (c[5] = 5; c[5] < c[6]; c[5]++)
    for (c[4] = 4; c[4] < c[5]; c[4]++)
    for (c[3] = 3; c[3] < c[4]; c[3]++)
    for (c[2] = 2; c[2] < c[3]; c[2]++)
    for (c[1] = 1; c[1] < c[2]; c[1]++)
    for (c[0] = 0; c[0] < c[1]; c[0]++) {
        if (sets++ % step) continue;
        int cards[7];
        for (int i = 0; i < 7; i++) cards[i] = c[(i * 3 + compared) % 7];
        uint32_t got = eval7(cards), want = eval7_by_fives(cards);
        seen[want >> 20]++;
        compared++;
        if (got != want && bad++ < 10)
            fprintf(stderr, "FAIL %d %d %d %d %d %d %d: got %x, want %x\n",
                    c[0], c[1], c[2], c[3], c[4], c[5], c[6], got, want);
    }
    for (int category = HC_HIGH_CARD; category <= HC_STRAIGHT_FLUSH; category++)
        if (!seen[category]) {
            fprintf(stderr, "FAIL: no hand of category %d was compared\n", category);
            bad++;
        }
    if (sets != 133784560LL || bad) {
        fprintf(stderr, "FAIL: %lld sets, %lld compared, %lld bad\n", sets, compared, bad);
        return 1;
    }
    printf("PASS: eval7 == best of 21 five-card hands over %lld sets\n", compared);
    return 0;
}
