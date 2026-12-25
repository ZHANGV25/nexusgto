/*
 * test_ochs_features.c - ca_river_ochs_features against the direct count.
 *
 * The library groups opponent hands by rank pair and lists only the flushes.
 * The reference here walks all 990 opponent hands one by one. Both must give
 * the same floats on boards with 2, 3, 4 and 5 cards of one suit, paired
 * boards and quads, with 8 and 16 clusters.
 */
#include <stdio.h>
#include <string.h>
#include "card_abstraction.h"
#include "hand_eval.h"

#define MAX_CLUSTERS 16
#define HANDS_PER_BOARD 60

static uint64_t rng = 88172645463325252ULL;

static int rng_int(int n) {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return (int)(rng % (uint64_t)n);
}

/* 169 classes: ranks from the ace down, a pair, then (suited, offsuit) for
 * every lower rank. */
static int hand_class(int c0, int c1) {
    int hi = CARD_RANK(c0), lo = CARD_RANK(c1), index = 0;
    if (hi < lo) { int t = hi; hi = lo; lo = t; }
    for (int r = 12; r >= 0; r--) {
        if (r == hi && r == lo) return index;
        index++;
        for (int s = r - 1; s >= 0; s--) {
            if (r == hi && s == lo) return index + (CARD_SUIT(c0) != CARD_SUIT(c1));
            index += 2;
        }
    }
    return -1;
}

static void direct_count(const int board[5], const int hero[2],
                         const int cluster_of_169[169], int num_clusters, float *out) {
    int cards[7] = {board[0], board[1], board[2], board[3], board[4], hero[0], hero[1]};
    uint64_t used = 0;
    for (int i = 0; i < 7; i++) used |= 1ULL << cards[i];
    uint32_t hero_strength = eval7_by_fives(cards);
    double equity[MAX_CLUSTERS] = {0.0};
    int count[MAX_CLUSTERS] = {0};
    for (int a = 0; a < 52; a++) {
        for (int b = a + 1; b < 52; b++) {
            if ((used >> a & 1) || (used >> b & 1)) continue;
            int cluster = cluster_of_169[hand_class(a, b)];
            if (cluster < 0) continue;
            cards[5] = a;
            cards[6] = b;
            uint32_t s = eval7_by_fives(cards);
            count[cluster]++;
            equity[cluster] += hero_strength > s ? 1.0 : (hero_strength == s ? 0.5 : 0.0);
        }
    }
    for (int c = 0; c < num_clusters; c++)
        out[c] = count[c] ? (float)(equity[c] / count[c]) : 0.5f;
}

/* Shapes 3, 4, 5: that many board cards share a suit. 6: a board pair or
 * better. 7: quads. Anything else is random. */
static uint64_t deal_board(int shape, int board[5]) {
    uint64_t used = 0;
    int suit = rng_int(4);
    for (int i = 0; i < 5;) {
        int card = rng_int(52);
        if (shape >= 3 && shape <= 5 && i < shape) card = MAKE_CARD(CARD_RANK(card), suit);
        if (shape == 6 && i == 1) card = MAKE_CARD(CARD_RANK(board[0]), CARD_SUIT(card));
        if (shape == 7 && i > 0 && i < 4) card = MAKE_CARD(CARD_RANK(board[0]), CARD_SUIT(card));
        if (used >> card & 1) continue;
        used |= 1ULL << card;
        board[i++] = card;
    }
    return used;
}

int main(void) {
    poker_eval5_table_init();   /* only the reference reads it */
    int compared = 0, bad = 0;
    for (int trial = 0; trial < 64; trial++) {
        int num_clusters = trial % 3 ? 8 : 16;
        int cluster_of_169[169];
        for (int i = 0; i < 169; i++) cluster_of_169[i] = rng_int(num_clusters);
        if (trial % 5 == 0) cluster_of_169[rng_int(169)] = -1;

        int board[5], hands[HANDS_PER_BOARD][2];
        uint64_t used = deal_board(trial % 8, board);
        for (int h = 0; h < HANDS_PER_BOARD;) {
            int a = rng_int(52), b = rng_int(52);
            if (a == b || (used >> a & 1) || (used >> b & 1)) continue;
            hands[h][0] = a;
            hands[h++][1] = b;
        }
        float got[HANDS_PER_BOARD * MAX_CLUSTERS];
        if (ca_river_ochs_features(board, 5, (const int(*)[2])hands, HANDS_PER_BOARD,
                                   cluster_of_169, num_clusters, got) != 0) {
            fprintf(stderr, "FAIL: ca_river_ochs_features returned an error\n");
            return 1;
        }
        for (int h = 0; h < HANDS_PER_BOARD; h++) {
            float want[MAX_CLUSTERS];
            direct_count(board, hands[h], cluster_of_169, num_clusters, want);
            compared++;
            if (memcmp(want, got + h * num_clusters, (size_t)num_clusters * sizeof(float))
                && bad++ < 10)
                fprintf(stderr, "FAIL: board %d %d %d %d %d, hand %d %d\n", board[0],
                        board[1], board[2], board[3], board[4], hands[h][0], hands[h][1]);
        }
    }
    if (bad) {
        fprintf(stderr, "FAIL: %d of %d hands differ\n", bad, compared);
        return 1;
    }
    printf("PASS: river features match the direct count for %d hands\n", compared);
    return 0;
}
