/**
 * card_abstraction_ochs.c — OCHS (Johanson 2013, AAMAS) clustering + IO.
 *
 * Companion to card_abstraction.c. Holds the OCHS
 * opponent-cluster machinery: 169-class representatives, hand->class mapping,
 * 1-D k-means over the 169 preflop EHS values, cluster save/load, and the
 * river OCHS feature computation (ca_river_ochs_features).
 *
 * Compiled into the SAME shared libraries as card_abstraction.c. Shares the
 * EhsPair struct + ca_cmp_ehs comparator via card_abstraction.h. The three
 * helpers (ochs_build_class_reps, ochs_hand_to_class, ochs_kmeans_1d) stay
 * file-static here.
 */

#include "card_abstraction.h"
#include "hand_eval.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

/* ── OCHS (Johanson 2013, AAMAS) ─────────────────────────────────── */

/* Build a class_to_rep[169][2] table for a representative (c0, c1) of each
 * of the 169 classes. Matches ca_preflop_classes ordering. */
static void ochs_build_class_reps(int class_reps[169][2]) {
    int n = 0;
    for (int r0 = 12; r0 >= 0; r0--) {
        for (int r1 = r0; r1 >= 0; r1--) {
            if (r0 == r1) {
                class_reps[n][0] = MAKE_CARD(r0, 0);
                class_reps[n][1] = MAKE_CARD(r1, 1);
                n++;
            } else {
                /* suited */
                class_reps[n][0] = MAKE_CARD(r0, 0);
                class_reps[n][1] = MAKE_CARD(r1, 0);
                n++;
                /* offsuit */
                class_reps[n][0] = MAKE_CARD(r0, 0);
                class_reps[n][1] = MAKE_CARD(r1, 1);
                n++;
            }
        }
    }
}

/* Class index (0-168) of ranks hi >= lo, in ca_preflop_classes order: ranks
 * from the ace down, each row a pair and then (suited, offsuit) for every lower
 * rank. The 12 - hi rows above hold 169 - (hi + 1)^2 classes. */
static int ochs_rank_class(int hi, int lo, int suited) {
    int row = 169 - (hi + 1) * (hi + 1);
    if (hi == lo) return row;
    return row + 2 * (hi - lo) - (suited ? 1 : 0);
}

/* 1-D k-means on scalars (used to cluster the 169 preflop EHS values).
 * Percentile-seeded, L2 distance. */
static int ochs_kmeans_1d(const float *values, int n, int k, int n_iters,
                           int *labels_out) {
    if (n <= 0 || k <= 0) return 0;
    if (k > n) k = n;

    /* Percentile seed on sorted values */
    EhsPair *sorted = (EhsPair*)malloc(n * sizeof(EhsPair));
    for (int i = 0; i < n; i++) { sorted[i].idx = i; sorted[i].ehs = values[i]; }
    qsort(sorted, n, sizeof(EhsPair), ca_cmp_ehs);

    float *centroids = (float*)malloc(k * sizeof(float));
    for (int c = 0; c < k; c++) {
        int si = (int)((float)c / k * n);
        if (si >= n) si = n - 1;
        centroids[c] = sorted[si].ehs;
    }
    free(sorted);

    int *counts = (int*)calloc(k, sizeof(int));
    float *sums = (float*)calloc(k, sizeof(float));

    for (int it = 0; it < n_iters; it++) {
        memset(counts, 0, k * sizeof(int));
        memset(sums, 0, k * sizeof(float));
        for (int i = 0; i < n; i++) {
            float v = values[i];
            int best = 0;
            float best_d = (v - centroids[0]) * (v - centroids[0]);
            for (int c = 1; c < k; c++) {
                float d = (v - centroids[c]) * (v - centroids[c]);
                if (d < best_d) { best_d = d; best = c; }
            }
            labels_out[i] = best;
            counts[best]++;
            sums[best] += v;
        }
        for (int c = 0; c < k; c++)
            if (counts[c] > 0) centroids[c] = sums[c] / counts[c];
    }

    /* Renumber clusters so that lower centroid -> lower label. Stabilizes
     * output across runs and makes "bottom cluster = weakest" meaningful. */
    int *order = (int*)malloc(k * sizeof(int));
    for (int c = 0; c < k; c++) order[c] = c;
    for (int i = 1; i < k; i++) {
        int key = order[i];
        float key_v = centroids[key];
        int j = i - 1;
        while (j >= 0 && centroids[order[j]] > key_v) { order[j+1] = order[j]; j--; }
        order[j+1] = key;
    }
    int *remap = (int*)malloc(k * sizeof(int));
    for (int c = 0; c < k; c++) remap[order[c]] = c;
    for (int i = 0; i < n; i++) labels_out[i] = remap[labels_out[i]];

    int actual = 0;
    for (int c = 0; c < k; c++) if (counts[c] > 0) actual++;

    free(order); free(remap); free(centroids); free(counts); free(sums);
    return actual;
}

int ca_compute_ochs_clusters(
    int num_opponent_clusters,
    int ehs_samples,
    int cluster_map[169]
) {
    if (num_opponent_clusters <= 0 || num_opponent_clusters > 169) return -1;
    if (ehs_samples <= 0) ehs_samples = 2000;

    int class_reps[169][2];
    ochs_build_class_reps(class_reps);

    /* Compute all-in EHS for each class: MC over random opponent hand + random
     * 5-card board, 0 board cards given. Fixed seed for determinism.
     * Pass a dummy board pointer (len=0 means it won't be read) to avoid
     * any compilers flagging a NULL memcpy src. */
    int dummy_board[1] = {0};
    float ehs_169[169];
    for (int cls = 0; cls < 169; cls++) {
        int hand[1][2] = {{ class_reps[cls][0], class_reps[cls][1] }};
        float e;
        ca_compute_ehs(dummy_board, 0, (const int(*)[2])hand, 1, ehs_samples, &e);
        ehs_169[cls] = e;
    }

    int labels[169];
    int actual = ochs_kmeans_1d(ehs_169, 169, num_opponent_clusters, 50, labels);
    for (int i = 0; i < 169; i++) cluster_map[i] = labels[i];
    return actual;
}

#define OCHS_MAGIC "OCHS"
#define OCHS_VERSION 1

int ca_save_ochs_clusters(const char *path, int num_clusters,
                          const int cluster_map[169]) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    int version = OCHS_VERSION;
    int k = num_clusters;
    int count = 169;
    int ok = 1;
    if (fwrite(OCHS_MAGIC, 1, 4, f) != 4) ok = 0;
    if (ok && fwrite(&version, sizeof(int), 1, f) != 1) ok = 0;
    if (ok && fwrite(&k, sizeof(int), 1, f) != 1) ok = 0;
    if (ok && fwrite(&count, sizeof(int), 1, f) != 1) ok = 0;
    if (ok && fwrite(cluster_map, sizeof(int), 169, f) != 169) ok = 0;
    fclose(f);
    return ok ? 0 : -1;
}

int ca_load_ochs_clusters(const char *path, int cluster_map[169]) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    char magic[4];
    int version = 0, k = 0, count = 0;
    int ok = 1;
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, OCHS_MAGIC, 4) != 0) ok = 0;
    if (ok && fread(&version, sizeof(int), 1, f) != 1) ok = 0;
    if (ok && version != OCHS_VERSION) ok = 0;
    if (ok && fread(&k, sizeof(int), 1, f) != 1) ok = 0;
    if (ok && fread(&count, sizeof(int), 1, f) != 1) ok = 0;
    if (ok && count != 169) ok = 0;
    if (ok && fread(cluster_map, sizeof(int), 169, f) != 169) ok = 0;
    fclose(f);
    return ok ? k : -1;
}

/* Opponent hands on one river board, grouped by what decides their strength.
 *
 * A hand that completes no flush is as strong as its two ranks, so all of its
 * suits share one evaluation (91 rank pairs). Hands that complete a flush are
 * listed one by one. At most one suit can make a flush on a 5-card board. */
typedef struct {
    uint32_t strength;
    int cluster_suited, cluster_offsuit;
    uint8_t hi, lo;
} OchsRankPair;

typedef struct {
    uint32_t strength;
    int cluster;
    uint8_t c0, c1;
} OchsFlushHand;

typedef struct {
    uint8_t live[13];            /* suits of each rank not on the board */
    uint8_t suited_mask;         /* suits whose suited hands are not flushes */
    uint8_t offsuit_mask;        /* suits an offsuit non-flush hand may use */
    int n_pairs, n_flush;
    OchsRankPair pairs[91];
    OchsFlushHand flush[1081];
} OchsRiverBoard;

static const uint8_t ochs_popcount4[16] = {
    0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4
};

static void ochs_river_board(const int *board, const int *cluster_of_169,
                             OchsRiverBoard *b) {
    uint64_t board_key = 0, rank_key = 0;
    int on_board[13] = {0}, suit_count[4] = {0};
    for (int r = 0; r < 13; r++) b->live[r] = 0xF;
    for (int i = 0; i < 5; i++) {
        int r = CARD_RANK(board[i]), suit = CARD_SUIT(board[i]);
        board_key += poker_card_key(board[i]);
        /* rank_key: copies of a rank go to lanes 0, 1, ... with no suit
         * counts, so eval7_key sees the ranks and never a flush. */
        rank_key += (uint64_t)1 << (16 * on_board[r] + r);
        on_board[r]++;
        suit_count[suit]++;
        b->live[r] &= (uint8_t)~(1u << suit);
    }
    int flush_suit = 0;
    for (int s = 1; s < 4; s++)
        if (suit_count[s] > suit_count[flush_suit]) flush_suit = s;
    int need = 5 - suit_count[flush_suit];   /* hole cards that make a flush */
    uint8_t others = (uint8_t)(0xF & ~(1u << flush_suit));
    b->suited_mask = need <= 0 ? 0 : (need <= 2 ? others : 0xF);
    b->offsuit_mask = need <= 0 ? 0 : (need == 1 ? others : 0xF);

    b->n_pairs = 0;
    for (int hi = 12; hi >= 0 && need > 0; hi--) {
        for (int lo = hi; lo >= 0; lo--) {
            if (on_board[hi] + 1 + (hi == lo) > 4 || on_board[lo] + 1 > 4) continue;
            uint64_t key = rank_key
                + ((uint64_t)1 << (16 * on_board[hi] + hi))
                + ((uint64_t)1 << (16 * (on_board[lo] + (hi == lo)) + lo));
            OchsRankPair *q = &b->pairs[b->n_pairs++];
            q->strength = eval7_key(key);
            q->cluster_suited = cluster_of_169[ochs_rank_class(hi, lo, 1)];
            q->cluster_offsuit = cluster_of_169[ochs_rank_class(hi, lo, 0)];
            q->hi = (uint8_t)hi;
            q->lo = (uint8_t)lo;
        }
    }

    b->n_flush = 0;
    if (need > 2) return;
    int cards[47], n = 0;
    for (int c = 0; c < 52; c++) {
        if (!(b->live[CARD_RANK(c)] & (1u << CARD_SUIT(c)))) continue;
        if (need == 2 && CARD_SUIT(c) != flush_suit) continue;
        cards[n++] = c;
    }
    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            int c0 = cards[i], c1 = cards[j];
            int s0 = CARD_SUIT(c0), s1 = CARD_SUIT(c1);
            if ((s0 == flush_suit) + (s1 == flush_suit) < need) continue;
            OchsFlushHand *f = &b->flush[b->n_flush++];
            f->strength = eval7_key(board_key + poker_card_key(c0) + poker_card_key(c1));
            f->cluster = cluster_of_169[
                ochs_rank_class(CARD_RANK(c1), CARD_RANK(c0), s0 == s1)];
            f->c0 = (uint8_t)c0;
            f->c1 = (uint8_t)c1;
        }
    }
}

int ca_river_ochs_features(
    const int *board, int num_board,
    const int hands[][2], int num_hands,
    const int *ochs_cluster_of_169,
    int num_clusters,
    float *features  /* [num_hands * num_clusters] */
) {
    if (num_board != 5 || num_hands <= 0 || num_clusters <= 0) return -1;
    if (!board || !hands || !ochs_cluster_of_169 || !features) return -1;

    OchsRiverBoard b;
    ochs_river_board(board, ochs_cluster_of_169, &b);

    /* Per cluster: opponent hands, and twice the hero's equity against them
     * (win 2, tie 1), so the sums stay whole numbers. */
    int *cnt = (int*)malloc((size_t)num_clusters * 2 * sizeof(int));
    if (!cnt) return -1;
    int *twice_eq = cnt + num_clusters;

    for (int h = 0; h < num_hands; h++) {
        int hc0 = hands[h][0], hc1 = hands[h][1];
        int hero7[7] = {board[0], board[1], board[2], board[3], board[4],
                        hc0, hc1};
        uint32_t hero_str = eval7(hero7);
        uint8_t live[13];
        memcpy(live, b.live, sizeof(live));
        live[CARD_RANK(hc0)] &= (uint8_t)~(1u << CARD_SUIT(hc0));
        live[CARD_RANK(hc1)] &= (uint8_t)~(1u << CARD_SUIT(hc1));
        memset(cnt, 0, (size_t)num_clusters * 2 * sizeof(int));

        for (int i = 0; i < b.n_pairs; i++) {
            const OchsRankPair *q = &b.pairs[i];
            int score = hero_str > q->strength ? 2 : (hero_str == q->strength);
            int hi = live[q->hi] & b.offsuit_mask, lo = live[q->lo] & b.offsuit_mask;
            int offsuit;
            if (q->hi == q->lo) {
                int n = ochs_popcount4[hi];
                offsuit = n * (n - 1) / 2;
            } else {
                offsuit = ochs_popcount4[hi] * ochs_popcount4[lo]
                          - ochs_popcount4[hi & lo];
                int suited = ochs_popcount4[live[q->hi] & live[q->lo] & b.suited_mask];
                int cl = q->cluster_suited;
                if (cl >= 0 && cl < num_clusters) {
                    cnt[cl] += suited;
                    twice_eq[cl] += suited * score;
                }
            }
            int cl = q->cluster_offsuit;
            if (cl >= 0 && cl < num_clusters) {
                cnt[cl] += offsuit;
                twice_eq[cl] += offsuit * score;
            }
        }
        for (int i = 0; i < b.n_flush; i++) {
            const OchsFlushHand *f = &b.flush[i];
            if (f->c0 == hc0 || f->c0 == hc1 || f->c1 == hc0 || f->c1 == hc1) continue;
            if (f->cluster < 0 || f->cluster >= num_clusters) continue;
            cnt[f->cluster]++;
            twice_eq[f->cluster] += hero_str > f->strength ? 2 : (hero_str == f->strength);
        }

        float *out = features + (size_t)h * num_clusters;
        for (int c = 0; c < num_clusters; c++) {
            out[c] = (cnt[c] > 0) ? (float)(0.5 * twice_eq[c] / cnt[c]) : 0.5f;
        }
    }

    free(cnt);
    return 0;
}
