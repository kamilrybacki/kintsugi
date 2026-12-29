// Asks a model about all rows, over and over. Prints nanoseconds per answer and then the answers.
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

int ask(const float *x);

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return 1e9 * t.tv_sec + t.tv_nsec;
}

int main(int count, char **words) {
    int rows = atoi(words[2]), width = atoi(words[3]), passes = atoi(words[4]);
    float *x = malloc(sizeof(float) * rows * width);
    FILE *file = fopen(words[1], "rb");
    if (count < 5 || !file || fread(x, sizeof(float), (size_t)rows * width, file) != (size_t)rows * width) return 1;
    double best = 1e30;
    volatile int sink = 0;
    for (int pass = 0; pass < passes; pass++) {
        int sum = 0;
        double start = now();
        for (int i = 0; i < rows; i++) sum += ask(x + (size_t)i * width);
        double took = (now() - start) / rows;
        sink += sum;
        if (took < best) best = took;
    }
    printf("%.2f\n", best);
    for (int i = 0; i < rows; i++) printf("%d\n", ask(x + (size_t)i * width));
    return 0;
}
