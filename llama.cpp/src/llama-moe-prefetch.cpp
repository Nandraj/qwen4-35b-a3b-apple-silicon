#include "llama-moe-prefetch.h"

#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

namespace {

constexpr int MAX_LAYERS = 256;
constexpr int MAX_T      = 4;

struct layer_info {
    ggml_tensor * t[MAX_T] = {};
    int           n        = 0;
};

struct range { const char * p; size_t n; };

struct state {
    layer_info layers[MAX_LAYERS];

    bool stats = false;
    bool dry   = false;
    int  extra = 4;

    // worker pool
    std::mutex              mu;
    std::condition_variable cv;
    std::deque<range>       q;
    std::vector<std::thread> workers;
    bool                    stop = false;

    // stats
    std::mutex            smu;
    std::vector<int32_t>  pred[MAX_LAYERS];   // last predicted ids of the last token, per layer
    std::atomic<uint64_t> hit{0}, tot{0}, bytes{0};
    std::atomic<uint64_t> calls{0};

    void worker() {
        const size_t page = (size_t) getpagesize();
        for (;;) {
            range r;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return stop || !q.empty(); });
                if (stop && q.empty()) return;
                r = q.front(); q.pop_front();
            }
            // fault the pages in; the kernel clusters the reads. Plain reads: weights are never written.
            volatile char sink = 0;
            for (size_t o = 0; o < r.n; o += page) sink ^= r.p[o];
            (void) sink;
        }
    }

    state() {
        const char * e = getenv("LLAMA_MOE_PREFETCH_EXTRA");   if (e) extra = atoi(e);
        const char * s = getenv("LLAMA_MOE_PREFETCH_STATS");   stats = s && atoi(s);
        const char * d = getenv("LLAMA_MOE_PREFETCH_DRY");     dry = d && atoi(d);
        const char * t = getenv("LLAMA_MOE_PREFETCH_THREADS"); int nt = t ? atoi(t) : 4;
        for (int i = 0; i < nt; i++) workers.emplace_back([this] { worker(); });
    }

    ~state() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_all();
        for (auto & w : workers) w.join();
        if (stats) report();
    }

    void report() {
        const uint64_t tot_ = tot.load();
        fprintf(stderr, "[moe-prefetch] predicted-in-actual: %llu/%llu = %.1f%% | prefetched %.2f GiB\n",
                (unsigned long long) hit.load(), (unsigned long long) tot_,
                tot_ ? 100.0 * hit.load() / tot_ : 0.0, bytes.load() / 1073741824.0);
    }
};

state & st() { static state s; return s; }

bool env_on() {
    static const bool on = [] { const char * e = getenv("LLAMA_MOE_PREFETCH"); return e && atoi(e) != 0; }();
    return on;
}

int layer_of(const ggml_tensor * t, const char * prefix) {
    const size_t n = strlen(prefix);
    if (strncmp(t->name, prefix, n) != 0 || t->name[n] != '-') return -1;
    return atoi(t->name + n + 1);
}

} // namespace

bool llama_moe_prefetch_enabled() { return env_on(); }
int  llama_moe_prefetch_extra()   { return st().extra; }
bool llama_moe_prefetch_stats()   { return env_on() && st().stats; }

void llama_moe_prefetch_register(int il, ggml_tensor * a, ggml_tensor * b, ggml_tensor * c, ggml_tensor * d) {
    if (!env_on() || il < 0 || il >= MAX_LAYERS) return;
    auto & L = st().layers[il];
    L.n = 0;
    for (ggml_tensor * t : { a, b, c, d }) {
        // only host memory can be faulted in by touching it (mmap'd or malloc'd experts)
        if (t && t->buffer && t->data && ggml_backend_buffer_is_host(t->buffer) && L.n < MAX_T) L.t[L.n++] = t;
    }
}

bool llama_moe_prefetch_cb(struct ggml_tensor * t, bool ask, void * /*user_data*/) {
    const bool is_spec = strncmp(t->name, "spec_topk", 9) == 0;
    const bool is_real = !is_spec && st().stats && strncmp(t->name, "ffn_moe_topk", 12) == 0;
    if (ask) return is_spec || is_real;

    auto & S = st();
    const int il = layer_of(t, is_spec ? "spec_topk" : "ffn_moe_topk");
    if (il < 0 || il >= MAX_LAYERS) return true;

    const int64_t k  = t->ne[0];
    const int64_t nt = t->ne[1];
    std::vector<int32_t> ids((size_t) (k * nt));
    ggml_backend_tensor_get(t, ids.data(), 0, ids.size() * sizeof(int32_t));

    if (is_spec) {
        const layer_info & L = S.layers[il];
        for (int j = 0; j < (S.dry ? 0 : L.n); j++) {
            ggml_tensor * w = L.t[j];
            const size_t slice = w->nb[2];
            for (int32_t e : ids) {
                if (e < 0 || e >= w->ne[2]) continue;
                const char * p = (const char *) w->data + (size_t) e * slice;
                {
                    std::lock_guard<std::mutex> lk(S.mu);
                    S.q.push_back({ p, slice });
                }
                S.bytes += slice;
            }
        }
        S.cv.notify_all();
        if (S.stats) {
            std::lock_guard<std::mutex> lk(S.smu);
            S.pred[il] = ids;   // keep the last token's prediction for the stats comparison
        }
    } else {
        std::lock_guard<std::mutex> lk(S.smu);
        const auto & P = S.pred[il];
        if (!P.empty() && (int64_t) P.size() >= k * nt) {
            for (int64_t i = 0; i < k * nt; i++) {
                const int64_t tok = i / k;
                const size_t  pk  = (size_t) (P.size() / nt);   // predicted width per token
                bool found = false;
                for (size_t j = 0; j < pk; j++) found |= P[(size_t) tok * pk + j] == ids[i];
                S.hit += found;
                S.tot++;
            }
        }
        if (il == 0 && (++S.calls % 64) == 0) S.report();
    }
    return true;
}
