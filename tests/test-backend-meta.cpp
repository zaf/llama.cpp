// Tests the meta backend all_gather op for tensor parallelism.
// The CPU device serves as the simple devices, so the test runs on every build.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <vector>

static const int64_t N_VOCAB  = 8;
static const int64_t N_EMBD   = 4;
static const int64_t N_TOKENS = 8;
static const int64_t N_TOP    = 2;

struct test_split_ctx {
    const ggml_tensor * w_out; // [N_EMBD, N_VOCAB], split along axis 1
    const ggml_tensor * w_chk; // [N_VOCAB, N_VOCAB], split along axis 1
    const ggml_tensor * w_seg; // [N_EMBD, 2*N_VOCAB], split along axis 1 in two segments
    const ggml_tensor * w_one; // [N_EMBD, N_VOCAB], all rows on the last device
    size_t              n_devs;
    int64_t             ne[N_VOCAB]; // rows of each device
};

// the weights are split along their output dim, the activations are replicated
static ggml_backend_meta_split_state test_get_split_state(const ggml_tensor * tensor, void * userdata) {
    const test_split_ctx * ctx = (const test_split_ctx *) userdata;
    if (tensor == ctx->w_out || tensor == ctx->w_chk) {
        ggml_backend_meta_split_state ret = {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1};
        for (size_t j = 0; j < ctx->n_devs; j++) {
            ret.ne[j] = ctx->ne[j];
        }
        return ret;
    }
    if (tensor == ctx->w_seg) {
        ggml_backend_meta_split_state ret = {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1, 1}, 2};
        for (size_t seg = 0; seg < 2; seg++) {
            for (size_t j = 0; j < ctx->n_devs; j++) {
                ret.ne[seg*ctx->n_devs + j] = ctx->ne[j];
            }
        }
        return ret;
    }
    if (tensor == ctx->w_one) {
        // all rows on the last device: the meta backend assigns the data to a single device (NONE)
        ggml_backend_meta_split_state ret = {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1};
        ret.ne[ctx->n_devs - 1] = N_VOCAB;
        return ret;
    }
    return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
}

// dst[i + t*ne1] = sum_j w[j + i*ne0] * x[j + t*ne0]
static std::vector<float> mul_mat_ref(const std::vector<float> & w, int64_t ne0, int64_t ne1, const std::vector<float> & x, int64_t n_tokens) {
    std::vector<float> dst((size_t) (ne1*n_tokens), 0.0f);
    for (int64_t t = 0; t < n_tokens; t++) {
        for (int64_t i = 0; i < ne1; i++) {
            float sum = 0.0f;
            for (int64_t j = 0; j < ne0; j++) {
                sum += w[(size_t) (j + i*ne0)] * x[(size_t) (j + t*ne0)];
            }
            dst[(size_t) (i + t*ne1)] = sum;
        }
    }
    return dst;
}

static void check_close(const char * name, const std::vector<float> & got, const std::vector<float> & ref) {
    GGML_ASSERT(got.size() == ref.size());
    float max_diff = 0.0f;
    for (size_t i = 0; i < got.size(); i++) {
        max_diff = std::max(max_diff, std::fabs(got[i] - ref[i]));
    }
    if (max_diff > 1e-4f) {
        fprintf(stderr, "%s: max diff = %f\n", name, max_diff);
        GGML_ABORT("wrong result");
    }
}

static void test_all_gather(const ggml_backend_dev_t * devs, const size_t n_devs) {
    std::vector<float> w_out_data((size_t) (N_EMBD*N_VOCAB));
    std::vector<float> w_chk_data((size_t) (N_VOCAB*N_VOCAB));
    std::vector<float> w_seg_data((size_t) (N_EMBD*2*N_VOCAB));
    std::vector<float> w_one_data((size_t) (N_EMBD*N_VOCAB));
    std::vector<float> inp_data((size_t) (N_EMBD*N_TOKENS));
    for (size_t i = 0; i < w_out_data.size(); i++) {
        w_out_data[i] = 0.01f*float((int) (i*7 % 23)) - 0.09f;
    }
    for (size_t i = 0; i < w_chk_data.size(); i++) {
        w_chk_data[i] = 0.01f*float((int) (i*5 % 17)) - 0.07f;
    }
    for (size_t i = 0; i < w_seg_data.size(); i++) {
        w_seg_data[i] = 0.01f*float((int) (i*11 % 19)) - 0.08f;
    }
    for (size_t i = 0; i < w_one_data.size(); i++) {
        w_one_data[i] = 0.01f*float((int) (i*13 % 29)) - 0.14f;
    }
    for (size_t i = 0; i < inp_data.size(); i++) {
        inp_data[i] = 0.1f*std::sin(0.7f*(float) i + 0.3f) - 0.4f;
    }

    // the meta device cache keeps the userdata pointer, keep it alive for the rest of the process
    static test_split_ctx split_ctx_storage[4];
    GGML_ASSERT(n_devs <= sizeof(split_ctx_storage)/sizeof(split_ctx_storage[0]));
    test_split_ctx & split_ctx = split_ctx_storage[n_devs - 1];
    split_ctx = {};
    split_ctx.n_devs = n_devs;
    for (size_t j = 0; j < n_devs; j++) {
        split_ctx.ne[j] = N_VOCAB/n_devs + (j < N_VOCAB % n_devs ? 1 : 0);
    }
    if (n_devs == 3) {
        // uneven split with a zero-sized shard on device 1
        split_ctx.ne[0] = 3; split_ctx.ne[1] = 0; split_ctx.ne[2] = 5;
    } else if (n_devs == 4) {
        split_ctx.ne[0] = 1; split_ctx.ne[1] = 2; split_ctx.ne[2] = 0; split_ctx.ne[3] = 5;
    }

    ggml_backend_dev_t meta_dev = ggml_backend_meta_device(const_cast<ggml_backend_dev_t *>(devs), n_devs,
            test_get_split_state, &split_ctx);
    ggml_backend_ptr meta_backend(ggml_backend_dev_init(meta_dev, nullptr));
    GGML_ASSERT(meta_backend != nullptr);
    ggml_backend_buffer_type_t meta_buft = ggml_backend_dev_buffer_type(meta_dev);

    // the weights and the input live in the meta buffer
    ggml_init_params params_weights = {
        /*.mem_size   =*/ 6*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_weights(ggml_init(params_weights));

    ggml_tensor * w_out = ggml_new_tensor_2d(ctx_weights.get(), GGML_TYPE_F32, N_EMBD,  N_VOCAB);
    ggml_tensor * w_chk = ggml_new_tensor_2d(ctx_weights.get(), GGML_TYPE_F32, N_VOCAB, N_VOCAB);
    ggml_tensor * w_seg = ggml_new_tensor_2d(ctx_weights.get(), GGML_TYPE_F32, N_EMBD,  2*N_VOCAB);
    ggml_tensor * w_one = ggml_new_tensor_2d(ctx_weights.get(), GGML_TYPE_F32, N_EMBD,  N_VOCAB);
    ggml_tensor * inp   = ggml_new_tensor_2d(ctx_weights.get(), GGML_TYPE_F32, N_EMBD,  N_TOKENS);
    ggml_set_name(w_out, "w_out");
    ggml_set_name(w_chk, "w_chk");
    ggml_set_name(w_seg, "w_seg");
    ggml_set_name(w_one, "w_one");
    ggml_set_name(inp,   "inp");
    split_ctx.w_out = w_out;
    split_ctx.w_chk = w_chk;
    split_ctx.w_seg = w_seg;
    split_ctx.w_one = w_one;

    ggml_backend_buffer_ptr buf_weights(ggml_backend_alloc_ctx_tensors_from_buft(ctx_weights.get(), meta_buft));
    GGML_ASSERT(buf_weights != nullptr);

    ggml_backend_tensor_set(w_out, w_out_data.data(), 0, ggml_nbytes(w_out));
    ggml_backend_tensor_set(w_chk, w_chk_data.data(), 0, ggml_nbytes(w_chk));
    ggml_backend_tensor_set(w_seg, w_seg_data.data(), 0, ggml_nbytes(w_seg));
    ggml_backend_tensor_set(w_one, w_one_data.data(), 0, ggml_nbytes(w_one));
    ggml_backend_tensor_set(inp,   inp_data.data(),   0, ggml_nbytes(inp));

    // the logits of the mul_mat are split along the vocabulary, like the lm_head of a model
    ggml_init_params params_graph = {
        /*.mem_size   =*/ 64*ggml_tensor_overhead() + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx(ggml_init(params_graph));
    ggml_cgraph * gf = ggml_new_graph(ctx.get());

    ggml_tensor * logits     = ggml_mul_mat(ctx.get(), w_out, inp);           // [N_VOCAB, N_TOKENS], split along axis 0
    ggml_tensor * gathered   = ggml_all_gather(ctx.get(), logits);            // full logits on every device
    ggml_tensor * top        = ggml_top_k(ctx.get(), gathered, N_TOP);        // [N_TOP, N_TOKENS], unordered
    ggml_tensor * chk        = ggml_mul_mat(ctx.get(), w_chk, gathered);      // reads all values on every device
    ggml_tensor * gathered_w = ggml_all_gather(ctx.get(), w_out);             // axis 1 split source
    ggml_tensor * chk_w      = ggml_mul_mat(ctx.get(), w_out, gathered_w);    // [N_VOCAB, N_VOCAB]
    ggml_tensor * gathered_s = ggml_all_gather(ctx.get(), w_seg);             // axis 1 split in two segments
    ggml_tensor * chk_s      = ggml_mul_mat(ctx.get(), w_out, gathered_s);    // [N_VOCAB, 2*N_VOCAB]
    ggml_tensor * gathered_m = ggml_all_gather(ctx.get(), inp);               // replicated source
    ggml_tensor * chk_m      = ggml_mul_mat(ctx.get(), w_out, gathered_m);    // [N_VOCAB, N_TOKENS]
    ggml_tensor * one        = ggml_mul_mat(ctx.get(), w_one, inp);           // single device source
    ggml_tensor * gathered_o = ggml_all_gather(ctx.get(), one);
    ggml_tensor * chk_o      = ggml_mul_mat(ctx.get(), w_chk, gathered_o);    // [N_VOCAB, N_TOKENS]
    ggml_tensor * view       = ggml_view_3d(ctx.get(), logits, N_VOCAB, 2, N_TOKENS/4, logits->nb[1], 4*logits->nb[1], 0);
    ggml_tensor * gathered_v = ggml_all_gather(ctx.get(), view);               // strided block-position view
    ggml_tensor * reshaped_v = ggml_reshape_2d(ctx.get(), gathered_v, N_VOCAB, 2*(N_TOKENS/4));
    ggml_tensor * chk_v      = ggml_mul_mat(ctx.get(), w_chk, reshaped_v);    // [N_VOCAB, 2*(N_TOKENS/4)]
    ggml_tensor * soft       = ggml_soft_max(ctx.get(), gathered);
    ggml_tensor * chk_soft   = ggml_mul_mat(ctx.get(), w_chk, soft);          // softmax on every device
    ggml_tensor * vals       = ggml_reshape_2d(ctx.get(),
            ggml_get_rows(ctx.get(), ggml_reshape_3d(ctx.get(), gathered, 1, N_VOCAB, N_TOKENS), top), N_TOP, N_TOKENS);
    ggml_tensor * order      = ggml_argsort(ctx.get(), vals, GGML_SORT_ORDER_DESC);
    ggml_tensor * top_s      = ggml_reshape_2d(ctx.get(),
            ggml_get_rows(ctx.get(), ggml_reshape_3d(ctx.get(), top, 1, N_TOP, N_TOKENS), order), N_TOP, N_TOKENS);
    ggml_tensor * argmax     = ggml_argmax(ctx.get(), gathered);
    ggml_tensor * last       = ggml_all_gather(ctx.get(), inp);               // the gather ends the graph
    ggml_set_output(top);
    ggml_set_output(chk);
    ggml_set_output(chk_w);
    ggml_set_output(chk_s);
    ggml_set_output(chk_m);
    ggml_set_output(chk_o);
    ggml_set_output(chk_v);
    ggml_set_output(chk_soft);
    ggml_set_output(vals);
    ggml_set_output(top_s);
    ggml_set_output(argmax);
    ggml_set_output(last);
    ggml_build_forward_expand(gf, top);
    ggml_build_forward_expand(gf, chk);
    ggml_build_forward_expand(gf, chk_w);
    ggml_build_forward_expand(gf, chk_s);
    ggml_build_forward_expand(gf, chk_m);
    ggml_build_forward_expand(gf, chk_o);
    ggml_build_forward_expand(gf, chk_v);
    ggml_build_forward_expand(gf, chk_soft);
    ggml_build_forward_expand(gf, vals);
    ggml_build_forward_expand(gf, top_s);
    ggml_build_forward_expand(gf, argmax);
    ggml_build_forward_expand(gf, last);

    ggml_backend_ptr cpu_backend(ggml_backend_dev_init(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr));
    GGML_ASSERT(cpu_backend != nullptr);
    ggml_backend_t             backends[2] = { meta_backend.get(), cpu_backend.get() };
    ggml_backend_buffer_type_t bufts[2]    = { meta_buft, ggml_backend_cpu_buffer_type() };
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, bufts, 2, GGML_DEFAULT_GRAPH_SIZE, false, false));

    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), gf));
    GGML_ASSERT(ggml_backend_sched_graph_compute(sched.get(), gf) == GGML_STATUS_SUCCESS);

    std::vector<int32_t> top_data(N_TOP*N_TOKENS);
    ggml_backend_tensor_get(top, top_data.data(), 0, ggml_nbytes(top));

    std::vector<float> chk_data((size_t) (N_VOCAB*N_TOKENS));
    ggml_backend_tensor_get(chk, chk_data.data(), 0, ggml_nbytes(chk));

    std::vector<float> chk_w_data((size_t) (N_VOCAB*N_VOCAB));
    ggml_backend_tensor_get(chk_w, chk_w_data.data(), 0, ggml_nbytes(chk_w));

    std::vector<float> chk_s_data((size_t) (N_VOCAB*2*N_VOCAB));
    ggml_backend_tensor_get(chk_s, chk_s_data.data(), 0, ggml_nbytes(chk_s));

    std::vector<float> chk_m_data((size_t) (N_VOCAB*N_TOKENS));
    ggml_backend_tensor_get(chk_m, chk_m_data.data(), 0, ggml_nbytes(chk_m));

    std::vector<float> chk_o_data((size_t) (N_VOCAB*N_TOKENS));
    ggml_backend_tensor_get(chk_o, chk_o_data.data(), 0, ggml_nbytes(chk_o));

    std::vector<float> last_data((size_t) (N_EMBD*N_TOKENS));
    ggml_backend_tensor_get(last, last_data.data(), 0, ggml_nbytes(last));

    // the logits and their top-k indices, ggml_top_k leaves each row unordered
    const std::vector<float> logits_ref = mul_mat_ref(w_out_data, N_EMBD, N_VOCAB, inp_data, N_TOKENS);
    for (int64_t t = 0; t < N_TOKENS; t++) {
        std::vector<int32_t> ref_idx(N_VOCAB);
        std::iota(ref_idx.begin(), ref_idx.end(), 0);
        std::sort(ref_idx.begin(), ref_idx.end(), [&](int32_t a, int32_t b) {
            return logits_ref[(size_t) (a + t*N_VOCAB)] > logits_ref[(size_t) (b + t*N_VOCAB)];
        });
        GGML_ASSERT(logits_ref[(size_t) (ref_idx[N_TOP - 1] + t*N_VOCAB)] != logits_ref[(size_t) (ref_idx[N_TOP] + t*N_VOCAB)]);
        ref_idx.resize(N_TOP);
        std::sort(ref_idx.begin(), ref_idx.end());

        std::vector<int32_t> got(N_TOP);
        for (int32_t k = 0; k < N_TOP; k++) {
            got[k] = top_data[(size_t) (k + t*N_TOP)];
        }
        std::sort(got.begin(), got.end());
        for (int32_t k = 0; k < N_TOP; k++) {
            if (got[k] != ref_idx[k]) {
                fprintf(stderr, "token %d top-k: got %d, expected %d\n", (int) t, got[k], ref_idx[k]);
                GGML_ABORT("wrong result");
            }
        }
    }

    // every device has the full gathered tensor, the mul_mat shards expose the copy of each device
    check_close("chk",   chk_data,   mul_mat_ref(w_chk_data, N_VOCAB, N_VOCAB, logits_ref, N_TOKENS));
    check_close("chk_w", chk_w_data, mul_mat_ref(w_out_data, N_EMBD,  N_VOCAB, w_out_data, N_VOCAB));
    check_close("chk_s", chk_s_data, mul_mat_ref(w_out_data, N_EMBD,  N_VOCAB, w_seg_data, 2*N_VOCAB));
    check_close("chk_m", chk_m_data, logits_ref);
    check_close("chk_o", chk_o_data, mul_mat_ref(w_chk_data, N_VOCAB, N_VOCAB,
                mul_mat_ref(w_one_data, N_EMBD, N_VOCAB, inp_data, N_TOKENS), N_TOKENS));
    check_close("last",  last_data,  inp_data);

    // strided block-position view gathered and used on every device
    std::vector<float> view_ref((size_t) (N_VOCAB*2*(N_TOKENS/4)));
    for (int64_t b = 0; b < N_TOKENS/4; b++) {
        for (int64_t p = 0; p < 2; p++) {
            for (int64_t v = 0; v < N_VOCAB; v++) {
                view_ref[(size_t) (v + (p + 2*b)*N_VOCAB)] = logits_ref[(size_t) (v + (4*b + p)*N_VOCAB)];
            }
        }
    }
    std::vector<float> chk_v_data((size_t) (N_VOCAB*2*(N_TOKENS/4)));
    ggml_backend_tensor_get(chk_v, chk_v_data.data(), 0, ggml_nbytes(chk_v));
    check_close("chk_v", chk_v_data, mul_mat_ref(w_chk_data, N_VOCAB, N_VOCAB, view_ref, 2*(N_TOKENS/4)));

    // softmax after gather
    std::vector<float> soft_ref((size_t) (N_VOCAB*N_TOKENS));
    for (int64_t t = 0; t < N_TOKENS; t++) {
        float mx = logits_ref[(size_t) (t*N_VOCAB)];
        for (int64_t v = 1; v < N_VOCAB; v++) {
            mx = std::max(mx, logits_ref[(size_t) (v + t*N_VOCAB)]);
        }
        float sum = 0.0f;
        for (int64_t v = 0; v < N_VOCAB; v++) {
            const float e = std::exp(logits_ref[(size_t) (v + t*N_VOCAB)] - mx);
            soft_ref[(size_t) (v + t*N_VOCAB)] = e;
            sum += e;
        }
        for (int64_t v = 0; v < N_VOCAB; v++) {
            soft_ref[(size_t) (v + t*N_VOCAB)] /= sum;
        }
    }
    std::vector<float> chk_soft_data((size_t) (N_VOCAB*N_TOKENS));
    ggml_backend_tensor_get(chk_soft, chk_soft_data.data(), 0, ggml_nbytes(chk_soft));
    check_close("chk_soft", chk_soft_data, mul_mat_ref(w_chk_data, N_VOCAB, N_VOCAB, soft_ref, N_TOKENS));

    // top-k values, argsort/get_rows reorder and argmax on gathered logits
    std::vector<float> vals_data((size_t) (N_TOP*N_TOKENS));
    std::vector<int32_t> top_s_data((size_t) (N_TOP*N_TOKENS));
    std::vector<int32_t> argmax_data(N_TOKENS);
    ggml_backend_tensor_get(vals, vals_data.data(), 0, ggml_nbytes(vals));
    ggml_backend_tensor_get(top_s, top_s_data.data(), 0, ggml_nbytes(top_s));
    ggml_backend_tensor_get(argmax, argmax_data.data(), 0, ggml_nbytes(argmax));
    for (int64_t t = 0; t < N_TOKENS; t++) {
        std::vector<float> ref_vals(N_VOCAB);
        int64_t ref_argmax = 0;
        for (int64_t v = 0; v < N_VOCAB; v++) {
            ref_vals[(size_t) v] = logits_ref[(size_t) (v + t*N_VOCAB)];
            if (ref_vals[(size_t) v] > ref_vals[(size_t) ref_argmax]) {
                ref_argmax = v;
            }
        }
        GGML_ASSERT(argmax_data[(size_t) t] == (int32_t) ref_argmax);
        std::partial_sort(ref_vals.begin(), ref_vals.begin() + N_TOP, ref_vals.end(),
                [](float a, float b) { return a > b; });
        std::vector<float> got_vals(N_TOP);
        std::vector<int32_t> got_top(N_TOP);
        std::vector<int32_t> ref_top(N_TOP);
        for (int32_t k = 0; k < N_TOP; k++) {
            got_vals[(size_t) k] = vals_data[(size_t) (k + t*N_TOP)];
            got_top[(size_t) k]  = top_s_data[(size_t) (k + t*N_TOP)];
            ref_top[(size_t) k]  = top_data[(size_t) (k + t*N_TOP)];
        }
        std::sort(got_vals.begin(), got_vals.end(), [](float a, float b) { return a > b; });
        for (int32_t k = 0; k < N_TOP; k++) {
            GGML_ASSERT(std::fabs(got_vals[(size_t) k] - ref_vals[(size_t) k]) < 1e-5f);
        }
        for (int32_t k = 0; k + 1 < N_TOP; k++) {
            GGML_ASSERT(logits_ref[(size_t) (got_top[(size_t) k] + t*N_VOCAB)] >=
                        logits_ref[(size_t) (got_top[(size_t) (k + 1)] + t*N_VOCAB)]);
        }
        std::sort(got_top.begin(), got_top.end());
        std::sort(ref_top.begin(), ref_top.end());
        GGML_ASSERT(got_top == ref_top);
    }

    // evaluate the same graph and allocations again with new input data
    for (size_t i = 0; i < inp_data.size(); i++) {
        inp_data[i] = 0.1f*std::sin(0.7f*(float) i + 1.1f) - 0.4f;
    }
    ggml_backend_tensor_set(inp, inp_data.data(), 0, ggml_nbytes(inp));
    GGML_ASSERT(ggml_backend_sched_graph_compute(sched.get(), gf) == GGML_STATUS_SUCCESS);
    std::vector<float> chk_reuse_data((size_t) (N_VOCAB*N_TOKENS));
    ggml_backend_tensor_get(chk, chk_reuse_data.data(), 0, ggml_nbytes(chk));
    const std::vector<float> logits_reuse = mul_mat_ref(w_out_data, N_EMBD, N_VOCAB, inp_data, N_TOKENS);
    check_close("chk_reuse", chk_reuse_data, mul_mat_ref(w_chk_data, N_VOCAB, N_VOCAB, logits_reuse, N_TOKENS));
}

static void test_all_gather_devices(const size_t n_devs) {
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    GGML_ASSERT(cpu_dev != nullptr);

    std::vector<ggml_backend_dev_t> devs(n_devs, cpu_dev);
    test_all_gather(devs.data(), n_devs);
}

int main() {
    ggml_backend_load_all();

    for (size_t n_devs = 1; n_devs <= 4; n_devs++) {
        test_all_gather_devices(n_devs);
        printf("test_all_gather_devices(%zu) PASSED\n", n_devs);
    }

    return 0;
}
