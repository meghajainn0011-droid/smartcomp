#define _GNU_SOURCE
#include <dlfcn.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ipc.h>
#include <sys/shm.h>
#include <unistd.h>

#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/keysym.h>
#include <X11/extensions/XShm.h>
#include <X11/extensions/XTest.h>

/* -------------------------------------------------------------------------
 * External x86-64 AVX2+FMA ASM kernels (fast_vision.asm)
 * ------------------------------------------------------------------------- */
extern void fast_bgra_to_small_gray_avx2(
    const uint8_t *src_bgra, uint8_t *dst_bgr, uint8_t *dst_gray,
    int32_t src_w, int32_t src_h, int32_t src_stride);
extern int32_t fast_tile_diff_avx2(
    const uint8_t *cur_gray, const uint8_t *prev_gray,
    int32_t w, int32_t h, const int32_t *params, uint8_t *out_mask);
extern int32_t fast_pill_mask_avx2(
    const uint8_t *bgr, int32_t w, int32_t h, uint8_t *out_grid);
extern int32_t fast_sobel_mask_avx2(
    const uint8_t *gray, int32_t w, int32_t h, uint8_t *out_grid);
extern int64_t fast_frame_stats_avx2(
    const uint8_t *cur, const uint8_t *prev, int32_t len,
    int64_t *out_luma_sum, int64_t *out_diff_px);
extern float fast_dot_f32_avx2(const float *a, const float *b, int32_t n);

/* -------------------------------------------------------------------------
 * Shared structs for Python ctypes / C callers
 * ------------------------------------------------------------------------- */
typedef struct {
    int32_t x;
    int32_t y;
    int32_t w;
    int32_t h;
    int32_t kind; /* 1=blue, 2=bright, 3=green, 4=sobel-outlined */
    int32_t area;
} PillBox;

typedef struct {
    int32_t x;
    int32_t y;
    int32_t w;
    int32_t h;
    float conf;
    char text[128];
} OcrWord;

typedef struct {
    int32_t native_w;
    int32_t native_h;
    int32_t small_w;
    int32_t small_h;
    int32_t ptr_x;
    int32_t ptr_y;
    uint8_t ptr_b;
    uint8_t ptr_g;
    uint8_t ptr_r;
    uint8_t _pad;
    int32_t changed_tiles;
    int64_t luma_sum;
    int64_t diff_px;
} ShmStepResult;

/* -------------------------------------------------------------------------
 * Connected-component pill / outlined control extraction (AVX2 + C BFS)
 * ------------------------------------------------------------------------- */
static int32_t extract_components(
    const uint8_t *grid, int32_t gw, int32_t gh, int32_t min_y_px,
    PillBox *out_boxes, int32_t max_boxes
) {
    int32_t n = gw * gh;
    uint8_t *vis = (uint8_t *)calloc((size_t)n, 1);
    int32_t *qx = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    if (!vis || !qx) {
        free(vis);
        free(qx);
        return 0;
    }
    int32_t count = 0;
    for (int32_t gy = 1; gy < gh - 1; ++gy) {
        for (int32_t gx = 1; gx < gw - 1; ++gx) {
            int32_t idx = gy * gw + gx;
            uint8_t kind = grid[idx];
            if (kind == 0 || vis[idx]) continue;
            int32_t head = 0, tail = 0;
            qx[tail++] = idx;
            vis[idx] = 1;
            int32_t minx = gx, maxx = gx, miny = gy, maxy = gy, cells = 0;
            while (head < tail) {
                int32_t cur = qx[head++];
                int32_t cy = cur / gw;
                int32_t cx = cur - cy * gw;
                if (cx < minx) minx = cx;
                if (cx > maxx) maxx = cx;
                if (cy < miny) miny = cy;
                if (cy > maxy) maxy = cy;
                cells++;
                const int32_t dirs[4] = {-1, 1, -gw, gw};
                for (int d = 0; d < 4; ++d) {
                    int32_t nb = cur + dirs[d];
                    if (nb >= 0 && nb < n && !vis[nb] && grid[nb] == kind) {
                        int32_t nbx = nb % gw;
                        if (abs(nbx - cx) <= 1) {
                            vis[nb] = 1;
                            qx[tail++] = nb;
                        }
                    }
                }
            }
            int32_t bx = minx * 8, by = miny * 8;
            int32_t bw = (maxx - minx + 1) * 8;
            int32_t bh = (maxy - miny + 1) * 8;
            int32_t bbox_cells = (maxx - minx + 1) * (maxy - miny + 1);
            int32_t max_w = (kind == 4) ? 420 : 320;
            int32_t dense_ok = (kind == 4) ? (cells * 4 >= bbox_cells && cells >= 6)
                                           : (cells * 2 >= bbox_cells && cells >= 4);
            if (bw >= 24 && bw <= max_w && bh >= 16 && bh <= 64 &&
                dense_ok && by >= min_y_px) {
                if (count < max_boxes) {
                    out_boxes[count].x = bx;
                    out_boxes[count].y = by;
                    out_boxes[count].w = bw;
                    out_boxes[count].h = bh;
                    out_boxes[count].kind = kind;
                    out_boxes[count].area = bw * bh;
                    count++;
                }
            }
        }
    }
    free(vis);
    free(qx);
    return count;
}

int32_t fast_extract_pills(
    const uint8_t *bgr, int32_t w, int32_t h,
    uint8_t *grid_scratch, PillBox *out_boxes, int32_t max_boxes
) {
    if (!bgr || !grid_scratch || !out_boxes || max_boxes <= 0 || w < 32 || h < 32)
        return 0;
    fast_pill_mask_avx2(bgr, w, h, grid_scratch);
    return extract_components(grid_scratch, w >> 3, h >> 3, 96, out_boxes, max_boxes);
}

int32_t fast_extract_controls(
    const uint8_t *bgr, const uint8_t *gray, int32_t w, int32_t h,
    uint8_t *grid_scratch, PillBox *out_boxes, int32_t max_boxes
) {
    if (!bgr || !grid_scratch || !out_boxes || max_boxes <= 0 || w < 32 || h < 32)
        return 0;
    int32_t gw = w >> 3, gh = h >> 3;
    fast_pill_mask_avx2(bgr, w, h, grid_scratch);
    int32_t pill_n = extract_components(grid_scratch, gw, gh, 96, out_boxes, max_boxes);
    if (!gray || pill_n >= max_boxes)
        return pill_n;
    memset(grid_scratch, 0, (size_t)gw * (size_t)gh);
    fast_sobel_mask_avx2(gray, w, h, grid_scratch);
    PillBox tmp[64];
    int32_t cap = (max_boxes - pill_n < 64) ? (max_boxes - pill_n) : 64;
    int32_t sobel_n = extract_components(grid_scratch, gw, gh, 96, tmp, cap);
    int32_t out_n = pill_n;
    for (int32_t i = 0; i < sobel_n && out_n < max_boxes; ++i) {
        int dup = 0;
        for (int32_t j = 0; j < pill_n; ++j) {
            int32_t ix0 = tmp[i].x > out_boxes[j].x ? tmp[i].x : out_boxes[j].x;
            int32_t iy0 = tmp[i].y > out_boxes[j].y ? tmp[i].y : out_boxes[j].y;
            int32_t rx1 = tmp[i].x + tmp[i].w, bx1 = out_boxes[j].x + out_boxes[j].w;
            int32_t ry1 = tmp[i].y + tmp[i].h, by1 = out_boxes[j].y + out_boxes[j].h;
            int32_t ix1 = rx1 < bx1 ? rx1 : bx1;
            int32_t iy1 = ry1 < by1 ? ry1 : by1;
            if (ix1 > ix0 && iy1 > iy0) {
                int32_t inter = (ix1 - ix0) * (iy1 - iy0);
                int32_t min_a = tmp[i].area < out_boxes[j].area ? tmp[i].area : out_boxes[j].area;
                if (min_a > 0 && inter * 2 >= min_a) {
                    dup = 1;
                    break;
                }
            }
        }
        if (!dup) out_boxes[out_n++] = tmp[i];
    }
    return out_n;
}

float sc_dot_f32(const float *a, const float *b, int32_t n) {
    if (!a || !b || n <= 0) return 0.0f;
    return fast_dot_f32_avx2(a, b, n);
}

/* -------------------------------------------------------------------------
 * Direct C X11/XShm Capture + XTest High-CPS Input
 * ------------------------------------------------------------------------- */
typedef struct {
    Display *dpy;
    Window root;
    int screen;
    int width;
    int height;
    XShmSegmentInfo shminfo;
    XImage *ximg;
    int shm_attached;
    uint8_t *prev_gray;
    int prev_w;
    int prev_h;
    pthread_mutex_t lock;
} ScX11Ctx;

static volatile int g_x11_err = 0;
static int x11_err_trap(Display *d, XErrorEvent *e) {
    (void)d;
    (void)e;
    g_x11_err = 1;
    return 0;
}

void *sc_shm_open(const char *display_name) {
    XInitThreads();
    Display *dpy = XOpenDisplay(display_name && display_name[0] ? display_name : NULL);
    if (!dpy) return NULL;
    int scr = DefaultScreen(dpy);
    Window root = RootWindow(dpy, scr);
    XWindowAttributes wa;
    if (!XGetWindowAttributes(dpy, root, &wa) || wa.width <= 0 || wa.height <= 0) {
        XCloseDisplay(dpy);
        return NULL;
    }
    if (!XShmQueryExtension(dpy)) {
        XCloseDisplay(dpy);
        return NULL;
    }
    ScX11Ctx *ctx = (ScX11Ctx *)calloc(1, sizeof(ScX11Ctx));
    if (!ctx) {
        XCloseDisplay(dpy);
        return NULL;
    }
    pthread_mutex_init(&ctx->lock, NULL);
    ctx->dpy = dpy;
    ctx->root = root;
    ctx->screen = scr;
    ctx->width = wa.width;
    ctx->height = wa.height;

    ctx->ximg = XShmCreateImage(
        dpy, DefaultVisual(dpy, scr), (unsigned int)DefaultDepth(dpy, scr),
        ZPixmap, NULL, &ctx->shminfo, (unsigned int)wa.width, (unsigned int)wa.height
    );
    if (!ctx->ximg) {
        XCloseDisplay(dpy);
        free(ctx);
        return NULL;
    }
    size_t sz = (size_t)ctx->ximg->bytes_per_line * (size_t)ctx->ximg->height;
    ctx->shminfo.shmid = shmget(IPC_PRIVATE, sz, IPC_CREAT | 0600);
    if (ctx->shminfo.shmid < 0) {
        XDestroyImage(ctx->ximg);
        XCloseDisplay(dpy);
        free(ctx);
        return NULL;
    }
    ctx->shminfo.shmaddr = (char *)shmat(ctx->shminfo.shmid, NULL, 0);
    shmctl(ctx->shminfo.shmid, IPC_RMID, NULL); /* auto-free on detach */
    if (ctx->shminfo.shmaddr == (char *)-1) {
        XDestroyImage(ctx->ximg);
        XCloseDisplay(dpy);
        free(ctx);
        return NULL;
    }
    ctx->ximg->data = ctx->shminfo.shmaddr;
    ctx->shminfo.readOnly = False;
    g_x11_err = 0;
    XErrorHandler prev = XSetErrorHandler(x11_err_trap);
    Bool ok = XShmAttach(dpy, &ctx->shminfo);
    XSync(dpy, False);
    XSetErrorHandler(prev);
    if (!ok || g_x11_err) {
        shmdt(ctx->shminfo.shmaddr);
        XDestroyImage(ctx->ximg);
        XCloseDisplay(dpy);
        free(ctx);
        return NULL;
    }
    ctx->shm_attached = 1;
    return ctx;
}

void sc_shm_close(void *handle) {
    ScX11Ctx *ctx = (ScX11Ctx *)handle;
    if (!ctx) return;
    pthread_mutex_lock(&ctx->lock);
    if (ctx->shm_attached) {
        XShmDetach(ctx->dpy, &ctx->shminfo);
        XSync(ctx->dpy, False);
        shmdt(ctx->shminfo.shmaddr);
        ctx->shm_attached = 0;
    }
    if (ctx->ximg) {
        ctx->ximg->data = NULL;
        XDestroyImage(ctx->ximg);
    }
    free(ctx->prev_gray);
    if (ctx->dpy) XCloseDisplay(ctx->dpy);
    pthread_mutex_unlock(&ctx->lock);
    pthread_mutex_destroy(&ctx->lock);
    free(ctx);
}

int32_t sc_shm_size(void *handle, int32_t *out_w, int32_t *out_h) {
    ScX11Ctx *ctx = (ScX11Ctx *)handle;
    if (!ctx) return -1;
    if (out_w) *out_w = ctx->width;
    if (out_h) *out_h = ctx->height;
    return 0;
}

/* Grabs full native screen via XShm (no malloc!), optional BGR/Gray 2x2 AVX2 downscale,
 * optional full BGRA->BGR copy for OCR, tile diff + frame stats + cursor color in one pass.
 */
int32_t sc_shm_step(
    void *handle,
    uint8_t *out_small_bgr,
    uint8_t *out_small_gray,
    uint8_t *out_native_bgr, /* may be NULL */
    const int32_t *diff_params, /* [cols, rows, pixel_delta, min_px] or NULL */
    uint8_t *out_tile_mask,
    ShmStepResult *out_res
) {
    ScX11Ctx *ctx = (ScX11Ctx *)handle;
    if (!ctx || !ctx->shm_attached) return -1;
    pthread_mutex_lock(&ctx->lock);

    g_x11_err = 0;
    XErrorHandler prev = XSetErrorHandler(x11_err_trap);
    Bool ok = XShmGetImage(ctx->dpy, ctx->root, ctx->ximg, 0, 0, AllPlanes);
    XSetErrorHandler(prev);
    if (!ok || g_x11_err || ctx->ximg->bits_per_pixel != 32) {
        pthread_mutex_unlock(&ctx->lock);
        return -1;
    }

    int32_t w = ctx->width, h = ctx->height, stride = ctx->ximg->bytes_per_line;
    int32_t sw = w >> 1, sh = h >> 1;
    const uint8_t *src = (const uint8_t *)ctx->ximg->data;

    if (out_small_bgr && out_small_gray) {
        fast_bgra_to_small_gray_avx2(src, out_small_bgr, out_small_gray, w, h, stride);
    }

    if (out_native_bgr) {
        uint8_t *dst = out_native_bgr;
        for (int32_t y = 0; y < h; ++y) {
            const uint8_t *row = src + (size_t)y * (size_t)stride;
            for (int32_t x = 0; x < w; ++x) {
                dst[0] = row[0];
                dst[1] = row[1];
                dst[2] = row[2];
                dst += 3;
                row += 4;
            }
        }
    }

    Window rw = None, cw = None;
    int rx = 0, ry = 0, wx = 0, wy = 0;
    unsigned int mask = 0;
    XQueryPointer(ctx->dpy, ctx->root, &rw, &cw, &rx, &ry, &wx, &wy, &mask);

    int32_t changed_tiles = 0;
    int64_t luma_sum = 0, diff_px = 0;
    if (out_small_gray) {
        if (!ctx->prev_gray || ctx->prev_w != sw || ctx->prev_h != sh) {
            free(ctx->prev_gray);
            ctx->prev_gray = (uint8_t *)malloc((size_t)sw * (size_t)sh);
            ctx->prev_w = sw;
            ctx->prev_h = sh;
            if (ctx->prev_gray) {
                memcpy(ctx->prev_gray, out_small_gray, (size_t)sw * (size_t)sh);
            }
            if (diff_params && out_tile_mask) {
                int32_t msz = diff_params[0] * diff_params[1];
                memset(out_tile_mask, 1, (size_t)msz);
                changed_tiles = msz;
            }
            fast_frame_stats_avx2(out_small_gray, NULL, sw * sh, &luma_sum, &diff_px);
        } else {
            if (diff_params && out_tile_mask) {
                changed_tiles = fast_tile_diff_avx2(
                    out_small_gray, ctx->prev_gray, sw, sh, diff_params, out_tile_mask);
            }
            fast_frame_stats_avx2(
                out_small_gray, ctx->prev_gray, sw * sh, &luma_sum, &diff_px);
            memcpy(ctx->prev_gray, out_small_gray, (size_t)sw * (size_t)sh);
        }
    }

    if (out_res) {
        out_res->native_w = w;
        out_res->native_h = h;
        out_res->small_w = sw;
        out_res->small_h = sh;
        out_res->ptr_x = rx;
        out_res->ptr_y = ry;
        if (rx >= 0 && rx < w && ry >= 0 && ry < h) {
            const uint8_t *px = src + (size_t)ry * (size_t)stride + (size_t)rx * 4;
            out_res->ptr_b = px[0];
            out_res->ptr_g = px[1];
            out_res->ptr_r = px[2];
        } else {
            out_res->ptr_b = out_res->ptr_g = out_res->ptr_r = 0;
        }
        out_res->changed_tiles = changed_tiles;
        out_res->luma_sum = luma_sum;
        out_res->diff_px = diff_px;
    }

    pthread_mutex_unlock(&ctx->lock);
    return 0;
}

void sc_shm_reset(void *handle) {
    ScX11Ctx *ctx = (ScX11Ctx *)handle;
    if (!ctx) return;
    pthread_mutex_lock(&ctx->lock);
    free(ctx->prev_gray);
    ctx->prev_gray = NULL;
    ctx->prev_w = ctx->prev_h = 0;
    pthread_mutex_unlock(&ctx->lock);
}

/* Direct XTest Input Handle */
typedef struct {
    Display *dpy;
    int screen;
    int w;
    int h;
    pthread_mutex_t lock;
} ScInputCtx;

void *sc_x11_open(const char *display_name) {
    XInitThreads();
    Display *dpy = XOpenDisplay(display_name && display_name[0] ? display_name : NULL);
    if (!dpy) return NULL;
    int ev = 0, er = 0, maj = 0, min = 0;
    if (!XTestQueryExtension(dpy, &ev, &er, &maj, &min)) {
        XCloseDisplay(dpy);
        return NULL;
    }
    ScInputCtx *ctx = (ScInputCtx *)calloc(1, sizeof(ScInputCtx));
    if (!ctx) {
        XCloseDisplay(dpy);
        return NULL;
    }
    pthread_mutex_init(&ctx->lock, NULL);
    ctx->dpy = dpy;
    ctx->screen = DefaultScreen(dpy);
    ctx->w = DisplayWidth(dpy, ctx->screen);
    ctx->h = DisplayHeight(dpy, ctx->screen);
    return ctx;
}

void sc_x11_close(void *handle) {
    ScInputCtx *ctx = (ScInputCtx *)handle;
    if (!ctx) return;
    pthread_mutex_lock(&ctx->lock);
    if (ctx->dpy) XCloseDisplay(ctx->dpy);
    pthread_mutex_unlock(&ctx->lock);
    pthread_mutex_destroy(&ctx->lock);
    free(ctx);
}

int32_t sc_x11_pointer(void *handle, int32_t *out_x, int32_t *out_y) {
    ScInputCtx *ctx = (ScInputCtx *)handle;
    if (!ctx || !ctx->dpy) return -1;
    pthread_mutex_lock(&ctx->lock);
    Window rw = None, cw = None;
    int rx = 0, ry = 0, wx = 0, wy = 0;
    unsigned int mask = 0;
    Bool ok = XQueryPointer(ctx->dpy, DefaultRootWindow(ctx->dpy),
                            &rw, &cw, &rx, &ry, &wx, &wy, &mask);
    pthread_mutex_unlock(&ctx->lock);
    if (!ok) return -1;
    if (out_x) *out_x = rx;
    if (out_y) *out_y = ry;
    return 0;
}

static void _smooth_glide_locked(ScInputCtx *ctx, int32_t x, int32_t y, int32_t duration_ms) {
    Window rw = None, cw = None;
    int rx = 0, ry = 0, wx = 0, wy = 0;
    unsigned int mask = 0;
    if (!XQueryPointer(ctx->dpy, DefaultRootWindow(ctx->dpy),
                       &rw, &cw, &rx, &ry, &wx, &wy, &mask)) {
        XTestFakeMotionEvent(ctx->dpy, ctx->screen, x, y, CurrentTime);
        XFlush(ctx->dpy);
        return;
    }
    int32_t dx = x - rx;
    int32_t dy = y - ry;
    double dist = hypot((double)dx, (double)dy);
    if (dist <= 8.0 || duration_ms <= 0) {
        XTestFakeMotionEvent(ctx->dpy, ctx->screen, x, y, CurrentTime);
        XFlush(ctx->dpy);
        return;
    }
    int32_t steps = (int32_t)(dist / 36.0) + 6;
    if (steps < 8) steps = 8;
    if (steps > 18) steps = 18;
    int32_t ms = duration_ms;
    if (ms < 45) ms = 45;
    if (ms > 150) ms = 150;
    useconds_t step_us = (useconds_t)((ms * 1000) / steps);
    for (int32_t i = 1; i <= steps; ++i) {
        double t = (double)i / (double)steps;
        double ease = t * t * (3.0 - 2.0 * t);  /* smoothstep cubic ease */
        int32_t px = rx + (int32_t)llround((double)dx * ease);
        int32_t py = ry + (int32_t)llround((double)dy * ease);
        XTestFakeMotionEvent(ctx->dpy, ctx->screen, px, py, CurrentTime);
        XFlush(ctx->dpy);
        if (i < steps && step_us > 0) usleep(step_us);
    }
}

int32_t sc_x11_smooth_move(void *handle, int32_t x, int32_t y, int32_t duration_ms) {
    ScInputCtx *ctx = (ScInputCtx *)handle;
    if (!ctx || !ctx->dpy) return -1;
    pthread_mutex_lock(&ctx->lock);
    _smooth_glide_locked(ctx, x, y, duration_ms > 0 ? duration_ms : 85);
    pthread_mutex_unlock(&ctx->lock);
    return 0;
}

int32_t sc_x11_move(void *handle, int32_t x, int32_t y) {
    ScInputCtx *ctx = (ScInputCtx *)handle;
    if (!ctx || !ctx->dpy) return -1;
    pthread_mutex_lock(&ctx->lock);
    _smooth_glide_locked(ctx, x, y, 75);
    pthread_mutex_unlock(&ctx->lock);
    return 0;
}

int32_t sc_x11_click_burst(
    void *handle, int32_t x, int32_t y, int32_t button, int32_t count, int32_t interval_us
) {
    ScInputCtx *ctx = (ScInputCtx *)handle;
    if (!ctx || !ctx->dpy || count <= 0) return -1;
    if (button < 1 || button > 7) button = 1;
    pthread_mutex_lock(&ctx->lock);
    if (x >= 0 && y >= 0) {
        _smooth_glide_locked(ctx, x, y, interval_us > 0 ? 85 : 0);
        if (interval_us > 0) usleep(8000);
    }
    for (int32_t i = 0; i < count; ++i) {
        XTestFakeButtonEvent(ctx->dpy, (unsigned int)button, True, CurrentTime);
        XFlush(ctx->dpy);
        if (interval_us > 0) usleep((useconds_t)(interval_us / 2));
        XTestFakeButtonEvent(ctx->dpy, (unsigned int)button, False, CurrentTime);
        XFlush(ctx->dpy);
        if (interval_us > 0 && i + 1 < count) usleep((useconds_t)interval_us);
    }
    XSync(ctx->dpy, False);
    pthread_mutex_unlock(&ctx->lock);
    return count;
}

int32_t sc_x11_scroll(void *handle, int32_t ticks, int32_t horiz, int32_t x, int32_t y) {
    ScInputCtx *ctx = (ScInputCtx *)handle;
    if (!ctx || !ctx->dpy) return -1;
    if (ticks > 20) ticks = 20;
    if (ticks < -20) ticks = -20;
    if (ticks == 0) return 0;
    int btn = horiz ? (ticks > 0 ? 7 : 6) : (ticks > 0 ? 5 : 4);
    int n = abs(ticks);
    pthread_mutex_lock(&ctx->lock);
    if (x >= 0 && y >= 0) {
        XTestFakeMotionEvent(ctx->dpy, ctx->screen, x, y, CurrentTime);
    }
    for (int i = 0; i < n; ++i) {
        XTestFakeButtonEvent(ctx->dpy, (unsigned int)btn, True, CurrentTime);
        XTestFakeButtonEvent(ctx->dpy, (unsigned int)btn, False, CurrentTime);
        XFlush(ctx->dpy);
        usleep(4000);
    }
    XSync(ctx->dpy, False);
    pthread_mutex_unlock(&ctx->lock);
    return n;
}

/* -------------------------------------------------------------------------
 * Resident C libtesseract.so.5 OCR (Zero subprocess fork/exec, zero PNG)
 * ------------------------------------------------------------------------- */
typedef void *(*fn_tess_create_t)(void);
typedef void (*fn_tess_delete_t)(void *);
typedef int (*fn_tess_init2_t)(void *, const char *, const char *, int);
typedef int (*fn_tess_init3_t)(void *, const char *, const char *);
typedef int (*fn_tess_set_var_t)(void *, const char *, const char *);
typedef void (*fn_tess_set_psm_t)(void *, int);
typedef void (*fn_tess_set_res_t)(void *, int);
typedef void (*fn_tess_set_img_t)(void *, const unsigned char *, int, int, int, int);
typedef int (*fn_tess_rec_t)(void *, void *);
typedef void *(*fn_tess_get_it_t)(void *);
typedef void (*fn_tess_it_del_t)(void *);
typedef int (*fn_tess_it_next_t)(void *, int);
typedef char *(*fn_tess_it_text_t)(void *, int);
typedef float (*fn_tess_it_conf_t)(void *, int);
typedef int (*fn_tess_pi_bbox_t)(const void *, int, int *, int *, int *, int *);
typedef void (*fn_tess_del_txt_t)(const char *);

static struct {
    int tried;
    int ok;
    void *dl;
    void *api;
    pthread_mutex_t lock;
    fn_tess_create_t create;
    fn_tess_delete_t del;
    fn_tess_init2_t init2;
    fn_tess_init3_t init3;
    fn_tess_set_var_t set_var;
    fn_tess_set_psm_t set_psm;
    fn_tess_set_res_t set_res;
    fn_tess_set_img_t set_img;
    fn_tess_rec_t recognize;
    fn_tess_get_it_t get_it;
    fn_tess_it_del_t it_del;
    fn_tess_it_next_t it_next;
    fn_tess_it_text_t it_text;
    fn_tess_it_conf_t it_conf;
    fn_tess_pi_bbox_t pi_bbox;
    fn_tess_del_txt_t del_txt;
} g_ocr = { .lock = PTHREAD_MUTEX_INITIALIZER };

void sc_ocr_close(void) {
    pthread_mutex_lock(&g_ocr.lock);
    if (g_ocr.api && g_ocr.del) {
        g_ocr.del(g_ocr.api);
        g_ocr.api = NULL;
    }
    g_ocr.ok = 0;
    g_ocr.tried = 0;
    pthread_mutex_unlock(&g_ocr.lock);
}

int32_t sc_ocr_init(void) {
    pthread_mutex_lock(&g_ocr.lock);
    if (g_ocr.tried) {
        int r = g_ocr.ok ? 0 : -1;
        pthread_mutex_unlock(&g_ocr.lock);
        return r;
    }
    g_ocr.tried = 1;
    setenv("OMP_THREAD_LIMIT", "1", 1);
    g_ocr.dl = dlopen("libtesseract.so.5", RTLD_LAZY | RTLD_LOCAL);
    if (!g_ocr.dl) g_ocr.dl = dlopen("libtesseract.so", RTLD_LAZY | RTLD_LOCAL);
    if (!g_ocr.dl) {
        pthread_mutex_unlock(&g_ocr.lock);
        return -1;
    }
    g_ocr.create = (fn_tess_create_t)dlsym(g_ocr.dl, "TessBaseAPICreate");
    g_ocr.del = (fn_tess_delete_t)dlsym(g_ocr.dl, "TessBaseAPIDelete");
    g_ocr.init2 = (fn_tess_init2_t)dlsym(g_ocr.dl, "TessBaseAPIInit2");
    g_ocr.init3 = (fn_tess_init3_t)dlsym(g_ocr.dl, "TessBaseAPIInit3");
    g_ocr.set_var = (fn_tess_set_var_t)dlsym(g_ocr.dl, "TessBaseAPISetVariable");
    g_ocr.set_psm = (fn_tess_set_psm_t)dlsym(g_ocr.dl, "TessBaseAPISetPageSegMode");
    g_ocr.set_res = (fn_tess_set_res_t)dlsym(g_ocr.dl, "TessBaseAPISetSourceResolution");
    g_ocr.set_img = (fn_tess_set_img_t)dlsym(g_ocr.dl, "TessBaseAPISetImage");
    g_ocr.recognize = (fn_tess_rec_t)dlsym(g_ocr.dl, "TessBaseAPIRecognize");
    g_ocr.get_it = (fn_tess_get_it_t)dlsym(g_ocr.dl, "TessBaseAPIGetIterator");
    g_ocr.it_del = (fn_tess_it_del_t)dlsym(g_ocr.dl, "TessResultIteratorDelete");
    g_ocr.it_next = (fn_tess_it_next_t)dlsym(g_ocr.dl, "TessResultIteratorNext");
    g_ocr.it_text = (fn_tess_it_text_t)dlsym(g_ocr.dl, "TessResultIteratorGetUTF8Text");
    g_ocr.it_conf = (fn_tess_it_conf_t)dlsym(g_ocr.dl, "TessResultIteratorConfidence");
    g_ocr.pi_bbox = (fn_tess_pi_bbox_t)dlsym(g_ocr.dl, "TessPageIteratorBoundingBox");
    g_ocr.del_txt = (fn_tess_del_txt_t)dlsym(g_ocr.dl, "TessDeleteText");

    if (!g_ocr.create || !g_ocr.set_img || !g_ocr.recognize || !g_ocr.get_it ||
        !g_ocr.it_next || !g_ocr.it_text || !g_ocr.it_conf || !g_ocr.pi_bbox) {
        pthread_mutex_unlock(&g_ocr.lock);
        return -1;
    }
    g_ocr.api = g_ocr.create();
    if (!g_ocr.api) {
        pthread_mutex_unlock(&g_ocr.lock);
        return -1;
    }
    int rc = g_ocr.init2 ? g_ocr.init2(g_ocr.api, NULL, "eng", 1 /* OEM_LSTM_ONLY */)
                         : (g_ocr.init3 ? g_ocr.init3(g_ocr.api, NULL, "eng") : -1);
    if (rc != 0) {
        if (g_ocr.del) g_ocr.del(g_ocr.api);
        g_ocr.api = NULL;
        pthread_mutex_unlock(&g_ocr.lock);
        return -1;
    }
    if (g_ocr.set_psm) g_ocr.set_psm(g_ocr.api, 11); /* PSM_SPARSE_TEXT */
    if (g_ocr.set_var) g_ocr.set_var(g_ocr.api, "tessedit_do_invert", "0");
    g_ocr.ok = 1;
    pthread_mutex_unlock(&g_ocr.lock);
    return 0;
}

int32_t sc_ocr_read_words(
    const uint8_t *gray, int32_t w, int32_t h, int32_t stride,
    int32_t psm, OcrWord *out_words, int32_t max_words
) {
    if (!gray || w <= 0 || h <= 0 || !out_words || max_words <= 0) return -1;
    if (sc_ocr_init() != 0) return -1;

    pthread_mutex_lock(&g_ocr.lock);
    if (g_ocr.set_psm) g_ocr.set_psm(g_ocr.api, psm > 0 ? psm : 11);
    g_ocr.set_img(g_ocr.api, gray, w, h, 1, stride > 0 ? stride : w);
    if (g_ocr.set_res) g_ocr.set_res(g_ocr.api, 96);
    if (g_ocr.recognize(g_ocr.api, NULL) != 0) {
        pthread_mutex_unlock(&g_ocr.lock);
        return 0;
    }
    void *it = g_ocr.get_it(g_ocr.api);
    if (!it) {
        pthread_mutex_unlock(&g_ocr.lock);
        return 0;
    }
    int32_t count = 0;
    do {
        if (count >= max_words) break;
        char *txt = g_ocr.it_text(it, 3 /* RIL_WORD */);
        if (!txt) continue;
        /* Trim trailing/leading whitespace */
        char *s = txt;
        while (*s == ' ' || *s == '\t' || *s == '\n' || *s == '\r') s++;
        size_t len = strlen(s);
        while (len > 0 && (s[len - 1] == ' ' || s[len - 1] == '\t' || s[len - 1] == '\n' || s[len - 1] == '\r')) {
            s[--len] = '\0';
        }
        if (len > 0) {
            int x1 = 0, y1 = 0, x2 = 0, y2 = 0;
            g_ocr.pi_bbox(it, 3, &x1, &y1, &x2, &y2);
            float conf = g_ocr.it_conf(it, 3);
            if (conf >= 0.0f && x2 > x1 && y2 > y1) {
                OcrWord *dst = &out_words[count++];
                dst->x = x1;
                dst->y = y1;
                dst->w = x2 - x1;
                dst->h = y2 - y1;
                dst->conf = conf;
                size_t cp = len < sizeof(dst->text) - 1 ? len : sizeof(dst->text) - 1;
                memcpy(dst->text, s, cp);
                dst->text[cp] = '\0';
            }
        }
        if (g_ocr.del_txt) g_ocr.del_txt(txt);
    } while (g_ocr.it_next(it, 3));

    if (g_ocr.it_del) g_ocr.it_del(it);
    pthread_mutex_unlock(&g_ocr.lock);
    return count;
}
