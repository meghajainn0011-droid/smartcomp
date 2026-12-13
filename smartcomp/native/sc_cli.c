#define _GNU_SOURCE
#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <netinet/in.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

/* Compact pure-C11 CLI for SmartComp (CLI-Anything style, < 3 ms startup).
 * Speaks MCP Streamable HTTP (JSON-RPC 2.0 over 127.0.0.1:8791/mcp).
 */

typedef struct {
    char *data;
    size_t len;
    size_t cap;
} StrBuf;

static void sb_init(StrBuf *sb) {
    sb->cap = 4096;
    sb->len = 0;
    sb->data = (char *)malloc(sb->cap);
    if (sb->data) sb->data[0] = '\0';
}

static void sb_free(StrBuf *sb) {
    free(sb->data);
    sb->data = NULL;
    sb->len = sb->cap = 0;
}

static int sb_ensure(StrBuf *sb, size_t extra) {
    if (sb->len + extra + 1 <= sb->cap) return 1;
    size_t ncap = sb->cap * 2;
    while (ncap < sb->len + extra + 1) ncap *= 2;
    char *p = (char *)realloc(sb->data, ncap);
    if (!p) return 0;
    sb->data = p;
    sb->cap = ncap;
    return 1;
}

static void sb_append_n(StrBuf *sb, const char *s, size_t n) {
    if (!s || !n || !sb_ensure(sb, n)) return;
    memcpy(sb->data + sb->len, s, n);
    sb->len += n;
    sb->data[sb->len] = '\0';
}

static void sb_append(StrBuf *sb, const char *s) {
    if (s) sb_append_n(sb, s, strlen(s));
}

static void sb_append_json_str(StrBuf *sb, const char *s) {
    sb_append_n(sb, "\"", 1);
    if (s) {
        for (const unsigned char *p = (const unsigned char *)s; *p; ++p) {
            unsigned char c = *p;
            if (c == '"') sb_append(sb, "\\\"");
            else if (c == '\\') sb_append(sb, "\\\\");
            else if (c == '\n') sb_append(sb, "\\n");
            else if (c == '\r') sb_append(sb, "\\r");
            else if (c == '\t') sb_append(sb, "\\t");
            else if (c < 0x20) {
                char buf[8];
                snprintf(buf, sizeof(buf), "\\u%04x", c);
                sb_append(sb, buf);
            } else {
                sb_append_n(sb, (const char *)p, 1);
            }
        }
    }
    sb_append_n(sb, "\"", 1);
}

/* Parse host, port, path from http://host:port/path */
static int parse_url(const char *url, char *host, size_t hsz, int *port, char *path, size_t psz) {
    const char *p = strstr(url, "://");
    p = p ? p + 3 : url;
    const char *slash = strchr(p, '/');
    size_t hostlen = slash ? (size_t)(slash - p) : strlen(p);
    const char *colon = NULL;
    for (size_t i = 0; i < hostlen; ++i) {
        if (p[i] == ':') { colon = p + i; break; }
    }
    if (colon) {
        size_t hl = (size_t)(colon - p);
        if (hl >= hsz) hl = hsz - 1;
        memcpy(host, p, hl);
        host[hl] = '\0';
        *port = atoi(colon + 1);
    } else {
        size_t hl = hostlen < hsz - 1 ? hostlen : hsz - 1;
        memcpy(host, p, hl);
        host[hl] = '\0';
        *port = 80;
    }
    if (slash) snprintf(path, psz, "%s", slash);
    else snprintf(path, psz, "/");
    return 0;
}

static int read_token_file(char *out, size_t sz) {
    const char *env_dir = getenv("SMARTCOMP_STATE_DIR");
    char path[512];
    if (env_dir && env_dir[0]) {
        snprintf(path, sizeof(path), "%s/token", env_dir);
    } else {
        const char *home = getenv("HOME");
        if (!home) home = "/tmp";
        snprintf(path, sizeof(path), "%s/.local/state/smartcomp/token", home);
    }
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    if (!fgets(out, (int)sz, f)) { fclose(f); return -1; }
    fclose(f);
    size_t l = strlen(out);
    while (l > 0 && (out[l - 1] == '\n' || out[l - 1] == '\r' || out[l - 1] == ' ')) out[--l] = '\0';
    return 0;
}

static void decode_chunked(const char *in, size_t in_len, StrBuf *out) {
    size_t i = 0;
    while (i < in_len) {
        size_t line_start = i;
        while (i < in_len && in[i] != '\n') i++;
        if (i >= in_len) break;
        size_t line_len = i - line_start;
        if (line_len > 0 && in[line_start + line_len - 1] == '\r') line_len--;
        char hexbuf[32];
        size_t cp = line_len < sizeof(hexbuf) - 1 ? line_len : sizeof(hexbuf) - 1;
        memcpy(hexbuf, in + line_start, cp);
        hexbuf[cp] = '\0';
        char *semi = strchr(hexbuf, ';');
        if (semi) *semi = '\0';
        size_t chunk_sz = (size_t)strtoul(hexbuf, NULL, 16);
        i++; /* skip '\n' */
        if (chunk_sz == 0) break;
        if (i + chunk_sz > in_len) chunk_sz = in_len - i;
        sb_append_n(out, in + i, chunk_sz);
        i += chunk_sz;
        if (i < in_len && in[i] == '\r') i++;
        if (i < in_len && in[i] == '\n') i++;
    }
}

static int http_post_json(
    const char *url, const char *token, const char *body, int timeout_s,
    int *out_status, StrBuf *out_body
) {
    char host[128], path[256];
    int port = 8791;
    parse_url(url, host, sizeof(host), &port, path, sizeof(path));

    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct timeval tv = { .tv_sec = timeout_s > 0 ? timeout_s : 120, .tv_usec = 0 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, host, &addr.sin_addr) <= 0) {
        if (strcmp(host, "localhost") == 0) inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
        else { close(fd); return -1; }
    }
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        close(fd);
        return -1;
    }

    StrBuf req;
    sb_init(&req);
    size_t blen = strlen(body);
    char hdr[1024];
    snprintf(hdr, sizeof(hdr),
        "POST %s HTTP/1.1\r\n"
        "Host: %s:%d\r\n"
        "Authorization: Bearer %s\r\n"
        "Content-Type: application/json\r\n"
        "Accept: application/json, text/event-stream\r\n"
        "Content-Length: %zu\r\n"
        "Connection: close\r\n\r\n",
        path, host, port, token, blen);
    sb_append(&req, hdr);
    sb_append_n(&req, body, blen);

    size_t sent = 0;
    while (sent < req.len) {
        ssize_t w = send(fd, req.data + sent, req.len - sent, 0);
        if (w <= 0) { sb_free(&req); close(fd); return -1; }
        sent += (size_t)w;
    }
    sb_free(&req);

    StrBuf raw;
    sb_init(&raw);
    char buf[8192];
    for (;;) {
        ssize_t r = recv(fd, buf, sizeof(buf), 0);
        if (r <= 0) break;
        sb_append_n(&raw, buf, (size_t)r);
    }
    close(fd);

    char *sep = strstr(raw.data, "\r\n\r\n");
    if (!sep) { sb_free(&raw); return -1; }
    *sep = '\0';
    const char *hdr_txt = raw.data;
    const char *payload = sep + 4;
    size_t payload_len = raw.len - (size_t)(payload - raw.data);

    *out_status = 0;
    const char *sp = strchr(hdr_txt, ' ');
    if (sp) *out_status = atoi(sp + 1);

    int chunked = (strcasestr(hdr_txt, "transfer-encoding: chunked") != NULL);
    if (chunked) {
        decode_chunked(payload, payload_len, out_body);
    } else {
        sb_append_n(out_body, payload, payload_len);
    }
    sb_free(&raw);
    return 0;
}

/* Tiny JSON string-field & balanced-object extractor (fast, zero allocations beyond return). */
static const char *skip_ws(const char *p) {
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    return p;
}

static const char *skip_json_val(const char *p) {
    p = skip_ws(p);
    if (*p == '"') {
        p++;
        while (*p && *p != '"') {
            if (*p == '\\' && p[1]) p += 2;
            else p++;
        }
        return *p == '"' ? p + 1 : p;
    }
    if (*p == '{' || *p == '[') {
        char open = *p, close_c = (open == '{') ? '}' : ']';
        int depth = 1;
        p++;
        while (*p && depth > 0) {
            if (*p == '"') { p = skip_json_val(p); continue; }
            if (*p == open) depth++;
            else if (*p == close_c) depth--;
            p++;
        }
        return p;
    }
    while (*p && *p != ',' && *p != '}' && *p != ']' && !isspace((unsigned char)*p)) p++;
    return p;
}

/* Find top-level key inside a JSON object string `obj`. Returns pointer to value start. */
static const char *json_obj_get(const char *obj, const char *key) {
    const char *p = skip_ws(obj);
    if (*p != '{') return NULL;
    p++;
    size_t klen = strlen(key);
    while (*p) {
        p = skip_ws(p);
        if (*p == '}') return NULL;
        if (*p == ',') { p++; continue; }
        if (*p != '"') return NULL;
        p++;
        const char *kstart = p;
        while (*p && *p != '"') {
            if (*p == '\\' && p[1]) p += 2;
            else p++;
        }
        size_t kl = (size_t)(p - kstart);
        if (*p == '"') p++;
        p = skip_ws(p);
        if (*p != ':') return NULL;
        p = skip_ws(p + 1);
        if (kl == klen && memcmp(kstart, key, klen) == 0) return p;
        p = skip_json_val(p);
    }
    return NULL;
}

static char *json_unquote(const char *v) {
    v = skip_ws(v);
    if (*v != '"') return NULL;
    v++;
    StrBuf sb;
    sb_init(&sb);
    while (*v && *v != '"') {
        if (*v == '\\' && v[1]) {
            v++;
            if (*v == 'n') sb_append_n(&sb, "\n", 1);
            else if (*v == 'r') sb_append_n(&sb, "\r", 1);
            else if (*v == 't') sb_append_n(&sb, "\t", 1);
            else if (*v == '"' || *v == '\\' || *v == '/') sb_append_n(&sb, v, 1);
            else if (*v == 'u' && isxdigit((unsigned char)v[1]) && isxdigit((unsigned char)v[2]) &&
                     isxdigit((unsigned char)v[3]) && isxdigit((unsigned char)v[4])) {
                char hx[5] = {v[1], v[2], v[3], v[4], 0};
                unsigned cp = (unsigned)strtoul(hx, NULL, 16);
                if (cp < 0x80) { char ch = (char)cp; sb_append_n(&sb, &ch, 1); }
                else if (cp < 0x800) {
                    char u[2] = {(char)(0xC0 | (cp >> 6)), (char)(0x80 | (cp & 0x3F))};
                    sb_append_n(&sb, u, 2);
                } else {
                    char u[3] = {(char)(0xE0 | (cp >> 12)), (char)(0x80 | ((cp >> 6) & 0x3F)),
                                 (char)(0x80 | (cp & 0x3F))};
                    sb_append_n(&sb, u, 3);
                }
                v += 4;
            } else {
                sb_append_n(&sb, v, 1);
            }
            v++;
        } else {
            sb_append_n(&sb, v, 1);
            v++;
        }
    }
    return sb.data;
}

static char *json_slice_val(const char *v) {
    const char *end = skip_json_val(v);
    size_t n = (size_t)(end - v);
    char *s = (char *)malloc(n + 1);
    if (!s) return NULL;
    memcpy(s, v, n);
    s[n] = '\0';
    return s;
}

/* Extract the JSON message object from SSE or plain JSON HTTP body. */
static char *extract_rpc_json(const char *body) {
    const char *p = skip_ws(body);
    if (*p == '{') return strdup(p);
    /* SSE: find last data: {...} */
    const char *last_data = NULL;
    const char *cur = body;
    while ((cur = strstr(cur, "data:")) != NULL) {
        const char *d = cur + 5;
        while (*d == ' ') d++;
        if (*d == '{') last_data = d;
        cur += 5;
    }
    if (!last_data) return strdup(body);
    const char *nl = strpbrk(last_data, "\r\n");
    if (!nl) return strdup(last_data);
    size_t n = (size_t)(nl - last_data);
    char *out = (char *)malloc(n + 1);
    memcpy(out, last_data, n);
    out[n] = '\0';
    return out;
}

static char *rpc_call_tool(
    const char *url, const char *token, const char *tool,
    const char *args_json, int timeout_s, int *out_ok
) {
    StrBuf req_body;
    sb_init(&req_body);
    sb_append(&req_body, "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":");
    sb_append_json_str(&req_body, tool);
    sb_append(&req_body, ",\"arguments\":");
    sb_append(&req_body, (args_json && args_json[0]) ? args_json : "{}");
    sb_append(&req_body, "}}");

    int status = 0;
    StrBuf resp_body;
    sb_init(&resp_body);
    if (http_post_json(url, token, req_body.data, timeout_s, &status, &resp_body) != 0) {
        sb_free(&req_body);
        sb_free(&resp_body);
        *out_ok = 0;
        return strdup("{\"ok\":false,\"error\":\"cannot reach smartcomp daemon\"}");
    }
    sb_free(&req_body);

    char *rpc_msg = extract_rpc_json(resp_body.data);
    sb_free(&resp_body);

    const char *err = json_obj_get(rpc_msg, "error");
    if (err || status >= 400) {
        *out_ok = 0;
        return rpc_msg;
    }
    const char *res = json_obj_get(rpc_msg, "result");
    if (!res) { *out_ok = 1; return rpc_msg; }
    const char *sc = json_obj_get(res, "structuredContent");
    if (sc && *skip_ws(sc) == '{') {
        char *out = json_slice_val(sc);
        free(rpc_msg);
        *out_ok = 1;
        return out;
    }
    /* Fallback: content[0].text */
    const char *cnt = json_obj_get(res, "content");
    if (cnt && *skip_ws(cnt) == '[') {
        const char *obj = strchr(cnt, '{');
        if (obj) {
            const char *txt = json_obj_get(obj, "text");
            if (txt) {
                char *unq = json_unquote(txt);
                free(rpc_msg);
                *out_ok = 1;
                return unq ? unq : strdup("{}");
            }
        }
    }
    *out_ok = 1;
    return rpc_msg;
}

static void print_compact_state(const char *payload, int limit) {
    const char *yv = json_obj_get(payload, "yaml");
    if (!yv) { puts(payload); return; }
    char *yaml = json_unquote(yv);
    if (!yaml) { puts(payload); return; }
    int in_els = 0, el_count = 0, total_els = 0;
    char *line = yaml;
    while (line && *line) {
        char *next = strchr(line, '\n');
        if (next) *next = '\0';
        char *trim = line;
        while (*trim == ' ') trim++;
        if (strncmp(trim, "elements:", 9) == 0) {
            in_els = 1;
            puts(trim);
        } else if (in_els) {
            total_els++;
            if (limit <= 0 || el_count < limit) {
                puts(line);
                el_count++;
            }
        } else {
            puts(line);
        }
        line = next ? (next + 1) : NULL;
    }
    if (limit > 0 && total_els > el_count) {
        printf("  ... %d more (sc find TEXT)\n", total_els - el_count);
    }
    free(yaml);
}

static void usage(void) {
    puts(
        "sc - native C CLI for SmartComp (CLI-Anything style)\n\n"
        "Usage: sc [--json] [--session NAME] <command> [args]\n\n"
        "Commands:\n"
        "  state [--limit N] [--window ID]   Compact YAML screen state\n"
        "  find TEXT [--limit N]             Find matching controls\n"
        "  click [ID] [--label TXT] [--button B] [--count N]\n"
        "  type TEXT [--id ID]               Type into element or focus\n"
        "  key COMBO                         Send key or chord (ctrl+l, Return)\n"
        "  scroll AMOUNT [--x X] [--y Y]     Scroll wheel ticks\n"
        "  win | focus WID | close WID       Window operations\n"
        "  launch APP [--real] [--force]     Launch allowlisted app\n"
        "  do GOAL [--app A] [--url U] [--file F] [--caption C] [--timeout T]\n"
        "  guide TASK_ID INSTRUCTION         Resume pending task\n"
        "  read X Y W H                      OCR screen region\n"
        "  shot [PATH]                       Save screenshot\n"
        "  clip [TEXT]                       Get or set clipboard\n"
        "  lock | health | brain | skills | events | tools\n"
        "  call TOOL [JSON_ARGS]             Invoke any daemon tool\n"
    );
}

int main(int argc, char **argv) {
    int as_json = 0;
    const char *session = NULL;
    int argi = 1;
    while (argi < argc) {
        if (strcmp(argv[argi], "--json") == 0) { as_json = 1; argi++; }
        else if (strcmp(argv[argi], "--session") == 0 && argi + 1 < argc) {
            session = argv[argi + 1]; argi += 2;
        } else if (strcmp(argv[argi], "-h") == 0 || strcmp(argv[argi], "--help") == 0) {
            usage(); return 0;
        } else break;
    }
    if (argi >= argc) { usage(); return 1; }

    char token[256] = {0};
    if (read_token_file(token, sizeof(token)) != 0) {
        fprintf(stderr, "sc: cannot read smartcomp token\n");
        return 1;
    }
    char url[512] = "http://127.0.0.1:8791/mcp";
    const char *env_url = getenv("SMARTCOMP_URL");
    if (env_url && env_url[0]) snprintf(url, sizeof(url), "%s", env_url);

    if (session && session[0]) {
        StrBuf sargs;
        sb_init(&sargs);
        sb_append(&sargs, "{\"name\":");
        sb_append_json_str(&sargs, session);
        sb_append(&sargs, "}");
        int sok = 0;
        char *ep = rpc_call_tool(url, token, "session_endpoint", sargs.data, 60, &sok);
        sb_free(&sargs);
        const char *mcp = json_obj_get(ep, "mcp");
        const char *surl = mcp ? json_obj_get(mcp, "url") : NULL;
        if (!surl) {
            fprintf(stderr, "sc: session '%s' unavailable: %s\n", session, ep);
            free(ep);
            return 1;
        }
        char *u = json_unquote(surl);
        if (u) { snprintf(url, sizeof(url), "%s", u); free(u); }
        const char *hdrs = json_obj_get(mcp, "headers");
        const char *auth = hdrs ? json_obj_get(hdrs, "Authorization") : NULL;
        if (auth) {
            char *av = json_unquote(auth);
            if (av) {
                char *sp = strrchr(av, ' ');
                if (sp) snprintf(token, sizeof(token), "%s", sp + 1);
                free(av);
            }
        }
        free(ep);
    }

    const char *cmd = argv[argi++];
    const char *tool = NULL;
    int timeout_s = 120;
    int limit = 40;
    StrBuf args;
    sb_init(&args);
    sb_append(&args, "{");

    if (strcmp(cmd, "state") == 0) {
        tool = "state_yaml";
        const char *win = NULL;
        for (int i = argi; i < argc; ++i) {
            if (strcmp(argv[i], "--limit") == 0 && i + 1 < argc) limit = atoi(argv[++i]);
            else if (strcmp(argv[i], "--window") == 0 && i + 1 < argc) win = argv[++i];
        }
        if (win) { sb_append(&args, "\"window_id\":"); sb_append_json_str(&args, win); }
    } else if (strcmp(cmd, "find") == 0 && argi < argc) {
        tool = "find";
        const char *q = argv[argi++];
        int flim = 12;
        for (int i = argi; i < argc; ++i) {
            if (strcmp(argv[i], "--limit") == 0 && i + 1 < argc) flim = atoi(argv[++i]);
        }
        char num[32]; snprintf(num, sizeof(num), "%d", flim);
        sb_append(&args, "\"text\":"); sb_append_json_str(&args, q);
        sb_append(&args, ",\"limit\":"); sb_append(&args, num);
    } else if (strcmp(cmd, "click") == 0) {
        tool = "click_element";
        const char *tgt = NULL, *lbl = NULL, *btn = "left";
        int cnt = 1;
        for (int i = argi; i < argc; ++i) {
            if (strcmp(argv[i], "--label") == 0 && i + 1 < argc) lbl = argv[++i];
            else if (strcmp(argv[i], "--button") == 0 && i + 1 < argc) btn = argv[++i];
            else if (strcmp(argv[i], "--count") == 0 && i + 1 < argc) cnt = atoi(argv[++i]);
            else if (!tgt) tgt = argv[i];
        }
        char num[32]; snprintf(num, sizeof(num), "%d", cnt);
        sb_append(&args, "\"button\":"); sb_append_json_str(&args, btn);
        sb_append(&args, ",\"count\":"); sb_append(&args, num);
        if (tgt) { sb_append(&args, ",\"element_id\":"); sb_append_json_str(&args, tgt); }
        if (lbl) { sb_append(&args, ",\"label\":"); sb_append_json_str(&args, lbl); }
    } else if (strcmp(cmd, "type") == 0 && argi < argc) {
        tool = "type_text";
        timeout_s = 180;
        const char *txt = argv[argi++];
        const char *eid = NULL;
        for (int i = argi; i < argc; ++i) {
            if (strcmp(argv[i], "--id") == 0 && i + 1 < argc) eid = argv[++i];
        }
        sb_append(&args, "\"text\":"); sb_append_json_str(&args, txt);
        if (eid) { sb_append(&args, ",\"element_id\":"); sb_append_json_str(&args, eid); }
    } else if (strcmp(cmd, "key") == 0 && argi < argc) {
        tool = "key";
        sb_append(&args, "\"combo\":"); sb_append_json_str(&args, argv[argi]);
    } else if (strcmp(cmd, "scroll") == 0 && argi < argc) {
        tool = "scroll";
        int amt = atoi(argv[argi++]);
        char num[32]; snprintf(num, sizeof(num), "%d", amt);
        sb_append(&args, "\"amount\":"); sb_append(&args, num);
        for (int i = argi; i < argc; ++i) {
            if (strcmp(argv[i], "--x") == 0 && i + 1 < argc) {
                snprintf(num, sizeof(num), "%d", atoi(argv[++i]));
                sb_append(&args, ",\"x\":"); sb_append(&args, num);
            } else if (strcmp(argv[i], "--y") == 0 && i + 1 < argc) {
                snprintf(num, sizeof(num), "%d", atoi(argv[++i]));
                sb_append(&args, ",\"y\":"); sb_append(&args, num);
            }
        }
    } else if (strcmp(cmd, "win") == 0) {
        tool = "list_windows";
    } else if (strcmp(cmd, "focus") == 0 && argi < argc) {
        tool = "focus_window";
        sb_append(&args, "\"window_id\":"); sb_append_json_str(&args, argv[argi]);
    } else if (strcmp(cmd, "close") == 0 && argi < argc) {
        tool = "close_window";
        sb_append(&args, "\"window_id\":"); sb_append_json_str(&args, argv[argi]);
    } else if (strcmp(cmd, "launch") == 0 && argi < argc) {
        tool = "launch_app";
        timeout_s = 180;
        const char *name = argv[argi++];
        int force = 0, real_p = 0;
        for (int i = argi; i < argc; ++i) {
            if (strcmp(argv[i], "--force") == 0) force = 1;
            else if (strcmp(argv[i], "--real") == 0) real_p = 1;
        }
        sb_append(&args, "\"name\":"); sb_append_json_str(&args, name);
        sb_append(&args, ",\"force\":"); sb_append(&args, force ? "true" : "false");
        if (real_p) sb_append(&args, ",\"profile\":\"real\"");
    } else if (strcmp(cmd, "do") == 0 && argi < argc) {
        tool = "do";
        const char *goal = argv[argi++];
        const char *app = NULL, *furl = NULL, *file = NULL, *cap = NULL;
        int dt = 180;
        for (int i = argi; i < argc; ++i) {
            if (strcmp(argv[i], "--app") == 0 && i + 1 < argc) app = argv[++i];
            else if (strcmp(argv[i], "--url") == 0 && i + 1 < argc) furl = argv[++i];
            else if (strcmp(argv[i], "--file") == 0 && i + 1 < argc) file = argv[++i];
            else if (strcmp(argv[i], "--caption") == 0 && i + 1 < argc) cap = argv[++i];
            else if (strcmp(argv[i], "--timeout") == 0 && i + 1 < argc) dt = atoi(argv[++i]);
        }
        timeout_s = dt + 60;
        char num[32]; snprintf(num, sizeof(num), "%d", dt);
        sb_append(&args, "\"goal\":"); sb_append_json_str(&args, goal);
        sb_append(&args, ",\"timeout\":"); sb_append(&args, num);
        if (app) { sb_append(&args, ",\"app\":"); sb_append_json_str(&args, app); }
        if (furl) { sb_append(&args, ",\"url\":"); sb_append_json_str(&args, furl); }
        if (file) { sb_append(&args, ",\"file\":"); sb_append_json_str(&args, file); }
        if (cap) { sb_append(&args, ",\"caption\":"); sb_append_json_str(&args, cap); }
    } else if (strcmp(cmd, "guide") == 0 && argi + 1 < argc) {
        tool = "guide";
        timeout_s = 240;
        sb_append(&args, "\"task_id\":"); sb_append_json_str(&args, argv[argi]);
        sb_append(&args, ",\"instruction\":"); sb_append_json_str(&args, argv[argi + 1]);
    } else if (strcmp(cmd, "read") == 0 && argi + 3 < argc) {
        tool = "read_region";
        char num[128];
        snprintf(num, sizeof(num), "\"x\":%d,\"y\":%d,\"width\":%d,\"height\":%d",
                 atoi(argv[argi]), atoi(argv[argi + 1]), atoi(argv[argi + 2]), atoi(argv[argi + 3]));
        sb_append(&args, num);
    } else if (strcmp(cmd, "shot") == 0) {
        tool = "screenshot";
        const char *p = (argi < argc) ? argv[argi] : "/tmp/sc_shot.png";
        sb_append(&args, "\"path\":"); sb_append_json_str(&args, p);
    } else if (strcmp(cmd, "clip") == 0) {
        if (argi < argc) {
            tool = "clipboard_set";
            sb_append(&args, "\"text\":"); sb_append_json_str(&args, argv[argi]);
        } else {
            tool = "clipboard_get";
        }
    } else if (strcmp(cmd, "lock") == 0) {
        tool = "lock_state";
    } else if (strcmp(cmd, "health") == 0) {
        tool = "health";
        as_json = 1;
    } else if (strcmp(cmd, "brain") == 0) {
        tool = "brain_status";
        as_json = 1;
    } else if (strcmp(cmd, "skills") == 0) {
        tool = "list_skills";
        as_json = 1;
    } else if (strcmp(cmd, "events") == 0) {
        tool = "events";
        sb_append(&args, "\"limit\":10");
        as_json = 1;
    } else if (strcmp(cmd, "call") == 0 && argi < argc) {
        tool = argv[argi++];
        sb_free(&args);
        sb_init(&args);
        sb_append(&args, (argi < argc) ? argv[argi] : "{}");
        for (int i = argi + 1; i < argc; ++i) {
            if (strcmp(argv[i], "--timeout") == 0 && i + 1 < argc) timeout_s = atoi(argv[++i]);
        }
        as_json = 1;
        goto invoke;
    } else if (strcmp(cmd, "tools") == 0) {
        int status = 0;
        StrBuf resp;
        sb_init(&resp);
        if (http_post_json(url, token, "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/list\",\"params\":{}}",
                           15, &status, &resp) == 0) {
            char *msg = extract_rpc_json(resp.data);
            puts(msg);
            free(msg);
        }
        sb_free(&resp);
        sb_free(&args);
        return 0;
    } else {
        usage();
        sb_free(&args);
        return 1;
    }
    sb_append(&args, "}");

invoke:;
    int ok = 0;
    char *out = rpc_call_tool(url, token, tool, args.data, timeout_s, &ok);
    sb_free(&args);
    if (as_json) {
        puts(out);
    } else if (strcmp(cmd, "state") == 0) {
        print_compact_state(out, limit);
    } else if (strcmp(cmd, "shot") == 0) {
        const char *p = json_obj_get(out, "path");
        if (p) { char *u = json_unquote(p); puts(u ? u : out); free(u); }
        else puts(out);
    } else if (strcmp(cmd, "clip") == 0 && argi < argc) {
        puts(ok ? "ok" : out);
    } else if (strcmp(cmd, "clip") == 0) {
        const char *t = json_obj_get(out, "text");
        if (t) { char *u = json_unquote(t); puts(u ? u : ""); free(u); }
        else puts(out);
    } else if (strcmp(cmd, "read") == 0) {
        const char *t = json_obj_get(out, "text");
        if (t) { char *u = json_unquote(t); puts(u ? u : out); free(u); }
        else puts(out);
    } else {
        puts(out);
    }
    free(out);
    return ok ? 0 : 1;
}
