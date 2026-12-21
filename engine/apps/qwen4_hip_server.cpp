#include "qwen4/model_path.hpp"
#include "qwen4/engine.hpp"
#include "qwen4/tokenizer.hpp"
#include "qwen4/vram_guard.hpp"
#include "vision_mtmd.hpp"

#include "httplib.h"
#include "json.hpp"

#ifdef _WIN32
#include <windows.h>
#endif
#include <filesystem>
#include <functional>
#include <new>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

// ordered_json keeps object keys in insertion order. Tool-call arguments must keep the order the
// model generated them in (and the client sends back): the next request re-renders them, and only a
// token-identical history lets the engine reuse its KV cache. The tools block is rendered like the
// chat template's `tojson`, which does not sort keys either.
using json = nlohmann::ordered_json;

namespace {

httplib::Server * g_server = nullptr;
std::atomic<bool> g_shutdown{false};

void handle_signal(int) {
    g_shutdown.store(true);
    if (g_server) g_server->stop();
}

int64_t unix_now() {
    return (int64_t)std::time(nullptr);
}

// VRAM the process uses beyond its WDDM budget: WDDM keeps that much of the process's GPU memory in system RAM (it still
// counts as "local" usage in DXGI, the perf counter "Shared Usage" grows instead). Measured on the XTX (2026-12-18):
// q8_0 KV at 256K = 958 MiB over budget -> ~1.3 GB moved, decode ~10 % slower; within budget nothing moves. The
// non-local usage itself is no indicator (pinned host tables + a constant ~204 MiB of the HIP runtime).
constexpr size_t kVramSpillWarnMiB = 64;

size_t vram_spill_mib(const qwen4::WddmMemory & wm) {
    return wm.local_mib > wm.budget_mib ? wm.local_mib - wm.budget_mib : 0;
}

std::string make_req_id(const char * prefix) {
    static std::atomic<uint64_t> counter{1};
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%s-%lld-%llu", prefix,
                  (long long)unix_now(), (unsigned long long)counter.fetch_add(1));
    return std::string(buf);
}

// Extract plain text from OpenAI message.content (string or [{"type":"text","text":"..."}])
std::string extract_content_text(const json & content) {
    if (content.is_string()) return content.get<std::string>();
    if (content.is_array()) {
        std::string out;
        for (const auto & item : content) {
            if (item.is_string()) {
                out += item.get<std::string>();
            } else if (item.is_object() && item.value("type", "") == "text") {
                out += item.value("text", "");
            }
        }
        return out;
    }
    return {};
}

bool is_image_part(const json & item) {
    if (!item.is_object()) return false;
    const std::string t = item.value("type", "");
    return t == "image_url" || t == "image" || t == "input_image";
}

bool content_has_image(const json & content) {
    if (!content.is_array()) return false;
    for (const auto & item : content) if (is_image_part(item)) return true;
    return false;
}

// Image data of a content part: OpenAI {"type":"image_url","image_url":{"url":...}} (or a plain string),
// {"type":"image","image":...}, {"type":"input_image","image_url":...} and Anthropic-style
// {"type":"image","source":{"type":"base64","data":...}}. Returns the decoded file bytes.
std::string image_part_bytes(const json & item) {
    auto str_of = [](const json & v) -> std::string {
        if (v.is_string()) return v.get<std::string>();
        if (v.is_object() && v.contains("url") && v["url"].is_string()) return v["url"].get<std::string>();
        return {};
    };
    std::string url;
    if (item.contains("image_url")) url = str_of(item["image_url"]);
    if (url.empty() && item.contains("image")) url = str_of(item["image"]);
    if (url.empty() && item.contains("source") && item["source"].is_object()) {
        const auto & s = item["source"];
        if (s.contains("data") && s["data"].is_string()) url = s["data"].get<std::string>();
        else if (s.contains("url") && s["url"].is_string()) url = s["url"].get<std::string>();
    }
    if (url.empty()) throw std::invalid_argument("image content part without image data");
    return qwen4::decode_image_url(url);
}

// Appends <|vision_start|> + one placeholder per image token + <|vision_end|> for an image content part.
using PushImageFn = std::function<void(const json & part, std::vector<int32_t> & ids)>;

std::string trim_ws(const std::string & s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\n' || s[a] == '\r')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\n' || s[b - 1] == '\r')) --b;
    return s.substr(a, b - a);
}

// Map: function_name -> (param_name -> json schema type string)
using ToolSchemaMap = std::unordered_map<std::string, std::unordered_map<std::string, std::string>>;

ToolSchemaMap build_tool_schema_map(const json & tools) {
    ToolSchemaMap out;
    if (!tools.is_array()) return out;
    for (const auto & t : tools) {
        if (!t.is_object()) continue;
        const json & fn = t.contains("function") && t["function"].is_object() ? t["function"] : t;
        const std::string name = fn.value("name", "");
        if (name.empty()) continue;
        auto & pmap = out[name];
        if (fn.contains("parameters") && fn["parameters"].is_object()) {
            const auto & params = fn["parameters"];
            if (params.contains("properties") && params["properties"].is_object()) {
                for (auto it = params["properties"].begin(); it != params["properties"].end(); ++it) {
                    if (it.value().is_object() && it.value().contains("type")) {
                        if (it.value()["type"].is_string()) {
                            pmap[it.key()] = it.value()["type"].get<std::string>();
                        } else if (it.value()["type"].is_array()) {
                            for (const auto & tv : it.value()["type"]) {
                                if (tv.is_string() && tv.get<std::string>() != "null") {
                                    pmap[it.key()] = tv.get<std::string>();
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return out;
}

// Parse one Qwen4 <tool_call>...</tool_call> body into an OpenAI tool_call JSON object.
// Supports native Qwen4 XML:
//   <function=name>\n<parameter=k>\nv\n</parameter>\n</function>
// as well as JSON fallback: {"name": "...", "arguments": {...}}.
bool parse_qwen4_tool_call(const std::string & body, const ToolSchemaMap & schemas, json & out_tc) {
    // 1. Native Qwen4 XML format
    const size_t fn_pos = body.find("<function=");
    if (fn_pos != std::string::npos) {
        const size_t fn_end = body.find('>', fn_pos + 10);
        if (fn_end == std::string::npos) return false;
        const std::string fn_name = trim_ws(body.substr(fn_pos + 10, fn_end - (fn_pos + 10)));
        if (fn_name.empty()) return false;

        const size_t close_fn = body.find("</function>", fn_end + 1);
        const size_t limit = (close_fn != std::string::npos) ? close_fn : body.size();

        json args = json::object();
        const auto * pmap = (schemas.count(fn_name) ? &schemas.at(fn_name) : nullptr);

        size_t pos = fn_end + 1;
        while (pos < limit) {
            const size_t p_pos = body.find("<parameter=", pos);
            if (p_pos == std::string::npos || p_pos >= limit) break;
            const size_t p_end = body.find('>', p_pos + 11);
            if (p_end == std::string::npos || p_end >= limit) break;
            const std::string p_name = trim_ws(body.substr(p_pos + 11, p_end - (p_pos + 11)));

            const size_t v_start = p_end + 1;
            const size_t v_end = body.find("</parameter>", v_start);
            if (v_end == std::string::npos || v_end > limit) break;

            std::string val = body.substr(v_start, v_end - v_start);
            // Exact inverse of Qwen4 template `<parameter=k>\n{v}\n</parameter>`: strip 1 leading & 1 trailing \n
            if (!val.empty() && val.front() == '\n') val.erase(0, 1);
            if (!val.empty() && val.back() == '\n')  val.pop_back();

            // Coerce to typed JSON when schema declares non-string type (int, number, bool, array, object)
            bool coerced = false;
            if (pmap && pmap->count(p_name)) {
                const std::string & ptype = pmap->at(p_name);
                if (ptype == "boolean") {
                    std::string low = trim_ws(val);
                    for (char & c : low) if (c >= 'A' && c <= 'Z') c = (char)(c + 32);
                    if (low == "true" || low == "1")       { args[p_name] = true;  coerced = true; }
                    else if (low == "false" || low == "0") { args[p_name] = false; coerced = true; }
                } else if (ptype != "string") {
                    try {
                        args[p_name] = json::parse(trim_ws(val));
                        coerced = true;
                    } catch (...) {}
                }
            }
            if (!coerced) args[p_name] = val;
            pos = v_end + 12; // strlen("</parameter>")
        }

        out_tc = {
            {"id", make_req_id("call")},
            {"type", "function"},
            {"function", {
                {"name", fn_name},
                {"arguments", args.dump()}
            }}
        };
        return true;
    }

    // 2. JSON fallback: {"name": "...", "arguments": {...}}
    const std::string trimmed = trim_ws(body);
    if (!trimmed.empty() && trimmed.front() == '{') {
        try {
            auto j = json::parse(trimmed);
            if (j.is_object() && j.contains("name") && j["name"].is_string()) {
                std::string args_str = "{}";
                if (j.contains("arguments")) {
                    args_str = j["arguments"].is_string()
                        ? j["arguments"].get<std::string>()
                        : j["arguments"].dump();
                }
                out_tc = {
                    {"id", make_req_id("call")},
                    {"type", "function"},
                    {"function", {
                        {"name", j["name"].get<std::string>()},
                        {"arguments", args_str}
                    }}
                };
                return true;
            }
        } catch (...) {}
    }
    return false;
}

std::string render_qwen4_tools_block(const json & tools) {
    std::string out = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                      "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
    for (const auto & tool : tools) {
        if (!tool.is_object()) continue;
        if (tool.value("type", "") == "function" && tool.contains("function")) {
            out += tool.dump();
        } else if (tool.contains("function")) {
            out += json{{"type", "function"}, {"function", tool["function"]}}.dump();
        } else {
            out += json{{"type", "function"}, {"function", tool}}.dump();
        }
        out += "\n";
    }
    out += "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
           "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
           "{parameter-value}\n</parameter>\n</function>\n</tool_call>";
    return out;
}

// Build exact Qwen4 ChatML token sequence matching tokenizer.chat_template in GGUF,
// with strict anti-injection (message data uses parse_special=false!).
std::vector<int32_t> format_qwen4_chat_tokens(
    const qwen4::Qwen4Tokenizer & tok,
    const json & raw_messages,
    const json & tools,
    const std::string & effort,
    bool preserve_thinking,
    const PushImageFn & push_image = nullptr)
{
    std::vector<int32_t> ids;
    auto push_tok = [&](int32_t id) { ids.push_back(id); };
    auto push_text = [&](const std::string & s) {
        if (s.empty()) return;
        auto v = tok.encode(s, false);
        ids.insert(ids.end(), v.begin(), v.end());
    };
    // render_content() of the template for system / user / tool messages: text parts concatenated, an image part
    // becomes '<|vision_start|><|image_pad|><|vision_end|>' with the pad expanded to the image's tokens.
    auto push_content = [&](const json & m) {
        if (!m.contains("content")) return;
        const json & c = m["content"];
        if (!content_has_image(c)) { push_text(extract_content_text(c)); return; }
        std::string buf;
        for (const auto & item : c) {
            if (item.is_string()) {
                buf += item.get<std::string>();
            } else if (is_image_part(item)) {
                if (!push_image) throw std::invalid_argument("image input is not supported: the server was started without a vision projector (--mmproj)");
                push_text(buf);
                buf.clear();
                push_image(item, ids);
            } else if (item.is_object() && item.value("type", "") == "text") {
                buf += item.value("text", "");
            }
        }
        push_text(buf);
    };

    const int32_t im_start = tok.im_start_id();
    const int32_t im_end   = tok.im_end_id();
    const int32_t th_start = tok.think_start();
    const int32_t th_end   = tok.think_end();
    const int32_t tc_start = tok.token_id("<tool_call>");
    const int32_t tc_end   = tok.token_id("</tool_call>");
    const int32_t nl_id    = tok.token_id("Ċ"); // '\n' (198)

    auto push_nl = [&]() {
        if (nl_id >= 0) push_tok(nl_id);
        else push_text("\n");
    };

    // 1. Qwen4 native system preamble (Reasoning effort + optional # Tools XML block)
    push_tok(im_start);
    push_text("system");
    push_nl();
    push_text("Reasoning effort is set to " + effort + ".");
    if (tools.is_array() && !tools.empty()) {
        push_text("\n\n");
        // Note: inside the tools instruction example, <tool_call> and </tool_call> are literal instructions
        // (matching Qwen4 chat_template where template control tags are parsed as special tokens or text)
        auto tv = tok.encode(render_qwen4_tools_block(tools), true);
        ids.insert(ids.end(), tv.begin(), tv.end());
    }
    push_tok(im_end);
    push_nl();

    // 2. Reorder contiguous tool-result runs to match preceding assistant's tool_calls[].id order
    std::vector<json> messages;
    if (raw_messages.is_array()) {
        std::vector<std::string> call_ids;
        struct PendingTool { int pos; json msg; };
        std::vector<PendingTool> pending;
        bool unresolved = false;

        auto flush_pending = [&]() {
            if (!pending.empty()) {
                if (!unresolved) {
                    std::stable_sort(pending.begin(), pending.end(),
                                     [](const PendingTool & a, const PendingTool & b) { return a.pos < b.pos; });
                }
                for (auto & pt : pending) messages.push_back(std::move(pt.msg));
                pending.clear();
            }
            unresolved = false;
        };

        for (const auto & m : raw_messages) {
            if (!m.is_object()) continue;
            if (m.value("role", "") != "tool") {
                flush_pending();
                if (m.value("role", "") == "assistant") {
                    call_ids.clear();
                    if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
                        for (const auto & c : m["tool_calls"]) {
                            if (c.is_object() && c.contains("id") && c["id"].is_string()) {
                                call_ids.push_back(c["id"].get<std::string>());
                            }
                        }
                    }
                }
                messages.push_back(m);
            } else {
                int match_pos = -1;
                if (m.contains("tool_call_id") && m["tool_call_id"].is_string()) {
                    const std::string cid = m["tool_call_id"].get<std::string>();
                    for (int k = 0; k < (int)call_ids.size(); ++k) {
                        if (call_ids[k] == cid) { match_pos = k; break; }
                    }
                }
                if (match_pos < 0) unresolved = true;
                pending.push_back({match_pos, m});
            }
        }
        flush_pending();
    }

    // Find last user message index (for preserve_thinking=false)
    int last_user_idx = -1;
    for (int i = 0; i < (int)messages.size(); ++i) {
        if (messages[i].value("role", "") == "user") last_user_idx = i;
    }

    // 3. Render each message matching Qwen4's exact Jinja template
    for (int i = 0; i < (int)messages.size(); ++i) {
        const auto & m = messages[i];
        std::string role = m.value("role", "user");
        if (role == "developer") role = "system";
        const std::string text = m.contains("content") ? extract_content_text(m["content"]) : "";

        if (role == "system" || role == "user") {
            push_tok(im_start);
            push_text(role);
            push_nl();
            push_content(m);
            push_tok(im_end);
            push_nl();
        } else if (role == "assistant") {
            std::string reasoning;
            if (preserve_thinking || i >= last_user_idx) {
                if (m.contains("reasoning_content") && m["reasoning_content"].is_string()) {
                    reasoning = trim_ws(m["reasoning_content"].get<std::string>());
                } else if (m.contains("reasoning") && m["reasoning"].is_string()) {
                    reasoning = trim_ws(m["reasoning"].get<std::string>());
                }
            }
            const std::string content = trim_ws(text);

            push_tok(im_start);
            push_text("assistant");
            push_nl();
            push_tok(th_start);
            push_text(reasoning);
            push_tok(th_end);
            push_text(content);

            if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
                for (const auto & tc : m["tool_calls"]) {
                    if (!tc.is_object()) continue;
                    std::string fn_name;
                    json args_obj = json::object();
                    if (tc.contains("function") && tc["function"].is_object()) {
                        fn_name = tc["function"].value("name", "");
                        if (tc["function"].contains("arguments")) {
                            const auto & a = tc["function"]["arguments"];
                            if (a.is_object()) args_obj = a;
                            else if (a.is_string()) {
                                try { args_obj = json::parse(a.get<std::string>()); } catch (...) {}
                            }
                        }
                    } else {
                        fn_name = tc.value("name", "");
                        if (tc.contains("arguments") && tc["arguments"].is_object()) args_obj = tc["arguments"];
                    }
                    // One encode() for the whole call body: the model generates it as one text, and encoding the
                    // pieces separately splits tokens at the seams (a value ending in "\n" + "\n</parameter>"
                    // gives '\n','\n' instead of the generated '\n\n'), which breaks KV reuse.
                    std::string body = "\n<function=" + fn_name + ">\n";
                    if (args_obj.is_object()) {
                        for (auto it = args_obj.begin(); it != args_obj.end(); ++it) {
                            body += "<parameter=" + it.key() + ">\n";
                            body += it.value().is_string() ? it.value().get<std::string>() : it.value().dump();
                            body += "\n</parameter>\n";
                        }
                    }
                    body += "</function>\n";
                    if (tc_start >= 0) push_tok(tc_start); else body = "<tool_call>" + body;
                    if (tc_end < 0) body += "</tool_call>";
                    push_text(body);
                    if (tc_end >= 0) push_tok(tc_end);
                }
            }
            push_tok(im_end);
            push_nl();
        } else if (role == "tool") {
            push_tok(im_start);
            push_text("tool");
            push_nl();
            push_content(m);
            push_nl();
            push_tok(im_end);
            push_nl();
        }
    }

    // 4. Generation prompt (exact match to Qwen4 template: <think> or <think></think>)
    push_tok(im_start);
    push_text("assistant");
    push_nl();
    push_tok(th_start);
    if (effort == "off") {
        push_tok(th_end);
    }
    return ids;
}

// KV reuse needs the new prompt to extend the cached history token for token. The client's history is re-rendered
// and re-tokenized canonically, but the model sometimes generates a non-canonical split of the same text
// (`est`+`ream` where encode() gives `estream`). Where the prompt and the cache are byte-identical, take the cached
// tokens (the KV cache was computed from exactly those, and the model conditioned on them while generating).
// Special tokens must match exactly; a stretch that only matches after more than kMaxRun tokens is a real change.
// Returns the prompt to use (unchanged if it does not extend the cache as text); *n_spots = realigned stretches.
std::vector<int32_t> align_prompt_to_cache(const qwen4::Qwen4Engine & eng, const qwen4::Qwen4Tokenizer & tok,
                                           const std::vector<int32_t> & prompt, int * n_spots) {
    constexpr size_t kMaxRun = 64;
    *n_spots = 0;
    const auto & hist = eng.token_history();
    if (hist.empty() || eng.pos() != (int)hist.size() || prompt.size() <= hist.size()) return prompt;
    size_t i = 0, j = 0;
    while (i < hist.size() && j < prompt.size() && hist[i] == prompt[j]) { ++i; ++j; }
    if (i == hist.size()) return prompt;                       // clean extension (or identical): nothing to do
    int spots = 0;
    std::string hb, pb;
    while (i < hist.size()) {
        if (j >= prompt.size()) return prompt;
        if (hist[i] == prompt[j]) { ++i; ++j; continue; }
        if (tok.is_special(hist[i]) || tok.is_special(prompt[j])) return prompt;
        // Misaligned stretch: extend the shorter byte string until both are equal; every step must stay a prefix.
        const size_t i0 = i, j0 = j;
        hb = tok.token_bytes(hist[i++]);
        pb = tok.token_bytes(prompt[j++]);
        while (hb != pb) {
            const size_t n = std::min(hb.size(), pb.size());
            if (hb.compare(0, n, pb, 0, n) != 0) return prompt;
            if (i - i0 > kMaxRun || j - j0 > kMaxRun) return prompt;
            if (hb.size() < pb.size()) {
                if (i >= hist.size() || tok.is_special(hist[i])) return prompt;
                hb += tok.token_bytes(hist[i++]);
            } else {
                if (j >= prompt.size() || tok.is_special(prompt[j])) return prompt;
                pb += tok.token_bytes(prompt[j++]);
            }
        }
        ++spots;
    }
    if (j >= prompt.size()) return prompt;                     // must add at least one new token
    std::vector<int32_t> out(hist);
    out.insert(out.end(), prompt.begin() + j, prompt.end());
    *n_spots = spots;
    return out;
}

// Requests / cached tokens that only the realignment kept reusable, since server start (/metrics).
std::atomic<uint64_t> g_realigned_requests{0};
std::atomic<uint64_t> g_realigned_tokens{0};

// Realign (see above) and log it; the result goes to generate_stream. Call with the engine locked.
std::vector<int32_t> prompt_for_engine(const qwen4::Qwen4Engine & eng, const qwen4::Qwen4Tokenizer & tok,
                                       const std::vector<int32_t> & prompt) {
    int spots = 0;
    std::vector<int32_t> out = align_prompt_to_cache(eng, tok, prompt, &spots);
    if (spots > 0) {
        g_realigned_requests.fetch_add(1);
        g_realigned_tokens.fetch_add(eng.token_history().size());
        std::printf("[reuse] realigned %d re-tokenized stretch%s to the cached tokens (prompt %zu -> %zu tokens)\n",
                    spots, spots == 1 ? "" : "es", prompt.size(), out.size());
        std::fflush(stdout);
    }
    return out;
}

// A follow-up request (prompt shares at least half of the cached history) that cannot reuse the cache logs one line
// with the tokens where it leaves the cache: "[reuse] miss ...". QWEN4_REUSE_DEBUG=1 prints every non-extension
// in detail (text before the divergence + the next tokens of the cache and of the new prompt). Call with the engine
// locked, after prompt_for_engine.
void debug_reuse_miss(const qwen4::Qwen4Engine & eng, const qwen4::Qwen4Tokenizer & tok, const std::vector<int32_t> & prompt) {
    static const bool on = [] { const char * e = std::getenv("QWEN4_REUSE_DEBUG"); return e && *e && *e != '0'; }();
    const auto & hist = eng.token_history();
    if (hist.empty() || eng.pos() != (int)hist.size()) return;
    const size_t lim = std::min(hist.size(), prompt.size());
    size_t c = 0;
    while (c < lim && hist[c] == prompt[c]) ++c;
    if (c == hist.size() && prompt.size() > hist.size()) return;   // clean extension: reused
    if (!on) {
        if (2 * c < hist.size()) return;                             // a different conversation, not a miss
        auto piece = [&](int32_t t) {
            std::string s = tok.decode({t}, false), o;
            for (char ch : s) o += ch == '\n' ? std::string("\\n") : ch == '\r' ? std::string("\\r") : std::string(1, ch);
            return o;
        };
        auto seq = [&](const std::vector<int32_t> & v, size_t from, size_t n) {
            std::string o;
            for (size_t i = from; i < std::min(v.size(), from + n); ++i) o += (i > from ? "|" : "") + piece(v[i]);
            return o;
        };
        const size_t b = c > 6 ? c - 6 : 0;
        std::printf("[reuse] miss %zu tokens before the cache end: ...%s >> cache '%s' vs prompt '%s'\n",
                    hist.size() - c, seq(hist, b, c - b).c_str(), seq(hist, c, 8).c_str(), seq(prompt, c, 8).c_str());
        std::fflush(stdout);
        return;
    }
    auto esc = [](const std::string & s) {
        std::string o;
        for (char ch : s) {
            if (ch == '\n') o += "\\n";
            else if (ch == '\r') o += "\\r";
            else if (ch == '\t') o += "\\t";
            else o += ch;
        }
        return o;
    };
    auto toks = [&](const std::vector<int32_t> & v, size_t from, size_t n) {
        std::string o;
        for (size_t i = from; i < std::min(v.size(), from + n); ++i)
            o += std::to_string(v[i]) + ":'" + esc(tok.decode({v[i]}, false)) + "' ";
        return o;
    };
    const size_t b = c > 80 ? c - 80 : 0;
    std::printf("[reuse-debug] cached=%zu prompt=%zu common=%zu (%zd tokens before the cache end)\n", hist.size(),
                prompt.size(), c, (ptrdiff_t)hist.size() - (ptrdiff_t)c);
    std::printf("[reuse-debug]   before: \"%s\"\n",
                esc(tok.decode(std::vector<int32_t>(hist.begin() + b, hist.begin() + c), false)).c_str());
    std::printf("[reuse-debug]   cache : %s\n", toks(hist, c, 24).c_str());
    std::printf("[reuse-debug]   prompt: %s\n", toks(prompt, c, 24).c_str());
    std::printf("[reuse-debug]   cache text : \"%s\"\n",
                esc(tok.decode(std::vector<int32_t>(hist.begin() + c, hist.begin() + std::min(hist.size(), c + 120)), false)).c_str());
    std::printf("[reuse-debug]   prompt text: \"%s\"\n",
                esc(tok.decode(std::vector<int32_t>(prompt.begin() + c, prompt.begin() + std::min(prompt.size(), c + 120)), false)).c_str());
    std::fflush(stdout);
}

// Streaming stop-string holdback filter: prevents partial stop strings from leaking out over SSE!
class StopStringFilter {
public:
    explicit StopStringFilter(std::vector<std::string> stops) : stops_(std::move(stops)) {
        for (const auto & s : stops_) {
            if (s.size() > max_stop_len_) max_stop_len_ = s.size();
        }
    }

    // Push newly decoded valid UTF-8 chunk. Returns safe-to-emit prefix; sets `hit_stop=true` if matched.
    std::string push(const std::string & chunk, bool & hit_stop) {
        hit_stop = false;
        if (stops_.empty()) return chunk;
        buf_.append(chunk);
        size_t earliest = std::string::npos;
        for (const auto & s : stops_) {
            if (s.empty()) continue;
            size_t f = buf_.find(s);
            if (f != std::string::npos && f < earliest) earliest = f;
        }
        if (earliest != std::string::npos) {
            hit_stop = true;
            std::string out = buf_.substr(0, earliest);
            buf_.clear();
            return out;
        }
        if (buf_.size() >= max_stop_len_) {
            size_t safe = buf_.size() - (max_stop_len_ - 1);
            // Don't split a UTF-8 continuation byte!
            while (safe > 0 && ((unsigned char)buf_[safe] & 0xC0) == 0x80) --safe;
            std::string out = buf_.substr(0, safe);
            buf_.erase(0, safe);
            return out;
        }
        return {};
    }

    std::string flush() {
        std::string out = std::move(buf_);
        buf_.clear();
        return out;
    }

private:
    std::vector<std::string> stops_;
    size_t max_stop_len_ = 0;
    std::string buf_;
};

struct ServerMetrics {
    std::atomic<uint64_t> requests_total{0};
    std::atomic<uint64_t> tokens_generated_total{0};
    std::atomic<uint64_t> prompt_tokens_total{0};
    // KV-cache reuse since server start. A "follow-up" is a request whose prompt shares at least half of the cached
    // history (a continued conversation); a miss is a follow-up that could not reuse the cache (the client changed
    // earlier history - the engine cannot rewind the recurrent state).
    std::atomic<uint64_t> prompt_tokens_reused_total{0};
    std::atomic<uint64_t> followup_requests_total{0};
    std::atomic<uint64_t> reuse_requests_total{0};
    std::atomic<uint64_t> reuse_miss_requests_total{0};
    std::atomic<uint64_t> reuse_miss_tokens_total{0};      // common prefix tokens prefilled again in misses
    std::atomic<uint64_t> prefill_big_tokens_total{0};     // prefills >= 512 tokens: for the average prefill rate
    std::atomic<uint64_t> prefill_big_us_total{0};
    // MTP drafts since server start (all / from the prompt-aware extra draft rows).
    std::atomic<uint64_t> draft_proposed_total{0};
    std::atomic<uint64_t> draft_accepted_total{0};
    std::atomic<uint64_t> draft_extra_proposed_total{0};
    std::atomic<uint64_t> draft_extra_accepted_total{0};
    double last_decode_tps = 0.0;
    double last_prefill_tps = 0.0;
    double last_mtp_acc = 0.0;
};

// Prompt does not fit the context: answer 400 like OpenAI/vLLM (code context_length_exceeded) before any
// streaming starts, so clients can compact and retry. The message keeps the engine's wording too.
bool reject_prompt_too_long(httplib::Response & res, size_t n_prompt, int max_ctx) {
    if ((long long)n_prompt < (long long)max_ctx - 8) return false;
    res.status = 400;
    res.set_content(json{{"error", {
        {"message", "Prompt length exceeds engine max_ctx: this model's maximum context length is " +
                    std::to_string(max_ctx) + " tokens, but the prompt has " + std::to_string(n_prompt) + " tokens."},
        {"type", "invalid_request_error"},
        {"param", "messages"},
        {"code", "context_length_exceeded"}}}}.dump(), "application/json");
    return true;
}

void set_cors(httplib::Response & res) {
    res.set_header("Access-Control-Allow-Origin", "*");
    res.set_header("Access-Control-Allow-Headers", "Content-Type, Authorization");
    res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
}

} // namespace

int main(int argc, char ** argv) {
    std::string model_path = qwen4::default_model_path();
    std::string alias      = "qwen4-35b-a3b";
    std::string host       = "0.0.0.0";
    int         port       = 8080;

    qwen4::EngineOptions opts;
    opts.max_ctx           = 65536;
    opts.kv_type           = qwen4::KvQuantType::Q4_0;
    opts.enable_mtp        = true;
    opts.use_ic_draft_head = true;
    opts.draft_vocab_size  = 49152;
    opts.vram_margin_mib   = 1792;

    int  n_draft           = 2;
    bool use_graph         = true;
    bool default_thinking  = true;
    bool preserve_thinking = true;

    // Vision (image input): llama.cpp mtmd on the CPU or the GPU (--vision-device), see vision_mtmd.hpp
    qwen4::VisionEncoder::Options vis_opts;
    vis_opts.image_max_tokens = 1024;   // ~1 MP; the qwen3vl default (2116) costs ~4x the CPU time

    qwen4::SamplingParams default_sp;
    default_sp.temp             = 1.0f;
    default_sp.top_p            = 0.95f;
    default_sp.top_k            = 20;
    default_sp.min_p            = 0.0f;
    default_sp.presence_penalty = 0.0f;
    default_sp.repeat_penalty   = 1.0f;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char * flag) -> const char * {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "-m" || a == "--model") model_path = need(a.c_str());
        else if (a == "--alias") alias = need("--alias");
        else if (a == "--host") host = need("--host");
        else if (a == "--port") port = std::atoi(need("--port"));
        else if (a == "-c" || a == "--ctx" || a == "--ctx-size") opts.max_ctx = std::atoi(need(a.c_str()));
        else if (a == "--kv") {
            std::string kv = need("--kv");
            opts.kv_type = (kv == "q8_0") ? qwen4::KvQuantType::Q8_0 : qwen4::KvQuantType::Q4_0;
        } else if (a == "--mtp") n_draft = std::atoi(need("--mtp"));
        else if (a == "--draft-vocab") opts.draft_vocab_size = std::atoi(need("--draft-vocab"));
        else if (a == "--draft-extra") opts.draft_extra = std::atoi(need("--draft-extra"));
        else if (a == "--ic-head") opts.use_ic_draft_head = (std::atoi(need("--ic-head")) != 0);
        else if (a == "--vram-margin") opts.vram_margin_mib = (size_t)std::atoi(need("--vram-margin"));
        else if (a == "--graph") use_graph = (std::atoi(need("--graph")) != 0);
        else if (a == "--temp") default_sp.temp = std::strtof(need("--temp"), nullptr);
        else if (a == "--top-p") default_sp.top_p = std::strtof(need("--top-p"), nullptr);
        else if (a == "--top-k") default_sp.top_k = std::atoi(need("--top-k"));
        else if (a == "--min-p") default_sp.min_p = std::strtof(need("--min-p"), nullptr);
        else if (a == "--presence-penalty") default_sp.presence_penalty = std::strtof(need("--presence-penalty"), nullptr);
        else if (a == "--repeat-penalty") default_sp.repeat_penalty = std::strtof(need("--repeat-penalty"), nullptr);
        else if (a == "--reasoning") {
            std::string r = need("--reasoning");
            default_thinking = (r != "off" && r != "0" && r != "false");
        } else if (a == "--reasoning-preserve") {
            preserve_thinking = true;
        } else if (a == "--no-reasoning-preserve") {
            preserve_thinking = false;
        } else if (a == "--mmproj") vis_opts.mmproj = need("--mmproj");
        else if (a == "--vision-lib") vis_opts.lib_dir = need("--vision-lib");
        else if (a == "--vision-threads") vis_opts.n_threads = std::atoi(need("--vision-threads"));
        else if (a == "--image-max-tokens") vis_opts.image_max_tokens = std::atoi(need("--image-max-tokens"));
        else if (a == "--image-min-tokens") vis_opts.image_min_tokens = std::atoi(need("--image-min-tokens"));
        else if (a == "--vision-verbose") vis_opts.verbose = true;
        else if (a == "--vision-device") {
            const std::string d = need("--vision-device");
            if (d != "cpu" && d != "gpu") { std::fprintf(stderr, "--vision-device: cpu or gpu\n"); return 1; }
            vis_opts.use_gpu = d == "gpu";
        }
        else if (a == "-h" || a == "--help") {
            std::printf(
                "qwen4_hip_server — Bespoke RDNA3 (gfx1100) HIP OpenAI-compatible server for Qwen4-35B-A3B\n"
                "Usage: qwen4_hip_server [options]\n"
                "  -m, --model <path>         First GGUF shard path\n"
                "  --alias <name>             Model alias (default: qwen4-35b-a3b)\n"
                "  --host <addr>              Bind address (default: 0.0.0.0)\n"
                "  --port <port>              Bind port (default: 8080)\n"
                "  -c, --ctx <N>              Context length (default: 65536; supports up to 262144)\n"
                "  --kv <q4_0|q8_0>           KV cache quantization (default: q4_0)\n"
                "  --mtp <0..3>               NextN MTP draft tokens (default: 2; 0 disables MTP)\n"
                "  --draft-vocab <N>          Infinity-Cache draft head vocab (default: 49152)\n"
                "  --draft-extra <N>          add up to N prompt tokens outside the draft vocab to the draft head (default: 1024, 0 = off)\n"
                "  --vram-margin <MiB>        VRAM safety margin for desktop GPU (default: 1792)\n"
                "  --temp / --top-p / --top-k / --min-p / --presence-penalty / --repeat-penalty\n"
                "  --reasoning <on|off>       Default thinking mode (default: on)\n"
                "  --reasoning-preserve       Keep reasoning_content in multi-turn history\n"
                "  --mmproj <path>            Vision projector (mmproj-*.gguf): image input\n"
                "  --vision-device <cpu|gpu>  Where the image encoder runs (default: cpu = no VRAM). gpu = Vulkan on the\n"
                "                             engine's GPU if the VRAM left after loading the model holds it, else the CPU\n"
                "  --vision-lib <dir>         llama.cpp release folder with mtmd/llama/ggml DLLs (default: <exe dir>\\llama.cpp)\n"
                "  --vision-threads <N>       CPU threads of the vision encoder (default: hardware threads / 2)\n"
                "  --image-max-tokens <N>     Image size cap in tokens (32x32 px each; default: 1024)\n"
                "  --image-min-tokens <N>     Upscale small images to at least N tokens (default: model's)\n");
            return 0;
        }
    }

    if (n_draft <= 0) opts.enable_mtp = false;
    if (!vis_opts.mmproj.empty()) {
        opts.enable_images = true;
        vis_opts.text_model = model_path;
        if (vis_opts.lib_dir.empty()) {
#ifdef _WIN32
            wchar_t exe_w[32768];
            const DWORD n = GetModuleFileNameW(nullptr, exe_w, 32768);
            vis_opts.lib_dir = (std::filesystem::path(std::wstring(exe_w, n)).parent_path() / "llama.cpp").string();
#else
            vis_opts.lib_dir = (std::filesystem::canonical("/proc/self/exe").parent_path() / "llama.cpp").string();
#endif
        }
    }

    std::printf("[qwen4_hip_server] Loading GGUF tokenizer from %s ...\n", model_path.c_str());
    qwen4::Qwen4Tokenizer tokenizer;
    tokenizer.load_from_gguf(model_path);
    std::printf("[qwen4_hip_server] Tokenizer ready: vocab=%zu eos=%d think=(%d,%d)\n",
                tokenizer.vocab_size(), tokenizer.eos_id(), tokenizer.think_start(), tokenizer.think_end());

    qwen4::Qwen4Engine engine;
    engine.load(model_path, opts);
    engine.set_use_hip_graph(use_graph);

    // Vision encoder (optional: the server runs text-only if it cannot be loaded)
    qwen4::VisionEncoder vision;
    bool vision_on = false;
    const int32_t vision_start_id = tokenizer.token_id("<|vision_start|>");
    const int32_t vision_end_id   = tokenizer.token_id("<|vision_end|>");
    const int32_t image_pad_id    = tokenizer.token_id("<|image_pad|>");
    // GPU encoder only where it fits into the VRAM the engine left free (WDDM budget of this process): it must never
    // push the engine's own memory into system RAM. Before loading: the projector's weights alone must fit with a
    // reserve; after loading (weights + compute buffers allocated by the warmup): the process must still be within
    // its budget with the reserve left, else the encoder is unloaded and loaded again on the CPU.
    auto init_vision = [&](std::string & verr) -> bool {
        constexpr size_t kReserveMiB = 256;
        if (!vis_opts.use_gpu) return vision.init(vis_opts, verr);
        auto cpu_opts = vis_opts;
        cpu_opts.use_gpu = false;
        vis_opts.gpu_pci_id = qwen4::VramGuard::pci_bus_id(0);
        const auto wm = qwen4::VramGuard::query_wddm(0);
        std::error_code fec;
        const size_t weights_mib = (size_t)(std::filesystem::file_size(vis_opts.mmproj, fec) >> 20);
        const size_t headroom = wm.ok && wm.budget_mib > wm.local_mib ? wm.budget_mib - wm.local_mib : 0;
        if (wm.ok && headroom < weights_mib + kReserveMiB) {
            std::printf("[vision] GPU: not enough VRAM (headroom %zu MiB, the projector alone needs %zu MiB + %zu reserve)"
                        " -> encoder on the CPU\n", headroom, weights_mib, kReserveMiB);
            return vision.init(cpu_opts, verr);
        }
        if (!vision.init(vis_opts, verr)) return false;
        if (!vision.on_gpu()) return true;   // describe() says why
        const auto wm2 = qwen4::VramGuard::query_wddm(0);
        if (!wm2.ok) return true;
        const size_t used = wm2.local_mib > wm.local_mib ? wm2.local_mib - wm.local_mib : 0;
        if (wm2.local_mib + kReserveMiB > wm2.budget_mib) {
            std::printf("[vision] GPU: the encoder took %zu MiB, VRAM headroom left %lld MiB (< %zu reserve)"
                        " -> encoder on the CPU\n", used, (long long)wm2.budget_mib - (long long)wm2.local_mib, kReserveMiB);
            vision.reset();
            return vision.init(cpu_opts, verr);
        }
        std::printf("[vision] GPU: the encoder takes %zu MiB VRAM, headroom left %zu MiB\n", used,
                    wm2.budget_mib - wm2.local_mib);
        return true;
    };
    if (!vis_opts.mmproj.empty()) {
        std::string verr;
        const auto tv0 = std::chrono::steady_clock::now();
        if (!engine.images_enabled()) {
            std::printf("[vision] OFF: the engine cannot take images (see the engine log above)\n");
        } else if (vision_start_id < 0 || vision_end_id < 0 || image_pad_id != engine.image_token_id()) {
            std::printf("[vision] OFF: vocabulary has no <|vision_start|>/<|vision_end|>/<|image_pad|> = image token %d\n",
                        engine.image_token_id());
        } else if (!init_vision(verr)) {
            std::printf("[vision] OFF: %s\n", verr.c_str());
        } else if (vision.n_embd() != (int)engine.config().n_embd) {
            std::printf("[vision] OFF: projector output %d != n_embd %d\n", vision.n_embd(), (int)engine.config().n_embd);
        } else {
            vision_on = true;
            std::printf("[vision] ready in %.1f s: %s\n",
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - tv0).count(),
                        vision.describe().c_str());
        }
        std::fflush(stdout);
    }
    // Rendering of image content parts (nullptr without vision: such requests get a 400)
    auto make_push_image = [&](std::vector<qwen4::PromptImage> & imgs) -> PushImageFn {
        if (!vision_on) return nullptr;
        return [&vision, &imgs, vision_start_id, vision_end_id, image_pad_id](const json & part, std::vector<int32_t> & ids) {
            const auto img = vision.prepare(image_part_bytes(part));
            ids.push_back(vision_start_id);
            ids.insert(ids.end(), (size_t)img.nx * img.ny, image_pad_id);
            ids.push_back(vision_end_id);
            qwen4::PromptImage pi;
            pi.hash = img.hash;
            pi.nx = img.nx;
            pi.ny = img.ny;
            qwen4::VisionEncoder * v = &vision;
            const uint64_t h = img.hash;
            pi.embed = [v, h](std::vector<float> & out) { v->embed(h, out); };
            imgs.push_back(std::move(pi));
        };
    };

    // Warmup hipGraph capture (tiny 4-token run) so first real HTTP request has zero graph-capture latency!
    if (use_graph) {
        std::printf("[qwen4_hip_server] Warming up hipGraph capture...\n");
        std::vector<int32_t> warm_p = {tokenizer.im_start_id(), 846, 198, 9707, tokenizer.im_end_id()};
        qwen4::SamplingParams sp_g;
        sp_g.temp = 0.0f;
        (void)engine.generate_stream(warm_p, 8, n_draft, sp_g, {tokenizer.eos_id()}, nullptr);
        engine.reset_kv_and_state();
    }

    std::mutex engine_mtx;
    ServerMetrics metrics;

    httplib::Server svr;
    svr.set_read_timeout(600, 0);
    svr.set_write_timeout(600, 0);
    svr.set_idle_interval(0, 100000);
    g_server = &svr;
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    svr.Options(R"(.*)", [](const httplib::Request &, httplib::Response & res) {
        set_cors(res);
        res.status = 204;
    });

    svr.Get("/health", [&](const httplib::Request &, httplib::Response & res) {
        set_cors(res);
        const auto vs = qwen4::VramGuard::query(0);
        json j = {
            {"status", "ok"},
            {"model", alias},
            {"backend", "qwen4_hip_rdna3"},
            {"max_ctx", opts.max_ctx},
            {"kv_type", opts.kv_type == qwen4::KvQuantType::Q4_0 ? "q4_0" : "q8_0"},
            {"mtp_draft", n_draft},
            {"vram_used_mib", vs.sysfs_used_mib},
            {"vram_free_mib", vs.sysfs_free_mib},
            {"vram_total_mib", vs.total_mib},
        };
        res.set_content(j.dump(), "application/json");
    });

    auto handle_models = [&](const httplib::Request &, httplib::Response & res) {
        set_cors(res);
        json j = {
            {"object", "list"},
            {"data", json::array({
                {
                    {"id", alias},
                    {"object", "model"},
                    {"created", unix_now()},
                    {"owned_by", "rdna3-qwen4-opt"},
                    {"max_model_len", opts.max_ctx},
                    {"capabilities", vision_on ? json::array({"completion", "multimodal"}) : json::array({"completion"})}
                }
            })}
        };
        res.set_content(j.dump(), "application/json");
    };
    svr.Get("/v1/models", handle_models);
    svr.Get("/models", handle_models);

    svr.Get("/props", [&](const httplib::Request &, httplib::Response & res) {
        set_cors(res);
        json j = {
            {"model_alias", alias},
            {"total_slots", 1},
            {"modalities", {{"vision", vision_on}, {"audio", false}}},
            {"vision_device", vision_on ? (vision.on_gpu() ? "gpu" : "cpu") : "off"},
            {"default_generation_settings", {
                {"n_ctx", opts.max_ctx},
                {"n_predict", -1},
                {"params", {
                    {"temperature", default_sp.temp},
                    {"top_p", default_sp.top_p},
                    {"top_k", default_sp.top_k},
                    {"min_p", default_sp.min_p},
                    {"presence_penalty", default_sp.presence_penalty},
                    {"repeat_penalty", default_sp.repeat_penalty}
                }}
            }}
        };
        res.set_content(j.dump(), "application/json");
    });

    svr.Get("/metrics", [&](const httplib::Request &, httplib::Response & res) {
        set_cors(res);
        const auto vs = qwen4::VramGuard::query(0);
        const auto & st = engine.stats();
        const double hit_ratio = (st.moe_cache_hits + st.moe_cache_misses) > 0
            ? (double)st.moe_cache_hits / (double)(st.moe_cache_hits + st.moe_cache_misses) : 0.0;
        std::ostringstream os;
        os << "# TYPE qwen4_requests_total counter\n"
           << "qwen4_requests_total " << metrics.requests_total.load() << "\n"
           << "# TYPE qwen4_tokens_generated_total counter\n"
           << "qwen4_tokens_generated_total " << metrics.tokens_generated_total.load() << "\n"
           << "# TYPE qwen4_prompt_tokens_total counter\n"
           << "qwen4_prompt_tokens_total " << metrics.prompt_tokens_total.load() << "\n"
           << "# TYPE qwen4_decode_tps_last gauge\n"
           << "qwen4_decode_tps_last " << metrics.last_decode_tps << "\n"
           << "# TYPE qwen4_prefill_tps_last gauge\n"
           << "qwen4_prefill_tps_last " << metrics.last_prefill_tps << "\n"
           << "# TYPE qwen4_mtp_acceptance_ratio gauge\n"
           << "qwen4_mtp_acceptance_ratio " << metrics.last_mtp_acc << "\n"
           << "# TYPE qwen4_moe_cache_hit_ratio gauge\n"
           << "qwen4_moe_cache_hit_ratio " << hit_ratio << "\n"
           << "# TYPE qwen4_vram_used_mib gauge\n"
           << "qwen4_vram_used_mib " << vs.sysfs_used_mib << "\n"
           << "# TYPE qwen4_vram_free_mib gauge\n"
           << "qwen4_vram_free_mib " << vs.sysfs_free_mib << "\n";
        // KV-cache reuse and MTP draft counters since server start (shown by the tray under Details).
        const auto ctr = [&os](const char * name, uint64_t v) {
            os << "# TYPE " << name << " counter\n" << name << " " << v << "\n";
        };
        ctr("qwen4_prompt_tokens_reused_total", metrics.prompt_tokens_reused_total.load());
        ctr("qwen4_followup_requests_total", metrics.followup_requests_total.load());
        ctr("qwen4_reuse_requests_total", metrics.reuse_requests_total.load());
        ctr("qwen4_reuse_miss_requests_total", metrics.reuse_miss_requests_total.load());
        ctr("qwen4_reuse_miss_tokens_total", metrics.reuse_miss_tokens_total.load());
        ctr("qwen4_realigned_requests_total", g_realigned_requests.load());
        ctr("qwen4_realigned_tokens_total", g_realigned_tokens.load());
        ctr("qwen4_draft_proposed_total", metrics.draft_proposed_total.load());
        ctr("qwen4_draft_accepted_total", metrics.draft_accepted_total.load());
        ctr("qwen4_draft_extra_proposed_total", metrics.draft_extra_proposed_total.load());
        ctr("qwen4_draft_extra_accepted_total", metrics.draft_extra_accepted_total.load());
        {
            const uint64_t pt = metrics.prefill_big_tokens_total.load(), pus = metrics.prefill_big_us_total.load();
            os << "# TYPE qwen4_prefill_tps_avg gauge\n"
               << "qwen4_prefill_tps_avg " << (pus > 0 ? (double)pt / ((double)pus * 1e-6) : 0.0) << "\n";
        }
        os << "# TYPE qwen4_vision_device gauge\n"   // image encoder: 0 = off, 1 = CPU, 2 = GPU
           << "qwen4_vision_device " << (vision_on ? (vision.on_gpu() ? 2 : 1) : 0) << "\n";
        const auto wm = qwen4::VramGuard::query_wddm(0);
        if (wm.ok) {
            // Windows only: WDDM budget/usage of this process. spill = usage over budget = GPU memory WDDM keeps in
            // system RAM because the GPU is too full -> slower decode.
            os << "# TYPE qwen4_vram_budget_mib gauge\n"
               << "qwen4_vram_budget_mib " << wm.budget_mib << "\n"
               << "# TYPE qwen4_vram_local_mib gauge\n"
               << "qwen4_vram_local_mib " << wm.local_mib << "\n"
               << "# TYPE qwen4_vram_nonlocal_mib gauge\n"
               << "qwen4_vram_nonlocal_mib " << wm.nonlocal_mib << "\n"
               << "# TYPE qwen4_host_pinned_mib gauge\n"
               << "qwen4_host_pinned_mib " << (qwen4::pinned_host_bytes() >> 20) << "\n"
               << "# TYPE qwen4_vram_spill_mib gauge\n"
               << "qwen4_vram_spill_mib " << vram_spill_mib(wm) << "\n";
        }
        res.set_content(os.str(), "text/plain; version=0.0.4");
    });

    svr.Post("/tokenize", [&](const httplib::Request & req, httplib::Response & res) {
        set_cors(res);
        try {
            auto body = json::parse(req.body);
            std::string content = body.value("content", "");
            bool parse_special  = body.value("parse_special", true);
            auto ids = tokenizer.encode(content, parse_special);
            res.set_content(json{{"tokens", ids}}.dump(), "application/json");
        } catch (const std::exception & e) {
            res.status = 400;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
        }
    });

    svr.Post("/detokenize", [&](const httplib::Request & req, httplib::Response & res) {
        set_cors(res);
        try {
            auto body = json::parse(req.body);
            std::vector<int32_t> ids = body.at("tokens").get<std::vector<int32_t>>();
            res.set_content(json{{"content", tokenizer.decode(ids, false)}}.dump(), "application/json");
        } catch (const std::exception & e) {
            res.status = 400;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
        }
    });

    // Helper: parse common OpenAI sampling + stop params
    auto parse_sampling = [&](const json & body, qwen4::SamplingParams & sp, int & max_tokens,
                              std::vector<std::string> & stop_strs) {
        sp = default_sp;
        if (body.contains("temperature") && body["temperature"].is_number()) sp.temp = body["temperature"].get<float>();
        if (body.contains("top_p") && body["top_p"].is_number()) sp.top_p = body["top_p"].get<float>();
        if (body.contains("top_k") && body["top_k"].is_number()) sp.top_k = body["top_k"].get<int>();
        if (body.contains("min_p") && body["min_p"].is_number()) sp.min_p = body["min_p"].get<float>();
        if (body.contains("presence_penalty") && body["presence_penalty"].is_number()) sp.presence_penalty = body["presence_penalty"].get<float>();
        if (body.contains("repeat_penalty") && body["repeat_penalty"].is_number()) sp.repeat_penalty = body["repeat_penalty"].get<float>();
        if (body.contains("seed") && body["seed"].is_number_integer()) sp.seed = (uint64_t)body["seed"].get<int64_t>();

        // Default: unlimited up to remaining context window (matches llama-server n_predict=-1)
        max_tokens = opts.max_ctx;
        if (body.contains("max_completion_tokens") && body["max_completion_tokens"].is_number()) {
            max_tokens = (int)body["max_completion_tokens"].get<int64_t>();
        } else if (body.contains("max_tokens") && body["max_tokens"].is_number()) {
            max_tokens = (int)body["max_tokens"].get<int64_t>();
        } else if (body.contains("n_predict") && body["n_predict"].is_number()) {
            max_tokens = (int)body["n_predict"].get<int64_t>();
        }
        if (max_tokens <= 0) max_tokens = opts.max_ctx;

        stop_strs.clear();
        if (body.contains("stop")) {
            if (body["stop"].is_string()) {
                stop_strs.push_back(body["stop"].get<std::string>());
            } else if (body["stop"].is_array()) {
                for (const auto & s : body["stop"]) {
                    if (s.is_string()) stop_strs.push_back(s.get<std::string>());
                }
            }
        }
    };

    // One log line per finished request (prefix-reuse analysis): mode cold = empty cache, reuse = prompt extended the
    // cached history, full = prompt diverged -> everything recomputed although the first `common` tokens matched.
    auto log_request = [&](const qwen4::GenerateResult & gr, const std::string & tag, double p_tps, double d_tps, double acc) {
        const char * mode = gr.n_prompt_reused > 0 ? "reuse" : (gr.n_cached_before > 0 ? "full" : "cold");
        char ts[32] = "";
        const std::time_t now = std::time(nullptr);
        std::tm tmv{};
#ifdef _WIN32
        localtime_s(&tmv, &now);
#else
        localtime_r(&now, &tmv);
#endif
        std::strftime(ts, sizeof(ts), "%Y-%m-%d %H:%M:%S", &tmv);
        std::printf("[req] %s %s | mode=%s prompt=%d reused=%d common=%d cached=%d prefilled=%d"
                    " prefill=%.0fms (%.0f t/s) | gen=%d decode=%.0fms (%.1f t/s) mtp=%.2f finish=%s xdraft=%llu/%llu\n",
                    ts, tag.c_str(), mode, gr.n_prompt_total, gr.n_prompt_reused, gr.n_prompt_common, gr.n_cached_before,
                    gr.n_prompt_total - gr.n_prompt_reused, gr.prefill_ms, p_tps, gr.n_gen, gr.decode_ms, d_tps, acc,
                    gr.finish_reason.c_str(), (unsigned long long)gr.mtp.draft_extra_accepted,
                    (unsigned long long)gr.mtp.draft_extra_proposed);
        if (gr.n_images > 0) {
            std::printf("[vision] %s images=%d encoded=%d encode=%.0fms\n", tag.c_str(), gr.n_images,
                        gr.n_images_encoded, gr.image_ms);
        }
        std::fflush(stdout);
    };
    auto log_tag_of = [](const char * ep, const httplib::Request & req) -> std::string {
        std::string ua = req.get_header_value("User-Agent");
        if (ua.size() > 48) ua.resize(48);
        for (char & c : ua) if (c == '"' || c < 0x20) c = '_';
        return std::string(ep) + " ua=\"" + ua + "\"";
    };

    auto make_timings = [&](const qwen4::GenerateResult & gr, const std::string & log_tag) -> json {
        const int n_eval_prompt = std::max(1, gr.n_prompt_total - gr.n_prompt_reused);
        const double p_tps = gr.prefill_ms > 0.0 ? (double)n_eval_prompt / (gr.prefill_ms * 1e-3) : 0.0;
        const double d_tps = gr.decode_ms > 0.0 ? (double)gr.n_gen / (gr.decode_ms * 1e-3) : 0.0;
        const double acc   = gr.mtp.draft_proposed > 0
            ? (double)gr.mtp.draft_accepted / (double)gr.mtp.draft_proposed : 0.0;
        log_request(gr, log_tag, p_tps, d_tps, acc);
        const auto & st = engine.stats();
        const double hit = (st.moe_cache_hits + st.moe_cache_misses) > 0
            ? (double)st.moe_cache_hits / (double)(st.moe_cache_hits + st.moe_cache_misses) : 1.0;

        metrics.requests_total.fetch_add(1);
        metrics.tokens_generated_total.fetch_add((uint64_t)gr.n_gen);
        metrics.prompt_tokens_total.fetch_add((uint64_t)gr.n_prompt_total);
        metrics.prompt_tokens_reused_total.fetch_add((uint64_t)std::max(0, gr.n_prompt_reused));
        if (gr.n_cached_before > 0 && 2LL * gr.n_prompt_common >= gr.n_cached_before) {
            metrics.followup_requests_total.fetch_add(1);
            if (gr.n_prompt_reused > 0) {
                metrics.reuse_requests_total.fetch_add(1);
            } else {
                metrics.reuse_miss_requests_total.fetch_add(1);
                metrics.reuse_miss_tokens_total.fetch_add((uint64_t)gr.n_prompt_common);
            }
        }
        if (n_eval_prompt >= 512 && gr.prefill_ms > 0.0) {
            metrics.prefill_big_tokens_total.fetch_add((uint64_t)n_eval_prompt);
            metrics.prefill_big_us_total.fetch_add((uint64_t)(gr.prefill_ms * 1000.0));
        }
        metrics.draft_proposed_total.fetch_add(gr.mtp.draft_proposed);
        metrics.draft_accepted_total.fetch_add(gr.mtp.draft_accepted);
        metrics.draft_extra_proposed_total.fetch_add(gr.mtp.draft_extra_proposed);
        metrics.draft_extra_accepted_total.fetch_add(gr.mtp.draft_extra_accepted);
        metrics.last_decode_tps  = d_tps;
        metrics.last_prefill_tps = p_tps;
        metrics.last_mtp_acc     = acc;

        return json{
            {"prompt_n", gr.n_prompt_total},
            {"prompt_reused", gr.n_prompt_reused},
            {"prompt_ms", gr.prefill_ms},
            {"prompt_per_second", p_tps},
            {"predicted_n", gr.n_gen},
            {"predicted_ms", gr.decode_ms},
            {"predicted_per_second", d_tps},
            {"mtp_acceptance_rate", acc},
            {"moe_cache_hit_rate", hit}
        };
    };

    // ------------------------------------------------------------------------
    // POST /v1/chat/completions (OpenAI Chat Completions, streaming & sync)
    // ------------------------------------------------------------------------
    svr.Post("/v1/chat/completions", [&](const httplib::Request & req, httplib::Response & res) {
        set_cors(res);
        const std::string log_tag = log_tag_of("chat", req);
        json body;
        try {
            body = json::parse(req.body);
        } catch (const std::exception & e) {
            res.status = 400;
            res.set_content(json{{"error", {{"message", e.what()}, {"type", "invalid_request_error"}}}}.dump(), "application/json");
            return;
        }

        if (!body.contains("messages") || !body["messages"].is_array()) {
            res.status = 400;
            res.set_content(json{{"error", {{"message", "Missing 'messages' array"}, {"type", "invalid_request_error"}}}}.dump(), "application/json");
            return;
        }

        std::string effort = default_thinking ? "high" : "off";
        if (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object()) {
            const auto & kw = body["chat_template_kwargs"];
            if (kw.contains("enable_thinking") && kw["enable_thinking"].is_boolean()) {
                effort = kw["enable_thinking"].get<bool>() ? "high" : "off";
            }
            if (kw.contains("reasoning_effort") && kw["reasoning_effort"].is_string()) {
                effort = kw["reasoning_effort"].get<std::string>();
            }
        }
        if (body.contains("reasoning_effort") && body["reasoning_effort"].is_string()) {
            effort = body["reasoning_effort"].get<std::string>();
        }
        if (effort == "none" || effort == "false") effort = "off";
        else if (effort == "medium" || effort == "true") effort = "high";
        else if (effort != "xhigh" && effort != "high" && effort != "low" && effort != "off") effort = "high";
        const bool enable_thinking = (effort != "off");

        // Handle OpenAI tools + tool_choice ("auto" | "none" | "required" | {"type":"function","function":{"name":"..."}})
        json active_tools = json::array();
        if (body.contains("tools") && body["tools"].is_array() && !body["tools"].empty()) {
            bool disable_tools = false;
            std::string forced_fn;
            if (body.contains("tool_choice")) {
                const auto & tc = body["tool_choice"];
                if (tc.is_string() && tc.get<std::string>() == "none") {
                    disable_tools = true;
                } else if (tc.is_object() && tc.contains("function") && tc["function"].is_object()) {
                    forced_fn = tc["function"].value("name", "");
                }
            }
            if (!disable_tools) {
                if (!forced_fn.empty()) {
                    for (const auto & t : body["tools"]) {
                        if (!t.is_object()) continue;
                        const json & fn = t.contains("function") && t["function"].is_object() ? t["function"] : t;
                        if (fn.value("name", "") == forced_fn) active_tools.push_back(t);
                    }
                    if (active_tools.empty()) active_tools = body["tools"];
                } else {
                    active_tools = body["tools"];
                }
            }
        }
        const ToolSchemaMap tool_schemas = build_tool_schema_map(active_tools);
        const bool has_tools = !active_tools.empty();

        qwen4::SamplingParams sp;
        int max_tokens = opts.max_ctx;
        std::vector<std::string> stop_strs;
        parse_sampling(body, sp, max_tokens, stop_strs);

        const bool stream = body.value("stream", false);
        bool include_usage = false;
        if (body.contains("stream_options") && body["stream_options"].is_object()) {
            include_usage = body["stream_options"].value("include_usage", false);
        }
        const std::string req_model = body.value("model", alias);
        const std::string req_id = make_req_id("chatcmpl");
        const int64_t created = unix_now();

        std::vector<qwen4::PromptImage> images;
        std::vector<int32_t> prompt_ids;
        try {
            prompt_ids = format_qwen4_chat_tokens(
                tokenizer, body["messages"], active_tools, effort, preserve_thinking, make_push_image(images));
        } catch (const std::exception & e) {
            res.status = 400;
            res.set_content(json{{"error", {{"message", e.what()}, {"type", "invalid_request_error"}}}}.dump(), "application/json");
            return;
        }
        if (reject_prompt_too_long(res, prompt_ids.size(), opts.max_ctx)) return;
        const std::vector<qwen4::PromptImage> * images_arg = images.empty() ? nullptr : &images;
        const std::vector<int32_t> stop_ids = {tokenizer.eos_id(), tokenizer.eot_id(), tokenizer.im_end_id()};
        const int32_t think_end_id = tokenizer.think_end();
        const int32_t tc_start_id  = tokenizer.token_id("<tool_call>");
        const int32_t tc_end_id    = tokenizer.token_id("</tool_call>");

        if (!stream) {
            std::lock_guard<std::mutex> lk(engine_mtx);
            const std::vector<int32_t> run_ids = prompt_for_engine(engine, tokenizer, prompt_ids);
            debug_reuse_miss(engine, tokenizer, run_ids);
            bool in_thinking = enable_thinking;
            bool in_tool_call = false;
            std::string reasoning_text;
            std::string content_text;
            std::string tc_buf;
            json tool_calls = json::array();
            qwen4::Utf8StreamBuffer u8;
            StopStringFilter stop_filt(stop_strs);

            try {
                auto gr = engine.generate_stream(
                    run_ids, max_tokens, n_draft, sp, stop_ids,
                    [&](int32_t tok) -> bool {
                        if (tok == think_end_id && in_thinking) {
                            reasoning_text += u8.flush();
                            in_thinking = false;
                            return true;
                        }
                        if (has_tools && tc_start_id >= 0 && tok == tc_start_id && !in_thinking) {
                            std::string rem = u8.flush();
                            if (!rem.empty()) {
                                bool hs = false;
                                content_text += stop_filt.push(rem, hs);
                            }
                            in_tool_call = true;
                            tc_buf.clear();
                            return true;
                        }
                        if (has_tools && tc_end_id >= 0 && tok == tc_end_id && in_tool_call) {
                            tc_buf += u8.flush();
                            json parsed_tc;
                            if (parse_qwen4_tool_call(tc_buf, tool_schemas, parsed_tc)) {
                                tool_calls.push_back(std::move(parsed_tc));
                            }
                            tc_buf.clear();
                            in_tool_call = false;
                            return true;
                        }
                        if (tokenizer.is_special(tok)) return true;
                        std::string piece = u8.push(tokenizer.token_bytes(tok, true));
                        if (piece.empty()) return true;
                        if (in_thinking) {
                            reasoning_text += piece;
                            return true;
                        }
                        if (in_tool_call) {
                            tc_buf += piece;
                            return true;
                        }
                        bool hit_stop = false;
                        content_text += stop_filt.push(piece, hit_stop);
                        return !hit_stop;
                    },
                    &g_shutdown, images_arg);

                std::string tail = u8.flush();
                if (in_thinking) {
                    reasoning_text += tail;
                } else if (in_tool_call) {
                    tc_buf += tail;
                    json parsed_tc;
                    if (parse_qwen4_tool_call(tc_buf, tool_schemas, parsed_tc)) {
                        tool_calls.push_back(std::move(parsed_tc));
                    }
                } else {
                    bool hit_stop = false;
                    content_text += stop_filt.push(tail, hit_stop);
                    if (!hit_stop) content_text += stop_filt.flush();
                }

                // Defensive fallback: parse literal <tool_call>...</tool_call> if emitted as plain text
                if (has_tools && tool_calls.empty()) {
                    size_t pos = 0;
                    while ((pos = content_text.find("<tool_call>", pos)) != std::string::npos) {
                        size_t end = content_text.find("</tool_call>", pos + 11);
                        if (end == std::string::npos) break;
                        json parsed_tc;
                        if (parse_qwen4_tool_call(content_text.substr(pos + 11, end - (pos + 11)), tool_schemas, parsed_tc)) {
                            tool_calls.push_back(std::move(parsed_tc));
                            content_text.erase(pos, (end + 12) - pos);
                        } else {
                            pos = end + 12;
                        }
                    }
                }

                content_text = trim_ws(content_text);
                reasoning_text = trim_ws(reasoning_text);

                json msg = {{"role", "assistant"}};
                if (!tool_calls.empty()) {
                    msg["content"] = content_text.empty() ? json(nullptr) : json(content_text);
                    msg["tool_calls"] = tool_calls;
                } else {
                    msg["content"] = content_text;
                }
                if (!reasoning_text.empty()) msg["reasoning_content"] = reasoning_text;

                const std::string finish_reason = !tool_calls.empty() ? "tool_calls" : gr.finish_reason;
                json resp = {
                    {"id", req_id},
                    {"object", "chat.completion"},
                    {"created", created},
                    {"model", req_model},
                    {"choices", json::array({
                        {{"index", 0}, {"message", msg}, {"finish_reason", finish_reason}}
                    })},
                    {"usage", {
                        {"prompt_tokens", gr.n_prompt_total},
                        {"completion_tokens", gr.n_gen},
                        {"total_tokens", gr.n_prompt_total + gr.n_gen}
                    }},
                    {"timings", make_timings(gr, log_tag)}
                };
                res.set_content(resp.dump(), "application/json");
            } catch (const std::exception & e) {
                res.status = 500;
                res.set_content(json{{"error", {{"message", e.what()}, {"type", "server_error"}}}}.dump(), "application/json");
            }
            return;
        }

        // SSE streaming response (streams reasoning_content, content, AND OpenAI delta.tool_calls!)
        res.set_chunked_content_provider(
            "text/event-stream",
            [&, log_tag, prompt_ids, images, max_tokens, sp, stop_strs, stop_ids, enable_thinking, has_tools, tool_schemas,
             include_usage, req_model, req_id, created, think_end_id, tc_start_id, tc_end_id](size_t, httplib::DataSink & sink) -> bool {
                std::lock_guard<std::mutex> lk(engine_mtx);
                const std::vector<int32_t> run_ids = prompt_for_engine(engine, tokenizer, prompt_ids);
                debug_reuse_miss(engine, tokenizer, run_ids);

                auto send_sse = [&](const json & payload) -> bool {
                    std::string line = "data: " + payload.dump() + "\n\n";
                    return sink.write(line.data(), line.size());
                };

                // Initial role delta
                if (!send_sse({
                    {"id", req_id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", req_model},
                    {"choices", json::array({{{"index", 0}, {"delta", {{"role", "assistant"}}}, {"finish_reason", nullptr}}})}
                })) {
                    sink.done();
                    return false;
                }

                bool in_thinking = enable_thinking;
                bool in_tool_call = false;
                std::string tc_buf;
                int tool_call_idx = 0;
                qwen4::Utf8StreamBuffer u8;
                StopStringFilter stop_filt(stop_strs);

                auto emit_delta = [&](const char * field, const std::string & text) -> bool {
                    if (text.empty()) return true;
                    return send_sse({
                        {"id", req_id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", req_model},
                        {"choices", json::array({{{"index", 0}, {"delta", {{field, text}}}, {"finish_reason", nullptr}}})}
                    });
                };

                auto emit_tool_call = [&](const json & parsed_tc) -> bool {
                    json tc_delta = parsed_tc;
                    tc_delta["index"] = tool_call_idx++;
                    return send_sse({
                        {"id", req_id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", req_model},
                        {"choices", json::array({{{"index", 0}, {"delta", {{"tool_calls", json::array({tc_delta})}}}, {"finish_reason", nullptr}}})}
                    });
                };

                qwen4::GenerateResult gr;
                try {
                    gr = engine.generate_stream(
                        run_ids, max_tokens, n_draft, sp, stop_ids,
                        [&](int32_t tok) -> bool {
                            if (tok == think_end_id && in_thinking) {
                                std::string rem = u8.flush();
                                if (!rem.empty() && !emit_delta("reasoning_content", rem)) return false;
                                in_thinking = false;
                                return true;
                            }
                            if (has_tools && tc_start_id >= 0 && tok == tc_start_id && !in_thinking) {
                                std::string rem = u8.flush();
                                bool hs = false;
                                std::string safe = stop_filt.push(rem, hs);
                                if (!hs) safe += stop_filt.flush();
                                if (!safe.empty() && !emit_delta("content", safe)) return false;
                                in_tool_call = true;
                                tc_buf.clear();
                                return true;
                            }
                            if (has_tools && tc_end_id >= 0 && tok == tc_end_id && in_tool_call) {
                                tc_buf += u8.flush();
                                json parsed_tc;
                                if (parse_qwen4_tool_call(tc_buf, tool_schemas, parsed_tc)) {
                                    if (!emit_tool_call(parsed_tc)) return false;
                                }
                                tc_buf.clear();
                                in_tool_call = false;
                                return true;
                            }
                            if (tokenizer.is_special(tok)) return true;
                            std::string piece = u8.push(tokenizer.token_bytes(tok, true));
                            if (piece.empty()) return true;
                            if (in_thinking) {
                                return emit_delta("reasoning_content", piece);
                            }
                            if (in_tool_call) {
                                tc_buf += piece;
                                return true;
                            }
                            bool hit_stop = false;
                            std::string safe = stop_filt.push(piece, hit_stop);
                            if (!safe.empty() && !emit_delta("content", safe)) return false;
                            return !hit_stop;
                        },
                        &g_shutdown, images.empty() ? nullptr : &images);

                    std::string tail = u8.flush();
                    if (in_thinking) {
                        (void)emit_delta("reasoning_content", tail);
                    } else if (in_tool_call) {
                        tc_buf += tail;
                        json parsed_tc;
                        if (parse_qwen4_tool_call(tc_buf, tool_schemas, parsed_tc)) {
                            (void)emit_tool_call(parsed_tc);
                        }
                    } else {
                        bool hit_stop = false;
                        std::string safe = stop_filt.push(tail, hit_stop);
                        if (!hit_stop) safe += stop_filt.flush();
                        (void)emit_delta("content", safe);
                    }

                    const std::string finish_reason = (tool_call_idx > 0) ? "tool_calls" : gr.finish_reason;
                    json final_chunk = {
                        {"id", req_id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", req_model},
                        {"choices", json::array({{{"index", 0}, {"delta", json::object()}, {"finish_reason", finish_reason}}})},
                        {"timings", make_timings(gr, log_tag)}
                    };
                    if (include_usage) {
                        final_chunk["usage"] = {
                            {"prompt_tokens", gr.n_prompt_total},
                            {"completion_tokens", gr.n_gen},
                            {"total_tokens", gr.n_prompt_total + gr.n_gen}
                        };
                    }
                    (void)send_sse(final_chunk);
                    const char * done_line = "data: [DONE]\n\n";
                    sink.write(done_line, std::strlen(done_line));
                } catch (const std::exception & e) {
                    (void)send_sse({{"error", {{"message", e.what()}}}});
                }
                sink.done();
                return true;
            });
    });

    // ------------------------------------------------------------------------
    // POST /v1/completions & /completion (Raw text completion, streaming & sync)
    // ------------------------------------------------------------------------
    auto handle_completions = [&](const httplib::Request & req, httplib::Response & res) {
        set_cors(res);
        const std::string log_tag = log_tag_of(req.path.c_str(), req);
        json body;
        try {
            body = json::parse(req.body);
        } catch (const std::exception & e) {
            res.status = 400;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
            return;
        }

        std::string prompt = body.value("prompt", "");
        if (prompt.empty()) {
            res.status = 400;
            res.set_content(json{{"error", "Missing 'prompt'"}}.dump(), "application/json");
            return;
        }

        qwen4::SamplingParams sp;
        int max_tokens = 256;
        std::vector<std::string> stop_strs;
        parse_sampling(body, sp, max_tokens, stop_strs);

        const bool stream = body.value("stream", false);
        const std::string req_model = body.value("model", alias);
        const std::string req_id = make_req_id("cmpl");
        const int64_t created = unix_now();
        const auto prompt_ids = tokenizer.encode(prompt, true);
        if (reject_prompt_too_long(res, prompt_ids.size(), opts.max_ctx)) return;
        const std::vector<int32_t> stop_ids = {tokenizer.eos_id(), tokenizer.eot_id(), tokenizer.im_end_id()};

        if (!stream) {
            std::lock_guard<std::mutex> lk(engine_mtx);
            const std::vector<int32_t> run_ids = prompt_for_engine(engine, tokenizer, prompt_ids);
            debug_reuse_miss(engine, tokenizer, run_ids);
            std::string text;
            qwen4::Utf8StreamBuffer u8;
            StopStringFilter stop_filt(stop_strs);

            try {
                auto gr = engine.generate_stream(
                    run_ids, max_tokens, n_draft, sp, stop_ids,
                    [&](int32_t tok) -> bool {
                        if (tokenizer.is_special(tok)) return true;
                        std::string piece = u8.push(tokenizer.token_bytes(tok, true));
                        if (piece.empty()) return true;
                        bool hit_stop = false;
                        text += stop_filt.push(piece, hit_stop);
                        return !hit_stop;
                    },
                    &g_shutdown);

                bool hit_stop = false;
                text += stop_filt.push(u8.flush(), hit_stop);
                if (!hit_stop) text += stop_filt.flush();

                json resp = {
                    {"id", req_id},
                    {"object", "text_completion"},
                    {"created", created},
                    {"model", req_model},
                    {"choices", json::array({{{"index", 0}, {"text", text}, {"finish_reason", gr.finish_reason}}})},
                    {"content", text},
                    {"usage", {
                        {"prompt_tokens", gr.n_prompt_total},
                        {"completion_tokens", gr.n_gen},
                        {"total_tokens", gr.n_prompt_total + gr.n_gen}
                    }},
                    {"timings", make_timings(gr, log_tag)}
                };
                res.set_content(resp.dump(), "application/json");
            } catch (const std::exception & e) {
                res.status = 500;
                res.set_content(json{{"error", e.what()}}.dump(), "application/json");
            }
            return;
        }

        res.set_chunked_content_provider(
            "text/event-stream",
            [&, log_tag, prompt_ids, max_tokens, sp, stop_strs, stop_ids, req_model, req_id, created](size_t, httplib::DataSink & sink) -> bool {
                std::lock_guard<std::mutex> lk(engine_mtx);
                const std::vector<int32_t> run_ids = prompt_for_engine(engine, tokenizer, prompt_ids);
                debug_reuse_miss(engine, tokenizer, run_ids);
                auto send_sse = [&](const json & payload) -> bool {
                    std::string line = "data: " + payload.dump() + "\n\n";
                    return sink.write(line.data(), line.size());
                };
                qwen4::Utf8StreamBuffer u8;
                StopStringFilter stop_filt(stop_strs);
                try {
                    auto gr = engine.generate_stream(
                        run_ids, max_tokens, n_draft, sp, stop_ids,
                        [&](int32_t tok) -> bool {
                            if (tokenizer.is_special(tok)) return true;
                            std::string piece = u8.push(tokenizer.token_bytes(tok, true));
                            if (piece.empty()) return true;
                            bool hit_stop = false;
                            std::string safe = stop_filt.push(piece, hit_stop);
                            if (!safe.empty()) {
                                if (!send_sse({
                                    {"id", req_id}, {"object", "text_completion"}, {"created", created}, {"model", req_model},
                                    {"choices", json::array({{{"index", 0}, {"text", safe}, {"finish_reason", nullptr}}})}
                                })) return false;
                            }
                            return !hit_stop;
                        },
                        &g_shutdown);
                    bool hit_stop = false;
                    std::string tail = stop_filt.push(u8.flush(), hit_stop);
                    if (!hit_stop) tail += stop_filt.flush();
                    if (!tail.empty()) {
                        (void)send_sse({
                            {"id", req_id}, {"object", "text_completion"}, {"created", created}, {"model", req_model},
                            {"choices", json::array({{{"index", 0}, {"text", tail}, {"finish_reason", nullptr}}})}
                        });
                    }
                    (void)send_sse({
                        {"id", req_id}, {"object", "text_completion"}, {"created", created}, {"model", req_model},
                        {"choices", json::array({{{"index", 0}, {"text", ""}, {"finish_reason", gr.finish_reason}}})},
                        {"timings", make_timings(gr, log_tag)}
                    });
                    const char * done_line = "data: [DONE]\n\n";
                    sink.write(done_line, std::strlen(done_line));
                } catch (const std::exception & e) {
                    (void)send_sse({{"error", e.what()}});
                }
                sink.done();
                return true;
            });
    };
    svr.Post("/v1/completions", handle_completions);
    svr.Post("/completion", handle_completions);

    const auto vs = qwen4::VramGuard::query(0);
    std::printf("[qwen4_hip_server] Listening on http://%s:%d | model=%s | ctx=%d kv=%s mtp=%d | VRAM=%zu/%zu MiB (free=%zu MiB)\n",
                host.c_str(), port, alias.c_str(), opts.max_ctx,
                opts.kv_type == qwen4::KvQuantType::Q4_0 ? "q4_0" : "q8_0",
                n_draft, vs.sysfs_used_mib, vs.total_mib, vs.sysfs_free_mib);
    const auto wm = qwen4::VramGuard::query_wddm(0);
    if (wm.ok) {
        const size_t spill = vram_spill_mib(wm);
        std::printf("[qwen4_hip_server] WDDM: VRAM budget %zu MiB, used %zu MiB (%s %zu MiB), system memory %zu MiB (pinned %zu MiB)\n",
                    wm.budget_mib, wm.local_mib, spill > 0 ? "over budget by" : "headroom",
                    spill > 0 ? spill : wm.budget_mib - wm.local_mib, wm.nonlocal_mib, qwen4::pinned_host_bytes() >> 20);
        if (spill >= kVramSpillWarnMiB) {
            std::printf("[qwen4_hip_server] WARNING: VRAM is full - Windows moved ~%zu MiB of the model into system RAM, "
                        "decode is ~10 %% slower. Free VRAM on this GPU (run the display from another GPU, close apps or "
                        "assign them to another GPU in Settings > System > Display > Graphics) or use a smaller context / "
                        "--kv q4_0.\n", spill);
        }
    }
    std::fflush(stdout);

    if (!svr.listen(host, port)) {
        std::fprintf(stderr, "[qwen4_hip_server] Failed to bind %s:%d\n", host.c_str(), port);
        return 1;
    }
    std::printf("[qwen4_hip_server] Clean shutdown complete.\n");
    return 0;
}
