#include "convert/fetch.h"

#include "convert/cache.h"

#include "core/ascii.h"
#include "core/cache_file.h"
#include "core/hex.h"
#include "core/quant_label.h"
#include "core/sha256.h"

#include "convert/gguf.h"
#include "convert/gguf_headers.h"
#include "convert/mtp_sidecar.h"
#include "convert/safetensors.h"

#include "core/sys.h"
#include "core/units.h"

#include <curl/curl.h>
#include <openssl/evp.h>
#ifndef _WIN32
#include <fnmatch.h>
#endif

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <future>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>

namespace ninferno::convert {
namespace {

namespace fs = std::filesystem;
using Json   = nlohmann::json;
using Clock  = std::chrono::steady_clock;

// fs::rename that waits out a brief hold on the file: on Windows an antivirus scanner or the
// search indexer opens a freshly written multi-GB download for a moment, and the rename fails with
// a sharing violation meanwhile. Up to five seconds, then the error.
void rename_settled(const fs::path& from, const fs::path& to) {
    std::error_code error;
    for (int attempt = 0; attempt < 50; ++attempt) {
        fs::rename(from, to, error);
        if (!error || error == std::errc::no_such_file_or_directory) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    if (error) throw fs::filesystem_error("rename", from, to, error);
}

void log_line(const FetchOptions& options, const std::string& line) {
    if (options.log) { options.log(line); }
}

std::string trim_etag(std::string etag) {
    if (etag.starts_with("W/")) { etag = etag.substr(2); }
    if (etag.size() >= 2 && etag.front() == '"' && etag.back() == '"') {
        etag = etag.substr(1, etag.size() - 2);
    }
    return etag;
}

std::string human(double bytes) {
    char text[64];
    if (bytes >= 1e9) {
        std::snprintf(text, sizeof(text), "%.2f GB", bytes / 1e9);
    } else {
        std::snprintf(text, sizeof(text), "%.1f MB", bytes / 1e6);
    }
    return text;
}

std::string curl_text(CURLcode code, long status) {
    return code == CURLE_OK ? "HTTP " + std::to_string(status) : curl_easy_strerror(code);
}

// Whether a failed read is the transport's (HubTransportError) rather than the hub's answer.
// curl's own failure counts only where it is the network's: a name that did not resolve, a
// connection refused or cut, a timeout (CURLOPT_LOW_SPEED_* ends as one), a TLS handshake that did
// not finish. A malformed or unsupported endpoint, a failed certificate check or a local failure
// (memory, a file) is no outage: a later try fails the same way (#1147 review).
bool transport_failure(CURLcode code, long status) {
    const bool status_says = status == 408 || status == 429 || (status >= 500 && status < 600);
    switch (code) {
    case CURLE_OK:
    // A write callback that refused the body (a 403 / 404 page, or a full disk) ends in
    // CURLE_WRITE_ERROR: the status decides then, never the code.
    case CURLE_WRITE_ERROR:
        return status_says;
    case CURLE_COULDNT_RESOLVE_PROXY:
    case CURLE_COULDNT_RESOLVE_HOST:
    case CURLE_COULDNT_CONNECT:
    case CURLE_OPERATION_TIMEDOUT:
    case CURLE_SSL_CONNECT_ERROR:
    case CURLE_SEND_ERROR:
    case CURLE_RECV_ERROR:
    case CURLE_GOT_NOTHING:
    case CURLE_PARTIAL_FILE:
    case CURLE_HTTP2:
    case CURLE_HTTP2_STREAM:
    case CURLE_WEIRD_SERVER_REPLY:
#if LIBCURL_VERSION_NUM >= 0x074900 // 7.73: a SOCKS / HAProxy proxy's failure has its own code
    case CURLE_PROXY:
#endif
        return true;
    default:
        return false;
    }
}

void curl_init() {
    static std::once_flag once;
    std::call_once(once, [] { curl_global_init(CURL_GLOBAL_DEFAULT); });
}

struct Easy {
    CURL* handle        = nullptr;
    curl_slist* headers = nullptr;

    // `kept`: the handle of this thread's last such request, with its connections: a plan asks one
    // hub some hundred small things, each of which took a new handshake. (Not for a transfer: it
    // hands its handles to other threads' code.)
    explicit Easy(bool kept = false) : kept_(kept) {
        curl_init();
        if (kept_) { std::swap(handle, spare().handle); }
        if (handle) {
            curl_easy_reset(handle);
        } else {
            handle = curl_easy_init();
        }
        if (!handle) { throw std::runtime_error("curl_easy_init failed"); }
        curl_easy_setopt(handle, CURLOPT_USERAGENT, "ninferno-convert/1");
        curl_easy_setopt(handle, CURLOPT_NOSIGNAL, 1L);
        curl_easy_setopt(handle, CURLOPT_CONNECTTIMEOUT, 30L);
        curl_easy_setopt(handle, CURLOPT_TCP_KEEPALIVE, 1L);
    }

    ~Easy() {
        if (kept_ && spare().handle == nullptr) {
            curl_easy_reset(handle); // (it points at this request's headers and sinks)
            std::swap(handle, spare().handle);
        }
        if (headers) { curl_slist_free_all(headers); }
        if (handle) { curl_easy_cleanup(handle); }
    }

    Easy(const Easy&)            = delete;
    Easy& operator=(const Easy&) = delete;

    void header(const std::string& line) { headers = curl_slist_append(headers, line.c_str()); }

private:
    struct Spare {
        CURL* handle = nullptr;

        ~Spare() {
            if (handle) { curl_easy_cleanup(handle); }
        }
    };

    static Spare& spare() {
        thread_local Spare own;
        return own;
    }

    bool kept_ = false;
};

struct Response {
    long status = 0;
    std::map<std::string, std::string> headers; // lowercase names, last response of a chain
    std::string body;
    std::string redirect; // absolute Location of a 3xx
    std::string effective;
    CURLcode code = CURLE_OK;
};

std::size_t header_callback(char* data, std::size_t size, std::size_t count, void* user) {
    auto& response   = *static_cast<Response*>(user);
    const auto bytes = size * count;
    std::string line(data, bytes);
    if (line.starts_with("HTTP/")) { response.headers.clear(); }
    const auto colon = line.find(':');
    if (colon != std::string::npos) {
        auto value = line.substr(colon + 1);
        while (!value.empty() && (value.front() == ' ' || value.front() == '\t')) {
            value.erase(0, 1);
        }
        while (!value.empty() && (value.back() == '\r' || value.back() == '\n')) {
            value.pop_back();
        }
        response.headers[ascii_lower(line.substr(0, colon))] = value;
    }
    return bytes;
}

std::size_t body_callback(char* data, std::size_t size, std::size_t count, void* user) {
    static_cast<Response*>(user)->body.append(data, size * count);
    return size * count;
}

// A lookup that a kept answer stands behind: the hub must connect within this and send a byte
// within as long again (a slow link that is moving still finishes, within the total).
struct QuickWait {
    long connect_seconds = 0; // 0: the usual request
    long stall_seconds   = 0;
    long total_seconds   = 0;
};

// One request: GET (or HEAD), following redirects or not, given at most `timeout_seconds`, or
// `quick`'s limits.
Response request_once(const std::string& url, const std::vector<std::string>& headers, bool head,
                      bool follow, long timeout_seconds = 120, QuickWait quick = {}) {
    Easy easy(true);
    Response response;
    for (const auto& line : headers) { easy.header(line); }
    curl_easy_setopt(easy.handle, CURLOPT_URL, url.c_str());
    curl_easy_setopt(easy.handle, CURLOPT_HTTPHEADER, easy.headers);
    curl_easy_setopt(easy.handle, CURLOPT_HEADERFUNCTION, header_callback);
    curl_easy_setopt(easy.handle, CURLOPT_HEADERDATA, &response);
    curl_easy_setopt(easy.handle, CURLOPT_WRITEFUNCTION, body_callback);
    curl_easy_setopt(easy.handle, CURLOPT_WRITEDATA, &response);
    curl_easy_setopt(easy.handle, CURLOPT_FOLLOWLOCATION, follow ? 1L : 0L);
    curl_easy_setopt(easy.handle, CURLOPT_TIMEOUT,
                     quick.connect_seconds > 0 ? quick.total_seconds : timeout_seconds);
    if (quick.connect_seconds > 0) {
        curl_easy_setopt(easy.handle, CURLOPT_CONNECTTIMEOUT, quick.connect_seconds);
        curl_easy_setopt(easy.handle, CURLOPT_LOW_SPEED_LIMIT, 1L);
        curl_easy_setopt(easy.handle, CURLOPT_LOW_SPEED_TIME, quick.stall_seconds);
    }
    if (head) { curl_easy_setopt(easy.handle, CURLOPT_NOBODY, 1L); }
    response.code = curl_easy_perform(easy.handle);
    curl_easy_getinfo(easy.handle, CURLINFO_RESPONSE_CODE, &response.status);
    char* location = nullptr;
    curl_easy_getinfo(easy.handle, CURLINFO_REDIRECT_URL, &location);
    if (location) { response.redirect = location; }
    char* effective = nullptr;
    curl_easy_getinfo(easy.handle, CURLINFO_EFFECTIVE_URL, &effective);
    if (effective) { response.effective = effective; }
    return response;
}

// A failure a second try may not meet: a connection or TLS handshake cut short, an empty
// reply, a busy or failing server. An unreachable host (offline) and a timeout are not retried.
bool transient(const Response& response) {
    switch (response.code) {
    case CURLE_SSL_CONNECT_ERROR:
    case CURLE_SEND_ERROR:
    case CURLE_RECV_ERROR:
    case CURLE_GOT_NOTHING:
    case CURLE_PARTIAL_FILE:
    case CURLE_HTTP2:
    case CURLE_HTTP2_STREAM:
        return true;
    case CURLE_OK:
        return response.status == 429 || response.status >= 500;
    default:
        return false;
    }
}

// The longest a rate limit is waited out at once: the hub's window (5 minutes).
constexpr int kRateLimitWindowSeconds = 300;

// request_once, tried again while it fails transiently: after 1, 2 and 4 s, or, rate limited,
// when the limit's window resets (a few seconds would meet the same limit again).
Response request(const std::string& url, const std::vector<std::string>& headers, bool head,
                 bool follow) {
    auto response = request_once(url, headers, head, follow);
    for (int retry = 0; retry < 3 && transient(response); ++retry) {
        const auto reset =
            response.status == 429 ? rate_limit_reset_seconds(response.headers) : std::nullopt;
        std::this_thread::sleep_for(std::chrono::seconds(
            reset ? std::min(*reset, kRateLimitWindowSeconds) + 1 : 1 << retry));
        response = request_once(url, headers, head, follow);
    }
    return response;
}

std::string url_path(const std::string& path) {
    std::string out;
    for (const unsigned char c : path) {
        if (std::isalnum(c) || c == '/' || c == '-' || c == '_' || c == '.' || c == '~') {
            out += static_cast<char>(c);
        } else {
            char code[4];
            std::snprintf(code, sizeof(code), "%%%02X", c);
            out += code;
        }
    }
    return out;
}

// ---------------------------------------------------------------------------------------------
// Digests.

// sha256 of a file, or git's blob sha1 (sha1 of "blob <size>\0" + content).
std::string file_digest(const fs::path& path, bool git_sha1) {
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    EVP_DigestInit_ex(ctx.get(), git_sha1 ? EVP_sha1() : EVP_sha256(), nullptr);
    if (git_sha1) {
        const auto prefix = "blob " + std::to_string(fs::file_size(path));
        EVP_DigestUpdate(ctx.get(), prefix.data(), prefix.size() + 1); // with its NUL
    }
    std::ifstream stream(path, std::ios::binary);
    std::vector<char> buffer(16 << 20);
    while (stream) {
        stream.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        EVP_DigestUpdate(ctx.get(), buffer.data(), static_cast<std::size_t>(stream.gcount()));
    }
    unsigned char digest[EVP_MAX_MD_SIZE];
    unsigned size = 0;
    EVP_DigestFinal_ex(ctx.get(), digest, &size);
    return hex_encode(digest, size);
}

} // namespace

std::string file_sha256(const fs::path& path) {
    std::error_code ec;
    if (!fs::is_regular_file(path, ec)) {
        throw std::runtime_error("cannot read " + path.string() + " to take its sha256");
    }
    return file_digest(path, false);
}

namespace {

// ---------------------------------------------------------------------------------------------
// Chunked, resumable, parallel transfer of one file.

class NoRanges : public std::runtime_error {
public:
    NoRanges() : std::runtime_error("the server ignores HTTP ranges") {}
};

class Transfer {
public:
    Transfer(const DownloadRequest& request, const FetchOptions& options)
        : request_(request), options_(options), url_(request.url),
          chunk_bytes_(std::max<std::uint64_t>(options.chunk_bytes, kMiB)) {
        name_     = request.label.empty() ? request.target.filename().string() : request.label;
        partial_  = request.target.string() + ".incomplete";
        progress_ = partial_ + ".progress";
    }

    FetchedFile run() {
        FetchedFile out;
        out.path = name_;
        fs::create_directories(request_.target.parent_path());
        const auto begin = Clock::now();
        if (request_.size == 0) {
            single_stream();
            out.streams = 1;
        } else {
            plan_chunks();
            try {
                out.streams = parallel();
            } catch (const NoRanges&) {
                log_line(options_, "  " + out.path + ": the server ignores ranges; one stream");
                std::error_code ignored;
                fs::remove(partial_, ignored);
                fs::remove(progress_, ignored);
                single_stream();
                out.streams = 1;
            }
        }
        out.seconds = std::chrono::duration<double>(Clock::now() - begin).count();
        out.bytes   = fs::file_size(partial_);
        if (request_.size && out.bytes != request_.size) {
            throw std::runtime_error(out.path + ": received " + std::to_string(out.bytes) +
                                     " bytes, expected " + std::to_string(request_.size));
        }
        if (options_.verify && (!request_.sha256.empty() || !request_.git_sha1.empty())) {
            const bool git  = request_.sha256.empty();
            const auto want = ascii_lower(git ? request_.git_sha1 : request_.sha256);
            const auto got  = file_digest(partial_, git);
            if (got != want) {
                std::error_code ignored;
                fs::remove(partial_, ignored);
                fs::remove(progress_, ignored);
                throw std::runtime_error(out.path + ": " + (git ? "git sha1" : "sha256") +
                                         " mismatch: expected " + want + ", got " + got +
                                         " (the download was removed; fetch again)");
            }
            out.verified = true;
        }
        // Writable: FlushFileBuffers (Windows) flushes nothing through a read-only handle.
        if (const int fd = sys::open(partial_, O_RDWR); fd >= 0) {
            sys::fsync(fd);
            sys::close(fd);
        }
        rename_settled(partial_, request_.target);
        std::error_code ignored;
        fs::remove(progress_, ignored);
        return out;
    }

private:
    struct Chunk {
        std::uint64_t start = 0;
        std::uint64_t end   = 0;
        std::atomic<std::uint64_t> done{0};
        std::atomic<int> state{0}; // 0 pending, 1 active, 2 complete
        unsigned failures = 0;

        [[nodiscard]] std::uint64_t size() const noexcept { return end - start; }
    };

    struct Sink {
        Transfer* transfer = nullptr;
        Chunk* chunk       = nullptr;
        CURL* easy         = nullptr;
        int fd             = -1;
        bool accepted      = false;
        bool refused       = false; // a 200 for a range that does not start the file
    };

    void plan_chunks() {
        const auto size  = request_.size;
        const auto count = (size + chunk_bytes_ - 1) / chunk_bytes_;
        chunks_          = std::deque<Chunk>(count);
        for (std::uint64_t i = 0; i < count; ++i) {
            chunks_[i].start = i * chunk_bytes_;
            chunks_[i].end   = std::min(size, (i + 1) * chunk_bytes_);
        }
        // Resume: this downloader's per-chunk record, or the contiguous prefix another
        // downloader (a single-stream huggingface_hub) left behind.
        std::uint64_t resumed = 0;
        std::ifstream record(progress_);
        std::uint64_t record_size = 0, record_chunk = 0;
        if (fs::exists(partial_) && record && (record >> record_size >> record_chunk) &&
            record_size == size && record_chunk == chunk_bytes_) {
            for (auto& c : chunks_) {
                std::uint64_t done = 0;
                if (!(record >> done)) { break; }
                c.done = std::min(done, c.size());
            }
        } else if (fs::exists(partial_)) {
            const auto prefix = std::min<std::uint64_t>(fs::file_size(partial_), size);
            for (auto& c : chunks_) {
                c.done = prefix > c.start ? std::min(prefix, c.end) - c.start : 0;
            }
        }
        for (auto& c : chunks_) {
            resumed += c.done;
            if (c.done == c.size()) { c.state = 2; }
        }
        if (resumed) {
            log_line(options_, "  resuming " + name_ + " at " +
                                   human(static_cast<double>(resumed)) + " of " +
                                   human(static_cast<double>(size)));
        }
    }

    void save_progress() {
        std::lock_guard lock(progress_mutex_);
        const auto temporary = progress_ + ".tmp";
        {
            std::ofstream record(temporary);
            record << request_.size << ' ' << chunk_bytes_ << '\n';
            for (const auto& c : chunks_) { record << c.done.load() << '\n'; }
        }
        rename_settled(temporary, progress_);
    }

    static std::size_t write_range(char* data, std::size_t size, std::size_t count, void* user) {
        auto& sink       = *static_cast<Sink*>(user);
        const auto bytes = size * count;
        auto& chunk      = *sink.chunk;
        if (!sink.accepted) {
            long status = 0;
            curl_easy_getinfo(sink.easy, CURLINFO_RESPONSE_CODE, &status);
            const bool whole = status == 200 && chunk.start + chunk.done == 0;
            if (status != 206 && !whole) {
                sink.refused = status == 200;
                return 0;
            }
            sink.accepted = true;
        }
        const auto offset = chunk.start + chunk.done;
        const auto take   = std::min<std::uint64_t>(bytes, chunk.size() - chunk.done);
        std::size_t written = 0;
        while (written < take) {
            const auto n = sys::pwrite(sink.fd, data + written, take - written,
                                       static_cast<std::int64_t>(offset + written));
            if (n <= 0) { return 0; }
            written += static_cast<std::size_t>(n);
        }
        chunk.done += take;
        sink.transfer->received_ += take;
        return bytes; // the tail of a whole-file 200 past this chunk is dropped
    }

    std::string current_url() {
        std::lock_guard lock(url_mutex_);
        return url_;
    }

    void refresh_url(const std::string& stale) {
        std::lock_guard lock(url_mutex_);
        if (url_ != stale || !request_.refresh) { return; }
        url_ = request_.refresh();
        log_line(options_, "  " + name_ + ": download URL renewed");
    }

    // The rest of one chunk; returns when it completes, throws after too many failures.
    void fetch_chunk(Chunk& chunk, int fd) {
        while (chunk.done < chunk.size() && !failed_) {
            const auto url = current_url();
            Easy easy;
            Sink sink{this, &chunk, easy.handle, fd};
            const auto range =
                std::to_string(chunk.start + chunk.done) + "-" + std::to_string(chunk.end - 1);
            // Credentials go to the hub URL itself, never to a CDN it redirected to.
            if (url == request_.url) {
                for (const auto& line : request_.headers) { easy.header(line); }
            }
            curl_easy_setopt(easy.handle, CURLOPT_URL, url.c_str());
            curl_easy_setopt(easy.handle, CURLOPT_HTTPHEADER, easy.headers);
            curl_easy_setopt(easy.handle, CURLOPT_RANGE, range.c_str());
            curl_easy_setopt(easy.handle, CURLOPT_FOLLOWLOCATION, 1L);
            curl_easy_setopt(easy.handle, CURLOPT_WRITEFUNCTION, write_range);
            curl_easy_setopt(easy.handle, CURLOPT_WRITEDATA, &sink);
            curl_easy_setopt(easy.handle, CURLOPT_LOW_SPEED_LIMIT,
                             static_cast<long>(options_.min_speed));
            curl_easy_setopt(easy.handle, CURLOPT_LOW_SPEED_TIME,
                             static_cast<long>(options_.stall_seconds));
            const auto code = curl_easy_perform(easy.handle);
            long status     = 0;
            curl_easy_getinfo(easy.handle, CURLINFO_RESPONSE_CODE, &status);
            if (chunk.done == chunk.size()) { return; }
            if (sink.refused) { throw NoRanges(); }
            if (status == 401 || status == 403 || status == 410) { refresh_url(url); }
            if (code == CURLE_OPERATION_TIMEDOUT) { ++stalls_; }
            if (++chunk.failures > options_.retries) {
                if (transport_failure(code, status)) {
                    throw HubTransportError(name_ + ": bytes " + range + " failed " +
                                            std::to_string(chunk.failures) +
                                            " times (last: " + curl_text(code, status) + ")");
                }
                throw std::runtime_error(name_ + ": bytes " +
                                         range + " failed " + std::to_string(chunk.failures) +
                                         " times (last: " + curl_text(code, status) + ")");
            }
            log_line(options_, "  " + name_ + ": bytes " + range +
                                   " interrupted (" + curl_text(code, status) + "), resuming");
            std::this_thread::sleep_for(std::chrono::milliseconds(200 * chunk.failures));
        }
    }

    Chunk* claim() {
        std::lock_guard lock(claim_mutex_);
        for (auto& c : chunks_) {
            int pending = 0;
            if (c.state.compare_exchange_strong(pending, 1)) { return &c; }
        }
        return nullptr;
    }

    bool all_complete() const {
        return std::all_of(chunks_.begin(), chunks_.end(),
                           [](const Chunk& c) { return c.state == 2; });
    }

    unsigned parallel() {
        const int fd = sys::open(partial_, O_RDWR | O_CREAT | O_CLOEXEC, 0644);
        if (fd < 0) { throw std::runtime_error("cannot open " + partial_); }
        if (sys::truncate(fd, static_cast<std::int64_t>(request_.size)) != 0) {
            sys::close(fd);
            throw std::runtime_error("cannot size " + partial_);
        }
        const bool adaptive = options_.streams == 0;
        const unsigned most = adaptive ? std::max(1U, options_.max_streams) : options_.streams;
        const auto pending  = static_cast<unsigned>(std::count_if(
            chunks_.begin(), chunks_.end(), [](const Chunk& c) { return c.state != 2; }));
        const unsigned workers = std::max(1U, std::min(most, pending));
        target_                = adaptive ? 1U : workers;
        std::vector<std::thread> threads;
        std::exception_ptr error;
        std::mutex error_mutex;
        for (unsigned id = 0; id < workers; ++id) {
            threads.emplace_back([&, id] {
                try {
                    while (!failed_) {
                        if (id >= target_) {
                            if (all_complete()) { return; }
                            std::this_thread::sleep_for(std::chrono::milliseconds(50));
                            continue;
                        }
                        Chunk* chunk = claim();
                        if (!chunk) { return; }
                        fetch_chunk(*chunk, fd);
                        if (chunk->done == chunk->size()) { chunk->state = 2; }
                    }
                } catch (...) {
                    std::lock_guard lock(error_mutex);
                    if (!error) { error = std::current_exception(); }
                    failed_ = true;
                }
            });
        }
        // Throughput-driven ramp: double the streams while each doubling gains 15 %.
        const auto window = std::chrono::milliseconds(2500);
        double best_rate  = 0.0;
        unsigned best     = target_;
        bool ramping      = adaptive && workers > 1;
        auto mark         = Clock::now();
        auto mark_bytes   = received_.load();
        auto last_save    = Clock::now();
        while (!failed_ && !all_complete()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            const auto now = Clock::now();
            if (now - last_save > std::chrono::seconds(2)) {
                save_progress();
                last_save = now;
            }
            if (!ramping || now - mark < window) { continue; }
            const double rate = static_cast<double>(received_.load() - mark_bytes) /
                                std::chrono::duration<double>(now - mark).count();
            log_line(options_, "  " + name_ + ": " +
                                   std::to_string(target_.load()) + " stream(s) " + human(rate) +
                                   "/s");
            if (rate > best_rate * 1.15 && target_ < workers) {
                best_rate = rate;
                best      = target_;
                target_   = std::min(workers, target_ * 2);
            } else {
                if (rate > best_rate) { best = target_; }
                target_ = best;
                ramping = false;
            }
            mark       = Clock::now();
            mark_bytes = received_.load();
        }
        for (auto& thread : threads) { thread.join(); }
        sys::close(fd);
        if (error) {
            save_progress();
            std::rethrow_exception(error);
        }
        return target_;
    }

    // Unknown size (or a server without ranges): one stream, appended to what a previous
    // attempt wrote when the server honours an open range.
    struct StreamSink {
        CURL* easy = nullptr;
        std::FILE* file = nullptr;
        const std::string* path = nullptr;
        bool opened = false;
        bool append = false;
    };

    static std::size_t write_stream(char* data, std::size_t size, std::size_t count, void* user) {
        auto& sink = *static_cast<StreamSink*>(user);
        if (!sink.opened) {
            long status = 0;
            curl_easy_getinfo(sink.easy, CURLINFO_RESPONSE_CODE, &status);
            if (status != 200 && status != 206) { return 0; }
            // A 200 restarts the file; a 206 continues it.
            sink.file   = std::fopen(sink.path->c_str(), status == 206 && sink.append ? "ab" : "wb");
            sink.opened = true;
            if (!sink.file) { return 0; }
        }
        return std::fwrite(data, 1, size * count, sink.file) == size * count ? size * count : 0;
    }

    void single_stream() {
        const auto url = current_url();
        for (unsigned attempt = 0;; ++attempt) {
            const auto have = fs::exists(partial_) ? fs::file_size(partial_) : 0;
            Easy easy;
            StreamSink sink{easy.handle, nullptr, &partial_, false, have > 0};
            if (url == request_.url) {
                for (const auto& line : request_.headers) { easy.header(line); }
            }
            const auto range = std::to_string(have) + "-";
            curl_easy_setopt(easy.handle, CURLOPT_URL, url.c_str());
            curl_easy_setopt(easy.handle, CURLOPT_HTTPHEADER, easy.headers);
            if (have) { curl_easy_setopt(easy.handle, CURLOPT_RANGE, range.c_str()); }
            curl_easy_setopt(easy.handle, CURLOPT_FOLLOWLOCATION, 1L);
            curl_easy_setopt(easy.handle, CURLOPT_WRITEFUNCTION, write_stream);
            curl_easy_setopt(easy.handle, CURLOPT_WRITEDATA, &sink);
            curl_easy_setopt(easy.handle, CURLOPT_LOW_SPEED_LIMIT,
                             static_cast<long>(options_.min_speed));
            curl_easy_setopt(easy.handle, CURLOPT_LOW_SPEED_TIME,
                             static_cast<long>(options_.stall_seconds));
            const auto code = curl_easy_perform(easy.handle);
            long status     = 0;
            curl_easy_getinfo(easy.handle, CURLINFO_RESPONSE_CODE, &status);
            if (sink.file) { std::fclose(sink.file); }
            if (code == CURLE_OK && (status == 200 || status == 206)) { return; }
            if (attempt >= options_.retries) {
                if (transport_failure(code, status)) {
                    throw HubTransportError(name_ + ": download failed (" +
                                            curl_text(code, status) + ")");
                }
                throw std::runtime_error(name_ +
                                         ": download failed (" + curl_text(code, status) + ")");
            }
            log_line(options_, "  " + name_ + ": interrupted (" +
                                   curl_text(code, status) + "), resuming");
            std::this_thread::sleep_for(std::chrono::milliseconds(200 * (attempt + 1)));
        }
    }

    const DownloadRequest& request_;
    const FetchOptions& options_;
    std::string url_;
    std::uint64_t chunk_bytes_;
    std::mutex url_mutex_, claim_mutex_, progress_mutex_;
    std::string name_, partial_, progress_;
    std::deque<Chunk> chunks_;
    std::atomic<unsigned> target_{1};
    std::atomic<std::uint64_t> received_{0};
    std::atomic<bool> failed_{false};
    std::atomic<unsigned> stalls_{0};
};

// ---------------------------------------------------------------------------------------------
// Hubs.

struct Listing {
    std::string commit;
    std::vector<RemoteFile> files;
};

const std::string& stored_path(const RemoteFile& file) {
    return file.stored.empty() ? file.path : file.stored;
}

// Where to download one file from, and what to check it against.
struct Resolved {
    std::string url;
    std::uint64_t size = 0;
    std::string sha256;
    std::string git_sha1;
    bool authorized = false; // the URL takes the hub's credentials
};

class Hub {
public:
    virtual ~Hub()                                                            = default;
    // `fresh`: a branch or tag is asked of the hub even when its answer is kept (--refetch, the
    // local page's check for a moved branch); the answer is kept as any other.
    [[nodiscard]] virtual Listing list(const std::string& repo, const std::string& revision,
                                       bool fresh = false)                                   = 0;
    [[nodiscard]] virtual Resolved resolve(const std::string& repo, const std::string& commit,
                                           const RemoteFile& file)                           = 0;
    [[nodiscard]] virtual std::vector<std::string> credentials() const                       = 0;
    [[nodiscard]] virtual fs::path cache_dir(const fs::path& root, const std::string& repo) const = 0;
};

[[noreturn]] void throw_hub_error(const std::string& what, const Response& response,
                                  const std::string& hint) {
    const std::string text = what + ": " + curl_text(response.code, response.status) +
                             (hint.empty() ? "" : " (" + hint + ")");
    if (transport_failure(response.code, response.status)) { throw HubTransportError(text); }
    throw std::runtime_error(text);
}

// Whether a revision is a commit's name: what it holds never changes.
bool names_commit(std::string_view revision) {
    return revision.size() == 40 && std::all_of(revision.begin(), revision.end(), [](char c) {
               return std::isxdigit(static_cast<unsigned char>(c)) != 0;
           });
}

// How long a branch or tag's answer (its commit and files) is reused without asking the hub:
// $NINFERNO_HUB_REVISION_TTL seconds, by default a day; 0 keeps nothing (every lookup asks the hub
// and waits for it, as before answers were kept).
std::int64_t revision_ttl_seconds() {
    const std::string text = sys::env("NINFERNO_HUB_REVISION_TTL");
    if (text.empty()) { return kRevisionTtlSeconds; }
    std::int64_t value      = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc() || end != text.data() + text.size() || value < 0) {
        throw std::runtime_error("NINFERNO_HUB_REVISION_TTL must be a whole number of seconds, "
                                 "got '" +
                                 text + "'");
    }
    return value;
}

constexpr QuickWait kQuickWait{.connect_seconds = kRevisionTimeoutSeconds,
                               .stall_seconds   = kRevisionTimeoutSeconds,
                               .total_seconds   = 60};

std::int64_t unix_now() {
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

class HuggingFace final : public Hub {
public:
    // `revisions`: the directory a branch or tag's answers are kept in across processes (see
    // list); empty: none kept. `log`: where a lookup that fell back on a kept answer says so.
    explicit HuggingFace(std::string endpoint, fs::path revisions = {},
                         std::function<void(const std::string&)> log = {})
        : endpoint_(std::move(endpoint)), revisions_(std::move(revisions)), log_(std::move(log)) {
        token_ = hub_token().value;
    }

    Listing list(const std::string& repo, const std::string& revision,
                 bool fresh = false) override {
        // A commit's files never change: its listing is asked once per process (#1400: a plan
        // asked the same commit's 28 times) and kept on disk for good (an immutable answer). A
        // branch or tag may move: its answer is kept for revision_ttl_seconds() (list_ref).
        // The token is part of the key: another one may not see a private commit.
        const bool commit     = names_commit(revision);
        const std::string key = endpoint_ + "\n" + repo + "\n" + revision + "\n" +
                                (token_.empty() ? std::string() : sha256_hex(token_));
        static std::mutex listed_mutex;
        static std::map<std::string, Listing> listed;
        if (commit) {
            std::lock_guard lock(listed_mutex);
            if (const auto it = listed.find(key); it != listed.end()) { return it->second; }
        }
        const bool keep     = !revisions_.empty() && revision_ttl_seconds() > 0;
        const fs::path file = revisions_ / (sha256_hex(key).substr(0, 32) + ".json");
        Listing out;
        if (!keep) {
            out = list_now(repo, revision);
        } else if (commit) {
            if (auto kept = read_kept(file, repo, revision)) {
                out = std::move(kept->listing);
            } else {
                out = list_now(repo, revision);
                write_kept(file, repo, revision, out, unix_now(), 0);
            }
        } else {
            return list_ref(repo, revision, file, fresh);
        }
        if (commit) {
            std::lock_guard lock(listed_mutex);
            if (listed.size() >= 256) { listed.clear(); }
            listed.emplace(key, out);
        }
        return out;
    }

    struct Kept {
        Listing listing;
        std::int64_t fetched_at = 0; // when the hub gave it
        std::int64_t retry_at   = 0; // a lookup that fell back on it: not asked again before
    };

    // A kept answer of `repo`@`revision` (its file names the key's sha256: endpoint, repository,
    // revision and the token's sha256, never the token); nullopt when none or unreadable.
    static std::optional<Kept> read_kept(const fs::path& file, const std::string& repo,
                                         const std::string& revision) {
        try {
            if (!fs::exists(file)) { return std::nullopt; }
            std::ifstream in(file);
            const auto document = Json::parse(in);
            if (document.value("schema", std::string()) != kRevisionSchema ||
                document.value("repo", std::string()) != repo ||
                document.value("revision", std::string()) != revision) {
                return std::nullopt;
            }
            Kept kept;
            kept.listing.commit = document.at("commit").get<std::string>();
            for (const auto& f : document.at("files")) {
                kept.listing.files.push_back(
                    RemoteFile{.path     = f.at("path").get<std::string>(),
                               .size     = f.value("size", std::uint64_t{0}),
                               .sha256   = f.value("sha256", std::string()),
                               .git_sha1 = f.value("git_sha1", std::string())});
            }
            share_ngram_table(kept.listing.files);
            kept.fetched_at = document.value("fetched_at", std::int64_t{0});
            kept.retry_at   = document.value("retry_at", std::int64_t{0});
            return kept;
        } catch (const std::exception&) { return std::nullopt; } // asked again
    }

    static void write_kept(const fs::path& file, const std::string& repo,
                           const std::string& revision, const Listing& listing,
                           std::int64_t fetched_at, std::int64_t retry_at) {
        try {
            Json files = Json::array();
            for (const auto& f : listing.files) {
                if (!f.stored.empty()) { continue; } // read_kept gives it again
                files.push_back({{"path", f.path},
                                 {"size", f.size},
                                 {"sha256", f.sha256},
                                 {"git_sha1", f.git_sha1}});
            }
            const Json document = {{"schema", kRevisionSchema},
                                   {"repo", repo},
                                   {"revision", revision},
                                   {"commit", listing.commit},
                                   {"fetched_at", fetched_at},
                                   {"retry_at", retry_at},
                                   {"files", files}};
            fs::create_directories(file.parent_path());
            write_file_atomic(file, document.dump());
        } catch (const std::exception&) {} // not kept: the next start asks again
    }

    // A branch or tag: its kept answer is reused for revision_ttl_seconds() without asking the
    // hub. Older, the hub is asked with a quick wait (kRevisionTimeoutSeconds to connect and to
    // start answering); one that does not, or cannot be reached, leaves the kept answer standing,
    // said in one log line, and is not waited for again for kRevisionRetrySeconds. Without a kept
    // answer, or `fresh`, the hub is asked as always. A refusal (401, 404) is the hub's answer,
    // never covered by a kept one.
    Listing list_ref(const std::string& repo, const std::string& revision, const fs::path& file,
                     bool fresh) {
        std::optional<Kept> kept = fresh ? std::nullopt : read_kept(file, repo, revision);
        const std::int64_t now   = unix_now();
        if (kept) {
            const std::int64_t age = now - kept->fetched_at;
            if ((age >= 0 && age < revision_ttl_seconds()) || now < kept->retry_at) {
                return kept->listing;
            }
        }
        Listing out;
        try {
            out = list_now(repo, revision, kept.has_value());
        } catch (const HubTransportError& error) {
            if (!kept) { throw; }
            if (log_) {
                log_("hub | " + repo + "@" + revision + ": no answer in " +
                     std::to_string(kRevisionTimeoutSeconds) + " s (" + error.what() +
                     "); using the commit it named " +
                     std::to_string((now - kept->fetched_at) / 3600) + " h ago, " +
                     kept->listing.commit.substr(0, 12) + ", and asking again in " +
                     std::to_string(kRevisionRetrySeconds / 60) +
                     " min (HF_HUB_OFFLINE=1 skips the lookup)");
            }
            write_kept(file, repo, revision, kept->listing, kept->fetched_at,
                       now + kRevisionRetrySeconds);
            return kept->listing;
        }
        write_kept(file, repo, revision, out, unix_now(), 0);
        return out;
    }

    // `quick`: one try with the quick wait (a kept answer stands behind it); otherwise the usual
    // request, retried while it fails transiently.
    Listing list_now(const std::string& repo, const std::string& revision, bool quick = false) {
        const auto url = endpoint_ + "/api/models/" + repo + "/revision/" + url_path(revision) +
                         "?blobs=true";
        const auto response = quick ? request_once(url, credentials(), false, true, 0, kQuickWait)
                                    : request(url, credentials(), false, true);
        if (response.code != CURLE_OK || response.status != 200) {
            throw_hub_error(
                "listing " + repo + "@" + revision, response,
                response.status == 401 || response.status == 403 ? listing_hint(repo)
                : response.status == 404
                    ? "no such repository or revision (without a token a private repository "
                      "answers 404 too: set HF_TOKEN)"
                    : "");
        }
        const auto body = Json::parse(response.body);
        Listing out;
        out.commit = body.value("sha", revision);
        for (const auto& sibling : body.value("siblings", Json::array())) {
            RemoteFile file;
            file.path = sibling.value("rfilename", std::string());
            file.size = sibling.value("size", std::uint64_t{0});
            if (const auto it = sibling.find("lfs"); it != sibling.end() && it->is_object()) {
                file.sha256 = it->value("sha256", it->value("oid", std::string()));
                file.size   = it->value("size", file.size);
            } else {
                file.git_sha1 = sibling.value("blobId", std::string());
            }
            if (!file.path.empty()) { out.files.push_back(std::move(file)); }
        }
        share_ngram_table(out.files);
        return out;
    }

    Resolved resolve(const std::string& repo, const std::string& commit,
                     const RemoteFile& file) override {
        Resolved out;
        out.url = endpoint_ + "/" + repo + "/resolve/" + commit + "/" + url_path(stored_path(file));
        out.size     = file.size;
        out.sha256   = file.sha256;
        out.git_sha1 = file.git_sha1;
        // The hub answers an LFS file with a redirect to its CDN, naming the content sha256 in
        // X-Linked-Etag (the CDN's own ETag is something else); a small file comes directly.
        for (int hop = 0; hop < 5; ++hop) {
            const auto head = request(out.url, credentials(), true, false);
            if (head.code != CURLE_OK) { throw_hub_error("resolving " + file.path, head, ""); }
            if (head.status >= 300 && head.status < 400 && !head.redirect.empty()) {
                if (const auto it = head.headers.find("x-linked-etag"); it != head.headers.end()) {
                    // 64 hex digits: an LFS file's sha256; 40: a git-stored file's blob sha1
                    // (Xet-backed repositories redirect those too).
                    const auto linked = ascii_lower(trim_etag(it->second));
                    auto& expected    = linked.size() == 40 ? out.git_sha1 : out.sha256;
                    if (!expected.empty() && linked != ascii_lower(expected)) {
                        throw std::runtime_error(file.path + ": X-Linked-Etag " + linked +
                                                 " disagrees with the listing's " +
                                                 (linked.size() == 40 ? "blob id " : "sha256 ") +
                                                 expected);
                    }
                    expected = linked;
                    if (const auto size = head.headers.find("x-linked-size");
                        size != head.headers.end()) {
                        out.size = std::stoull(size->second);
                    }
                    out.url        = head.redirect;
                    out.authorized = false;
                    return out;
                }
                out.url = head.redirect; // a renamed repository: follow on the hub
                continue;
            }
            if (head.status == 200) {
                out.authorized = true;
                if (!out.size) {
                    if (const auto it = head.headers.find("content-length");
                        it != head.headers.end()) {
                        out.size = std::stoull(it->second);
                    }
                }
                return out;
            }
            throw_hub_error("resolving " + file.path, head,
                            head.status == 401 || head.status == 403 ? access_hint(repo) : "");
        }
        throw std::runtime_error(file.path + ": too many redirects");
    }

    std::vector<std::string> credentials() const override {
        if (token_.empty()) { return {}; }
        return {"Authorization: Bearer " + token_};
    }

    fs::path cache_dir(const fs::path& root, const std::string& repo) const override {
        return root / hub_repo_directory(repo);
    }

private:
    // The hub answers a listing 401 for a repository that does not exist and for a private one
    // alike (a gated repository lists; its files answer 401).
    std::string listing_hint(const std::string& repo) const {
        return token_.empty()
                   ? "no such repository, or a private one: check the id at " + endpoint_ + "/" +
                         repo + "; a private one needs HF_TOKEN"
                   : "no such repository, or one the token in HF_TOKEN cannot see: check the id "
                     "at " + endpoint_ + "/" + repo;
    }

    // A gated repository answers 401/403 for its files until the account behind the token has
    // accepted its terms on the model page.
    std::string access_hint(const std::string& repo) const {
        return token_.empty()
                   ? "gated or private: accept its terms at " + endpoint_ + "/" + repo +
                         " and set HF_TOKEN to a read token of that account"
                   : "the token in HF_TOKEN has no access: accept the terms at " + endpoint_ +
                         "/" + repo + " with the token's account, or use a token that has access";
    }

    std::string endpoint_;
    fs::path revisions_;
    std::function<void(const std::string&)> log_;
    std::string token_;
};

class ModelScope final : public Hub {
public:
    explicit ModelScope(std::string endpoint) : endpoint_(std::move(endpoint)) {
        token_ = sys::env("MODELSCOPE_API_TOKEN");
    }

    Listing list(const std::string& repo, const std::string& revision,
                 bool /*fresh*/ = false) override {
        const auto url = endpoint_ + "/api/v1/models/" + repo + "/repo/files?Revision=" +
                         url_path(revision) + "&Recursive=true";
        const auto response = request(url, credentials(), false, true);
        if (response.code != CURLE_OK || response.status != 200) {
            throw_hub_error("listing " + repo + "@" + revision + " on ModelScope", response,
                            response.status == 404 ? "no such repository or revision" : "");
        }
        const auto body = Json::parse(response.body);
        Listing out;
        out.commit = revision;
        const auto& files = body.at("Data").at("Files");
        for (const auto& item : files) {
            if (item.value("Type", std::string("blob")) != "blob") { continue; }
            RemoteFile file;
            file.path   = item.value("Path", item.value("Name", std::string()));
            file.size   = item.value("Size", std::uint64_t{0});
            file.sha256 = item.value("Sha256", std::string());
            if (item.contains("Revision") && item["Revision"].is_string()) {
                out.commit = item["Revision"].get<std::string>();
            }
            if (!file.path.empty()) { out.files.push_back(std::move(file)); }
        }
        share_ngram_table(out.files);
        return out;
    }

    Resolved resolve(const std::string& repo, const std::string& commit,
                     const RemoteFile& file) override {
        Resolved out;
        out.url = endpoint_ + "/models/" + repo + "/resolve/" + url_path(commit) + "/" +
                  url_path(stored_path(file));
        out.size       = file.size;
        out.sha256     = file.sha256;
        out.authorized = true;
        return out;
    }

    std::vector<std::string> credentials() const override {
        if (token_.empty()) { return {}; }
        return {"Authorization: Bearer " + token_};
    }

    fs::path cache_dir(const fs::path& root, const std::string& repo) const override {
        return root / "modelscope" / hub_repo_directory(repo);
    }

private:
    std::string endpoint_;
    std::string token_;
};

} // namespace

std::optional<std::string> local_commit(const std::filesystem::path& repo_dir,
                                        const std::string& revision) {
    const std::string rev = revision.empty() ? std::string("main") : revision;
    if (rev.size() == 40 && rev.find_first_not_of("0123456789abcdef") == std::string::npos) {
        return rev;
    }
    std::ifstream ref(repo_dir / "refs" / rev);
    std::string commit;
    if (!(ref >> commit) || commit.find_first_of("/\\.") != std::string::npos) {
        return std::nullopt;
    }
    return commit;
}

fs::path default_hub_cache() {
    if (const auto hub = sys::env("HF_HUB_CACHE"); !hub.empty()) { return hub; }
    if (const auto home = sys::env("HF_HOME"); !home.empty()) { return fs::path(home) / "hub"; }
    if (const auto xdg = sys::env("XDG_CACHE_HOME"); !xdg.empty()) {
        return fs::path(xdg) / "huggingface" / "hub";
    }
    const auto home = sys::home_dir();
    return (home.empty() ? fs::temp_directory_path() : home) / ".cache" / "huggingface" / "hub";
}

fs::path hub_token_path() {
    if (const auto path = sys::env("HF_TOKEN_PATH"); !path.empty()) { return path; }
    if (const auto home = sys::env("HF_HOME"); !home.empty()) { return fs::path(home) / "token"; }
    if (const auto xdg = sys::env("XDG_CACHE_HOME"); !xdg.empty()) {
        return fs::path(xdg) / "huggingface" / "token";
    }
    const auto home = sys::home_dir();
    return (home.empty() ? fs::temp_directory_path() : home) / ".cache" / "huggingface" / "token";
}

HubToken hub_token() {
    for (const char* name : {"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"}) {
        if (auto value = sys::env(name); !value.empty()) { return {std::move(value), name}; }
    }
    std::ifstream in(hub_token_path());
    std::string value;
    std::getline(in, value);
    while (!value.empty() && std::isspace(static_cast<unsigned char>(value.back()))) {
        value.pop_back();
    }
    if (value.empty()) { return {}; }
    return {std::move(value), hub_token_path().string()};
}

void save_hub_token(const std::string& token) {
    const auto path = hub_token_path();
    std::error_code ec;
    if (token.empty()) {
        fs::remove(path, ec);
        return;
    }
    if (token.find_first_of("\r\n \t") != std::string::npos) {
        throw std::invalid_argument("a Hugging Face token is one word");
    }
    fs::create_directories(path.parent_path(), ec);
    const auto temp = path.string() + ".tmp";
    {
        std::ofstream out(temp, std::ios::binary | std::ios::trunc);
        if (!out) { throw std::runtime_error("cannot write " + temp); }
        out << token;
    }
    // Read by its owner only, as huggingface_hub writes it.
    fs::permissions(temp, fs::perms::owner_read | fs::perms::owner_write,
                    fs::perm_options::replace, ec);
    if (ec) { // a credential others could read is not kept
        const auto why = ec.message();
        fs::remove(temp, ec);
        throw std::runtime_error("cannot make " + temp + " readable by its owner only: " + why);
    }
    fs::rename(temp, path, ec);
    if (ec) { // rename does not replace an existing file on Windows
        ec.clear();
        fs::remove(path, ec);
        if (!ec) { fs::rename(temp, path, ec); }
    }
    if (ec) {
        std::error_code ignored;
        fs::remove(temp, ignored);
        throw std::runtime_error("cannot write " + path.string() + ": " + ec.message());
    }
}

namespace {

bool hub_offline() {
    const auto value = ascii_lower(sys::env("HF_HUB_OFFLINE"));
    return value == "1" || value == "true" || value == "yes" || value == "on";
}

// ---------------------------------------------------------------------------------------------
// What to download.

#ifdef _WIN32
// fnmatch(pattern, path, 0): * and ? match any characters ('/' too), [...] a set ([!...] or
// [^...] its complement, a-z ranges), and a backslash quotes the next character.
bool fnmatch_like(const char* p, const char* s) {
    for (; *p; ++p, ++s) {
        if (*p == '*') {
            while (p[1] == '*') { ++p; }
            for (const char* rest = s;; ++rest) {
                if (fnmatch_like(p + 1, rest)) { return true; }
                if (!*rest) { return false; }
            }
        }
        if (!*s) { return false; }
        if (*p == '?') { continue; }
        if (*p == '[') {
            const char* q     = p + 1;
            const bool invert = *q == '!' || *q == '^';
            if (invert) { ++q; }
            bool hit = false;
            for (bool first = true; *q && (first || *q != ']'); first = false, ++q) {
                if (q[1] == '-' && q[2] && q[2] != ']') {
                    hit = hit || (*s >= q[0] && *s <= q[2]);
                    q += 2;
                } else {
                    hit = hit || *s == *q;
                }
            }
            if (*q != ']') { // no closing bracket: '[' is itself
                if (*s != '[') { return false; }
                continue;
            }
            if (hit == invert) { return false; }
            p = q;
            continue;
        }
        if (*p == '\\' && p[1]) { ++p; }
        if (*p != *s) { return false; }
    }
    return !*s;
}
#endif

bool glob(const std::string& pattern, const std::string& path) {
#ifdef _WIN32
    return fnmatch_like(pattern.c_str(), path.c_str());
#else
    return fnmatch(pattern.c_str(), path.c_str(), 0) == 0;
#endif
}

// The split stem of a GGUF file name ("x-00001-of-00003.gguf" -> "x"), or the name.
std::string gguf_group(const std::string& path) {
    static const std::regex split(R"((.*)-\d{5}-of-\d{5}\.gguf)", std::regex::icase);
    std::smatch match;
    return std::regex_match(path, match, split) ? match[1].str() : path;
}

// How many parts a split's file name announces ("x-00001-of-00003.gguf": 3); 1 for a whole file.
std::size_t gguf_parts(const std::string& path) {
    static const std::regex split(R"(.*-\d{5}-of-(\d{5})\.gguf)", std::regex::icase);
    std::smatch match;
    return std::regex_match(path, match, split) ? std::stoul(match[1].str()) : 1;
}

// The files of the split whose first is `first`, in order, where all of them are there; else it
// alone.
std::vector<fs::path> gguf_parts_here(const fs::path& first) {
    const std::string name = first.filename().string();
    std::vector<fs::path> out;
    for (std::size_t part = 1, parts = gguf_parts(name); parts > 1 && part <= parts; ++part) {
        char suffix[32];
        std::snprintf(suffix, sizeof suffix, "-%05zu-of-%05zu.gguf", part, parts);
        out.push_back(first.parent_path() / (gguf_group(name) + suffix));
        if (!fs::is_regular_file(out.back())) { return {first}; }
    }
    return out.empty() ? std::vector{first} : out;
}

// A model's name without its folders, ".gguf" and quantization label, lowercase.
std::string gguf_plain_name(const std::string& group) {
    auto name = ascii_lower(fs::path(group).filename().string());
    if (name.ends_with(".gguf")) { name.resize(name.size() - 5); }
    const auto label = ascii_lower(gguf_quant_label(group));
    if (const auto at = label.empty() ? std::string::npos : name.rfind(label);
        at != std::string::npos) {
        name.erase(at, label.size());
    }
    return name;
}

// The words of a name: "qwen3.8-27b_heretic" -> qwen3.8, 27b, heretic. "no-mtp" is one word.
std::set<std::string> name_words(const std::string& name) {
    std::set<std::string> out;
    std::string word, last;
    for (const char c : name + "-") {
        if (c != '-' && c != '_' && c != ' ') {
            word += c;
        } else if (!word.empty()) {
            if (word == "mtp" && (last == "no" || last == "non" || last == "without")) {
                word = last + word;
            }
            last = word;
            out.insert(std::move(word));
            word.clear();
        }
    }
    return out;
}

// Of the models one label names, the one it means (gguf_group_for_quant in fetch.h).
std::string nearest_model(const std::vector<std::string>& groups, const std::string& repo) {
    const auto words_of_repo = name_words(ascii_lower(repo.substr(repo.find('/') + 1)));
    const auto rank          = [&](const std::string& group) {
        // A folder named by the label holds that quantization, not another version.
        const auto label      = ascii_lower(gguf_quant_label(group));
        std::size_t depth     = 0;
        const fs::path folder = fs::path(group).parent_path();
        for (const auto& part : folder) {
            depth += label.empty() || ascii_lower(part.string()).find(label) == std::string::npos;
        }
        const auto name  = gguf_plain_name(group);
        const auto words = name_words(name);
        const auto added = std::count_if(words.begin(), words.end(), [&](const std::string& word) {
            return word != "mtp" && !words_of_repo.contains(word);
        });
        const auto lacks =
            std::count_if(words_of_repo.begin(), words_of_repo.end(), [&](const std::string& word) {
                return word != "gguf" && !words.contains(word);
            });
        return std::make_tuple(depth, !words.contains("mtp"), added, lacks, name.size(), group);
    };
    return *std::min_element(groups.begin(), groups.end(),
                             [&](const auto& x, const auto& y) { return rank(x) < rank(y); });
}

// Quantization preference when the user names none and no GPU picks one (ninferno-serve takes
// the largest that fits its GPU before it fetches: serve/plan_offline.h; --prepare-only and
// ninferno-convert come here): lossless into the engine first (NVFP4, MXFP4), then the
// near-lossless and larger types the engine serves (8 bits or fewer); BF16 and F16, which it does
// not, last.
int gguf_rank(const std::string& name) {
    static const std::vector<std::string> order = {
        "nvfp4",  "mxfp4", "q8_0", "q6_k",   "q5_k_m", "q5_k_s", "q4_k_m", "q4_k_s", "iq4_xs",
        "iq4_nl", "q4_0",  "q4_1", "q3_k_m", "q3_k_l", "q3_k_s", "q2_k",   "bf16",   "f16"};
    const auto text = ascii_lower(name);
    for (std::size_t i = 0; i < order.size(); ++i) {
        if (text.find(order[i]) != std::string::npos) { return static_cast<int>(i); }
    }
    return static_cast<int>(order.size());
}

constexpr const char* kFrontend[] = {"config.json",           "tokenizer.json",
                                     "tokenizer_config.json", "chat_template.jinja",
                                     "generation_config.json", "preprocessor_config.json",
                                     "video_preprocessor_config.json"};

// Transformers names its weights model.safetensors or model-NNNNN-of-NNNNN.safetensors, and a
// checkpoint may keep a part in its own model_<part>.safetensors that the index names (Qwen3.5's
// MTP layers: model_mtp.safetensors); when they are there, other top-level files are a second copy
// in another layout (Mistral repositories also ship consolidated.safetensors, as large as the
// model). The fetch takes those files (choose_files) and the listing counts them (list_quants).
bool transformers_weight_file(const std::string& path) {
    return path == "model.safetensors" ||
           ((path.starts_with("model-") || path.starts_with("model_")) &&
            path.ends_with(".safetensors"));
}

// Why a repository with GGUF files offers none (gguf_models): splits whose parts are elsewhere.
std::string no_whole_model(const std::vector<GgufModel>& models, const std::string& repo) {
    std::string out = repo + " holds no whole GGUF model:";
    for (const auto& model : models) {
        out += "\n  " + model.group + " has " + std::to_string(model.files.size()) + " of its " +
               std::to_string(gguf_parts(model.files.front().path)) + " parts";
    }
    return out;
}

std::vector<RemoteFile> choose_files(const Listing& listing, const FetchOptions& options,
                                     const std::string& repo) {
    std::vector<RemoteFile> out;
    if (!options.include.empty()) {
        for (const auto& file : listing.files) {
            for (const auto& pattern : options.include) {
                if (glob(pattern, file.path)) {
                    out.push_back(file);
                    break;
                }
            }
        }
        if (out.empty()) {
            std::string patterns;
            for (const auto& pattern : options.include) {
                patterns += (patterns.empty() ? "" : ", ") + pattern;
            }
            throw std::runtime_error(repo + ": no file matches --include " + patterns + " (of " +
                                     std::to_string(listing.files.size()) + " files)");
        }
        return out;
    }
    std::vector<const RemoteFile*> safetensors;
    for (const auto& file : listing.files) {
        // Top-level weights alone make a repository a checkpoint (list_quants): a GGUF repository
        // may keep other formats' in folders.
        if (ascii_lower(file.path).ends_with(".safetensors") &&
            file.path.find('/') == std::string::npos) {
            safetensors.push_back(&file);
        }
    }
    // The front-end files, and the tokenizers-library ones a checkpoint keeps beside its own
    // tokenizer in tokenizer-compat/ (Qwen/Qwen4-35B-A3B-FP8: convert/qwen4.cpp reads them).
    const auto add_frontend = [&] {
        for (const auto& file : listing.files) {
            const std::string_view compat = "tokenizer-compat/";
            const std::string name =
                file.path.starts_with(compat) ? file.path.substr(compat.size()) : file.path;
            if (std::find(std::begin(kFrontend), std::end(kFrontend), name) !=
                std::end(kFrontend)) {
                out.push_back(file);
            }
        }
    };
    if (!safetensors.empty() && options.quant.empty()) {
        add_frontend();
        // The top-level weights (subdirectories hold originals and other formats).
        for (const auto& file : listing.files) {
            if (file.path == "model.safetensors.index.json") { out.push_back(file); }
        }
        // Transformers-named weights, when there are any (transformers_weight_file).
        const bool named = std::any_of(safetensors.begin(), safetensors.end(), [&](const auto* f) {
            return transformers_weight_file(f->path);
        });
        for (const auto* file : safetensors) {
            if (!named || transformers_weight_file(file->path)) { out.push_back(*file); }
        }
        return out;
    }
    // A --quant that is an MTP sidecar's whole name (a drafter: mtp-<model>-Q4_0) takes that file;
    // a sidecar is never the model otherwise, and a projector or an importance matrix never is.
    if (!options.quant.empty()) {
        const auto want = ascii_lower(options.quant) + ".gguf";
        std::vector<const RemoteFile*> named;
        for (const auto& file : listing.files) {
            const auto name = ascii_lower(std::filesystem::path(file.path).filename().string());
            if (name == want && gguf_auxiliary_file(name) &&
                name.find("mmproj") == std::string::npos &&
                name.find("imatrix") == std::string::npos && !gguf_ngram_table(name)) {
                named.push_back(&file);
            }
        }
        if (named.size() > 1) {
            std::string paths;
            for (const auto* file : named) { paths += "\n  " + file->path; }
            throw std::runtime_error(repo + ": --quant " + options.quant + " names " +
                                     std::to_string(named.size()) + " files:" + paths);
        }
        if (named.size() == 1) {
            out.push_back(*named.front());
            return out;
        }
    }
    const auto models = gguf_models(listing.files, repo);
    if (models.empty()) {
        throw std::runtime_error(repo + " holds neither safetensors weights nor a GGUF model" +
                                 (options.quant.empty() ? "" : " (for --quant " + options.quant + ")"));
    }
    const GgufModel* chosen = nullptr;
    if (!options.quant.empty()) {
        std::map<std::string, std::uint64_t> sizes;
        std::set<std::string> offered;
        for (const auto& model : models) {
            sizes[model.group] = model.bytes;
            if (model.offered) { offered.insert(model.group); }
        }
        const auto group = gguf_group_for_quant(sizes, options.quant, repo, offered);
        for (const auto& model : models) {
            if (model.group == group) { chosen = &model; }
        }
    } else {
        int best = 1 << 30;
        for (const auto& model : models) {
            if (!model.offered) { continue; }
            const auto rank = gguf_rank(model.label.empty() ? model.group : model.label);
            if (rank < best) {
                best   = rank;
                chosen = &model;
            }
        }
        if (chosen == nullptr) { throw std::runtime_error(no_whole_model(models, repo)); }
    }
    add_frontend();
    out.insert(out.end(), chosen->files.begin(), chosen->files.end());
    return out;
}

} // namespace

void share_ngram_table(std::vector<RemoteFile>& files) {
    std::optional<RemoteFile> table;
    std::map<std::string, std::vector<std::string>> splits; // group -> its parts
    for (const auto& file : files) {
        const auto name = ascii_lower(file.path);
        if (!name.ends_with(".gguf")) { continue; }
        if (gguf_ngram_table(name)) {
            if (!table || file.size < table->size) { table = file; }
        } else if (gguf_parts(name) > 1) {
            splits[gguf_group(file.path)].push_back(name);
        }
    }
    if (!table) { return; }
    for (const auto& [group, parts] : splits) {
        const auto count = gguf_parts(parts.front());
        char last[32];
        std::snprintf(last, sizeof last, "-%05zu-of-%05zu.gguf", count, count);
        if (parts.size() + 1 != count ||
            std::any_of(parts.begin(), parts.end(),
                        [&](const std::string& part) { return part.ends_with(last); })) {
            continue;
        }
        RemoteFile part = *table;
        part.stored     = table->path;
        part.path       = group + last;
        files.push_back(std::move(part));
    }
}

std::vector<GgufModel> gguf_models(const std::vector<RemoteFile>& files, const std::string& repo) {
    std::vector<GgufModel> out;
    std::map<std::string, std::size_t> index; // group -> its place in out
    for (const auto& file : files) {
        const auto name = ascii_lower(file.path);
        if (!name.ends_with(".gguf") || gguf_auxiliary_file(name)) { continue; }
        const auto [it, fresh] = index.emplace(gguf_group(file.path), out.size());
        if (fresh) { out.push_back({.group = it->first, .label = gguf_quant_label(file.path)}); }
        out[it->second].bytes += file.size;
        out[it->second].files.push_back(file);
    }
    std::vector<GgufModel*> offered;
    for (auto& model : out) {
        if (model.files.size() >= gguf_parts(model.files.front().path)) {
            offered.push_back(&model);
        }
    }
    if (std::any_of(offered.begin(), offered.end(),
                    [](const GgufModel* m) { return !m->label.empty(); })) {
        std::erase_if(offered, [](const GgufModel* m) { return m->label.empty(); });
        // The parameters a model's bytes are at its label's width: the same for every quantization
        // of one model within a few times (a low width's tables and heads weigh more), some
        // hundredths of it for a LoRA. (A listing without sizes says nothing.)
        const auto parameters = [](const GgufModel& m) {
            return double(m.bytes) / std::max(quant_label_bits(m.label).value_or(8), 1);
        };
        std::vector<double> all;
        for (const auto* m : offered) { all.push_back(parameters(*m)); }
        std::sort(all.begin(), all.end());
        std::erase_if(offered,
                      [&](const GgufModel* m) { return parameters(*m) < all[all.size() / 2] / 8; });
        std::map<std::string, std::vector<std::string>> labels;
        for (const auto* m : offered) { labels[ascii_lower(m->label)].push_back(m->group); }
        std::erase_if(offered, [&](const GgufModel* m) {
            const auto& same = labels.at(ascii_lower(m->label));
            return same.size() > 1 && nearest_model(same, repo) != m->group;
        });
    }
    for (auto* model : offered) { model->offered = true; }
    return out;
}

std::string gguf_model_name(const std::string& path) {
    auto name = gguf_group(path);
    if (ascii_lower(name).ends_with(".gguf")) { name.resize(name.size() - 5); }
    return name;
}

std::string gguf_group_for_quant(const std::map<std::string, std::uint64_t>& groups,
                                 const std::string& quant, const std::string& repo,
                                 const std::set<std::string>& offered) {
    const auto available = [&] {
        std::string names;
        for (const auto& [group, _] : groups) { names += "\n  " + group; }
        return names;
    };
    // Those a start chooses among, where one of `names` is (an older version, a file cut short, the
    // MTP layers alone carry the label too); else all of them.
    const auto offered_of = [&](const std::vector<std::string>& names) {
        std::vector<std::string> out;
        std::copy_if(names.begin(), names.end(), std::back_inserter(out),
                     [&](const std::string& name) { return offered.contains(name); });
        return out.empty() ? names : out;
    };
    const auto want = ascii_lower(quant);
    // The whole name of a file, with its folder or without, is that file's alone: another's may end
    // the same.
    std::vector<std::string> named;
    for (const auto& [group, _] : groups) {
        const auto name = ascii_lower(gguf_model_name(group));
        if (name == want) { return group; }
        if (name.substr(name.find_last_of('/') + 1) == want) { named.push_back(group); }
    }
    if (!named.empty()) { return nearest_model(offered_of(named), repo); }
    if (const int width = quant_width_tag(quant); width > 0) {
        // A width ("4bit"): the largest GGUF model of that width, the most faithful of them.
        std::vector<std::string> wide;
        for (const auto& [group, _] : groups) {
            // A split model's stem names no file; a whole one's is its file name.
            const auto file = ascii_lower(group).ends_with(".gguf") ? group : group + ".gguf";
            if (quant_label_bits(gguf_quant_label(file)) == width) { wide.push_back(group); }
        }
        std::string chosen;
        std::uint64_t largest = 0;
        for (const auto& group : offered_of(wide)) {
            if (groups.at(group) > largest) {
                largest = groups.at(group);
                chosen  = group;
            }
        }
        if (chosen.empty()) {
            throw std::runtime_error(repo + ": --quant " + quant + " matches no " +
                                     std::to_string(width) + "-bit GGUF model; available:" +
                                     available());
        }
        return chosen;
    }
    std::vector<std::string> matches;
    for (const auto& [group, _] : groups) {
        if (ascii_lower(group).find(want) != std::string::npos) { matches.push_back(group); }
    }
    // "Q4_K" also matches "Q4_K_M" and "UD-Q4_K_XL"; an exact label wins, then a name that ends
    // with it. The label ends the file's own name (its last match): a split model's group starts
    // with its folder, which may name the label too ("UD-Q6_K/m-UD-Q6_K" beside
    // "UD-Q6_K_XL/m-UD-Q6_K_XL").
    if (matches.size() > 1) {
        std::vector<std::string> exact;
        for (const auto& group : matches) {
            if (ascii_lower(gguf_quant_label(group)) == want) { exact.push_back(group); }
        }
        for (const auto& group : exact.empty() ? matches : std::vector<std::string>{}) {
            const auto text = ascii_lower(group);
            const auto at   = text.rfind(want);
            const auto next = at + want.size();
            if (next == text.size() || text.compare(next, 5, ".gguf") == 0) { exact.push_back(group); }
        }
        matches = exact.empty() ? offered_of(matches)
                                : std::vector<std::string>{nearest_model(offered_of(exact), repo)};
    }
    if (matches.size() != 1) {
        throw std::runtime_error(repo + ": --quant " + quant + " matches " +
                                 std::to_string(matches.size()) + " GGUF models; available:" +
                                 available());
    }
    return matches.front();
}

std::vector<std::string> RepoQuant::paths() const {
    std::vector<std::string> out;
    for (const auto& file : files) { out.push_back(file.path); }
    return out;
}

std::vector<std::string> RepoQuant::digests() const {
    std::vector<std::string> out;
    for (const auto& file : files) { out.push_back(file.sha256); }
    return out;
}

RepoQuant listed_quant_for(const std::vector<RepoQuant>& quants, const std::string& quant,
                           const std::string& repo) {
    // Every file in the fetch's own group (gguf_group of its path, a folder's name with it): one
    // label's entry may hold several models (A-Q4_K_M, B-Q4_K_M), a split model without a label
    // be listed a part at a time.
    struct Member {
        const RepoQuant* entry;
        const RemoteFile* file;
    };
    std::map<std::string, std::uint64_t> groups;
    std::set<std::string> offered;
    std::map<std::string, std::vector<Member>> members;
    for (const auto& q : quants) {
        if (q.drafter || q.format != "gguf") { continue; }
        for (const auto& file : q.files) {
            const auto group = gguf_group(file.path);
            groups[group] += file.size;
            if (!q.by_name) { offered.insert(group); }
            members[group].push_back({&q, &file});
        }
    }
    const auto chosen    = gguf_group_for_quant(groups, quant, repo, offered);
    const auto& of      = members.at(chosen);
    const RepoQuant* one = of.front().entry;
    const bool whole     = std::all_of(of.begin(), of.end(), [&](const Member& m) {
                           return m.entry == one;
                       }) && of.size() == one->files.size();
    if (whole) { return *one; }
    // The group's files alone, named by the group, its folder with it (what the fetch matches
    // --quant against again when it reads the header: one name in two folders stays apart).
    RepoQuant out;
    out.quant  = gguf_model_name(chosen);
    out.format = "gguf";
    out.bits   = quant_label_bits(gguf_quant_label(out.quant + ".gguf")).value_or(0);
    out.bytes  = groups.at(chosen);
    for (const auto& m : of) { out.files.push_back(*m.file); }
    return out;
}

namespace {

// A relative symlink from snapshots/<commit>/<path> to blobs/<digest>.
void link_snapshot(const fs::path& repo_dir, const std::string& commit, const std::string& path,
                   const std::string& blob) {
    const auto link = repo_dir / "snapshots" / commit / path;
    fs::create_directories(link.parent_path());
    std::string up = "../..";
    for (const auto c : path) {
        if (c == '/') { up += "/.."; }
    }
    const auto target = fs::path(up) / "blobs" / blob;
    std::error_code error;
    if (!fs::is_symlink(link, error) && fs::exists(link, error)) { return; }
    // Made beside it and renamed over it: another process linking the same file at once
    // (two quantizations of one repository share its small files) removed and recreated it
    // between the two calls here ("cannot create symlink: File exists"). The staged name is
    // random as well: processes in containers sharing a cache often have the same pid.
    const fs::path staged = link.string() + ".link-" + std::to_string(sys::pid()) + "-" +
                            std::to_string(std::random_device{}());
    try {
#ifdef _WIN32
        // Symbolic links need Developer Mode or administrator rights on Windows: a hard link to
        // the blob reads the same (huggingface_hub copies there instead).
        fs::create_symlink(target, staged, error);
        if (error) { fs::create_hard_link((link.parent_path() / target).lexically_normal(), staged); }
#else
        fs::create_symlink(target, staged);
#endif
        rename_settled(staged, link);
    } catch (...) {
        fs::remove(staged, error);
        throw;
    }
}

// The lock a download takes: huggingface_hub's for a blob of its cache layout
// (<root>/<repo folder>/blobs/<etag> -> <root>/.locks/<repo folder>/<etag>.lock), so ninferno and
// a Python downloader (huggingface_hub, vLLM, transformers) sharing one cache take turns too;
// both flock the file. Any other target is locked beside itself.
fs::path download_lock_path(const fs::path& target) {
    const fs::path blobs = target.parent_path();
    if (blobs.filename() == "blobs" && blobs.parent_path().has_parent_path()) {
        const fs::path repo = blobs.parent_path();
        return repo.parent_path() / ".locks" / repo.filename() /
               (target.filename().string() + ".lock");
    }
    return target.string() + ".lock";
}

} // namespace

bool include_selects(const FetchOptions& options, const std::string& path) {
    return options.include.empty() ||
           std::any_of(options.include.begin(), options.include.end(),
                       [&](const std::string& pattern) { return glob(pattern, path); });
}

FetchedFile download_file(const DownloadRequest& request, const FetchOptions& options) {
    // Two processes fetching one file into a shared cache (two quantizations of a repository
    // share its small files; ninferno-ui beside the CLI) take turns on a lock beside it, as
    // huggingface_hub does: without it the second renamed or removed the first one's .incomplete
    // under it ("cannot get file size: No such file or directory [...incomplete]"). The second
    // then finds the file done. A file system without flock fetches unlocked, as before.
    fs::create_directories(request.target.parent_path());
    const fs::path lock_path = download_lock_path(request.target);
    std::error_code lock_dir_error;
    fs::create_directories(lock_path.parent_path(), lock_dir_error);
    const int lock = sys::open(lock_path, O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (lock >= 0 && sys::lock(lock, false) != 0 && errno == EWOULDBLOCK) {
        const std::string name =
            request.label.empty() ? request.target.filename().string() : request.label;
        log_line(options, "  " + name + ": another process is fetching it; waiting");
        while (sys::lock(lock, true) != 0 && errno == EINTR) {}
    }
    struct Unlock {
        int fd;
        ~Unlock() {
            if (fd >= 0) { sys::close(fd); } // closing releases the lock
        }
    } unlock{lock};
    std::error_code error;
    if (fs::exists(request.target, error) &&
        (request.size == 0 || fs::file_size(request.target, error) == request.size)) {
        return {request.label.empty() ? request.target.filename().string() : request.label,
                fs::file_size(request.target, error), 0.0, 0, true, false};
    }
    Transfer transfer(request, options);
    return transfer.run();
}

std::optional<int> rate_limit_reset_seconds(const std::map<std::string, std::string>& headers) {
    const auto seconds = [](std::string_view text) -> std::optional<int> {
        int value       = 0;
        const auto end  = text.data() + text.size();
        const auto read = std::from_chars(text.data(), end, value);
        if (read.ec != std::errc() || read.ptr == text.data() || value < 0) { return std::nullopt; }
        return value;
    };
    // A parameter of one RateLimit item ("api";r=0;t=89): its value, nullopt when absent.
    const auto parameter = [&](std::string_view item, std::string_view name) {
        const std::string key = ";" + std::string(name) + "=";
        const auto at         = item.find(key);
        return at == std::string_view::npos ? std::nullopt : seconds(item.substr(at + key.size()));
    };
    std::optional<int> out;
    if (const auto it = headers.find("ratelimit"); it != headers.end()) {
        // Only an exhausted quota (r=0) is what refused: another, with requests left, resets on
        // its own schedule.
        std::string_view rest = it->second;
        while (!rest.empty()) {
            const auto comma = rest.find(',');
            const auto item  = rest.substr(0, comma);
            if (parameter(item, "r") == 0) {
                if (const auto t = parameter(item, "t")) { out = std::max(out.value_or(0), *t); }
            }
            rest = comma == std::string_view::npos ? std::string_view() : rest.substr(comma + 1);
        }
    }
    if (const auto it = headers.find("retry-after"); !out && it != headers.end()) {
        out = seconds(it->second);
    }
    return out;
}

std::optional<bool> gguf_carries_mtp(const std::string& spec, const FetchOptions& options,
                                     bool with_sidecar) {
    for (const std::uint64_t bytes : {1ULL << 20, 8ULL << 20}) {
        try {
            const auto head   = fetch_gguf_head(spec, options, bytes);
            const auto prefix = parse_gguf_metadata_prefix(
                reinterpret_cast<const std::byte*>(head.bytes.data()), head.bytes.size(), head.path);
            if (const auto carries = gguf_metadata_carries_mtp(prefix)) {
                // Mistral 5 Nano's MTP block is not read from a GGUF yet: its sidecar (3.5 GB)
                // completes nothing. Drop this with the mapping of that block (#1608).
                const bool completes =
                    prefix.metadata.value("general.architecture", std::string()) != "nemochonk";
                if (!*carries && !completes && !with_sidecar) { return std::nullopt; }
                // A file without the block that the repository's MTP sidecar completes (#1588).
                return *carries || (with_sidecar && completes && !head.mtp_sidecar.empty());
            }
            if (head.bytes.size() >= head.size) { return std::nullopt; } // the whole file read
        } catch (const std::exception&) { return std::nullopt; }
    }
    return std::nullopt;
}

std::map<std::string, std::optional<bool>>
gguf_quants_carry_mtp(const std::string& spec, const FetchOptions& options,
                      const std::vector<std::string>& quants) {
    constexpr std::size_t kAtOnce = 8; // range reads of one hub at a time
    std::map<std::string, std::optional<bool>> out;
    std::mutex out_mutex;
    std::atomic<std::size_t> next{0};
    std::vector<std::thread> threads;
    for (std::size_t t = 0; t < std::min(kAtOnce, quants.size()); ++t) {
        threads.emplace_back([&] {
            for (std::size_t i = next++; i < quants.size(); i = next++) {
                FetchOptions one = options;
                one.quant        = quants[i];
                const auto carries = gguf_carries_mtp(spec, one); // nullopt where it fails
                std::lock_guard lock(out_mutex);
                out[quants[i]] = carries;
            }
        });
    }
    for (auto& thread : threads) { thread.join(); }
    return out;
}

std::optional<std::string> gguf_base_repository(const fs::path& gguf) {
    const int fd = sys::open(gguf, O_RDONLY | O_CLOEXEC);
    if (fd < 0) { return std::nullopt; }
    const auto size = static_cast<std::size_t>(std::max<std::int64_t>(sys::file_size(fd), 0));
    void* base      = size ? sys::map(fd, size, sys::Map::ReadPrivate) : nullptr;
    sys::close(fd);
    if (base == nullptr) { return std::nullopt; }
    std::optional<std::string> out;
    try {
        out = gguf_metadata_base_repository(
            parse_gguf(static_cast<const std::byte*>(base), size, gguf.string()).metadata);
    } catch (const std::exception&) {}
    sys::unmap(base, size);
    return out;
}

namespace {

// "org/name[@revision]": the repository and the revision (the options' when the spec names none).
} // namespace

std::pair<std::string, std::string> split_spec(const std::string& spec,
                                               const FetchOptions& options) {
    auto repo     = spec;
    auto revision = options.revision;
    if (const auto at = spec.find('@'); at != std::string::npos) {
        repo     = spec.substr(0, at);
        revision = spec.substr(at + 1);
    }
    if (std::count(repo.begin(), repo.end(), '/') != 1) {
        throw std::runtime_error("expected org/name[@revision] or a URL, got '" + spec + "'");
    }
    return {repo, revision};
}

namespace {

// The options' hub; an empty `revision` becomes the hub's default branch.
std::unique_ptr<Hub> make_hub(const FetchOptions& options, std::string& revision) {
    if (is_hugging_face_hub(options.hub)) {
        auto endpoint = options.endpoint.empty() ? sys::env("HF_ENDPOINT") : options.endpoint;
        if (revision.empty()) { revision = "main"; }
        const fs::path root = options.cache.empty() ? default_hub_cache() : options.cache;
        return std::make_unique<HuggingFace>(endpoint.empty() ? "https://huggingface.co" : endpoint,
                                             revision_cache_dir(root), options.log);
    }
    if (is_modelscope_hub(options.hub)) {
        auto endpoint =
            options.endpoint.empty() ? sys::env("MODELSCOPE_ENDPOINT") : options.endpoint;
        if (revision.empty()) { revision = "master"; }
        return std::make_unique<ModelScope>(endpoint.empty() ? "https://modelscope.cn" : endpoint);
    }
    throw std::runtime_error("unknown hub '" + options.hub + "' (huggingface or modelscope)");
}

// Offline: the commit a snapshot of this revision already resolved to (a commit id names its
// snapshot directly). Throws, with why the listing failed, when the cache holds none.
std::string cached_commit(const fs::path& repo_dir, const std::string& repo,
                          const std::string& revision, const fs::path& root,
                          const std::exception& error) {
    const auto ref = repo_dir / "refs" / revision;
    std::string commit;
    if (fs::exists(ref)) {
        std::ifstream stream(ref);
        stream >> commit;
    } else if (revision.size() == 40 && fs::is_directory(repo_dir / "snapshots" / revision)) {
        commit = revision;
    } else {
        throw_as(error, std::string(error.what()) + "; and " + repo + "@" + revision +
                            " has no snapshot in the cache " + root.string());
    }
    // A ref (a branch, a tag) may have moved since it was cached: its snapshot is served only when
    // the user asked for the cache ($HF_HUB_OFFLINE), never because the hub could not be reached
    // (the same command would serve another model by the state of the network). A commit is its
    // own snapshot.
    if (!hub_offline() && revision != commit) {
        throw_as(error, std::string(error.what()) + "; " + repo + "@" + revision +
                            " was cached at " + commit +
                            ", which the ref may have left: set HF_HUB_OFFLINE=1 to serve "
                            "that snapshot, or name the commit (" +
                            repo + "@" + commit + ")");
    }
    return commit;
}

// The GGUF file of `files` to convert: the first part of a split model; none: `snapshot`.
fs::path model_of(const fs::path& snapshot, const std::vector<RemoteFile>& files) {
    // The model's own file before the files fetched with it (an MTP sidecar, #1588: "MTP/mtp-..."
    // sorts before "Qwen3.8-..." and "UD-IQ3_XXS/..."); an auxiliary file only where it is the one
    // asked for (a --quant naming a sidecar).
    fs::path model = snapshot;
    bool auxiliary = true;
    for (const auto& file : files) {
        if (!ascii_lower(file.path).ends_with(".gguf")) { continue; }
        const auto candidate = snapshot / file.path;
        const bool aux       = gguf_auxiliary_file(file.path);
        if (model == snapshot || (auxiliary && !aux) || (aux == auxiliary && candidate < model)) {
            model     = candidate;
            auxiliary = aux;
        }
    }
    return model;
}

// What a cached snapshot holds for `options`, chosen from its complete files as a listing's are:
// --quant selects offline as it does online, and a snapshot without the file it names is refused,
// as `cause` (the listing's failure, when there was one) was.
fs::path cached_model(const fs::path& snapshot, const FetchOptions& options,
                      const std::string& repo, const std::exception* cause = nullptr) {
    Listing listing;
    for (const auto& entry : fs::recursive_directory_iterator(snapshot)) {
        // By the link's own name (fs::relative would resolve it into blobs/), with its size, which
        // tells a model from what lies beside it (gguf_models).
        if (entry.is_regular_file()) { // a link to a blob not yet downloaded is not
            listing.files.push_back(
                RemoteFile{.path = entry.path().lexically_relative(snapshot).generic_string(),
                           .size = entry.file_size()});
        }
    }
    try {
        return model_of(snapshot, choose_files(listing, options, repo));
    } catch (const std::exception& error) {
        // Without a selector, what the snapshot holds (small files the caller reads, or weights
        // not yet downloaded: the caller says so).
        if (options.quant.empty() || !options.include.empty()) { return snapshot; }
        const bool unreachable = dynamic_cast<const HubTransportError*>(cause) != nullptr;
        const std::string text =
            std::string(unreachable ? "the hub is unreachable" : "the hub's listing failed") +
            " and the cached snapshot " + snapshot.string() + " has no model for " + options.quant +
            ": " + error.what();
        if (unreachable) { throw HubTransportError(text); }
        throw std::runtime_error(text);
    }
}

// A revision pinned to a commit resolves to that commit. Hugging Face only: its listing names the
// commit the revision resolved to; a ModelScope listing's is the last file's own revision.
void check_pinned(const FetchOptions& options, const std::string& repo,
                  const std::string& revision, const Listing& listing) {
    if (!is_hugging_face_hub(options.hub)) { return; }
    if (names_commit(revision) && ascii_lower(listing.commit) != ascii_lower(revision)) {
        throw std::runtime_error(repo + "@" + revision +
                                 ": the hub resolved the pinned commit to " + listing.commit);
    }
}

// The first `bytes` of `url` by an HTTP range request (from `begin`). `headers` (credentials) go
// to `url` only, never to where it redirects (a CDN); a server that ignores the range (a 200) is
// read from its start, its first `begin` bytes dropped, and cut off at `bytes`; a 206 whose range
// does not start at `begin` is refused.
// `total`: the whole file's bytes as the answer gives them (Content-Range, or the Content-Length
// of a 200), 0 when it does not; a file shorter than `bytes` is returned whole.
// `enough`: asked of the bytes so far as they arrive; the read ends where it says so.
// A read that the transport ended is asked again, on a connection of its own: a hub's CDN closes
// one on which many reads were stopped early, and with it the next that was sent there.
std::string range_prefix(const std::string& url, const std::vector<std::string>& headers,
                         std::uint64_t bytes, std::uint64_t& total, std::uint64_t begin = 0,
                         const std::function<bool(const std::string&)>& enough = {}) {
    struct Sink {
        std::string data;
        std::uint64_t limit = 0;
        CURL* handle        = nullptr;
        bool started        = false;
        std::uint64_t skip  = 0; // a 200's leading bytes before `begin`
        std::uint64_t begin = 0;
        const std::function<bool(const std::string&)>* enough = nullptr;
        bool stopped                                          = false; // by `enough`
    };

    int attempt    = 0;
    const auto get = [&](const std::string& from, const std::vector<std::string>& lines,
                         bool follow, Response& response) {
        Easy easy(attempt == 0);
        Sink sink{.limit = bytes, .handle = easy.handle, .begin = begin, .enough = &enough};
        for (const auto& line : lines) { easy.header(line); }
        easy.header("Range: bytes=" + std::to_string(begin) + "-" +
                    std::to_string(begin + bytes - 1));
        curl_easy_setopt(easy.handle, CURLOPT_URL, from.c_str());
        curl_easy_setopt(easy.handle, CURLOPT_HTTPHEADER, easy.headers);
        curl_easy_setopt(easy.handle, CURLOPT_HEADERFUNCTION, header_callback);
        curl_easy_setopt(easy.handle, CURLOPT_HEADERDATA, &response);
        const auto write = +[](char* data, std::size_t size, std::size_t count,
                               void* user) -> std::size_t {
            auto& into = *static_cast<Sink*>(user);
            if (!into.started) {
                into.started = true;
                long status  = 0;
                curl_easy_getinfo(into.handle, CURLINFO_RESPONSE_CODE, &status);
                if (status == 200) { into.skip = into.begin; }
            }
            std::size_t offered = size * count;
            const auto dropped  = std::min<std::uint64_t>(into.skip, offered);
            into.skip -= dropped;
            data += dropped;
            offered -= dropped;
            const auto taken = std::min<std::uint64_t>(into.limit - into.data.size(), offered);
            into.data.append(data, taken);
            into.stopped = taken != 0 && *into.enough && (*into.enough)(into.data);
            // Enough, or more than was asked for: stop the transfer. (One that ends by itself
            // leaves its connection for the next.)
            return taken == offered && !into.stopped ? size * count : 0;
        };
        curl_easy_setopt(easy.handle, CURLOPT_WRITEFUNCTION, write);
        curl_easy_setopt(easy.handle, CURLOPT_WRITEDATA, &sink);
        curl_easy_setopt(easy.handle, CURLOPT_FOLLOWLOCATION, follow ? 1L : 0L);
        curl_easy_setopt(easy.handle, CURLOPT_TIMEOUT, 300L);
        response.code = curl_easy_perform(easy.handle);
        curl_easy_getinfo(easy.handle, CURLINFO_RESPONSE_CODE, &response.status);
        char* location = nullptr;
        curl_easy_getinfo(easy.handle, CURLINFO_REDIRECT_URL, &location);
        if (location) { response.redirect = location; }
        return sink;
    };
    Response response;
    const auto ask = [&] {
        response  = Response{};
        auto sink = get(url, headers, false, response);
        if (response.status / 100 == 3 && !response.redirect.empty()) {
            const auto location = response.redirect;
            response            = Response{};
            sink                = get(location, {}, true, response);
        }
        return sink;
    };
    auto sink = ask();
    while (!sink.stopped && attempt < 4 && transient(response)) {
        const auto reset =
            response.status == 429 ? rate_limit_reset_seconds(response.headers) : std::nullopt;
        // A rate limit that lasts is the caller's to say: a plan reads many headers, and does
        // without one.
        if (reset && *reset > 5) { break; }
        std::this_thread::sleep_for(reset ? std::chrono::milliseconds(1000 * (*reset + 1))
                                          : std::chrono::milliseconds(200 << attempt));
        ++attempt;
        sink = ask();
    }
    total = 0;
    const auto header = [&](const char* name) {
        const auto it = response.headers.find(name);
        return it == response.headers.end() ? std::string() : it->second;
    };
    const auto number = [](const std::string& text) -> std::uint64_t {
        std::uint64_t value = 0;
        const auto* end     = text.data() + text.size();
        return std::from_chars(text.data(), end, value).ec == std::errc() ? value : 0;
    };
    if (const auto range = header("content-range"); range.find('/') != std::string::npos) {
        total = number(range.substr(range.find('/') + 1));
        // "bytes <first>-<last>/<total>": a slice from elsewhere than asked is not the window.
        const auto first = range.find_first_of("0123456789");
        if (response.status == 206 &&
            (first == std::string::npos || number(range.substr(first, range.find('-', first) - first)) != begin)) {
            throw_hub_error("reading bytes from " + std::to_string(begin) + " of " + url, response,
                            "the answer's range starts elsewhere");
        }
    } else if (response.status == 200) {
        total = number(header("content-length"));
    }
    // Enough bytes, or the whole of a shorter file.
    const bool full = sink.stopped || sink.data.size() >= bytes ||
                      (total != 0 && sink.data.size() + begin == total);
    if ((response.code != CURLE_OK && !(full && response.code == CURLE_WRITE_ERROR)) ||
        (response.status != 200 && response.status != 206) || !full) {
        throw_hub_error("reading the first " + std::to_string(bytes) + " bytes of " + url, response,
                        full ? "" : "short response");
    }
    return sink.data;
}

} // namespace

std::optional<fs::path> snapshot_model(const fs::path& snapshot, const FetchOptions& options,
                                       const std::string& repo) {
    try {
        return cached_model(snapshot, options, repo);
    } catch (const std::exception&) { return std::nullopt; }
}

std::string snapshot_quant_label(const fs::path& snapshot, const FetchOptions& options,
                                 const std::string& repo) {
    std::error_code ec;
    Listing listing;
    for (const auto& entry : fs::recursive_directory_iterator(snapshot, ec)) {
        if (entry.is_regular_file(ec)) {
            listing.files.push_back(
                RemoteFile{.path = entry.path().lexically_relative(snapshot).generic_string(),
                           .size = entry.file_size(ec)});
        }
    }
    try {
        for (const auto& file : choose_files(listing, options, repo)) {
            if (ascii_lower(file.path).ends_with(".gguf")) {
                return gguf_quant_label(fs::path(file.path).filename().string());
            }
        }
    } catch (const std::exception&) {}
    return {};
}

bool snapshot_holds_model(const fs::path& snapshot, const FetchOptions& options,
                          const std::string& repo, bool projector) {
    std::error_code ec;
    if (!fs::is_directory(snapshot, ec)) { return false; }
    Listing listing;
    for (const auto& entry : fs::recursive_directory_iterator(snapshot, ec)) {
        // A link to a blob not yet downloaded is no regular file. Its size: a width selector
        // (--quant 4bit) picks the largest candidate of that width.
        if (entry.is_regular_file(ec)) {
            listing.files.push_back(
                RemoteFile{.path = entry.path().lexically_relative(snapshot).generic_string(),
                           .size = entry.file_size(ec)});
        }
    }
    std::vector<RemoteFile> chosen;
    try {
        chosen = choose_files(listing, options, repo);
    } catch (const std::exception&) {
        return false; // no model there for options.quant
    }
    // Every part of a split GGUF or of safetensors shards ("x-00001-of-00003.gguf",
    // "model-00001-of-00002.safetensors", with or without an index): a download stopped after one
    // part leaves the others unlinked, and the listing above sees only what is there.
    const auto all_parts = [&](const std::string& path) {
        static const std::regex split(R"((.*)-\d{5}-of-(\d{5})\.(gguf|safetensors))",
                                      std::regex::icase);
        std::smatch match;
        if (!std::regex_match(path, match, split)) { return true; }
        const int parts = std::stoi(match[2].str());
        for (int part = 1; part <= parts; ++part) {
            char suffix[32];
            std::snprintf(suffix, sizeof suffix, "-%05d-of-%05d.", part, parts);
            if (!fs::is_regular_file(snapshot / (match[1].str() + suffix + match[3].str()), ec)) {
                return false;
            }
        }
        return true;
    };
    bool weights = false, gguf = false;
    for (const auto& file : chosen) {
        const auto name = ascii_lower(file.path);
        if (name.ends_with(".gguf") || name.ends_with(".safetensors")) { weights = true; }
        gguf = gguf || name.ends_with(".gguf");
        if (!all_parts(file.path)) { return false; }
        // Every shard a safetensors index names.
        if (name.ends_with("model.safetensors.index.json")) {
            try {
                std::ifstream in(snapshot / file.path);
                const auto index = Json::parse(in);
                for (const auto& [tensor, shard] : index.at("weight_map").items()) {
                    if (!fs::is_regular_file(snapshot / shard.get<std::string>(), ec)) { return false; }
                }
            } catch (const std::exception&) {
                return false;
            }
        }
    }
    // A GGUF model asked with its Vision projector (--vision): the projector here too, whole.
    if (weights && gguf && projector) {
        const bool here = std::any_of(listing.files.begin(), listing.files.end(), [&](const auto& f) {
            const auto file = ascii_lower(fs::path(f.path).filename().string());
            return file.starts_with("mmproj") && file.ends_with(".gguf") && all_parts(f.path);
        });
        if (!here) { return false; }
    }
    // A checkpoint asked with its Vision encoder: one that has it (its vision_config).
    if (weights && !gguf && projector && !checkpoint_has_vision(snapshot)) { return false; }
    return weights;
}

std::optional<std::string> current_commit(const std::string& spec, const FetchOptions& options,
                                          bool fresh) {
    if (hub_offline()) { return std::nullopt; }
    auto [repo, revision] = split_spec(spec, options);
    const auto hub        = make_hub(options, revision);
    return hub->list(repo, revision, fresh).commit;
}

namespace {

// The MTP sidecars a repository publishes in MTP/ or at its root (unsloth's
// mtp-<model>-<quant>.gguf: Qwen3.8-27B's MTP/, Qwen3.8-Flash-Next's root; #1588).
std::vector<const RemoteFile*> mtp_sidecars(const Listing& listing) {
    std::vector<const RemoteFile*> out;
    for (const auto& file : listing.files) {
        auto path = ascii_lower(file.path);
        if (path.starts_with("mtp/")) { path = path.substr(4); }
        if (path.starts_with("mtp-") && path.ends_with(".gguf") &&
            path.find('/') == std::string::npos) {
            out.push_back(&file);
        }
    }
    return out;
}

// The one a model without its MTP block fetches: the Q8_0 one where there is one (llama.cpp's
// own MTP export), else the smallest.
const RemoteFile* mtp_sidecar_to_fetch(const Listing& listing) {
    const auto all = mtp_sidecars(listing);
    if (all.empty()) { return nullptr; }
    for (const auto* file : all) {
        if (ascii_lower(file->path).ends_with("-q8_0.gguf")) { return file; }
    }
    return *std::min_element(all.begin(), all.end(),
                             [](const auto* a, const auto* b) { return a->size < b->size; });
}

} // namespace

FetchResult fetch_model(const std::string& spec, const FetchOptions& options) {
    const auto root = options.cache.empty() ? default_hub_cache() : options.cache;
    FetchResult out;
    if (spec.starts_with("http://") || spec.starts_with("https://")) {
        // One file by URL: cached under urls/<sha256 of the URL>/<file name>.
        auto name = spec.substr(spec.rfind('/') + 1);
        name      = name.substr(0, name.find('?'));
        const auto dir    = root / "urls" / ninferno::sha256_hex(spec).substr(0, 16);
        const auto target = dir / name;
        out.repo          = spec;
        out.snapshot      = dir;
        out.model         = target;
        if (fs::exists(target)) {
            out.files.push_back({name, fs::file_size(target), 0.0, 0, true, false});
            return out;
        }
        const auto head = request(spec, {}, true, true);
        if (head.code != CURLE_OK || head.status >= 400) {
            throw_hub_error("resolving " + spec, head, "");
        }
        DownloadRequest file;
        file.url    = head.effective.empty() ? spec : head.effective;
        file.target = target;
        if (const auto it = head.headers.find("content-length"); it != head.headers.end()) {
            file.size = std::stoull(it->second);
        }
        log_line(options, "fetching " + name + " (" + human(static_cast<double>(file.size)) + ")");
        out.files.push_back(download_file(file, options));
        return out;
    }
    auto [repo, revision] = split_spec(spec, options);
    const auto hub        = make_hub(options, revision);
    const auto repo_dir   = hub->cache_dir(root, repo);
    Listing listing;
    try {
        if (options.cache_only) { throw std::runtime_error("downloads are off"); }
        if (hub_offline()) { throw std::runtime_error("HF_HUB_OFFLINE is set"); }
        listing = hub->list(repo, revision);
    } catch (const std::exception& error) {
        const auto commit = cached_commit(repo_dir, repo, revision, root, error);
        log_line(options, std::string("listing failed (") + error.what() +
                              "); using the cached snapshot " + commit);
        out.repo     = repo;
        out.commit   = commit;
        out.offline           = true;
        out.offline_transport = dynamic_cast<const HubTransportError*>(&error) != nullptr;
        out.snapshot          = repo_dir / "snapshots" / commit;
        out.model             = cached_model(out.snapshot, options, repo, &error);
        return out;
    }
    check_pinned(options, repo, revision, listing);
    auto files = choose_files(listing, options, repo);
    // A GGUF model whose file dropped its MTP block takes the repository's sidecar beside it
    // (#1588): read from the model's header before the download.
    const bool gguf_model = std::any_of(files.begin(), files.end(), [](const RemoteFile& f) {
        const auto name = fs::path(f.path).filename().string();
        return ascii_lower(name).ends_with(".gguf") && !gguf_auxiliary_file(name);
    });
    if (const auto* sidecar = mtp_sidecar_to_fetch(listing);
        sidecar != nullptr && gguf_model &&
        std::none_of(files.begin(), files.end(),
                     [&](const RemoteFile& f) { return f.path == sidecar->path; })) {
        FetchOptions quiet = options;
        quiet.log          = nullptr;
        if (gguf_carries_mtp(repo + "@" + listing.commit, quiet, false) ==
            std::optional<bool>(false)) {
            log_line(options,
                     "  the model's file holds no MTP block: with its sidecar " + sidecar->path);
            files.push_back(*sidecar);
        }
    }
    out.repo         = repo;
    out.commit       = listing.commit;
    out.snapshot     = repo_dir / "snapshots" / listing.commit;
    std::uint64_t total = 0;
    for (const auto& file : files) { total += file.size; }
    log_line(options, "fetching " + repo + "@" + listing.commit.substr(0, 12) + ": " +
                          std::to_string(files.size()) + " file(s), " +
                          human(static_cast<double>(total)));
    if (options.before_download) {
        FetchPlan plan{.repo = repo, .commit = listing.commit, .root = root, .total_bytes = total};
        const auto there = [&](const fs::path& path, const RemoteFile& file) {
            return fs::exists(path) && (!file.size || fs::file_size(path) == file.size);
        };
        for (const auto& file : files) {
            plan.files.push_back(file.path);
            // Its content may be there under another name (a table several builds share).
            if (!there(out.snapshot / file.path, file) &&
                (file.sha256.empty() || !there(repo_dir / "blobs" / file.sha256, file))) {
                plan.missing_bytes += file.size;
            }
        }
        options.before_download(plan);
    }
    for (const auto& file : files) {
        const auto link = out.snapshot / file.path;
        if (fs::exists(link) && (!file.size || fs::file_size(link) == file.size)) {
            out.files.push_back({file.path, fs::file_size(link), 0.0, 0, true, false});
            continue;
        }
        auto resolved = hub->resolve(repo, listing.commit, file);
        const auto blob =
            !resolved.sha256.empty() ? resolved.sha256
            : !resolved.git_sha1.empty()
                ? resolved.git_sha1
                : file.path.substr(file.path.rfind('/') + 1) + "." + listing.commit;
        const auto blob_path = repo_dir / "blobs" / blob;
        FetchedFile fetched;
        if (fs::exists(blob_path) && (!resolved.size || fs::file_size(blob_path) == resolved.size)) {
            fetched = {file.path, fs::file_size(blob_path), 0.0, 0, true, false};
        } else {
            log_line(options, "  " + file.path + " (" + human(static_cast<double>(resolved.size)) +
                                  ")");
            DownloadRequest download;
            download.label    = file.path;
            download.url      = resolved.url;
            download.target   = blob_path;
            download.size     = resolved.size;
            download.sha256   = resolved.sha256;
            download.git_sha1 = resolved.sha256.empty() ? resolved.git_sha1 : std::string();
            if (resolved.authorized) { download.headers = hub->credentials(); }
            auto* hub_ptr    = hub.get();
            download.refresh = [hub_ptr, repo, commit = listing.commit, file] {
                return hub_ptr->resolve(repo, commit, file).url;
            };
            fetched      = download_file(download, options);
            fetched.path = file.path;
            // fetched.cached: another process fetched it while this one waited on its lock.
            if (!fetched.cached) {
                log_line(options, "  " + file.path + ": " +
                                      human(static_cast<double>(fetched.bytes)) + " in " +
                                      std::to_string(fetched.seconds).substr(0, 5) + " s (" +
                                      human(static_cast<double>(fetched.bytes) /
                                            std::max(fetched.seconds, 1e-6)) +
                                      "/s, " + std::to_string(fetched.streams) + " stream(s)" +
                                      (fetched.verified ? ", verified" : "") + ")");
            }
        }
        link_snapshot(repo_dir, listing.commit, file.path, blob);
        out.files.push_back(fetched);
    }
    if (revision != listing.commit) {
        fs::create_directories(repo_dir / "refs");
        std::ofstream(repo_dir / "refs" / revision) << listing.commit;
    }
    out.model = model_of(out.snapshot, files);
    if (gguf_model) {
        const auto group  = gguf_group(out.model.lexically_relative(out.snapshot).generic_string());
        const auto models = gguf_models(listing.files, repo);
        const auto of     = std::find_if(models.begin(), models.end(),
                                         [&](const GgufModel& m) { return m.group == group; });
        out.by_name       = of != models.end() && !of->offered;
    }
    return out;
}

namespace {

// The headers kept of a listing's commit; null where it names none (a hub that gives branches
// only): nothing is kept of files that may change.
std::shared_ptr<GgufHeaders> kept_headers(const Hub& hub, const fs::path& root,
                                          const std::string& repo, const std::string& commit) {
    return names_commit(commit) ? GgufHeaders::of(hub.cache_dir(root, repo) / "ninferno" / commit)
                                : nullptr;
}

// The GGUF model `options` choose from a listing, as conversion opens it: `part` of its split, and
// how many it has. Throws `none()` where they choose none.
struct ChosenGguf {
    RemoteFile file;
    std::size_t parts = 1;
};

ChosenGguf chosen_gguf(const Listing& listing, const FetchOptions& options, const std::string& repo,
                       std::size_t part, const std::function<std::runtime_error()>& none) {
    auto files = choose_files(listing, options, repo);
    std::erase_if(files,
                  [](const RemoteFile& f) { return !ascii_lower(f.path).ends_with(".gguf"); });
    if (files.empty()) { throw none(); }
    std::sort(files.begin(), files.end(),
              [](const auto& a, const auto& b) { return a.path < b.path; });
    // The model conversion opens: the first file's, with the other parts of its split. Other
    // GGUFs the --include globs matched (another quantization, a drafter) are not its parts.
    const std::string model = gguf_group(files.front().path);
    std::erase_if(files, [&](const RemoteFile& f) { return gguf_group(f.path) != model; });
    if (part >= files.size()) {
        throw std::out_of_range(repo + ": GGUF part " + std::to_string(part + 1) + " of " +
                                std::to_string(files.size()));
    }
    return {files[part], files.size()};
}

// The first `bytes` of the hub's file `file`, or its header where that ends before them, and the
// file's size into `size`. What the commit's headers keep is not read again: a header read before,
// a read that ended inside one (it goes on from there) and, beside another file's, the arrays the
// two share (header_by_ends). `header_alone`: a file that has no header is not read on.
std::string read_gguf_start(Hub& hub, const std::string& repo, const std::string& commit,
                            const RemoteFile& file, std::uint64_t bytes, bool header_alone,
                            GgufHeaders* kept, std::uint64_t& size) {
    size             = file.size;
    const auto first = [&](const std::string& of) {
        return of.substr(0, static_cast<std::size_t>(bytes));
    };
    std::string out;
    const auto known = [&]() -> std::optional<std::string> {
        if (auto start = kept->find(file.path, file.size, 0, bytes)) { return start; }
        out = kept->start_of(file.path);
        if (size != 0 && out.size() >= bytes) { return first(out); }
        return std::nullopt;
    };
    if (kept != nullptr) {
        if (auto start = known()) { return std::move(*start); }
    }
    std::unique_lock<std::mutex> alone;
    if (kept != nullptr && header_alone && !kept->reference().whole) {
        alone = kept->alone();
        // The reader it waited for may have read this very file.
        if (auto start = known()) { return std::move(*start); }
        if (kept->reference().whole) { alone.unlock(); }
    }
    const Resolved resolved = hub.resolve(repo, commit, file);
    const auto credentials  = resolved.authorized ? hub.credentials() : std::vector<std::string>{};
    if (resolved.size != 0) { size = resolved.size; }
    GgufHeaderScan scan;
    bool refused    = false; // no header: the parser says why
    const auto walk = [&](const std::string& here, std::size_t offset) {
        try {
            // (A read asked again starts from its first byte.)
            return !refused && offset + here.size() >= scan.next() && scan.reach(here, offset);
        } catch (const std::runtime_error&) {
            refused = true;
            return header_alone;
        }
    };
    const auto read = [&](std::uint64_t begin, std::uint64_t asked) {
        const auto want = size == 0 ? asked : std::min(asked, size - std::min(size, begin));
        if (want == 0) { return std::string(); }
        std::uint64_t total = 0;
        auto got            = range_prefix(
            resolved.url, credentials, want, total, begin,
            [&](const std::string& here) { return begin == out.size() && walk(here, begin); });
        // A listing without sizes: the answer says how large the file is.
        if (size == 0) { size = total; }
        return got;
    };
    // The read goes on from the first byte not walked.
    const auto trim = [&] {
        if (!refused && !scan.whole()) { out.resize(scan.next()); }
    };
    if (!out.empty()) {
        walk(out, 0);
    } else if (const auto other = kept != nullptr ? kept->reference() : GgufHeaders::Reference{};
               other.whole && bytes >= other.whole->size()) {
        // As far as the arrays; some of it is names, which differ in length.
        out = read(0, other.front + (std::size_t{8} << 10));
        if (const auto ends = scan.whole() || refused || size == 0
                                  ? std::nullopt
                                  : header_by_ends(*other.whole, out, size, read)) {
            kept->keep(file.path, size, *ends);
            if (auto start = kept->find(file.path, size, 0, bytes)) { return std::move(*start); }
        }
    }
    if (!scan.whole() && !(refused && header_alone)) {
        trim();
        if (out.size() < bytes) { out += read(out.size(), bytes - out.size()); }
    }
    if (scan.whole()) {
        out.resize(std::min(out.size(), scan.end()));
        if (kept != nullptr && size != 0) { kept->keep(file.path, size, out); }
    } else if (!refused && kept != nullptr) {
        kept->keep_start(file.path, out);
    }
    return first(out);
}

// fetch_gguf_head; `header_alone`: read_gguf_start's.
GgufHead gguf_head(const std::string& spec, const FetchOptions& options, std::uint64_t bytes,
                   std::size_t part, std::uint64_t begin, bool header_alone) {
    if (bytes == 0) { throw std::invalid_argument("fetch_gguf_head: no bytes asked for"); }
    const auto root       = options.cache.empty() ? default_hub_cache() : options.cache;
    auto [repo, revision] = split_spec(spec, options);
    const auto hub        = make_hub(options, revision);
    const auto repo_dir   = hub->cache_dir(root, repo);
    GgufHead out;
    out.repo              = repo;
    const auto read_local = [&](const fs::path& file) {
        out.size   = fs::file_size(file);
        out.cached = true;
        if (begin == 0) {
            out.bytes = read_header_bytes(file, bytes);
            return;
        }
        out.bytes.resize(
            static_cast<std::size_t>(begin >= out.size ? 0 : std::min(bytes, out.size - begin)));
        std::ifstream stream(file, std::ios::binary);
        stream.seekg(static_cast<std::streamoff>(begin));
        stream.read(out.bytes.data(), static_cast<std::streamsize>(out.bytes.size()));
        if (stream.gcount() != static_cast<std::streamsize>(out.bytes.size())) {
            throw std::runtime_error("cannot read " + file.string());
        }
    };
    const auto no_gguf = [&](const std::string& where) {
        return std::runtime_error(repo + "@" + revision + ": no GGUF model" +
                                  (options.quant.empty() ? "" : " for " + options.quant) + where);
    };
    Listing listing;
    try {
        if (options.cache_only) { throw std::runtime_error("downloads are off"); }
        if (hub_offline()) { throw std::runtime_error("HF_HUB_OFFLINE is set"); }
        listing = hub->list(repo, revision);
    } catch (const std::exception& error) {
        out.commit          = cached_commit(repo_dir, repo, revision, root, error);
        out.offline         = true;
        const auto snapshot = repo_dir / "snapshots" / out.commit;
        const auto model    = cached_model(snapshot, options, repo, &error);
        if (model == snapshot) {
            throw_as(error, no_gguf(" in the cached snapshot " + snapshot.string()).what());
        }
        const auto files = gguf_parts_here(model);
        out.parts        = files.size();
        const auto& file = files.at(part);
        out.path         = file.lexically_relative(snapshot).generic_string();
        if (const auto sidecar = gguf_mtp_sidecar(model)) {
            const auto beside = sidecar->lexically_relative(snapshot).generic_string();
            if (!beside.starts_with("..")) { out.mtp_sidecar = beside; }
        }
        read_local(file);
        return out;
    }
    check_pinned(options, repo, revision, listing);
    const ChosenGguf chosen =
        chosen_gguf(listing, options, repo, part, [&] { return no_gguf(""); });
    const RemoteFile* first = &chosen.file;
    out.parts               = chosen.parts;
    if (const auto* sidecar = mtp_sidecar_to_fetch(listing)) { out.mtp_sidecar = sidecar->path; }
    out.commit              = listing.commit;
    out.path                = first->path;
    const auto kept         = kept_headers(*hub, root, repo, listing.commit);
    const auto link         = repo_dir / "snapshots" / listing.commit / first->path;
    if (fs::exists(link) && (!first->size || fs::file_size(link) == first->size)) {
        read_local(link);
        // The others are read beside it.
        if (header_alone && kept != nullptr && !kept->reference().whole) {
            kept->keep(first->path, out.size, out.bytes);
        }
        return out;
    }
    if (begin == 0) {
        out.bytes = read_gguf_start(*hub, repo, listing.commit, *first, bytes, header_alone,
                                    kept.get(), out.size);
        if (out.size == 0 || out.bytes.size() > out.size) {
            throw std::runtime_error(repo + "/" + out.path +
                                     ": the hub does not say how large it is");
        }
        log_line(options, "read " + human(static_cast<double>(out.bytes.size())) + " of " + repo +
                              "/" + out.path + " (" + human(static_cast<double>(out.size)) + ")");
        return out;
    }
    // A window of a header read before (one past its end is the tensors').
    if (kept != nullptr && first->size != 0) {
        if (auto window = kept->find(first->path, first->size, begin, bytes);
            window && !window->empty()) {
            out.size  = first->size;
            out.bytes = std::move(*window);
            return out;
        }
    }
    const auto resolved = hub->resolve(repo, listing.commit, *first);
    out.size            = resolved.size ? resolved.size : first->size;
    if (out.size != 0 && begin >= out.size) {
        throw std::runtime_error(repo + "/" + out.path + ": no bytes from " + std::to_string(begin));
    }
    const auto want     = out.size ? std::min(bytes, out.size - begin) : bytes;
    std::uint64_t total = 0;
    out.bytes = range_prefix(resolved.url,
                             resolved.authorized ? hub->credentials() : std::vector<std::string>{},
                             want, total, begin);
    // A listing without sizes: the answer says how large the file is.
    if (out.size == 0) { out.size = total; }
    if (out.size == 0 || out.bytes.size() > out.size) {
        throw std::runtime_error(repo + "/" + out.path + ": the hub does not say how large it is");
    }
    log_line(options, "read " + human(static_cast<double>(out.bytes.size())) + " of " + repo + "/" +
                          out.path + " (" + human(static_cast<double>(out.size)) + ")");
    return out;
}

} // namespace

GgufHead fetch_gguf_head(const std::string& spec, const FetchOptions& options, std::uint64_t bytes,
                         std::size_t part, std::uint64_t begin) {
    return gguf_head(spec, options, bytes, part, begin, false);
}

GgufHeader fetch_gguf_header(const std::string& spec, const FetchOptions& options, std::size_t part,
                             GgufArrays arrays) {
    const auto head = gguf_head(spec, options, kMostHeaderBytes, part, 0, true);
    if (head.bytes.size() == kMostHeaderBytes) {
        throw GgufTruncated(spec + ": the GGUF metadata of " + head.path + " runs past 128 MiB");
    }
    return {.file        = parse_gguf_head(reinterpret_cast<const std::byte*>(head.bytes.data()),
                                           head.bytes.size(), head.size, head.path, arrays),
            .file_bytes  = head.size,
            .path        = head.path,
            .commit      = head.commit,
            .parts       = head.parts,
            .mtp_sidecar = head.mtp_sidecar};
}

GgufHeader fetch_model_header(const std::string& spec, const FetchOptions& options,
                              GgufArrays arrays) {
    GgufHeader out  = fetch_gguf_model_header(spec, options, arrays);
    const auto arch = out.file.metadata.value("general.architecture", std::string());
    if (out.mtp_sidecar.empty() || !converts_mtp_block(arch) ||
        out.file.metadata.value(arch + ".nextn_predict_layers", 0) > 0) {
        return out;
    }
    FetchOptions beside = options;
    beside.quant.clear();
    beside.include  = {out.mtp_sidecar};
    const auto head = gguf_head(spec, beside, kMostHeaderBytes, 0, 0, true);
    try {
        (void)join_mtp_sidecar(
            out.file, parse_gguf_head(reinterpret_cast<const std::byte*>(head.bytes.data()),
                                      head.bytes.size(), head.size, head.path, GgufArrays::Short));
    } catch (const std::exception&) {} // the conversion leaves out one that does not read, too
    return out;
}

GgufHeader fetch_gguf_model_header(const std::string& spec, const FetchOptions& options,
                                   GgufArrays arrays) {
    GgufHeader out = fetch_gguf_header(spec, options, 0, arrays);
    std::vector<GgufFile> parts;
    parts.push_back(std::move(out.file));
    for (std::size_t part = 1; part < out.parts; ++part) {
        GgufHeader next = fetch_gguf_header(spec, options, part, arrays);
        out.file_bytes += next.file_bytes;
        parts.push_back(std::move(next.file));
    }
    out.file = join_gguf_parts(std::move(parts));
    return out;
}

void visit_safetensors(
    const FetchPlan& plan, const FetchOptions& options,
    const std::function<void(const std::string&, const std::string&, std::uint64_t)>& visit) {
    const auto root     = options.cache.empty() ? default_hub_cache() : options.cache;
    std::string commit  = plan.commit;
    const auto hub      = make_hub(options, commit);
    const auto cache    = hub->cache_dir(root, plan.repo);
    const auto snapshot = cache / "snapshots" / plan.commit;
    // What was read from the hub is kept beside the commit's conversions, as GgufHeaders are: a
    // commit's files do not change.
    const auto kept = names_commit(plan.commit)
                          ? cache / "ninferno" / plan.commit / "safetensors_headers.v1"
                          : fs::path();
    Listing listing;
    std::once_flag listed;
    // A header's bytes from `begin`: the remote file by HTTP range requests.
    const auto remote = [&](const std::string& path) {
        std::call_once(listed, [&] { listing = hub->list(plan.repo, plan.commit); });
        const auto file = std::find_if(listing.files.begin(), listing.files.end(),
                                       [&](const RemoteFile& f) { return f.path == path; });
        if (file == listing.files.end()) {
            throw std::runtime_error(plan.repo + "@" + plan.commit + ": no " + path);
        }
        const auto resolved = hub->resolve(plan.repo, plan.commit, *file);
        const auto headers = resolved.authorized ? hub->credentials() : std::vector<std::string>{};
        return std::function<std::string(std::uint64_t, std::uint64_t)>(
            [url = resolved.url, headers](std::uint64_t begin, std::uint64_t bytes) {
                std::uint64_t total = 0;
                return range_prefix(url, headers, bytes, total, begin);
            });
    };
    const auto header_of = [&](const std::string& path,
                               const std::function<std::string(std::uint64_t, std::uint64_t)>& read) {
        // The header: its length (8 bytes, little endian), then that many bytes of JSON.
        const auto length = read(0, 8);
        if (length.size() != 8) { throw std::runtime_error(plan.repo + "/" + path + ": no header"); }
        std::uint64_t bytes = 0;
        for (int i = 7; i >= 0; --i) { bytes = bytes << 8 | static_cast<unsigned char>(length[i]); }
        if (bytes == 0 || bytes > (std::uint64_t{100} << 20)) {
            throw std::runtime_error(plan.repo + "/" + path + ": a header of " +
                                     std::to_string(bytes) + " bytes");
        }
        return read(8, bytes);
    };
    std::vector<std::string> paths;
    std::copy_if(plan.files.begin(), plan.files.end(), std::back_inserter(paths),
                 [](const auto& path) { return ascii_lower(path).ends_with(".safetensors"); });
    std::vector<nlohmann::json> headers(paths.size());
    const auto read_header = [&](std::size_t i) {
        const auto& path = paths[i];
        auto& header     = headers[i];
        const auto local = snapshot / path;
        bool read_here   = false;
        if (fs::exists(local)) {
            // A shard cut short (an interrupted download) is read from the hub instead.
            try {
                header = nlohmann::json::parse(
                    header_of(path, [local](std::uint64_t begin, std::uint64_t bytes) {
                        std::string data(static_cast<std::size_t>(bytes), '\0');
                        std::ifstream stream(local, std::ios::binary);
                        stream.seekg(static_cast<std::streamoff>(begin));
                        stream.read(data.data(), static_cast<std::streamsize>(data.size()));
                        data.resize(static_cast<std::size_t>(stream.gcount()));
                        return data;
                    }));
                read_here = true;
            } catch (const std::exception&) {}
        }
        std::string name = path;
        std::replace(name.begin(), name.end(), '/', '#');
        const auto own = kept / (name + ".header");
        if (!read_here && !kept.empty() && fs::exists(own)) {
            try {
                std::ifstream stream(own, std::ios::binary);
                header    = nlohmann::json::parse(stream);
                read_here = true;
            } catch (const std::exception&) {} // read again
        }
        if (!read_here) {
            const std::string text = header_of(path, remote(path));
            header                 = nlohmann::json::parse(text);
            if (!kept.empty()) {
                try {
                    fs::create_directories(kept);
                    write_file_atomic(own, text);
                } catch (const std::exception&) {} // not kept
            }
        }
    };
    // Several at a time: one after another a large checkpoint's took 27 s on a slow line.
    constexpr std::size_t kAtOnce = 8;
    std::atomic<std::size_t> next{0};
    std::vector<std::future<void>> readers;
    for (std::size_t t = 0; t < std::min(kAtOnce, paths.size()); ++t) {
        readers.push_back(std::async(std::launch::async, [&] {
            for (std::size_t i = next++; i < paths.size(); i = next++) { read_header(i); }
        }));
    }
    for (auto& reader : readers) { reader.get(); }
    for (std::size_t i = 0; i < paths.size(); ++i) {
        for (const auto& [name, tensor] : headers[i].items()) {
            if (name == "__metadata__") { continue; }
            const auto& span  = tensor.at("data_offsets");
            const auto first  = span.at(0).get<std::uint64_t>();
            const auto last   = span.at(1).get<std::uint64_t>();
            if (last < first) {
                throw std::runtime_error(plan.repo + "/" + paths[i] + ": " + name +
                                         " ends before it starts");
            }
            visit(name, tensor.at("dtype").get<std::string>(), last - first);
        }
    }
}

std::map<std::string, std::uint64_t>
safetensors_dtype_bytes(const FetchPlan& plan, const FetchOptions& options,
                        const std::function<bool(const std::string&)>& keep) {
    std::map<std::string, std::uint64_t> out;
    visit_safetensors(plan, options,
                      [&](const std::string& name, const std::string& dtype, std::uint64_t bytes) {
                          if (!keep || keep(name)) { out[dtype] += bytes; }
                      });
    return out;
}

void read_gguf_headers(const std::string& spec, const FetchOptions& options,
                       const std::vector<std::string>& quants) {
    constexpr std::size_t kAtOnce = 8;
    std::atomic<std::size_t> next{0};
    std::vector<std::thread> threads;
    for (std::size_t t = 0; t < std::min(kAtOnce, quants.size()); ++t) {
        threads.emplace_back([&] {
            for (std::size_t i = next++; i < quants.size(); i = next++) {
                FetchOptions one = options;
                one.quant        = quants[i];
                try {
                    (void)gguf_head(spec, one, kMostHeaderBytes, 0, 0, true);
                } catch (const std::exception&) {} // who asks for it says why
            }
        });
    }
    for (auto& thread : threads) { thread.join(); }
}

std::map<std::string, std::uint64_t>
gguf_quants_head_bytes(const std::string& spec, const FetchOptions& options,
                       const std::vector<std::string>& quants, std::uint64_t table_end,
                       std::uint64_t hidden, std::uint64_t vocab, bool tied,
                       std::set<std::string>* tied_found) {
    std::map<std::string, std::uint64_t> out;
    if (quants.empty() || table_end == 0 || hidden == 0 || vocab == 0) { return out; }
    // Kept beside the commit's conversions: a commit's files do not change.
    auto [repo, revision] = split_spec(spec, options);
    const auto root       = options.cache.empty() ? default_hub_cache() : options.cache;
    const bool commit         = names_commit(revision);
    std::string hub_revision  = revision;
    const fs::path cache_file = make_hub(options, hub_revision)->cache_dir(root, repo) /
                                "ninferno" / revision / "gguf_heads.v4.json";
    nlohmann::json cached = nlohmann::json::object();
    if (commit) {
        try {
            std::ifstream in(cache_file);
            if (in) { cached = nlohmann::json::parse(in); }
        } catch (const std::exception&) { cached = nlohmann::json::object(); }
    }
    std::vector<std::string> wanted;
    for (const auto& q : quants) {
        if (cached.contains(q) && cached[q].is_number_unsigned()) {
            out[q] = cached[q].get<std::uint64_t>();
            if (tied_found != nullptr && cached.value(q + "#tied", false)) { tied_found->insert(q); }
        } else {
            wanted.push_back(q);
        }
    }
    // A repository's quantizations share their metadata but for a few keys: each one's head info
    // lies within a window around the parsed one's tensor table end.
    constexpr std::uint64_t kWindow = 1ULL << 20;
    const std::uint64_t begin       = table_end > kWindow / 2 ? table_end - kWindow / 2 : 0;
    constexpr std::size_t kAtOnce   = 8;
    std::mutex out_mutex;
    std::set<std::string> ties; // split models found to tie their head
    std::atomic<std::size_t> next{0};
    std::vector<std::thread> threads;
    for (std::size_t t = 0; t < std::min(kAtOnce, wanted.size()); ++t) {
        threads.emplace_back([&] {
            for (std::size_t i = next++; i < wanted.size(); i = next++) {
                FetchOptions one = options;
                one.quant        = wanted[i];
                std::uint64_t bytes = 0, embedding = 0;
                // The head's tensor: output.weight, or the embedding table a tied model reads.
                const char* name = tied ? "token_embd.weight" : "output.weight";
                const auto find  = [&](const GgufHead& window) {
                    const auto* data = reinterpret_cast<const std::byte*>(window.bytes.data());
                    if (const auto found =
                            gguf_tensor_info_bytes(data, window.bytes.size(), name, {hidden, vocab})) {
                        bytes = *found;
                    }
                    if (const auto found = gguf_tensor_info_bytes(data, window.bytes.size(),
                                                                  "token_embd.weight", {hidden, vocab})) {
                        embedding = *found;
                    }
                };
                // Each read on its own: one that fails skips only itself (not read: 0).
                std::size_t parts = 1, read = 0;
                try {
                    const auto window = fetch_gguf_head(spec, one, kWindow, 0, begin);
                    parts             = window.parts;
                    find(window);
                    ++read;
                } catch (const std::exception&) {}
                // A split model's head may lie in a later part (Codex on #170): its header lists
                // its own tensors after a few metadata keys.
                // Read counts only a part whose tensor table the window holds whole: one running
                // past it may name output.weight beyond (Opus on #202: no false tie).
                for (std::size_t part = 1; bytes == 0 && part < parts; ++part) {
                    try {
                        const auto window = fetch_gguf_head(spec, one, kWindow, part, 0);
                        find(window);
                        (void)parse_gguf_head(reinterpret_cast<const std::byte*>(window.bytes.data()),
                                              window.bytes.size(), window.size, window.path);
                        ++read;
                    } catch (const std::exception&) {}
                }
                // Every part read, no output.weight: a split model tying its head (Codex on #199).
                // A model the caller knows ties its head (`tied`: its embedding read) is recorded
                // tied as well, so a later read of the cached entry without `tied` keeps it so
                // (Codex on #202).
                const bool tie = tied ? bytes != 0
                                      : bytes == 0 && parts > 1 && read == parts && embedding != 0;
                if (tie && !tied) { bytes = embedding; }
                std::lock_guard lock(out_mutex);
                out[wanted[i]] = bytes;
                if (tie) { ties.insert(wanted[i]); }
            }
        });
    }
    for (auto& thread : threads) { thread.join(); }
    if (commit && !wanted.empty()) {
        try {
            for (const auto& q : wanted) {
                if (out[q] != 0) { cached[q] = out[q]; }
                if (ties.contains(q)) { cached[q + "#tied"] = true; }
            }
            fs::create_directories(cache_file.parent_path());
            const auto temporary = cache_file.string() + ".tmp" + std::to_string(sys::pid());
            std::ofstream(temporary) << cached.dump();
            fs::rename(temporary, cache_file);
        } catch (const std::exception&) {}
    }
    if (tied_found != nullptr) { tied_found->insert(ties.begin(), ties.end()); }
    return out;
}



// ---- Hub listings for ninferno-ui: quantizations of a repository, search, small files.

namespace {

std::string native_quant_label(const std::string& path) {
    static const std::regex format(R"([-_.](nvfp4|mxfp4|fp8|int8|int4|q8|q6|q5|q4)(?=[-_.]|$))");
    const auto stem = ascii_lower(fs::path(path).stem().string());
    std::smatch match;
    if (!std::regex_search(stem, match, format)) { return "native"; }
    return ascii_upper(match[1].str());
}

} // namespace

std::string gguf_quant_label(const std::string& file_name) {
    static const std::regex label(
        R"(.*?[-_.]((?:UD-)?(?:[IT]?Q[0-9][A-Z0-9_]*|BF16|F16|F32|MXFP4[A-Z0-9_]*|NVFP4[A-Z0-9_]*))(?:[-_.]MTP)?)",
        std::regex::icase);
    const auto stem  = gguf_group(fs::path(file_name).filename().string());
    std::string base = stem;
    if (ascii_lower(base).ends_with(".gguf")) { base.resize(base.size() - 5); }
    std::smatch match;
    return std::regex_match(base, match, label) ? match[1].str() : std::string();
}

namespace {

std::vector<HubModel> search_modelscope(const std::string& term, const FetchOptions& options,
                                        int limit, const std::string& sort) {
    auto endpoint = options.endpoint.empty() ? sys::env("MODELSCOPE_ENDPOINT") : options.endpoint;
    if (endpoint.empty()) { endpoint = "https://modelscope.cn"; }
    const auto url = endpoint + "/openapi/v1/models?search=" + term +
                     "&page_size=" + std::to_string(std::clamp(limit, 1, 100));
    const auto response = request(url, {}, false, true);
    if (response.code != CURLE_OK || response.status != 200) {
        throw_hub_error("searching ModelScope for " + term, response, "");
    }
    const auto body = Json::parse(response.body);
    std::vector<HubModel> out;
    for (const auto& item : body.value("data", Json::object()).value("models", Json::array())) {
        HubModel model;
        model.id        = item.value("id", std::string());
        model.downloads = item.value("downloads", std::uint64_t{0});
        model.likes     = item.value("likes", std::uint64_t{0});
        model.updated =
            item.value(sort == "createdAt" ? "created_at" : "last_modified", std::string());
        const auto tasks = item.value("tasks", Json::array());
        if (!tasks.empty() && tasks[0].is_string()) {
            model.pipeline = tasks[0].get<std::string>();
        }
        for (const auto& tag : item.value("tags", Json::array())) {
            if (!tag.is_string()) { continue; }
            const auto text = tag.get<std::string>();
            if (text == "library:gguf") { model.gguf = true; }
            if (text.starts_with("model_type:")) { model.architecture = text.substr(11); }
            if (text == "library:mlx") { model.library = "mlx"; }
        }
        if (!model.id.empty()) { out.push_back(std::move(model)); }
    }
    std::stable_sort(out.begin(), out.end(), [&](const HubModel& a, const HubModel& b) {
        if (sort == "likes") { return a.likes > b.likes; }
        if (sort == "lastModified" || sort == "createdAt") { return a.updated > b.updated; }
        return a.downloads > b.downloads;
    });
    return out;
}

} // namespace

std::string unread_quantization(const Json& config) {
    auto q = config.value("quantization_config", Json::object());
    if (q.empty()) {
        q = config.value("text_config", Json::object())
                .value("quantization_config", Json::object());
    }
    if (!q.is_object() || q.empty()) { return {}; }
    const auto method                       = ascii_lower(q.value("quant_method", std::string()));
    static const std::set<std::string> read = {
        "",         "fp8",        "fbgemm_fp8",       "awq",  "gptq", "compressed-tensors",
        "modelopt", "auto-round", "intel/auto-round", "mxfp4"};
    if (!read.contains(method)) { return method; }
    // Model Optimizer names its formats per layer (quant_algo, MIXED_PRECISION's
    // quantized_layers): MXFP8 (FP8 with E8M0 block scales, RadixArk/Muse-Glimmer-NVFP4's down
    // projections) has no reader. A vision encoder's layers do not count: a text conversion does
    // not read them (meta-models/Muse-Glimmer-1.5-30B-NVFP4 keeps its encoder in MXFP8, its text
    // in NVFP4).
    const auto vision = [](const std::string& layer) {
        return layer.find("vision_") != std::string::npos ||
               layer.find(".visual.") != std::string::npos ||
               layer.find("multi_modal_projector") != std::string::npos;
    };
    std::set<std::string> algos;
    if (const auto algo = q.find("quant_algo"); algo != q.end() && algo->is_string()) {
        algos.insert(ascii_upper(algo->get<std::string>()));
    }
    if (const auto layers = q.find("quantized_layers"); layers != q.end() && layers->is_object()) {
        for (const auto& [layer, spec] : layers->items()) {
            if (vision(layer)) { continue; }
            if (const auto algo = spec.find("quant_algo"); algo != spec.end() && algo->is_string()) {
                algos.insert(ascii_upper(algo->get<std::string>()));
            }
        }
    }
    if (algos.contains("MXFP8")) { return "Model Optimizer MXFP8"; }
    if (const auto t = q.find("transform_config"); t != q.end() && t->is_object() && !t->empty()) {
        return method + " (transforms)";
    }
    if (const auto s = q.find("sparsity_config"); s != q.end() && s->is_object() && !s->empty() &&
                                                  s->value("format", std::string()) != "dense") {
        return method + " (sparse)";
    }
    return {};
}

std::vector<HubModel> search_models(const std::string& query, const FetchOptions& options,
                                    int limit, const std::string& sort) {
    const bool modelscope = is_modelscope_hub(options.hub);
    if (!modelscope && !is_hugging_face_hub(options.hub)) {
        throw std::runtime_error("unknown hub '" + options.hub + "' (huggingface or modelscope)");
    }
    static const std::set<std::string> orders = {"downloads", "likes", "lastModified", "createdAt",
                                                 "trendingScore"};
    if (!orders.contains(sort)) { throw std::invalid_argument("unknown search order: " + sort); }
    auto endpoint = options.endpoint.empty() ? sys::env("HF_ENDPOINT") : options.endpoint;
    if (endpoint.empty()) { endpoint = "https://huggingface.co"; }
    std::string term;
    for (const unsigned char c : query.substr(0, 120)) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '/') {
            term += static_cast<char>(c);
        } else {
            char code[4];
            std::snprintf(code, sizeof(code), "%%%02X", c);
            term += code;
        }
    }
    if (modelscope) { return search_modelscope(term, options, limit, sort); }
    // expand[] names every field the answer carries: the listing's own and what the hub read of
    // the weights (config.json, the GGUF header) for the architecture.
    std::string url = endpoint + "/api/models?search=" + term +
                      (term.empty() ? "&filter=gguf" : "") + "&sort=" + sort +
                      "&direction=-1&limit=" + std::to_string(std::clamp(limit, 1, 100));
    for (const char* field : {"downloads", "likes", "lastModified", "pipeline_tag", "tags",
                              "config", "gguf", "library_name", "safetensors", "gated"}) {
        url += std::string("&expand%5B%5D=") + field;
    }
    const HuggingFace hub(endpoint);
    const auto response = request(url, hub.credentials(), false, true);
    if (response.code != CURLE_OK || response.status != 200) {
        throw_hub_error("searching " + query, response, "");
    }
    std::vector<HubModel> out;
    for (const auto& item : Json::parse(response.body)) {
        HubModel model;
        model.id        = item.value("id", item.value("modelId", std::string()));
        model.downloads = item.value("downloads", std::uint64_t{0});
        model.likes     = item.value("likes", std::uint64_t{0});
        model.updated   = item.value("lastModified", std::string());
        model.pipeline  = item.value("pipeline_tag", std::string());
        for (const auto& tag : item.value("tags", Json::array())) {
            if (tag.is_string() && tag.get<std::string>() == "gguf") { model.gguf = true; }
            if (tag.is_string() && tag.get<std::string>() == "mlx") { model.library = "mlx"; }
        }
        if (model.library.empty()) { model.library = item.value("library_name", std::string()); }
        if (const auto gguf = item.find("gguf"); gguf != item.end() && gguf->is_object()) {
            model.architecture = gguf->value("architecture", std::string());
            if (const auto n = gguf->find("context_length"); n != gguf->end() && n->is_number()) {
                model.context = n->get<std::int64_t>();
            }
        }
        if (const auto config = item.find("config");
            model.architecture.empty() && config != item.end() && config->is_object()) {
            const auto archs   = config->value("architectures", Json::array());
            model.architecture = !archs.empty() && archs[0].is_string()
                                     ? archs[0].get<std::string>()
                                     : config->value("model_type", std::string());
        }
        model.card = item;
        if (!model.id.empty()) { out.push_back(std::move(model)); }
    }
    return out;
}

std::string fetch_text(const std::string& url, std::size_t max_bytes) {
    if (!url.starts_with("https://") && !url.starts_with("http://")) {
        throw std::invalid_argument("not an http(s) URL: " + url);
    }
    // A private Hugging Face repository (the catalog's dataset) answers 401 without the token,
    // which goes to the hub's own host only.
    std::vector<std::string> headers;
    auto endpoint = sys::env("HF_ENDPOINT");
    if (endpoint.empty()) { endpoint = "https://huggingface.co"; }
    const auto token = hub_token().value;
    if (!token.empty() && url.starts_with(endpoint + "/")) {
        headers.push_back("Authorization: Bearer " + token);
    }
    const auto response = request(url, headers, false, true);
    if (response.code != CURLE_OK || response.status != 200) {
        throw_hub_error("reading " + url, response,
                        response.status == 401 && headers.empty() && url.starts_with(endpoint + "/")
                            ? "a private repository needs HF_TOKEN"
                            : "");
    }
    if (response.body.size() > max_bytes) {
        throw std::runtime_error(url + " is larger than " + std::to_string(max_bytes) + " bytes");
    }
    return response.body;
}

std::string hub_account(const std::string& token, const FetchOptions& options) {
    auto endpoint = options.endpoint.empty() ? sys::env("HF_ENDPOINT") : options.endpoint;
    if (endpoint.empty()) { endpoint = "https://huggingface.co"; }
    const auto response =
        request(endpoint + "/api/whoami-v2", {"Authorization: Bearer " + token}, false, true);
    if (response.code != CURLE_OK || response.status != 200) {
        throw_hub_error("checking the Hugging Face token", response,
                        response.status == 401 ? "the hub does not accept it" : "");
    }
    const auto body = Json::parse(response.body, nullptr, false);
    return body.is_object() ? body.value("name", std::string()) : std::string();
}

std::optional<Json> fetch_model_card(const std::string& spec, const FetchOptions& options) {
    if (!is_hugging_face_hub(options.hub) || hub_offline()) { return std::nullopt; }
    auto [repo, revision] = split_spec(spec, options);
    if (revision.empty()) { revision = "main"; }
    auto endpoint = options.endpoint.empty() ? sys::env("HF_ENDPOINT") : options.endpoint;
    if (endpoint.empty()) { endpoint = "https://huggingface.co"; }
    std::string url = endpoint + "/api/models/" + repo + "/revision/" + url_path(revision) + "?";
    for (const char* field : {"pipeline_tag", "library_name", "gated", "config", "gguf",
                              "safetensors", "siblings", "sha", "cardData"}) {
        url += std::string("expand%5B%5D=") + field + "&";
    }
    url.pop_back();
    const HuggingFace hub(endpoint);
    // A branch or tag's card is kept as its listing is (HuggingFace::list_ref): a day without
    // asking, then the quick wait before the kept card stands.
    const bool commit = names_commit(revision);
    // A commit's card never changes: kept for good once read.
    const std::int64_t ttl = revision_ttl_seconds() <= 0 ? 0
                             : commit                    ? std::numeric_limits<std::int64_t>::max()
                                                         : revision_ttl_seconds();
    const auto token       = hub_token().value;
    const fs::path file =
        revision_cache_dir(options.cache.empty() ? default_hub_cache() : options.cache) /
        ("card-" +
         sha256_hex(url + "\n" + (token.empty() ? std::string() : sha256_hex(token)))
             .substr(0, 32) +
         ".json");
    std::optional<Json> kept;
    std::int64_t kept_at = 0, retry_at = 0;
    if (ttl > 0) {
        try {
            if (fs::exists(file)) {
                std::ifstream in(file);
                const auto document = Json::parse(in);
                if (document.value("schema", std::string()) == kRevisionSchema &&
                    document.value("url", std::string()) == url &&
                    document.at("card").is_object()) {
                    kept     = document.at("card");
                    kept_at  = document.value("fetched_at", std::int64_t{0});
                    retry_at = document.value("retry_at", std::int64_t{0});
                }
            }
        } catch (const std::exception&) { kept.reset(); }
        const std::int64_t age = unix_now() - kept_at;
        if (kept && ((age >= 0 && age < ttl) || unix_now() < retry_at)) { return kept; }
    }
    const auto keep_card = [&](const Json& card, std::int64_t fetched_at, std::int64_t retry) {
        try {
            const Json document = {{"schema", kRevisionSchema},
                                   {"url", url},
                                   {"fetched_at", fetched_at},
                                   {"retry_at", retry},
                                   {"card", card}};
            fs::create_directories(file.parent_path());
            write_file_atomic(file, document.dump());
        } catch (const std::exception&) {} // not kept: the next start asks again
    };
    const auto response = kept ? request_once(url, hub.credentials(), false, true, 0, kQuickWait)
                               : request(url, hub.credentials(), false, true);
    if (response.code != CURLE_OK || response.status != 200) {
        if (kept && transport_failure(response.code, response.status)) {
            log_line(options, "hub | " + repo + "@" + revision + "'s model card: no answer in " +
                                  std::to_string(kRevisionTimeoutSeconds) +
                                  " s; using the one kept since " +
                                  std::to_string((unix_now() - kept_at) / 3600) + " h ago");
            keep_card(*kept, kept_at, unix_now() + kRevisionRetrySeconds);
            return kept;
        }
        throw_hub_error("reading " + repo + "'s model card", response, "");
    }
    auto parsed = Json::parse(response.body, nullptr, false);
    if (!parsed.is_object()) {
        throw std::runtime_error(repo + "'s model card is not a JSON object");
    }
    if (ttl > 0) { keep_card(parsed, unix_now(), 0); }
    return parsed;
}

Json fetch_config(const std::string& spec, const FetchOptions& options) {
    return fetch_repo_json(spec, options, "config.json");
}

Json fetch_repo_json(const std::string& spec, const FetchOptions& options,
                     const std::string& file) {
    if (!is_hugging_face_hub(options.hub)) {
        throw std::runtime_error(file + " is read from Hugging Face only");
    }
    auto [repo, revision] = split_spec(spec, options);
    if (revision.empty()) { revision = "main"; }
    auto endpoint = options.endpoint.empty() ? sys::env("HF_ENDPOINT") : options.endpoint;
    if (endpoint.empty()) { endpoint = "https://huggingface.co"; }
    const HuggingFace hub(endpoint);
    // A commit's file never changes: the snapshot's, or the one kept from the last time.
    const fs::path repo_dir =
        hub.cache_dir(options.cache.empty() ? default_hub_cache() : options.cache, repo);
    std::string flat = file;
    std::replace(flat.begin(), flat.end(), '/', '#');
    const fs::path keep = repo_dir / "ninferno" / revision / "files.v1" / flat;
    const bool keeps    = names_commit(revision) && revision_ttl_seconds() > 0;
    if (keeps) {
        for (const fs::path& here : {repo_dir / "snapshots" / revision / file, keep}) {
            std::ifstream in(here);
            if (!in) { continue; }
            auto kept = Json::parse(in, nullptr, false);
            if (kept.is_object()) { return kept; }
        }
    }
    const auto response = request(endpoint + "/" + repo + "/resolve/" + revision + "/" + file,
                                  hub.credentials(), false, true);
    if (response.code != CURLE_OK || response.status != 200) {
        throw_hub_error("reading " + repo + "'s " + file, response, "");
    }
    auto parsed = Json::parse(response.body, nullptr, false);
    if (!parsed.is_object()) {
        throw std::runtime_error(repo + "'s " + file + " is not a JSON object");
    }
    if (keeps) {
        try {
            fs::create_directories(keep.parent_path());
            write_file_atomic(keep, response.body);
        } catch (const std::exception&) {} // not kept: the next start asks again
    }
    return parsed;
}

int quant_width_tag(const std::string& quant) {
    static const std::regex tag(R"(([0-9]{1,2})[-_]?bits?)", std::regex::icase);
    std::smatch match;
    if (!std::regex_match(quant, match, tag)) { return 0; }
    const int bits = std::stoi(match[1].str());
    return bits >= 1 && bits <= 16 ? bits : 0;
}

RepoListing list_quants(const std::string& spec, const FetchOptions& options) {
    auto [repo, revision] = split_spec(spec, options);
    const auto hub        = make_hub(options, revision);
    const auto listing    = hub->list(repo, revision);
    std::vector<RepoQuant> out;
    // The GGUF models by their first file, and what --quant matches a name against.
    const auto models = gguf_models(listing.files, repo);
    std::map<std::string, const GgufModel*> by_file;
    std::map<std::string, std::uint64_t> groups;
    std::set<std::string> offered;
    for (const auto& model : models) {
        by_file[model.files.front().path] = &model;
        groups[model.group]               = model.bytes;
        if (model.offered) { offered.insert(model.group); }
    }
    // A model's name as --quant takes it: its label where that names it, else its file's own name,
    // with the folder where another folder has the same.
    const auto name_of = [&](const GgufModel& model) {
        if (model.offered && !model.label.empty() &&
            gguf_group_for_quant(groups, model.label, repo, offered) == model.group) {
            return model.label;
        }
        const auto file = [](const std::string& group) {
            return group.substr(group.find_last_of('/') + 1);
        };
        const auto same = std::count_if(models.begin(), models.end(), [&](const GgufModel& other) {
            return file(other.group) == file(model.group);
        });
        return gguf_model_name(same > 1 ? model.group : file(model.group));
    };
    RepoQuant weights;
    weights.format = "safetensors";
    std::vector<const RemoteFile*> top_level; // the top-level safetensors weights
    for (const auto& file : listing.files) {
        const auto name = ascii_lower(fs::path(file.path).filename().string());
        // An importance matrix (imatrix*.gguf, *-imatrix.gguf: gguf_auxiliary_file's rule, not a
        // model named iMatrix in the middle), a shared n-gram table (a part of the models already:
        // share_ngram_table) or another file too small to be a model.
        if (name.ends_with(".gguf") && gguf_auxiliary_file(name) &&
            (name.starts_with("imatrix") || name.ends_with("imatrix.gguf") ||
             gguf_ngram_table(name))) {
            continue;
        }
        // Beside the model, not a model (gguf_auxiliary_file, the fetch's own rule): a model whose
        // name holds DFlash2 or Assistant (a merge, a fine-tune) is a quantization.
        if (name.ends_with(".gguf") && gguf_auxiliary_file(name)) {
            // A vision projector is listed whatever its size (best_projector chooses among them).
            if (gguf_quant_label(file.path).empty() && file.size < (256ULL << 20) &&
                !name.starts_with("mmproj")) {
                continue;
            }
            RepoQuant quant;
            quant.quant   = gguf_group(fs::path(file.path).filename().string());
            quant.format  = "gguf";
            quant.bits    = quant_label_bits(quant.quant).value_or(0);
            quant.bytes   = file.size;
            quant.drafter = true;
            quant.files.push_back(file);
            out.push_back(std::move(quant));
        } else if (name.ends_with(".gguf")) {
            const auto it = by_file.find(file.path);
            if (it == by_file.end()) { continue; } // a later part of its model
            const GgufModel& model = *it->second;
            if (model.label.empty() && model.bytes < (256ULL << 20)) { continue; }
            RepoQuant quant;
            quant.quant   = name_of(model);
            quant.format  = "gguf";
            quant.bits    = quant_label_bits(quant.quant).value_or(0);
            quant.bytes   = model.bytes;
            quant.by_name = !model.offered;
            quant.files   = model.files;
            out.push_back(std::move(quant));
        } else if (name.ends_with(".ninferno") && file.path.find('/') == std::string::npos) {
            RepoQuant quant;
            quant.quant  = native_quant_label(file.path);
            quant.format = "ninferno";
            quant.bits   = quant_label_bits(quant.quant).value_or(0);
            quant.bytes  = file.size;
            quant.files.push_back(file);
            out.push_back(std::move(quant));
        } else if (name.ends_with(".safetensors") && name.find("visual") == std::string::npos &&
                   file.path.find('/') == std::string::npos) {
            // The top-level weights, as the fetch takes them (subdirectories hold originals and
            // other formats: gpt-oss's original/model.safetensors).
            top_level.push_back(&file);
        }
    }
    // Of them, the Transformers-named ones when there are any, as choose_files takes them.
    const bool named = std::any_of(top_level.begin(), top_level.end(), [](const auto* f) {
        return transformers_weight_file(f->path);
    });
    for (const auto* file : top_level) {
        if (!named || transformers_weight_file(file->path)) {
            weights.bytes += file->size;
            weights.files.push_back(*file);
            // A part of its own for the MTP layers (model_mtp.safetensors): fetched and converted
            // with the model, loaded only under MTP.
            if (ascii_lower(file->path).find("mtp") != std::string::npos) {
                weights.mtp_bytes += file->size;
            }
        }
    }
    if (weights.bytes > 0) { out.push_back(std::move(weights)); }
    return {listing.commit, std::move(out)};
}

std::vector<std::string> card_base_models(const Json& card) {
    std::vector<std::string> out;
    const Json data = card.value("cardData", Json::object());
    const Json base = data.is_object() ? data.value("base_model", Json()) : Json();
    if (base.is_string()) { out.push_back(base.get<std::string>()); }
    if (base.is_array()) {
        for (const auto& item : base) {
            if (item.is_string()) { out.push_back(item.get<std::string>()); }
        }
    }
    return out;
}

std::vector<std::string> hub_base_models(const std::string& spec, const FetchOptions& options) {
    try {
        if (const auto card = fetch_model_card(spec, options)) { return card_base_models(*card); }
    } catch (const std::exception&) {}
    return {};
}

} // namespace ninferno::convert
