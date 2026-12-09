// ninferno-ui without a GPU or a network: who may talk to it, the launch command it builds, the
// catalog's estimates, the process pool, and the HTTP routes behind the access checks.

#include "artifact/fixture.h"
#include "convert/acquire.h"
#include "convert/cache.h"
#include "core/sys.h"
#include "spec/fingerprint.h"
#include "spec/profile.h"
#include "product/plan/plan_facts.h"
#include "runtime/engine/plan_dry_run.h"
#include "ui/access.h"
#include "ui/app.h"
#include "ui/browser.h"
#include "ui/chat_ui.h"
#include "ui/catalog.h"
#include "ui/processes.h"
#include "support/posix.h"
#include "support/temp_dir.h"

#include <httplib.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <map>
#include <mutex>
#include <optional>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iostream>
#include <thread>

#ifdef _WIN32
#include <windows.h>
#endif

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL " << what << std::endl;
        ++failures;
    }
}

// Paths built with std::filesystem (/ is \ between the parts on Windows), compared as paths.
bool same_path(const std::string& got, const std::string& want) {
    return std::filesystem::path(got) == std::filesystem::path(want);
}

using namespace ninferno::ui;

void test_access() {
    check(is_loopback_host("localhost"), "localhost is loopback");
    check(is_loopback_host("127.0.0.1"), "127.0.0.1");
    check(is_loopback_host("127.1.2.3"), "127/8");
    check(is_loopback_host("[::1]") && is_loopback_host("::1"), "::1");
    check(!is_loopback_host("127.0.0.1.evil.com"), "rebinding name is not loopback");
    check(!is_loopback_host("127.0.0"), "three parts");
    check(!is_loopback_host("0.0.0.0"), "any address");
    check(host_of_authority("[::1]:8090") == "::1", "bracketed v6");
    check(host_of_authority("LocalHost:8090") == "localhost", "lower-cased, port dropped");
    check(host_of_authority("::1") == "::1" && is_loopback_host(host_of_authority("::1")) &&
              host_of_authority("[::1]:8090") == "::1" && host_of_authority("[::1]") == "::1" &&
              host_of_authority("FE80::1") == "fe80::1" &&
              !is_loopback_host(host_of_authority("fe80::1")) &&
              host_of_authority("127.0.0.1:8090") == "127.0.0.1",
          "bare v6 listen address is a host, not host:port");

    AccessPolicy local;
    check(host_allowed(local, "localhost:8090"), "local: localhost");
    check(host_allowed(local, "127.0.0.1:8090"), "local: 127.0.0.1");
    check(!host_allowed(local, "evil.example:8090"), "local: rebinding refused");
    check(!host_allowed(local, ""), "local: no Host refused");
    const AccessPolicy keyed_local{.listen = "127.0.0.1", .port = 8090, .key = "0123456789abcdef"};
    check(host_allowed(keyed_local, "ui.example.com"),
          "keyed loopback behind a proxy: the public Host passes on to the key check");
    check(check_key(keyed_local, "127.0.0.1", "ui.example.com", false, "", "", "") ==
              KeyCheck::refused,
          "keyed loopback: a rebound name still needs the key");
    AccessPolicy open{.listen = "0.0.0.0", .port = 8090};
    check(host_allowed(open, "192.168.1.5:8090"), "exposed: any name");

    check(origin_allowed("", "localhost:8090"), "no Origin (curl) allowed");
    check(origin_allowed("http://localhost:8090", "localhost:8090"), "same origin");
    check(!origin_allowed("http://localhost:8091", "localhost:8090"), "other port");
    check(!origin_allowed("https://evil.example", "localhost:8090"), "other site");
    check(!origin_allowed("null", "localhost:8090"), "opaque origin");
    check(origin_refusal("https://ui.example", "127.0.0.1:8090", true)
                      .find("the proxy must forward the browser's Host header") !=
                  std::string::npos &&
              origin_refusal("https://ui.example", "127.0.0.1:8090", false) ==
                  "cross-origin request refused" &&
              origin_refusal("null", "127.0.0.1:8090", true) == "cross-origin request refused",
          "a proxy that rewrote Host is named in the refusal");

    const std::string key = new_access_key();
    check(key.size() == 32 && key.find_first_not_of("0123456789abcdef") == std::string::npos,
          "key: 32 hex digits");
    check(new_access_key() != key, "key: a new one each time");
    check(usable_key(key) && usable_key("A-b_c.d~e0123456789") && !usable_key("short-key") &&
              !usable_key("sixteen chars;x&y#z") && !usable_key("0123456789abcdef\r") &&
              !usable_key(std::string(257, 'k')),
          "key: URL- and cookie-safe characters only");
    check(forwarded_https("", "for=1.2.3.4;proto=\"https\" ;by=proxy") &&
              forwarded_https("", "proto=\"https\"\t, for=x"),
          "Forwarded: whitespace after a quoted proto");
    check(forwarded_https("https", "") && forwarded_https("HTTPS, http", "") &&
              forwarded_https("", "for=1.2.3.4;proto=https") && !forwarded_https("http", "") &&
              !forwarded_https("", ""),
          "key: HTTPS seen through the proxy");
    check(forwarded_https(" https ", "") && forwarded_https("", "for=1.2.3.4;proto=\"https\"") &&
              forwarded_https("", "for=\"[2001:db8::1]:443\"; Proto=HTTPS;by=x") &&
              forwarded_https("", "PROTO=\"HTTPS\", proto=http") &&
              forwarded_https("", "for=\"a,b;proto=http\";proto=https") &&
              forwarded_https("", "proto=\"ht\\tps\""),
          "Forwarded: quoted values, any case, separators inside quotes");
    check(!forwarded_https("", "proto=http, proto=https") &&
              !forwarded_https("", "for=\"x;proto=https\"") &&
              !forwarded_https("", "for=1.2.3.4;proto=httpsx") &&
              !forwarded_https("", "xproto=https") && !forwarded_https("", "for=proto=https"),
          "Forwarded: only the first element's proto parameter");
    check(cookie_value("a=1; ninferno_ui_key=k1; b=2", "ninferno_ui_key") == "k1", "cookie found");
    // The kept key: made once, kept, an unusable one replaced, and one key for starters at once.
    {
        namespace fs = std::filesystem;
        const auto dir =
            fs::temp_directory_path() / ("ninferno_ui_key_" + std::to_string(::getpid()));
        fs::remove_all(dir);
        const auto path        = dir / "ninferno-ui" / "access-key";
        bool kept              = false;
        const std::string made = kept_access_key(path, &kept);
        check(usable_key(made) && kept && key_file_line(path) == made, "kept key: made and kept");
        check(kept_access_key(path) == made, "kept key: the same at the next start");
        std::ofstream(path, std::ios::trunc) << "0123456789abcdef0123\n";
        check(kept_access_key(path) == "0123456789abcdef0123", "kept key: another one written");
        std::ofstream(path, std::ios::trunc) << "short\n";
        const std::string replaced = kept_access_key(path, &kept);
        check(usable_key(replaced) && kept && replaced != made && kept_access_key(path) == replaced,
              "kept key: an unusable one replaced once");
        for (const char* start : {"", "bad;key\n"}) {
            fs::remove(path);
            if (*start != '\0') { std::ofstream(path) << start; }
            std::vector<std::string> keys(8);
            std::vector<std::thread> starters;
            for (auto& key : keys) {
                starters.emplace_back([&key, &path] { key = kept_access_key(path); });
            }
            for (auto& starter : starters) { starter.join(); }
            check(usable_key(keys[0]) && std::count(keys.begin(), keys.end(), keys[0]) == 8 &&
                      key_file_line(path) == keys[0],
                  std::string("kept key: starters at once agree, ") +
                      (*start != '\0' ? "an unusable file" : "no file"));
        }
        fs::remove_all(dir);
    }
    check(cookie_value("xninferno_ui_key=k1", "ninferno_ui_key").empty(), "cookie name exact");
    AccessPolicy keyed{.listen = "0.0.0.0", .port = 8090, .key = key};
    const std::string cookie = "ninferno_ui_key_8090=" + key, bearer = "Bearer " + key;
    const auto keyed_check = [&](std::string_view peer, std::string_view host, bool proxied,
                                 std::string_view c, std::string_view a, std::string_view q) {
        return check_key(keyed, peer, host, proxied, c, a, q);
    };
    check(check_key(local, "10.0.0.2", "x:1", false, "", "", "") == KeyCheck::pass, "no key: all pass");
    check(check_key(local, "127.0.0.1", "ui.example", true, "", "", "") == KeyCheck::keyless_proxy,
          "no key behind a proxy: refused, the proxy would publish the page");
    check(keyed_check("127.0.0.1", "localhost:8090", false, "", "", "") == KeyCheck::pass,
          "this machine passes");
    check(keyed_check("::ffff:127.0.0.1", "127.0.0.1:8090", false, "", "", "") == KeyCheck::pass,
          "mapped loopback");
    check(keyed_check("127.0.0.1", "evil.example:8090", false, "", "", "") == KeyCheck::refused,
          "rebound name refused");
    check(keyed_check("127.0.0.1", "127.0.0.1:8090", true, "", "", "") == KeyCheck::refused,
          "local proxy refused");
    check(keyed_check("10.0.0.2", "box:8090", false, "", "", "") == KeyCheck::refused,
          "other machine refused");
    check(keyed_check("10.0.0.2", "box:8090", false, cookie, "", "") == KeyCheck::pass, "cookie");
    check(keyed_check("10.0.0.2", "box:8090", false, "ninferno_ui_key=" + key, "", "") ==
              KeyCheck::refused,
          "another port's or an unported cookie is not this UI's");
    check(key_cookie(8091) == "ninferno_ui_key_8091", "cookie named by port");
    check(keyed_check("10.0.0.2", "box:8090", false, "", bearer, "") == KeyCheck::pass, "bearer");
    check(keyed_check("10.0.0.2", "box:8090", false, "", "BEARER " + key, "") == KeyCheck::pass,
          "bearer: the scheme in any case");
    check(keyed_check("10.0.0.2", "box:8090", false, "", "Bearer   " + key, "") == KeyCheck::pass,
          "bearer: several spaces before the credential");
    check(keyed_check("10.0.0.2", "box:8090", false, "", "", key) == KeyCheck::pass_set_cookie,
          "?key= sets it");
    check(keyed_check("10.0.0.2", "box:8090", false, "ninferno_ui_key_8090=x", "Bearer x", "x") ==
              KeyCheck::refused,
          "wrong key refused");
    check(keyed_check("", "box:8090", false, "", "", "") == KeyCheck::refused,
          "no peer address refused");
}

// The hub cache's directory names, both ways, as the page lists and deletes converted models.
void test_hub_directories() {
    using ninferno::hub_repo_directory;
    using ninferno::hub_repo_of_directory;
    check(hub_repo_directory("Qwen/Qwen3.6-27B") == "models--Qwen--Qwen3.6-27B",
          "repo to directory");
    check(hub_repo_of_directory("models--Qwen--Qwen3.6-27B") == "Qwen/Qwen3.6-27B",
          "directory to repo");
    check(hub_repo_of_directory(hub_repo_directory("org/a--b")) == "org/a--b",
          "a name with -- comes back whole");
    check(hub_repo_of_directory("datasets--org--name").empty(), "another kind is no repository");
}

void test_launch() {
    check(split_model_tag("unsloth/Qwen3.5-9B-GGUF:Q4_K_M") ==
              std::pair<std::string, std::string>{"unsloth/Qwen3.5-9B-GGUF", "Q4_K_M"},
          "repo:quant split");
    check(split_model_tag("Qwen/Qwen3.5-9B").second.empty(), "no tag");
    check(split_model_tag("/models/a:b.ninferno").second.empty(), "absolute path kept whole");

    UiOptions options;
    options.serve_binary = "/opt/ninferno/bin/ninferno-serve";
    LaunchRequest request;
    request.model                       = "unsloth/Qwen3.5-9B-GGUF:Q4_K_M";
    request.gpu                         = 1;
    request.port                        = 8101;
    request.max_context                 = 32768;
    request.spec                        = "mtp";
    request.precision                   = "exact";
    {
        // Under Auto the planned own context is the automatic context's ceiling.
        LaunchRequest capped   = request;
        capped.max_context     = 0;
        capped.max_context_cap = 49152;
        const auto capped_argv = make_launch(options, capped).argv;
        const auto at = std::find(capped_argv.begin(), capped_argv.end(), "--max-context-cap");
        check(at != capped_argv.end() && at + 1 != capped_argv.end() && *(at + 1) == "49152" &&
                  std::find(capped_argv.begin(), capped_argv.end(), "--max-context") ==
                      capped_argv.end(),
              "a planned context launches as --max-context-cap");
        LaunchRequest both   = request;
        both.max_context_cap = 49152;
        bool refused         = false;
        try {
            (void)make_launch(options, both);
        } catch (const std::invalid_argument&) { refused = true; }
        check(refused, "max_context with max_context_cap is refused");
    }
    const auto spec                     = make_launch(options, request);
    const std::vector<std::string> want = {"/opt/ninferno/bin/ninferno-serve",
                                           "unsloth/Qwen3.5-9B-GGUF",
                                           "--quant",
                                           "Q4_K_M",
                                           "--host",
                                           "127.0.0.1",
                                           "--port",
                                           "8101",
                                           "--max-context",
                                           "32768",
                                           "--kv-dtype",
                                           "bf16",
                                           "--activations",
                                           "exact",
                                           "--spec",
                                           "mtp"};
    check(spec.argv == want, "launch argv");
    {
        // A page opened to the network starts its servers without media URL fetching.
        UiOptions open       = options;
        open.access.listen   = "0.0.0.0";
        const auto open_argv = make_launch(open, request).argv;
        const auto at        = std::find(open_argv.begin(), open_argv.end(), "--remote-media");
        check(at != open_argv.end() && at + 1 != open_argv.end() && *(at + 1) == "off" &&
                  std::find(spec.argv.begin(), spec.argv.end(), "--remote-media") ==
                      spec.argv.end(),
              "a page listening beyond loopback launches --remote-media off, a local one not");
    }
    check(spec.env.at("CUDA_VISIBLE_DEVICES") == "1" &&
              spec.env.at("CUDA_DEVICE_ORDER") == "PCI_BUS_ID",
          "GPU binding by PCI order");
    {
        GpuStat stat;
        stat.index        = 1;
        stat.uuid         = "GPU-00112233-4455-6677-8899-aabbccddeeff";
        const auto bound  = make_launch(options, request, &stat);
        check(bound.env.at("CUDA_VISIBLE_DEVICES") == stat.uuid &&
                  !bound.env.contains("CUDA_DEVICE_ORDER"),
              "GPU binding by the board's UUID when NVML gives one");
    }
    check(spec.model == "unsloth/Qwen3.5-9B-GGUF:Q4_K_M", "display name");

    // No speculation named: the published profile's choice, --spec auto (ninferno-serve's default
    // too), named on the command line.
    {
        LaunchRequest unnamed = request;
        unnamed.spec          = "";
        const auto argv       = make_launch(options, unnamed).argv;
        const auto at         = std::find(argv.begin(), argv.end(), "--spec");
        check(at != argv.end() && at + 1 != argv.end() && *(at + 1) == "auto",
              "a launch without a named speculation runs --spec auto");
    }

    // A tune beside a model started by its artifact path is a measurement of this machine: never
    // named by itself, even one that would serve (a note says so); named when the start asks for
    // it (spec_profile), and then only one that serves on the request's GPU: one that does not
    // refuses the start, as ninferno-serve refuses a named tune that does not serve. On a GPU
    // whose class NVML does not name, only the tune itself is checked here; the server judges it.
    {
        const ninferno::test::artifact_fixture::Fixture fixture;
        fixture.write();
        const auto tune = ninferno::spec::default_profile_path(fixture.entry);
        ninferno::spec::Profile tuned;
        tuned.key.artifact_id = ninferno::spec::artifact_id_hex(fixture.entry);
        tuned.key.gpu         = "gb202:170sm";
        ninferno::spec::write_profile(tune, tuned);
        GpuStat rtx5090;
        rtx5090.index         = 1;
        rtx5090.cc_major      = 12;
        rtx5090.cc_minor      = 0;
        rtx5090.pci_device_id = 0x2B85;
        rtx5090.sms           = 170;

        LaunchRequest local = request;
        local.model         = ninferno::utf8_path(fixture.entry);
        local.prepare_only  = false;

        const auto named = [](const LaunchSpec& launch) {
            const auto at = std::find(launch.argv.begin(), launch.argv.end(), "--spec-profile");
            if (at == launch.argv.end() || at + 1 == launch.argv.end()) { return std::string(); }
            return *(at + 1);
        };
        const auto refusal = [&](const LaunchRequest& asked, const GpuStat* on) {
            try {
                (void)make_launch(options, asked, on);
            } catch (const std::invalid_argument& error) { return std::string(error.what()); }
            return std::string();
        };
        const auto unasked = make_launch(options, local, &rtx5090);
        check(named(unasked).empty() && unasked.notes.size() == 1 &&
                  unasked.notes[0].find("\"spec_profile\": true") != std::string::npos,
              "a tune that would serve is not named by itself: a note says how a start asks");
        // The page's starts (use_tune): the calibration the user asked for, where it serves on
        // this GPU; one of another GPU class is left out with the reason, never a refusal.
        {
            LaunchRequest page = local;
            page.use_tune      = true;
            const auto used    = make_launch(options, page, &rtx5090);
            check(same_path(named(used), ninferno::utf8_path(tune)) && used.notes.size() == 1 &&
                      used.notes[0].find("is used for this start") != std::string::npos,
                  "use_tune: a calibration that serves on this GPU is named");
            GpuStat elsewhere = rtx5090;
            elsewhere.sms     = 188;
            const auto left   = make_launch(options, page, &elsewhere);
            check(named(left).empty() && left.notes.size() == 1 &&
                      left.notes[0].find("another") != std::string::npos,
                  "use_tune: a calibration of another GPU class is left out, the log says why");
            // A GPU whose class NVML does not name (a MIG slice: no SM count; none known): the
            // server would refuse a tune of another class, so the page's start leaves it out.
            GpuStat mig        = rtx5090;
            mig.sms            = 0;
            const auto sliced  = make_launch(options, page, &mig);
            const auto unknown = make_launch(options, page, nullptr);
            check(named(sliced).empty() && named(unknown).empty() && sliced.notes.size() == 1 &&
                      sliced.notes[0].find("not known here") != std::string::npos,
                  "use_tune: on a GPU whose class is not known here, the calibration is left out");
        }
        local.spec_profile = true;
        const auto asked   = make_launch(options, local, &rtx5090);
        check(same_path(named(asked), ninferno::utf8_path(tune)) && asked.notes.empty(),
              "a start that asks for the tune names it");
        GpuStat other = rtx5090;
        other.sms     = 188;
        check(refusal(local, &other).find("another") != std::string::npos,
              "asked for, a tune of another GPU class refuses the start");
        GpuStat mig = rtx5090;
        mig.sms     = 0;
        check(same_path(named(make_launch(options, local, nullptr)), ninferno::utf8_path(tune)) &&
                  same_path(named(make_launch(options, local, &mig)), ninferno::utf8_path(tune)),
              "asked for on a GPU whose class is unknown here, the server judges the tune");
        LaunchRequest hub = local;
        hub.model         = "org/m";
        check(refusal(hub, &rtx5090).find(".ninferno path") != std::string::npos,
              "asked for, a model not started by its artifact path refuses the start");
        std::ofstream(tune) << "{}";
        check(!refusal(local, &rtx5090).empty() && !refusal(local, nullptr).empty(),
              "asked for, a stale tune refuses the start, on an unknown GPU too");
        std::filesystem::remove(tune);
        check(refusal(local, &rtx5090).find("no profile") != std::string::npos,
              "asked for, a missing tune refuses the start");
        local.spec_profile = false;
        check(make_launch(options, local, &rtx5090).notes.empty(),
              "no tune beside the model: no note");
    }

    // A tune beside the model serves only on the GPU class it was made on, as the server keys it
    // ("<chip>:<sms>sm"); on a GPU unknown here or without the SM count (a MIG slice), only the
    // tune itself is checked: the server names its GPU's class from CUDA and judges the rest.
    {
        namespace fs   = std::filesystem;
        const TempDir scratch("ninferno_ui_tune_gpu");
        const auto& dir = scratch.path();
        const auto tune = dir / "m.ninferno.spec_profile.json";
        ninferno::spec::Profile tuned;
        tuned.key.artifact_id = "aaaa";
        tuned.key.gpu         = "gb202:170sm";
        ninferno::spec::write_profile(tune, tuned);
        GpuStat rtx5090;
        rtx5090.index         = 1;
        rtx5090.cc_major      = 12;
        rtx5090.cc_minor      = 0;
        rtx5090.pci_device_id = 0x2B85;
        rtx5090.sms           = 170;
        check(tune_refusal_on(tune, "aaaa", &rtx5090).empty(), "a tune made on this GPU's class");
        check(!tune_refusal_on(tune, "bbbb", &rtx5090).empty(), "a tune of another artifact");
        GpuStat other = rtx5090;
        other.sms     = 188;
        check(tune_refusal_on(tune, "aaaa", &other).find("another") != std::string::npos,
              "a tune of another SM count of the chip is refused");
        other.pci_device_id = 0x2C02; // RTX 5080: gb203
        other.sms           = 0;
        check(tune_refusal_on(tune, "aaaa", &other).empty() &&
                  !tune_refusal_on(tune, "bbbb", &other).empty(),
              "without the SM count, only the tune itself is checked here");
        other.sms      = 84;
        other.cc_major = 0;
        check(tune_refusal_on(tune, "aaaa", nullptr).empty() &&
                  tune_refusal_on(tune, "aaaa", &other).empty() &&
                  !tune_refusal_on(tune, "bbbb", nullptr).empty(),
              "on a GPU unknown here, only the tune itself is checked here");
        // The GPU a launch runs on: by NVML's index; none named, the only one, else none.
        std::vector<GpuStat> stats(2);
        stats[0].index = 0;
        stats[1].index = 1;
        check(launch_gpu(stats, 1) == &stats[1] && launch_gpu(stats, 2) == nullptr,
              "a launch's GPU by its index");
        check(launch_gpu(stats, -1) == nullptr, "several GPUs and none named: none known");
        stats.resize(1);
        check(launch_gpu(stats, -1) == &stats[0], "one GPU and none named: that one");
    }

    request.prepare_only = true;
    const auto prepare   = make_launch(options, request);
    check(prepare.argv.back() == "--prepare-only" && prepare.port == 0, "prepare-only");

    const auto refused = [&](LaunchRequest bad, const char* what) {
        try {
            (void)make_launch(options, bad);
            check(false, what);
        } catch (const std::invalid_argument&) {}
    };
    // Calibration: the engine family picks the binary beside ninferno-serve.
    {
        const TempDir scratch("ninferno_ui_test");
        const auto artifact = scratch.path() / "ninferno_ui_test.ninferno";
        std::ofstream(artifact) << "x";
        const auto qwen = make_tune(
            options, {.artifact = ninferno::utf8_path(artifact), .engine = "qwen3_5", .gpu = 0});
        check(qwen.argv.size() >= 3 && same_path(qwen.argv[0], options.serve_binary.string()) &&
                  qwen.argv[1] == "spec-tune" && qwen.argv[2] == ninferno::utf8_path(artifact) &&
                  qwen.kind == "tune" && qwen.artifact == ninferno::utf8_path(artifact) &&
                  qwen.model == "ninferno_ui_test.ninferno",
              "tune: ninferno-serve spec-tune, the full artifact path kept for the page's row");
        // Gemma 4's tune needs ninferno-gemma4 beside ninferno-serve (a source build); without it
        // the request is refused with the reason, not started.
        try {
            (void)make_tune(
                options, {.artifact = ninferno::utf8_path(artifact), .engine = "gemma4", .gpu = 0});
            check(false, "tune: Gemma 4 without ninferno-gemma4 accepted");
        } catch (const std::invalid_argument&) {}
        {
            UiOptions source                = options;
            source.serve_binary             = scratch.path() / "ninferno-serve";
            std::filesystem::path gemma_bin = scratch.path() / "ninferno-gemma4";
#ifdef _WIN32
            gemma_bin += ".exe";
#endif
            std::ofstream(gemma_bin) << "x";
            const auto gemma = make_tune(
                source, {.artifact = ninferno::utf8_path(artifact), .engine = "gemma4", .gpu = 0});
            check(same_path(gemma.argv[0], gemma_bin.string()) && gemma.argv[2] == "spec-tune",
                  "tune: ninferno-gemma4 <artifact> spec-tune");
        }
        try {
            (void)make_tune(options, {.artifact = "/etc/passwd", .engine = "", .gpu = 0});
            check(false, "tune: a non-artifact accepted");
        } catch (const std::invalid_argument&) {}
    }

    LaunchRequest bad = request;
    bad.model         = "--help";
    refused(bad, "option injection as model");
    bad.model = "org/m\" --host 0.0.0.0";
    refused(bad, "a quote in the model name");
    bad.model = "org/m\n";
    refused(bad, "a newline in the model name");
    bad       = request;
    bad.quant = "Q4;rm -rf";
    refused(bad, "bad quant");
    bad      = request;
    bad.spec = "eagle9";
    refused(bad, "bad spec");
    bad           = request;
    bad.precision = "fp2";
    refused(bad, "bad precision");
    bad             = request;
    bad.activations = "fp4";
    refused(bad, "bad activations");
    {
        // A mode the user pinned is ninferno-serve's --activations; none named leaves the choice
        // to the server (no flag); the exact preset keeps exact.
        const auto value_after = [](const std::vector<std::string>& argv, const std::string& flag) {
            const auto at = std::find(argv.begin(), argv.end(), flag);
            return at == argv.end() || at + 1 == argv.end() ? std::string() : *(at + 1);
        };
        LaunchRequest serve = request;
        serve.prepare_only  = false; // a start (the request above became a prepare)
        LaunchRequest pinned = serve;
        pinned.precision.clear();
        pinned.activations = "int8";
        const auto argv    = make_launch(options, pinned).argv;
        check(value_after(argv, "--activations") == "int8" && value_after(argv, "--kv-dtype").empty(),
              "activations int8: --activations int8, the KV codec still automatic");
        LaunchRequest automatic = serve;
        automatic.precision.clear();
        check(value_after(make_launch(options, automatic).argv, "--activations").empty(),
              "no mode named: no --activations (the server's choice)");
        LaunchRequest preset = serve;
        preset.activations   = "fast";
        check(value_after(make_launch(options, preset).argv, "--activations") == "exact",
              "the exact preset keeps exact");
    }
}

void test_catalog() {
    const auto& catalog = Catalog::builtin();
    check(catalog.models().size() >= 7, "catalog has the target models");
    for (const auto& model : catalog.models()) {
        for (const auto& source : model.sources) {
            check(source.bits <= 8, model.id + ": at most 8 bits");
        }
    }
    const CatalogModel* qwen = nullptr;
    for (const auto& model : catalog.models()) {
        if (model.id == "qwen3.6-35b-a3b") { qwen = &model; }
    }
    check(qwen != nullptr, "Qwen3.6 35B listed");
    if (qwen == nullptr) { return; }

    // RTX 4090 as NVML reports it: measured numbers, GGUF preferred (no FP4).
    TargetGpu ada{.name          = "NVIDIA GeForce RTX 4090",
                  .memory_gib    = 23.99,
                  .bandwidth_gbs = 1008,
                  .fp4           = false};
    SizeTable sizes{{size_key("unsloth/Qwen3.6-35B-A3B-GGUF", "UD-Q4_K_M"), 41ULL << 29},
                    {size_key("RedHatAI/Qwen3.6-35B-A3B-NVFP4", ""), 21ULL << 30}};
    auto e = estimate(catalog, *qwen, ada, sizes);
    check(e.preferred.has_value(), "4090: something fits");
    if (e.preferred) {
        const auto& s = e.sources[*e.preferred];
        check(qwen->sources[s.source].format == "gguf", "4090 prefers GGUF");
        check(s.tps_basis == "measured" && s.tps > 300, "4090 speed is the measurement");
        check(s.size_known && s.fit != "no", "size from listing");
    }
    // RTX 5090: NVFP4 preferred.
    TargetGpu blackwell{
        .name = "NVIDIA GeForce RTX 5090", .memory_gib = 31.4, .bandwidth_gbs = 1792, .fp4 = true};
    e = estimate(catalog, *qwen, blackwell, sizes);
    check(e.preferred && qwen->sources[e.sources[*e.preferred].source].format == "nvfp4",
          "5090 prefers NVFP4");
    check(e.recommended, "5090: recommended");
    // No listing: each size is estimated from the parameters and bits (35B at 2 to 8 bits).
    e = estimate(catalog, *qwen, blackwell, SizeTable{});
    for (const auto& s : e.sources) {
        check(!s.size_known && s.size_gib > 5 && s.size_gib < 45, "size estimated from parameters");
    }
    // An unmeasured card: scaled from the nearest measured bandwidth.
    TargetGpu other{
        .name = "NVIDIA RTX A6000", .memory_gib = 47.5, .bandwidth_gbs = 768, .fp4 = false};
    e = estimate(catalog, *qwen, other, sizes);
    check(e.preferred && e.sources[*e.preferred].tps_basis.rfind("scaled from", 0) == 0,
          "scaled estimate");
    // Speculation: the 5090 (gb202) has its own profiles; the 3090 (ga102) had none of its own in
    // the registry when this was written (a later own profile makes it "own", also right).
    TargetGpu gb202     = blackwell;
    gb202.chip          = "gb202";
    gb202.profile_chain = {"gb202:170sm", "gb202", "sm120", "*"};
    const auto own      = speculation_plan("qwen3.6-35b-a3b", gb202);
    check(own.profile == "own" && own.profile_class == "gb202", "5090: own profile");
    check(std::find(own.drafters.begin(), own.drafters.end(), "dflash") != own.drafters.end(),
          "Qwen3.6 drafts with DFlash");
    TargetGpu ga102{.name = "NVIDIA GeForce RTX 3090", .memory_gib = 24, .bandwidth_gbs = 936};
    ga102.chip          = "ga102";
    ga102.profile_chain = {"ga102:82sm", "ga102", "sm86", "*", "ad102", "gb202"};
    const auto borrowed = speculation_plan("qwen3.6-35b-a3b", ga102);
    check(borrowed.profile != "none", "3090: some profile");
    check(speculation_plan("no-such-model", ga102).profile == "none", "unknown model: none");
    // Qwen4 35B-A3B: listed under its drafter registry id; a split quantization's download counts
    // its engram table (the last part, kept in host memory), so the plan's fit stands over the
    // size where it has one.
    const CatalogModel* qwen4 = nullptr;
    for (const auto& model : catalog.models()) {
        if (model.id == "qwen4-35b-a3b") { qwen4 = &model; }
    }
    check(qwen4 != nullptr, "Qwen4 35B listed");
    if (qwen4 != nullptr) {
        const auto q4spec = speculation_plan(qwen4->id, gb202);
        check(q4spec.profile == "own", "Qwen4: 5090 own profile");
        check(q4spec.drafters == std::vector<std::string>{"mtp"},
              "Qwen4: the chip names only the drafter its profiles run (MTP, not DFlash2)");
        const SizeTable q4_sizes{
            {size_key("unsloth/Qwen4-35B-A3B-GGUF", "UD-Q4_K_M"), 35'200'000'000ULL},
            {size_key("unsloth/Qwen4-35B-A3B-GGUF", "UD-IQ3_XXS"), 28'700'000'000ULL},
            {size_key("unsloth/Qwen4-35B-A3B-GGUF", "UD-IQ2_XXS"), 23'400'000'000ULL}};
        e = estimate(catalog, *qwen4, blackwell, q4_sizes);
        check(e.preferred && qwen4->sources[e.sources[*e.preferred].source].quant == "UD-IQ3_XXS",
              "Qwen4 by size alone: UD-Q4_K_M does not fit a 32 GB card");
        const PlannedFit planned = [](const CatalogSource& s) -> std::optional<std::string> {
            return s.quant == "UD-Q4_K_M" ? std::optional<std::string>("fits") : std::nullopt;
        };
        e = estimate(catalog, *qwen4, blackwell, q4_sizes, planned);
        check(e.recommended && qwen4->sources[e.sources[*e.preferred].source].quant == "UD-Q4_K_M",
              "Qwen4 by the plan: UD-Q4_K_M fits a 32 GB card");
    }
    // The profile chain takes the board's mma_slow as the device query does: a GTX 1660 SUPER on
    // TU106 (0x1F09, no tensor cores by the PCI-ID table) borrows only TU116 / TU117, an RTX 2070
    // on the same chip (0x1F07) only the tensor-core chips.
    const auto has = [](const std::vector<std::string>& chain, const char* key) {
        return std::find(chain.begin(), chain.end(), key) != chain.end();
    };
    GpuStat gtx_stat;
    gtx_stat.cc_major      = 7;
    gtx_stat.cc_minor      = 5;
    gtx_stat.pci_device_id = 0x1F09;
    gtx_stat.sms           = 22;
    const TargetGpu gtx    = target_of(gtx_stat);
    check(gtx.chip == "tu106" && has(gtx.profile_chain, "tu116") &&
              has(gtx.profile_chain, "tu117") && !has(gtx.profile_chain, "tu104") &&
              !has(gtx.profile_chain, "tu102"),
          "GTX on TU106: the profile chain borrows no tensor-core chip");
    GpuStat rtx_stat       = gtx_stat;
    rtx_stat.pci_device_id = 0x1F07;
    rtx_stat.sms           = 36;
    const TargetGpu rtx    = target_of(rtx_stat);
    check(rtx.chip == "tu106" && has(rtx.profile_chain, "tu104") &&
              !has(rtx.profile_chain, "tu116"),
          "RTX on TU106: the profile chain borrows no chip without tensor cores");

    // A 16 GB card: no listed source of Qwen3.6 35B fits, the listing's largest 2-4 bit quant
    // that does is added, and the model becomes recommended.
    TargetGpu gb203{
        .name = "NVIDIA GeForce RTX 5080", .memory_gib = 15.9, .bandwidth_gbs = 960, .fp4 = true};
    std::map<std::string, nlohmann::json> listings;
    listings["unsloth/Qwen3.6-35B-A3B-GGUF"] = nlohmann::json::array(
        {{{"quant", "UD-Q4_K_M"}, {"bytes", 22.0 * (1ULL << 30)}, {"bits", 4}, {"drafter", false}},
         {{"quant", "UD-IQ3_XXS"}, {"bytes", 12.3 * (1ULL << 30)}, {"bits", 3}, {"drafter", false}},
         {{"quant", "UD-IQ2_M"}, {"bytes", 10.7 * (1ULL << 30)}, {"bits", 2}, {"drafter", false}},
         {{"quant", "mtp-x"}, {"bytes", 1.0 * (1ULL << 30)}, {"bits", 4}, {"drafter", true}}});
    const auto fitted = with_fitting_quant(*qwen, gb203, listings);
    check(fitted.sources.size() == qwen->sources.size() + 1 &&
              fitted.sources.back().quant == "UD-IQ3_XXS",
          "16 GB: the largest fitting quant is added");
    SizeTable small_sizes = sizes;
    small_sizes[size_key("unsloth/Qwen3.6-35B-A3B-GGUF", "UD-IQ3_XXS")] =
        static_cast<std::uint64_t>(12.3 * (1ULL << 30));
    small_sizes[size_key("unsloth/Qwen3.6-35B-A3B-GGUF", "UD-Q4_K_M")] = 22ULL << 30;
    check(estimate(catalog, fitted, gb203, small_sizes).recommended, "16 GB: recommended with IQ3");
    check(with_fitting_quant(*qwen, blackwell, listings).sources.size() == qwen->sources.size(),
          "32 GB: nothing added when a source fits");
    // The plan without the weights decides where it can say: it refuses IQ3 and keeps IQ2 (the
    // weights against the budget would take IQ3), and where it cannot (nullopt) the budget stands.
    const QuantFits planned = [](const std::string&,
                                 const nlohmann::json& q) -> std::optional<bool> {
        const std::string label = q.value("quant", std::string());
        if (label == "UD-IQ3_XXS") { return false; }
        if (label == "UD-IQ2_M") { return true; }
        return std::nullopt;
    };
    const auto by_plan = with_fitting_quant(*qwen, gb203, listings, planned);
    check(by_plan.sources.size() == qwen->sources.size() + 1 &&
              by_plan.sources.back().quant == "UD-IQ2_M",
          "16 GB: the plan's fit decides which quant is added");
    const QuantFits unknown = [](const std::string&, const nlohmann::json&) -> std::optional<bool> {
        return std::nullopt;
    };
    check(with_fitting_quant(*qwen, gb203, listings, unknown).sources.back().quant == "UD-IQ3_XXS",
          "16 GB: without the plan's word the weights against the budget decide");
    // The rule's pick, where the repository is planned, is the quant the catalog adds.
    const QuantPickOf rule = [](const std::string&) -> std::optional<std::string> {
        return std::string("UD-IQ2_M");
    };
    check(with_fitting_quant(*qwen, gb203, listings, unknown, rule).sources.back().quant ==
              "UD-IQ2_M",
          "16 GB: the rule's pick is added");

    // The chat proxy names the served model when the page sends none, and keeps one it sends.
    check(first_model_id(R"({"object":"list","data":[{"id":"qwen3.5-4b","object":"model"}]})") ==
              "qwen3.5-4b",
          "first model id read");
    check(first_model_id("not json").empty() && first_model_id(R"({"data":[]})").empty(),
          "no model id from a bad or empty list");
    check(nlohmann::json::parse(with_model(R"({"messages":[]})", "m1"))["model"] == "m1",
          "the served model is named");
    check(nlohmann::json::parse(with_model(R"({"model":"x","messages":[]})", "m1"))["model"] == "x",
          "a named model is kept");
    bool not_object = false;
    try {
        (void)with_model("[1]", "m1");
    } catch (const std::invalid_argument&) { not_object = true; }
    check(not_object, "a non-object chat body refused");

    // The chat window: bundle paths, ./props from /v1/models, the artifact a serve process runs.
    check(safe_bundle_path("") && safe_bundle_path("_app/immutable/bundle.x.js") &&
              safe_bundle_path("favicon.svg"),
          "bundle paths accepted");
    check(!safe_bundle_path("../etc/passwd") && !safe_bundle_path("a/../../b") &&
              !safe_bundle_path("/etc/passwd") && !safe_bundle_path("a\\b") &&
              !safe_bundle_path("./x") && !safe_bundle_path("c:x"),
          "bundle paths outside refused");
    check(bundle_mime("a/b.js").starts_with("text/javascript") &&
              bundle_mime("i.png") == "image/png" &&
              bundle_mime("x.bin") == "application/octet-stream",
          "bundle types");
    const auto served =
        chat_model_of(R"({"object":"list","data":[{"id":"qwen3.5-4b","max_model_len":32768}]})");
    check(served.id == "qwen3.5-4b" && served.context == 32768, "chat model from /v1/models");
    ChatModel chat{.id = "qwen3.5-4b", .context = 32768, .slots = 4, .vision = true};
    const auto props = chat_props(chat);
    check(props["default_generation_settings"]["n_ctx"] == 32768 && props["total_slots"] == 4 &&
              props["modalities"]["vision"] == true && props["role"] == "model" &&
              props["model_path"] == "qwen3.5-4b",
          "chat props");
    check(!artifact_has_vision("/no/such.ninferno"), "an unreadable artifact takes no images");

    // The browser: WSL hands the page to Windows, a Linux desktop to xdg-open, no display opens none.
    {
        using ninferno::ui::BrowserHost;
        using ninferno::ui::browser_command;
        const auto host = [](std::string display, std::vector<std::string> programs, bool wsl) {
            BrowserHost h;
            h.env = [display](const char* name) {
                return std::string(name) == "DISPLAY" ? display : std::string();
            };
            h.has_program = [programs](const std::string& name) {
                return std::find(programs.begin(), programs.end(), name) != programs.end();
            };
            h.wsl = wsl;
            return h;
        };
        const std::string url = "http://localhost:8090/";
        check(browser_command(host("", {"wslview"}, true), url) ==
                      std::vector<std::string>{"wslview", url} &&
                  browser_command(host("", {"/mnt/c/Windows/System32/cmd.exe"}, true), url).at(0) ==
                      "/mnt/c/Windows/System32/cmd.exe" &&
                  browser_command(host(":0", {"xdg-open"}, false), url) ==
                      std::vector<std::string>{"xdg-open", url} &&
                  browser_command(host("", {"xdg-open"}, false), url).empty() &&
                  browser_command(host(":0", {}, false), url).empty(),
              "the browser command by host");
    }

    // My Models: names, sizes, architectures.
    {
        const auto gguf = artifact_name("Qwen3.6-35B-A3B-UD-Q4_K_M.qwen3_5_gguf.ninferno");
        check(gguf.stem == "Qwen3.6-35B-A3B-UD-Q4_K_M" && gguf.recipe == "qwen3_5_gguf" &&
                  gguf.quant == "UD-Q4_K_M",
              "artifact name: GGUF conversion");
        const auto native = artifact_name("qwen3_5_4b_nvfp4.ninferno");
        check(native.stem == "qwen3_5_4b_nvfp4" && native.recipe.empty() && native.quant == "NVFP4",
              "artifact name: a native checkpoint's");
        const auto dotted = artifact_name("Qwen3.5-9B-Q8_0.ninferno");
        check(dotted.stem == "Qwen3.5-9B-Q8_0" && dotted.recipe.empty() && dotted.quant == "Q8_0",
              "artifact name: a dot inside the stem is not a recipe");
        check(artifact_name("qwen3_8_27b_nvfp4_dflash2_v3.ninferno").quant == "NVFP4" &&
                  artifact_name("qwen3_6_35b_a3b_v3.ninferno").quant.empty(),
              "artifact name: a native artifact's format by name");
        check(params_label("unsloth/Qwen3.6-35B-A3B-GGUF") == "35B-A3B" &&
                  params_label("gemma-4-26B-A4B-it-qat") == "26B-A4B" &&
                  params_label("Qwen3.5-9B-Q8_0") == "9B" &&
                  params_label("gpt-oss-20b-MXFP4") == "20B" && params_label("Qwen3.5").empty() &&
                  params_label("qwen3_6_35b_a3b_v3") == "35B-A3B",
              "params labels");
        check(short_architecture("Qwen3_5MoeForCausalLM") == "qwen3_5moe" &&
                  short_architecture("Gemma4ForConditionalGeneration") == "gemma4" &&
                  short_architecture("NemotronHForCausalLM") == "nemotronh",
              "short architectures");
    }
    // Only converted files under the hub cache's ninferno/ or a models dir may be deleted.
    {
        namespace fs = std::filesystem;
        const auto root =
            fs::temp_directory_path() / ("ninferno_ui_del_" + std::to_string(::getpid()));
        fs::create_directories(root / "hub/models--org--m/ninferno/abc");
        fs::create_directories(root / "hub/models--org--m/snapshots/abc");
        fs::create_directories(root / "models/x");
        for (const auto& f :
             {root / "hub/models--org--m/ninferno/abc/m.ninferno",
              root / "hub/models--org--m/snapshots/abc/m.ninferno", root / "models/x/a.ninferno",
              root / "outside.ninferno", root / "models/x/a.gguf"}) {
            std::ofstream(f) << "x";
        }
        const std::vector<fs::path> dirs{root / "models"};
        check(deletable_artifact(root / "hub/models--org--m/ninferno/abc/m.ninferno", root / "hub",
                                 dirs) &&
                  deletable_artifact(root / "models/x/a.ninferno", root / "hub", dirs),
              "converted files deletable");
        check(!deletable_artifact(root / "hub/models--org--m/snapshots/abc/m.ninferno", root / "hub",
                                  dirs) &&
                  !deletable_artifact(root / "outside.ninferno", root / "hub", dirs) &&
                  !deletable_artifact(root / "models/x/a.gguf", root / "hub", dirs) &&
                  !deletable_artifact(root / "models/x/missing.ninferno", root / "hub", dirs),
              "anything else is not");
        // An epoch's tree (ninferno-r<N>/, #1398) is the hub cache's too; a newer release's is not
        // this build's to delete.
        const auto epoch = [&](int n) {
            const auto dir =
                root / "hub/models--org--m" / ("ninferno-r" + std::to_string(n)) / "abc";
            fs::create_directories(dir);
            std::ofstream(dir / "m.ninferno") << "x";
            return dir / "m.ninferno";
        };
        check(
            deletable_artifact(epoch(ninferno::convert::kCacheEpoch), root / "hub", dirs) &&
                !deletable_artifact(epoch(ninferno::convert::kCacheEpoch + 1), root / "hub", dirs),
            "an epoch's conversion is deletable, a newer release's is not");
        fs::remove_all(root);
    }
    // A converted model whose download was removed is found at its ref's commit, by quantization.
    {
        namespace fs = std::filesystem;
        const auto root =
            fs::temp_directory_path() / ("ninferno_ui_kept_" + std::to_string(::getpid()));
        const auto repo = root / "models--org--m-GGUF";
        fs::create_directories(repo / "refs");
        fs::create_directories(repo / "ninferno/c0ffee");
        std::ofstream(repo / "refs/main") << "c0ffee\n";
        for (const char* name : {"m-Q4_K_M.qwen3_5_bf16.ninferno", "m-Q8_0.qwen3_5_bf16.ninferno",
                                 "m-UD-Q4_K_M.qwen3_5_bf16.ninferno"}) {
            std::ofstream(repo / "ninferno/c0ffee" / name) << "x";
            std::ofstream(repo / "ninferno/c0ffee" / (std::string(name) + ".conversion.json"))
                << "{}";
        }
        std::ofstream(repo / "ninferno/c0ffee/m-IQ2_XXS.qwen3_5_bf16.ninferno") << "x"; // unfinished
        using ninferno::convert::kept_artifact;
        const auto q4 = kept_artifact(root, "org/m-GGUF", "", "q4_k_m", "");
        check(q4 && q4->filename() == "m-Q4_K_M.qwen3_5_bf16.ninferno" &&
                  kept_artifact(root, "org/m-GGUF", "main", "8bit", "qwen3_5_bf16") &&
                  kept_artifact(root, "org/m-GGUF", "", "8bit", "")->filename() ==
                      "m-Q8_0.qwen3_5_bf16.ninferno",
              "a kept artifact by label and by width");
        // A label inside another (Q4_K_M of UD-Q4_K_M): the conversion whose own label it is.
        const auto ud = kept_artifact(root, "org/m-GGUF", "", "UD-Q4_K_M", "");
        check(ud && ud->filename() == "m-UD-Q4_K_M.qwen3_5_bf16.ninferno",
              "a kept artifact by its exact label beside a longer one");
        // The same of --vision conversions (<gguf-stem>.vision.<recipe>).
        const auto vision = root / "models--org--v-GGUF";
        fs::create_directories(vision / "refs");
        fs::create_directories(vision / "ninferno/c0ffee");
        std::ofstream(vision / "refs/main") << "c0ffee\n";
        for (const char* name : {"v-Q4_K_M.vision.qwen3_5_bf16.ninferno",
                                 "v-UD-Q4_K_M.vision.qwen3_5_bf16.ninferno"}) {
            std::ofstream(vision / "ninferno/c0ffee" / name) << "x";
            std::ofstream(vision / "ninferno/c0ffee" / (std::string(name) + ".conversion.json"))
                << "{}";
        }
        const auto vq4 = kept_artifact(root, "org/v-GGUF", "", "Q4_K_M", "");
        check(vq4 && vq4->filename() == "v-Q4_K_M.vision.qwen3_5_bf16.ninferno",
              "a kept --vision artifact by its exact label beside a longer one");
        check(!kept_artifact(root, "org/m-GGUF", "", "", "") &&
                  !kept_artifact(root, "org/m-GGUF", "", "IQ2_XXS", "") &&
                  !kept_artifact(root, "org/m-GGUF", "", "Q4_K_M", "other_recipe") &&
                  !kept_artifact(root, "org/m-GGUF", "dev", "Q4_K_M", "") &&
                  !kept_artifact(root, "org/other", "", "Q4_K_M", ""),
              "no kept artifact: two match, unfinished, another recipe, ref or repository");
        // The user kept this conversion while the hub named another commit: until it moves again.
        using ninferno::convert::accept_converted;
        using ninferno::convert::converted_accepted;
        const auto commit_dir = repo / "ninferno/c0ffee";
        check(!converted_accepted(commit_dir, "main", "d00d"), "nothing kept yet");
        accept_converted(commit_dir, "main", "d00d");
        check(converted_accepted(commit_dir, "main", "d00d") &&
                  !converted_accepted(commit_dir, "main", "beef") &&
                  !converted_accepted(commit_dir, "dev", "d00d"),
              "kept for that ref and hub commit only");
        // A conversion that carries drafters (a companion component, or a manifest beside it, as
        // --with-drafters wrote them) is started with them: the plan counts them.
        using ninferno::convert::cached_conversion_has_drafters;
        std::ofstream(repo / "ninferno/c0ffee/m-Q4_K_M.qwen3_5_bf16.ninferno.conversion.json")
            << R"({"components": {"text": {}, "mtp": {}, "dflash": {}}})";
        std::ofstream(repo / "ninferno/c0ffee/m-Q8_0.qwen3_5_bf16.ninferno.conversion.json")
            << R"({"components": {"text": {}, "mtp": {}, "vision": {}}})";
        check(cached_conversion_has_drafters(root, "org/m-GGUF", "", "Q4_K_M") &&
                  !cached_conversion_has_drafters(root, "org/m-GGUF", "", "Q8_0") &&
                  !cached_conversion_has_drafters(root, "org/m-GGUF", "", "UD-Q4_K_M") &&
                  !cached_conversion_has_drafters(root, "org/m-GGUF", "", "IQ2_XXS") &&
                  !cached_conversion_has_drafters(root, "org/m-GGUF", "dev", "Q4_K_M") &&
                  !cached_conversion_has_drafters(root, "org/m-GGUF", "", ""),
              "a conversion with a companion drafter; its own MTP and vision are no drafters");
        // A manifest of this artifact with a drafter still there (the start serves it); a failed
        // one, one whose artifact is gone, or another artifact's manifest: none.
        std::ofstream(repo / "ninferno/c0ffee/m-Q8_0.qwen3_5_bf16.ninferno.conversion.json")
            << R"({"artifact_id": "a8", "components": {"text": {}, "mtp": {}}})";
        const auto assistant = repo / "ninferno/c0ffee/assistant.ninferno";
        const auto manifest  = [&](const std::string& id, const std::string& status) {
            std::ofstream(repo / "ninferno/c0ffee/m-Q8_0.qwen3_5_bf16.ninferno.speculation.json")
                << R"({"schema": 1, "target": {"artifact_id": ")" << id
                << R"("}, "drafters": [{"name": "mtp", "kind": "mtp", "component": "mtp", "status": "embedded"},
                   {"name": "assistant", "kind": "gemma4_assistant", "status": ")"
                << status << R"(", "artifact": ")" << assistant.generic_string() << R"("}]})";
        };
        std::ofstream(assistant) << "x";
        manifest("a8", "attached");
        check(cached_conversion_has_drafters(root, "org/m-GGUF", "", "Q8_0"),
              "a conversion with a usable drafter attached beside it");
        manifest("a8", "failed: no network");
        check(!cached_conversion_has_drafters(root, "org/m-GGUF", "", "Q8_0"),
              "a manifest whose separate drafter failed (its MTP layers are no drafter)");
        manifest("other", "attached");
        check(!cached_conversion_has_drafters(root, "org/m-GGUF", "", "Q8_0"),
              "another artifact's manifest");
        manifest("a8", "attached");
        fs::remove(assistant);
        check(!cached_conversion_has_drafters(root, "org/m-GGUF", "", "Q8_0"),
              "a manifest whose drafter artifact is gone");
        // What the rule reads, stamped: an attached drafter, the commits downloaded, a ref.
        {
            using ninferno::convert::conversions_stamp;
            const auto before = conversions_stamp(root, "org/m-GGUF");
            check(conversions_stamp(root, "org/m-GGUF") == before, "a stamp of the same cache");
            std::ofstream(assistant) << "x";
            const auto attached = conversions_stamp(root, "org/m-GGUF");
            fs::create_directories(repo / "snapshots/c0ffee");
            const auto downloaded = conversions_stamp(root, "org/m-GGUF");
            std::ofstream(repo / "refs/dev") << "c0ffee\n";
            const auto moved = conversions_stamp(root, "org/m-GGUF");
            check(attached != before && downloaded != attached && moved != downloaded,
                  "a drafter, a download and a ref each change the stamp");
            fs::remove_all(repo / "snapshots");
            fs::remove(repo / "refs/dev");
            fs::remove(assistant);
            check(conversions_stamp(root, "org/m-GGUF") == before, "and back");
        }
        // The conversion the start takes: its --vision kind, its recipe.
        const auto write = [&](const std::string& name, const char* components) {
            std::ofstream(repo / "ninferno/c0ffee" / name) << "x";
            std::ofstream(repo / "ninferno/c0ffee" / (name + ".conversion.json"))
                << "{\"components\": {" << components << "}}";
        };
        write("m-Q6_K.qwen3_5_bf16.ninferno", R"("text": {}, "mtp": {})");
        write("m-Q6_K.vision.qwen3_5_bf16.ninferno", R"("text": {}, "vision": {}, "dflash": {})");
        write("m-Q5_K_M.qwen3_5_bf16.ninferno", R"("text": {}, "dflash": {})");
        write("m-Q5_K_M.qwen3_5_q8.ninferno", R"("text": {})");
        check(!cached_conversion_has_drafters(root, "org/m-GGUF", "", "Q6_K") &&
                  cached_conversion_has_drafters(root, "org/m-GGUF", "", "Q6_K", "", true),
              "the text conversion without --vision, the --vision one with it");
        check(cached_conversion_has_drafters(root, "org/m-GGUF", "", "Q4_K_M", "", true),
              "--vision without a --vision conversion: the text one (no projector)");
        check(!cached_conversion_has_drafters(root, "org/m-GGUF", "", "Q5_K_M") &&
                  cached_conversion_has_drafters(root, "org/m-GGUF", "", "Q5_K_M", "qwen3_5_bf16") &&
                  !cached_conversion_has_drafters(root, "org/m-GGUF", "", "Q5_K_M", "qwen3_5_q8"),
              "the named recipe's conversion; two recipes unnamed: what both carry");
        fs::create_directories(repo / "snapshots/c0ffee");
        check(!kept_artifact(root, "org/m-GGUF", "", "Q4_K_M", ""),
              "with its download still there, the usual path asks the hub");
        // Its download there, an older conversion revision is converted again (text only without
        // --with-drafters): no drafters; one of the current revision keeps them.
        check(!cached_conversion_has_drafters(root, "org/m-GGUF", "", "Q4_K_M"),
              "an older revision with its download there is converted again");
        std::ofstream(repo / "ninferno/c0ffee/m-Q4_K_M.qwen3_5_bf16.ninferno.revision") << "5\n";
        check(cached_conversion_has_drafters(root, "org/m-GGUF", "", "Q4_K_M"),
              "a current conversion's drafters, its download there");
        fs::remove_all(root);
    }
    // A prepare that downloads a moved branch's new commit and removes the old conversion; only a
    // prepare does.
    {
        UiOptions refetch_options;
        refetch_options.serve_binary = "ninferno-serve";
        LaunchRequest refetch;
        refetch.model        = "org/m-GGUF";
        refetch.quant        = "Q4_K_M";
        refetch.prepare_only = true;
        refetch.refetch      = true;
        refetch.gpu          = -1;
        const auto argv      = make_launch(refetch_options, refetch).argv;
        check(std::find(argv.begin(), argv.end(), "--refetch") != argv.end() &&
                  std::find(argv.begin(), argv.end(), "--prepare-only") != argv.end(),
              "a refetch prepare");
        refetch.recipe          = "qwen3_5_q8";
        const auto with_recipe  = make_launch(refetch_options, refetch).argv;
        const auto recipe_flag  = std::find(with_recipe.begin(), with_recipe.end(), "--recipe");
        check(recipe_flag != with_recipe.end() && recipe_flag + 1 != with_recipe.end() &&
                  recipe_flag[1] == "qwen3_5_q8",
              "a refetch keeps the replaced artifact's recipe");
        refetch.prepare_only = false;
        bool refused         = false;
        try {
            (void)make_launch(refetch_options, refetch);
        } catch (const std::invalid_argument&) { refused = true; }
        check(refused, "a serve start does not refetch");
        refetch.prepare_only  = true;
        refetch.keep_replaced = true;
        const auto kept       = make_launch(refetch_options, refetch).argv;
        check(std::find(kept.begin(), kept.end(), "--keep-replaced") != kept.end(),
              "ninferno-ui's update keeps the replaced conversion for itself to remove");
        check(std::find(kept.begin(), kept.end(), "--vision") == kept.end(),
              "a text conversion's refetch stays text");
        refetch.vision        = true;
        const auto with_vision = make_launch(refetch_options, refetch).argv;
        check(std::find(with_vision.begin(), with_vision.end(), "--vision") != with_vision.end(),
              "a Vision conversion's refetch keeps its Vision encoder");
        refetch.vision = false;
        check(std::find(with_vision.begin(), with_vision.end(), "--round-tiny-scales") ==
                  with_vision.end(),
              "a conversion rounds no tiny scales unless asked");
        // A refused prepare again as it was (refetch, the replaced artifact's recipe), the flag
        // added once.
        refetch.vision         = true;
        const auto prepare      = make_launch(refetch_options, refetch);
        const auto rounded      = with_tiny_scales_rounded(prepare, 0);
        const auto once         = with_tiny_scales_rounded(rounded, 0);
        check(rounded.argv.size() == prepare.argv.size() + 1 &&
                  std::equal(prepare.argv.begin(), prepare.argv.end(), rounded.argv.begin()) &&
                  rounded.argv.back() == "--round-tiny-scales" && once.argv == rounded.argv,
              "a refused prepare retried as it was, with --round-tiny-scales");
        refetch.vision = false;
        refetch.refetch = false;
        refused         = false;
        try {
            (void)make_launch(refetch_options, refetch);
        } catch (const std::invalid_argument&) { refused = true; }
        check(refused, "keep_replaced only with a refetch");
    }
    // The Vision projector a start fetches and the plan charges: one choice from the listing, every
    // part of a split one.
    {
        using ninferno::convert::best_projector;
        using Names = std::vector<std::string>;
        check(best_projector({"m-Q4_K_M.gguf", "mmproj-F16.gguf", "mmproj-model-bf16.gguf",
                              "mmproj-F32.gguf"}) == Names{"mmproj-model-bf16.gguf"} &&
                  best_projector({"mmproj-F16.gguf", "mmproj-F32.gguf"}) ==
                      Names{"mmproj-F32.gguf"} &&
                  best_projector({"sub/mmproj-b.gguf", "sub/mmproj-a.gguf"}) ==
                      Names{"sub/mmproj-a.gguf"} &&
                  best_projector({"mmproj-BF16-00002-of-00002.gguf", "mmproj-F16.gguf",
                                  "mmproj-BF16-00001-of-00002.gguf"}) ==
                      Names{"mmproj-BF16-00001-of-00002.gguf", "mmproj-BF16-00002-of-00002.gguf"} &&
                  best_projector({"m-Q4_K_M.gguf", "README.md"}).empty(),
              "the projector: BF16, F32, F16, then any; ties to the first name; all its parts");
    }
    // What the page reads of a model's KV, from the plan's facts (their own tests cover the
    // geometry): a dense GGUF, a config's full layers with their own key size, latent attention and
    // an unread shape unknown, and nothing without facts.
    {
        namespace pr      = ninferno::product;
        const auto basis  = ninferno::runtime::WeightBasis::Unknown;
        const auto dense  = pr::plan_facts_of_gguf_metadata(
            {{"general.architecture", "llama"},  {"llama.block_count", 32},
             {"llama.context_length", 131072},   {"llama.embedding_length", 4096},
             {"llama.attention.head_count", 32}, {"llama.attention.head_count_kv", 8}},
            0);
        const auto kv = kv_summary(&dense);
        check(kv["known"] == true && kv["architecture"] == "llama" && kv["kv_head_dim"] == 128 &&
                  kv["native_context"] == 131072,
              "a dense stack's KV: its key size and context");
        const auto global = pr::plan_facts_of_config({{"architectures", {"Gemma4ForCausalLM"}},
                                                      {"num_hidden_layers", 2},
                                                      {"num_attention_heads", 16},
                                                      {"num_key_value_heads", 8},
                                                      {"head_dim", 256},
                                                      {"global_head_dim", 512},
                                                      {"num_global_key_value_heads", 2},
                                                      {"sliding_window", 1024},
                                                      {"max_position_embeddings", 262144},
                                                      {"layer_types",
                                                       {"sliding_attention", "full_attention"}}},
                                                     0, basis);
        check(kv_summary(&global)["kv_head_dim"] == 512 &&
                  kv_summary(&global)["architecture"] == "Gemma4ForCausalLM",
              "the full layers' own key size");
        const auto latent = pr::plan_facts_of_config({{"num_hidden_layers", 2},
                                                      {"num_attention_heads", 16},
                                                      {"head_dim", 128},
                                                      {"kv_lora_rank", 512}},
                                                     0, basis);
        const auto unread = pr::plan_facts_of_gguf_metadata({{"general.architecture", "x"}}, 0);
        check(kv_summary(&latent)["known"] == false && kv_summary(&unread)["known"] == false &&
                  kv_summary(&unread)["architecture"] == "x",
              "latent attention and an unread shape: KV unknown");
        check(kv_summary(nullptr)["known"] == false && kv_summary(nullptr)["architecture"] == "",
              "no facts");
    }

    // Parallel requests reach ninferno-serve as --max-concurrency.
    {
        UiOptions launch_options;
        launch_options.serve_binary = "/opt/ninferno/ninferno-serve";
        LaunchRequest conc;
        conc.model           = "org/name";
        conc.port            = 8101;
        conc.max_concurrency = 4;
        const auto argv      = make_launch(launch_options, conc).argv;
        const auto at        = std::find(argv.begin(), argv.end(), "--max-concurrency");
        check(at != argv.end() && at + 1 != argv.end() && *(at + 1) == "4",
              "--max-concurrency passed");
        conc.max_concurrency = 65;
        bool refused         = false;
        try {
            (void)make_launch(launch_options, conc);
        } catch (const std::invalid_argument&) { refused = true; }
        check(refused, "max_concurrency above 64 refused");
    }

    // A small card: does not fit, not recommended.
    TargetGpu small{
        .name = "NVIDIA GeForce RTX 4060", .memory_gib = 7.6, .bandwidth_gbs = 272, .fp4 = false};
    e = estimate(catalog, *qwen, small, sizes);
    check(!e.recommended && !e.preferred.has_value(), "8 GB: 35B does not fit");
}

// Which compute modes and holders take no new process (GpuStat::refusal_now), and the MPS
// server's name: pure checks, on every platform (#891).
void test_refusal_now() {
    GpuStat free_card;
    free_card.compute_mode = 3;
    check(free_card.refusal_now().empty(), "an exclusive card no process holds takes a new one");
    free_card.compute_mode = 2;
    check(!free_card.refusal_now().empty(), "a prohibited card takes no new process");
    free_card.compute_mode = 0;
    free_card.processes    = {{1, 0}};
    check(free_card.refusal_now().empty(), "a default-mode card in use takes another process");
    free_card.compute_mode = 3;
    check(!free_card.refusal_now().empty(), "an exclusive card a process holds takes no other");
    free_card.processes = {{1, 0, true}};
    check(free_card.refusal_now().empty(),
          "an exclusive card an MPS server holds takes an MPS client");
    free_card.compute_mode = 1;
    check(!free_card.refusal_now().empty(), "an exclusive-thread card is refused even under MPS");
    // The hold's class (a kept `now` answers while it holds, #1147): another holder of a held card
    // is the same class; held or free, a mode change and an MPS server are not.
    GpuStat a, b;
    a.compute_mode = b.compute_mode = 3;
    a.processes                     = {{1, 0}};
    b.processes                     = {{2, 0}};
    check(a.hold_class() == b.hold_class() && a.refusal_now() != b.refusal_now(),
          "a new holder of a held exclusive card keeps the hold class");
    b.processes.clear();
    check(a.hold_class() != b.hold_class(), "held and free are two classes");
    b.processes = {{2, 0, true}};
    check(a.hold_class() != b.hold_class(), "an MPS server's hold is its own class");
    b.compute_mode = 0;
    a.compute_mode = 2;
    check(a.hold_class() == "2" && b.hold_class() == "0",
          "the default and prohibited modes are classes by the mode alone");
    GpuStat held;
    held.compute_mode = 3;
    held.processes    = {{7, 0}};
    check(held.refusal_now("your running model").find("your running model (process 7) holds it") !=
              std::string::npos,
          "a holder that is this UI's child is named, its pid beside the name");
    check(ninferno::ui::is_mps_server("/usr/bin/nvidia-cuda-mps-server") &&
              ninferno::ui::is_mps_server("C:\\x\\nvidia-cuda-mps-server.exe") &&
              ninferno::ui::is_mps_server("nvidia-cuda-mps-server") &&
              !ninferno::ui::is_mps_server("/usr/bin/nvidia-cuda-mps-control") &&
              !ninferno::ui::is_mps_server("python"),
          "the MPS server is told by its executable's name");
}

#ifndef _WIN32
// #843: the plan of a local artifact is ninferno-serve's own (--plan --no-load --plan-idle, its
// workspace the start's planner's), with the ask's flags and the GPU bound; a serve that ran and
// gave no document is no plan; the in-process plan only when no serve is beside the UI.
void test_artifact_plan_via_serve() {
    namespace fs = std::filesystem;
    const auto root =
        fs::temp_directory_path() / ("ninferno_ui_serve_plan_" + std::to_string(::getpid()));
    fs::remove_all(root);
    fs::create_directories(root);
    // A readable artifact (/api/local lists only those), found through --models-dir.
    const ninferno::test::artifact_fixture::Fixture fixture;
    fixture.write();
    const fs::path artifact = fixture.entry;
    const fs::path args     = root / "args.txt";
    const auto script       = [&](const fs::path& path, const std::string& body) {
        std::ofstream(path) << "#!/bin/sh\nprintf '%s\\n' \"$@\" \"gpu=$CUDA_VISIBLE_DEVICES\" > '"
                            << args.string() << "'\n"
                            << body;
        fs::permissions(path, fs::perms::owner_all);
    };
    // A plan that does not fit (exit 2) still prints its document; a log line on stderr beside it.
    script(root / "serve-plan",
           "echo 'note | a line on stderr' >&2\n"
           "printf '{\\n \"schema\": \"ninferno-dry-plan/1\",\\n \"source\": \"serve\",\\n"
           " \"now\": {\\n  \"fits\": false\\n }\\n}\\n'\nexit 2\n");
    script(root / "serve-refuses", "echo 'error: no' >&2\nexit 1\n");
    script(root / "serve-garbled", "echo 'not a plan'\nexit 0\n");

    struct NoGpu final : GpuSource {
        std::vector<GpuStat> snapshot() override { return {}; }

        std::string error() const override { return {}; }
    };

    const auto plan = [&](const fs::path& serve, const std::string& extra,
                          const std::string& gpu = "0") {
        UiOptions options;
        options.offline      = true;
        options.serve_binary = serve;
        options.hub_cache    = root / "hub";
        options.model_dirs   = {fixture.directory};
        App app(options, std::make_unique<NoGpu>());
        httplib::Server server;
        app.install(server);
        const int port = server.bind_to_any_port("127.0.0.1");
        std::thread thread([&] { server.listen_after_bind(); });
        server.wait_until_ready();
        httplib::Client client("127.0.0.1", port);
        auto res = client.Get("/api/plan?gpu=" + gpu + "&par=2&ctx=8192" + extra +
                              "&artifact=" + httplib::encode_query_component(artifact.string()));
        std::pair<int, std::string> out{res ? res->status : 0, res ? res->body : std::string()};
        server.stop();
        thread.join();
        return out;
    };
    auto [status, body] = plan(root / "serve-plan", "&precision=exact");
    check(status == 200, "the plan of a local artifact answers: " + body);
    const auto doc = nlohmann::json::parse(body, nullptr, false);
    check(doc.is_object() && doc.value("source", "") == "serve" && doc.contains("now"),
          "it is serve's document, its \"now\" with it");
    std::ifstream in(args);
    std::vector<std::string> argv;
    for (std::string line; std::getline(in, line);) { argv.push_back(line); }
    const std::vector<std::string> want = {artifact.string(),
                                           "--plan",
                                           "--no-load",
                                           "--plan-idle",
                                           "--json",
                                           "--log-level",
                                           "critical",
                                           "--max-concurrency",
                                           "2",
                                           "--max-context",
                                           "8192",
                                           "--kv-dtype",
                                           "bf16",
                                           "--activations",
                                           "exact",
                                           "--spec",
                                           "auto",
                                           "gpu=0"};
    check(argv == want, "serve plans the ask a start passes, on the GPU asked for");
    // #891 item 2: the other flags of the ask. int8 KV without exact precision, fast activations
    // and no speculation pass as asked; an ask that pins neither the KV nor the activations
    // passes neither flag (serve decides them as a start does).
    const auto args_of = [&] {
        std::ifstream file(args);
        std::vector<std::string> out;
        for (std::string line; std::getline(file, line);) { out.push_back(line); }
        return out;
    };
    fs::remove(args); // a stale file would read as this call's
    std::tie(status, body) = plan(root / "serve-plan", "&kv=int8&act=fast&spec=none");
    const std::vector<std::string> pinned = {artifact.string(),
                                             "--plan",
                                             "--no-load",
                                             "--plan-idle",
                                             "--json",
                                             "--log-level",
                                             "critical",
                                             "--max-concurrency",
                                             "2",
                                             "--max-context",
                                             "8192",
                                             "--kv-dtype",
                                             "int8",
                                             "--activations",
                                             "fast",
                                             "--spec",
                                             "none",
                                             "gpu=0"};
    check(status == 200 && args_of() == pinned,
          "kv=int8, act=fast and spec=none reach serve as asked: " + body);
    fs::remove(args); // a stale file would read as this call's
    std::tie(status, body)                  = plan(root / "serve-plan", "&kv=auto&act=auto");
    const std::vector<std::string> unpinned = {artifact.string(),
                                               "--plan",
                                               "--no-load",
                                               "--plan-idle",
                                               "--json",
                                               "--log-level",
                                               "critical",
                                               "--max-concurrency",
                                               "2",
                                               "--max-context",
                                               "8192",
                                               "--spec",
                                               "auto",
                                               "gpu=0"};
    check(status == 200 && args_of() == unpinned,
          "an ask that pins neither the KV nor the activations passes neither flag: " + body);

    // serve refuses: its refusal is the answer, with its last line, never the formula's plan.
    std::tie(status, body) = plan(root / "serve-refuses", "");
    check(status == 502 && body.find("refused (exit 1): error: no") != std::string::npos,
          "serve's refusal is the plan's: " + body);
    // serve exits 0 without a document: no plan, said so.
    std::tie(status, body) = plan(root / "serve-garbled", "");
    check(status == 502 && body.find("no ninferno-dry-plan/1 document") != std::string::npos,
          "a serve without a document gives no plan: " + body);
    // No serve beside the UI: the plan here answers (here: no GPU 0 to plan for).
    std::tie(status, body) = plan(root / "no-such-serve", "");
    check(status == 502 && body.find("no GPU 0") != std::string::npos,
          "without serve the plan here answers: " + body);
    // A serve that cannot be executed (no execute bit: the child's execve fails) is no serve.
    std::ofstream(root / "serve-noexec") << "#!/bin/sh\nexit 0\n";
    fs::permissions(root / "serve-noexec", fs::perms::owner_read | fs::perms::owner_write);
    std::tie(status, body) = plan(root / "serve-noexec", "");
    check(status == 502 && body.find("no GPU 0") != std::string::npos,
          "a serve that cannot run: the plan here answers: " + body);
    // A negative GPU is refused before any child runs.
    std::tie(status, body) = plan(root / "serve-plan", "", "-1");
    check(status == 400 && body.find("no GPU -1") != std::string::npos,
          "gpu -1 is refused: " + body);
    // A card NVML reads: its free memory goes to serve (--plan-free-now), for a card too busy to
    // open a context (#891).
    {
        struct OneGpu final : GpuSource {
            std::vector<GpuStat> snapshot() override {
                GpuStat g;
                g.index        = 0;
                g.uuid         = "GPU-test-uuid";
                g.name         = "NVIDIA GeForce RTX 4090";
                g.memory_total = 24ULL << 30;
                g.memory_free  = 3ULL << 30;
                g.cc_major     = 8;
                g.cc_minor     = 9;
                return {g};
            }

            std::string error() const override { return {}; }
        };

        UiOptions options;
        options.offline      = true;
        options.serve_binary = root / "serve-plan";
        options.model_dirs   = {fixture.directory};
        App app(options, std::make_unique<OneGpu>());
        httplib::Server server;
        app.install(server);
        const int port = server.bind_to_any_port("127.0.0.1");
        std::thread thread([&] { server.listen_after_bind(); });
        server.wait_until_ready();
        httplib::Client client("127.0.0.1", port);
        auto res = client.Get("/api/plan?gpu=0&par=1&artifact=" +
                              httplib::encode_query_component(artifact.string()));
        server.stop();
        thread.join();
        check(res && res->status == 200, "the plan on a card NVML reads answers");
        std::ifstream again(args);
        std::vector<std::string> seen;
        for (std::string line; std::getline(again, line);) { seen.push_back(line); }
        const auto at = std::find(seen.begin(), seen.end(), "--plan-free-now");
        check(at != seen.end() && at + 1 != seen.end() && *(at + 1) == "3221225472",
              "serve is given NVML's free memory (--plan-free-now 3221225472)");
        check(!seen.empty() && seen.back() == "gpu=GPU-test-uuid",
              "the planner is bound to the card by NVML's UUID, not '" +
                  (seen.empty() ? std::string() : seen.back()) + "'");
    }
    // A card another process holds in an exclusive compute mode: NVML still reports its free
    // memory, and the plan here (no serve to run) says the card refuses rather than a fit (#891).
    {
        struct HeldGpu final : GpuSource {
            std::vector<GpuStat> snapshot() override {
                GpuStat g;
                g.index        = 0;
                g.name         = "NVIDIA GeForce RTX 4090";
                g.memory_total = 24ULL << 30;
                g.memory_free  = 20ULL << 30;
                g.cc_major     = 8;
                g.cc_minor     = 9;
                g.compute_mode = 3;
                g.processes    = {{4242, 1ULL << 30}};
                return {g};
            }

            std::string error() const override { return {}; }
        };

        UiOptions options;
        options.offline      = true;
        options.serve_binary = root / "serve-noexec";
        options.model_dirs   = {fixture.directory};
        App app(options, std::make_unique<HeldGpu>());
        httplib::Server server;
        app.install(server);
        const int port = server.bind_to_any_port("127.0.0.1");
        std::thread thread([&] { server.listen_after_bind(); });
        server.wait_until_ready();
        httplib::Client client("127.0.0.1", port);
        auto res = client.Get("/api/plan?gpu=0&par=1&artifact=" +
                              httplib::encode_query_component(artifact.string()));
        server.stop();
        thread.join();
        const auto doc = res && res->status == 200
                             ? nlohmann::json::parse(res->body, nullptr, false)
                             : nlohmann::json();
        check(doc.is_object() && doc.contains("now") &&
                  doc["now"].value("reason_code_now", "") == "card_refused" &&
                  doc["now"].value("fits_now", true) == false &&
                  doc["now"].value("free_now_bytes", std::uint64_t{1}) == 0 &&
                  doc["now"]["reason_params_now"].value("message", "").find("4242") !=
                      std::string::npos,
              "a held exclusive card's now is its refusal, naming the process: " +
                  (res ? res->body.substr(0, 400) : std::string("no answer")));
    }
    fs::remove_all(root);
}

// #1147: a hub read's failure is typed: the transport's (no answer, a cut connection, HTTP 408 /
// 429 / 5xx) is convert::HubTransportError, which ninferno-serve turns into its exit 75; the hub's
// own answer (a 404) is a plain error, serve's refusal.
void test_hub_transport_error_type() {
    if (std::getenv("HF_HUB_OFFLINE") != nullptr) { return; } // reads nothing offline
    httplib::Server hub;
    hub.Get(R"(/api/models/org/gone-GGUF/revision/.*)",
            [](const httplib::Request&, httplib::Response& res) { res.status = 404; });
    const int port = hub.bind_to_any_port("127.0.0.1");
    std::thread thread([&] { hub.listen_after_bind(); });
    hub.wait_until_ready();
    ninferno::convert::FetchOptions options;
    options.endpoint = "http://127.0.0.1:" + std::to_string(port);
    bool plain = false, typed = false;
    try {
        (void)ninferno::convert::fetch_model_card("org/gone-GGUF", options);
    } catch (const ninferno::convert::HubTransportError&) {
        typed = true;
    } catch (const std::runtime_error&) { plain = true; }
    check(plain && !typed, "a hub's 404 is its answer, not a transport failure");
    hub.stop();
    thread.join();
    // Nothing listens on the port now: curl cannot connect, the transport's failure.
    typed = false;
    try {
        (void)ninferno::convert::fetch_model_card("org/gone-GGUF", options);
    } catch (const ninferno::convert::HubTransportError&) { typed = true; } catch (...) {
    }
    check(typed, "a hub that does not answer is a HubTransportError");
    // An endpoint curl cannot use is the user's setting, not an outage: a plain error.
    {
        ninferno::convert::FetchOptions unusable = options;
        unusable.endpoint   = "nosuchscheme://127.0.0.1:" + std::to_string(port);
        bool plain_endpoint = false;
        std::string said_endpoint;
        try {
            (void)ninferno::convert::fetch_model_card("org/gone-GGUF", unusable);
        } catch (const ninferno::convert::HubTransportError& error) {
            said_endpoint = error.what();
        } catch (const std::runtime_error& error) {
            plain_endpoint = true;
            said_endpoint  = error.what();
        }
        // curl's own words: the call reached curl_easy_perform, not a check before it.
        check(plain_endpoint && said_endpoint.find("nsupported protocol") != std::string::npos,
              "an endpoint of an unknown scheme is a plain error: " + said_endpoint);
    }
    // The cache fallback keeps the type: a GGUF head of a model the (empty) cache does not hold,
    // the hub unreachable, is still the transport's failure (serve's --plan --no-load path).
    const std::filesystem::path cache =
        std::filesystem::temp_directory_path() / ("ninferno_ui_1147_" + std::to_string(::getpid()));
    std::filesystem::create_directories(cache);
    options.cache = cache;
    typed         = false;
    std::string said;
    try {
        (void)ninferno::convert::fetch_gguf_head("org/gone-GGUF", options, 4096);
    } catch (const ninferno::convert::HubTransportError& error) {
        typed = true;
        said  = error.what();
    } catch (const std::exception& error) { said = error.what(); }
    check(typed && said.find("no snapshot in the cache") != std::string::npos,
          "an unreachable hub with no cached snapshot is a HubTransportError: " + said);
    std::filesystem::remove_all(cache);
    check(ninferno::convert::kHubTransportExit == 75, "the transport's exit code is 75");
}

// #766: a hub row's plan is serve's own where serve reads the same hub (its MoE route and
// workspace queries are the start's): the repository at the listing's commit, the quantization
// asked for, the model named as the plan here names it. A quantization the listing lacks is
// refused before any child runs; with no serve the plan here answers.
void test_hub_plan_via_serve() {
    namespace fs = std::filesystem;
    const auto root =
        fs::temp_directory_path() / ("ninferno_ui_hub_plan_" + std::to_string(::getpid()));
    fs::remove_all(root);
    fs::create_directories(root);
    const std::string sha = "c0ffee0123456789abcdef0123456789abcdef01";
    // The stand-in hub: one GGUF quantization at `sha`.
    httplib::Server hub;
    hub.Get(R"(/api/models/org/m-GGUF/revision/.*)",
            [&](const httplib::Request&, httplib::Response& res) {
                res.set_content(
                    nlohmann::json{{"id", "org/m-GGUF"},
                                   {"sha", sha},
                                   {"siblings", {{{"rfilename", "m-Q4_K_M.gguf"}, {"size", 1000}}}}}
                        .dump(),
                    "application/json");
            });
    const int hub_port = hub.bind_to_any_port("127.0.0.1");
    std::thread hub_thread([&] { hub.listen_after_bind(); });
    hub.wait_until_ready();
    const char* old_endpoint = std::getenv("HF_ENDPOINT");
    const std::optional<std::string> kept =
        old_endpoint ? std::optional<std::string>(old_endpoint) : std::nullopt;
    ::setenv("HF_ENDPOINT", ("http://127.0.0.1:" + std::to_string(hub_port)).c_str(), 1);

    const fs::path args = root / "args.txt";
    std::ofstream(root / "serve-plan")
        << "#!/bin/sh\nprintf '%s\\n' \"$@\" > '" << args.string() << "'\necho run >> '"
        << (root / "runs.txt").string() << "'\n"
        << "printf '{\\n \"schema\": \"ninferno-dry-plan/1\",\\n \"model\": {\"source\": "
           "\"org/m-GGUF@x Q4_K_M\"},\\n \"now\": {\"fits\": true}\\n}\\n'\nexit 0\n";
    fs::permissions(root / "serve-plan", fs::perms::owner_all);

    struct NoGpu final : GpuSource {
        std::vector<GpuStat> snapshot() override { return {}; }

        std::string error() const override { return {}; }
    };

    const auto plan = [&](const fs::path& serve, const std::string& extra) {
        UiOptions options;
        options.offline      = false; // the hub answers here (HF_ENDPOINT)
        options.serve_binary = serve;
        options.hub_cache    = root / "hub";
        App app(options, std::make_unique<NoGpu>());
        httplib::Server server;
        app.install(server);
        const int port = server.bind_to_any_port("127.0.0.1");
        std::thread thread([&] { server.listen_after_bind(); });
        server.wait_until_ready();
        httplib::Client client("127.0.0.1", port);
        auto res = client.Get("/api/plan?gpu=0&par=1&ctx=4096&repo=org/m-GGUF" + extra);
        std::pair<int, std::string> out{res ? res->status : 0, res ? res->body : std::string()};
        server.stop();
        thread.join();
        return out;
    };
    const auto args_of = [&] {
        std::ifstream file(args);
        std::vector<std::string> out;
        for (std::string line; std::getline(file, line);) { out.push_back(line); }
        return out;
    };
    auto [status, body] = plan(root / "serve-plan", "&quant=Q4_K_M");
    auto doc            = nlohmann::json::parse(body, nullptr, false);
    auto argv           = args_of();
    check(status == 200 && doc.is_object() && doc.contains("now"),
          "a hub row's plan is serve's document: " + body);
    check(!argv.empty() && argv.front() == "org/m-GGUF@" + sha,
          "serve plans the repository at the listing's commit");
    check(argv.size() >= 2 && argv[argv.size() - 2] == "--quant" && argv.back() == "Q4_K_M",
          "serve plans the quantization asked for");
    check(doc.is_object() && doc["model"].value("source", "") == "org/m-GGUF:Q4_K_M",
          "the model is named as the plan here names it: " + body);
    // A repository named at a revision: serve plans it at the commit that revision listed,
    // org/m-GGUF@<sha>, never org/m-GGUF@branch@<sha>.
    fs::remove(args);
    std::tie(status, body) = plan(root / "serve-plan", "@branch&quant=Q4_K_M");
    argv                   = args_of();
    check(status == 200 && !argv.empty() && argv.front() == "org/m-GGUF@" + sha,
          "a repository at a revision is planned at its listed commit: " + body);
    fs::remove(args);
    std::tie(status, body) = plan(root / "serve-plan", "");
    argv                   = args_of();
    check(status == 200 && std::find(argv.begin(), argv.end(), "--quant") == argv.end(),
          "a table's plan passes no --quant: " + body);
    fs::remove(args);
    std::tie(status, body) = plan(root / "serve-plan", "&quant=Q8_0");
    check(status == 400 && body.find("no quant Q8_0") != std::string::npos && !fs::exists(args),
          "a quantization the listing lacks is refused before serve runs: " + body);
    // No serve beside the UI: the plan here answers (here: no GPU 0 to plan for).
    std::tie(status, body) = plan(root / "no-such-serve", "");
    check(status == 502 && body.find("no GPU 0") != std::string::npos,
          "without serve the plan here answers: " + body);
    // serve refuses the model: its refusal is the plan's (a start would refuse as it does), with
    // its last line; a failure for want of the hub falls back to the plan here, naming it.
    std::ofstream(root / "serve-refuses")
        << "#!/bin/sh\necho 'error: cannot be run: no' >&2\nexit 1\n";
    fs::permissions(root / "serve-refuses", fs::perms::owner_all);
    std::tie(status, body) = plan(root / "serve-refuses", "");
    check(status == 502 && body.find("cannot be run: no") != std::string::npos,
          "serve's refusal of a hub row is the plan's: " + body);
    std::ofstream(root / "serve-offline")
        << "#!/bin/sh\necho 'error: org/m-GGUF: can'\"'\"'t reach the hub' >&2\nexit 75\n";
    fs::permissions(root / "serve-offline", fs::perms::owner_all);
    std::tie(status, body) = plan(root / "serve-offline", "");
    check(status == 502 && body.find("no GPU 0") != std::string::npos &&
              body.find("ninferno-serve --plan failed") != std::string::npos,
          "serve without the hub: the plan here answers, naming serve's failure: " + body);
    // A permanent HTTP status from serve's hub read (the revision lacks the file) is its refusal,
    // not a transport failure: no estimate here.
    std::ofstream(root / "serve-404")
        << "#!/bin/sh\necho 'error: org/m-GGUF: m-Q4_K_M.gguf: HTTP 404' >&2\nexit 1\n";
    fs::permissions(root / "serve-404", fs::perms::owner_all);
    std::tie(status, body) = plan(root / "serve-404", "");
    check(status == 502 && body.find("HTTP 404") != std::string::npos &&
              body.find("ninferno-serve --plan failed") == std::string::npos,
          "serve's HTTP 404 is the plan's refusal: " + body);
    std::ofstream(root / "serve-503")
        << "#!/bin/sh\necho 'error: org/m-GGUF: HTTP 503' >&2\nexit 75\n";
    fs::permissions(root / "serve-503", fs::perms::owner_all);
    std::tie(status, body) = plan(root / "serve-503", "");
    check(status == 502 && body.find("ninferno-serve --plan failed") != std::string::npos,
          "serve's HTTP 503 is a transport failure: the plan here answers: " + body);
    // The words of the last line decide nothing: a refusal that names "SSL" or "curl" (a file,
    // a repository) is still a refusal; only serve's exit 75 is a transport failure.
    std::ofstream(root / "serve-words")
        << "#!/bin/sh\necho 'error: org/curl-SSL-GGUF: cannot be run: no' >&2\nexit 1\n";
    fs::permissions(root / "serve-words", fs::perms::owner_all);
    std::tie(status, body) = plan(root / "serve-words", "");
    check(status == 502 && body.find("cannot be run: no") != std::string::npos &&
              body.find("ninferno-serve --plan failed") == std::string::npos,
          "a refusal naming SSL / curl is serve's refusal: " + body);
    // One serve run a plan key: the page asks again at every move of the free memory.
    {
        fs::remove(root / "runs.txt");
        UiOptions options;
        options.serve_binary = root / "serve-plan";
        options.hub_cache    = root / "hub";
        App app(options, std::make_unique<NoGpu>());
        httplib::Server server;
        app.install(server);
        const int port = server.bind_to_any_port("127.0.0.1");
        std::thread thread([&] { server.listen_after_bind(); });
        server.wait_until_ready();
        httplib::Client client("127.0.0.1", port);
        const std::string ask = "/api/plan?gpu=0&par=1&ctx=4096&repo=org/m-GGUF";
        const auto first      = client.Get(ask);
        const auto second     = client.Get(ask);
        const auto other      = client.Get(ask + "&quant=Q4_K_M");
        server.stop();
        thread.join();
        std::ifstream runs(root / "runs.txt");
        int count = 0;
        for (std::string line; std::getline(runs, line);) { ++count; }
        check(first && first->status == 200 && second && second->status == 200 && other &&
                  other->status == 200 && count == 2,
              "serve runs once a plan key (" + std::to_string(count) + " runs for 2 keys)");
    }
    // A kept document keeps serve's `now` while the card's free memory stays within the page's
    // NOW_STEP (256 MiB) of where serve planned it; past that the plan runs again (#1147).
    {
        fs::remove(root / "runs.txt");

        struct MovingGpu final : GpuSource {
            std::atomic<std::uint64_t>* free;
            std::atomic<int>* mode;

            MovingGpu(std::atomic<std::uint64_t>* f, std::atomic<int>* m) : free(f), mode(m) {}

            std::vector<GpuStat> snapshot() override {
                GpuStat g;
                g.index        = 0;
                g.name         = "NVIDIA GeForce RTX 4090";
                g.memory_total = 24ULL << 30;
                g.memory_free  = free->load();
                g.cc_major     = 8;
                g.cc_minor     = 9;
                g.compute_mode = mode->load();
                return {g};
            }

            std::string error() const override { return {}; }
        };

        std::atomic<std::uint64_t> free{8ULL << 30};
        std::atomic<int> mode{0};
        UiOptions options;
        options.serve_binary = root / "serve-plan";
        options.hub_cache    = root / "hub";
        App app(options, std::make_unique<MovingGpu>(&free, &mode));
        httplib::Server server;
        app.install(server);
        const int port = server.bind_to_any_port("127.0.0.1");
        std::thread thread([&] { server.listen_after_bind(); });
        server.wait_until_ready();
        httplib::Client client("127.0.0.1", port);
        const std::string ask = "/api/plan?gpu=0&par=1&ctx=4096&repo=org/m-GGUF";
        const auto runs       = [&] {
            std::ifstream in(root / "runs.txt");
            int count = 0;
            for (std::string line; std::getline(in, line);) { ++count; }
            return count;
        };
        const auto has_now = [](const httplib::Result& r) {
            if (!r || r->status != 200) return false;
            const auto doc = nlohmann::json::parse(r->body, nullptr, false);
            return doc.is_object() && doc.contains("now") && doc["now"].is_object();
        };
        const auto first      = client.Get(ask);
        const int after_first = runs();
        free += 100ULL << 20; // within the step: the kept document and its `now`
        const auto near      = client.Get(ask);
        const int after_near = runs();
        free += 1ULL << 30; // past it: serve plans again
        const auto far      = client.Get(ask);
        const int after_far = runs();
        mode = 2; // prohibited: no memory moves, but the kept `now` is of a card that took a start
        const auto refused      = client.Get(ask);
        const int after_refused = runs();
        server.stop();
        thread.join();
        check(refused && refused->status == 200 && after_refused == 3,
              "a refusal change plans again though the memory did not move (" +
                  std::to_string(after_refused) + " runs)");
        check(has_now(first) && after_first == 1, "the first ask runs serve and has its now");
        check(has_now(near) && after_near == 1,
              "a move within NOW_STEP keeps the document and its now (" +
                  std::to_string(after_near) +
                  " runs): " + (near ? near->body.substr(0, 200) : ""));
        check(has_now(far) && after_far == 2,
              "a move past NOW_STEP plans again (" + std::to_string(after_far) + " runs)");
    }
    // A re-plan that fails (serve's hub read, exit 75) keeps the good document: its plan answers,
    // with no `now`, not the estimates of a failed serve.
    {
        fs::remove(root / "runs.txt");
        std::ofstream(root / "serve-flaky")
            << "#!/bin/sh\nif [ -s '" << (root / "runs.txt").string() << "' ]; then echo run >> '"
            << (root / "runs.txt").string() << "'; echo 'error: HTTP 503' >&2; exit 75; fi\nexec '"
            << (root / "serve-plan").string() << "' \"$@\"\n";
        fs::permissions(root / "serve-flaky", fs::perms::owner_all);

        struct MovingGpu final : GpuSource {
            std::atomic<std::uint64_t>* free;

            explicit MovingGpu(std::atomic<std::uint64_t>* f) : free(f) {}

            std::vector<GpuStat> snapshot() override {
                GpuStat g;
                g.index        = 0;
                g.name         = "NVIDIA GeForce RTX 4090";
                g.memory_total = 24ULL << 30;
                g.memory_free  = free->load();
                g.cc_major     = 8;
                g.cc_minor     = 9;
                return {g};
            }

            std::string error() const override { return {}; }
        };

        std::atomic<std::uint64_t> free{8ULL << 30};
        UiOptions options;
        options.serve_binary = root / "serve-flaky";
        options.hub_cache    = root / "hub";
        App app(options, std::make_unique<MovingGpu>(&free));
        httplib::Server server;
        app.install(server);
        const int port = server.bind_to_any_port("127.0.0.1");
        std::thread thread([&] { server.listen_after_bind(); });
        server.wait_until_ready();
        httplib::Client client("127.0.0.1", port);
        const std::string ask = "/api/plan?gpu=0&par=1&ctx=4096&repo=org/m-GGUF";
        const auto first      = client.Get(ask);
        free += 1ULL << 30;
        const auto again       = client.Get(ask);
        const int after_failed = [&] {
            std::ifstream in(root / "runs.txt");
            int count = 0;
            for (std::string line; std::getline(in, line);) { ++count; }
            return count;
        }();
        const auto runs_now = [&] {
            std::ifstream in(root / "runs.txt");
            int count = 0;
            for (std::string line; std::getline(in, line);) { ++count; }
            return count;
        };
        // Within the step of where it failed (still past the step from the kept document's point):
        // the back-off holds, no serve run.
        free += 100ULL << 20;
        const auto backed_off   = client.Get(ask);
        const int after_backoff = runs_now();
        // A move from where it failed (a model unloaded): serve plans again within the window.
        free += 1ULL << 30;
        const auto moved_on    = client.Get(ask);
        const int after_moving = runs_now();
        server.stop();
        thread.join();
        const auto kept_doc =
            backed_off ? nlohmann::json::parse(backed_off->body, nullptr, false) : nlohmann::json();
        check(backed_off && backed_off->status == 200 && after_failed == 2 && after_backoff == 2 &&
                  kept_doc.is_object() && kept_doc.contains("now") && kept_doc["now"].is_null(),
              "a failed re-plan backs off at the card it failed at (" +
                  std::to_string(after_failed) + " then " + std::to_string(after_backoff) +
                  " runs)");
        check(moved_on && moved_on->status == 200 && after_moving == 3,
              "a move from where the re-plan failed plans again (" + std::to_string(after_moving) +
                  " runs)");
        const auto doc =
            again ? nlohmann::json::parse(again->body, nullptr, false) : nlohmann::json();
        check(first && first->status == 200 && again && again->status == 200 && doc.is_object() &&
                  doc.contains("now") && doc["now"].is_null() &&
                  again->body.find("--plan failed") == std::string::npos,
              "a failed re-plan answers the kept document, now null: " +
                  (again ? again->body.substr(0, 300) : std::string("no answer")));
    }
    // Two asks of one key at once share one serve run (single flight): the second waits for the
    // first's document, never starts a second child.
    {
        fs::remove(root / "runs.txt");
        fs::remove(root / "child-started");
        // The child notes its start, then holds 2 s: the second ask below starts only after that
        // note, so it meets the run in flight (within those 2 s), not a document already kept
        // (#1147 review).
        std::ofstream(root / "serve-slow")
            << "#!/bin/sh\n: > '" << (root / "child-started").string() << "'\nsleep 2\nexec '"
            << (root / "serve-plan").string() << "' \"$@\"\n";
        fs::permissions(root / "serve-slow", fs::perms::owner_all);
        UiOptions options;
        options.serve_binary = root / "serve-slow";
        options.hub_cache    = root / "hub";
        App app(options, std::make_unique<NoGpu>());
        httplib::Server server;
        app.install(server);
        const int port = server.bind_to_any_port("127.0.0.1");
        std::thread thread([&] { server.listen_after_bind(); });
        server.wait_until_ready();
        const auto ask = [&] {
            httplib::Client client("127.0.0.1", port);
            const auto res = client.Get("/api/plan?gpu=0&par=1&ctx=4096&repo=org/m-GGUF");
            return res ? res->status : 0;
        };
        auto first = std::async(std::launch::async, ask);
        for (int i = 0; i < 200 && !fs::exists(root / "child-started"); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        const bool overlapped = fs::exists(root / "child-started");
        auto second           = std::async(std::launch::async, ask);
        const int status1     = first.get();
        const int status2 = second.get();
        server.stop();
        thread.join();
        std::ifstream runs(root / "runs.txt");
        int count = 0;
        for (std::string line; std::getline(runs, line);) { ++count; }
        check(overlapped && status1 == 200 && status2 == 200 && count == 1,
              "two asks of one key at once: one serve run (" + std::to_string(count) + ")");
    }
    // Two asks of different keys at once: two serve runs, one after the other on the card (a child
    // that finds another running notes the overlap).
    {
        fs::remove(root / "runs.txt");
        fs::remove(root / "overlaps.txt");
        fs::remove_all(root / "child-running");
        // mkdir claims the card in one step (a check then a touch would let two children both
        // miss each other).
        std::ofstream(root / "serve-one-card")
            << "#!/bin/sh\nmkdir '" << (root / "child-running").string()
            << "' 2>/dev/null || echo overlap >> '" << (root / "overlaps.txt").string()
            << "'\nsleep 1\nrmdir '" << (root / "child-running").string() << "' 2>/dev/null\nexec '"
            << (root / "serve-plan").string() << "' \"$@\"\n";
        fs::permissions(root / "serve-one-card", fs::perms::owner_all);
        UiOptions options;
        options.serve_binary = root / "serve-one-card";
        options.hub_cache    = root / "hub";
        App app(options, std::make_unique<NoGpu>());
        httplib::Server server;
        app.install(server);
        const int port = server.bind_to_any_port("127.0.0.1");
        std::thread thread([&] { server.listen_after_bind(); });
        server.wait_until_ready();
        const auto ask = [&](const std::string& par) {
            httplib::Client client("127.0.0.1", port);
            const auto res = client.Get("/api/plan?gpu=0&par=" + par + "&ctx=4096&repo=org/m-GGUF");
            return res ? res->status : 0;
        };
        auto first        = std::async(std::launch::async, ask, std::string("1"));
        auto second       = std::async(std::launch::async, ask, std::string("2"));
        const int status1 = first.get();
        const int status2 = second.get();
        server.stop();
        thread.join();
        std::ifstream runs(root / "runs.txt");
        int count = 0;
        for (std::string line; std::getline(runs, line);) { ++count; }
        check(status1 == 200 && status2 == 200 && count == 2 && !fs::exists(root / "overlaps.txt"),
              "two keys at once: two serve runs, never two children on the card at once (" +
                  std::to_string(count) + " runs" +
                  (fs::exists(root / "overlaps.txt") ? ", overlapped" : "") + ")");
    }
    // A token change while a run is going: an ask after it starts its own run, never joins one
    // under the old token (its listing, its access). The token file is the test's own.
    {
        fs::remove(root / "runs.txt");
        fs::remove(root / "started");
        std::ofstream(root / "serve-slow-start")
            << "#!/bin/sh\ntouch '" << (root / "started").string() << "'\nsleep 1\nexec '"
            << (root / "serve-plan").string() << "' \"$@\"\n";
        fs::permissions(root / "serve-slow-start", fs::perms::owner_all);
        const char* names[] = {"HF_TOKEN_PATH", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"};
        std::optional<std::string> saved[3];
        for (int i = 0; i < 3; ++i) {
            if (const char* v = std::getenv(names[i])) { saved[i] = v; }
        }
        ::setenv("HF_TOKEN_PATH", (root / "hf-token").string().c_str(), 1);
        ::unsetenv("HF_TOKEN");
        ::unsetenv("HUGGING_FACE_HUB_TOKEN");
        int set_status = 0, status1 = 0, status2 = 0;
        bool started = false;
        {
            // The App and its threads end before the environment is restored (setenv beside a
            // getenv of another thread is a race).
            UiOptions options;
            options.serve_binary = root / "serve-slow-start";
            options.hub_cache    = root / "hub";
            App app(options, std::make_unique<NoGpu>());
            httplib::Server server;
            app.install(server);
            const int port = server.bind_to_any_port("127.0.0.1");
            std::thread thread([&] { server.listen_after_bind(); });
            server.wait_until_ready();
            const auto ask = [&] {
                httplib::Client client("127.0.0.1", port);
                const auto res = client.Get("/api/plan?gpu=0&par=1&ctx=4096&repo=org/m-GGUF");
                return res ? res->status : 0;
            };
            auto first = std::async(std::launch::async, ask);
            for (int i = 0; i < 3000 && !fs::exists(root / "started"); ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            started = fs::exists(root / "started");
            httplib::Client client("127.0.0.1", port);
            const auto set = client.Post("/api/hf", R"({"token": ""})", "application/json");
            set_status     = set ? set->status : 0;
            auto second    = std::async(std::launch::async, ask);
            status1        = first.get();
            status2        = second.get();
            server.stop();
            thread.join();
        }
        check(started, "the token-change test's serve child started within 30 s");
        for (int i = 0; i < 3; ++i) {
            if (saved[i]) {
                ::setenv(names[i], saved[i]->c_str(), 1);
            } else {
                ::unsetenv(names[i]);
            }
        }
        std::ifstream runs(root / "runs.txt");
        int count = 0;
        for (std::string line; std::getline(runs, line);) { ++count; }
        check(set_status == 200 && status1 == 200 && status2 == 200 && count == 2,
              "an ask after a token change runs serve again (" + std::to_string(count) +
                  " runs, token set " + std::to_string(set_status) + ")");
    }

    if (kept) {
        ::setenv("HF_ENDPOINT", kept->c_str(), 1);
    } else {
        ::unsetenv("HF_ENDPOINT");
    }
    hub.stop();
    hub_thread.join();
    fs::remove_all(root);
}
#endif

#ifndef _WIN32
// The first catalog's disk copy (the page's first draw, kept for the next session) serves only for
// the catalog and token (or none) it was planned under: a new feed or a token change drops it, in
// memory and on disk, so that /api/catalog never answers a plan of the old catalog or token.
void test_first_catalog_disk() {
    namespace fs = std::filesystem;
    const TempDir scratch("ninferno_ui_first_catalog");
    const auto& root   = scratch.path();
    const auto feed_of = [](const std::string& id) {
        return R"({"schema": 1, "gpus": [{"key": "RTX 4090", "match": ["RTX 4090"],
            "memory_gib": 24, "bandwidth_gbs": 1008}], "models": [{"id": ")" +
               id + R"(", "name": "Feed Model 9B", "params_b": 9, "sources": [{"repo":
            "org/feed-9B-GGUF", "quant": "Q4_K_M", "format": "gguf", "bits": 4}]}]})";
    };
    std::mutex feed_mutex;
    std::string feed = feed_of("feed-a");
    httplib::Server origin;
    origin.Get("/catalog.json", [&](const httplib::Request&, httplib::Response& res) {
        std::lock_guard lock(feed_mutex);
        res.set_content(feed, "application/json");
    });
    const int origin_port = origin.bind_to_any_port("127.0.0.1");
    std::thread origin_thread([&] { origin.listen_after_bind(); });
    origin.wait_until_ready();

    struct OneGpu final : GpuSource {
        std::vector<GpuStat> snapshot() override {
            GpuStat g;
            g.index        = 0;
            g.uuid         = "GPU-first-catalog";
            g.name         = "NVIDIA GeForce RTX 4090";
            g.memory_total = 24ULL << 30;
            g.cc_major     = 8;
            g.cc_minor     = 9;
            return {g};
        }

        std::string error() const override { return {}; }
    };

    const char* names[] = {"HF_TOKEN_PATH", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"};
    std::optional<std::string> saved[3];
    for (int i = 0; i < 3; ++i) {
        if (const char* v = std::getenv(names[i])) { saved[i] = v; }
    }
    ::setenv("HF_TOKEN_PATH", (root / "hf-token").string().c_str(), 1);
    ::unsetenv("HF_TOKEN");
    ::unsetenv("HUGGING_FACE_HUB_TOKEN");

    UiOptions options; // online: the disk copy is kept; the feed is the only read (loopback)
    options.serve_binary = "/bin/false";
    options.hub_cache    = root / "hub";
    options.version      = "ui-test"; // not a release: no update check
    options.catalog_url  = "http://127.0.0.1:" + std::to_string(origin_port) + "/catalog.json";
    const auto copies    = [&] {
        std::vector<fs::path> out;
        std::error_code ec;
        for (const auto& entry : fs::directory_iterator(root / "hub" / "ninferno-ui", ec)) {
            if (entry.path().filename().string().starts_with("catalog-plan-")) {
                out.push_back(entry.path());
            }
        }
        return out;
    };
    // One session: until `done` returns, with `ask` answering /api/catalog?gpu=0.
    const auto session = [&](const std::function<void(App&, const std::function<nlohmann::json()>&,
                                                      httplib::Client&)>& body) {
        App app(options, std::make_unique<OneGpu>());
        // The session's first feed read (its catalog thread) before any ask.
        for (int i = 0; i < 1000 && app.catalog()->models().size() != 1; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        httplib::Server server;
        app.install(server);
        const int port = server.bind_to_any_port("127.0.0.1");
        std::thread thread([&] { server.listen_after_bind(); });
        server.wait_until_ready();
        httplib::Client client("127.0.0.1", port);
        const auto ask = [&] {
            const auto res = client.Get("/api/catalog?gpu=0");
            return res && res->status == 200 ? nlohmann::json::parse(res->body, nullptr, false)
                                             : nlohmann::json();
        };
        body(app, ask, client);
        server.stop();
        thread.join();
    };
    const auto first_id = [](const nlohmann::json& doc) {
        return doc.is_object() && doc.contains("models") && doc["models"].size() == 1
                   ? doc["models"][0].value("id", std::string())
                   : std::string();
    };

    session([&](App&, const auto& ask, httplib::Client&) {
        const auto doc = ask();
        check(first_id(doc) == "feed-a" && !doc.contains("from_disk") && copies().size() == 1,
              "first catalog: planned for the feed and kept on disk");
    });
    session([&](App& app, const auto& ask, httplib::Client&) {
        const auto kept = ask();
        check(first_id(kept) == "feed-a" && kept.contains("from_disk"),
              "first catalog: the next session's first ask answers from the disk copy");
        {
            std::lock_guard lock(feed_mutex);
            feed = feed_of("feed-b");
        }
        check(app.refresh_catalog(), "first catalog: the new feed is read");
        const auto fresh = ask();
        check(first_id(fresh) == "feed-b" && !fresh.contains("from_disk"),
              "first catalog: after a new feed, the old feed's disk copy is not served (" +
                  first_id(fresh) + ")");
    });
    session([&](App&, const auto& ask, httplib::Client&) {
        const auto kept = ask();
        check(first_id(kept) == "feed-b" && kept.contains("from_disk"),
              "first catalog: the disk copy of the new feed serves the next session");
    });
    // A token set since the copy was planned (none then): the copy is not served.
    std::ofstream(root / "hf-token") << "hf_first_catalog_test";
    session([&](App&, const auto& ask, httplib::Client& client) {
        const auto doc = ask();
        check(first_id(doc) == "feed-b" && !doc.contains("from_disk"),
              "first catalog: a copy planned without a token is not served with one");
        // The token removed here: what was planned under it goes, on disk too.
        const auto set = client.Post("/api/hf", R"({"token": ""})", "application/json");
        check(set && set->status == 200, "first catalog: the token is removed");
        bool gone = true;
        for (const auto& path : copies()) {
            std::ifstream in(path);
            gone = gone && std::string(std::istreambuf_iterator<char>(in), {}).find("token set") ==
                               std::string::npos;
        }
        const auto after = ask();
        check(gone && first_id(after) == "feed-b" && !after.contains("from_disk"),
              "first catalog: a token change drops the copy planned under the old token");
    });

    for (int i = 0; i < 3; ++i) {
        if (saved[i]) {
            ::setenv(names[i], saved[i]->c_str(), 1);
        } else {
            ::unsetenv(names[i]);
        }
    }
    origin.stop();
    origin_thread.join();
}
#endif

#ifdef _WIN32
// The children of test_processes on Windows, as the /bin/sh lines print them on Linux: "prepare"
// writes serve's lines and a download's progress and exits 3; "serve" runs until Ctrl+Break
// (ProcessPool::stop) and then exits 0.
std::atomic<bool> child_stop{false};

int child(const std::string& mode) {
    if (mode == "prepare") {
        std::cout << "one\ntwo\n" << std::getenv("NINFERNO_UI_TEST") << std::endl;
        std::cerr << "12:00 INFO  context | 32 768 tokens per request (auto)" << std::endl;
        std::cout << "12:00 INFO  speculation | registry x | default mtp:3\n"
                     "12:00 INFO  speculation | family code -> mtp:5\n"
                     "12:00 WARN  speculation | first warning\n"
                     "12:00 WARN  speculation | fit fallback: x; running mtp:3\n"
                     "  m-Q4_K_M.gguf: 42% (1.2 GB of 2.9 GB), 61 MB/s, about 1 min left"
                  << std::endl;
        return 3;
    }
    if (mode == "tune") {
        std::cerr << "spec-tune plain           code      95.2 tok/s   1.00 tok/round  acc 0.000  "
                     "identical 0/0"
                  << std::endl;
        std::cerr << "spec-tune dflash:7: engine refused: no drafter" << std::endl;
        std::cerr << "spec-tune mtp:3           code     182.4 tok/s   2.10 tok/round  acc 0.700  "
                     "identical 40/40"
                  << std::endl;
        std::cerr << "choice default      mtp:3           x1.920  182.4 tok/s  floor 1.10 tok/round"
                  << std::endl;
        return 0;
    }
    SetConsoleCtrlHandler(
        [](DWORD) -> BOOL {
            child_stop = true;
            return TRUE;
        },
        TRUE);
    while (!child_stop) { std::this_thread::sleep_for(std::chrono::milliseconds(50)); }
    return 0;
}
#endif

void test_processes([[maybe_unused]] const std::string& self) {
    ProcessPool pool(100);
    LaunchSpec spec;
    spec.kind = "prepare";
#ifdef _WIN32
    spec.argv = {self, "--child", "prepare"}; // no /bin/sh: this program prints the same (child())
#else
    spec.argv = {
        "/bin/sh", "-c",
        "echo one; echo two; echo $NINFERNO_UI_TEST; "
        "echo '12:00 INFO  context | 32 768 tokens per request (auto)' >&2; "
        "echo '12:00 INFO  speculation | registry x | default mtp:3'; "
        "echo '12:00 INFO  speculation | family code -> mtp:5'; "
        "echo '12:00 WARN  speculation | first warning'; "
        "echo '12:00 WARN  speculation | fit fallback: x; running mtp:3'; "
        "echo '  m-Q4_K_M.gguf: 42% (1.2 GB of 2.9 GB), 61 MB/s, about 1 min left'; exit 3"};
#endif
    spec.env["NINFERNO_UI_TEST"] = "env-ok";
    const auto id              = pool.start(spec);
    ProcessInfo info;
    for (int i = 0; i < 100; ++i) {
        check(pool.find(id, info), "process listed");
        if (info.state == "failed" || info.state == "exited") { break; }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    check(info.state == "failed" && info.exit_code == 3, "exit code kept");
    const auto lines = pool.log(id);
    check(lines.size() == 9 && lines[2] == "env-ok", "output and environment captured");
    check(info.percent == 42 && info.progress_file == "m-Q4_K_M.gguf" &&
              info.progress == "42% (1.2 GB of 2.9 GB), 61 MB/s, about 1 min left",
          "download progress noted");
    check(info.context == "32 768 tokens per request (auto)", "serve's context noted");
    check(info.speculation == "registry x | default mtp:3", "serve's first speculation line noted");
    check(info.speculation_fallback == "fit fallback: x; running mtp:3",
          "serve's last speculation warning noted");
    check(info.tune_steps == 0 && info.tune_speedup == 0, "a download is no calibration");

    // A calibration (spec-tune) on its model's row: the measurement it finished last, how many,
    // and the choice it saved.
    {
        LaunchSpec tune;
        tune.kind = "tune";
#ifdef _WIN32
        tune.argv = {self, "--child", "tune"};
#else
        tune.argv = {"/bin/sh", "-c",
                     "echo 'spec-tune plain           code      95.2 tok/s   1.00 tok/round  acc "
                     "0.000  identical 0/0' >&2; echo 'spec-tune dflash:7: engine refused: no "
                     "drafter' >&2; echo 'spec-tune mtp:3           code     182.4 tok/s   2.10 "
                     "tok/round  acc 0.700  identical 40/40' >&2; echo 'choice default      mtp:3  "
                     "         x1.920  182.4 tok/s  floor 1.10 tok/round' >&2"};
#endif
        const auto tid = pool.start(tune);
        for (int i = 0; i < 100; ++i) {
            check(pool.find(tid, info), "the calibration listed");
            if (info.state == "failed" || info.state == "exited") { break; }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        check(info.state == "exited" && info.tune_steps == 3 &&
                  info.tune_stage == "mtp:3 code 182.4 tok/s",
              "a calibration's last measurement and its count noted");
        check(info.tune_config == "mtp:3" && std::abs(info.tune_speedup - 1.92) < 1e-9,
              "a calibration's saved choice noted");
        const auto json = info.to_json();
        check(json.value("tune_speedup", 0.0) > 1.9 && json.value("elapsed_s", -1.0) >= 0,
              "the calibration's state reaches /api/state");
    }

    LaunchSpec sleeper;
    sleeper.kind   = "serve";
#ifdef _WIN32
    sleeper.argv = {self, "--child", "serve"};
#else
    sleeper.argv   = {"/bin/sh", "-c", "trap 'exit 0' TERM; while :; do sleep 0.05; done"};
#endif
    const auto sid = pool.start(sleeper);
    check(pool.find(sid, info) && info.state == "starting", "serve starts as starting");
    pool.mark_ready(sid);
    check(pool.find(sid, info) && info.state == "ready", "marked ready");
    check(pool.stop(sid, std::chrono::seconds(5)), "stop");
    check(pool.find(sid, info) && info.state == "exited", "stopped on request: exited");
    check(pool.free_port(18100) >= 18100, "a free port");
}

// Deleting a converted model through the UI removes that conversion alone (#553): a conversion
// with options of its own lives in <commit>/options-<hash>/ and is not the default one's to take
// along, whichever is deleted first.
void test_delete_options() {
    namespace fs = std::filesystem;
    const auto root =
        fs::temp_directory_path() / ("ninferno_ui_options_" + std::to_string(::getpid()));
    fs::remove_all(root);
    const auto commit = root / "hub/models--org--m/ninferno" / std::string(40, 'c');
    const auto custom = commit / "options-0123456789ab";
    const auto make   = [&] {
        fs::remove_all(root);
        fs::create_directories(custom);
        for (const auto& f :
             {commit / "m.dense_bf16.ninferno", commit / "m.dense_bf16.ninferno.conversion.json",
              custom / "m.dense_bf16.ninferno", custom / ".convert.lock"}) {
            std::ofstream(f) << "x";
        }
        std::ofstream(custom / "m.dense_bf16.ninferno.options") << "--vocab q8\n--name mine\n";
    };
    check(is_default_conversion(commit / "m.dense_bf16.ninferno") &&
              !is_default_conversion(custom / "m.dense_bf16.ninferno"),
          "a plain launch looks at default conversions only");
    make();
    check(conversion_options(custom / "m.dense_bf16.ninferno") == "--vocab q8, --name mine",
          "the options of an optioned conversion are listed");
    check(conversion_options(commit / "m.dense_bf16.ninferno").empty(),
          "the default conversion lists none");

    UiOptions options;
    options.offline      = true;
    options.serve_binary = "/bin/false";
    options.hub_cache    = root / "hub";

    struct NoGpu final : GpuSource {
        std::vector<GpuStat> snapshot() override { return {}; }

        std::string error() const override { return {}; }
    };

    App app(options, std::make_unique<NoGpu>());
    httplib::Server server;
    app.install(server);
    const int port = server.bind_to_any_port("127.0.0.1");
    std::thread thread([&] { server.listen_after_bind(); });
    server.wait_until_ready();
    httplib::Client client("127.0.0.1", port);
    const auto remove = [&](const fs::path& artifact) {
        return client.Post("/api/delete", nlohmann::json{{"artifact", artifact.string()}}.dump(),
                           "application/json");
    };

    // The default first: the optioned conversion (possibly serving) and the commit stay.
    auto res = remove(commit / "m.dense_bf16.ninferno");
    check(res && res->status == 200, "the default conversion is deleted");
    check(!fs::exists(commit / "m.dense_bf16.ninferno") &&
              !fs::exists(commit / "m.dense_bf16.ninferno.conversion.json"),
          "with its sidecars");
    check(fs::exists(custom / "m.dense_bf16.ninferno") &&
              fs::exists(custom / "m.dense_bf16.ninferno.options"),
          "the optioned conversion is still there");
    // Then the optioned one, now the last: its directory goes with its lock, and the commit's.
    res = remove(custom / "m.dense_bf16.ninferno");
    check(res && res->status == 200, "the optioned conversion is deleted");
    check(!fs::exists(custom) && !fs::exists(commit), "an emptied options directory and commit go");

    // The optioned one first: the default stays, and the options directory is gone.
    make();
    res = remove(custom / "m.dense_bf16.ninferno");
    check(res && res->status == 200, "the optioned conversion is deleted first");
    check(!fs::exists(custom) && fs::exists(commit / "m.dense_bf16.ninferno"),
          "its directory (lock included) goes, the default stays");

    // The default has a speculation manifest naming its drafter (and itself, as the target): an
    // optioned sibling of the same file name is no drafter of it, whatever the text of the
    // manifest says. Deleting the default leaves the sibling and the commit.
    {
        make();
        const auto drafter = commit / "d.dflash.ninferno";
        std::ofstream(drafter) << "x";
        const auto manifest = std::string("{\"schema\":1,\"target\":{\"artifact\":\"") +
                              (commit / "m.dense_bf16.ninferno").string() +
                              "\"},\"drafters\":[{\"name\":\"d\",\"artifact\":\"" +
                              drafter.string() + "\"}]}";
        std::ofstream(commit / "m.dense_bf16.ninferno.speculation.json") << manifest;
        res = remove(commit / "m.dense_bf16.ninferno");
        check(res && res->status == 200, "the default with a manifest is deleted");
        check(fs::exists(custom / "m.dense_bf16.ninferno") && fs::exists(commit),
              "an optioned sibling of the same name is not taken for the manifest's drafter");
    }

    // A conversion still being written has no .ninferno yet, only its lock (held) and a young
    // temporary: it is not an empty directory. Deleting the default must leave it, the commit and
    // the repository (the snapshot it reads).
    {
        fs::remove_all(root);
        fs::create_directories(commit / "options-aaaaaaaaaaaa");
        fs::create_directories(root / "hub/models--org--m/snapshots" / std::string(40, 'c'));
        std::ofstream(root / "hub/models--org--m/snapshots" / std::string(40, 'c') /
                      "model.safetensors")
            << "w";
        std::ofstream(commit / "m.dense_bf16.ninferno") << "x";
        std::ofstream(commit / "m.dense_bf16.ninferno.conversion.json") << "{}";
        const auto lock = commit / "options-aaaaaaaaaaaa" / ".convert.lock";
        std::ofstream(commit / "options-aaaaaaaaaaaa" / ".m.dense_bf16.ninferno.AbC123.tmp") << "t";
        const int fd = ninferno::sys::open(lock, O_RDWR | O_CREAT | O_CLOEXEC, 0600);
        check(fd >= 0 && ninferno::sys::lock(fd, false) == 0, "the test holds a conversion's lock");
        res = remove(commit / "m.dense_bf16.ninferno");
        check(res && res->status == 200, "the default is deleted while another conversion runs");
        check(fs::exists(lock) && fs::exists(commit) &&
                  fs::exists(root / "hub/models--org--m/snapshots" / std::string(40, 'c') /
                             "model.safetensors"),
              "a running conversion, its commit and the snapshot it reads stay");
        // The lock released, the temporary young: still taken for a writer without locks.
        ninferno::sys::close(fd);
        check(ninferno::convert::conversion_in_progress(commit),
              "a young temporary is a conversion in progress");
        fs::remove(commit / "options-aaaaaaaaaaaa" / ".m.dense_bf16.ninferno.AbC123.tmp");
        check(!ninferno::convert::conversion_in_progress(commit),
              "an unlocked lock file alone is not");
    }

    // The same conversion in an epoch's tree (#1398) and in the legacy one (an older release's
    // copy): deleting one leaves the other and the repository; deleting the last takes the
    // repository with it.
    {
        fs::remove_all(root);
        const auto repo = root / "hub/models--org--m";
        const auto epoch =
            ninferno::convert::hub_conversion_root(repo, ninferno::convert::kCacheEpoch) /
            std::string(40, 'c');
        const auto legacy = repo / "ninferno" / std::string(40, 'c');
        for (const auto& dir : {epoch, legacy}) {
            fs::create_directories(dir);
            std::ofstream(dir / "m.dense_bf16.ninferno") << "x";
            std::ofstream(dir / "m.dense_bf16.ninferno.conversion.json") << "{}";
        }
        res = remove(epoch / "m.dense_bf16.ninferno");
        check(res && res->status == 200, "the epoch's conversion is deleted");
        check(!fs::exists(epoch) && fs::exists(legacy / "m.dense_bf16.ninferno"),
              "its commit directory goes, the legacy copy stays");
        res = remove(legacy / "m.dense_bf16.ninferno");
        check(res && res->status == 200 && !fs::exists(repo),
              "the last conversion of either tree takes the repository");
        // The other order: the legacy copy first leaves the epoch's tree and the repository.
        for (const auto& dir : {epoch, legacy}) {
            fs::create_directories(dir);
            std::ofstream(dir / "m.dense_bf16.ninferno") << "x";
            std::ofstream(dir / "m.dense_bf16.ninferno.conversion.json") << "{}";
        }
        res = remove(legacy / "m.dense_bf16.ninferno");
        check(res && res->status == 200 && !fs::exists(legacy) &&
                  fs::exists(epoch / "m.dense_bf16.ninferno"),
              "the legacy copy deleted first leaves the epoch's conversion");
        // A newer release's tree (an epoch above this build's) keeps the repository too.
        fs::remove_all(root);
        const auto newer = repo /
                           ("ninferno-r" + std::to_string(ninferno::convert::kCacheEpoch + 1)) /
                           std::string(40, 'c');
        for (const auto& dir : {newer, legacy}) {
            fs::create_directories(dir);
            std::ofstream(dir / "m.dense_bf16.ninferno") << "x";
            std::ofstream(dir / "m.dense_bf16.ninferno.conversion.json") << "{}";
        }
        res = remove(legacy / "m.dense_bf16.ninferno");
        check(res && res->status == 200 && !fs::exists(legacy) &&
                  fs::exists(newer / "m.dense_bf16.ninferno"),
              "a newer release's conversion keeps the repository");
    }

    // A plain launch takes a conversion by its path only where the start would serve it (#1398):
    // one older than its revision rules want, its download still there, goes through the
    // repository (converted again, into the epoch's tree); with the download gone it is kept.
    {
        fs::remove_all(root);
        const auto repo     = root / "hub/models--org--q-GGUF";
        const auto sha      = std::string(40, 'c');
        const auto artifact = repo / "ninferno" / sha / "q-Q4_K_M.qwen4_gguf.ninferno";
        fs::create_directories(artifact.parent_path());
        fs::create_directories(repo / "snapshots" / sha);
        std::ofstream(artifact) << "x";
        std::ofstream(artifact.string() + ".conversion.json")
            << R"({"methods": [], "gguf": {"architecture": "qwen4exp"}})";
        std::ofstream(artifact.string() + ".revision") << 9 << '\n';
        check(!launchable_conversion(artifact),
              "a revision-9 Qwen4 GGUF conversion with its download: through the repository");
        fs::remove_all(repo / "snapshots");
        check(launchable_conversion(artifact), "its download gone: served as it is");
        fs::create_directories(repo / "snapshots" / sha);
        std::ofstream(artifact.string() + ".revision") << ninferno::convert::kCacheRevision << '\n';
        check(launchable_conversion(artifact), "one at the current revision: by its path");
    }

    server.stop();
    thread.join();
    fs::remove_all(root);
}

void test_http() {
    UiOptions options;
    options.offline      = true;
    options.serve_binary = "/bin/false";

    struct NoGpu final : GpuSource {
        std::vector<GpuStat> snapshot() override {
            GpuStat g;
            g.name         = "NVIDIA GeForce RTX 4090";
            g.memory_total = 24ULL << 30;
            g.cc_major     = 8;
            g.cc_minor     = 9;
            return {g};
        }

        std::string error() const override { return {}; }
    };

    App app(options, std::make_unique<NoGpu>());
    httplib::Server server;
    app.install(server);
    const int port = server.bind_to_any_port("127.0.0.1");
    std::thread thread([&] { server.listen_after_bind(); });
    server.wait_until_ready();

    httplib::Client client("127.0.0.1", port);
    auto res = client.Get("/");
    check(res && res->status == 200 &&
              res->body.find("<title>NInferno</title>") != std::string::npos,
          "page served");
    check(res && res->has_header("Content-Security-Policy"), "page has a CSP");
    res = client.Get("/api/state");
    check(res && res->status == 200 && nlohmann::json::parse(res->body)["gpus"].size() == 1,
          "state");
    res = client.Get("/api/catalog?gpu=0");
    check(res && res->status == 200 && nlohmann::json::parse(res->body)["models"].size() >= 7,
          "catalog");

    // DNS rebinding: a foreign Host is refused even on GET.
    res = client.Get("/api/state",
                     httplib::Headers{{"Host", "evil.example:" + std::to_string(port)}});
    check(res && res->status == 403, "foreign Host refused");
    // CSRF: a POST from another origin, or not JSON, is refused before it runs.
    res = client.Post("/api/stop", httplib::Headers{{"Origin", "https://evil.example"}},
                      "{\"id\":1}", "application/json");
    check(res && res->status == 403, "cross-origin POST refused");
    res = client.Post("/api/stop", "id=1", "application/x-www-form-urlencoded");
    check(res && res->status == 415, "form POST refused");
    res = client.Post("/api/launch", "{\"model\":\"--help\"}", "application/json");
    check(res && res->status == 400, "bad model refused");
    // The tune beside a model only by request, and only for a converted model's artifact.
    res = client.Post("/api/launch", R"({"model":"org/m","spec_profile":true})",
                      "application/json");
    check(res && res->status == 400 &&
              res->body.find("started by its .ninferno path") != std::string::npos,
          "spec_profile for a model not converted here answered 400");
    res = client.Post("/api/launch", R"({"model":"org/m","spec_profile":"yes"})",
                      "application/json");
    check(res && res->status == 400 && res->body.find("bad request body") != std::string::npos,
          "spec_profile is a boolean");
    res = client.Post("/api/launch", R"({"model":"org/m","activations":"fp4"})",
                      "application/json");
    check(res && res->status == 400 && res->body.find("activations") != std::string::npos,
          "an activation mode serve does not know answered 400");
    res = client.Post("/api/tune", "{", "application/json");
    check(res && res->status == 400 && res->body.find("bad request body") != std::string::npos,
          "a broken JSON body answered 400");
    // The plan without the weights: its parameters as ninferno-serve takes them, refused with 400;
    // offline the repository's shape cannot be read (502 with the reason, never a guess).
    for (const char* query : {"/api/plan?repo=a/b&ctx=abc", "/api/plan?repo=a/b&par=9",
                              "/api/plan?repo=a/b&par=0", "/api/plan?repo=a/b&kv=fp16",
                              "/api/plan?repo=a/b&spec=eagle", "/api/plan?artifact=%2Fetc%2Fpasswd", "/api/plan?repo=a/b&act=fp4",
                              "/api/quants?repo=a/b&gpu=0&ctx=-5",
                              "/api/catalog?gpu=0&ctx=abc", "/api/catalog?gpu=0&par=12"}) {
        res = client.Get(query);
        check(res && res->status == 400 && res->body.find("\"error\"") != std::string::npos,
              std::string("a bad plan parameter answered 400: ") + query);
    }
    res = client.Get("/api/plan?repo=a/b&ctx=auto&par=4&kv=auto&spec=auto");
    check(res && res->status == 502 && res->body.find("\"error\"") != std::string::npos,
          "offline: the plan says it cannot read the repository");
    for (const char* query :
         {"/api/arch?repo=..%2Fx", "/api/quants?repo=..%2Fx", "/api/plan?repo=..%2Fx"}) {
        res = client.Get(query);
        check(res && res->status == 400 &&
                  res->body.find("repo must be org/name") != std::string::npos,
              std::string("a repo outside org/name answered 400: ") + query);
    }
    res = client.Post("/chat/99/v1/chat/completions", "{}", "application/json");
    check(res && res->status == 409, "chat to nothing");

    // A keyless UI reached by another name: through a proxy the missing key is named, else the
    // Host is.
    res = client.Get("/api/state",
                     httplib::Headers{{"Host", "ui.example.com"}, {"X-Forwarded-For", "10.0.0.2"}});
    check(res && res->status == 403 && res->body.find("NINFERNO_UI_KEY") != std::string::npos,
          "keyless UI behind a proxy: 403 naming NINFERNO_UI_KEY");
    res = client.Get("/api/state", httplib::Headers{{"Host", "ui.example.com"}});
    check(res && res->status == 403 && res->body.find("Host not allowed") != std::string::npos &&
              res->body.find("NINFERNO_UI_KEY") == std::string::npos,
          "keyless UI, another Host without a proxy: 403 Host not allowed");

    server.stop();
    thread.join();

    // The access key, through the handler: a request marked as proxied is not this machine's.
    {
        UiOptions keyed_options = options;
        keyed_options.access.key = std::string(32, 'k');
        App keyed_app(keyed_options, std::make_unique<NoGpu>());
        httplib::Server keyed_server;
        keyed_app.install(keyed_server);
        const int keyed_port = keyed_server.bind_to_any_port("127.0.0.1");
        std::thread keyed_thread([&] { keyed_server.listen_after_bind(); });
        keyed_server.wait_until_ready();
        httplib::Client keyed_client("127.0.0.1", keyed_port);
        const httplib::Headers far{{"X-Forwarded-For", "10.0.0.2"}};
        res = keyed_client.Get("/api/state");
        check(res && res->status == 200, "key: this machine passes");
        res = keyed_client.Get("/api/state", far);
        check(res && res->status == 401 && res->body.find("access key") != std::string::npos,
              "key: 401 JSON off the page");
        res = keyed_client.Get("/", far);
        check(res && res->status == 401 && res->body.find("name=key") != std::string::npos,
              "key: the key form on /");
        res = keyed_client.Get("/?key=" + keyed_options.access.key, far);
        check(res && res->status == 303 && res->get_header_value("Location") == "/" &&
                  res->get_header_value("Set-Cookie").find("HttpOnly") != std::string::npos,
              "key: ?key= sets the cookie and redirects");
        auto tls = far;
        tls.emplace("X-Forwarded-Proto", "https");
        res = keyed_client.Get("/?key=" + keyed_options.access.key, tls);
        check(res && res->get_header_value("Set-Cookie").find("; Secure") != std::string::npos,
              "key: Secure behind TLS");
        res = keyed_client.Get("//evil.example/?key=" + keyed_options.access.key, far);
        check(res && res->status == 303 && res->get_header_value("Location") == "/",
              "key: no redirect off the site");
        // The 303 that drops ?key= stays on this site whatever the target: the targets go out
        // as written (no client-side encoding), absolute-form included.
        {
            httplib::Client raw("127.0.0.1", keyed_port);
            raw.set_path_encode(false);
            const std::string key  = "key=" + keyed_options.access.key;
            const auto same_origin = [](const std::string& location) {
                if (location.empty() || location[0] != '/') { return false; }
                if (location.size() > 1 && (location[1] == '/' || location[1] == '\\')) {
                    return false;
                }
                return std::all_of(location.begin(), location.end(), [](unsigned char c) {
                    return c > 0x20 && c < 0x7f && c != '\\';
                });
            };
            // target -> the Location it must get
            const std::pair<std::string, std::string> targets[] = {
                {"/\\evil?", "/"},
                {"/%09/evil.example/?", "/%09/evil.example/"},
                {"/%2F%2Fevil.example/?", "/%2F%2Fevil.example/"},
                {"/%5Cevil?", "/%5Cevil"},
                {"//evil.example/?", "/"},
                {"/\\/evil.example/?", "/"},
                {"http://evil.example/x?", "/"},
            };
            for (const auto& [target, want] : targets) {
                res                        = raw.Get(target + key, far);
                const std::string location = res ? res->get_header_value("Location") : "";
                check(res && res->status == 303 && same_origin(location) && location == want,
                      "key: the redirect of " + target + key.substr(0, 4) +
                          "... stays on the site (Location " + location + ")");
            }
            // The other parameters stay, re-encoded and in the order sent; every key goes, a
            // repeated one too. A name without a value comes back as name= (httplib's parse).
            // The second key is spelled k%65y: an identical raw pair would be merged by httplib's
            // query parse before the handler sees it.
            res = raw.Get("/api/x?a=1&" + key + "&b=two%20words&k%65y=" + keyed_options.access.key +
                              "&flag",
                          far);
            const std::string kept = res ? res->get_header_value("Location") : "";
            check(res && res->status == 303 && kept == "/api/x?a=1&b=two%20words&flag=",
                  "key: other parameters kept, every key dropped (Location " + kept + ")");
            res                       = raw.Get("/api/x?z=1&" + key + "&a=%2Fx%26y%3D&a=2", far);
            const std::string ordered = res ? res->get_header_value("Location") : "";
            check(res && res->status == 303 && ordered == "/api/x?z=1&a=%2Fx%26y%3D&a=2",
                  "key: reserved bytes re-encoded, the order sent kept (Location " + ordered + ")");
        }
        auto bearer_headers = far;
        bearer_headers.emplace("Authorization", "Bearer " + keyed_options.access.key);
        res = keyed_client.Get("/api/state", bearer_headers);
        check(res && res->status == 200, "key: bearer passes");
        keyed_server.stop();
        keyed_thread.join();
    }

    // The catalog's feed: read from a URL, used, and kept for the next start; a broken feed
    // leaves the catalog in use.
    {
        namespace fs = std::filesystem;
        const auto cache =
            fs::temp_directory_path() / ("ninferno_ui_feed_" + std::to_string(::getpid()));
        std::string feed = R"({"schema": 1, "gpus": [{"key": "RTX 4090", "match": ["RTX 4090"],
            "memory_gib": 24, "bandwidth_gbs": 1008}], "models": [{"id": "feed-model",
            "name": "Feed Model 9B", "params_b": 9, "sources": [{"repo": "org/feed-9B-GGUF",
            "quant": "Q4_K_M", "format": "gguf", "bits": 4}]}]})";
        httplib::Server origin;
        origin.Get("/catalog.json", [&](const httplib::Request&, httplib::Response& res) {
            res.set_content(feed, "application/json");
        });
        const int origin_port = origin.bind_to_any_port("127.0.0.1");
        std::thread origin_thread([&] { origin.listen_after_bind(); });
        origin.wait_until_ready();

        UiOptions fed;
        fed.offline      = true; // no background reads: refresh_catalog() reads it here
        fed.serve_binary = "/bin/false";
        fed.hub_cache    = cache;
        fed.catalog_url  = "http://127.0.0.1:" + std::to_string(origin_port) + "/catalog.json";
        {
            App fed_app(fed, std::make_unique<NoGpu>());
            check(fed_app.catalog()->models().size() >= 7, "built-in catalog before the feed");
            check(fed_app.refresh_catalog() && fed_app.catalog()->models().size() == 1 &&
                      fed_app.catalog()->models()[0].id == "feed-model",
                  "the feed's catalog in use");
            httplib::Server fed_server;
            fed_app.install(fed_server);
            const int fed_port = fed_server.bind_to_any_port("127.0.0.1");
            std::thread fed_thread([&] { fed_server.listen_after_bind(); });
            fed_server.wait_until_ready();
            httplib::Client fed_client("127.0.0.1", fed_port);
            const auto listed = fed_client.Get("/api/catalog?gpu=0");
            const auto body   = listed ? nlohmann::json::parse(listed->body) : nlohmann::json{};
            check(listed && listed->status == 200 && body["models"].size() == 1 &&
                      body.value("catalog_source", std::string()).starts_with(fed.catalog_url),
                  "/api/catalog lists the feed's models and names the feed");
            fed_server.stop();
            fed_thread.join();
            feed = "{\"schema\": 1, \"models\": [";
            check(!fed_app.refresh_catalog() && fed_app.catalog()->models()[0].id == "feed-model",
                  "a broken feed leaves the catalog in use");
        }
        origin.stop();
        origin_thread.join();
        App restarted(fed, std::make_unique<NoGpu>());
        check(restarted.catalog()->models().size() == 1, "the feed's last copy serves at start");
        fs::remove_all(cache);
    }
}

} // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    if (argc == 3 && std::string(argv[1]) == "--child") { return child(argv[2]); }
#endif
    (void)argc;
    test_access();
    test_hub_directories();
    test_launch();
    test_catalog();
    test_processes(ninferno::sys::self_exe().string());
    test_http();
    test_delete_options();
    test_refusal_now();
#ifndef _WIN32
    test_artifact_plan_via_serve();
    test_hub_transport_error_type();
    test_hub_plan_via_serve();
    test_first_catalog_disk();
#endif
    if (failures != 0) {
        std::cerr << failures << " ui check(s) failed" << std::endl;
        return 1;
    }
    std::cout << "ui: all checks passed" << std::endl;
    return 0;
}
