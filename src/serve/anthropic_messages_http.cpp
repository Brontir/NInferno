#include "serve/http_server.h"

#include "serve/anthropic_messages.h"
#include "serve/http_transport.h"
#include "serve/request_validation.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace ninferno::serve {

void HttpServer::handle_count_tokens(const httplib::Request& req, httplib::Response& res) {
    const std::string request_id = request_id_of(req, new_anthropic_request_id());
    res.set_header("request-id", request_id);
    try {
        const RequestLimits limits = request_limits();
        const AnthropicCountTokensRequest request =
            parse_anthropic_count_tokens_request(parse_json_body(req, limits), limits);
        const int input_tokens = service_->count_prompt_tokens(
            request.generation, [&req] { return client_disconnected(req); });
        res.set_content(make_anthropic_count_tokens_response(input_tokens), "application/json");
    } catch (const ApiException& exception) {
        refuse(req, res, exception.error());
    } catch (const std::exception& exception) {
        operational_log_.http_failure(
            "anthropic_count_tokens",
            make_internal_request_failure(RequestFailurePhase::Http, exception.what()), request_id);
        ApiError error = internal_error(exception.what());
        write_anthropic_error(res, error, request_id);
    }
}

void HttpServer::handle_messages(const httplib::Request& req, httplib::Response& res) {
    const std::string request_id = request_id_of(req, new_anthropic_request_id());
    res.set_header("request-id", request_id);

    AnthropicMessagesRequest request;
    try {
        const RequestLimits limits = request_limits();
        request = parse_anthropic_messages_request(parse_json_body(req, limits), limits);
    } catch (const ApiException& exception) {
        refuse(req, res, exception.error());
        return;
    } catch (const std::exception& exception) {
        operational_log_.http_failure(
            "anthropic_messages",
            make_internal_request_failure(RequestFailurePhase::Http, exception.what()), request_id);
        ApiError error = internal_error(exception.what());
        write_anthropic_error(res, error, request_id);
        return;
    }

    const std::uint64_t req_id = ++request_seq_;
    const RequestLogMetadata metadata{.model                  = request.model,
                                      .stream                 = request.stream,
                                      .output_tokens_explicit = request.output_tokens_explicit};
    PreparedRequest prepared;
    std::shared_ptr<void> kept_turn; // a kept thread's turn, counted until the request ends
    try {
        prepared = service_->prepare(request.generation,
                                     request.stream ? GenerationConsumerMode::Streaming
                                                    : GenerationConsumerMode::Aggregate,
                                     {}, [&req] { return client_disconnected(req); },
                                     request_cache_hints(req, res, &kept_turn));
    } catch (const ApiException& exception) {
        const ApiError error = normalize_anthropic_error(exception.error());
        record_request_rejected(make_request_rejection_log_context(
            req_id, "anthropic_messages", request.generation, metadata, error));
        write_anthropic_error(res, error, request_id);
        return;
    } catch (const std::exception& exception) {
        ApiError error = internal_error(exception.what());
        record_request_rejected(make_request_rejection_log_context(
            req_id, "anthropic_messages", request.generation, metadata, error));
        write_anthropic_error(res, error, request_id);
        return;
    }

    const AnthropicResponseIdentity identity =
        make_anthropic_response_identity(request_id, request.model);
    const int input_tokens = prepared.prompt_tokens;

    auto lifecycle = begin_request(make_request_log_context(req_id, "anthropic_messages",
                                                            request.generation, metadata, prepared),
                                   res);
    lifecycle->hold(std::move(kept_turn));
    if (const std::string warning = notes_header_value(request.generation); !warning.empty()) {
        res.set_header("X-NInferno-Warning", warning);
    }

    if (!request.stream) {
        GenerationOutcome outcome;
        try {
            outcome = service_->run(prepared, nullptr, [&req] { return client_disconnected(req); });
        } catch (const ApiException& exception) {
            const ApiError error = normalize_anthropic_error(exception.error());
            lifecycle->failure(make_generation_request_failure(error));
            write_anthropic_error(res, error, request_id);
            return;
        } catch (const std::exception& exception) {
            lifecycle->failure(
                make_internal_request_failure(RequestFailurePhase::Generation, exception.what()));
            ApiError error = internal_error(exception.what());
            write_anthropic_error(res, error, request_id);
            return;
        }
        lifecycle->done(outcome);
        // A client that went away cancelled the run: there is no connection left to answer, and a
        // cancelled generation has no Anthropic message form (the streamed path's rule).
        if (outcome.finish_reason == ninferno::FinishReason::Cancelled &&
            client_disconnected(req)) {
            lifecycle->response_failure(
                make_client_disconnected_failure(RequestFailurePhase::Transport));
            return;
        }
        // The server gave the run up (drain timeout, second signal): the text is cut short, so
        // the client is told to retry rather than handed it as a finished answer.
        if (outcome.finish_reason == ninferno::FinishReason::Cancelled && service_->aborting()) {
            const ApiError error = server_draining_error();
            lifecycle->response_failure(
                make_request_failure(RequestFailurePhase::Generation, error));
            write_anthropic_error(res, error, request_id);
            return;
        }
        try {
            set_owned_json_content(
                res, make_anthropic_messages_response(identity, outcome, request.thinking_display),
                prepared.lifetime);
            set_router_report_headers(res, outcome);
        } catch (const ApiException& exception) {
            const ApiError error = normalize_anthropic_error(exception.error());
            lifecycle->response_failure(
                make_request_failure(RequestFailurePhase::ResponseRender, error));
            write_anthropic_error(res, error, request_id);
        } catch (const std::exception& exception) {
            lifecycle->response_failure(make_internal_request_failure(
                RequestFailurePhase::ResponseRender, exception.what()));
            ApiError error = internal_error(exception.what());
            write_anthropic_error(res, error, request_id);
        }
        return;
    }

    if (!stream_admitted(prepared, req, res, *lifecycle,
                         [&request_id](httplib::Response& response, const ApiError& error) {
                             write_anthropic_error(response, normalize_anthropic_error(error),
                                                   request_id);
                         })) {
        return;
    }
    try {
        auto stream  = std::make_shared<HttpGenerationStream>(std::move(prepared));
        auto encoder = std::make_shared<AnthropicMessagesStream>(identity, input_tokens,
                                                                 request.thinking_display);

        prepare_sse_response(res);
        res.set_chunked_content_provider(
            "text/event-stream",
            [this, stream, encoder, lifecycle](std::size_t, httplib::DataSink& sink) -> bool {
                if (stream->started.exchange(true, std::memory_order_acq_rel)) {
                    sink.done();
                    return true;
                }
                SseTransport transport(sink, stream->cancelled, SseTransport::kHeartbeatInterval,
                                       SseTransport::Clock::now(), SseTransport::kAnthropicPing);
                const auto send_error = [&](const ApiError& error) {
                    try {
                        if (!encoder->started()) {
                            render_and_write(transport, [&] { return encoder->start(); });
                        }
                        render_and_write(transport, [&] { return encoder->error(error); });
                        sink.done();
                        return true;
                    } catch (const ClientDisconnected&) {
                        lifecycle->response_failure(
                            make_client_disconnected_failure(RequestFailurePhase::Transport));
                        return false;
                    } catch (const ResponseRenderFailure& exception) {
                        lifecycle->response_failure(make_internal_request_failure(
                            RequestFailurePhase::ResponseRender, exception.what()));
                        return false;
                    }
                };

                GenerationOutcome outcome;
                try {
                    StreamSink output;
                    output.on_start = [&](const ninferno::GenerationStart& start) {
                        render_and_write(transport, [&] { return encoder->start(start); });
                    };
                    output.on_tool_call = [&](const ninferno::ToolCallDelta& delta) {
                        render_and_write(transport,
                                         [&] { return encoder->tool_call_delta(delta); });
                    };
                    output.on_reasoning = [&](const std::string& text) {
                        render_and_write(transport, [&] { return encoder->reasoning_delta(text); });
                    };
                    output.on_content = [&](const std::string& text) {
                        render_and_write(transport, [&] { return encoder->content_delta(text); });
                    };
                    output.is_cancelled = [&] { return transport.poll(); };

                    outcome = service_->run(stream->prepared, &output);
                } catch (const ClientDisconnected&) {
                    lifecycle->failure(
                        make_client_disconnected_failure(RequestFailurePhase::Transport));
                    return false;
                } catch (const ResponseRenderFailure& exception) {
                    lifecycle->failure(make_internal_request_failure(
                        RequestFailurePhase::ResponseRender, exception.what()));
                    ApiError error = internal_error(exception.what());
                    return send_error(error);
                } catch (const ApiException& exception) {
                    const ApiError error = normalize_anthropic_error(exception.error());
                    lifecycle->failure(make_generation_request_failure(error));
                    return send_error(error);
                } catch (const std::exception& exception) {
                    lifecycle->failure(make_internal_request_failure(
                        RequestFailurePhase::Generation, exception.what()));
                    ApiError error = internal_error(exception.what());
                    return send_error(error);
                }

                lifecycle->done(outcome);
                // A client that went away cancelled the run, before its first token as often as
                // not: there is nothing to render its end to, and no stream it was started on.
                if (outcome.finish_reason == ninferno::FinishReason::Cancelled &&
                    transport.poll()) {
                    lifecycle->response_failure(
                        make_client_disconnected_failure(RequestFailurePhase::Transport));
                    return false;
                }
                std::vector<std::string> terminal;
                try {
                    terminal = encoder->finish(outcome);
                } catch (const std::exception& exception) {
                    lifecycle->response_failure(make_internal_request_failure(
                        RequestFailurePhase::ResponseRender, exception.what()));
                    ApiError error = internal_error(exception.what());
                    return send_error(error);
                }
                try {
                    transport.write(terminal);
                    // The client has its whole answer: one gone by now loses only the report.
                    if (const std::string frame = router_report_frame(outcome); !frame.empty()) {
                        try {
                            transport.write(frame);
                        } catch (const ClientDisconnected&) {}
                    }
                    sink.done();
                    return true;
                } catch (const ClientDisconnected&) {
                    lifecycle->response_failure(
                        make_client_disconnected_failure(RequestFailurePhase::Transport));
                    return false;
                }
            },
            [stream, lifecycle](bool successful) {
                stream->cancelled.store(true, std::memory_order_release);
                if (!successful || !stream->started.load(std::memory_order_acquire)) {
                    lifecycle->failure(
                        make_client_disconnected_failure(RequestFailurePhase::Transport));
                }
            });
    } catch (const std::exception& exception) {
        lifecycle->failure(
            make_internal_request_failure(RequestFailurePhase::ResponseRender, exception.what()));
        ApiError error = internal_error(exception.what());
        write_anthropic_error(res, error, request_id);
    }
}

} // namespace ninferno::serve
