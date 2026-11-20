#pragma once

#include "jetson_visdrone/bounded_log.hpp"
#include "jetson_visdrone/capture_health.hpp"
#include "jetson_visdrone/execution_trace.hpp"
#include "jetson_visdrone/mjpeg_capture.hpp"
#include "jetson_visdrone/realtime_candidates.hpp"
#include "realtime_stage_timing.hpp"
#include <map>
#include <functional>

#include <atomic>
#include <filesystem>
#include <fstream>
#include <linux/videodev2.h>

namespace jetson_visdrone {

// One worker per device. A supply pause keeps the handle open and does not
// reset capture IDs, source IDs, the sampling clock, or model state.
template <class Publish>
void runUvcSource(MjpegCapture &capture, unsigned stream_id, const VideoReleasePlan &window,
                  bool simulation_tags, const std::filesystem::path &out,
                  const std::atomic<bool> &stop, Publish publish, std::size_t log_limit = 0,
                  StageTiming *stages = nullptr, bool compact_memory = false,
                  std::function<DecodedVideoFrame(const MjpegPacket &)> hardware_decode = {}) {
    LogFile packets(out / ("capture" + std::to_string(stream_id) + ".csv"), log_limit);
    LogFile states(out / ("capture_state" + std::to_string(stream_id) + ".csv"), log_limit);
    packets.exceptions(std::ios::badbit | std::ios::failbit);
    states.exceptions(std::ios::badbit | std::ios::failbit);
    packets << "capture_id,driver_sequence,driver_flags,driver_timestamp_ns,received_raw_ns,"
               "source_frame_id,source_scheduled_raw_ns,jpeg_bytes,decode_begin_ns,decode_end_ns,"
               "status,recovery_epoch\n";
    states
        << "stream_id,event_raw_ns,from_state,to_state,recovery_epoch,capture_id,source_frame_id\n";

    CaptureHealth health(window.start_raw_ns);
    auto record = [&](const std::optional<CaptureHealth::Transition> &event,
                      std::int64_t capture_id = -1, std::int64_t source_id = -1) {
        if (!event)
            return;
        states << stream_id << ',' << event->at_ns << ',' << CaptureHealth::name(event->from) << ','
               << CaptureHealth::name(event->to) << ',' << event->recovery << ',' << capture_id
               << ',' << source_id << '\n';
        states.flush(); // State changes remain visible during a five-second silence.
    };

    std::map<std::string, std::uint64_t> counts;
    std::uint64_t source_gaps = 0, first_source = UINT64_MAX;
    std::optional<std::uint64_t> last_source;
    std::optional<std::uint32_t> last_sequence;
    MjpegPacket reusable_packet;
    std::uint64_t packet_capacity_growths = 0, bgr_copy_bytes = 0, direct_decodes = 0, hardware_decodes = 0;
    while (!stop && videoMonotonicRawNs() < window.releaseNs(window.frames)) {
        record(health.check(videoMonotonicRawNs()));
        MjpegPacket temporary_packet;
        auto &packet = compact_memory ? reusable_packet : temporary_packet;
        const auto old_capacity = packet.jpeg.capacity();
        const auto read_begin = videoMonotonicRawNs();
        bool received;
        {
            ExecutionTraceScope trace(TraceStage::CaptureRead);
            received = capture.read(packet, 50);
        }
        if (!received)
            continue;
        packet_capacity_growths += packet.jpeg.capacity() > old_capacity;

        const auto tag = simulation_tags ? mjpegSourceTag(packet.jpeg) : std::nullopt;
        std::string status = "published";
        if (packet.received_raw_ns >= window.releaseNs(window.frames))
            status = "outside_window";
        else if (packet.flags & V4L2_BUF_FLAG_ERROR)
            status = "driver_error";
        else if (tag && tag->frame_id == UINT64_MAX && tag->released_raw_ns == 0)
            status = "startup_primer";
        else if (simulation_tags &&
                 (!tag || tag->stream_id != stream_id || tag->frame_id >= window.frames ||
                  tag->released_raw_ns != window.releaseNs(tag->frame_id)))
            status = "invalid_source_tag";
        else if (tag && last_source && tag->frame_id <= *last_source)
            status = "repeated_or_stale_source";
        else if (!tag && last_sequence && packet.sequence == *last_sequence)
            status = "repeated_driver_sequence";
        else if (tag && realtimeExpired(tag->released_raw_ns, packet.received_raw_ns, 150000000))
            status = "stale_source_at_capture";

        std::int64_t decode_begin = 0, decode_end = 0;
        if (status == "published") {
            DecodedVideoFrame frame;
            try {
                frame = hardware_decode ? hardware_decode(packet) : decodeMjpeg(packet, compact_memory);
                if (hardware_decode)
                    ++hardware_decodes;
                else if (compact_memory)
                    ++direct_decodes;
                else
                    bgr_copy_bytes += frame.bgr.size();
                if (stages) {
                    stages->interval(Stage::CaptureWait, read_begin, packet.received_raw_ns);
                    stages->interval(Stage::PacketCopy, packet.received_raw_ns,
                                     packet.ready_raw_ns);
                    if (tag)
                        stages->interval(Stage::SourceToCapture, tag->released_raw_ns,
                                         packet.received_raw_ns);
                    stages->interval(Stage::JpegDecode, frame.decoder_submit_ns,
                                     frame.decoder_output_ns);
                    stages->interval(Stage::BgrCopy, frame.decoder_output_ns, frame.read_end_ns);
                }
                decode_begin = frame.decoder_submit_ns;
                decode_end = frame.decoder_output_ns;
            } catch (const std::exception &) {
                // A hardware timeout may leave a request queued. Do not treat
                // a later output as this packet; abort instead of losing identity.
                if (hardware_decode)
                    throw;
                status = "jpeg_decode_error";
            }

            // A delayed queued JPEG must not announce recovery. This source-age
            // gate is available only for explicitly tagged same-host simulation.
            const auto now = videoMonotonicRawNs();
            record(health.check(now));
            if (status == "published" && tag &&
                realtimeExpired(tag->released_raw_ns, now, 150000000))
                status = "stale_source_after_decode";
            if (status == "published") {
                if (tag) {
                    frame.scheduled_release_ns = tag->released_raw_ns;
                    frame.pts_ns = window.offsetNs(tag->frame_id);
                    if (last_source)
                        source_gaps += tag->frame_id - *last_source - 1;
                    else
                        first_source = tag->frame_id;
                    last_source = tag->frame_id;
                }
                last_sequence = packet.sequence;
                if (!publish(std::move(frame)))
                    return;
                record(health.observe(videoMonotonicRawNs()), packet.capture_id,
                       tag ? static_cast<std::int64_t>(tag->frame_id) : -1);
            }
        }

        // Repeated/invalid packets do not update health or get new frame IDs in
        // the detection ledger. Their original capture metadata stays auditable.
        ++counts[status];
        packets << packet.capture_id << ',' << packet.sequence << ',' << packet.flags << ','
                << packet.driver_timestamp_ns << ',' << packet.received_raw_ns << ','
                << (tag ? std::to_string(tag->frame_id) : "-1") << ','
                << (tag ? tag->released_raw_ns : -1) << ',' << packet.jpeg.size() << ','
                << decode_begin << ',' << decode_end << ',' << status << ',' << health.recovery()
                << '\n';
    }
    std::ofstream summary(out / ("capture_summary" + std::to_string(stream_id) + ".json"));
    summary.exceptions(std::ios::badbit | std::ios::failbit);
    summary << "{\"stream_id\":" << stream_id << ",\"source_id_gaps\":" << source_gaps
            << ",\"first_source_id\":" << (last_source ? std::to_string(first_source) : "null")
            << ",\"last_source_id\":" << (last_source ? std::to_string(*last_source) : "null")
            << ",\"recoveries\":" << health.recovery()
            << ",\"jpeg_packet_capacity_growths\":" << packet_capacity_growths
            << ",\"bgr_copy_bytes\":" << bgr_copy_bytes
            << ",\"hardware_decodes\":" << hardware_decodes
            << ",\"direct_owned_decodes\":" << direct_decodes << ",\"status_counts\":{";
    bool comma = false;
    for (const auto &item : counts) {
        if (comma)
            summary << ',';
        comma = true;
        summary << '"' << item.first << "\":" << item.second;
    }
    summary << "}}\n";
}

} // namespace jetson_visdrone
