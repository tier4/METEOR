#include "autoware/meteor/ffmpeg_decoder.hpp"

#include <opencv2/calib3d.hpp>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/dict.h>
#include <libavutil/imgutils.h>
#include <libswscale/swscale.h>
}

#include <stdexcept>

namespace autoware::meteor
{

FfmpegDecoder::~FfmpegDecoder() { reset(); }

void FfmpegDecoder::reset()
{
  avcodec_free_context(&ctx_);
  av_frame_free(&frame_);
  av_packet_free(&pkt_);
  sws_freeContext(sws_);
  sws_ = nullptr;
  codec_.clear();
  decoder_name_.clear();
  wait_key_ = true;
}

void FfmpegDecoder::open(const std::string & codec)
{
  reset();
  const AVCodec * dec = nullptr;
  // libdav1d first for AV1: the native "av1" decoder needs a hardware accelerator
  if (codec == "av1") dec = avcodec_find_decoder_by_name("libdav1d");
  if (!dec) dec = avcodec_find_decoder_by_name(codec.c_str());
  if (!dec) {
    if (const auto * desc = avcodec_descriptor_get_by_name(codec.c_str())) {
      dec = avcodec_find_decoder(desc->id);
    }
  }
  if (!dec) throw std::runtime_error("no libav decoder for codec '" + codec + "'");
  ctx_ = avcodec_alloc_context3(dec);
  frame_ = av_frame_alloc();
  pkt_ = av_packet_alloc();
  if (!ctx_ || !frame_ || !pkt_) throw std::runtime_error("libav allocation failed");
  ctx_->thread_count = 4;               // one decoder per camera already runs in parallel
  ctx_->thread_type = FF_THREAD_SLICE;  // frame threading delays the output by several frames
  AVDictionary * opts = nullptr;
  av_dict_set(&opts, "max_frame_delay", "1", 0);  // libdav1d: one frame in, one frame out
  const int rc = avcodec_open2(ctx_, dec, &opts);
  av_dict_free(&opts);
  if (rc < 0) {
    reset();
    throw std::runtime_error("cannot open libav decoder " + std::string(dec->name));
  }
  codec_ = codec;
  decoder_name_ = dec->name;
}

void FfmpegDecoder::decode(
  const std::string & encoding, const uint8_t * data, size_t size, int64_t ts, bool key,
  std::vector<std::pair<int64_t, cv::Mat>> & out)
{
  const auto codec = encoding.substr(0, encoding.find(';'));
  if (!ctx_ || codec != codec_) open(codec);
  if (wait_key_ && !key) return;
  wait_key_ = false;

  pkt_->data = const_cast<uint8_t *>(data);
  pkt_->size = static_cast<int>(size);
  pkt_->pts = ts;
  pkt_->flags = key ? AV_PKT_FLAG_KEY : 0;
  if (avcodec_send_packet(ctx_, pkt_) < 0) {
    avcodec_flush_buffers(ctx_);  // broken reference chain: resume at the next keyframe
    wait_key_ = true;
    return;
  }
  while (true) {
    const int rc = avcodec_receive_frame(ctx_, frame_);
    if (rc == AVERROR(EAGAIN) || rc == AVERROR_EOF) break;
    if (rc < 0) {
      avcodec_flush_buffers(ctx_);
      wait_key_ = true;
      break;
    }
    const int w = frame_->width, h = frame_->height;
    sws_ = sws_getCachedContext(
      sws_, w, h, static_cast<AVPixelFormat>(frame_->format), w, h, AV_PIX_FMT_RGB24, SWS_BILINEAR,
      nullptr, nullptr, nullptr);
    if (!sws_) throw std::runtime_error("sws_getCachedContext failed");
    // YUV -> RGB with the matrix / range the stream signals (unspecified: BT.601 limited, as ffmpeg)
    const int cs = frame_->colorspace == AVCOL_SPC_BT709 ? SWS_CS_ITU709 : SWS_CS_DEFAULT;
    sws_setColorspaceDetails(
      sws_, sws_getCoefficients(cs), frame_->color_range == AVCOL_RANGE_JPEG,
      sws_getCoefficients(SWS_CS_DEFAULT), 1, 0, 1 << 16, 1 << 16);
    cv::Mat rgb(h, w, CV_8UC3);
    uint8_t * dst[4] = {rgb.data, nullptr, nullptr, nullptr};
    int dst_stride[4] = {static_cast<int>(rgb.step), 0, 0, 0};
    sws_scale(sws_, frame_->data, frame_->linesize, 0, h, dst, dst_stride);
    out.emplace_back(frame_->pts, std::move(rgb));
    av_frame_unref(frame_);
  }
}

void undistort_maps(
  const std::string & model, const std::vector<double> & d, const std::array<double, 9> & k,
  int width, int height, cv::Mat & map1, cv::Mat & map2)
{
  const cv::Matx33d K(k.data());
  const cv::Size size(width, height);
  if (model == "plumb_bob" || model == "rational_polynomial") {
    cv::initUndistortRectifyMap(K, cv::Mat(d), cv::Matx33d::eye(), K, size, CV_16SC2, map1, map2);
  } else if (model == "equidistant") {
    if (d.size() < 4) throw std::invalid_argument("equidistant needs 4 distortion coefficients");
    cv::fisheye::initUndistortRectifyMap(
      K, cv::Mat(std::vector<double>(d.begin(), d.begin() + 4)), cv::Matx33d::eye(), K, size, CV_16SC2,
      map1, map2);
  } else {
    throw std::invalid_argument("unsupported distortion_model '" + model + "'");
  }
}

}  // namespace autoware::meteor
