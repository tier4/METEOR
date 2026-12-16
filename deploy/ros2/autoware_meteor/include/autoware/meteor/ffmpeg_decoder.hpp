// Decoder for ffmpeg_image_transport_msgs/FFMPEGPacket payloads (libavcodec, CPU), one per camera.
// Inter-coded streams (AV1, H.264, HEVC): feed every packet of one stream in order; dropping a packet
// corrupts the frames up to the next keyframe. No ROS dependency (unit-tested on CPU).
#ifndef AUTOWARE__METEOR__FFMPEG_DECODER_HPP_
#define AUTOWARE__METEOR__FFMPEG_DECODER_HPP_

#include <opencv2/core.hpp>

#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

struct AVCodecContext;
struct AVFrame;
struct AVPacket;
struct SwsContext;

namespace autoware::meteor
{

class FfmpegDecoder
{
public:
  FfmpegDecoder() = default;
  ~FfmpegDecoder();
  FfmpegDecoder(const FfmpegDecoder &) = delete;
  FfmpegDecoder & operator=(const FfmpegDecoder &) = delete;

  // Decode one packet. `encoding` is the FFMPEGPacket encoding ("codec[;...]", first token = libav codec
  // name); `key` = keyframe flag (packets before the first keyframe are skipped). `ts` is carried through
  // to the output frames (threaded decoders may return a frame later, or several at once).
  // Appends decoded frames as (ts, RGB 8UC3). Throws std::runtime_error if the codec cannot be opened.
  void decode(
    const std::string & encoding, const uint8_t * data, size_t size, int64_t ts, bool key,
    std::vector<std::pair<int64_t, cv::Mat>> & out);

  const std::string & decoder_name() const { return decoder_name_; }

private:
  void open(const std::string & codec);
  void reset();

  AVCodecContext * ctx_ = nullptr;
  AVFrame * frame_ = nullptr;
  AVPacket * pkt_ = nullptr;
  SwsContext * sws_ = nullptr;
  std::string codec_;         // codec token of the open context
  std::string decoder_name_;  // libav decoder actually used (e.g. libdav1d)
  bool wait_key_ = true;      // skip until a keyframe (start, or after a decode error)
};

// Undistortion maps (CV_16SC2 + CV_16UC1, for cv::remap) from a ROS CameraInfo model: "plumb_bob" /
// "rational_polynomial" (OpenCV radial-tangential, 5 or 8 coeffs) or "equidistant" (OpenCV fisheye,
// 4 coeffs). The undistorted image keeps the camera matrix K (new camera matrix = K, R = I), so the
// network keeps receiving K. Throws std::invalid_argument on an unknown model.
void undistort_maps(
  const std::string & model, const std::vector<double> & d, const std::array<double, 9> & k,
  int width, int height, cv::Mat & map1, cv::Mat & map2);

}  // namespace autoware::meteor

#endif  // AUTOWARE__METEOR__FFMPEG_DECODER_HPP_
