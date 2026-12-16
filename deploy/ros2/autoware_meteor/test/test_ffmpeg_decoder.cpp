#include "autoware/meteor/ffmpeg_decoder.hpp"

#include <gtest/gtest.h>
#include <opencv2/imgproc.hpp>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libswscale/swscale.h>
}

#include <vector>

namespace
{
struct Packet
{
  std::vector<uint8_t> data;
  int64_t pts;
  bool key;
};

// encode n RGB frames (horizontal gradient + moving bar) with libav's built-in mpeg4 encoder, GOP 5
std::vector<Packet> encode(int n, int w, int h, std::vector<cv::Mat> & frames)
{
  const AVCodec * enc = avcodec_find_encoder(AV_CODEC_ID_MPEG4);
  AVCodecContext * ctx = avcodec_alloc_context3(enc);
  ctx->width = w;
  ctx->height = h;
  ctx->pix_fmt = AV_PIX_FMT_YUV420P;
  ctx->time_base = {1, 10};
  ctx->gop_size = 5;
  ctx->max_b_frames = 0;
  ctx->bit_rate = 4000000;
  EXPECT_EQ(avcodec_open2(ctx, enc, nullptr), 0);
  AVFrame * f = av_frame_alloc();
  f->format = ctx->pix_fmt;
  f->width = w;
  f->height = h;
  av_frame_get_buffer(f, 0);
  SwsContext * sws = sws_getContext(w, h, AV_PIX_FMT_RGB24, w, h, AV_PIX_FMT_YUV420P, SWS_BILINEAR,
    nullptr, nullptr, nullptr);
  AVPacket * p = av_packet_alloc();
  std::vector<Packet> out;
  auto drain = [&]() {
    while (avcodec_receive_packet(ctx, p) == 0) {
      out.push_back({std::vector<uint8_t>(p->data, p->data + p->size), p->pts,
        (p->flags & AV_PKT_FLAG_KEY) != 0});
      av_packet_unref(p);
    }
  };
  for (int i = 0; i < n; ++i) {
    cv::Mat rgb(h, w, CV_8UC3);
    for (int x = 0; x < w; ++x) rgb.col(x).setTo(cv::Scalar(x * 255 / w, 128, 255 - x * 255 / w));
    cv::rectangle(rgb, cv::Rect(8 * i, 16, 16, 32), cv::Scalar(255, 255, 255), cv::FILLED);
    frames.push_back(rgb);
    av_frame_make_writable(f);
    const uint8_t * src[1] = {rgb.data};
    const int stride[1] = {static_cast<int>(rgb.step)};
    sws_scale(sws, src, stride, 0, h, f->data, f->linesize);
    f->pts = i;
    avcodec_send_frame(ctx, f);
    drain();
  }
  avcodec_send_frame(ctx, nullptr);
  drain();
  av_packet_free(&p);
  sws_freeContext(sws);
  av_frame_free(&f);
  avcodec_free_context(&ctx);
  return out;
}
}  // namespace

TEST(FfmpegDecoder, RoundTripAndKeyframeSkip)
{
  const int w = 160, h = 96;
  std::vector<cv::Mat> frames;
  const auto pkts = encode(10, w, h, frames);
  ASSERT_EQ(pkts.size(), 10u);
  ASSERT_TRUE(pkts[0].key);
  ASSERT_TRUE(pkts[5].key);

  // start mid-GOP (packets 2..9): 2..4 are skipped until the keyframe at 5
  autoware::meteor::FfmpegDecoder dec;
  std::vector<std::pair<int64_t, cv::Mat>> out;
  for (size_t i = 2; i < pkts.size(); ++i) {
    dec.decode("mpeg4;yuv420p;bgr8;bgr8", pkts[i].data.data(), pkts[i].data.size(),
      1000 + pkts[i].pts, pkts[i].key, out);
  }
  EXPECT_EQ(dec.decoder_name(), "mpeg4");
  ASSERT_EQ(out.size(), 5u);
  for (size_t j = 0; j < out.size(); ++j) {
    const auto & [ts, img] = out[j];
    EXPECT_EQ(ts, 1005 + static_cast<int64_t>(j));  // the timestamp follows its frame
    ASSERT_EQ(img.type(), CV_8UC3);
    ASSERT_EQ(img.cols, w);
    ASSERT_EQ(img.rows, h);
    cv::Mat diff;
    cv::absdiff(img, frames[5 + j], diff);
    EXPECT_LT(cv::mean(diff)[0], 6.0) << "frame " << 5 + j;  // RGB order kept, lossy codec
  }
}

TEST(FfmpegDecoder, UnknownCodecThrows)
{
  autoware::meteor::FfmpegDecoder dec;
  std::vector<std::pair<int64_t, cv::Mat>> out;
  const uint8_t b = 0;
  EXPECT_THROW(dec.decode("nonexistent_codec", &b, 1, 0, true, out), std::runtime_error);
}

TEST(UndistortMaps, ZeroDistortionIsIdentityAndModelsChecked)
{
  const std::array<double, 9> k{500, 0, 80, 0, 500, 48, 0, 0, 1};
  cv::Mat m1, m2;
  autoware::meteor::undistort_maps("plumb_bob", {0, 0, 0, 0, 0}, k, 160, 96, m1, m2);
  cv::Mat img(96, 160, CV_8UC1);
  cv::randu(img, 0, 255);
  cv::Mat und;
  cv::remap(img, und, m1, m2, cv::INTER_LINEAR);
  EXPECT_EQ(cv::norm(img(cv::Rect(1, 1, 158, 94)), und(cv::Rect(1, 1, 158, 94)), cv::NORM_INF), 0.0);

  // barrel distortion (k1 < 0): the centre stays put, a corner samples closer to the centre
  // (x_n = 0.158, y_n = -0.096 -> factor 0.9899 -> source x = 158.2)
  autoware::meteor::undistort_maps("rational_polynomial", {-0.3, 0.1, 0, 0, 0, 0, 0, 0}, k, 160, 96,
    m1, m2);
  cv::Mat fx, fy;
  cv::convertMaps(m1, m2, fx, fy, CV_32FC1);
  EXPECT_NEAR(fx.at<float>(48, 80), 80.f, 0.1f);
  EXPECT_NEAR(fx.at<float>(0, 159), 158.2f, 0.1f);
  EXPECT_THROW(autoware::meteor::undistort_maps("foo", {}, k, 160, 96, m1, m2), std::invalid_argument);
}
