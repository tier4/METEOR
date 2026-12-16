#include "autoware/meteor/meteor_node.hpp"

#include "autoware/meteor/utils.hpp"
#include "decode.hpp"

#include <cv_bridge/cv_bridge.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/LinearMath/Transform.h>
#include <tf2/utils.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>

#include <autoware_perception_msgs/msg/object_classification.hpp>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <numeric>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>

namespace autoware::meteor
{
namespace
{
using autoware_control_msgs::msg::Control;
using autoware_internal_debug_msgs::msg::Float32MultiArrayStamped;
using autoware_internal_debug_msgs::msg::Float64Stamped;
using autoware_perception_msgs::msg::DetectedObject;
using autoware_perception_msgs::msg::DetectedObjects;
using autoware_perception_msgs::msg::ObjectClassification;
using autoware_perception_msgs::msg::PredictedObject;
using autoware_perception_msgs::msg::PredictedObjects;
using autoware_perception_msgs::msg::PredictedPath;
using nav_msgs::msg::OccupancyGrid;
using sensor_msgs::msg::Image;
using sensor_msgs::msg::PointCloud2;
using tier4_perception_msgs::msg::DetectedObjectsWithFeature;
using tier4_perception_msgs::msg::TrafficLight;
using tier4_perception_msgs::msg::TrafficLightArray;
using tier4_perception_msgs::msg::TrafficLightElement;
using tier4_perception_msgs::msg::DetectedObjectWithFeature;
using autoware_planning_msgs::msg::Trajectory;
using autoware_planning_msgs::msg::TrajectoryPoint;
using autoware_internal_planning_msgs::msg::CandidateTrajectories;
using autoware_internal_planning_msgs::msg::CandidateTrajectory;
using autoware_internal_planning_msgs::msg::GeneratorInfo;

constexpr int kEgoModes = 3;
constexpr int kEgoWaypoints = 6;
constexpr double kEgoStep = 0.5;  // s between ego waypoints

constexpr int kTrajCh = 39;  // agent traj: 3 modes x 6 wp x 2 + 3 logits

// 10-class 2D head -> Autoware label (road_paint, traffic_light, traffic_sign have none: UNKNOWN)
const uint8_t kLabel2d[10] = {
  ObjectClassification::UNKNOWN,    ObjectClassification::CAR,     ObjectClassification::TRUCK,
  ObjectClassification::BUS,        ObjectClassification::BICYCLE, ObjectClassification::MOTORCYCLE,
  ObjectClassification::PEDESTRIAN, ObjectClassification::UNKNOWN, ObjectClassification::UNKNOWN,
  ObjectClassification::UNKNOWN};

const float * f32(const OutMap & out, const std::string & name)
{
  const auto & v = out.at(name);
  if (v.dtype != nvinfer1::DataType::kFLOAT) {
    throw std::runtime_error("output " + name + " is not float32");
  }
  return static_cast<const float *>(v.ptr);
}

// float32 output in place, float16 converted into `buf`
const float * as_f32(const OutMap & out, const std::string & name, std::vector<float> & buf)
{
  const auto & v = out.at(name);
  if (v.dtype == nvinfer1::DataType::kFLOAT) return static_cast<const float *>(v.ptr);
  if (v.dtype != nvinfer1::DataType::kHALF) {
    throw std::runtime_error("output " + name + " is not float32/float16");
  }
  size_t n = 1;
  for (const auto d : v.shape) n *= static_cast<size_t>(d);
  buf.resize(n);
  const auto * h = static_cast<const __half *>(v.ptr);
  for (size_t i = 0; i < n; ++i) buf[i] = __half2float(h[i]);
  return buf.data();
}

const uint8_t * u8(const OutMap & out, const std::string & name)
{
  const auto & v = out.at(name);
  if (v.dtype != nvinfer1::DataType::kUINT8) throw std::runtime_error("output " + name + " is not uint8");
  return static_cast<const uint8_t *>(v.ptr);
}

std::vector<float> softmax(const float * x, int n)
{
  const float mx = *std::max_element(x, x + n);
  std::vector<float> p(x, x + n);
  float sum = 0.f;
  for (auto & v : p) sum += (v = std::exp(v - mx));
  for (auto & v : p) v /= sum;
  return p;
}

float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

// stamped float array whose single layout dim names the entries ("a,b,c")
Float32MultiArrayStamped make_array(
  const rclcpp::Time & stamp, const std::string & labels, std::vector<float> data)
{
  Float32MultiArrayStamped m;
  m.stamp = stamp;
  std_msgs::msg::MultiArrayDimension d;
  d.label = labels;
  d.size = static_cast<uint32_t>(data.size());
  d.stride = d.size;
  m.layout.dim.push_back(d);
  m.data = std::move(data);
  return m;
}

// engine BEV grid [H, W] (row 0 = 80 m ahead, col 0 = 50 m left) as an empty OccupancyGrid;
// fill it through grid_index()
OccupancyGrid make_grid(const std_msgs::msg::Header & header, int H, int W, float res)
{
  OccupancyGrid g;
  g.header = header;
  g.info.map_load_time = header.stamp;
  g.info.resolution = res;
  g.info.width = static_cast<uint32_t>(H);
  g.info.height = static_cast<uint32_t>(W);
  g.info.origin.position.x = 80.0 - H * res;
  g.info.origin.position.y = 50.0 - W * res;
  g.info.origin.orientation.w = 1.0;
  g.data.resize(static_cast<size_t>(H) * W);
  return g;
}
}  // namespace

MeteorNode::MeteorNode(const rclcpp::NodeOptions & options)
: Node("meteor", options), tf_buffer_(get_clock()), tf_listener_(tf_buffer_)
{
  base_frame_ = declare_parameter<std::string>("base_frame");
  const auto anchor = declare_parameter<int64_t>("anchor_camera_id");
  max_camera_time_diff_ = declare_parameter<double>("max_camera_time_diff");
  max_velocity_age_ = declare_parameter<double>("max_velocity_age");
  max_lidar_time_diff_ = declare_parameter<double>("max_lidar_time_diff");
  score_threshold_3d_ = static_cast<float>(declare_parameter<double>("score_threshold_3d"));
  topk_3d_ = static_cast<int>(declare_parameter<int64_t>("topk_3d"));
  use_box_nms_ = declare_parameter<bool>("box_nms");
  const auto heights = declare_parameter<std::vector<double>>("box_height");
  if (heights.size() != 2) throw std::invalid_argument("box_height needs [vehicle, vru]");
  box_height_ = {static_cast<float>(heights[0]), static_cast<float>(heights[1])};
  ego_mode_hysteresis_ = static_cast<float>(declare_parameter<double>("ego_mode_hysteresis"));
  gpu_id_ = static_cast<int>(declare_parameter<int64_t>("gpu_id"));
  // raw / compressed (image_transport plugins) or ffmpeg (FFMPEGPacket, decoded in the node)
  const auto transport = declare_parameter<std::string>("image_transport");
  undistort_ = declare_parameter<bool>("undistort");
  score_threshold_2d_ = static_cast<float>(declare_parameter<double>("score_threshold_2d"));
  topk_2d_ = static_cast<int>(declare_parameter<int64_t>("topk_2d_per_camera"));
  for (const auto c : declare_parameter<std::vector<int64_t>>("hidden_2d_classes")) {
    hidden_2d_classes_.insert(static_cast<int>(c));
  }

  // --- engine (N cameras = engine imgs dim 1)
  MeteorRTOptions opt;
  opt.engine_path = declare_parameter<std::string>("engine_path");
  opt.plugin_paths =
    declare_parameter<std::vector<std::string>>("plugin_paths", std::vector<std::string>{});
  opt.cuda_graph = declare_parameter<bool>("use_cuda_graph");
  for (const auto & nm : declare_parameter<std::vector<std::string>>("skip_outputs")) {
    opt.skip_outputs.insert(nm);  // left on the device (no D2H); the topics fed by it stay silent
  }
  opt.n_out_slots = 1;  // decode + publish finish before the next infer() (same thread)
  opt.n_in_slots = 1;
  if (cudaSetDevice(gpu_id_) != cudaSuccess) {
    throw std::runtime_error("cudaSetDevice(" + std::to_string(gpu_id_) + ") failed");
  }
  rt_ = std::make_unique<MeteorRT>(opt);
  if (!rt_->imgsAreU8()) throw std::runtime_error("engine must take uint8 imgs (--uint8-in)");
  for (const char * nm : {"imgs", "K", "T_cam_ego", "v0", "hm", "reg", "ego"}) {
    if (!rt_->has(nm)) throw std::runtime_error(std::string("engine has no tensor ") + nm);
    if (opt.skip_outputs.count(nm)) throw std::invalid_argument(std::string("cannot skip ") + nm);
  }
  n_cams_ = static_cast<size_t>(rt_->shapeOf("imgs")[1]);
  img_h_ = static_cast<int>(rt_->shapeOf("imgs")[3]);
  img_w_ = static_cast<int>(rt_->shapeOf("imgs")[4]);
  meteor2_ = rt_->has("ego_path_6s");
  if (rt_->has("depth_logit")) {
    // shortcut: bin range fixed to meteor2_gather.param.yaml (64 log bins over [1.5, 90] m); read it
    // from the param.yaml when another depth_logit model appears
    depth_bins_ = depth_bins(static_cast<int>(rt_->shapeOf("depth_logit")[2]), 1.5f, 90.f);
  }

  // --- topics YAML: arrays indexed by engine slot
  const auto image_topics = declare_parameter<std::vector<std::string>>("input.image_topics");
  const auto info_topics = declare_parameter<std::vector<std::string>>("input.camera_info_topics");
  if (image_topics.size() != n_cams_ || info_topics.size() != n_cams_) {
    throw std::invalid_argument(
      "engine expects " + std::to_string(n_cams_) + " cameras but input.image_topics has " +
      std::to_string(image_topics.size()) + " and input.camera_info_topics has " +
      std::to_string(info_topics.size()) + " entries");
  }
  if (anchor < 0 || static_cast<size_t>(anchor) >= n_cams_) {
    throw std::invalid_argument("anchor_camera_id must be in [0, " + std::to_string(n_cams_) + ")");
  }
  anchor_camera_id_ = static_cast<size_t>(anchor);
  absent_.assign(n_cams_, false);
  for (const auto c : declare_parameter<std::vector<int64_t>>("input.absent_cameras", std::vector<int64_t>{})) {
    if (c < 0 || static_cast<size_t>(c) >= n_cams_ || static_cast<size_t>(c) == anchor_camera_id_) {
      throw std::invalid_argument("input.absent_cameras: " + std::to_string(c) +
        " must be a slot in [0, " + std::to_string(n_cams_) + ") other than anchor_camera_id");
    }
    absent_[static_cast<size_t>(c)] = true;
  }
  // stand-in geometry: bevlane/dataset.py _CAM_FALLBACK (slot -> slot), else the first present slot
  const std::map<size_t, size_t> fallback{{7, 3}, {6, 0}, {3, 4}, {0, 6}};
  geom_src_.resize(n_cams_);
  for (size_t i = 0; i < n_cams_; ++i) {
    geom_src_[i] = i;
    if (!absent_[i]) continue;
    const auto f = fallback.find(i);
    if (f != fallback.end() && f->second < n_cams_ && !absent_[f->second]) {
      geom_src_[i] = f->second;
    } else {
      geom_src_[i] = static_cast<size_t>(std::find(absent_.begin(), absent_.end(), false) - absent_.begin());
    }
    RCLCPP_INFO(get_logger(), "camera slot %zu absent: fed blank, geometry of slot %zu", i, geom_src_[i]);
  }

  image_hist_.resize(n_cams_);
  pending_set_.resize(n_cams_);
  camera_infos_.resize(n_cams_);
  calib_.resize(n_cams_);
  for (size_t i = 0; i < n_cams_; ++i) {
    auto group = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    camera_groups_.push_back(group);
    rclcpp::SubscriptionOptions so;
    so.callback_group = group;
    if (transport == "ffmpeg") {
      decoders_.push_back(std::make_unique<FfmpegDecoder>());
      // depth 10: a packet lost to a burst corrupts the stream up to the next keyframe
      ffmpeg_subs_.push_back(create_subscription<ffmpeg_image_transport_msgs::msg::FFMPEGPacket>(
        image_topics[i], rclcpp::SensorDataQoS().keep_last(10),
        [this, i](const ffmpeg_image_transport_msgs::msg::FFMPEGPacket::ConstSharedPtr m) {
          on_ffmpeg_packet(i, m);
        },
        so));
    } else {
      image_subs_.push_back(image_transport::create_subscription(
        this, image_topics[i],
        [this, i](const sensor_msgs::msg::Image::ConstSharedPtr & m) { on_image(i, m); }, transport,
        rmw_qos_profile_sensor_data, so));
    }
    info_subs_.push_back(create_subscription<sensor_msgs::msg::CameraInfo>(
      info_topics[i], rclcpp::SensorDataQoS(),
      [this, i](const sensor_msgs::msg::CameraInfo::ConstSharedPtr m) { on_camera_info(i, m); },
      so));
  }

  // --- ego speed
  const auto vel_topic = declare_parameter<std::string>("input.velocity_topic");
  const auto vel_type = declare_parameter<std::string>("velocity_topic_type");
  // every sample also feeds the ego-motion history (QoS depth 10: the history needs each sample)
  if (vel_type == "velocity_report") {
    velocity_report_sub_ = create_subscription<autoware_vehicle_msgs::msg::VelocityReport>(
      vel_topic, rclcpp::QoS(10),
      [this](const autoware_vehicle_msgs::msg::VelocityReport::ConstSharedPtr m) {
        push_ego_sample(m->header.stamp, m->longitudinal_velocity, nullptr, m->heading_rate);
      });
  } else if (vel_type == "odometry") {
    odometry_pose_ = true;
    odometry_sub_ = create_subscription<nav_msgs::msg::Odometry>(
      vel_topic, rclcpp::QoS(10), [this](const nav_msgs::msg::Odometry::ConstSharedPtr m) {
        const auto & p = m->pose.pose;
        const double pose[3] = {p.position.x, p.position.y, tf2::getYaw(p.orientation)};
        {
          std::lock_guard<std::mutex> lk(mtx_);
          odom_z_ = p.position.z;
          odom_frame_ = m->header.frame_id;
        }
        push_ego_sample(
          m->header.stamp, static_cast<float>(m->twist.twist.linear.x), pose, m->twist.twist.angular.z);
      });
  } else {
    throw std::invalid_argument("velocity_topic_type must be velocity_report or odometry");
  }

  // --- optional single point cloud (only engines exported --with-lidar)
  const auto cloud_topic = declare_parameter<std::string>("input.pointcloud_topic");
  use_lidar_ = declare_parameter<bool>("use_lidar");
  if (use_lidar_ && !rt_->hasLidar()) {
    RCLCPP_WARN(get_logger(), "use_lidar is true but the engine has no lidar_bev input: camera-only");
    use_lidar_ = false;
  }
  if (use_lidar_) {
    cloud_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
      cloud_topic, rclcpp::SensorDataQoS(),
      [this](const sensor_msgs::msg::PointCloud2::ConstSharedPtr m) {
        std::lock_guard<std::mutex> lk(mtx_);
        latest_cloud_ = m;
      });
  }

  // --- outputs
  objects_pub_ = create_publisher<DetectedObjects>("~/output/objects", rclcpp::QoS(1));
  trajectory_pub_ = create_publisher<Trajectory>("~/output/ego_trajectory", rclcpp::QoS(1));
  // all ego plan modes in a global frame: ego pose from the Odometry history or from TF
  const auto pose_source = declare_parameter<std::string>("trajectory_pose_source");
  trajectory_global_frame_ = declare_parameter<std::string>("trajectory_global_frame");
  if (pose_source != "odometry" && pose_source != "tf") {
    throw std::invalid_argument("trajectory_pose_source must be odometry or tf");
  }
  trajectory_pose_from_tf_ = pose_source == "tf";
  num_output_trajectories_ = declare_parameter<int>("num_output_trajectories");
  if (num_output_trajectories_ < 1 || num_output_trajectories_ > kEgoModes) {
    throw std::invalid_argument("num_output_trajectories must be in [1, 3]");
  }
  if (trajectory_pose_from_tf_ || odometry_pose_) {
    candidates_pub_ =
      create_publisher<CandidateTrajectories>("~/output/trajectories", rclcpp::QoS(1));
    // one random id per node instance for every candidate, as autoware_ml_planner
    for (auto & byte : generator_uuid_.uuid) byte = static_cast<uint8_t>(uuid_rng_());
  } else {
    RCLCPP_WARN(get_logger(),
      "trajectory_pose_source odometry needs velocity_topic_type odometry: ~/output/trajectories is not published");
  }
  predicted_objects_pub_ =
    create_publisher<PredictedObjects>("~/output/predicted_objects", rclcpp::QoS(1));
  unknown_objects_pub_ = create_publisher<DetectedObjects>("~/output/unknown_objects", rclcpp::QoS(1));
  ego_command_pub_ = create_publisher<Float32MultiArrayStamped>("~/output/ego_command", rclcpp::QoS(1));
  control_cmd_pub_ = create_publisher<Control>("~/output/control_cmd", rclcpp::QoS(1));
  twist_cmd_pub_ = create_publisher<geometry_msgs::msg::Twist>("~/output/twist_cmd", rclcpp::QoS(1));
  traffic_light_pub_ =
    create_publisher<TrafficLightArray>("~/output/traffic_light", rclcpp::QoS(1));
  lane_pub_ = create_publisher<OccupancyGrid>("~/output/lane_map", rclcpp::QoS(1));
  risk_pub_ = create_publisher<OccupancyGrid>("~/output/risk_map", rclcpp::QoS(1));
  occupancy_pub_ = create_publisher<PointCloud2>("~/output/occupancy", rclcpp::QoS(1));
  for (size_t i = 0; i < n_cams_; ++i) {
    const std::string ns = "~/output/camera" + std::to_string(i);
    objects2d_pubs_.push_back(
      create_publisher<DetectedObjectsWithFeature>(ns + "/objects", rclcpp::QoS(1)));
    seg_pubs_.push_back(create_publisher<Image>(ns + "/seg_mask", rclcpp::QoS(1)));
    depth_pubs_.push_back(create_publisher<Image>(ns + "/depth", rclcpp::QoS(1)));
  }
  processing_time_pub_ =
    create_publisher<Float64Stamped>("~/debug/processing_time_ms", rclcpp::QoS(1));
  latency_pub_ = create_publisher<Float64Stamped>("~/debug/pipeline_latency_ms", rclcpp::QoS(1));
  dropped_pub_ = create_publisher<Float64Stamped>("~/debug/dropped_frames", rclcpp::QoS(1));
  stage_time_pub_ = create_publisher<Float32MultiArrayStamped>("~/debug/stage_time_ms", rclcpp::QoS(1));

  RCLCPP_INFO(
    get_logger(), "engine %s (%s): %zu cameras %dx%d, anchor %zu, lidar %s, cuda graph %s",
    opt.engine_path.c_str(), meteor2_ ? "METEOR2" : "METEOR", n_cams_, img_w_, img_h_,
    anchor_camera_id_, use_lidar_ ? "on" : "off", opt.cuda_graph ? "on" : "off");
  worker_ = std::thread(&MeteorNode::worker_loop, this);
}

MeteorNode::~MeteorNode()
{
  {
    std::lock_guard<std::mutex> lk(mtx_);
    stop_ = true;
  }
  cv_.notify_all();
  if (worker_.joinable()) worker_.join();
}

void MeteorNode::on_image(size_t cam, const sensor_msgs::msg::Image::ConstSharedPtr & msg)
{
  if (absent_[cam]) return;  // configured absent: its subscriber input is ignored
  {
    std::lock_guard<std::mutex> lk(mtx_);
    if (cam == anchor_camera_id_ &&
      rclcpp::Time(msg->header.stamp).seconds() < last_anchor_stamp_) {
      // time went back (bag replayed or looped): start over, else no later stamp would ever match
      // keep only images not newer than the new anchor (the new replay's), drop the old timeline
      RCLCPP_WARN(get_logger(), "anchor camera stamp went back: camera sync reset");
      const double t = rclcpp::Time(msg->header.stamp).seconds() + max_camera_time_diff_;
      for (auto & h : image_hist_) {
        h.erase(std::remove_if(h.begin(), h.end(), [t](const auto & m) {
          return rclcpp::Time(m->header.stamp).seconds() > t;
        }), h.end());
      }
      last_anchor_stamp_ = -1.0;
    }
    auto & hist = image_hist_[cam];
    hist.push_back(msg);
    if (hist.size() > kSyncDepth) {
      if (cam == anchor_camera_id_ &&
        rclcpp::Time(hist.front()->header.stamp).seconds() > last_anchor_stamp_) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
          "no camera set within max_camera_time_diff %.3f s for an anchor image (a camera missing, "
          "late by > %zu frames, or out of sync)", max_camera_time_diff_, kSyncDepth - 1);
      }
      hist.pop_front();
    }
    // Trigger once per anchor stamp, as soon as every camera holds an image within the sync window:
    // on the anchor itself, or on the camera that completes the set later (any arrival order).
    // match over the present slots only (absent slots stay null in the set)
    std::vector<size_t> present;
    std::vector<std::vector<double>> stamps;
    size_t anchor = 0;
    for (size_t c = 0; c < n_cams_; ++c) {
      if (absent_[c]) continue;
      if (c == anchor_camera_id_) anchor = present.size();
      present.push_back(c);
      stamps.emplace_back();
      for (const auto & m : image_hist_[c]) stamps.back().push_back(rclcpp::Time(m->header.stamp).seconds());
    }
    const auto pick = match_camera_set(stamps, anchor, last_anchor_stamp_, max_camera_time_diff_);
    if (pick.empty()) return;
    last_anchor_stamp_ = stamps[anchor][pick[anchor]];
    for (size_t k = 0; k < present.size(); ++k) pending_set_[present[k]] = image_hist_[present[k]][pick[k]];
    if (pending_) ++dropped_;  // keep newest: the unprocessed request is replaced
    pending_ = true;
  }
  cv_.notify_one();
}

void MeteorNode::on_ffmpeg_packet(
  size_t cam, const ffmpeg_image_transport_msgs::msg::FFMPEGPacket::ConstSharedPtr & msg)
{
  if (absent_[cam]) return;  // configured absent: no decode
  std::vector<std::pair<int64_t, cv::Mat>> frames;
  try {
    decoders_[cam]->decode(msg->encoding, msg->data.data(), msg->data.size(),
      rclcpp::Time(msg->header.stamp).nanoseconds(), (msg->flags & 1) != 0, frames);  // 1 = key
  } catch (const std::exception & e) {
    RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "camera %zu (%s): %s", cam,
      msg->encoding.c_str(), e.what());
    return;
  }
  for (auto & [ts, rgb] : frames) {
    std_msgs::msg::Header header;
    header.stamp = rclcpp::Time(ts, RCL_ROS_TIME);  // stamp of the packet this frame came from
    header.frame_id = msg->header.frame_id;
    on_image(cam, cv_bridge::CvImage(header, "rgb8", rgb).toImageMsg());
  }
}

void MeteorNode::on_camera_info(size_t cam, const sensor_msgs::msg::CameraInfo::ConstSharedPtr & msg)
{
  if (absent_[cam]) return;  // stays null: marks the slot absent downstream
  std::lock_guard<std::mutex> lk(mtx_);
  camera_infos_[cam] = msg;
}

bool MeteorNode::update_extrinsics(size_t cam, const std::string & frame)
{
  // base_frame -> camera optical frame == T_cam_ego (no extra inversion; streampetr does the same)
  geometry_msgs::msg::TransformStamped ts;
  try {
    ts = tf_buffer_.lookupTransform(frame, base_frame_, tf2::TimePointZero);
  } catch (const tf2::TransformException & e) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "TF %s <- %s: %s", frame.c_str(),
      base_frame_.c_str(), e.what());
    return false;
  }
  tf2::Transform t;
  tf2::fromMsg(ts.transform, t);
  auto & T = calib_[cam].T_cam_ego;
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) T[r * 4 + c] = static_cast<float>(t.getBasis()[r][c]);
    T[r * 4 + 3] = static_cast<float>(t.getOrigin()[r]);
  }
  T[12] = T[13] = T[14] = 0.f;
  T[15] = 1.f;
  return true;
}

bool MeteorNode::fill_image_slot(const std::vector<sensor_msgs::msg::Image::ConstSharedPtr> & imgs)
{
  auto * slot = static_cast<uint8_t *>(rt_->inputSlot(0));
  const int W = img_w_, H = img_h_;
  const size_t plane = static_cast<size_t>(H) * W;
  std::atomic<bool> ok{true};
  cv::parallel_for_(cv::Range(0, static_cast<int>(imgs.size())), [&](const cv::Range & range) {
    for (int i = range.start; i < range.end; ++i) {
      try {
        uint8_t * base = slot + static_cast<size_t>(i) * 3 * plane;
        if (!imgs[i]) {
          // absent camera: uint8 ImageNet mean = 0 after the in-graph (x/255 - mean)/std, as training
          const uint8_t mean_rgb[3] = {124, 116, 104};
          for (int ch = 0; ch < 3; ++ch) std::memset(base + ch * plane, mean_rgb[ch], plane);
          continue;
        }
        auto src = cv_bridge::toCvShare(imgs[i], "rgb8")->image;
        cv::Mat rgb = src;
        if (src.cols != W || src.rows != H) {
          // as the training data loader (bevlane/dataset.py): INTER_AREA down, INTER_CUBIC up
          const bool shrink = src.cols > W;
          cv::resize(src, rgb, cv::Size(W, H), 0, 0, shrink ? cv::INTER_AREA : cv::INTER_CUBIC);
        }
        if (undistort_) {
          // at the model resolution (maps from the scaled K): ~6x fewer pixels than at 2880x1860
          cv::Mat und;
          cv::remap(rgb, und, calib_[i].map1, calib_[i].map2, cv::INTER_LINEAR);
          rgb = und;
        }
        cv::Mat ch[3] = {
          cv::Mat(H, W, CV_8UC1, base), cv::Mat(H, W, CV_8UC1, base + plane),
          cv::Mat(H, W, CV_8UC1, base + 2 * plane)};
        cv::split(rgb, ch);  // HWC -> CHW straight into the pinned slot
      } catch (const std::exception & e) {
        RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "camera %d: %s", i, e.what());
        ok = false;
      }
    }
  });
  return ok;
}

std::optional<float> MeteorNode::latest_speed(const rclcpp::Time & stamp)
{
  std::lock_guard<std::mutex> lk(mtx_);
  if (!speed_ || std::abs((stamp - speed_->first).seconds()) > max_velocity_age_) {
    return std::nullopt;
  }
  return speed_->second;
}

void MeteorNode::push_ego_sample(
  const rclcpp::Time & stamp, float v, const double * pose, double yaw_rate)
{
  std::lock_guard<std::mutex> lk(mtx_);
  speed_ = std::make_pair(stamp, v);
  const double t = stamp.seconds();
  auto & h = ego_hist_;
  // time went back (bag restart) or a gap longer than one history row: start over
  if (!h.empty() && (t <= h.back().t || t - h.back().t > 0.5)) h.clear();
  if (pose) {
    h.push_back({t, pose[0], pose[1], pose[2], v});
  } else if (h.empty()) {
    h.push_back({t, 0.0, 0.0, 0.0, v});
  } else {
    // no pose (VelocityReport): dead-reckon with the new yaw rate and the mean speed of the step
    const auto & b = h.back();
    const double dt = t - b.t;
    const double yaw = b.yaw + yaw_rate * dt;
    const double ds = 0.5 * (b.v + v) * dt;
    const double ym = b.yaw + 0.5 * yaw_rate * dt;
    h.push_back({t, b.x + ds * std::cos(ym), b.y + ds * std::sin(ym), yaw, v});
  }
  while (h.size() > 2 && h[1].t < t - 5.0) h.erase(h.begin());  // keep >= 4.5 s (ego_hist rows)
}

bool MeteorNode::raster_cloud(const rclcpp::Time & stamp, std::vector<float> & out)
{
  sensor_msgs::msg::PointCloud2::ConstSharedPtr cloud;
  {
    std::lock_guard<std::mutex> lk(mtx_);
    cloud = latest_cloud_;
  }
  if (!cloud || std::abs((stamp - rclcpp::Time(cloud->header.stamp)).seconds()) >
                  max_lidar_time_diff_) {
    return false;
  }
  tf2::Transform t;
  t.setIdentity();
  if (cloud->header.frame_id != base_frame_) {
    try {
      tf2::fromMsg(
        tf_buffer_.lookupTransform(base_frame_, cloud->header.frame_id, tf2::TimePointZero)
          .transform,
        t);
    } catch (const tf2::TransformException & e) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "cloud TF: %s", e.what());
      return false;
    }
  }
  std::vector<std::array<float, 3>> pts;
  pts.reserve(static_cast<size_t>(cloud->width) * cloud->height);
  sensor_msgs::PointCloud2ConstIterator<float> x(*cloud, "x"), y(*cloud, "y"), z(*cloud, "z");
  for (; x != x.end(); ++x, ++y, ++z) {
    const tf2::Vector3 p = t * tf2::Vector3(*x, *y, *z);
    pts.push_back({static_cast<float>(p.x()), static_cast<float>(p.y()), static_cast<float>(p.z())});
  }
  out.resize(4 * static_cast<size_t>(kDetH) * kDetW);
  raster_lidar_bev(pts, out.data());
  return true;
}

void MeteorNode::worker_loop()
{
  cudaSetDevice(gpu_id_);  // the CUDA device is per thread
  std::vector<float> K(n_cams_ * 9), Tc(n_cams_ * 16), lidar;
  while (true) {
    std::vector<sensor_msgs::msg::Image::ConstSharedPtr> imgs;
    std::vector<sensor_msgs::msg::CameraInfo::ConstSharedPtr> infos;
    uint64_t dropped = 0;
    {
      std::unique_lock<std::mutex> lk(mtx_);
      cv_.wait(lk, [this] { return pending_ || stop_; });
      if (stop_) return;
      pending_ = false;
      imgs = pending_set_;
      infos = camera_infos_;
      dropped = dropped_;
    }
    const auto t0 = std::chrono::steady_clock::now();
    try {
      // all cameras present and within the sync window
      bool complete = true;
      for (size_t i = 0; i < n_cams_; ++i) complete = complete && (absent_[i] || (imgs[i] && infos[i]));
      if (!complete) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "waiting for all present cameras + camera_info");
        continue;
      }
      const rclcpp::Time stamp(imgs[anchor_camera_id_]->header.stamp);
      double lo = stamp.seconds(), hi = lo;
      for (const auto & m : imgs) {
        if (!m) continue;  // absent slot
        const double s = rclcpp::Time(m->header.stamp).seconds();
        lo = std::min(lo, s);
        hi = std::max(hi, s);
      }
      if (hi - lo > max_camera_time_diff_) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
          "cameras out of sync: %.3f s > max_camera_time_diff %.3f s", hi - lo, max_camera_time_diff_);
        continue;
      }

      // calibration: K from CameraInfo (scaled to the model input), T_cam_ego from TF; cached once
      bool calib_ready = true;
      for (size_t i = 0; i < n_cams_; ++i) {
        if (absent_[i]) continue;  // copied from its stand-in below
        auto & c = calib_[i];
        if (!c.ready) {
          std::array<double, 9> k;
          std::array<double, 12> p;
          std::copy(infos[i]->k.begin(), infos[i]->k.end(), k.begin());
          std::copy(infos[i]->p.begin(), infos[i]->p.end(), p.begin());
          if (undistort_) p.fill(0.0);  // undistorted with new camera matrix = K: feed K, not P
          c.K = scale_intrinsics(
            k, p, static_cast<int>(infos[i]->width), static_cast<int>(infos[i]->height), img_w_,
            img_h_);
          if (undistort_ && c.map1.empty()) {
            // D is in normalised coordinates: the maps at the model resolution use the scaled K
            const std::array<double, 9> ks{c.K[0], c.K[1], c.K[2], c.K[3], c.K[4], c.K[5], c.K[6],
              c.K[7], c.K[8]};
            undistort_maps(infos[i]->distortion_model, infos[i]->d, ks, img_w_, img_h_, c.map1, c.map2);
          }
          c.ready = update_extrinsics(i, infos[i]->header.frame_id);
        }
        calib_ready = calib_ready && c.ready;
        if (imgs[i]->width != infos[i]->width || imgs[i]->height != infos[i]->height) {
          RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 10000,
            "camera %zu: image %ux%u differs from camera_info %ux%u; K assumes camera_info size", i,
            imgs[i]->width, imgs[i]->height, infos[i]->width, infos[i]->height);
        }
        std::copy(c.K.begin(), c.K.end(), K.begin() + i * 9);
        std::copy(c.T_cam_ego.begin(), c.T_cam_ego.end(), Tc.begin() + i * 16);
      }
      if (!calib_ready) continue;
      for (size_t i = 0; i < n_cams_; ++i) {
        if (!absent_[i]) continue;
        std::copy_n(K.begin() + geom_src_[i] * 9, 9, K.begin() + i * 9);
        std::copy_n(Tc.begin() + geom_src_[i] * 16, 16, Tc.begin() + i * 16);
      }

      const auto v0 = latest_speed(stamp);
      if (!v0) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "no ego speed within %.2f s", max_velocity_age_);
        continue;
      }
      if (!fill_image_slot(imgs)) continue;
      const bool have_lidar = use_lidar_ && raster_cloud(stamp, lidar);
      // METEOR2 ego-motion inputs; route stays zero (= no route: no route source wired yet)
      if (rt_->has("ego_hist") || rt_->has("acc")) {
        std::vector<EgoSample> hist;
        {
          std::lock_guard<std::mutex> lk(mtx_);
          hist = ego_hist_;
        }
        if (rt_->has("ego_hist")) {
          const auto eh = ego_history(hist, stamp.seconds());
          rt_->setInput("ego_hist", eh.data(), eh.size());
        }
        if (rt_->has("acc")) {
          const float a = causal_acc(hist, stamp.seconds());
          rt_->setInput("acc", &a, 1);
        }
      }

      const auto t1 = std::chrono::steady_clock::now();
      const auto out = rt_->infer(rt_->inputSlot(0), K.data(), Tc.data(), *v0, nullptr, 0,
        have_lidar ? lidar.data() : nullptr);
      const auto t2 = std::chrono::steady_clock::now();

      std_msgs::msg::Header header;
      header.stamp = stamp;
      header.frame_id = base_frame_;
      publish(header, out, infos, K, Tc);

      const auto t3 = std::chrono::steady_clock::now();
      const auto msf = [](auto a, auto b) {
        return std::chrono::duration<float, std::milli>(b - a).count();
      };
      const double ms = msf(t0, t3);
      if (stage_time_pub_->get_subscription_count() > 0) {
        stage_time_pub_->publish(make_array(stamp, "preprocess,infer,publish,total",
          {msf(t0, t1), msf(t1, t2), msf(t2, t3), msf(t0, t3)}));
      }
      publish_debug(processing_time_pub_, stamp, ms);
      publish_debug(latency_pub_, stamp, (now() - stamp).seconds() * 1e3);
      publish_debug(dropped_pub_, stamp, static_cast<double>(dropped));
    } catch (const std::exception & e) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 2000, "inference step failed: %s", e.what());
    }
  }
}

void MeteorNode::publish(
  const std_msgs::msg::Header & header, const OutMap & out,
  const std::vector<sensor_msgs::msg::CameraInfo::ConstSharedPtr> & infos,
  const std::vector<float> & K, const std::vector<float> & Tc)
{
  // one failing head (bad dtype, skipped dependency) must not silence the others
  auto guarded = [this](const char * what, const std::function<void()> & fn) {
    try {
      fn();
    } catch (const std::exception & e) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "publish %s: %s", what, e.what());
    }
  };
  guarded("ego", [&] { publish_ego(header, out); });
  guarded("objects", [&] { publish_objects(header, out); });
  guarded("camera heads", [&] { publish_camera_heads(header, out, infos, K, Tc); });
  guarded("maps", [&] { publish_maps(header, out); });
}

void MeteorNode::publish_objects(const std_msgs::msg::Header & header, const OutMap & out)
{
  const bool want_det = objects_pub_->get_subscription_count() > 0;
  const bool want_pred = predicted_objects_pub_->get_subscription_count() > 0;
  if (!want_det && !want_pred) return;

  const auto & hs = out.at("hm").shape;  // [1, C, H, W]
  const int H = static_cast<int>(hs[2]), W = static_cast<int>(hs[3]);
  const size_t plane = static_cast<size_t>(H) * W;
  auto boxes = meteor2_
    ? decode_boxes_meteor2(
        f32(out, "hm"), f32(out, "reg"), static_cast<int>(hs[1]), H, W, score_threshold_3d_, topk_3d_)
    : decode_boxes(
        f32(out, "hm"), f32(out, "reg"), static_cast<int>(hs[1]), H, W, score_threshold_3d_, topk_3d_);
  if (use_box_nms_) boxes = box_nms(boxes);

  const float * stat = out.count("stationary") ? f32(out, "stationary") : nullptr;
  const bool stat_ok = stationary_head_healthy(stat, plane);
  const float * traj = out.count("traj") && out.at("traj").shape[1] >= kTrajCh ? f32(out, "traj") : nullptr;

  DetectedObjects det;
  det.header = header;
  PredictedObjects pred;
  pred.header = header;
  for (const auto & b : boxes) {
    DetectedObject o;
    o.existence_probability = b.sc;
    ObjectClassification cl;
    // shortcut: 2-class head -> CAR / PEDESTRIAN; refine with the 2D heads + class_map later
    cl.label = b.cls == 0 ? ObjectClassification::CAR : ObjectClassification::PEDESTRIAN;
    cl.probability = b.sc;
    o.classification.push_back(cl);
    const float h = box_height_[b.cls == 0 ? 0 : 1];
    auto & pose = o.kinematics.pose_with_covariance.pose;
    pose.position.x = b.x;
    pose.position.y = b.y;
    pose.position.z = 0.5 * h;  // network has no z: box assumed on the base_link ground plane
    tf2::Quaternion q;
    q.setRPY(0.0, 0.0, b.yaw);
    pose.orientation = tf2::toMsg(q);
    // METEOR2 yaw is the box axis (pi-periodic): front / back unknown
    o.kinematics.orientation_availability =
      meteor2_ ? autoware_perception_msgs::msg::DetectedObjectKinematics::SIGN_UNKNOWN
               : autoware_perception_msgs::msg::DetectedObjectKinematics::AVAILABLE;
    o.shape.type = autoware_perception_msgs::msg::Shape::BOUNDING_BOX;
    o.shape.dimensions.x = b.l;
    o.shape.dimensions.y = b.w;
    o.shape.dimensions.z = h;

    // agent future and stationary flag at the box cell (runtime.py decode_agent_traj / stationary_at)
    const int row = static_cast<int>((80.f - b.x) / kDetRes);
    const int col = static_cast<int>((50.f - b.y) / kDetRes);
    const bool inside = row >= 0 && row < H && col >= 0 && col < W;
    const size_t cell = inside ? static_cast<size_t>(row) * W + col : 0;
    float v[kTrajCh] = {};
    const bool have_traj = traj && inside;
    if (have_traj) {
      for (int c = 0; c < kTrajCh; ++c) v[c] = traj[c * plane + cell];
    }
    const int best = static_cast<int>(std::max_element(v + 36, v + 39) - (v + 36));
    bool stationary = false;
    if (stat_ok && inside) {
      stationary = stat[cell] > 0.f;
    } else if (have_traj) {
      stationary = std::hypot(v[best * 12 + 10], v[best * 12 + 11]) < 0.5f;  // |wp6| < 0.5 m
    }
    // stationary -> known zero twist; moving -> twist unknown (the network gives no velocity)
    o.kinematics.has_twist = stationary;
    if (want_det) det.objects.push_back(o);
    if (!want_pred) continue;

    PredictedObject p;
    for (auto & byte : p.object_id.uuid) byte = static_cast<uint8_t>(uuid_rng_());
    p.existence_probability = o.existence_probability;
    p.classification = o.classification;
    p.shape = o.shape;
    p.kinematics.initial_pose_with_covariance = o.kinematics.pose_with_covariance;
    if (have_traj) {
      if (!stationary) {  // object-frame speed from the first waypoint of the best mode
        p.kinematics.initial_twist_with_covariance.twist.linear.x =
          std::hypot(v[best * 12], v[best * 12 + 1]) / kEgoStep;
      }
      const auto conf = softmax(v + 36, 3);
      for (int m = 0; m < 3; ++m) {
        PredictedPath path;
        path.time_step = rclcpp::Duration::from_seconds(kEgoStep);
        path.confidence = conf[m];
        path.path.push_back(pose);
        double yaw = b.yaw;
        for (int k = 0; k < kEgoWaypoints; ++k) {
          geometry_msgs::msg::Pose wp = pose;
          wp.position.x = b.x + v[m * 12 + 2 * k];
          wp.position.y = b.y + v[m * 12 + 2 * k + 1];
          const double dx = wp.position.x - path.path.back().position.x;
          const double dy = wp.position.y - path.path.back().position.y;
          if (std::hypot(dx, dy) > 0.05) yaw = std::atan2(dy, dx);  // keep heading when standing
          tf2::Quaternion qw;
          qw.setRPY(0.0, 0.0, yaw);
          wp.orientation = tf2::toMsg(qw);
          path.path.push_back(wp);
        }
        p.kinematics.predicted_paths.push_back(path);
      }
    }
    pred.objects.push_back(p);
  }
  if (want_det) objects_pub_->publish(det);
  if (want_pred) predicted_objects_pub_->publish(pred);
}

void MeteorNode::publish_camera_heads(
  const std_msgs::msg::Header & header, const OutMap & out,
  const std::vector<sensor_msgs::msg::CameraInfo::ConstSharedPtr> & infos,
  const std::vector<float> & K, const std::vector<float> & Tc)
{
  auto cam_header = [&](size_t i) {
    auto h = header;
    h.frame_id = infos[i]->header.frame_id;
    return h;
  };
  auto any_sub = [](const auto & pubs) {
    return std::any_of(pubs.begin(), pubs.end(), [](const auto & p) {
      return p->get_subscription_count() > 0;
    });
  };

  // 2D semantic segmentation: mono8 class ids (21 classes) at the head resolution
  // (v157: argmax "seg2d" [1, N, h, w] u8; METEOR2: "seg2d_logit" [1, N, 21, h, w], argmax here)
  const bool seg_logit = !out.count("seg2d") && out.count("seg2d_logit");
  if ((out.count("seg2d") || seg_logit) && any_sub(seg_pubs_)) {
    const auto & s = out.at(seg_logit ? "seg2d_logit" : "seg2d").shape;
    const int nd = static_cast<int>(s.size());
    const size_t h = static_cast<size_t>(s[nd - 2]), w = static_cast<size_t>(s[nd - 1]);
    std::vector<uint8_t> seg_buf;
    const uint8_t * seg = nullptr;
    if (seg_logit) {
      const float * lg = f32(out, "seg2d_logit");
      const int C = static_cast<int>(s[2]);
      seg_buf.resize(n_cams_ * h * w);
      cv::parallel_for_(cv::Range(0, static_cast<int>(n_cams_)), [&](const cv::Range & r) {
        for (int i = r.start; i < r.end; ++i) {
          if (absent_[i] || seg_pubs_[i]->get_subscription_count() == 0) continue;
          argmax_channels(lg + i * C * h * w, C, h * w, seg_buf.data() + i * h * w);
        }
      });
      seg = seg_buf.data();
    } else {
      seg = u8(out, "seg2d");
    }
    for (size_t i = 0; i < n_cams_; ++i) {
      if (absent_[i] || seg_pubs_[i]->get_subscription_count() == 0) continue;
      Image img;
      img.header = cam_header(i);
      img.height = static_cast<uint32_t>(h);
      img.width = static_cast<uint32_t>(w);
      img.encoding = "mono8";
      img.step = static_cast<uint32_t>(w);
      img.data.assign(seg + i * h * w, seg + (i + 1) * h * w);
      seg_pubs_[i]->publish(img);
    }
  }

  // metric depth: expected depth [m] as 32FC1 at the head resolution
  std::vector<float> dm_buf;
  const float * dm = nullptr;
  int dm_h = 0, dm_w = 0;
  const bool want_unk = unknown_objects_pub_->get_subscription_count() > 0;
  // (v157: "depth_mean" [1, N, h, w]; METEOR2: expected depth of "depth_logit" [1, N, D, h, w])
  const bool depth_logit = !out.count("depth_mean") && out.count("depth_logit");
  if ((out.count("depth_mean") || depth_logit) && (want_unk || any_sub(depth_pubs_))) {
    const auto & s = out.at(depth_logit ? "depth_logit" : "depth_mean").shape;
    const int nd = static_cast<int>(s.size());
    dm_h = static_cast<int>(s[nd - 2]);
    dm_w = static_cast<int>(s[nd - 1]);
    const size_t n = static_cast<size_t>(dm_h) * dm_w;
    if (depth_logit) {
      const float * lg = f32(out, "depth_logit");
      const int D = static_cast<int>(s[2]);
      dm_buf.resize(n_cams_ * n);
      cv::parallel_for_(cv::Range(0, static_cast<int>(n_cams_)), [&](const cv::Range & r) {
        for (int i = r.start; i < r.end; ++i) {
          if (absent_[i]) continue;  // blank slot: never published or lifted
          expected_depth(lg + i * D * n, D, n, depth_bins_.data(), dm_buf.data() + i * n);
        }
      });
      dm = dm_buf.data();
    } else {
      dm = as_f32(out, "depth_mean", dm_buf);
    }
    for (size_t i = 0; i < n_cams_; ++i) {
      if (absent_[i] || depth_pubs_[i]->get_subscription_count() == 0) continue;
      Image img;
      img.header = cam_header(i);
      img.height = static_cast<uint32_t>(dm_h);
      img.width = static_cast<uint32_t>(dm_w);
      img.encoding = "32FC1";
      img.step = static_cast<uint32_t>(dm_w * sizeof(float));
      const auto * bytes = reinterpret_cast<const uint8_t *>(dm + i * n);
      img.data.assign(bytes, bytes + n * sizeof(float));
      depth_pubs_[i]->publish(img);
    }
  }

  // 2D detection (+ unknown obstacles lifted from its class 0)
  const bool want_2d = any_sub(objects2d_pubs_);
  // v157: hm2d_s0..2 at strides 4 / 8 / 16; METEOR2: one stride-4 "hm2d" (scales 1, 2 left empty)
  const bool ms = out.count("hm2d_s0") != 0;
  if (!(want_2d || want_unk) || !(ms || out.count("hm2d"))) return;
  std::array<Scale2D, 3> scales;
  for (int s = 0; s < 3; ++s) {
    if (!ms && s > 0) {
      scales[s] = {scales[0].hm, scales[0].reg, scales[0].N, scales[0].C, 0, 0};
      continue;
    }
    const std::string hn = ms ? "hm2d_s" + std::to_string(s) : "hm2d";
    const std::string rn = ms ? "reg2d_s" + std::to_string(s) : "reg2d";
    const auto & hs = out.at(hn).shape;  // [1, N, C, h, w]
    scales[s] = {f32(out, hn), f32(out, rn), static_cast<int>(hs[1]), static_cast<int>(hs[2]),
                 static_cast<int>(hs[3]), static_cast<int>(hs[4])};
  }
  auto b2d = decode_boxes2d_ms(scales, score_threshold_2d_, topk_2d_);
  for (size_t i = 0; i < n_cams_ && i < b2d.size(); ++i) {
    if (absent_[i]) b2d[i].clear();  // blank image: no 2D boxes, nothing to lift
  }

  for (size_t i = 0; want_2d && i < n_cams_ && i < b2d.size(); ++i) {
    if (absent_[i] || objects2d_pubs_[i]->get_subscription_count() == 0) continue;
    DetectedObjectsWithFeature msg;
    msg.header = cam_header(i);
    // ROIs in the source image pixels (camera_info size), as the yolox node publishes them
    const float sx = static_cast<float>(infos[i]->width) / img_w_;
    const float sy = static_cast<float>(infos[i]->height) / img_h_;
    for (const auto & b : b2d[i]) {
      if (hidden_2d_classes_.count(b.cls) || b.cls < 0 || b.cls >= 10) continue;
      DetectedObjectWithFeature f;
      f.object.existence_probability = b.sc;
      ObjectClassification cl;
      cl.label = kLabel2d[b.cls];
      cl.probability = b.sc;
      f.object.classification.push_back(cl);
      const float x0 = std::clamp((b.cx - 0.5f * b.w) * sx, 0.f, static_cast<float>(infos[i]->width));
      const float y0 = std::clamp((b.cy - 0.5f * b.h) * sy, 0.f, static_cast<float>(infos[i]->height));
      const float x1 = std::clamp((b.cx + 0.5f * b.w) * sx, 0.f, static_cast<float>(infos[i]->width));
      const float y1 = std::clamp((b.cy + 0.5f * b.h) * sy, 0.f, static_cast<float>(infos[i]->height));
      f.feature.roi.x_offset = static_cast<uint32_t>(x0);
      f.feature.roi.y_offset = static_cast<uint32_t>(y0);
      f.feature.roi.width = static_cast<uint32_t>(x1 - x0);
      f.feature.roi.height = static_cast<uint32_t>(y1 - y0);
      msg.feature_objects.push_back(f);
    }
    objects2d_pubs_[i]->publish(msg);
  }

  if (!want_unk || !dm) return;
  DetectedObjects unk;
  unk.header = header;
  for (const auto & ob :
       lift_unknown_2d(b2d, K.data(), Tc.data(), dm, dm_h, dm_w, img_w_, img_h_, score_threshold_2d_)) {
    DetectedObject o;
    o.existence_probability = ob.sc;
    ObjectClassification cl;
    cl.label = ObjectClassification::UNKNOWN;
    cl.probability = ob.sc;
    o.classification.push_back(cl);
    auto & pose = o.kinematics.pose_with_covariance.pose;
    pose.position.x = ob.x;
    pose.position.y = ob.y;
    pose.position.z = 0.5 * ob.height;  // on the ground plane, as the lift assumes
    pose.orientation.w = 1.0;
    o.kinematics.orientation_availability =
      autoware_perception_msgs::msg::DetectedObjectKinematics::UNAVAILABLE;
    o.shape.type = autoware_perception_msgs::msg::Shape::BOUNDING_BOX;
    o.shape.dimensions.x = ob.width;  // depth unknown: square footprint of the 2D width
    o.shape.dimensions.y = ob.width;
    o.shape.dimensions.z = ob.height;
    unk.objects.push_back(o);
  }
  unknown_objects_pub_->publish(unk);
}

void MeteorNode::publish_maps(const std_msgs::msg::Header & header, const OutMap & out)
{
  // BEV lane segmentation: OccupancyGrid cells hold the class id 0..8 (not a probability)
  // (v157: argmax "lane" [1, H, W] u8; METEOR2: "lane_logit" [1, 9, H, W], argmax here)
  const bool lane_logit = !out.count("lane") && out.count("lane_logit");
  if ((out.count("lane") || lane_logit) && lane_pub_->get_subscription_count() > 0) {
    const auto & s = out.at(lane_logit ? "lane_logit" : "lane").shape;
    const int nd = static_cast<int>(s.size());
    const int H = static_cast<int>(s[nd - 2]), W = static_cast<int>(s[nd - 1]);
    std::vector<uint8_t> lane_buf;
    const uint8_t * lane = nullptr;
    if (lane_logit) {
      lane_buf.resize(static_cast<size_t>(H) * W);
      argmax_channels(f32(out, "lane_logit"), static_cast<int>(s[1]), lane_buf.size(), lane_buf.data());
      lane = lane_buf.data();
    } else {
      lane = u8(out, "lane");
    }
    auto g = make_grid(header, H, W, 160.f / H);
    for (int r = 0; r < H; ++r) {
      for (int c = 0; c < W; ++c) {
        g.data[grid_index(r, c, H, W)] = static_cast<int8_t>(lane[static_cast<size_t>(r) * W + c]);
      }
    }
    lane_pub_->publish(g);
  }

  // area risk field: sigmoid * 100
  if (out.count("risk") && risk_pub_->get_subscription_count() > 0) {
    const auto & s = out.at("risk").shape;  // [1, 1, H, W]
    const int H = static_cast<int>(s[2]), W = static_cast<int>(s[3]);
    std::vector<float> buf;
    const float * risk = as_f32(out, "risk", buf);
    auto g = make_grid(header, H, W, 160.f / H);
    for (int r = 0; r < H; ++r) {
      for (int c = 0; c < W; ++c) {
        g.data[grid_index(r, c, H, W)] =
          static_cast<int8_t>(std::lround(100.f * sigmoid(risk[static_cast<size_t>(r) * W + c])));
      }
    }
    risk_pub_->publish(g);
  }

  // 3D semantic occupancy: occupied voxel centres (x, y, z, confidence, label 1..9)
  // (v157 "occ", METEOR2 "occ_logit": same logits layout and grid)
  const std::string occ_name = out.count("occ") ? "occ" : "occ_logit";
  if (out.count(occ_name) && occupancy_pub_->get_subscription_count() > 0) {
    std::vector<float> buf;
    const auto & s = out.at(occ_name).shape;  // [1, C, Z, H, W]
    const auto vox = decode_occupancy(
      as_f32(out, occ_name, buf), static_cast<int>(s[1]), static_cast<int>(s[2]),
      static_cast<int>(s[3]), static_cast<int>(s[4]));
    PointCloud2 pc;
    pc.header = header;
    sensor_msgs::PointCloud2Modifier mod(pc);
    mod.setPointCloud2Fields(
      5, "x", 1, sensor_msgs::msg::PointField::FLOAT32, "y", 1,
      sensor_msgs::msg::PointField::FLOAT32, "z", 1, sensor_msgs::msg::PointField::FLOAT32,
      "confidence", 1, sensor_msgs::msg::PointField::FLOAT32, "label", 1,
      sensor_msgs::msg::PointField::UINT8);
    mod.resize(vox.size());
    sensor_msgs::PointCloud2Iterator<float> x(pc, "x"), y(pc, "y"), z(pc, "z"), cf(pc, "confidence");
    sensor_msgs::PointCloud2Iterator<uint8_t> lb(pc, "label");
    for (const auto & v : vox) {
      *x = v.x, *y = v.y, *z = v.z, *cf = v.conf, *lb = v.label;
      ++x, ++y, ++z, ++cf, ++lb;
    }
    occupancy_pub_->publish(pc);
  }

  // ego-relevant traffic light, classes [none, green, yellow, red]: argmax as one circle element with
  // its softmax probability. The head has no map id (traffic_light_id 0); "none" = empty signals.
  if (out.count("tl") && traffic_light_pub_->get_subscription_count() > 0) {
    const auto p = softmax(f32(out, "tl"), 4);
    const int k = static_cast<int>(std::max_element(p.begin(), p.end()) - p.begin());
    TrafficLightArray msg;
    msg.header = header;
    if (k != 0) {
      static constexpr uint8_t kColor[4] = {
        TrafficLightElement::UNKNOWN, TrafficLightElement::GREEN, TrafficLightElement::AMBER,
        TrafficLightElement::RED};
      TrafficLightElement e;
      e.color = kColor[k];
      e.shape = TrafficLightElement::CIRCLE;
      e.status = TrafficLightElement::SOLID_ON;
      e.confidence = p[k];
      TrafficLight tl;
      tl.traffic_light_id = 0;
      tl.traffic_light_type = TrafficLight::CAR_TRAFFIC_LIGHT;
      tl.elements.push_back(e);
      msg.signals.push_back(tl);
    }
    traffic_light_pub_->publish(msg);
  }
}

void MeteorNode::publish_ego(const std_msgs::msg::Header & header, const OutMap & out)
{
  // ego plan: 3 modes x 6 waypoints (x fwd, y left, 0.5 s step), logits at 36..38
  const float * ego = f32(out, "ego");
  const float * logits = ego + kEgoModes * kEgoWaypoints * 2;
  const int mode = select_ego_mode(logits, kEgoModes, prev_ego_mode_, ego_mode_hysteresis_);
  prev_ego_mode_ = mode;
  // METEOR2: each candidate extended to 6 s, "ego_path_6s" [1, 3, 12, 2] (points 0..5 = the 3 s path)
  const bool six = out.count("ego_path_6s") != 0;
  const int n_wp = six ? static_cast<int>(out.at("ego_path_6s").shape[2]) : kEgoWaypoints;
  // plan of mode m in base_link: the origin + n_wp waypoints, heading along the motion
  auto make_path = [&](int m) {
    const float * path = six ? f32(out, "ego_path_6s") + m * n_wp * 2 : ego + m * 12;
    Trajectory traj;
    traj.header = header;
    double px = 0.0, py = 0.0;
    for (int k = 0; k <= n_wp; ++k) {
      const double x = k == 0 ? 0.0 : path[2 * (k - 1)];
      const double y = k == 0 ? 0.0 : path[2 * (k - 1) + 1];
      TrajectoryPoint p;
      p.time_from_start = rclcpp::Duration::from_seconds(k * kEgoStep);
      p.pose.position.x = x;
      p.pose.position.y = y;
      const double dx = k == 0 ? path[0] : x - px;
      const double dy = k == 0 ? path[1] : y - py;
      tf2::Quaternion q;
      q.setRPY(0.0, 0.0, std::atan2(dy, dx));
      p.pose.orientation = tf2::toMsg(q);
      p.longitudinal_velocity_mps = static_cast<float>(std::hypot(dx, dy) / kEgoStep);
      traj.points.push_back(p);
      px = x;
      py = y;
    }
    return traj;
  };
  if (trajectory_pub_->get_subscription_count() > 0) trajectory_pub_->publish(make_path(mode));
  if (candidates_pub_ && candidates_pub_->get_subscription_count() > 0) {
    // global <- base_link at the camera stamp
    std::optional<tf2::Transform> T;
    std::string frame;
    if (trajectory_pose_from_tf_) {
      try {
        const auto ts = tf_buffer_.lookupTransform(
          trajectory_global_frame_, base_frame_, header.stamp, rclcpp::Duration::from_seconds(0.05));
        tf2::Transform t;
        tf2::fromMsg(ts.transform, t);
        T = t;
        frame = trajectory_global_frame_;
      } catch (const tf2::TransformException & ex) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "no trajectories: %s", ex.what());
      }
    } else {
      // Odometry history (poses arrived after inference are used); 2D pose + latest Odometry z
      std::lock_guard<std::mutex> lk(mtx_);
      const double t = rclcpp::Time(header.stamp).seconds();
      if (!ego_hist_.empty() && t >= ego_hist_.front().t &&
          t - ego_hist_.back().t <= max_velocity_age_) {
        // shortcut: a stamp after the last Odometry holds that pose (offset = speed x lag); extrapolate if live odometry lags
        const auto e = ego_pose_at(ego_hist_, t);
        tf2::Quaternion q;
        q.setRPY(0.0, 0.0, e.yaw);
        T = tf2::Transform(q, tf2::Vector3(e.x, e.y, odom_z_));
        frame = odom_frame_;
      } else {
        RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 5000, "no odometry pose at the camera stamp: no trajectories");
      }
    }
    if (T) {
      CandidateTrajectories msg;
      // highest mode logit first (raw scores, no hysteresis); keep the num_output_trajectories best
      int order[kEgoModes];
      std::iota(order, order + kEgoModes, 0);
      std::stable_sort(order, order + kEgoModes, [&](int a, int b) { return logits[a] > logits[b]; });
      for (int r = 0; r < num_output_trajectories_; ++r) {
        const int m = order[r];
        auto traj = make_path(m);
        for (auto & p : traj.points) {
          tf2::Transform pt;
          tf2::fromMsg(p.pose, pt);
          tf2::toMsg(*T * pt, p.pose);
        }
        // forward difference of the speed profile, last point zero (as autoware_ml_planner)
        for (size_t i = 0; i + 1 < traj.points.size(); ++i) {
          traj.points[i].acceleration_mps2 = static_cast<float>(
            (traj.points[i + 1].longitudinal_velocity_mps -
             traj.points[i].longitudinal_velocity_mps) / kEgoStep);
        }
        CandidateTrajectory ct;
        ct.header.stamp = header.stamp;
        ct.header.frame_id = frame;
        ct.generator_id = generator_uuid_;
        ct.points = std::move(traj.points);
        ct.turn_indicators_command.stamp = header.stamp;  // no turn indicator head
        ct.turn_indicators_command.command =
          autoware_vehicle_msgs::msg::TurnIndicatorsCommand::NO_COMMAND;
        msg.candidate_trajectories.push_back(std::move(ct));
        // one entry per candidate, all with the node's id (as autoware_ml_planner)
        GeneratorInfo gi;
        gi.generator_id = generator_uuid_;
        gi.generator_name.data = "METEOR_mode_" + std::to_string(m);
        msg.generator_info.push_back(gi);
      }
      candidates_pub_->publish(msg);
    }
  }
  // steer [rad], accel [m/s^2], brake probability (ch 39..41) + selected mode and mode probs
  if (ego_command_pub_->get_subscription_count() > 0 && out.at("ego").shape.back() >= 42) {
    const auto p = softmax(logits, kEgoModes);
    ego_command_pub_->publish(make_array(
      header.stamp, "steer_rad,accel_mps2,brake_prob,mode,p_mode0,p_mode1,p_mode2",
      {ego[39], ego[40], sigmoid(ego[41]), static_cast<float>(mode), p[0], p[1], p[2]}));
  }
  // same command as autoware_control_msgs/Control: steering_tire_angle = steer head (bicycle-model
  // tire angle, left +), acceleration = accel head (negative = braking; the brake logit stays on
  // ego_command), velocity = mean speed of the selected plan over its first 0.5 s
  const float x1 = ego[mode * 12], y1 = ego[mode * 12 + 1];
  const float v1 = static_cast<float>(std::hypot(x1, y1) / kEgoStep);
  // twist: v1 forward, yaw rate = v1 * curvature of the arc from the origin (tangent to +x) through
  // waypoint 1 (kappa = 2y / (x^2 + y^2)); needs no wheelbase
  if (twist_cmd_pub_->get_subscription_count() > 0) {
    geometry_msgs::msg::Twist tw;
    const float d2 = x1 * x1 + y1 * y1;
    tw.linear.x = v1;
    tw.angular.z = d2 > 1e-4f ? v1 * 2.f * y1 / d2 : 0.f;
    twist_cmd_pub_->publish(tw);
  }
  if (control_cmd_pub_->get_subscription_count() > 0 && out.at("ego").shape.back() >= 42) {
    Control cmd;
    cmd.stamp = cmd.control_time = header.stamp;
    cmd.lateral.stamp = cmd.lateral.control_time = header.stamp;
    cmd.lateral.steering_tire_angle = ego[39];
    cmd.lateral.is_defined_steering_tire_rotation_rate = false;
    cmd.longitudinal.stamp = cmd.longitudinal.control_time = header.stamp;
    cmd.longitudinal.velocity = v1;
    cmd.longitudinal.acceleration = ego[40];
    cmd.longitudinal.is_defined_acceleration = true;
    cmd.longitudinal.is_defined_jerk = false;
    control_cmd_pub_->publish(cmd);
  }
}

void MeteorNode::publish_debug(
  const rclcpp::Publisher<Float64Stamped>::SharedPtr & pub, const rclcpp::Time & stamp,
  double value)
{
  Float64Stamped m;
  m.stamp = stamp;
  m.data = value;
  pub->publish(m);
}

}  // namespace autoware::meteor

RCLCPP_COMPONENTS_REGISTER_NODE(autoware::meteor::MeteorNode)
