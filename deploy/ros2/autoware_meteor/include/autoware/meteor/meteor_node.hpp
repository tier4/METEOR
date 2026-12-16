// METEOR TensorRT node: N cameras (+ optional point cloud) -> every head of the network:
// 3D / predicted / unknown objects, ego trajectory + command, lane / risk grids, occupancy,
// traffic light, and per camera 2D objects, semantic mask and metric depth.
// Design: docs/ROS2_NODE.md (callbacks only store the newest message; one worker thread
// owns the engine and runs convert -> infer -> decode -> publish; keep-newest drop policy).
#ifndef AUTOWARE__METEOR__METEOR_NODE_HPP_
#define AUTOWARE__METEOR__METEOR_NODE_HPP_

#include "autoware/meteor/ffmpeg_decoder.hpp"
#include "autoware/meteor/utils.hpp"
#include "meteor_rt.hpp"

#include <image_transport/image_transport.hpp>
#include <rclcpp/rclcpp.hpp>

#include <autoware_control_msgs/msg/control.hpp>
#include <autoware_internal_debug_msgs/msg/float32_multi_array_stamped.hpp>
#include <autoware_internal_debug_msgs/msg/float64_stamped.hpp>
#include <autoware_internal_planning_msgs/msg/candidate_trajectories.hpp>
#include <autoware_perception_msgs/msg/detected_objects.hpp>
#include <autoware_perception_msgs/msg/predicted_objects.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <autoware_planning_msgs/msg/trajectory.hpp>
#include <autoware_vehicle_msgs/msg/velocity_report.hpp>
#include <ffmpeg_image_transport_msgs/msg/ffmpeg_packet.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <tier4_perception_msgs/msg/detected_objects_with_feature.hpp>
#include <tier4_perception_msgs/msg/traffic_light_array.hpp>

#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

#include <array>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace autoware::meteor
{

class MeteorNode : public rclcpp::Node
{
public:
  explicit MeteorNode(const rclcpp::NodeOptions & options);
  ~MeteorNode() override;

private:
  struct Calib
  {
    std::array<float, 9> K{};
    std::array<float, 16> T_cam_ego{};
    cv::Mat map1, map2;  // undistortion maps at the model input size (undistort only)
    bool ready = false;
  };

  void on_image(size_t cam, const sensor_msgs::msg::Image::ConstSharedPtr & msg);
  void on_ffmpeg_packet(
    size_t cam, const ffmpeg_image_transport_msgs::msg::FFMPEGPacket::ConstSharedPtr & msg);
  void on_camera_info(size_t cam, const sensor_msgs::msg::CameraInfo::ConstSharedPtr & msg);
  void worker_loop();
  bool update_extrinsics(size_t cam, const std::string & frame);  // worker only
  bool fill_image_slot(const std::vector<sensor_msgs::msg::Image::ConstSharedPtr> & imgs);
  std::optional<float> latest_speed(const rclcpp::Time & stamp);
  void push_ego_sample(const rclcpp::Time & stamp, float v, const double * pose, double yaw_rate);
  bool raster_cloud(const rclcpp::Time & stamp, std::vector<float> & out);
  void publish(
    const std_msgs::msg::Header & header, const OutMap & out,
    const std::vector<sensor_msgs::msg::CameraInfo::ConstSharedPtr> & infos,
    const std::vector<float> & K, const std::vector<float> & Tc);
  void publish_objects(const std_msgs::msg::Header & header, const OutMap & out);
  void publish_camera_heads(
    const std_msgs::msg::Header & header, const OutMap & out,
    const std::vector<sensor_msgs::msg::CameraInfo::ConstSharedPtr> & infos,
    const std::vector<float> & K, const std::vector<float> & Tc);
  void publish_maps(const std_msgs::msg::Header & header, const OutMap & out);
  void publish_ego(const std_msgs::msg::Header & header, const OutMap & out);
  void publish_debug(
    const rclcpp::Publisher<autoware_internal_debug_msgs::msg::Float64Stamped>::SharedPtr & pub,
    const rclcpp::Time & stamp, double value);

  // parameters
  std::string base_frame_;
  size_t anchor_camera_id_{};
  // slots with no camera on this rig: fed the image that normalises to 0 and a stand-in camera's
  // K / T_cam_ego (geom_src_), as bevlane/dataset.py does for cameras a recording lacks
  std::vector<bool> absent_;
  std::vector<size_t> geom_src_;
  double max_camera_time_diff_{};
  double max_velocity_age_{};
  double max_lidar_time_diff_{};
  float score_threshold_3d_{};
  int topk_3d_{};
  bool use_box_nms_{};
  std::array<float, 2> box_height_{};
  float ego_mode_hysteresis_{};
  float score_threshold_2d_{};
  int topk_2d_{};
  std::set<int> hidden_2d_classes_;
  int gpu_id_{};
  bool undistort_{};  // remap each image with its camera_info (K, D); the network gets K

  // engine (constructed in the ctor so load errors reach the component loader;
  // used only by the worker thread afterwards)
  std::unique_ptr<MeteorRT> rt_;
  size_t n_cams_{};
  int img_w_{}, img_h_{};  // model input resolution (engine imgs shape)
  bool meteor2_{};         // METEOR2 engine (has ego_path_6s): 5x5 peaks, half-angle yaw, logit heads
  std::vector<float> depth_bins_;  // METEOR2 depth_logit bin centres [m]
  bool use_lidar_{};
  int prev_ego_mode_ = -1;
  std::mt19937_64 uuid_rng_{std::random_device{}()};  // PredictedObject ids (untracked)
  unique_identifier_msgs::msg::UUID generator_uuid_;  // CandidateTrajectories generator (random per node)
  bool odometry_pose_{};  // velocity_topic_type odometry: ego_hist_ poses are in odom_frame_ (map)
  bool trajectory_pose_from_tf_{};      // trajectories: ego pose from TF instead of Odometry
  std::string trajectory_global_frame_;  // trajectories frame with TF (Odometry: its header frame)
  int num_output_trajectories_{};  // trajectories: the N ego modes with the highest logits (1..3)

  // inputs
  std::vector<image_transport::Subscriber> image_subs_;
  // image_transport ffmpeg: FFMPEGPacket subscriptions, one decoder each (used only in that camera's
  // callback group: every packet is decoded in order, keep-newest applies to the decoded images)
  std::vector<rclcpp::Subscription<ffmpeg_image_transport_msgs::msg::FFMPEGPacket>::SharedPtr>
    ffmpeg_subs_;
  std::vector<std::unique_ptr<FfmpegDecoder>> decoders_;
  std::vector<rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr> info_subs_;
  rclcpp::Subscription<autoware_vehicle_msgs::msg::VelocityReport>::SharedPtr velocity_report_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odometry_sub_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_sub_;
  std::vector<rclcpp::CallbackGroup::SharedPtr> camera_groups_;
  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_;

  // state shared between callbacks and the worker (guarded by mtx_)
  std::mutex mtx_;
  std::condition_variable cv_;
  // last kSyncDepth images per camera: arrival jitter can exceed one frame period, so a camera may hold
  // frame N+1 before another delivers frame N (match_camera_set picks a matching set from these)
  static constexpr size_t kSyncDepth = 3;
  std::vector<std::deque<sensor_msgs::msg::Image::ConstSharedPtr>> image_hist_;
  std::vector<sensor_msgs::msg::Image::ConstSharedPtr> pending_set_;  // matched set for the worker
  std::vector<sensor_msgs::msg::CameraInfo::ConstSharedPtr> camera_infos_;
  std::vector<Calib> calib_;  // worker only
  std::optional<std::pair<rclcpp::Time, float>> speed_;
  std::vector<EgoSample> ego_hist_;  // last ~5 s of ego motion (METEOR2 acc / ego_hist inputs)
  double odom_z_{};          // latest Odometry z (EgoSample is 2D)
  std::string odom_frame_;   // latest Odometry header.frame_id
  sensor_msgs::msg::PointCloud2::ConstSharedPtr latest_cloud_;
  bool pending_ = false;
  double last_anchor_stamp_ = -1.0;  // [s] anchor stamp of the last matched set
  bool stop_ = false;
  uint64_t dropped_ = 0;
  std::thread worker_;

  // outputs
  rclcpp::Publisher<autoware_perception_msgs::msg::DetectedObjects>::SharedPtr objects_pub_;
  rclcpp::Publisher<autoware_perception_msgs::msg::PredictedObjects>::SharedPtr predicted_objects_pub_;
  rclcpp::Publisher<autoware_perception_msgs::msg::DetectedObjects>::SharedPtr unknown_objects_pub_;
  rclcpp::Publisher<autoware_planning_msgs::msg::Trajectory>::SharedPtr trajectory_pub_;
  rclcpp::Publisher<autoware_internal_planning_msgs::msg::CandidateTrajectories>::SharedPtr
    candidates_pub_;
  rclcpp::Publisher<autoware_internal_debug_msgs::msg::Float32MultiArrayStamped>::SharedPtr ego_command_pub_;
  rclcpp::Publisher<autoware_control_msgs::msg::Control>::SharedPtr control_cmd_pub_;
  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr twist_cmd_pub_;
  rclcpp::Publisher<tier4_perception_msgs::msg::TrafficLightArray>::SharedPtr traffic_light_pub_;
  rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr lane_pub_;
  rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr risk_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr occupancy_pub_;
  // per camera (index = engine slot)
  std::vector<rclcpp::Publisher<tier4_perception_msgs::msg::DetectedObjectsWithFeature>::SharedPtr> objects2d_pubs_;
  std::vector<rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr> seg_pubs_;
  std::vector<rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr> depth_pubs_;
  rclcpp::Publisher<autoware_internal_debug_msgs::msg::Float64Stamped>::SharedPtr processing_time_pub_;
  rclcpp::Publisher<autoware_internal_debug_msgs::msg::Float64Stamped>::SharedPtr latency_pub_;
  rclcpp::Publisher<autoware_internal_debug_msgs::msg::Float64Stamped>::SharedPtr dropped_pub_;
  rclcpp::Publisher<autoware_internal_debug_msgs::msg::Float32MultiArrayStamped>::SharedPtr stage_time_pub_;
};

}  // namespace autoware::meteor

#endif  // AUTOWARE__METEOR__METEOR_NODE_HPP_
