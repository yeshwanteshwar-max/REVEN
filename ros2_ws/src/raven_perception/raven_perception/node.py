"""ROS 2 adapter; install raven as a Python package in the ROS environment."""
import json
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from std_msgs.msg import String
from raven.pipeline import RavenPipeline
from raven.segmentation import SegFormerSegmenter

class RavenNode(Node):
    def __init__(self):
        super().__init__("raven_perception_node"); self.bridge=CvBridge(); self.pipeline=RavenPipeline(SegFormerSegmenter())
        self.sub=self.create_subscription(Image,"/camera/image_raw",self.callback,qos_profile_sensor_data)
        self.road=self.create_publisher(Image,"/raven/road_mask",qos_profile_sensor_data); self.annotated=self.create_publisher(Image,"/raven/annotated",qos_profile_sensor_data); self.status=self.create_publisher(String,"/raven/perception_status",10)
    def callback(self,msg):
        frame=self.bridge.imgmsg_to_cv2(msg,"bgr8"); result=self.pipeline.process(frame)
        for pub,image in ((self.road,result["road_mask"]),(self.annotated,result["annotated"])):
            out=self.bridge.cv2_to_imgmsg(image,"mono8" if image.ndim==2 else "bgr8"); out.header=msg.header; pub.publish(out)
        self.status.publish(String(data=json.dumps({"road_status":result["geometry"]["status"],"confidence":result["confidence"],"latency_ms":result["latency_ms"],"objects":len(result["objects"])})))

def main(args=None):
    rclpy.init(args=args); node=RavenNode()
    try: rclpy.spin(node)
    finally: node.destroy_node(); rclpy.shutdown()
