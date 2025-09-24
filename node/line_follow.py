#!/usr/bin/env python3

import rospy
import cv2
import numpy as np
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge, CvBridgeError

class LineFollower:
    def __init__(self):
        """@brief Constructor for line following object
    
            Initializes publisher/subscriber node
        """

        rospy.init_node('line_follower_node', anonymous=True)

        # Publisher and subscriber - publisher publishes Twist messages to /cmd_vel, subscriber subscribes to image stream from camera
        self.cmd_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=10)
        self.image_sub = rospy.Subscriber('/rrbot/camera1/image_raw', Image, self.image_callback)
        
        # Initialize CvBridge
        self.bridge = CvBridge()
        
        self.twist = Twist()
        
        self.error = 0
        self.lastError = 0
        self.kp = 0.1

    def image_callback(self, data):   
        """@brief 
        
            Callback function called when new image data received from camera

            @param data: Image data from camera
        """ 
        try:
            # convert ROS Image to OpenCV image
            cv_image = self.bridge.imgmsg_to_cv2(data, desired_encoding='bgr8')
        except CvBridgeError as e:
            rospy.logerr(f"CvBridge Error: {e}")
            return
        
        height, width, _ = cv_image.shape
        
        # grayscale the frame
        gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
        
        # find threshold of frame between dark and light -> invert result
        thresh_frame = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 11, 2)
        
        # save only bottom 1/4 of image
        cropped_frame = thresh_frame[int(height * 0.75):, :]

        # compute image moments 
        M = cv2.moments(cropped_frame)

        if M["m00"] > 0:
            # extract centroid in x of line
            center_line_x = int(M["m10"] / M["m00"])
            self.error = center_line_x - (width // 2) # conv : CCW positive; off on left -> positive
        else: #i.e. has lost the line
            self.error = self.lastError

        # use proportional control to adjust velocity using twist
        self.twist.linear.x = 0.4 # constant forward speed
        self.twist.angular.z = -self.error * self.kp
        self.cmd_pub.publish(self.twist)

        # print to terminal for debugging
        rospy.loginfo(f"Centroid: {center_line_x if center_line_x is not None else 'Lost'}, Error: {self.error}, Angular Velocity: {self.twist.angular.z}")

        self.lastError = self.error # update last error
        

def main():
    """@brief Main class

        Executes line follower node until ROS shut down
    """ 
    node = LineFollower()
    rospy.spin()

if __name__ == '__main__':
    main()           