from ctu_crs import CRS97
import cv2

robot = CRS97()
robot.initialize(home=False)

img = robot.grab_image()
cv2.imshow("sdfh", img)
cv2.waitKey(0)