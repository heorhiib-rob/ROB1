from ctu_crs import CRS97

robot = CRS97()
robot.initialize(home=True)
robot.soft_home()
robot.close()