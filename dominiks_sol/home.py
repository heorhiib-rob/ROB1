from ctu_crs import CRS97

def main():

    robot = CRS97()

    try:
        robot.initialize(home=False)
        robot.soft_home()

    finally:
        robot.close()


if __name__ == "__main__":
    main()
