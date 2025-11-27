class OneDCalibration:
    """
    A simple 1D calibration for mapping pixels (p) to a 1D robot coordinate (X).
    The model is:  X = a + b * p

    - a (offset): will be fit from the known reference point plus the ratio.
    - b (scale factor): set by the known transformation ratio (mm per pixel),
      but may need to be negative if increasing pixel index means moving
      negatively in the robot frame.
    """
    def __init__(self):
        self.a = 0  # offset (mm)
        self.b = 0  # scale factor (mm/px)
        self.c = 0

    def fit(self, initial_pixel, initial_robot_pos, transformation_ratio=3.379/1000):
        """
        Fit the linear model X = a + b * p, given:
          - 'initial_pixel': a pixel coordinate we know in the image (p_init).
          - 'initial_robot_pos': the robot frame coordinate for that pixel (x_init).
          - 'transformation_ratio': how many mm per pixel (absolute scale).

        Because we only have a single point, we directly set:
          b = ±transformation_ratio   (sign depends on direction).
          a = x_init - b * p_init
        """
        # If increasing pixel => "down" => more negative in robot space,
        # you can set transformation_ratio to a negative value.
        self.b = transformation_ratio
        self.a = initial_robot_pos
        self.c = initial_pixel

    def transform(self, pixel):
        """
        Given a pixel coordinate, returns the corresponding robot-frame coordinate.
        """
        return self.a - self.b * (pixel - self.c)

    def inverse_transform(self, needle_tip_coord):
        """
        Given a robot-frame coordinate, returns the corresponding pixel coordinate.
        """
        return self.c + (self.a - needle_tip_coord) / self.b


if __name__ == "__main__":
    calib_model = OneDCalibration()
    calib_model.fit(198.5, -24.72509169, 3.379/1000)
    robo_z = calib_model.transform(298.233649)
    print(robo_z)
    print(calib_model.inverse_transform(robo_z))