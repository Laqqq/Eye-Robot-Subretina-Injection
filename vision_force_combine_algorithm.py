import rospy
import torch

from ilmPosPrediction.lstm import LSTM
from ros_motion import RosBreathMotion
from predictor import RetinaPredictorROS
from utils import LinearInterp, SimpleRLS

def main():
    rospy.init_node("breath_sim")

    preload_model = "./weights/lstm_breath_k25_z1.pth"
    wave_fitter = LSTM(1, 10, 1, 1)
    wave_fitter.load_state_dict(torch.load(preload_model))
    wave_fitter.eval()

    node = RosBreathMotion(wave_fitter)
    node.start_workflow()
    rospy.spin()


if __name__ == "__main__":
    main()
