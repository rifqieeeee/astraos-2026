import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

from keras.models import load_model

model = load_model("cataract_detection_model.h5")