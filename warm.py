import time,numpy as np
print(model.processor.feature_extractor.sampling_rate)
t=time.monotonic()
print(model.transcribe(audio=(np.zeros(16000,np.float32),16000)),time.monotonic()-t)
