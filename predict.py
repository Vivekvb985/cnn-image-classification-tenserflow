import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model

# Load trained model
model = load_model("model.h5")

# 🔁 Change this path to your image
img_path = "dataset/test/cat/1.jpg"

# Load image
img = image.load_img(img_path, target_size=(150,150))

# Convert to array
img_array = image.img_to_array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)

# Predict
prediction = model.predict(img_array)

# Confidence value
confidence = prediction[0][0]

# Result with percentage
if confidence > 0.5:
    result = f"Dog 🐶 ({confidence*100:.2f}%)"
else:
    result = f"Cat 🐱 ({(1-confidence)*100:.2f}%)"

# Print result
print(result)

# Show image with result
plt.imshow(img)
plt.title(result)
plt.axis("off")
plt.show()