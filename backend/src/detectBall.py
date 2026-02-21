import torch
import torchvision
import cv2

from centerAndRadius import centerAndRadiusPosition
from centerAndRadius import BallScore
    
# 1. Loading the image
image = cv2.imread("images/5.png")

if image is None:
    raise ValueError('image not found')

# 2. Loading the model
model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")
model.eval()

# 3. Preprocessing the image
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
image_tensor = torchvision.transforms.functional.to_tensor(image_rgb)

# 4. Running the model to extract objects 
with torch.no_grad():
    outputs = model([image_tensor])

boxes = outputs[0]["boxes"]
labels = outputs[0]["labels"]
scores = outputs[0]["scores"]

# 5. Keeping only the balls
BALL_CLASS_ID = 37
CONFIDENCE_THRESHOLD = 0.5

ball_indices = [
    i for i, (label, score) in enumerate(zip(labels, scores))
    if label == BALL_CLASS_ID and score > CONFIDENCE_THRESHOLD
]

# 6. Finding the ball with the highest score
best_idx = None
best_score = -1

for i in ball_indices:
    score = BallScore(boxes[i].int().tolist(), scores[i])

    if score > best_score:
        best_score = score
        best_idx = i

# 7. Finding the ball coordinates and drawing the circle
x1, y1, x2, y2 = boxes[best_idx].int().tolist()

cx,cy,radius = centerAndRadiusPosition(x1, y1, x2, y2)
cv2.circle(image, (cx, cy), radius, (255, 0, 0), 2)
cv2.circle(image, (cx, cy), 2, (0, 0, 255), -1)

# 8. Saving the result
cv2.imwrite("images_outputs/output.png", image)




