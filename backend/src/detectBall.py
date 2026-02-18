import torch
import torchvision
import cv2
    
# 1. Loading the image
image = cv2.imread(f"images/5.png")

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

# 5. Keeping only the ball 
BALL_CLASS_ID = 37
CONFIDENCE_THRESHOLD = 0.5

ball_indices = [
    i for i, (label, score) in enumerate(zip(labels, scores))
    if label == BALL_CLASS_ID and score > CONFIDENCE_THRESHOLD
]

# 6. Drawing the edge of the ball
for i in ball_indices:
    x1, y1, x2, y2 = boxes[i].int().tolist()

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

# 7. Saving the result
cv2.imwrite("images_outputs/output.png", image)




