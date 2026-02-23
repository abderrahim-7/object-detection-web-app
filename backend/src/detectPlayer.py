import torch
import torchvision
import cv2

image = cv2.imread("images/8.png")

if image is None:
    raise ValueError('image not found')

model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")
model.eval()

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
image_tensor = torchvision.transforms.functional.to_tensor(image_rgb)

with torch.no_grad():
    outputs = model([image_tensor])

boxes = outputs[0]["boxes"]
labels = outputs[0]["labels"]
scores = outputs[0]["scores"]

HUMAN_CLASS_ID = 1
CONFIDENCE_THRESHOLD = 0.5

human_indices = [
    i for i, (label, score) in enumerate(zip(labels, scores))
    if label == HUMAN_CLASS_ID and score > CONFIDENCE_THRESHOLD
]

for i in human_indices:
    x1, y1, x2, y2 = boxes[i].int().tolist()
    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

cv2.imwrite("images_outputs/output.png", image)