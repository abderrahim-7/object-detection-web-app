def centerAndRadiusPosition(x1, y1, x2, y2):
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2

    width = abs(x2 - x1)
    height = abs(y2 - y1)

    radius = min(width, height) / 2

    return int(cx), int(cy), int(radius)

def BallScore(box,confidence):
    x1, y1, x2, y2 = box
    area = (x2 - x1) * (y2 - y1)
    score = confidence * area
    return score
