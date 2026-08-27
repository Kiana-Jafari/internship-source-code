!pip install surya-ocr # Install surya-ocr

  
from PIL import Image
from surya.detection import DetectionPredictor
from PIL import ImageDraw


# Read the images
def load_image(path):
  return Image.open(path)

  
# Detect the bounding boxes
def detect_text(image, det_predictor=None):

  if det_predictor is None:
    det_predictor = DetectionPredictor()

  predictions = det_predictor([image])

  print(len(predictions[0].bboxes), "text lines detected")

  return predictions[0]


# Draw the bounding boxes
def draw_boxes(image, prediction, save_path=None, outline='blue', width=2):

  img = image.copy()

  draw = ImageDraw.Draw(img)

  for box in prediction.bboxes:
    x1, y1, x2, y2 = box.bbox
    draw.rectangle([x1, y1, x2, y2], outline=outline, width=width)

  if save_path:
    img.save(save_path)

  return img
