"""Run a prediction on one road-sign image."""
import argparse

import torch
from PIL import Image
from torchvision.transforms import functional as TF

from roadsign.model import RoadSignMultiTaskCNN


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="Path to a road-sign image")
    parser.add_argument("--checkpoint", default="outputs/best_model.pth")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model = RoadSignMultiTaskCNN(checkpoint.get("num_classes", 43)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    image = Image.open(args.image).convert("RGB").resize((64, 64))
    tensor = TF.to_tensor(image)
    tensor = TF.normalize(tensor, mean=[0.5]*3, std=[0.5]*3).unsqueeze(0).to(device)

    with torch.no_grad():
        class_logits, occ_logits = model(tensor)
        probabilities = torch.softmax(class_logits, dim=1)
        class_id = int(probabilities.argmax(1).item())
        confidence = float(probabilities.max(1).values.item())
        occ_probability = float(torch.sigmoid(occ_logits).item())

    print(f"Predicted GTSRB class ID: {class_id}")
    print(f"Classification confidence: {confidence:.2%}")
    print(f"Occlusion probability: {occ_probability:.2%}")
    if occ_probability >= args.threshold:
        print("ALERT: Possible occlusion. Treat this sign reading as uncertain.")
    else:
        print("No synthetic-style occlusion detected by the model.")


if __name__ == "__main__":
    main()
