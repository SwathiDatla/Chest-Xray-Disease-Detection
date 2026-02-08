import torch
import torch.nn.functional as F
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
model = models.resnet50()
model.fc = torch.nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load("resnet50_chest_xray.pth", map_location=device))
model = model.to(device)
model.eval()

# Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],
                         [0.229,0.224,0.225])
])

# Dataset
dataset = datasets.ImageFolder("data/chest_xray/test", transform=transform)
loader = DataLoader(dataset, batch_size=1, shuffle=True)

# Grad-CAM
def generate_gradcam(model, image, target_class):
    image = image.to(device)

    
    # Forward pass
    model.zero_grad()
    features = None
    def hook_fn(module, input, output):
        nonlocal features
        features = output
    handle = model.layer4.register_forward_hook(hook_fn)
    
    output = model(image)
    loss = F.cross_entropy(output, torch.tensor([target_class], device=device))
    loss.backward()
    
    # Grad-CAM calculation
    gradients = model.layer4[2].conv3.weight.grad
    pooled_gradients = torch.mean(gradients, dim=[1,2,3])
    for i in range(features.shape[1]):
        features[:, i, :, :] *= pooled_gradients[i]
    
    heatmap = torch.mean(features, dim=1).squeeze().cpu().detach().numpy()
    heatmap = np.maximum(heatmap, 0)
    heatmap = cv2.resize(heatmap, (224,224))
    heatmap = heatmap / np.max(heatmap)
    
    handle.remove()
    return heatmap

# Output folder
os.makedirs("results/gradcam_outputs", exist_ok=True)

# Loop over few test images
for idx, (img, label) in enumerate(loader):
    if idx >= 5:  # Only first 5 images
        break
    heatmap = generate_gradcam(model, img, label.item())
    
    # Convert image to numpy
    img_np = img.squeeze().permute(1,2,0).numpy()
    img_np = img_np * np.array([0.229,0.224,0.225]) + np.array([0.485,0.456,0.406])
    img_np = np.clip(img_np,0,1)
    
    # Overlay heatmap
    heatmap_img = cv2.applyColorMap(np.uint8(255*heatmap), cv2.COLORMAP_JET)
    heatmap_img = cv2.cvtColor(heatmap_img, cv2.COLOR_BGR2RGB)
    superimposed_img = heatmap_img * 0.4 + img_np*255
    superimposed_img = np.uint8(superimposed_img)
    
    # Save
    filename = f"results/gradcam_outputs/image_{idx}.png"
    plt.imsave(filename, superimposed_img)
    print(f"Saved Grad-CAM image: {filename}")
